"""Milestone 1 — Local Best Response (LBR) Evaluator (Lisý & Bowling, 2017).

Computes an objective, mathematically guaranteed **lower bound on exploitability (`bb/100 ± SE`)**
for any Heads-Up No-Limit Hold'em agent (including our live `HU200Bot`) by pitting it against a
strictly legal imperfect-information LBR opponent that:
  1. Tracks exact Bayesian beliefs `w_bot[c]` over all 1,326 combos from the bot's public range
     policy (NEVER peeking at the bot's private hole cards).
  2. Evaluates exact 7-card showdown equity (exact on River, exact 44-river average on Turn,
     common-random-number vectorized Monte Carlo on Flop & Preflop).
  3. Probes both on-tree and adversarial **off-tree bet sizes** (default: `10%, 33%, 75%, 150%,
     all-in`), querying the bot's true fold frequency `P_bot(fold | c)` and choosing the locally
     EV-maximizing action (`fold / check-call / probe_s`) at every probed decision.
  4. Reports duplicate-paired `LBR winrate ± SE (bb/100)` plus a diagnostic breakdown of which
     street and off-tree probe size extracted the most EV from the bot.

CLI:
  python -m benchmarks.lbr --deals 40 --probe-streets turn,river --probes 10,33,75,150,allin \\
      --out data/benchmarks/m1_lbr_v3.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from typing import Any, Protocol

import numpy as np

from benchmarks.hu_bot import DEFAULT_BUCKETS, DEFAULT_HU200_BP, HU200Bot
from benchmarks.sim import (
    COMBO_C1,
    COMBO_C2,
    NLHEHand,
    deal_deck,
)
from preflop_hud.evaluator import evaluate7

DEFAULT_PROBES = ["10", "33", "75", "150", "allin"]
STREET_TO_INT = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}


class LBRTargetAgent(Protocol):
    """Minimal interface required by LBR to evaluate any HU agent."""

    def act(self, resp: dict[str, Any]) -> dict[str, Any]:
        ...

    def query_range_policy(
        self,
        resp: dict[str, Any],
        actor_pos: str,
        public_only: bool = True,
        time_budget_override_ms: int | None = None,
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        ...


# ------------------------------------------------------------------ exact vectorized equity
def mask_belief_card_removal(
    belief: np.ndarray,
    lbr_cards: tuple[int, int],
    board: list[int],
) -> np.ndarray:
    """Zero out combos colliding with `lbr_cards` or `board` and return a fresh weight vector."""
    w = belief.copy()
    dead = set(board)
    dead.add(lbr_cards[0])
    dead.add(lbr_cards[1])
    bad = np.isin(COMBO_C1, list(dead)) | np.isin(COMBO_C2, list(dead))
    w[bad] = 0.0
    return w


def exact_equity_vs_range(
    lbr_cards: tuple[int, int],
    board: list[int],
    opp_weights: np.ndarray,
    mc_samples: int = 64,
    seed: int = 20261205,
) -> float:
    """Compute exact (River / Turn) or CRN vectorized Monte Carlo (Flop / Preflop) showdown equity
    of `lbr_cards` against `opp_weights` (`shape (1326,)`, already or un-masked for card removal)."""
    w = mask_belief_card_removal(opp_weights, lbr_cards, board)
    live = np.flatnonzero(w > 1e-12)
    if live.size == 0:
        return 0.5
    lw = w[live]
    l_c1 = COMBO_C1[live]
    l_c2 = COMBO_C2[live]
    nb = len(board)

    # ---- River: 100% exact single vectorized evaluate7 call ----
    if nb == 5:
        n = live.size
        cards = np.empty((n + 1, 7), dtype=np.int32)
        cards[0, 0], cards[0, 1] = lbr_cards
        cards[0, 2:] = board
        cards[1:, 0] = l_c1
        cards[1:, 1] = l_c2
        cards[1:, 2:] = board
        sc = evaluate7(cards)
        s0 = sc[0]
        so = sc[1:]
        pay = (s0 > so).astype(np.float64) + 0.5 * (s0 == so).astype(np.float64)
        return float(np.dot(lw, pay) / lw.sum())

    # ---- Turn: 100% exact average over all 44 unseen river cards ----
    dead = set(board) | {lbr_cards[0], lbr_cards[1]}
    rem = [c for c in range(52) if c not in dead]
    if nb == 4:
        b0, b1, b2, b3 = board
        # Build one batch per river card or chunked vectorized batch
        num_eq = 0.0
        den_eq = 0.0
        n = live.size
        # Preallocate once and reuse per river card (fast L2/L3 footprint)
        cards = np.empty((n + 1, 7), dtype=np.int32)
        cards[0, 0], cards[0, 1] = lbr_cards
        cards[0, 2:6] = (b0, b1, b2, b3)
        cards[1:, 0] = l_c1
        cards[1:, 1] = l_c2
        cards[1:, 2:6] = (b0, b1, b2, b3)
        for r in rem:
            ok = (l_c1 != r) & (l_c2 != r)
            w_r = lw * ok
            ws = float(w_r.sum())
            if ws <= 1e-12:
                continue
            cards[:, 6] = r
            sc = evaluate7(cards)
            s0 = sc[0]
            so = sc[1:]
            pay = (s0 > so).astype(np.float64) + 0.5 * (s0 == so).astype(np.float64)
            num_eq += float(np.dot(w_r, pay))
            den_eq += ws
        return (num_eq / den_eq) if den_eq > 1e-12 else 0.5

    # ---- Flop (3 cards) or Preflop (0 cards): CRN vectorized Monte Carlo ----
    need = 5 - nb
    rng = random.Random(
        seed ^ (lbr_cards[0] * 1009 + lbr_cards[1] * 65537 + sum((i + 1) * (c + 3) * 997 for i, c in enumerate(board)))
    )
    k = min(mc_samples, 48 if live.size > 450 else mc_samples)
    # If wide range (>300 live combos), stratify-sample opponent combos deterministically?
    # Better: keep ALL live combos when <= 600, or evaluate all in one quick loop (~8-15ms).
    n = live.size
    cards = np.empty((n + 1, 7), dtype=np.int32)
    cards[0, 0], cards[0, 1] = lbr_cards
    cards[1:, 0] = l_c1
    cards[1:, 1] = l_c2
    if nb > 0:
        cards[:, 2 : 2 + nb] = board

    num_eq = 0.0
    den_eq = 0.0
    for _ in range(k):
        drawn = rng.sample(rem, need)
        ok = np.ones(n, dtype=bool)
        for j, d in enumerate(drawn):
            cards[:, 2 + nb + j] = d
            ok &= (l_c1 != d) & (l_c2 != d)
        w_r = lw * ok
        ws = float(w_r.sum())
        if ws <= 1e-12:
            continue
        sc = evaluate7(cards)
        s0 = sc[0]
        so = sc[1:]
        pay = (s0 > so).astype(np.float64) + 0.5 * (s0 == so).astype(np.float64)
        num_eq += float(np.dot(w_r, pay))
        den_eq += ws
    return (num_eq / den_eq) if den_eq > 1e-12 else 0.5


# ------------------------------------------------------------------ LBR policy engine
def _probe_to_chips(spec: str, hand: NLHEHand, lbr_seat: int, rr: dict[str, int]) -> int:
    """Convert a probe spec (`'10'`, `'33'`, `'75'`, `'150'`, `'allin'`) into clamped street-total chips."""
    s = spec.strip().lower().rstrip("%")
    if s in ("allin", "all-in", "a", "jam"):
        return int(rr["max"])
    frac = float(s) / 100.0
    facing = max(0, hand.high_bet - hand.street_inv[lbr_seat])
    if hand.high_bet == 0:
        target = hand.street_inv[lbr_seat] + int(round(frac * hand.pot_chips))
    else:
        base = hand.pot_chips + facing
        target = hand.high_bet + int(round(frac * base))
    return max(int(rr["min"]), min(int(rr["max"]), target))


def _match_bot_action_idx(
    chosen: dict[str, Any],
    policy_acts: list[dict[str, Any]],
) -> int:
    """Match an emitted ACPC action dict to the closest column in `policy_acts`."""
    ca = str(chosen["action"]).lower()
    camt = chosen.get("amount")
    exact = [
        i for i, a in enumerate(policy_acts)
        if str(a["action"]).lower() == ca and (a.get("amount") == camt)
    ]
    if exact:
        return exact[0]
    same_kind = [i for i, a in enumerate(policy_acts) if str(a["action"]).lower() == ca]
    if same_kind:
        if ca == "b" and camt is not None:
            return min(same_kind, key=lambda i: abs(int(policy_acts[i].get("amount") or 0) - int(camt)))
        return same_kind[0]
    return 0


class LocalBestResponsePlayer:
    """Lisý & Bowling (2017) Local Best Response opponent against a live HU target agent."""

    def __init__(
        self,
        probe_streets: set[int] | None = None,
        probe_sizes: list[str] | None = None,
        probe_time_budget_ms: int | None = None,
        mc_samples: int = 64,
        preflop_call_cap_bb: float = 200.0,
    ):
        self.probe_streets: set[int] = probe_streets if probe_streets is not None else {2, 3}
        self.probe_sizes: list[str] = list(probe_sizes) if probe_sizes is not None else list(DEFAULT_PROBES)
        self.probe_time_budget_ms = probe_time_budget_ms
        self.mc_samples = int(mc_samples)
        self.preflop_call_cap_bb = float(preflop_call_cap_bb)

        # Diagnostic telemetry accumulated across hands
        self.probe_stats: dict[str, dict[str, Any]] = {}
        self.street_probe_stats: dict[str, dict[str, Any]] = {}
        self.total_probe_queries: int = 0

    def _record_probe(self, street_name: str, spec: str, gain_bb: float, p_fold: float) -> None:
        for store, key in ((self.probe_stats, spec), (self.street_probe_stats, f"{street_name}:{spec}")):
            rec = store.setdefault(key, {"picks": 0, "sum_gain_bb": 0.0, "sum_p_fold": 0.0})
            rec["picks"] += 1
            rec["sum_gain_bb"] += gain_bb
            rec["sum_p_fold"] += p_fold

    def choose_action(
        self,
        hand: NLHEHand,
        lbr_seat: int,
        bot: LBRTargetAgent,
        belief_bot: np.ndarray,
    ) -> dict[str, Any]:
        """Choose the locally EV-maximizing legal action for `lbr_seat` using ONLY `belief_bot`,
        LBR's own hole cards, and public queries to `bot`."""
        bot_seat = 1 - lbr_seat
        bot_pos = "BTN" if bot_seat == 1 else "BB"
        legal, rr = hand.legal_info()
        lbr_cards = hand.holes[lbr_seat]
        board = hand.visible_board
        facing = max(0, hand.high_bet - hand.street_inv[lbr_seat])
        to_call = min(facing, hand.stacks[lbr_seat])
        lbr_in = float(hand.total_inv[lbr_seat])
        opp_in = float(hand.total_inv[bot_seat])
        pot = float(hand.pot_chips)

        wp_all = exact_equity_vs_range(lbr_cards, board, belief_bot, mc_samples=self.mc_samples)
        ev_passive_chips = wp_all * (pot + to_call) - (lbr_in + to_call)
        best_ev = -lbr_in if "f" in legal else -1e18
        best_act: dict[str, Any] = {"action": "f" if "f" in legal else ("k" if "k" in legal else "c"), "amount": None}

        if "k" in legal:
            if ev_passive_chips >= best_ev:
                best_ev = ev_passive_chips
                best_act = {"action": "k", "amount": None}
        elif "c" in legal:
            if ev_passive_chips >= best_ev and (hand.street > 0 or (to_call / hand.bb_chips) <= self.preflop_call_cap_bb):
                best_ev = ev_passive_chips
                best_act = {"action": "c", "amount": None}

        baseline_ev = best_ev
        if hand.street not in self.probe_streets or "b" not in legal or rr is None:
            return best_act

        # Evaluate each candidate probe bet/raise size (deduplicated after clamping)
        seen_to: set[int] = set()
        w_clean = mask_belief_card_removal(belief_bot, lbr_cards, board)
        w_tot = float(w_clean.sum())
        if w_tot <= 1e-12:
            return best_act
        w_norm = w_clean / w_tot

        best_probe_meta: tuple[str, float, float] | None = None
        for spec in self.probe_sizes:
            to_chips = _probe_to_chips(spec, hand, lbr_seat, rr)
            if to_chips in seen_to:
                continue
            seen_to.add(to_chips)

            h_child = hand.clone()
            h_child.apply("b", to_chips)
            if h_child.finished or h_child.to_act != bot_seat:
                continue

            resp_pub = h_child.to_hu_service_response(bot_seat, hide_hole_cards=True)
            self.total_probe_queries += 1
            c_acts, c_probs = bot.query_range_policy(
                resp_pub,
                actor_pos=bot_pos,
                public_only=True,
                time_budget_override_ms=self.probe_time_budget_ms,
            )
            fold_cols = [i for i, a in enumerate(c_acts) if str(a["action"]).lower() == "f"]
            if fold_cols:
                p_fold_vec = c_probs[:, fold_cols].sum(axis=1)
            else:
                p_fold_vec = np.zeros(1326, dtype=np.float64)

            p_fold = float(np.clip(np.dot(w_norm, p_fold_vec), 0.0, 1.0))
            w_nf = w_norm * (1.0 - p_fold_vec)
            wp_nf = (
                exact_equity_vs_range(lbr_cards, board, w_nf, mc_samples=self.mc_samples)
                if float(w_nf.sum()) > 1e-12
                else 0.5
            )
            add = float(to_chips - hand.street_inv[lbr_seat])
            match_v = float(min(max(0, to_chips - hand.street_inv[bot_seat]), hand.stacks[bot_seat]))
            ev_probe = p_fold * opp_in + (1.0 - p_fold) * (wp_nf * (pot + add + match_v) - (lbr_in + add))
            if ev_probe > best_ev + 1e-6:
                best_ev = ev_probe
                best_act = {"action": "b", "amount": int(to_chips)}
                best_probe_meta = (spec, (ev_probe - baseline_ev) / hand.bb_chips, p_fold)

        if best_probe_meta is not None:
            sname = ("preflop", "flop", "turn", "river")[hand.street]
            self._record_probe(sname, best_probe_meta[0], best_probe_meta[1], best_probe_meta[2])
        return best_act


# ------------------------------------------------------------------ match runner
def play_lbr_hand(
    hand_id: int,
    holes: list[tuple[int, int]],
    board5: list[int],
    bot: LBRTargetAgent,
    lbr: LocalBestResponsePlayer,
    bot_seat: int,
    stack_bb: float = 200.0,
    sb_chips: int = 50,
    bb_chips: int = 100,
    rake_pct: float = 0.0,
    rake_cap_bb: float = 0.0,
) -> dict[str, Any]:
    """Play one complete HU hand (`bot` at `bot_seat`, `lbr` at `1 - bot_seat`) with exact Bayesian
    belief tracking and return net BB + hand telemetry."""
    lbr_seat = 1 - bot_seat
    bot_pos = "BTN" if bot_seat == 1 else "BB"
    stack_chips = int(round(stack_bb * bb_chips))
    hand = NLHEHand(
        hand_id=hand_id,
        num_players=2,
        stacks_init=[stack_chips, stack_chips],
        holes=list(holes),
        board5=list(board5),
        sb_chips=sb_chips,
        bb_chips=bb_chips,
        rake_pct=rake_pct,
        rake_cap_chips=int(round(rake_cap_bb * bb_chips)),
    )
    belief_bot = np.ones(1326, dtype=np.float64)
    bot_lat_ms: list[float] = []

    while not hand.finished and hand.to_act is not None:
        actor = hand.to_act
        if actor == bot_seat:
            resp_real = hand.to_hu_service_response(bot_seat, hide_hole_cards=False)
            t0 = time.perf_counter()
            chosen = bot.act(resp_real)
            bot_lat_ms.append((time.perf_counter() - t0) * 1000.0)

            # Update LBR's strictly public Bayesian belief over the bot's range
            resp_pub = hand.to_hu_service_response(bot_seat, hide_hole_cards=True)
            p_acts, p_probs = bot.query_range_policy(resp_pub, actor_pos=bot_pos, public_only=True)
            ai = _match_bot_action_idx(chosen, p_acts)
            nxt = belief_bot * p_probs[:, ai]
            s = float(nxt.sum())
            if s > 1e-12:
                belief_bot = nxt / s

            hand.apply(chosen["action"], chosen.get("amount"))
        else:
            lbr_act = lbr.choose_action(hand, lbr_seat, bot, belief_bot)
            hand.apply(lbr_act["action"], lbr_act.get("amount"))

    net = hand.net_bb()
    return {
        "hand_id": hand_id,
        "bot_seat": bot_seat,
        "bot_pos": bot_pos,
        "lbr_net_bb": round(net[lbr_seat], 4),
        "bot_net_bb": round(net[bot_seat], 4),
        "saw_flop": hand.saw_flop,
        "final_street": ("preflop", "flop", "turn", "river")[hand.street],
        "pot_bb": round(hand.pot_bb, 2),
        "history": list(hand.acpc_history),
        "bot_lat_ms": [round(x, 1) for x in bot_lat_ms],
    }


def run_lbr_eval(
    bot: LBRTargetAgent,
    deals: int = 25,
    probe_streets: set[int] | None = None,
    probe_sizes: list[str] | None = None,
    probe_time_budget_ms: int | None = None,
    stack_bb: float = 200.0,
    rake_pct: float = 0.0,
    rake_cap_bb: float = 0.0,
    seed: int = 20261205,
    duplicate: bool = True,
    out_path: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run duplicate seat-swapped LBR evaluation against `bot` and return objective exploitability
    lower bound (`lbr_bb_per_100 ± se_bb_per_100`) plus probe diagnostics."""
    t_start = time.time()
    rng = random.Random(seed)
    lbr = LocalBestResponsePlayer(
        probe_streets=probe_streets,
        probe_sizes=probe_sizes,
        probe_time_budget_ms=probe_time_budget_ms,
    )

    hand_logs: list[dict[str, Any]] = []
    deal_lbr_means: list[float] = []
    all_bot_lats: list[float] = []
    hid = 1

    for d in range(1, deals + 1):
        holes, board5 = deal_deck(rng, 2)
        seats_to_run = (0, 1) if duplicate else (d % 2,)
        deal_nets = []
        for bot_seat in seats_to_run:
            rec = play_lbr_hand(
                hand_id=hid,
                holes=holes,
                board5=board5,
                bot=bot,
                lbr=lbr,
                bot_seat=bot_seat,
                stack_bb=stack_bb,
                rake_pct=rake_pct,
                rake_cap_bb=rake_cap_bb,
            )
            hid += 1
            hand_logs.append(rec)
            deal_nets.append(rec["lbr_net_bb"])
            all_bot_lats.extend(rec["bot_lat_ms"])
        deal_mean = sum(deal_nets) / len(deal_nets)
        deal_lbr_means.append(deal_mean)

        if verbose and (d % 5 == 0 or d == deals):
            cur_mean = statistics.mean(deal_lbr_means) * 100.0
            cur_se = (
                (statistics.stdev(deal_lbr_means) / math.sqrt(len(deal_lbr_means))) * 100.0
                if len(deal_lbr_means) >= 2
                else 0.0
            )
            print(
                f"  [LBR deal {d:3d}/{deals} ({len(hand_logs)} hands)] "
                f"LBR = {cur_mean:+7.2f} +/- {cur_se:5.2f} bb/100 | "
                f"probes={lbr.total_probe_queries} ({time.time() - t_start:.1f}s)",
                flush=True,
            )

    mean_bb100 = statistics.mean(deal_lbr_means) * 100.0 if deal_lbr_means else 0.0
    se_bb100 = (
        (statistics.stdev(deal_lbr_means) / math.sqrt(len(deal_lbr_means))) * 100.0
        if len(deal_lbr_means) >= 2
        else 0.0
    )
    bot_as_btn = [h["lbr_net_bb"] for h in hand_logs if h["bot_pos"] == "BTN"]
    bot_as_bb = [h["lbr_net_bb"] for h in hand_logs if h["bot_pos"] == "BB"]
    saw_flop_hands = [h for h in hand_logs if h["saw_flop"]]

    def _pctl(arr: list[float], q: float) -> float:
        if not arr:
            return 0.0
        s = sorted(arr)
        i = (len(s) - 1) * q / 100.0
        lo = int(math.floor(i))
        hi = min(len(s) - 1, lo + 1)
        return s[lo] + (i - lo) * (s[hi] - s[lo])

    probe_summary = {
        k: {
            "picks": v["picks"],
            "mean_local_gain_bb": round(v["sum_gain_bb"] / max(v["picks"], 1), 3),
            "mean_bot_fold_pct": round(100.0 * v["sum_p_fold"] / max(v["picks"], 1), 1),
        }
        for k, v in sorted(lbr.probe_stats.items(), key=lambda kv: kv[1]["sum_gain_bb"], reverse=True)
    }
    street_probe_summary = {
        k: {
            "picks": v["picks"],
            "mean_local_gain_bb": round(v["sum_gain_bb"] / max(v["picks"], 1), 3),
            "mean_bot_fold_pct": round(100.0 * v["sum_p_fold"] / max(v["picks"], 1), 1),
        }
        for k, v in sorted(lbr.street_probe_stats.items(), key=lambda kv: kv[1]["sum_gain_bb"], reverse=True)
    }

    report = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_secs": round(time.time() - t_start, 2),
        "config": {
            "deals": deals,
            "hands": len(hand_logs),
            "duplicate": duplicate,
            "stack_bb": stack_bb,
            "rake_pct": rake_pct,
            "rake_cap_bb": rake_cap_bb,
            "probe_streets": sorted(lbr.probe_streets),
            "probe_sizes": lbr.probe_sizes,
            "probe_time_budget_ms": probe_time_budget_ms,
            "seed": seed,
        },
        "lbr_bb_per_100": round(mean_bb100, 2),
        "se_bb_per_100": round(se_bb100, 2),
        "bot_bb_per_100": round(-mean_bb100, 2),
        "lbr_vs_bot_btn_bb100": round(statistics.mean(bot_as_btn) * 100.0, 2) if bot_as_btn else 0.0,
        "lbr_vs_bot_bb_bb100": round(statistics.mean(bot_as_bb) * 100.0, 2) if bot_as_bb else 0.0,
        "saw_flop_pct": round(100.0 * len(saw_flop_hands) / max(len(hand_logs), 1), 1),
        "total_probe_queries": lbr.total_probe_queries,
        "bot_latency_ms": {
            "p50": round(_pctl(all_bot_lats, 50), 1),
            "p95": round(_pctl(all_bot_lats, 95), 1),
            "max": round(max(all_bot_lats), 1) if all_bot_lats else 0.0,
        },
        "probe_breakdown": probe_summary,
        "street_probe_breakdown": street_probe_summary,
        "hands": hand_logs,
    }
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    if verbose:
        print("\n=== LBR EXPLOITABILITY LOWER-BOUND REPORT ===", flush=True)
        print(
            f"LBR winrate: {report['lbr_bb_per_100']:+.2f} +/- {report['se_bb_per_100']:.2f} bb/100 "
            f"({report['config']['hands']} hands, saw_flop={report['saw_flop_pct']}%, "
            f"probes={report['total_probe_queries']}, elapsed={report['elapsed_secs']:.1f}s)",
            flush=True,
        )
        print(
            f"  vs Bot BTN: {report['lbr_vs_bot_btn_bb100']:+.2f} bb/100 | "
            f"vs Bot BB: {report['lbr_vs_bot_bb_bb100']:+.2f} bb/100 | "
            f"Bot latency p50={report['bot_latency_ms']['p50']}ms p95={report['bot_latency_ms']['p95']}ms",
            flush=True,
        )
        if probe_summary:
            print("  Top LBR probes:", flush=True)
            for k, v in probe_summary.items():
                print(
                    f"    probe={k:6s}: picks={v['picks']:3d}  "
                    f"avg_local_gain={v['mean_local_gain_bb']:+.2f}bb  "
                    f"bot_fold={v['mean_bot_fold_pct']:.1f}%",
                    flush=True,
                )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Milestone 1 Local Best Response (LBR) Evaluator")
    ap.add_argument("--deals", type=int, default=25, help="Number of duplicate seat-swapped deals (2*deals hands)")
    ap.add_argument("--probe-streets", default="turn,river", help="Comma-separated streets to probe: preflop,flop,turn,river")
    ap.add_argument("--probes", default="10,33,75,150,allin", help="Comma-separated probe bet sizes (% pot or 'allin')")
    ap.add_argument("--probe-ms", type=int, default=None, help="Optional time cap (ms) for hypothetical probe queries")
    ap.add_argument("--stack", type=float, default=200.0)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--flop-engine", default="auto", choices=["auto", "valuenet", "gtopen", "v2"])
    ap.add_argument("--turn-net", default=None, help="Override TurnValueNet (.tvn) file path")
    ap.add_argument("--bp", default=None, help="Override HU blueprint path")
    ap.add_argument("--buckets", default=None, help="Override buckets file path")
    ap.add_argument("--flop-ms", type=int, default=3000)
    ap.add_argument("--turn-ms", type=int, default=4000)
    ap.add_argument("--river-ms", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=None, help="Output JSON report path")
    args = ap.parse_args(argv)

    p_streets = {STREET_TO_INT[s.strip().lower()] for s in args.probe_streets.split(",") if s.strip()}
    p_sizes = [s.strip() for s in args.probes.split(",") if s.strip()]

    with HU200Bot(
        blueprint_path=args.bp or DEFAULT_HU200_BP,
        buckets_file=args.buckets or DEFAULT_BUCKETS,
        flop_time_ms=args.flop_ms,
        turn_time_ms=args.turn_ms,
        river_time_ms=args.river_ms,
        num_threads=args.threads,
        flop_engine=args.flop_engine,
        turn_net_path=args.turn_net,
        seed=args.seed,
    ) as bot:
        run_lbr_eval(
            bot=bot,
            deals=args.deals,
            probe_streets=p_streets,
            probe_sizes=p_sizes,
            probe_time_budget_ms=args.probe_ms,
            stack_bb=args.stack,
            seed=args.seed,
            out_path=args.out,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
