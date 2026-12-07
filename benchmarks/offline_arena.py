"""Milestone 1 — Offline Duplicate HU & Rotated 6/8-Max Multiway Arena.

Zero-API-cost, deterministic Texas Hold'em evaluation arena supporting:
  - 2-seat HU with duplicate seat-swapped deals (exact same hole cards & runout in both seats).
  - 6-max / 8-max multiway tables with full `N`-seat cyclic rotation per deal, configurable
    **unequal stacks**, and **cash rake** (`rake_pct`, `rake_cap_bb`, no-flop-no-drop).
  - Live `HU200Bot` (`hu_v3` multi-sizing 400bkt vs `hu_v2` legacy 200bkt vs `hu_v3_cpu`),
    live 6/8-max `MultiwayLiveAgent` (`mw_live` powered by 8-seat blueprint + `solver_v2` search),
    and 6 scripted adversarial exploiters (`min_donker`, `over_3bettor`, `trap_slowplayer`,
    `overbettor`, `call_station`, `tag`).
  - Strict chip conservation check (`sum(net_chips) + rake_chips == 0`) on every single hand.

CLI examples:
  # HU duplicate: v3 vs scripted trap_slowplayer (40 duplicate deals = 80 hands)
  python -m benchmarks.offline_arena --players 2 --agents hu_v3,trap_slowplayer --deals 40 --stack 200

  # HU duplicate: v3 vs legacy v2 head-to-head
  python -m benchmarks.offline_arena --players 2 --agents hu_v3,hu_v2 --deals 40 --stack 200

  # 6-max raked unequal-stack rotated arena (10 deals x 6 rotations = 60 hands)
  python -m benchmarks.offline_arena --players 6 \\
      --agents mw_live,tag,over_3bettor,min_donker,trap_slowplayer,call_station \\
      --stacks 100,45,135,80,100,62 --rake-pct 5 --rake-cap 3 --deals 10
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
from typing import Any

import numpy as np

from benchmarks.hu_bot import (
    DEFAULT_BUCKETS,
    DEFAULT_HU200_BP,
    HU200Bot,
    _LEGACY_BUCKETS,
    _LEGACY_HU200_BP,
    _clamp_legal_act,
    _sample_action,
)
from benchmarks.sim import (
    CARD_STRS,
    NLHEHand,
    STREET_NAMES,
    deal_deck,
)
from preflop_hud.cards import HAND_INDEX, hole_cards_to_class
from preflop_hud.evaluator import evaluate7
from preflop_hud.postflop import HERO_FLOOR, _combo_string, range_string
from preflop_hud.preflop_library import ExactPreflopLibrary
from preflop_hud.solver import live_jamfold, node_export
from preflop_hud.solver_v2 import (
    DATA_DIR,
    SolverV2Server,
    extract_carry,
    find_best_blueprint,
    find_best_turn_net,
)

_CASH6_BP = os.path.join(DATA_DIR, "bp_n6_s100_cash_r5c3_200bkt.bp")
_CASH6_BUCKETS = os.path.join(DATA_DIR, "buckets_200_deep.bkt")
_LEGACY_8MAX_BP = os.path.join(DATA_DIR, "bp_n8_s100_desktop_deep_200bkt.bp")


# ------------------------------------------------------------------ fast hand strength helpers
def preflop_strength_score(c1: int, c2: int) -> float:
    """Fast calibrated `[0.0, 1.0]` preflop hand strength heuristic for scripted agents."""
    r1, r2 = max(c1 // 4, c2 // 4), min(c1 // 4, c2 // 4)
    suited = (c1 % 4) == (c2 % 4)
    pair = r1 == r2
    if pair:
        # 22 -> 0.54, TT -> 0.85, AA -> 1.0
        return min(1.0, 0.54 + (r1 / 12.0) * 0.46)
    gap = r1 - r2
    hi = r1 / 12.0
    lo = r2 / 12.0
    score = 0.20 + 0.44 * hi + 0.22 * lo + (0.07 if suited else 0.0) - min(gap, 4) * 0.022
    if r1 == 12 and r2 <= 3 and suited:
        score += 0.06  # wheel suited aces (A2s-A5s)
    return float(max(0.02, min(0.95, score)))


def postflop_equity_est(
    hole: tuple[int, int],
    board: list[int],
    rng: random.Random,
    samples: int = 24,
) -> float:
    """Fast vectorized Monte Carlo equity vs 1 random opponent hand (`[0.0, 1.0]`)."""
    dead = {hole[0], hole[1], *board}
    rem = [c for c in range(52) if c not in dead]
    need_b = 5 - len(board)
    hero_arr = np.empty((samples, 7), dtype=np.int32)
    opp_arr = np.empty((samples, 7), dtype=np.int32)
    for i in range(samples):
        drawn = rng.sample(rem, need_b + 2)
        b5 = list(board) + drawn[:need_b]
        hero_arr[i] = [hole[0], hole[1], *b5]
        opp_arr[i] = [drawn[need_b], drawn[need_b + 1], *b5]
    hs = evaluate7(hero_arr)
    os_ = evaluate7(opp_arr)
    return float(np.mean((hs > os_).astype(np.float64) + 0.5 * (hs == os_).astype(np.float64)))


def _clamp_chips(hand: NLHEHand, kind: str, target_chips: int | None = None) -> dict[str, Any]:
    legal, rr = hand.legal_info()
    k = kind.lower()
    if k == "f":
        return {"action": "f" if "f" in legal else ("k" if "k" in legal else "c"), "amount": None}
    if k == "k":
        return {"action": "k" if "k" in legal else ("c" if "c" in legal else "f"), "amount": None}
    if k == "c":
        return {"action": "c" if "c" in legal else ("k" if "k" in legal else "f"), "amount": None}
    if "b" in legal and rr is not None:
        amt = rr["max"] if target_chips is None else max(rr["min"], min(rr["max"], int(target_chips)))
        return {"action": "b", "amount": int(amt)}
    return {"action": "c" if "c" in legal else ("k" if "k" in legal else "f"), "amount": None}


def _bet_pot_frac(hand: NLHEHand, seat: int, frac: float) -> dict[str, Any]:
    facing = max(0, hand.high_bet - hand.street_inv[seat])
    if hand.high_bet == 0:
        to_c = hand.street_inv[seat] + int(round(frac * hand.pot_chips))
    else:
        to_c = hand.high_bet + int(round(frac * (hand.pot_chips + facing)))
    return _clamp_chips(hand, "b", to_c)


# ------------------------------------------------------------------ Arena Agent hierarchy
class ArenaAgent:
    name: str = "base"

    def start(self) -> None:
        pass

    def close(self) -> None:
        pass

    def act(self, hand: NLHEHand, seat: int) -> dict[str, Any]:
        raise NotImplementedError


class HU200BotAgent(ArenaAgent):
    """Wraps our production `HU200Bot` (`v3` exact GPU preflop / `m2` blueprint preflop / `v2` legacy)."""

    def __init__(
        self,
        name: str = "hu_v3",
        blueprint_path: str | None = None,
        buckets_file: str | None = None,
        flop_engine: str = "auto",
        turn_net_path: str | None = None,
        flop_time_ms: int = 3500,
        turn_time_ms: int = 4000,
        river_time_ms: int = 2000,
        num_threads: int = 8,
        gtopen_port: int = 3742,
        seed: int = 20261205,
        preflop_mode: str = "auto",
    ):
        self.name = name
        self.bot = HU200Bot(
            blueprint_path=blueprint_path,
            buckets_file=buckets_file,
            flop_time_ms=flop_time_ms,
            turn_time_ms=turn_time_ms,
            river_time_ms=river_time_ms,
            num_threads=num_threads,
            flop_engine=flop_engine,
            turn_net_path=turn_net_path,
            gtopen_port=gtopen_port,
            seed=seed,
            preflop_mode=preflop_mode,
        )

    def start(self) -> None:
        self.bot.start()

    def close(self) -> None:
        self.bot.close()

    def act(self, hand: NLHEHand, seat: int) -> dict[str, Any]:
        assert hand.num_players == 2
        self.bot.rake_pct = float(hand.rake_pct)
        self.bot.rake_cap_bb = float(hand.rake_cap_chips / hand.bb_chips)
        resp = hand.to_hu_service_response(seat, hide_hole_cards=False)
        return self.bot.act(resp)


class MultiwayLiveAgent(ArenaAgent):
    """Live 3..8-seat production agent powered by:
      - Multi-stack Exact GPU Preflop Library (`40/60/100/150bb` log-stack interpolation +
        pseudo-harmonic off-tree translation + `<12bb` live real-stack jam/fold CFR), and
      - Dedicated 6-max Cash (or 8-max) `solver_v2` postflop blueprint + live 2-stage rooted
        multiway MCCFR subgame search (unequal stacks + cash rake).
    """

    def __init__(
        self,
        name: str = "mw_live",
        blueprint_path: str | None = None,
        buckets_file: str | None = None,
        postflop_time_ms: int = 3500,
        carry_time_ms: int = 1200,
        num_threads: int = 8,
        seed: int = 20261205,
        preflop_mode: str = "auto",
        preflop_lib_dir: str | None = None,
    ):
        self.name = name
        bp, bkt = find_best_blueprint(blueprint_path, buckets_file)
        self.blueprint_path = bp
        self.buckets_file = bkt
        self.postflop_time_ms = int(postflop_time_ms)
        self.carry_time_ms = int(carry_time_ms)
        self.num_threads = int(num_threads)
        self.preflop_mode = str(preflop_mode).lower()
        self.preflop_lib_dir = preflop_lib_dir
        self._preflop_lib: ExactPreflopLibrary | None = None
        self.rng = random.Random(seed)
        self._server = SolverV2Server(
            blueprint_path=bp,
            buckets_file=bkt,
            turn_net_path=find_best_turn_net(),
        )
        self._pf_lines: dict[str, dict[str, Any]] = {}
        self._cfg: dict[str, Any] = {}
        self._carry_cache: dict[tuple[int, str], dict[str, Any]] = {}

    def start(self) -> None:
        info = self._server.start()
        if info.get("has_blueprint"):
            pf = self._server.request({"cmd": "preflop", "min_prob": 0.0})
            self._pf_lines = pf.get("lines") or {}
            self._cfg = pf.get("config") or {}
        if self.preflop_mode in ("auto", "exact"):
            self._preflop_lib = ExactPreflopLibrary(self.preflop_lib_dir)

    def close(self) -> None:
        self._server.close()

    @staticmethod
    def _bp_pos(pos: str, num_players: int) -> str:
        # Map 6-max UTG cleanly to 8-max LJ so blueprint line keys match 6-max seat geometry
        if num_players == 6 and pos == "UTG":
            return "LJ"
        return pos

    @staticmethod
    def _eff_stack_bb(hand: NLHEHand, seat: int | None = None) -> float:
        """Compute effective preflop stack in BB for `seat` (or active table median if None)."""
        bb = float(hand.bb_chips)
        # Starting stacks for this hand before any voluntary bets
        init_stacks = [float(hand.street_starts["preflop"]["stacks"][str(p)]) for p in range(hand.num_players)]
        if seat is not None:
            others = [init_stacks[p] for p in range(hand.num_players) if p != seat and not hand.folded[p]]
            if not others:
                return init_stacks[seat]
            return min(init_stacks[seat], max(others))
        active = [init_stacks[p] for p in range(hand.num_players) if not hand.folded[p]]
        if len(active) >= 2:
            active_sorted = sorted(active)
            return float(active_sorted[-2])  # effective depth between the two deepest active seats
        return float(min(init_stacks)) if init_stacks else 100.0

    def _pre_steps_from_hand(self, hand: NLHEHand) -> list[tuple[str, str, float]]:
        steps: list[tuple[str, str, float]] = []
        for a in hand.actions_log:
            if a["street"] != "preflop":
                continue
            act = a["action"]
            step = {"fold": "f", "call": "c", "raise": "r", "bet": "r", "allin": "j", "check": "k"}.get(act, "c")
            bpos = self._bp_pos(a["pos"], hand.num_players)
            to_bb = float(a.get("to") or 0.0)
            steps.append((bpos, step, to_bb))
        return steps

    def _live_short_stack_act(self, hand: NLHEHand, seat: int, cidx: int) -> dict[str, Any] | None:
        """Solve real-stack jam/fold CFR live when effective stack <= 12bb (RFI or vs first-in jam)."""
        try:
            facing = max(0, hand.high_bet - hand.street_inv[seat])
            bb = float(hand.bb_chips)
            raises = [a for a in hand.actions_log if a["street"] == "preflop" and a["action"] in ("raise", "bet", "allin")]
            limpers = [a for a in hand.actions_log if a["street"] == "preflop" and a["action"] == "call"]
            if limpers:
                return None
            # Build remaining active seats clockwise starting at hero (RFI) or jammer (vs jam)
            if not raises and facing <= hand.bb_chips:
                behind = [p for p in range(seat + 1, hand.num_players) if not hand.folded[p]]
                seats_order = [seat] + behind
                if len(seats_order) < 2:
                    return None
                stacks = [(hand.stacks[p] + hand.street_inv[p]) / bb for p in seats_order]
                posted = [hand.street_inv[p] / bb for p in seats_order]
                dead = max(0.0, hand.pot_chips / bb - sum(posted))
                t, c = live_jamfold(stacks, posted, dead)
                d = node_export(c, t.dec[0])
                acts = d["actions"]
                probs = [float(d["strategy"][i][cidx]) for i in range(len(acts))]
                pick = acts[_sample_action(probs, self.rng)]
                if pick == "allin":
                    return _clamp_chips(hand, "b", None)
                legal, rr = hand.legal_info()
                return _clamp_legal_act(pick, 0.0, legal, rr, bb)
            if len(raises) == 1 and raises[0]["action"] == "allin" and hand.street_inv[seat] <= hand.bb_chips:
                v_seat = int(raises[0]["seat"])
                behind = [p for p in range(seat + 1, hand.num_players) if not hand.folded[p] and p != v_seat]
                seats_order = [v_seat, seat] + behind
                stacks = [(hand.stacks[p] + hand.street_inv[p]) / bb for p in seats_order]
                posted = [0.0 if p == v_seat else hand.street_inv[p] / bb for p in seats_order]
                if v_seat == hand.sb_seat:
                    posted[0] = hand.sb_chips / bb
                dead = max(0.0, (hand.pot_chips - hand.street_inv[v_seat]) / bb - sum(posted[1:]))
                t, c = live_jamfold(stacks, posted, dead)
                key = f"VS_JAM:{t.names[1]}:{t.names[0]}"
                idx_node = next((j for j in t.dec if t.nodes[j]["key"] == key), None)
                if idx_node is None:
                    return None
                d = node_export(c, idx_node)
                acts = d["actions"]
                probs = [float(d["strategy"][i][cidx]) for i in range(len(acts))]
                pick = acts[_sample_action(probs, self.rng)]
                legal, rr = hand.legal_info()
                return _clamp_legal_act(pick, 0.0, legal, rr, bb)
        except Exception:
            return None
        return None

    def _walk_preflop(
        self,
        hand: NLHEHand,
        next_pos: str | None = None,
    ) -> tuple[str | None, dict[int, np.ndarray], list[str]]:
        ranges = {p: np.ones(169, dtype=float) for p in range(hand.num_players)}
        tokens: list[str] = []
        for a in hand.actions_log:
            if a["street"] != "preflop":
                continue
            act = a["action"]
            if act == "fold":
                continue
            seat = int(a["seat"])
            bpos = self._bp_pos(a["pos"], hand.num_players)
            step = {"call": "c", "raise": "r", "bet": "r", "allin": "j", "check": "k"}.get(act, "c")
            key = "L:" + "/".join(tokens) + f">{bpos}"
            node = self._pf_lines.get(key)
            if node is not None:
                acts = node["actions"]
                toks = node.get("tokens")
                want = {"c": "call", "r": "raise", "j": "allin", "k": "check"}.get(step)
                cands = [i for i, x in enumerate(acts) if x == want]
                if cands:
                    idx = cands[0]
                    strat = np.asarray(node["strategy"][idx], dtype=float)
                    before = ranges[seat].sum()
                    nxt = ranges[seat] * strat
                    if before > 0 and nxt.sum() / before >= 0.02:
                        ranges[seat] = nxt
                    tok = str(toks[idx]) if (toks and idx < len(toks)) else step
                    tokens.append(f"{bpos}.{tok}")
                    continue
            tokens.append(f"{bpos}.{step}")
        cur_key = ("L:" + "/".join(tokens) + f">{self._bp_pos(next_pos, hand.num_players)}") if next_pos else None
        return cur_key, ranges, tokens

    def act(self, hand: NLHEHand, seat: int) -> dict[str, Any]:
        legal, rr = hand.legal_info()
        c1, c2 = hand.holes[seat]
        hero_combo = CARD_STRS[c2] + CARD_STRS[c1]
        cls = hole_cards_to_class(hero_combo[0], hero_combo[2], hero_combo[1] == hero_combo[3])
        cidx = HAND_INDEX[cls]

        if hand.street == 0:
            eff_bb = self._eff_stack_bb(hand, seat)
            if self.preflop_mode in ("auto", "exact") and eff_bb <= 12.0:
                short_act = self._live_short_stack_act(hand, seat, cidx)
                if short_act is not None:
                    return short_act

            if (
                self.preflop_mode in ("auto", "exact")
                and self._preflop_lib is not None
                and self._preflop_lib.has_tables(hand.num_players, hand.rake_pct, hand.rake_cap_chips / hand.bb_chips)
            ):
                pre_steps = self._pre_steps_from_hand(hand)
                hi_bb = hand.high_bet / float(hand.bb_chips)
                q = self._preflop_lib.query(
                    hand.num_players,
                    eff_bb,
                    pre_steps,
                    hero_pos=hand.positions[seat],
                    hand_idx=cidx,
                    rake_pct=hand.rake_pct,
                    rake_cap_bb=hand.rake_cap_chips / float(hand.bb_chips),
                    actual_high_bet_bb=hi_bb,
                )
                if q is not None and q.get("probs"):
                    acts = q["actions"]
                    amts = q["amounts_bb"]
                    pi = _sample_action(q["probs"], self.rng)
                    pick = acts[pi]
                    if pick == "raise":
                        to_bb = float(amts[pi]) if pi < len(amts) else round(max(2.5, hi_bb * 3.0), 2)
                        return _clamp_chips(hand, "b", int(round(to_bb * hand.bb_chips)))
                    if pick == "allin":
                        return _clamp_chips(hand, "b", None)
                    return _clamp_legal_act(pick, 0.0, legal, rr, float(hand.bb_chips))

            key, _, _ = self._walk_preflop(hand, next_pos=hand.positions[seat])
            node = self._pf_lines.get(key) if key else None
            if node is not None:
                acts = node["actions"]
                probs = [float(node["strategy"][i][cidx]) for i in range(len(acts))]
                pi = _sample_action(probs, self.rng)
                pick = acts[pi]
                if pick == "raise":
                    amts = node.get("amounts_bb")
                    if amts and pi < len(amts) and float(amts[pi]) > 0.0:
                        to_bb = float(amts[pi])
                    else:
                        hi_bb = hand.high_bet / hand.bb_chips
                        to_bb = 2.5 if hi_bb <= 1.05 else round(hi_bb * 3.0, 2)
                    to_c = int(round(to_bb * hand.bb_chips))
                    return _clamp_chips(hand, "b", to_c)
                if pick == "allin":
                    return _clamp_chips(hand, "b", None)
                return _clamp_legal_act(pick, 0.0, legal, rr, float(hand.bb_chips))
            # Tight off-tree preflop fallback
            s = preflop_strength_score(c1, c2)
            if s >= 0.88:
                return _clamp_chips(hand, "b", None)
            if s >= 0.72 and "c" in legal:
                return _clamp_chips(hand, "c")
            return _clamp_chips(hand, "k" if "k" in legal else "f")

        # Postflop: live `solver_v2` multiway depth-limited search across all seats entering `sname`
        sname = STREET_NAMES[hand.street]
        st_start = hand.street_starts[sname]
        street_seats = list(st_start.get("active_seats") or [p for p in range(hand.num_players) if not hand.folded[p]])
        if seat not in street_seats or len(street_seats) < 2:
            return _clamp_chips(hand, "k" if "k" in legal else "c")

        _, pf_ranges, pf_toks = self._walk_preflop(hand)
        if (
            self.preflop_mode in ("auto", "exact")
            and self._preflop_lib is not None
            and self._preflop_lib.has_tables(hand.num_players, hand.rake_pct, hand.rake_cap_chips / hand.bb_chips)
        ):
            eff_pf = self._eff_stack_bb(hand, seat=None)
            q_rng = self._preflop_lib.query(
                hand.num_players,
                eff_pf,
                self._pre_steps_from_hand(hand),
                hero_pos=None,
                rake_pct=hand.rake_pct,
                rake_cap_bb=hand.rake_cap_chips / float(hand.bb_chips),
            )
            if q_rng is not None and q_rng.get("ranges"):
                for p in street_seats:
                    bpos = self._bp_pos(hand.positions[p], hand.num_players)
                    if bpos in q_rng["ranges"]:
                        pf_ranges[p] = np.asarray(q_rng["ranges"][bpos], dtype=float)
        # Reconstruct ranges entering current street (using carried ranges from prior completed street if cached)
        cur_ranges_dict: dict[int, str] = {}
        prev_carry = self._carry_cache.get((hand.hand_id, STREET_NAMES[hand.street - 1])) if hand.street >= 2 else None
        for p in street_seats:
            if prev_carry and p in prev_carry.get("hands", {}):
                hmap = dict(prev_carry["hands"][p])
                if p == seat:
                    top = max(hmap.values(), default=1.0) or 1.0
                    hmap[hero_combo] = max(hmap.get(hero_combo, 0.0), HERO_FLOOR * top)
                cur_ranges_dict[p] = _combo_string(hmap)
            else:
                w = pf_ranges[p].copy()
                if p == seat and w[cidx] < HERO_FLOOR:
                    w[cidx] = HERO_FLOOR
                cur_ranges_dict[p] = range_string(w)

        stacks_bb = [float(st_start["stacks"][str(p)]) for p in street_seats]
        obs = [
            {"kind": a["action"], "to_bb": float(a.get("to") or 0.0)}
            for a in hand.actions_log
            if a["street"] == sname
        ]
        pf_steps = [t for t in pf_toks if not t.endswith(".k") and not t.endswith(".f")]
        req: dict[str, Any] = {
            "board": "".join(CARD_STRS[c] for c in hand.visible_board),
            "starting_pot_bb": float(st_start["pot"]),
            "stacks_bb": stacks_bb,
            "ranges": [cur_ranges_dict[p] for p in street_seats],
            "actions": obs,
            "rake_pct": float(hand.rake_pct),
            "rake_cap_bb": float(hand.rake_cap_chips / hand.bb_chips),
            "time_budget_ms": self.postflop_time_ms,
            "k_continuations": 4,
            "hero_player": street_seats.index(seat),
            "hero_combo": hero_combo,
            "num_threads": self.num_threads,
            "seed": self.rng.randint(1, 2**31 - 1),
        }
        if pf_steps:
            req["preflop_key"] = "F:" + "/".join(pf_steps)

        res = self._server.search(req)
        carry = extract_carry(res, street_seats)
        if carry is not None:
            self._carry_cache = {k: v for k, v in self._carry_cache.items() if k[0] == hand.hand_id}
            self._carry_cache[(hand.hand_id, sname)] = carry

        acts = res.get("actions") or []
        freqs = res.get("hero_freqs")
        if acts and freqs and len(freqs) == len(acts):
            pick = acts[_sample_action([float(x) for x in freqs], self.rng)]
            return _clamp_legal_act(pick["kind"], float(pick.get("to_bb") or 0.0), legal, rr, float(hand.bb_chips))
        return _clamp_chips(hand, "k" if "k" in legal else "c")


# ------------------------------------------------------------------ 6 scripted adversarial exploiters
class ScriptedAgent(ArenaAgent):
    """Parametric scripted adversarial exploiter working across both HU and 6/8-max."""

    def __init__(self, kind: str, seed: int = 20261205):
        self.kind = kind.lower()
        self.name = self.kind
        self.rng = random.Random(seed)

    def act(self, hand: NLHEHand, seat: int) -> dict[str, Any]:
        k = self.kind
        c1, c2 = hand.holes[seat]
        legal, rr = hand.legal_info()
        facing = max(0, hand.high_bet - hand.street_inv[seat])
        pot = max(hand.pot_chips, 1)
        pot_odds = facing / (pot + facing) if facing > 0 else 0.0
        u = self.rng.random()

        # ---- Call Station (sanity check: passive fish) ----
        if k == "call_station":
            if hand.street == 0:
                s = preflop_strength_score(c1, c2)
                if facing == 0:
                    return _clamp_chips(hand, "k")
                if s >= 0.28 or facing <= hand.bb_chips * 3:
                    return _clamp_chips(hand, "c")
                return _clamp_chips(hand, "f")
            return _clamp_chips(hand, "k" if "k" in legal else "c")

        # ---- Min-Donker (off-tree 15-25% OOP flop/turn leads) ----
        if k == "min_donker":
            if hand.street == 0:
                s = preflop_strength_score(c1, c2)
                if facing == 0:
                    return _clamp_chips(hand, "b", int(2.2 * hand.bb_chips)) if s >= 0.55 else _clamp_chips(hand, "k")
                if facing <= hand.bb_chips * 4 and s >= 0.34:
                    return _clamp_chips(hand, "c")
                if s >= 0.78:
                    return _bet_pot_frac(hand, seat, 0.8)
                return _clamp_chips(hand, "c" if s >= 0.60 else "f")
            eq = postflop_equity_est((c1, c2), hand.visible_board, self.rng, samples=20)
            if facing == 0:
                # Fire 15%-25% pot off-tree min-donks 75% of the time on flop/turn!
                if hand.street in (1, 2) and u < 0.75:
                    frac = 0.15 if u < 0.38 else 0.22
                    return _bet_pot_frac(hand, seat, frac)
                if eq >= 0.65:
                    return _bet_pot_frac(hand, seat, 0.25 if u < 0.5 else 0.65)
                return _clamp_chips(hand, "k")
            if eq >= pot_odds + 0.04:
                return _clamp_chips(hand, "c")
            return _clamp_chips(hand, "f")

        # ---- Over-3Bettor (35% preflop 3-bet + heavy flop/turn raise pressure) ----
        if k == "over_3bettor":
            if hand.street == 0:
                s = preflop_strength_score(c1, c2)
                if facing <= hand.bb_chips:
                    if s >= (0.38 if hand.num_players == 2 else 0.54):
                        return _clamp_chips(hand, "b", int(2.5 * hand.bb_chips))
                    return _clamp_chips(hand, "k" if "k" in legal else "f")
                if facing <= hand.bb_chips * 4.5:
                    # 3-bet aggressively (~35% HU, ~20% multiway) to 4.2x
                    thresh = 0.55 if hand.num_players == 2 else 0.68
                    if s >= thresh or (s >= 0.44 and u < 0.30):
                        return _clamp_chips(hand, "b", int(round(hand.high_bet * 4.2)))
                    if s >= 0.46:
                        return _clamp_chips(hand, "c")
                    return _clamp_chips(hand, "f")
                if s >= 0.84:
                    return _clamp_chips(hand, "b", None)  # jam premiums vs 4-bet+
                if s >= 0.72 and pot_odds < 0.38:
                    return _clamp_chips(hand, "c")
                return _clamp_chips(hand, "f")
            eq = postflop_equity_est((c1, c2), hand.visible_board, self.rng, samples=20)
            if facing == 0:
                if eq >= 0.58 or u < 0.45:
                    return _bet_pot_frac(hand, seat, 0.75 if eq >= 0.58 else 0.60)
                return _clamp_chips(hand, "k")
            if eq >= 0.74 or (hand.street <= 2 and eq >= 0.38 and u < 0.30):
                return _bet_pot_frac(hand, seat, 0.85)
            if eq >= pot_odds + 0.03:
                return _clamp_chips(hand, "c")
            return _clamp_chips(hand, "f")

        # ---- Trap-Heavy Slowplayer (checks/calls monsters Flop+Turn -> River overbet/jam!) ----
        if k == "trap_slowplayer":
            if hand.street == 0:
                s = preflop_strength_score(c1, c2)
                if facing <= hand.bb_chips:
                    if s >= 0.78 and u < 0.50:
                        return _clamp_chips(hand, "c" if "c" in legal else "k")  # trap limp!
                    if s >= (0.45 if hand.num_players == 2 else 0.58):
                        return _clamp_chips(hand, "b", int(2.5 * hand.bb_chips))
                    return _clamp_chips(hand, "k" if "k" in legal else "f")
                if s >= 0.82 and u < 0.65:
                    return _clamp_chips(hand, "c")  # flat-call AA/KK/QQ preflop trap!
                if s >= 0.82:
                    return _clamp_chips(hand, "b", int(round(hand.high_bet * 3.5)))
                if s >= (0.45 if hand.num_players == 2 else 0.58) and pot_odds < 0.36:
                    return _clamp_chips(hand, "c")
                return _clamp_chips(hand, "f")
            eq = postflop_equity_est((c1, c2), hand.visible_board, self.rng, samples=24)
            if hand.street in (1, 2):
                # Slowplay monsters (eq >= 0.72) 85% of the time on Flop & Turn!
                if eq >= 0.72 and u < 0.85:
                    return _clamp_chips(hand, "k" if "k" in legal else "c")
                if facing == 0:
                    if 0.55 <= eq < 0.72:
                        return _bet_pot_frac(hand, seat, 0.50)
                    return _clamp_chips(hand, "k")
                if eq >= pot_odds + 0.02:
                    return _clamp_chips(hand, "c")
                return _clamp_chips(hand, "f")
            # River: spring the trap with 180-250% overbet / jam!
            if eq >= 0.74:
                return _bet_pot_frac(hand, seat, 2.0 if u < 0.65 else 2.6)
            if facing == 0:
                if eq >= 0.56:
                    return _bet_pot_frac(hand, seat, 0.50)
                if eq < 0.25 and u < 0.18:
                    return _bet_pot_frac(hand, seat, 1.8)
                return _clamp_chips(hand, "k")
            if eq >= pot_odds + 0.05:
                return _clamp_chips(hand, "c")
            return _clamp_chips(hand, "f")

        # ---- 2x-3x Polarized Overbettor (Turn & River huge overbets) ----
        if k == "overbettor":
            if hand.street == 0:
                s = preflop_strength_score(c1, c2)
                if facing <= hand.bb_chips:
                    if s >= (0.42 if hand.num_players == 2 else 0.56):
                        return _clamp_chips(hand, "b", int(2.5 * hand.bb_chips))
                    return _clamp_chips(hand, "k" if "k" in legal else "f")
                if s >= 0.76 and facing <= hand.bb_chips * 5:
                    return _clamp_chips(hand, "b", int(round(hand.high_bet * 3.8)))
                if s >= 0.50 and pot_odds < 0.36:
                    return _clamp_chips(hand, "c")
                return _clamp_chips(hand, "f")
            eq = postflop_equity_est((c1, c2), hand.visible_board, self.rng, samples=20)
            if hand.street in (2, 3) and facing == 0:
                if eq >= 0.76 or (eq < 0.30 and u < 0.32):
                    return _bet_pot_frac(hand, seat, 2.25 if u < 0.55 else 3.0)
                return _clamp_chips(hand, "k")
            if facing == 0:
                if eq >= 0.62 or u < 0.30:
                    return _bet_pot_frac(hand, seat, 0.75)
                return _clamp_chips(hand, "k")
            if eq >= 0.80:
                return _bet_pot_frac(hand, seat, 2.0)
            if eq >= pot_odds + 0.04:
                return _clamp_chips(hand, "c")
            return _clamp_chips(hand, "f")

        # ---- Solid TAG baseline ----
        if hand.street == 0:
            s = preflop_strength_score(c1, c2)
            rfi_cut = 0.44 if hand.num_players == 2 else 0.60
            if facing <= hand.bb_chips:
                if s >= rfi_cut:
                    return _clamp_chips(hand, "b", int(2.5 * hand.bb_chips))
                return _clamp_chips(hand, "k" if "k" in legal else "f")
            if s >= 0.80 and facing <= hand.bb_chips * 6:
                return _clamp_chips(hand, "b", int(round(hand.high_bet * 3.2)))
            if s >= (0.48 if hand.num_players == 2 else 0.62) and pot_odds < 0.35:
                return _clamp_chips(hand, "c")
            return _clamp_chips(hand, "f")
        eq = postflop_equity_est((c1, c2), hand.visible_board, self.rng, samples=20)
        if facing == 0:
            if eq >= 0.64 or (hand.street == 1 and eq >= 0.42 and u < 0.35):
                return _bet_pot_frac(hand, seat, 0.60)
            return _clamp_chips(hand, "k")
        if eq >= 0.82:
            return _bet_pot_frac(hand, seat, 0.75)
        if eq >= pot_odds + 0.04:
            return _clamp_chips(hand, "c")
        return _clamp_chips(hand, "f")


def make_agent(
    spec: str,
    seed: int = 20261205,
    flop_engine: str = "auto",
    gtopen_port: int = 3742,
    threads: int = 8,
    flop_ms: int = 3000,
    turn_ms: int = 4000,
    river_ms: int = 2000,
    mw_ms: int = 3500,
) -> ArenaAgent:
    s = spec.strip().lower()
    if s in ("hu_m5", "hu_valuenet"):
        return HU200BotAgent(
            name=s,
            blueprint_path=DEFAULT_HU200_BP,
            buckets_file=DEFAULT_BUCKETS,
            flop_engine="valuenet",
            flop_time_ms=flop_ms,
            turn_time_ms=turn_ms,
            river_time_ms=river_ms,
            num_threads=threads,
            seed=seed,
            preflop_mode="auto",
        )
    if s == "hu_m3_gtopen":
        return HU200BotAgent(
            name="hu_m3_gtopen",
            blueprint_path=DEFAULT_HU200_BP,
            buckets_file=DEFAULT_BUCKETS,
            flop_engine="gtopen",
            flop_time_ms=flop_ms,
            turn_time_ms=turn_ms,
            river_time_ms=river_ms,
            num_threads=threads,
            gtopen_port=gtopen_port,
            seed=seed,
            preflop_mode="auto",
        )
    if s == "hu_v3":
        return HU200BotAgent(
            name="hu_v3",
            blueprint_path=DEFAULT_HU200_BP,
            buckets_file=DEFAULT_BUCKETS,
            flop_engine=flop_engine,
            flop_time_ms=flop_ms,
            turn_time_ms=turn_ms,
            river_time_ms=river_ms,
            num_threads=threads,
            gtopen_port=gtopen_port,
            seed=seed,
            preflop_mode="auto",
        )
    if s == "hu_m2":
        return HU200BotAgent(
            name="hu_m2",
            blueprint_path=DEFAULT_HU200_BP,
            buckets_file=DEFAULT_BUCKETS,
            flop_engine=flop_engine,
            flop_time_ms=flop_ms,
            turn_time_ms=turn_ms,
            river_time_ms=river_ms,
            num_threads=threads,
            gtopen_port=gtopen_port,
            seed=seed,
            preflop_mode="blueprint",
        )
    if s == "hu_v3_cpu":
        return HU200BotAgent(
            name="hu_v3_cpu",
            blueprint_path=DEFAULT_HU200_BP,
            buckets_file=DEFAULT_BUCKETS,
            flop_engine="v2",
            flop_time_ms=flop_ms,
            turn_time_ms=turn_ms,
            river_time_ms=river_ms,
            num_threads=threads,
            seed=seed,
            preflop_mode="auto",
        )
    if s == "hu_v2":
        return HU200BotAgent(
            name="hu_v2",
            blueprint_path=_LEGACY_HU200_BP,
            buckets_file=_LEGACY_BUCKETS,
            flop_engine=flop_engine,
            flop_time_ms=flop_ms,
            turn_time_ms=turn_ms,
            river_time_ms=river_ms,
            num_threads=threads,
            gtopen_port=gtopen_port + 1,
            seed=seed,
            preflop_mode="blueprint",
        )
    if s == "mw_live":
        return MultiwayLiveAgent(
            name="mw_live",
            postflop_time_ms=mw_ms,
            num_threads=threads,
            seed=seed,
            preflop_mode="auto",
        )
    if s == "mw_m3":
        return MultiwayLiveAgent(
            name="mw_m3",
            blueprint_path=_CASH6_BP if os.path.isfile(_CASH6_BP) else None,
            buckets_file=_CASH6_BUCKETS if os.path.isfile(_CASH6_BUCKETS) else None,
            postflop_time_ms=mw_ms,
            num_threads=threads,
            seed=seed,
            preflop_mode="auto",
        )
    if s == "mw_cash_bp":
        return MultiwayLiveAgent(
            name="mw_cash_bp",
            blueprint_path=_CASH6_BP if os.path.isfile(_CASH6_BP) else None,
            buckets_file=_CASH6_BUCKETS if os.path.isfile(_CASH6_BUCKETS) else None,
            postflop_time_ms=mw_ms,
            num_threads=threads,
            seed=seed,
            preflop_mode="blueprint",
        )
    if s == "mw_legacy_m2":
        return MultiwayLiveAgent(
            name="mw_legacy_m2",
            blueprint_path=_LEGACY_8MAX_BP if os.path.isfile(_LEGACY_8MAX_BP) else None,
            buckets_file=_CASH6_BUCKETS if os.path.isfile(_CASH6_BUCKETS) else None,
            postflop_time_ms=mw_ms,
            num_threads=threads,
            seed=seed,
            preflop_mode="blueprint",
        )
    if s in ("min_donker", "over_3bettor", "trap_slowplayer", "overbettor", "call_station", "tag"):
        return ScriptedAgent(s, seed=seed)
    raise ValueError(f"unknown arena agent spec: {spec!r}")


# ------------------------------------------------------------------ duplicate & rotated arena runner
def run_arena(
    agents: list[ArenaAgent],
    deals: int = 20,
    stacks_bb: list[float] | None = None,
    stack_bb: float = 200.0,
    sb_chips: int = 50,
    bb_chips: int = 100,
    ante_bb: float = 0.0,
    rake_pct: float = 0.0,
    rake_cap_bb: float = 0.0,
    rotate: bool = True,
    seed: int = 20261205,
    jsonl_path: str | None = None,
    out_path: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run an offline duplicate (2-seat) or full cyclic rotated (`N`-seat) match across `deals`."""
    n = len(agents)
    assert 2 <= n <= 8
    stacks_list = list(stacks_bb) if stacks_bb is not None else [stack_bb] * n
    assert len(stacks_list) == n
    stacks_chips = [int(round(x * bb_chips)) for x in stacks_list]
    ante_chips = int(round(ante_bb * bb_chips))
    rake_cap_chips = int(round(rake_cap_bb * bb_chips))

    t_start = time.time()
    rng = random.Random(seed)
    for a in agents:
        a.start()

    log_f = None
    if jsonl_path:
        os.makedirs(os.path.dirname(os.path.abspath(jsonl_path)), exist_ok=True)
        log_f = open(jsonl_path, "w", encoding="utf-8")

    deal_agent_means: list[list[float]] = []
    deal_rakes_bb: list[float] = []
    agent_lats: list[list[float]] = [[] for _ in range(n)]
    agent_illegal = [0] * n
    hands_played = 0
    saw_flop_cnt = 0
    hid = 1

    try:
        for d in range(1, deals + 1):
            holes, board5 = deal_deck(rng, n)
            rotations = range(n) if rotate else range(1)
            agent_sum = [0.0] * n
            rake_sum = 0.0
            rot_cnt = 0

            for rot in rotations:
                # seat `s` is occupied by agent `(s + rot) % n`; stacks stay anchored to seat `s`
                seat_to_agent = [(s + rot) % n for s in range(n)]
                hand = NLHEHand(
                    hand_id=hid,
                    num_players=n,
                    stacks_init=stacks_chips,
                    holes=holes,
                    board5=board5,
                    sb_chips=sb_chips,
                    bb_chips=bb_chips,
                    ante_chips=ante_chips,
                    rake_pct=rake_pct,
                    rake_cap_chips=rake_cap_chips,
                )
                hid += 1

                while not hand.finished and hand.to_act is not None:
                    seat = hand.to_act
                    ag_idx = seat_to_agent[seat]
                    ag = agents[ag_idx]
                    t0 = time.perf_counter()
                    move = ag.act(hand, seat)
                    agent_lats[ag_idx].append((time.perf_counter() - t0) * 1000.0)
                    try:
                        hand.apply(move["action"], move.get("amount"))
                    except ValueError:
                        agent_illegal[ag_idx] += 1
                        legal, _ = hand.legal_info()
                        hand.apply("k" if "k" in legal else ("c" if "c" in legal else legal[0]), None)

                # Strict chip conservation invariant on EVERY hand
                chk = abs(sum(hand.net_chips) + hand.rake_chips)
                if chk > 1e-4:
                    raise AssertionError(
                        f"chip conservation violated on hand {hand.hand_id}: "
                        f"sum(net)={sum(hand.net_chips)}, rake={hand.rake_chips}"
                    )

                net_bb = hand.net_bb()
                rake_bb = hand.rake_chips / bb_chips
                for s in range(n):
                    agent_sum[seat_to_agent[s]] += net_bb[s]
                rake_sum += rake_bb
                hands_played += 1
                rot_cnt += 1
                if hand.saw_flop:
                    saw_flop_cnt += 1

                if log_f is not None:
                    log_f.write(json.dumps({
                        "hand_id": hand.hand_id,
                        "deal": d,
                        "rot": rot,
                        "seat_agents": [agents[i].name for i in seat_to_agent],
                        "net_bb": [round(x, 4) for x in net_bb],
                        "rake_bb": round(rake_bb, 4),
                        "saw_flop": hand.saw_flop,
                        "pot_bb": round(hand.pot_bb, 2),
                        "history": hand.acpc_history,
                    }) + "\n")

            deal_agent_means.append([x / rot_cnt for x in agent_sum])
            deal_rakes_bb.append(rake_sum / rot_cnt)

            if verbose and (d % max(1, deals // 5) == 0 or d == deals):
                m0 = statistics.mean(r[0] for r in deal_agent_means) * 100.0
                se0 = (
                    (statistics.stdev(r[0] for r in deal_agent_means) / math.sqrt(len(deal_agent_means))) * 100.0
                    if len(deal_agent_means) >= 2
                    else 0.0
                )
                print(
                    f"  [Arena deal {d:3d}/{deals} ({hands_played} hands)] "
                    f"{agents[0].name}: {m0:+7.2f} +/- {se0:5.2f} bb/100 ({time.time() - t_start:.1f}s)",
                    flush=True,
                )
    finally:
        if log_f is not None:
            log_f.close()
        for a in agents:
            a.close()

    def _pctl(arr: list[float], q: float) -> float:
        if not arr:
            return 0.0
        s = sorted(arr)
        i = (len(s) - 1) * q / 100.0
        lo = int(math.floor(i))
        hi = min(len(s) - 1, lo + 1)
        return s[lo] + (i - lo) * (s[hi] - s[lo])

    results = []
    mean_rake_bb100 = statistics.mean(deal_rakes_bb) * 100.0 if deal_rakes_bb else 0.0
    for i, ag in enumerate(agents):
        vals = [r[i] for r in deal_agent_means]
        mean_bb100 = statistics.mean(vals) * 100.0 if vals else 0.0
        se_bb100 = (
            (statistics.stdev(vals) / math.sqrt(len(vals))) * 100.0
            if len(vals) >= 2
            else 0.0
        )
        results.append({
            "seat_index": i,
            "agent": ag.name,
            "bb_per_100": round(mean_bb100, 2),
            "se_bb_per_100": round(se_bb100, 2),
            "decisions": len(agent_lats[i]),
            "p50_ms": round(_pctl(agent_lats[i], 50), 1),
            "p95_ms": round(_pctl(agent_lats[i], 95), 1),
            "max_ms": round(max(agent_lats[i]), 1) if agent_lats[i] else 0.0,
            "illegal_actions": agent_illegal[i],
        })

    report = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_secs": round(time.time() - t_start, 2),
        "config": {
            "num_players": n,
            "deals": deals,
            "hands": hands_played,
            "rotate": rotate,
            "stacks_bb": stacks_list,
            "ante_bb": ante_bb,
            "rake_pct": rake_pct,
            "rake_cap_bb": rake_cap_bb,
            "seed": seed,
        },
        "saw_flop_pct": round(100.0 * saw_flop_cnt / max(hands_played, 1), 1),
        "avg_table_rake_bb100": round(mean_rake_bb100, 2),
        "results": results,
    }
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    if verbose:
        print(
            f"\n=== OFFLINE ARENA ({n}-max, {hands_played} hands, "
            f"rake={rake_pct * 100:.1f}%/{rake_cap_bb:g}bb, avg_rake={mean_rake_bb100:.2f} bb/100) ===",
            flush=True,
        )
        for r in results:
            print(
                f"  {r['agent']:16s}: {r['bb_per_100']:+8.2f} +/- {r['se_bb_per_100']:6.2f} bb/100 | "
                f"p50={r['p50_ms']:5.1f}ms p95={r['p95_ms']:6.1f}ms max={r['max_ms']:6.1f}ms "
                f"illegal={r['illegal_actions']}",
                flush=True,
            )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Milestone 1 Offline Duplicate HU & Rotated Multiway Arena")
    ap.add_argument("--players", type=int, default=2, choices=range(2, 9))
    ap.add_argument("--agents", required=True, help="Comma-separated agent names (length == --players)")
    ap.add_argument("--deals", type=int, default=20, help="Duplicate/rotated deals (hands = deals * players)")
    ap.add_argument("--stack", type=float, default=200.0, help="Uniform starting stack in BB")
    ap.add_argument("--stacks", default=None, help="Optional comma-separated unequal stacks in BB (e.g. 100,45,135,80,100,62)")
    ap.add_argument("--ante", type=float, default=0.0)
    ap.add_argument("--rake-pct", type=float, default=0.0, help="Cash rake percent (e.g. 5 for 5%%)")
    ap.add_argument("--rake-cap", type=float, default=0.0, help="Cash rake cap in BB (e.g. 3)")
    ap.add_argument("--no-rotate", action="store_true")
    ap.add_argument("--flop-engine", default="auto", choices=["auto", "valuenet", "gtopen", "v2"])
    ap.add_argument("--gtopen-port", type=int, default=3742)
    ap.add_argument("--flop-ms", type=int, default=3000)
    ap.add_argument("--turn-ms", type=int, default=4000)
    ap.add_argument("--river-ms", type=int, default=2000)
    ap.add_argument("--mw-ms", type=int, default=3500)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--jsonl", default=None, help="Optional JSONL hand log output")
    ap.add_argument("--out", default=None, help="Optional JSON summary output")
    args = ap.parse_args(argv)

    specs = [s.strip() for s in args.agents.split(",") if s.strip()]
    if len(specs) != args.players:
        raise SystemExit(f"--agents needs {args.players} names, got {len(specs)}")
    stacks_bb = [float(x) for x in args.stacks.split(",")] if args.stacks else None
    agents = [
        make_agent(
            spec,
            seed=args.seed + i * 101,
            flop_engine=args.flop_engine,
            gtopen_port=args.gtopen_port + i,
            threads=args.threads,
            flop_ms=args.flop_ms,
            turn_ms=args.turn_ms,
            river_ms=args.river_ms,
            mw_ms=args.mw_ms,
        )
        for i, spec in enumerate(specs)
    ]
    run_arena(
        agents=agents,
        deals=args.deals,
        stacks_bb=stacks_bb,
        stack_bb=args.stack,
        ante_bb=args.ante,
        rake_pct=args.rake_pct / 100.0 if args.rake_pct > 1.0 else args.rake_pct,
        rake_cap_bb=args.rake_cap,
        rotate=not args.no_rotate,
        seed=args.seed,
        jsonl_path=args.jsonl,
        out_path=args.out,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
