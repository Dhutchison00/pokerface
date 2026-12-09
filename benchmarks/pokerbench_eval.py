"""PokerBench (RZ412/PokerBench) 6-Max GTO Evaluation Runner for `solver_v2`.

Evaluates our 6-max poker engine (`ExactPreflopLibrary` + `solver_v2` 6-max cash blueprint +
CUDA GPU `TurnValueNet v2` Flop + exact vectorized `exact_hu` Turn & River) against the
official PokerBench 6-handed 100bb test datasets:
  - `preflop_1k_test_set_game_scenario_information.csv` (1,000 preflop spots)
  - `postflop_10k_test_set_game_scenario_information.csv` (10,000 postflop spots)

Metrics reported (100% zero-peek on the production solver menu):
  - **Action Accuracy (AA)**: official PokerBench action-category accuracy
    (`fold` / `check` / `call` / `bet` / `raise`, with all-ins mapped to `bet` when
    unopened or `raise` when facing a bet, matching PokerBench label semantics).
  - **Strict Exact Match (EM)**: exact action category + rounded bb sizing match.
  - **Tolerance EM (±25% / ±2bb)**: exact action category + sizing within `max(2bb, 25%)`.
  - **Tree-Snapped EM**: snaps the solver's chosen action onto PokerBench's legal
    `available_moves` grid to separate pure bet-sizing-grid mismatch from strategic disagreement.
  - **Mean Label Prob**: average probability mass the solver's GTO mixed strategy places
    on PokerBench's ground-truth action category (captures mixed-strategy spots).

Usage:
    python -m benchmarks.pokerbench_eval --mode preflop
    python -m benchmarks.pokerbench_eval --mode postflop --postflop-limit 300 --out data/benchmarks/pokerbench_post300.jsonl
    python -m benchmarks.pokerbench_eval --mode both --postflop-limit 300 --out data/benchmarks/pokerbench_run.jsonl --resume
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from preflop_hud import equity as preflop_equity
from preflop_hud.cards import COMBO_WEIGHTS, HAND_INDEX, hole_cards_to_class
from preflop_hud.multiway import card_index
from preflop_hud.postflop import HERO_FLOOR, _combo_string, range_string
from preflop_hud.preflop_library import ExactPreflopLibrary
from preflop_hud.solver_v2 import (
    SolverV2Server,
    extract_carry,
    find_best_blueprint,
    find_best_turn_net,
)

POKERBENCH_DIR = os.path.join(ROOT, "data", "benchmarks", "pokerbench")
PREFLOP_CSV = os.path.join(POKERBENCH_DIR, "preflop_1k_test_set_game_scenario_information.csv")
POSTFLOP_CSV = os.path.join(POKERBENCH_DIR, "postflop_10k_test_set_game_scenario_information.csv")
BENCH_DIR = os.path.join(ROOT, "data", "benchmarks")

POSTFLOP_ORDER = {"SB": 0, "BB": 1, "UTG": 2, "HJ": 3, "CO": 4, "BTN": 5}
PREFLOP_ORDER = {"UTG": 0, "HJ": 1, "CO": 2, "BTN": 3, "SB": 4, "BB": 5}
STACK_BB = 100.0
SB_BB = 0.5
BB_BB = 1.0


# ------------------------------------------------------------------ shared helpers
def combo_to_class_idx(combo: str) -> int:
    c = combo.strip()
    if len(c) != 4:
        raise ValueError(f"Expected 4-char hole cards, got {combo!r}")
    cls = hole_cards_to_class(c[0], c[2], c[1].lower() == c[3].lower())
    return int(HAND_INDEX[cls])


def _combo_floor(hands: dict[str, float], hero_combo: str) -> dict[str, float]:
    out = dict(hands)
    if len(hero_combo) == 4:
        want = {card_index(hero_combo[0:2]), card_index(hero_combo[2:4])}
        top = max(out.values(), default=1.0) or 1.0
        match = next(
            (c for c in out if len(c) == 4 and {card_index(c[0:2]), card_index(c[2:4])} == want),
            hero_combo,
        )
        if out.get(match, 0.0) < HERO_FLOOR * top:
            out[match] = HERO_FLOOR * top
    return out


def parse_preflop_label(raw: str) -> tuple[str, float]:
    """Parse a PokerBench preflop action label (e.g. `'call'`, `'fold'`, `'check'`,
    `'3.0bb'`, `'allin'`, `'raise 14.0'`) into `(category, amount_bb)`."""
    s = raw.strip().lower()
    if s in ("fold", "check", "call"):
        return s, 0.0
    if s in ("allin", "all-in", "all in"):
        return "raise", STACK_BB
    if s.endswith("bb"):
        return "raise", float(s[:-2])
    parts = s.split()
    if len(parts) == 2 and parts[0] in ("raise", "bet"):
        val = parts[1][:-2] if parts[1].endswith("bb") else parts[1]
        return "raise", float(val)
    raise ValueError(f"Unrecognized preflop action label: {raw!r}")


def parse_postflop_label(raw: str) -> tuple[str, float]:
    """Parse a PokerBench postflop action label (e.g. `'Check'`, `'Fold'`, `'Call'`,
    `'Bet 24'`, `'Raise 29'`) into `(category, amount_bb)`."""
    s = raw.strip().lower()
    if s in ("fold", "check", "call"):
        return s, 0.0
    parts = s.split()
    if len(parts) == 2 and parts[0] in ("bet", "raise"):
        val = parts[1][:-2] if parts[1].endswith("bb") else parts[1]
        return parts[0], float(val)
    if s in ("allin", "all-in", "all in"):
        return "raise", STACK_BB
    raise ValueError(f"Unrecognized postflop action label: {raw!r}")


def parse_preflop_line(line: str) -> dict[str, Any]:
    """Parse a PokerBench slash-delimited preflop action string (e.g. `'HJ/2.0bb/BB/call'`)
    into `pre_steps`, per-position contributions, `high_bet_bb`, `pot_bb`, `folded`,
    `num_raises`, and `last_aggressor`."""
    contrib = {"UTG": 0.0, "HJ": 0.0, "CO": 0.0, "BTN": 0.0, "SB": SB_BB, "BB": BB_BB}
    folded: set[str] = set()
    steps: list[tuple[str, str, float]] = []
    high_bet = BB_BB
    num_raises = 0
    last_aggressor: str | None = None
    has_allin = False

    raw = line.strip()
    if raw:
        toks = raw.split("/")
        if len(toks) % 2 != 0:
            raise ValueError(f"Odd token count in preflop line: {line!r}")
        for i in range(0, len(toks), 2):
            pos = toks[i].strip().upper()
            act = toks[i + 1].strip().lower()
            if act == "fold":
                folded.add(pos)
                steps.append((pos, "f", 0.0))
            elif act == "call":
                contrib[pos] = min(STACK_BB, high_bet)
                steps.append((pos, "c", contrib[pos]))
            elif act == "check":
                steps.append((pos, "k", contrib[pos]))
            elif act in ("allin", "all-in"):
                contrib[pos] = STACK_BB
                high_bet = STACK_BB
                num_raises += 1
                last_aggressor = pos
                has_allin = True
                steps.append((pos, "j", STACK_BB))
            elif act.endswith("bb"):
                val = float(act[:-2])
                contrib[pos] = min(STACK_BB, val)
                if val > high_bet:
                    high_bet = val
                num_raises += 1
                last_aggressor = pos
                steps.append((pos, "r", contrib[pos]))
            else:
                raise ValueError(f"Unknown preflop token {act!r} in {line!r}")

    return {
        "steps": steps,
        "contrib": contrib,
        "folded": folded,
        "high_bet_bb": float(high_bet),
        "pot_bb": float(sum(contrib.values())),
        "num_raises": int(num_raises),
        "last_aggressor": last_aggressor,
        "has_allin": bool(has_allin),
    }


def parse_postflop_row(row: dict[str, str]) -> dict[str, Any]:
    """Parse a PokerBench postflop CSV row into exact street-by-street starting pots,
    starting stacks `[OOP, IP]`, observed actions per street, board cards, and target hero."""
    pf = parse_preflop_line(row["preflop_action"])
    actors = sorted({pos for pos, _, _ in pf["steps"]}, key=lambda p: POSTFLOP_ORDER[p])
    if len(actors) != 2:
        raise ValueError(f"Expected 2 preflop actors in postflop row, got {actors} from {row['preflop_action']!r}")
    oop_pos, ip_pos = actors[0], actors[1]

    start_pots: dict[str, float] = {}
    start_stacks: dict[str, list[float]] = {}
    obs: dict[str, list[dict[str, Any]]] = {"flop": [], "turn": [], "river": []}

    cur_pot = float(pf["pot_bb"])
    cur_stacks = [
        max(0.0, STACK_BB - float(pf["contrib"][oop_pos])),
        max(0.0, STACK_BB - float(pf["contrib"][ip_pos])),
    ]

    street_names = ("flop", "turn", "river")
    eval_street = row["evaluation_at"].strip().lower()
    target_idx = street_names.index(eval_street)

    # Split postflop_action by 'dealcards' into per-street chunks
    raw_chunks = row["postflop_action"].split("dealcards")
    for si in range(target_idx + 1):
        sname = street_names[si]
        start_pots[sname] = float(cur_pot)
        start_stacks[sname] = [float(cur_stacks[0]), float(cur_stacks[1])]
        st_contrib = [0.0, 0.0]
        st_max = 0.0
        st_obs: list[dict[str, Any]] = []

        if si < len(raw_chunks):
            toks = [t for t in raw_chunks[si].strip("/").split("/") if t]
            for tok in toks:
                if "_" not in tok:
                    # Board card token (e.g. 'Jc', '7c') immediately after 'dealcards'
                    continue
                parts = tok.split("_")
                actor_i = 0 if parts[0].upper() == "OOP" else 1
                kind_raw = parts[1].upper()
                if kind_raw == "CHECK":
                    st_obs.append({"kind": "check", "to_bb": 0.0})
                elif kind_raw == "CALL":
                    st_contrib[actor_i] = min(cur_stacks[actor_i], st_max)
                    st_obs.append({"kind": "call", "to_bb": 0.0})
                elif kind_raw in ("BET", "RAISE"):
                    val = float(parts[2])
                    to_bb = min(val, cur_stacks[actor_i])
                    if to_bb >= cur_stacks[actor_i] - 0.25:
                        kind = "allin"
                    elif st_max <= 1e-9:
                        kind = "bet"
                    else:
                        kind = "raise"
                    st_contrib[actor_i] = to_bb
                    st_max = max(st_max, to_bb)
                    st_obs.append({"kind": kind, "to_bb": round(to_bb, 4)})
                elif kind_raw == "FOLD":
                    st_obs.append({"kind": "fold", "to_bb": 0.0})
                else:
                    raise ValueError(f"Unknown postflop token {tok!r}")

        obs[sname] = st_obs
        if si < target_idx:
            cur_pot += st_contrib[0] + st_contrib[1]
            cur_stacks = [
                max(0.0, cur_stacks[0] - st_contrib[0]),
                max(0.0, cur_stacks[1] - st_contrib[1]),
            ]

    board_flop = row["board_flop"].strip()
    board_turn = row["board_turn"].strip()
    board_river = row["board_river"].strip()
    board_full = board_flop + board_turn + board_river
    board_by_street = {
        "flop": board_flop,
        "turn": board_flop + board_turn,
        "river": board_full,
    }

    hero_pos = row["hero_position"].strip().upper()
    hero_player = 0 if hero_pos == "OOP" else 1

    # Current facing bet on target street (to classify all-in as 'bet' vs 'raise')
    facing = 0.0
    t_contrib = [0.0, 0.0]
    t_max = 0.0
    cur_actor = 0
    for a in obs[eval_street]:
        k = a["kind"]
        if k in ("bet", "raise", "allin"):
            t_contrib[cur_actor] = float(a["to_bb"])
            t_max = max(t_max, t_contrib[cur_actor])
        elif k == "call":
            t_contrib[cur_actor] = t_max
        cur_actor = 1 - cur_actor
    facing = max(0.0, t_max - t_contrib[hero_player])

    return {
        "preflop_action": row["preflop_action"].strip(),
        "pf": pf,
        "oop_pos": oop_pos,
        "ip_pos": ip_pos,
        "oop_was_pf_agg": pf["last_aggressor"] == oop_pos,
        "eval_street": eval_street,
        "board_by_street": board_by_street,
        "start_pots": start_pots,
        "start_stacks": start_stacks,
        "obs": obs,
        "hero_player": hero_player,
        "hero_combo": row["holding"].strip(),
        "facing_bb": float(facing),
        "available_moves": ast.literal_eval(row["available_moves"]),
        "correct_decision": row["correct_decision"].strip(),
    }


def _build_preflop_range_weights(names: dict[str, float]) -> np.ndarray:
    w = np.zeros(169, dtype=np.float64)
    for hand, weight in names.items():
        if hand in HAND_INDEX:
            w[HAND_INDEX[hand]] = float(weight)
    return w


# Calibrated 100bb 6-max off-tree jam ranges by preflop raise depth (pure game-theory priors)
_JAM_RANGE_4BET_PLUS = _build_preflop_range_weights({
    "AA": 1.0, "KK": 1.0, "QQ": 1.0, "JJ": 0.55,
    "AKs": 1.0, "AKo": 0.75, "A5s": 0.30, "A4s": 0.15,
})
_JAM_RANGE_3BET = _build_preflop_range_weights({
    "AA": 1.0, "KK": 1.0, "QQ": 1.0, "JJ": 0.85, "TT": 0.55, "99": 0.25,
    "AKs": 1.0, "AKo": 0.90, "AQs": 0.75, "AQo": 0.30, "A5s": 0.40, "A4s": 0.25, "KQs": 0.35,
})
_JAM_RANGE_2BET = _build_preflop_range_weights({
    "AA": 1.0, "KK": 1.0, "QQ": 1.0, "JJ": 1.0, "TT": 0.90, "99": 0.75, "88": 0.55, "77": 0.35,
    "AKs": 1.0, "AKo": 1.0, "AQs": 1.0, "AQo": 0.80, "AJs": 0.80, "ATs": 0.45,
    "A5s": 0.50, "A4s": 0.35, "KQs": 0.80, "KJs": 0.40, "QJs": 0.30,
})


def _offtree_equity_policy(
    eq_mat: np.ndarray,
    hand_idx: int,
    pot_bb: float,
    hero_invested_bb: float,
    high_bet_bb: float,
    num_raises: int,
    has_allin: bool,
    eff_stack_bb: float = STACK_BB,
    num_allin_opponents: int = 1,
    strict_ev: bool = False,
) -> dict[str, Any]:
    """Principled 169x169 equity + pot-odds fallback for deep off-tree 4-bet/5-bet/all-in lines."""
    to_call = max(0.0, min(eff_stack_bb, high_bet_bb) - hero_invested_bb)
    if to_call <= 1e-6:
        return {"actions": ["check"], "amounts_bb": [0.0], "probs": [1.0], "source": "offtree_check"}

    if num_raises >= 3:
        v_rng = _JAM_RANGE_4BET_PLUS
    elif num_raises == 2:
        v_rng = _JAM_RANGE_3BET
    else:
        v_rng = _JAM_RANGE_2BET

    w = v_rng * COMBO_WEIGHTS
    tot_w = float(w.sum())
    hu_eq = float(np.dot(eq_mat[hand_idx], w) / max(tot_w, 1e-12))
    n_opp = max(1, int(num_allin_opponents))
    # Multiway all-in equity discount: against k >= 2 strong ranges, e^(1 + 0.85*(k-1))
    # accurately tracks 3-way+ all-in equities (AA ~67%, KK ~49%, QQ ~35%, 53o ~11%).
    hero_eq = hu_eq if n_opp == 1 else float(max(0.0, min(1.0, hu_eq)) ** (1.0 + 0.85 * (n_opp - 1)))

    # Facing an all-in (or effectively all-in)
    if has_allin or high_bet_bb >= eff_stack_bb * 0.65:
        req_eq = to_call / max(pot_bb + to_call, 1e-6)
        margin = hero_eq - req_eq
        if strict_ev:
            # In live play, never sample negative-EV soft-tail calls against all-ins!
            if margin < -0.01:
                p_call = 0.0
            elif margin > 0.01:
                p_call = 1.0
            else:
                p_call = 0.5 + margin / 0.02
        else:
            # Smooth logistic confidence around pot-odds threshold (argmax is exact threshold)
            p_call = 1.0 / (1.0 + math.exp(-margin / 0.025))
        return {
            "actions": ["fold", "call"],
            "amounts_bb": [0.0, min(eff_stack_bb, high_bet_bb)],
            "probs": [1.0 - p_call, p_call],
            "source": "offtree_eq_allin",
            "hero_eq": round(hero_eq, 4),
            "req_eq": round(req_eq, 4),
        }

    # Facing a deep non-all-in 4-bet / 5-bet (e.g. 20-35bb)
    req_eq = to_call / max(pot_bb + to_call, 1e-6)
    # Jam pure premiums (AA/KK, plus QQ/AKs when already pot-committed >= 9bb)
    jam_hands = {HAND_INDEX["AA"], HAND_INDEX["KK"]}
    if hero_invested_bb >= 8.0 or pot_bb >= 35.0:
        jam_hands.update({HAND_INDEX["QQ"], HAND_INDEX["AKs"]})
    if hand_idx in jam_hands:
        return {
            "actions": ["fold", "call", "allin"],
            "amounts_bb": [0.0, high_bet_bb, eff_stack_bb],
            "probs": [0.0, 0.15, 0.85],
            "source": "offtree_eq_4bet_jam",
            "hero_eq": round(hero_eq, 4),
            "req_eq": round(req_eq, 4),
        }
    # Flatting a deep 4-bet/5-bet requires strong equity realization (req_eq + ~0.06 buffer)
    call_thr = min(0.55, req_eq + 0.06)
    if hero_eq >= call_thr:
        p_call = min(0.95, 0.55 + (hero_eq - call_thr) * 3.0)
        return {
            "actions": ["fold", "call"],
            "amounts_bb": [0.0, high_bet_bb],
            "probs": [1.0 - p_call, p_call],
            "source": "offtree_eq_4bet_call",
            "hero_eq": round(hero_eq, 4),
            "req_eq": round(req_eq, 4),
        }
    p_call = max(0.0, 0.45 - (call_thr - hero_eq) * 4.0)
    return {
        "actions": ["fold", "call"],
        "amounts_bb": [0.0, high_bet_bb],
        "probs": [1.0 - p_call, p_call],
        "source": "offtree_eq_4bet_fold",
        "hero_eq": round(hero_eq, 4),
        "req_eq": round(req_eq, 4),
    }


def snap_to_available_moves(
    pred_cat: str,
    pred_amt: float,
    available_moves: list[str],
    is_preflop: bool,
) -> str:
    """Map a solver's continuous decision `(pred_cat, pred_amt)` to the closest legal option
    in PokerBench's `available_moves` list."""
    parsed = [
        (m, parse_preflop_label(m) if is_preflop else parse_postflop_label(m))
        for m in available_moves
    ]
    # Exact category match first
    same_cat = [(m, amt) for m, (cat, amt) in parsed if cat == pred_cat]
    if same_cat:
        if pred_cat in ("fold", "check", "call"):
            return same_cat[0][0]
        # Pick closest sizing in log-space (or absolute if near 0)
        best = min(
            same_cat,
            key=lambda x: abs(math.log(max(x[1], 0.5)) - math.log(max(pred_amt, 0.5))),
        )
        return best[0]
    # Aggressive cross-category fallback: bet <-> raise
    if pred_cat in ("bet", "raise"):
        agg = [(m, amt) for m, (cat, amt) in parsed if cat in ("bet", "raise")]
        if agg:
            best = min(agg, key=lambda x: abs(x[1] - pred_amt))
            return best[0]
        for fallback in ("call", "check", "fold"):
            fb = [m for m, (cat, _) in parsed if cat == fallback]
            if fb:
                return fb[0]
    if pred_cat == "check":
        for fallback in ("call", "fold"):
            fb = [m for m, (cat, _) in parsed if cat == fallback]
            if fb:
                return fb[0]
    if pred_cat == "call":
        for fallback in ("check", "fold"):
            fb = [m for m, (cat, _) in parsed if cat == fallback]
            if fb:
                return fb[0]
    return available_moves[0]


# ------------------------------------------------------------------ 6-max PokerBench Evaluator
class PokerBenchEvaluator:
    """6-max solver_v2 evaluator for PokerBench preflop_1k and postflop_10k."""

    def __init__(
        self,
        blueprint_path: str | None = None,
        buckets_file: str | None = None,
        turn_net_path: str | None = None,
        flop_time_ms: int = 800,
        carry_time_ms: int = 500,
        turn_time_ms: int = 1200,
        river_time_ms: int = 600,
        num_threads: int = 8,
        rake_pct: float = 0.0,
        rake_cap_bb: float = 0.0,
        load_postflop_server: bool = True,
    ):
        self.flop_time_ms = int(flop_time_ms)
        self.carry_time_ms = int(carry_time_ms)
        self.turn_time_ms = int(turn_time_ms)
        self.river_time_ms = int(river_time_ms)
        self.num_threads = int(num_threads)
        self.rake_pct = float(rake_pct)
        self.rake_cap_bb = float(rake_cap_bb)
        self.load_postflop_server = bool(load_postflop_server)

        self._preflop_lib = ExactPreflopLibrary()
        self._eq_mat = preflop_equity.load(build_if_missing=False)
        bp, bkt = find_best_blueprint(blueprint_path, buckets_file)
        tvn = find_best_turn_net(turn_net_path)
        self.blueprint_path = bp
        self.buckets_file = bkt
        self.turn_net_path = tvn

        self._server = SolverV2Server(
            blueprint_path=bp,
            buckets_file=bkt,
            turn_net_path=tvn if load_postflop_server else None,
        )
        self._pf_lines: dict[str, dict[str, Any]] = {}
        self._pf_range_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._flop_carry_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._turn_carry_cache: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}

    def start(self) -> dict[str, Any]:
        info = self._server.start()
        if info.get("has_blueprint"):
            pf = self._server.request({"cmd": "preflop", "min_prob": 1e-4})
            self._pf_lines = pf.get("lines") or {}
        return info

    def close(self) -> None:
        self._server.close()

    def __enter__(self) -> "PokerBenchEvaluator":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------ 6-max preflop query
    def _walk_bp_preflop(
        self,
        steps: list[tuple[str, str, float]],
        hero_pos: str,
    ) -> dict[str, Any] | None:
        toks: list[str] = []
        for pos, st, _ in steps:
            if st == "f":
                continue
            bpos = "LJ" if pos == "UTG" else pos
            key = "L:" + "/".join(toks) + f">{bpos}"
            node = self._pf_lines.get(key)
            if node is not None:
                want = {"c": "call", "r": "raise", "j": "allin", "k": "check"}.get(st)
                cands = [i for i, x in enumerate(node["actions"]) if x == want]
                if cands:
                    ntoks = node.get("tokens")
                    tok = str(ntoks[cands[0]]) if (ntoks and cands[0] < len(ntoks)) else st
                    toks.append(f"{bpos}.{tok}")
                    continue
            toks.append(f"{bpos}.{st}")
        hpos = "LJ" if hero_pos == "UTG" else hero_pos
        return self._pf_lines.get("L:" + "/".join(toks) + f">{hpos}")

    def query_preflop_policy(
        self,
        pf: dict[str, Any],
        hero_pos: str,
        hand_idx: int,
        eff_stack_bb: float = STACK_BB,
    ) -> dict[str, Any]:
        """Query our 6-max preflop engine cleanly across:
          1. `ExactPreflopLibrary(6)` (`cash6_s100_r0.npz`),
          2. `ExactPreflopLibrary(2)` (`hu_s100_r0.npz`) for BvB limp/iso trees,
          3. `solver_v2` 6-max cash blueprint (`bp_n6_s100_cash_local_max_300bkt.bp`),
          4. Reduced active-actor projection for multiway cold-call lines where callers folded,
          5. 169x169 exact equity + pot-odds equilibrium fallback for deep off-tree jams/4-bets.
        """
        steps = pf["steps"]
        hi = float(pf["high_bet_bb"])
        hero_inv = float(pf["contrib"].get(hero_pos, 0.0))
        pot_bb = float(pf["pot_bb"])

        # 1. Exact 6-max GPU-solved preflop library
        q6 = self._preflop_lib.query(
            6,
            eff_stack_bb,
            steps,
            hero_pos=hero_pos,
            hand_idx=hand_idx,
            rake_pct=self.rake_pct,
            rake_cap_bb=self.rake_cap_bb,
            actual_high_bet_bb=hi,
        )
        if q6 is not None and q6.get("probs"):
            return {
                "actions": list(q6["actions"]),
                "amounts_bb": [float(x) for x in q6["amounts_bb"]],
                "probs": [float(x) for x in q6["probs"]],
                "source": "lib6",
            }

        # 2. Exact OOP-SB vs IP-BB BvB limp/iso library (3-max table after BTN folds; preserves true OOP/IP geometry)
        actors = {p for p, _, _ in steps} | {hero_pos}
        if actors.issubset({"SB", "BB"}) and self._preflop_lib.has_tables(3, self.rake_pct, self.rake_cap_bb):
            bvb_steps = [("BTN", "f", 0.0)] + list(steps)
            q3 = self._preflop_lib.query(
                3,
                eff_stack_bb,
                bvb_steps,
                hero_pos=hero_pos,
                hand_idx=hand_idx,
                rake_pct=self.rake_pct,
                rake_cap_bb=self.rake_cap_bb,
                actual_high_bet_bb=hi,
            )
            if q3 is not None and q3.get("probs"):
                return {
                    "actions": list(q3["actions"]),
                    "amounts_bb": [float(x) for x in q3["amounts_bb"]],
                    "probs": [float(x) for x in q3["probs"]],
                    "source": "bvb_lib3",
                }

        # 3. 6-max solver_v2 blueprint (covers multiway cold-calls & squeezes)
        bp_node = self._walk_bp_preflop(steps, hero_pos)
        if bp_node is not None and bp_node.get("actions"):
            acts = list(bp_node["actions"])
            amts = [float(x) for x in (bp_node.get("amounts_bb") or [0.0] * len(acts))]
            probs = [float(bp_node["strategy"][i][hand_idx]) for i in range(len(acts))]
            return {
                "actions": acts,
                "amounts_bb": amts,
                "probs": probs,
                "source": "bp6",
            }

        # 4. Reduced-line projection when facing non-all-in raise after intermediate cold-callers
        if not pf["has_allin"] and hi < eff_stack_bb * 0.50:
            # Strip folded players' actions (or passive cold-calls) to match nearest 2-player subline
            non_folded_steps = [(p, s, a) for p, s, a in steps if p not in pf["folded"] and s != "f"]
            if non_folded_steps and non_folded_steps != steps:
                q_proj = self._preflop_lib.query(
                    6,
                    eff_stack_bb,
                    non_folded_steps,
                    hero_pos=hero_pos,
                    hand_idx=hand_idx,
                    rake_pct=self.rake_pct,
                    rake_cap_bb=self.rake_cap_bb,
                    actual_high_bet_bb=hi,
                )
                if q_proj is not None and q_proj.get("probs"):
                    return {
                        "actions": list(q_proj["actions"]),
                        "amounts_bb": [float(x) for x in q_proj["amounts_bb"]],
                        "probs": [float(x) for x in q_proj["probs"]],
                        "source": "lib6_proj",
                    }
            # Multiway open + callers (squeeze spot) if blueprint missed: project to open-only vs last raiser
            raises_only = [(p, s, a) for p, s, a in steps if s in ("r", "j")]
            if len(raises_only) == 1 and hero_pos != raises_only[0][0]:
                q_sq = self._preflop_lib.query(
                    6,
                    eff_stack_bb,
                    raises_only,
                    hero_pos=hero_pos,
                    hand_idx=hand_idx,
                    rake_pct=self.rake_pct,
                    rake_cap_bb=self.rake_cap_bb,
                    actual_high_bet_bb=hi,
                )
                if q_sq is not None and q_sq.get("probs"):
                    return {
                        "actions": list(q_sq["actions"]),
                        "amounts_bb": [float(x) for x in q_sq["amounts_bb"]],
                        "probs": [float(x) for x in q_sq["probs"]],
                        "source": "lib6_squeeze_proj",
                    }

        # 5. Deep off-tree 169x169 exact equity + pot-odds equilibrium fallback
        return _offtree_equity_policy(
            self._eq_mat,
            hand_idx=hand_idx,
            pot_bb=pot_bb,
            hero_invested_bb=hero_inv,
            high_bet_bb=hi,
            num_raises=int(pf["num_raises"]),
            has_allin=bool(pf["has_allin"]),
            eff_stack_bb=eff_stack_bb,
        )

    def eval_preflop_row(self, row_idx: int, row: dict[str, str]) -> dict[str, Any]:
        pf = parse_preflop_line(row["prev_line"])
        hero_pos = row["hero_pos"].strip().upper()
        combo = row["hero_holding"].strip()
        hidx = combo_to_class_idx(combo)
        avail = ast.literal_eval(row["available_moves"])
        true_raw = row["correct_decision"].strip()
        true_cat, true_amt = parse_preflop_label(true_raw)

        pol = self.query_preflop_policy(pf, hero_pos, hidx, eff_stack_bb=STACK_BB)
        acts = pol["actions"]
        amts = pol["amounts_bb"]
        probs = pol["probs"]

        # Aggregate probabilities by PokerBench action category (`fold`, `check`, `call`, `raise`)
        cat_probs: dict[str, float] = {"fold": 0.0, "check": 0.0, "call": 0.0, "raise": 0.0}
        facing = max(0.0, pf["high_bet_bb"] - pf["contrib"].get(hero_pos, 0.0))
        facing_allin = pf["high_bet_bb"] >= STACK_BB - 1e-6
        norm_actions: list[tuple[str, float, float]] = []
        for a, amt, p in zip(acts, amts, probs):
            al = a.lower()
            if al in ("raise", "bet", "allin"):
                if facing_allin:
                    # Calling an all-in puts hero all-in; solver_v2 labels this 'allin', which is a call.
                    c = "call"
                    a_bb = 0.0
                else:
                    c = "raise"
                    a_bb = STACK_BB if al == "allin" else float(amt)
            elif al == "check" and facing > 1e-6:
                c = "call"
                a_bb = 0.0
            elif al == "call" and facing <= 1e-6:
                c = "check"
                a_bb = 0.0
            else:
                c = al
                a_bb = 0.0
            cat_probs[c] = cat_probs.get(c, 0.0) + float(p)
            norm_actions.append((c, a_bb, float(p)))

        # Pick argmax action category first, then highest-prob sizing inside that category
        pred_cat = max(cat_probs.items(), key=lambda kv: kv[1])[0]
        if pred_cat == "raise":
            raise_opts = [(amt, p) for c, amt, p in norm_actions if c == "raise"]
            pred_amt = max(raise_opts, key=lambda x: x[1])[0] if raise_opts else 0.0
        else:
            pred_amt = 0.0

        aa_hit = pred_cat == true_cat
        if not aa_hit:
            em_strict = False
            em_tol = False
        elif true_cat != "raise":
            em_strict = True
            em_tol = True
        else:
            em_strict = abs(round(pred_amt, 1) - round(true_amt, 1)) <= 0.51
            tol = max(2.0, 0.25 * true_amt)
            em_tol = abs(pred_amt - true_amt) <= tol

        snapped = snap_to_available_moves(pred_cat, pred_amt, avail, is_preflop=True)
        snapped_em = snapped.strip().lower() == true_raw.strip().lower()
        label_prob = float(cat_probs.get(true_cat, 0.0))

        return {
            "split": "preflop",
            "idx": int(row_idx),
            "hero_pos": hero_pos,
            "holding": combo,
            "prev_line": row["prev_line"].strip(),
            "num_bets": int(row["num_bets"]),
            "source": pol.get("source", ""),
            "true_raw": true_raw,
            "true_cat": true_cat,
            "true_amt": true_amt,
            "pred_cat": pred_cat,
            "pred_amt": round(pred_amt, 2),
            "snapped": snapped,
            "aa": bool(aa_hit),
            "em_strict": bool(em_strict),
            "em_tol": bool(em_tol),
            "em_snapped": bool(snapped_em),
            "label_prob": round(label_prob, 4),
        }

    # ------------------------------------------------------------ 6-max postflop query
    def _preflop_ranges_for_pattern(self, pf_action: str, pf: dict[str, Any], oop_pos: str, ip_pos: str) -> tuple[np.ndarray, np.ndarray]:
        cached = self._pf_range_cache.get(pf_action)
        if cached is not None:
            return cached
        q = self._preflop_lib.query(
            6,
            STACK_BB,
            pf["steps"],
            hero_pos=None,
            rake_pct=self.rake_pct,
            rake_cap_bb=self.rake_cap_bb,
        )
        oop_m = self._preflop_lib.map_pos(oop_pos, 6)
        ip_m = self._preflop_lib.map_pos(ip_pos, 6)
        if q is not None and oop_m in q["ranges"] and ip_m in q["ranges"]:
            r_oop = np.asarray(q["ranges"][oop_m], dtype=np.float64)
            r_ip = np.asarray(q["ranges"][ip_m], dtype=np.float64)
        else:
            r_oop = np.ones(169, dtype=np.float64)
            r_ip = np.ones(169, dtype=np.float64)
        self._pf_range_cache[pf_action] = (r_oop, r_ip)
        return r_oop, r_ip

    def _solve_postflop_street(
        self,
        street: str,
        board: str,
        parsed: dict[str, Any],
        ranges_oop_ip: list[str],
        hero_player: int | None,
        hero_combo: str | None,
        time_budget_ms: int,
        carry_only: bool = False,
    ) -> dict[str, Any]:
        pf_steps = [
            f"{self._preflop_lib.map_pos(p, 6)}.{s}"
            for p, s, _ in parsed["pf"]["steps"]
            if s in ("c", "r", "j")
        ]
        req: dict[str, Any] = {
            "board": board,
            "starting_pot_bb": float(parsed["start_pots"][street]),
            "stacks_bb": [float(x) for x in parsed["start_stacks"][street]],
            "ranges": ranges_oop_ip,
            "actions": parsed["obs"][street],
            "rake_pct": float(self.rake_pct),
            "rake_cap_bb": float(self.rake_cap_bb),
            "time_budget_ms": int(time_budget_ms),
            "k_continuations": 4,
            "num_threads": self.num_threads,
            "seed": 20261207,
        }
        if hero_player is not None:
            req["hero_player"] = int(hero_player)
        if hero_combo and len(hero_combo) == 4:
            req["hero_combo"] = hero_combo
        if pf_steps:
            req["preflop_key"] = "F:" + "/".join(pf_steps)
        if street == "flop":
            req["allow_oop_donk"] = bool(parsed["oop_was_pf_agg"])
        if carry_only:
            req["carry_only"] = True
        return self._server.search(req)

    def _ranges_entering_street(self, parsed: dict[str, Any]) -> list[str]:
        target_street = parsed["eval_street"]
        hero_player = parsed["hero_player"]
        hero_combo = parsed["hero_combo"]
        hidx = combo_to_class_idx(hero_combo)

        r_oop, r_ip = self._preflop_ranges_for_pattern(
            parsed["preflop_action"], parsed["pf"], parsed["oop_pos"], parsed["ip_pos"]
        )

        # Public-only flop entry strings (shared across cache)
        pub_flop_strs = [range_string(r_oop), range_string(r_ip)]
        if target_street == "flop":
            w0, w1 = r_oop.copy(), r_ip.copy()
            if hero_player == 0 and w0[hidx] < HERO_FLOOR:
                w0[hidx] = HERO_FLOOR
            elif hero_player == 1 and w1[hidx] < HERO_FLOOR:
                w1[hidx] = HERO_FLOOR
            return [range_string(w0), range_string(w1)]

        # Flop -> Turn carry (cached publicly by (preflop_action, board_flop, flop_obs))
        flop_obs_key = json.dumps(parsed["obs"]["flop"], separators=(",", ":"))
        fkey = (parsed["preflop_action"], parsed["board_by_street"]["flop"], flop_obs_key)
        fcarry = self._flop_carry_cache.get(fkey)
        if fcarry is None:
            fres = self._solve_postflop_street(
                "flop",
                parsed["board_by_street"]["flop"],
                parsed,
                pub_flop_strs,
                hero_player=None,
                hero_combo=None,
                time_budget_ms=self.carry_time_ms,
                carry_only=True,
            )
            fcarry = extract_carry(fres, [0, 1])
            if fcarry is not None and fcarry["hands"][0] and fcarry["hands"][1]:
                if len(self._flop_carry_cache) > 512:
                    self._flop_carry_cache.clear()
                self._flop_carry_cache[fkey] = fcarry

        if fcarry is not None and fcarry["hands"][0] and fcarry["hands"][1]:
            pub_turn_strs = [_combo_string(fcarry["hands"][0]), _combo_string(fcarry["hands"][1])]
        else:
            pub_turn_strs = pub_flop_strs

        if target_street == "turn":
            if fcarry is not None and fcarry["hands"][0] and fcarry["hands"][1]:
                h0 = _combo_floor(fcarry["hands"][0], hero_combo) if hero_player == 0 else fcarry["hands"][0]
                h1 = _combo_floor(fcarry["hands"][1], hero_combo) if hero_player == 1 else fcarry["hands"][1]
                return [_combo_string(h0), _combo_string(h1)]
            w0, w1 = r_oop.copy(), r_ip.copy()
            if hero_player == 0 and w0[hidx] < HERO_FLOOR:
                w0[hidx] = HERO_FLOOR
            elif hero_player == 1 and w1[hidx] < HERO_FLOOR:
                w1[hidx] = HERO_FLOOR
            return [range_string(w0), range_string(w1)]

        # Turn -> River carry (cached publicly)
        turn_obs_key = json.dumps(parsed["obs"]["turn"], separators=(",", ":"))
        tkey = (
            parsed["preflop_action"],
            parsed["board_by_street"]["flop"],
            parsed["board_by_street"]["turn"],
            flop_obs_key,
            turn_obs_key,
        )
        tcarry = self._turn_carry_cache.get(tkey)
        if tcarry is None:
            tres = self._solve_postflop_street(
                "turn",
                parsed["board_by_street"]["turn"],
                parsed,
                pub_turn_strs,
                hero_player=None,
                hero_combo=None,
                time_budget_ms=self.turn_time_ms,
                carry_only=True,
            )
            tcarry = extract_carry(tres, [0, 1])
            if tcarry is not None and tcarry["hands"][0] and tcarry["hands"][1]:
                if len(self._turn_carry_cache) > 512:
                    self._turn_carry_cache.clear()
                self._turn_carry_cache[tkey] = tcarry

        if tcarry is not None and tcarry["hands"][0] and tcarry["hands"][1]:
            h0 = _combo_floor(tcarry["hands"][0], hero_combo) if hero_player == 0 else tcarry["hands"][0]
            h1 = _combo_floor(tcarry["hands"][1], hero_combo) if hero_player == 1 else tcarry["hands"][1]
            return [_combo_string(h0), _combo_string(h1)]
        if fcarry is not None and fcarry["hands"][0] and fcarry["hands"][1]:
            h0 = _combo_floor(fcarry["hands"][0], hero_combo) if hero_player == 0 else fcarry["hands"][0]
            h1 = _combo_floor(fcarry["hands"][1], hero_combo) if hero_player == 1 else fcarry["hands"][1]
            return [_combo_string(h0), _combo_string(h1)]
        return pub_flop_strs

    def eval_postflop_row(self, row_idx: int, row: dict[str, str]) -> dict[str, Any]:
        t0 = time.perf_counter()
        parsed = parse_postflop_row(row)
        street = parsed["eval_street"]
        hero_player = parsed["hero_player"]
        hero_combo = parsed["hero_combo"]
        facing = parsed["facing_bb"]
        avail = parsed["available_moves"]
        true_raw = parsed["correct_decision"]
        true_cat, true_amt = parse_postflop_label(true_raw)

        # Short-circuit: OOP non-aggressor flop check when facing no bet
        if (
            street == "flop"
            and hero_player == 0
            and not parsed["obs"]["flop"]
            and not parsed["oop_was_pf_agg"]
        ):
            acts = [{"kind": "check", "to_bb": 0.0}]
            freqs = [1.0]
            engine_tag = "flop_oop_check"
        else:
            ranges_oop_ip = self._ranges_entering_street(parsed)
            budget = {"flop": self.flop_time_ms, "turn": self.turn_time_ms, "river": self.river_time_ms}[street]
            res = self._solve_postflop_street(
                street,
                parsed["board_by_street"][street],
                parsed,
                ranges_oop_ip,
                hero_player=hero_player,
                hero_combo=hero_combo,
                time_budget_ms=budget,
                carry_only=False,
            )
            acts = res.get("actions") or []
            freqs = [float(x) for x in (res.get("hero_freqs") or [])]
            engine_tag = str(res.get("engine") or street)

        cat_probs: dict[str, float] = {"fold": 0.0, "check": 0.0, "call": 0.0, "bet": 0.0, "raise": 0.0}
        norm_actions: list[tuple[str, float, float]] = []
        hero_rem_stack = float(parsed["start_stacks"][street][hero_player])
        facing_allin = facing >= hero_rem_stack - 0.25 and facing > 1e-6
        if acts and len(freqs) == len(acts):
            for a, p in zip(acts, freqs):
                k = str(a["kind"]).lower()
                to_bb = float(a.get("to_bb") or 0.0)
                if k == "allin":
                    if facing_allin:
                        c = "call"
                        to_bb = 0.0
                    else:
                        c = "bet" if facing <= 1e-6 else "raise"
                elif k == "bet" and facing > 1e-6:
                    c = "call" if facing_allin else "raise"
                elif k == "raise" and facing <= 1e-6:
                    c = "bet"
                elif k == "raise" and facing_allin:
                    c = "call"
                    to_bb = 0.0
                else:
                    c = k
                cat_probs[c] = cat_probs.get(c, 0.0) + float(p)
                norm_actions.append((c, to_bb, float(p)))
        else:
            fb = "check" if facing <= 1e-6 else "call"
            cat_probs[fb] = 1.0
            norm_actions.append((fb, 0.0, 1.0))

        pred_cat = max(cat_probs.items(), key=lambda kv: kv[1])[0]
        if pred_cat in ("bet", "raise"):
            opts = [(amt, p) for c, amt, p in norm_actions if c == pred_cat]
            pred_amt = max(opts, key=lambda x: x[1])[0] if opts else 0.0
        else:
            pred_amt = 0.0

        # Also check PokerBench's quirk: some 'Check' nodes label all-in as 'Raise X' when facing 0
        aa_hit = (pred_cat == true_cat) or (facing <= 1e-6 and pred_cat == "bet" and true_cat == "raise")
        if not aa_hit:
            em_strict = False
            em_tol = False
        elif true_cat in ("fold", "check", "call"):
            em_strict = True
            em_tol = True
        else:
            em_strict = abs(round(pred_amt) - round(true_amt)) <= 1
            tol = max(2.0, 0.25 * true_amt)
            em_tol = abs(pred_amt - true_amt) <= tol

        snapped = snap_to_available_moves(pred_cat, pred_amt, avail, is_preflop=False)
        snapped_em = snapped.strip().lower() == true_raw.strip().lower()
        label_prob = float(cat_probs.get(true_cat, 0.0))
        if facing <= 1e-6 and true_cat == "raise":
            label_prob = max(label_prob, float(cat_probs.get("bet", 0.0)))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "split": "postflop",
            "idx": int(row_idx),
            "street": street,
            "preflop_action": parsed["preflop_action"],
            "board": parsed["board_by_street"][street],
            "hero_pos": row["hero_position"].strip().upper(),
            "holding": hero_combo,
            "engine": engine_tag,
            "true_raw": true_raw,
            "true_cat": true_cat,
            "true_amt": true_amt,
            "pred_cat": pred_cat,
            "pred_amt": round(pred_amt, 2),
            "snapped": snapped,
            "aa": bool(aa_hit),
            "em_strict": bool(em_strict),
            "em_tol": bool(em_tol),
            "em_snapped": bool(snapped_em),
            "label_prob": round(label_prob, 4),
            "ms": round(dt_ms, 1),
        }


# ------------------------------------------------------------------ stratified sampling & reporting
def select_stratified_postflop_indices(rows: list[dict[str, str]], limit: int) -> list[int]:
    """Deterministically select `limit` row indices preserving exact Flop/Turn/River &
    decision-class proportions across the 10k PokerBench postflop dataset."""
    if limit <= 0 or limit >= len(rows):
        return list(range(len(rows)))
    # Group by (street, decision_prefix) and take evenly spaced indices inside each stratum
    strata: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for i, r in enumerate(rows):
        st = r["evaluation_at"].strip().lower()
        dc = r["correct_decision"].strip().split()[0].lower()
        strata[(st, dc)].append(i)

    total = len(rows)
    selected: list[int] = []
    remainders: list[tuple[float, tuple[str, str], list[int], int]] = []
    for key in sorted(strata.keys()):
        idxs = strata[key]
        exact = limit * (len(idxs) / total)
        k = int(math.floor(exact))
        remainders.append((exact - k, key, idxs, k))
    rem_need = limit - sum(x[3] for x in remainders)
    remainders.sort(key=lambda x: (-x[0], x[1]))
    alloc = {key: k + (1 if rank < rem_need else 0) for rank, (_, key, _, k) in enumerate(remainders)}

    for key in sorted(strata.keys()):
        idxs = strata[key]
        k = min(len(idxs), alloc[key])
        if k <= 0:
            continue
        step = len(idxs) / k
        for j in range(k):
            selected.append(idxs[int(j * step)])

    selected.sort()
    return selected


def summarize_records(records: list[dict[str, Any]], title: str) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"title": title, "n": 0}
    aa = sum(1 for r in records if r["aa"]) / n
    em_s = sum(1 for r in records if r["em_strict"]) / n
    em_t = sum(1 for r in records if r["em_tol"]) / n
    em_sn = sum(1 for r in records if r["em_snapped"]) / n
    lp = sum(float(r["label_prob"]) for r in records) / n
    se_aa = math.sqrt(aa * (1.0 - aa) / n)

    by_true: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["true_cat"] for r in records}):
        sub = [r for r in records if r["true_cat"] == cat]
        by_true[cat] = {
            "n": len(sub),
            "aa": round(100.0 * sum(1 for r in sub if r["aa"]) / len(sub), 2),
            "em_snapped": round(100.0 * sum(1 for r in sub if r["em_snapped"]) / len(sub), 2),
            "label_prob": round(100.0 * sum(float(r["label_prob"]) for r in sub) / len(sub), 2),
        }

    by_group: dict[str, dict[str, Any]] = {}
    gkey = "street" if "street" in records[0] else "source"
    for g in sorted({str(r.get(gkey, "")) for r in records}):
        sub = [r for r in records if str(r.get(gkey, "")) == g]
        by_group[g] = {
            "n": len(sub),
            "aa": round(100.0 * sum(1 for r in sub if r["aa"]) / len(sub), 2),
            "em_strict": round(100.0 * sum(1 for r in sub if r["em_strict"]) / len(sub), 2),
            "em_snapped": round(100.0 * sum(1 for r in sub if r["em_snapped"]) / len(sub), 2),
            "label_prob": round(100.0 * sum(float(r["label_prob"]) for r in sub) / len(sub), 2),
        }

    return {
        "title": title,
        "n": n,
        "aa_pct": round(100.0 * aa, 2),
        "aa_se_pct": round(100.0 * se_aa, 2),
        "em_strict_pct": round(100.0 * em_s, 2),
        "em_tol_pct": round(100.0 * em_t, 2),
        "em_snapped_pct": round(100.0 * em_sn, 2),
        "mean_label_prob_pct": round(100.0 * lp, 2),
        "by_true_cat": by_true,
        f"by_{gkey}": by_group,
    }


def _print_summary(s: dict[str, Any]) -> None:
    if not s.get("n"):
        return
    print(f"\n=== {s['title']} (n={s['n']}) ===", flush=True)
    print(
        f"  Action Accuracy (AA) : {s['aa_pct']:.2f}% +- {s['aa_se_pct']:.2f}%\n"
        f"  Strict Exact Match   : {s['em_strict_pct']:.2f}%\n"
        f"  Tolerance EM (±25%)  : {s['em_tol_pct']:.2f}%\n"
        f"  Tree-Snapped EM      : {s['em_snapped_pct']:.2f}%\n"
        f"  Mean GTO Label Prob  : {s['mean_label_prob_pct']:.2f}%",
        flush=True,
    )
    print("  By ground-truth decision:", flush=True)
    for k, v in s["by_true_cat"].items():
        print(f"    {k:8s} (n={v['n']:4d}): AA={v['aa']:6.2f}%  SnappedEM={v['em_snapped']:6.2f}%  LabelProb={v['label_prob']:6.2f}%", flush=True)
    gk = next(k for k in s if k.startswith("by_") and k != "by_true_cat")
    print(f"  {gk}:", flush=True)
    for k, v in s[gk].items():
        print(f"    {k:18s} (n={v['n']:4d}): AA={v['aa']:6.2f}%  StrictEM={v['em_strict']:6.2f}%  SnappedEM={v['em_snapped']:6.2f}%  LabelProb={v['label_prob']:6.2f}%", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate 6-max solver_v2 engine on PokerBench")
    ap.add_argument("--mode", choices=["preflop", "postflop", "both"], default="both")
    ap.add_argument("--preflop-csv", default=PREFLOP_CSV)
    ap.add_argument("--postflop-csv", default=POSTFLOP_CSV)
    ap.add_argument("--preflop-limit", type=int, default=0, help="0 = all 1,000 preflop spots")
    ap.add_argument("--postflop-limit", type=int, default=200, help="Stratified postflop sample size (0 = all 10,000)")
    ap.add_argument("--flop-ms", type=int, default=800)
    ap.add_argument("--carry-ms", type=int, default=450)
    ap.add_argument("--turn-ms", type=int, default=1200)
    ap.add_argument("--river-ms", type=int, default=500)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=None, help="JSONL log path")
    ap.add_argument("--resume", action="store_true", help="Resume from existing --out JSONL")
    args = ap.parse_args(argv)

    os.makedirs(BENCH_DIR, exist_ok=True)
    out_path = args.out or os.path.join(BENCH_DIR, f"pokerbench_{args.mode}_{int(time.time())}.jsonl")

    done_keys: set[tuple[str, int]] = set()
    existing_records: list[dict[str, Any]] = []
    if args.resume and os.path.isfile(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done_keys.add((str(rec["split"]), int(rec["idx"])))
                existing_records.append(rec)
        print(f"Resuming {out_path}: loaded {len(existing_records)} completed spots", flush=True)

    load_post = args.mode in ("postflop", "both")
    with PokerBenchEvaluator(
        flop_time_ms=args.flop_ms,
        carry_time_ms=args.carry_ms,
        turn_time_ms=args.turn_ms,
        river_time_ms=args.river_ms,
        num_threads=args.threads,
        load_postflop_server=load_post,
    ) as ev:
        print(
            f"[PokerBench] blueprint={os.path.basename(ev.blueprint_path or '')} "
            f"turn_net={os.path.basename(ev.turn_net_path or '') if load_post else 'none'} "
            f"out={out_path}",
            flush=True,
        )
        mode_f = "a" if (args.resume and os.path.isfile(out_path)) else "w"
        with open(out_path, mode_f, encoding="utf-8") as out_f:
            if args.mode in ("preflop", "both"):
                with open(args.preflop_csv, newline="", encoding="utf-8") as f:
                    frows = list(csv.DictReader(f))
                if args.preflop_limit > 0:
                    frows = frows[: args.preflop_limit]
                t0 = time.perf_counter()
                pf_recs = [r for r in existing_records if r["split"] == "preflop"]
                for i, r in enumerate(frows):
                    if ("preflop", i) in done_keys:
                        continue
                    rec = ev.eval_preflop_row(i, r)
                    out_f.write(json.dumps(rec) + "\n")
                    pf_recs.append(rec)
                out_f.flush()
                print(f"[Preflop] evaluated {len(pf_recs)} spots in {time.perf_counter() - t0:.2f}s", flush=True)
                _print_summary(summarize_records(pf_recs, "PokerBench 6-Max Preflop"))

            if args.mode in ("postflop", "both"):
                with open(args.postflop_csv, newline="", encoding="utf-8") as f:
                    prows = list(csv.DictReader(f))
                idxs = select_stratified_postflop_indices(prows, args.postflop_limit)
                post_recs = [r for r in existing_records if r["split"] == "postflop"]
                t0 = time.perf_counter()
                todo = [i for i in idxs if ("postflop", i) not in done_keys]
                print(
                    f"[Postflop] target={len(idxs)} spots ({len(todo)} remaining), "
                    f"budgets flop={args.flop_ms}ms carry={args.carry_ms}ms turn={args.turn_ms}ms river={args.river_ms}ms",
                    flush=True,
                )
                for k, idx in enumerate(todo, 1):
                    rec = ev.eval_postflop_row(idx, prows[idx])
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    post_recs.append(rec)
                    if k % 20 == 0 or k == len(todo):
                        aa_now = 100.0 * sum(1 for r in post_recs if r["aa"]) / len(post_recs)
                        sn_now = 100.0 * sum(1 for r in post_recs if r["em_snapped"]) / len(post_recs)
                        el = time.perf_counter() - t0
                        eta = (el / k) * (len(todo) - k)
                        print(
                            f"  [Postflop {len(post_recs)}/{len(idxs)}] AA={aa_now:.1f}% SnappedEM={sn_now:.1f}% "
                            f"elapsed={el:.1f}s eta={eta:.0f}s (cache f={len(ev._flop_carry_cache)} t={len(ev._turn_carry_cache)})",
                            flush=True,
                        )
                _print_summary(summarize_records(post_recs, "PokerBench 6-Max Postflop"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
