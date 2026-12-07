"""Milestone 1 — Frozen 150-Spot Ground-Truth Suite Generator & Grader.

Generates and grades an objective, versioned benchmark of 150 diverse postflop decision spots:
  - 30 HU Flops      (SRP / 3-bet / 4-bet / limped / limp-iso; 200bb unraked + 100bb raked)
  - 35 HU Turns      (authentic flop-carried ranges; deep & shallow SPR; root / bet / raise / 3-bet)
  - 35 HU Rivers     (authentic flop+turn-carried ranges; deep SPR 5-25x, shallow SPR, overbets, traps)
  - 25 3-Way Turns   (6/8-max realistic multiway ranges; equal & unequal stacks; cash rake)
  - 25 3-Way Rivers  (6/8-max realistic multiway ranges; side-pot stacks; cash rake)

Each spot freezes 4 stratified hero combos (top value, upper-mid, lower-mid, bluff/air) alongside
high-convergence offline ground-truth per-action EVs (`gt_evs_bb`), grading ~600 `(spot, combo)`
decisions per full run on exact EV loss (`mbb/hand` & `% of pot`), latency (`p50/p95/max` vs 5s
real-time SLA), and hard safety invariants (zero absurd >5x SPR jams, zero dominated-action leaks).

CLI:
  python -m benchmarks.spot_suite --generate --out data/benchmarks/m1_frozen_150_spots.json
  python -m benchmarks.spot_suite --grade data/benchmarks/m1_frozen_150_spots.json \\
      --out data/benchmarks/m1_grade_v3.json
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

from benchmarks.gtopen_flop import DEFAULT_GTOPEN_BENCH_PORT, GtopenFlopSolver
from benchmarks.hu_bot import DEFAULT_BUCKETS, DEFAULT_HU200_BP
from preflop_hud.cards import HAND_INDEX, HAND_NAMES
from preflop_hud.multiway import card_index
from preflop_hud.postflop import _combo_string, range_string
from preflop_hud.solver_v2 import (
    DATA_DIR,
    SolverV2Server,
    extract_carry,
    find_best_blueprint,
    find_best_turn_net,
)

SUITE_VERSION = 1
DEFAULT_SUITE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "benchmarks", "m1_frozen_150_spots.json",
)

RANKS = "23456789TJQKA"
SUITS = "cdhs"
ALL_CARDS = [r + s for r in RANKS for s in SUITS]

# ------------------------------------------------------------------ deterministic board library
# Curated texture-balanced 5-card runouts covering dry high-card, paired, monotone, wet connected,
# two-tone broadway, wheel/low-connected, and A-high textures (no duplicate cards within a board).
BOARD_POOL: list[tuple[str, str]] = [
    # (5-card runout, texture tag)
    ("As7d2cKh4s", "dry_ace"),
    ("Ks8d3c2h9s", "dry_king"),
    ("Qs6c2dTh5h", "dry_queen"),
    ("Ad9c4sJs3d", "dry_ace"),
    ("Kd7s2hQc6c", "dry_king"),
    ("Jc5d2sAh8c", "dry_jack"),
    ("Ts4c2dKd7h", "dry_ten"),
    ("AhQd3c8s2d", "broadway_dry"),
    ("KhJd4s9c2h", "broadway_dry"),
    ("QcJsTd3h6s", "broadway_wet"),
    ("KcQdJh7s2c", "broadway_wet"),
    ("AsKsTd6c4h", "broadway_2tone"),
    ("AhJh9c5s2d", "broadway_2tone"),
    ("KsQs8d4c3s", "broadway_2tone"),
    ("KsKd5h9c2s", "paired_high"),
    ("AsAd7c4hTs", "paired_high"),
    ("QhQd3s8dJc", "paired_high"),
    ("9s9d4cKh2h", "paired_mid"),
    ("7c7h2dAsQd", "paired_mid"),
    ("5s5cTdJd3h", "paired_low"),
    ("3d3hKc8s6c", "paired_low"),
    ("Jh8h3hKd4c", "monotone_high"),
    ("Qs7s2sAh9d", "monotone_high"),
    ("9d6d3dTcAs", "monotone_mid"),
    ("AcTc5c8h2s", "monotone_ace"),
    ("8c5c2cKdQh", "monotone_low"),
    ("9s8s6dTc2h", "wet_conn"),
    ("JsTs7d8c3s", "wet_conn"),
    ("Th9h6cQs4d", "wet_conn"),
    ("8d7d5c9h2s", "wet_conn"),
    ("7s6s4d8hKc", "wet_low"),
    ("6h5h3c7dAs", "wet_low"),
    ("5c4d2s3h9c", "wheel_low"),
    ("6d4s2c5hKd", "wheel_low"),
    ("As5d3c4h9s", "wheel_ace"),
    ("Ad4c2s7hJh", "wheel_ace"),
    ("Kh9h4c2s7d", "two_tone_mid"),
    ("Qd8d3cAs5s", "two_tone_mid"),
    ("Jc9c5d2hTs", "two_tone_mid"),
    ("Ts7s4hKdQc", "two_tone_mid"),
    ("Ac8d6s9c2h", "ace_mid"),
    ("KdTs5c7s3d", "king_mid"),
    ("Qh9s4dJc8c", "queen_mid"),
    ("Jd8c6h5dAs", "jack_mid"),
    ("9c7s5h6dKc", "mid_rainbow"),
    ("8s6d4cThAh", "low_rainbow"),
    ("Ks6h6dAc3c", "paired_turn_hi"),
    ("Qd4s4c9hKs", "paired_low_hi"),
    ("Ah8c8s5dJc", "paired_mid_ace"),
    ("TsTd9h7c2s", "paired_conn"),
]

# ------------------------------------------------------------------ fallback realistic 169 ranges
# Used when a specific preflop line isn't present in a blueprint export (especially 3-way 3-bet /
# cold-call spots). Every range is a calibrated GTO-style 169-class weight string.
FALLBACK_RANGES: dict[str, str] = {
    "hu_btn_open": (
        "AA,KK,QQ,JJ,TT,99,88,77,66,55,44,33,22,"
        "AKs,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,"
        "KQs,KJs,KTs,K9s,K8s,K7s,K6s,K5s,K4s,K3s,K2s,"
        "QJs,QTs,Q9s,Q8s,Q7s,Q6s,Q5s,Q4s,Q3s,Q2s,"
        "JTs,J9s,J8s,J7s,J6s,J5s,J4s,T9s,T8s,T7s,T6s,T5s,"
        "98s,97s,96s,95s,87s,86s,85s,76s,75s,74s,65s,64s,54s,53s,43s,"
        "AKo,AQo,AJo,ATo,A9o,A8o,A7o,A6o,A5o,A4o,A3o,A2o,"
        "KQo,KJo,KTo,K9o,K8o,K7o,K6o,K5o,QJo,QTo,Q9o,Q8o,Q7o,"
        "JTo,J9o,J8o,T9o,T8o,98o,97o,87o,76o"
    ),
    "hu_bb_def": (
        "TT:0.5,99:0.7,88,77,66,55,44,33,22,"
        "AQs:0.4,AJs:0.5,ATs:0.6,A9s,A8s,A7s,A6s,A5s:0.6,A4s:0.7,A3s,A2s,"
        "KQs:0.5,KJs:0.6,KTs:0.7,K9s,K8s,K7s,K6s,K5s,K4s,K3s,K2s,"
        "QJs:0.6,QTs:0.7,Q9s,Q8s,Q7s,Q6s,Q5s,Q4s,Q3s,Q2s,"
        "JTs:0.6,J9s,J8s,J7s,J6s,J5s,T9s:0.7,T8s,T7s,T6s,"
        "98s,97s,96s,87s,86s,85s,76s,75s,65s,64s,54s,53s,43s,"
        "AQo:0.5,AJo:0.7,ATo,A9o,A8o,A7o,A6o,A5o,A4o,A3o,A2o,"
        "KQo:0.7,KJo,KTo,K9o,K8o,QJo,QTo,Q9o,Q8o,JTo,J9o,T9o,T8o,98o,87o"
    ),
    "hu_bb_3bet": (
        "AA,KK,QQ,JJ,TT:0.7,99:0.4,88:0.25,"
        "AKs,AQs,AJs,ATs:0.7,A5s:0.8,A4s:0.6,A3s:0.4,"
        "KQs:0.8,KJs:0.7,KTs:0.5,K9s:0.3,K5s:0.35,K4s:0.3,"
        "QJs:0.6,QTs:0.5,Q9s:0.35,JTs:0.6,J9s:0.35,T9s:0.5,98s:0.4,87s:0.35,76s:0.3,65s:0.3,"
        "AKo,AQo:0.8,AJo:0.4,ATo:0.3,KQo:0.6,KJo:0.35,QJo:0.25"
    ),
    "hu_btn_call3b": (
        "QQ:0.4,JJ:0.8,TT,99,88,77,66,55:0.7,44:0.4,"
        "AKs:0.4,AQs:0.8,AJs,ATs,A9s:0.7,A8s:0.6,A7s:0.5,A6s:0.4,A5s:0.7,A4s:0.6,A3s:0.4,"
        "KQs,KJs,KTs,K9s:0.6,QJs,QTs,Q9s:0.6,JTs,J9s:0.6,T9s,T8s:0.5,98s,87s,76s,65s:0.7,54s:0.6,"
        "AKo:0.4,AQo:0.8,AJo:0.6,KQo:0.7"
    ),
    "hu_btn_4bet": (
        "AA,KK,QQ:0.8,JJ:0.35,AKs,AQs:0.4,A5s:0.7,A4s:0.5,KQs:0.3,KTs:0.25,QTs:0.2,AKo,AQo:0.35,KQo:0.2"
    ),
    "hu_bb_call4b": (
        "QQ:0.6,JJ,TT,99:0.7,88:0.4,AKs:0.5,AQs,AJs:0.8,ATs:0.5,A5s:0.5,KQs,KJs:0.6,QJs:0.5,JTs:0.5,T9s:0.35,AKo:0.4,AQo:0.4"
    ),
    "hu_limp_btn": (
        "77:0.4,66:0.5,55:0.6,44:0.7,33:0.7,22:0.7,"
        "A9s:0.4,A8s:0.5,A7s:0.6,A6s:0.6,A5s:0.4,A4s:0.5,A3s:0.6,A2s:0.7,"
        "K9s:0.5,K8s:0.6,K7s:0.7,K6s:0.7,K5s:0.7,K4s:0.7,K3s:0.7,K2s:0.7,"
        "Q9s:0.5,Q8s:0.7,Q7s:0.7,Q6s:0.7,Q5s:0.7,Q4s:0.7,Q3s:0.6,Q2s:0.5,"
        "J9s:0.6,J8s:0.7,J7s:0.7,J6s:0.6,T8s:0.7,T7s:0.7,T6s:0.6,"
        "98s:0.5,97s:0.7,96s:0.6,87s:0.6,86s:0.7,76s:0.6,75s:0.7,65s:0.6,64s:0.6,54s:0.6,53s:0.5,"
        "A9o:0.5,A8o:0.6,A7o:0.7,A6o:0.7,A5o:0.6,A4o:0.6,A3o:0.6,A2o:0.5,"
        "KTo:0.5,K9o:0.7,K8o:0.7,K7o:0.6,QTo:0.6,Q9o:0.7,Q8o:0.6,JTo:0.6,J9o:0.7,T9o:0.7,T8o:0.6,98o:0.7,87o:0.6"
    ),
    "hu_limp_bb": (
        "88:0.3,77:0.5,66:0.7,55:0.8,44:0.9,33,22,"
        "A8s:0.5,A7s:0.6,A6s:0.7,A5s:0.5,A4s:0.6,A3s:0.7,A2s:0.8,"
        "K8s:0.7,K7s:0.8,K6s:0.8,K5s:0.8,K4s:0.8,K3s:0.9,K2s:0.9,"
        "Q8s:0.8,Q7s:0.9,Q6s:0.9,Q5s:0.9,Q4s:0.9,Q3s:0.9,Q2s:0.9,"
        "J8s:0.8,J7s:0.9,J6s:0.9,J5s:0.9,T8s:0.8,T7s:0.9,T6s:0.9,"
        "97s:0.9,96s:0.9,86s:0.9,85s:0.9,75s:0.9,74s:0.9,64s:0.9,53s:0.9,43s:0.9,"
        "A7o:0.6,A6o:0.7,A5o:0.7,A4o:0.8,A3o:0.8,A2o:0.9,"
        "K9o:0.7,K8o:0.8,K7o:0.9,K6o:0.9,K5o:0.9,Q9o:0.8,Q8o:0.9,Q7o:0.9,"
        "J9o:0.8,J8o:0.9,T9o:0.8,T8o:0.9,98o:0.9,97o:0.9,87o:0.9,76o:0.9,65o:0.9"
    ),
    "mw_utg_open": (
        "AA,KK,QQ,JJ,TT,99,88,77,66:0.7,55:0.4,"
        "AKs,AQs,AJs,ATs,A9s:0.5,A5s:0.8,A4s:0.6,"
        "KQs,KJs,KTs,K9s:0.4,QJs,QTs,JTs,T9s:0.8,98s:0.5,87s:0.4,76s:0.3,"
        "AKo,AQo,AJo:0.8,ATo:0.4,KQo:0.8"
    ),
    "mw_co_open": (
        "AA,KK,QQ,JJ,TT,99,88,77,66,55,44:0.7,33:0.5,22:0.4,"
        "AKs,AQs,AJs,ATs,A9s,A8s,A7s:0.7,A6s:0.6,A5s,A4s,A3s:0.6,A2s:0.5,"
        "KQs,KJs,KTs,K9s,K8s:0.6,K7s:0.4,QJs,QTs,Q9s,Q8s:0.5,"
        "JTs,J9s,J8s:0.5,T9s,T8s:0.7,98s,97s:0.5,87s,76s,65s:0.8,54s:0.6,"
        "AKo,AQo,AJo,ATo,A9o:0.5,KQo,KJo,KTo:0.7,QJo:0.7,QTo:0.4,JTo:0.4"
    ),
    "mw_btn_cc": (
        "JJ:0.3,TT:0.6,99,88,77,66,55,44:0.7,33:0.5,"
        "AQs:0.4,AJs:0.7,ATs,A9s:0.6,A5s:0.4,A4s:0.4,"
        "KQs:0.7,KJs,KTs,K9s:0.5,QJs,QTs,Q9s:0.5,JTs,J9s:0.6,T9s,T8s:0.5,98s,87s,76s,65s:0.7,54s:0.5,"
        "AQo:0.5,AJo:0.5,KQo:0.7"
    ),
    "mw_bb_3w_def": (
        "99:0.5,88:0.8,77,66,55,44,33,22,"
        "AJs:0.4,ATs:0.7,A9s,A8s,A7s,A6s,A5s:0.7,A4s,A3s,A2s,"
        "KQs:0.5,KJs:0.7,KTs,K9s,K8s:0.8,K7s:0.7,K6s:0.7,K5s:0.6,"
        "QJs:0.8,QTs,Q9s,Q8s:0.8,Q7s:0.6,JTs,J9s,J8s:0.8,T9s,T8s,T7s:0.6,"
        "98s,97s:0.8,87s,86s:0.7,76s,75s:0.6,65s,64s:0.5,54s,53s:0.4,"
        "AQo:0.3,AJo:0.5,ATo:0.7,KQo:0.7,KJo:0.7,KTo:0.5,QJo:0.7,JTo:0.7,T9o:0.5"
    ),
    "mw_sb_3w_def": (
        "TT:0.5,99,88,77,66,55:0.7,44:0.5,"
        "AQs:0.5,AJs:0.8,ATs,A9s:0.6,A5s:0.5,A4s:0.4,"
        "KQs:0.8,KJs,KTs,QJs,QTs,JTs,T9s:0.8,98s:0.7,87s:0.6,76s:0.5,"
        "AQo:0.5,AJo:0.5,KQo:0.6"
    ),
    "mw_3b_aggr": (
        "AA,KK,QQ,JJ,TT:0.8,99:0.4,"
        "AKs,AQs,AJs:0.8,ATs:0.5,A5s:0.8,A4s:0.5,"
        "KQs:0.8,KJs:0.6,QJs:0.5,JTs:0.4,T9s:0.35,"
        "AKo,AQo:0.7,AJo:0.3,KQo:0.5"
    ),
    "mw_3b_call": (
        "QQ:0.4,JJ:0.8,TT,99,88,77:0.7,66:0.4,"
        "AQs:0.8,AJs,ATs:0.8,A5s:0.4,KQs,KJs:0.8,KTs:0.5,QJs:0.8,QTs:0.5,JTs:0.8,T9s:0.6,98s:0.5,"
        "AQo:0.6,KQo:0.4"
    ),
}


# ------------------------------------------------------------------ range & action helpers
def _bp_preflop_ranges(
    pf_lines: dict[str, dict[str, Any]],
    steps: list[tuple[str, str]],
    positions: list[str],
) -> dict[str, str] | None:
    """Walk `pf_lines` along `[(pos, token), ...]` and return `range_string` for `positions`."""
    if not pf_lines:
        return None
    weights = {p: np.ones(169, dtype=float) for p in positions}
    tokens: list[str] = []
    for pos, tok in steps:
        key = "L:" + "/".join(tokens) + f">{pos}"
        node = pf_lines.get(key)
        if node is None:
            return None
        acts = node["actions"]
        ntoks = node.get("tokens")
        idx = None
        if ntoks and tok in ntoks:
            idx = ntoks.index(tok)
        else:
            want_act = {"c": "call", "r": "raise", "j": "allin", "k": "check"}.get(tok[0], tok)
            cands = [i for i, a in enumerate(acts) if a == want_act]
            if cands:
                idx = cands[0]
                tok = str(ntoks[idx]) if (ntoks and idx < len(ntoks)) else tok
        if idx is None:
            return None
        strat = np.asarray(node["strategy"][idx], dtype=float)
        if pos in weights:
            nxt = weights[pos] * strat
            if nxt.sum() > 1e-4:
                weights[pos] = nxt
            else:
                return None
        tokens.append(f"{pos}.{tok}")
    out = {}
    for p in positions:
        s = range_string(weights[p])
        if not s:
            return None
        out[p] = s
    return out


def _pot_now_bb(starting_pot_bb: float, actions: list[dict[str, Any]], n_players: int) -> float:
    """Compute exact current pot in BB at the end of `actions` on a single street."""
    street_bet = [0.0] * n_players
    folded = [False] * n_players
    p = 0
    hi = 0.0
    for a in actions:
        for _ in range(n_players):
            if not folded[p]:
                break
            p = (p + 1) % n_players
        k = str(a.get("kind") or "").lower()
        if k == "fold":
            folded[p] = True
        elif k == "call":
            to = float(a.get("to_bb") or hi)
            street_bet[p] = max(street_bet[p], to)
        elif k in ("bet", "raise", "allin"):
            to = float(a.get("to_bb") or 0.0)
            street_bet[p] = max(street_bet[p], to)
            hi = max(hi, street_bet[p])
        p = (p + 1) % n_players
    return float(starting_pot_bb) + sum(street_bet)


def _canon_combo(c: str) -> str:
    """Canonicalize 4-char combo string so order is deterministic (`c1 > c2` by card_index)."""
    if len(c) != 4:
        return c
    a, b = c[0:2], c[2:4]
    return (a + b) if card_index(a) > card_index(b) else (b + a)


def _combo_key(c: str) -> frozenset[int]:
    return frozenset((card_index(c[0:2]), card_index(c[2:4])))


def _select_hero_combos(
    hands: list[dict[str, Any]],
    k: int = 4,
) -> list[dict[str, Any]]:
    """Deterministically pick `k` stratified hero combos from ground-truth `hands`
    (top value, upper-mid, lower-mid, bluff/air) that have valid EVs and positive weight."""
    valid = [
        h for h in hands
        if float(h.get("weight", 0.0)) > 0.05
        and h.get("evs_bb")
        and h.get("strategy")
        and len(h["evs_bb"]) == len(h["strategy"])
        and all(math.isfinite(float(x)) for x in h["evs_bb"])
        and any(abs(float(x)) > 1e-4 for x in h["evs_bb"])
    ]
    if len(valid) < k:
        valid = [
            h for h in hands
            if h.get("evs_bb") and h.get("strategy") and len(h["evs_bb"]) == len(h["strategy"])
            and all(math.isfinite(float(x)) for x in h["evs_bb"])
        ]
    if not valid:
        return []

    # Sort deterministically by (best_ev ascending, canonical combo name)
    valid.sort(key=lambda h: (max(float(e) for e in h["evs_bb"]), _canon_combo(str(h["combo"]))))
    n = len(valid)
    if n <= k:
        return valid

    # Stratified quantile indices: ~10% (bluff/air), ~38% (lower-mid), ~72% (upper-mid), ~97% (top value)
    quantiles = [0.10, 0.38, 0.72, 0.97] if k == 4 else [i / max(k - 1, 1) for i in range(k)]
    chosen_idx: list[int] = []
    for q in quantiles:
        idx = min(n - 1, max(0, int(round(q * (n - 1)))))
        while idx in chosen_idx and idx + 1 < n:
            idx += 1
        while idx in chosen_idx and idx - 1 >= 0:
            idx -= 1
        if idx not in chosen_idx:
            chosen_idx.append(idx)
    return [valid[i] for i in chosen_idx]


def map_live_action_ev(
    live_act: dict[str, Any],
    gt_acts: list[dict[str, Any]],
    gt_evs_bb: list[float],
) -> float:
    """Map a live solver action `(kind, to_bb)` onto the ground-truth action EV vector.

    - Exact match for passive actions (`fold`, `check`, `call`).
    - For aggressive actions (`bet`, `raise`, `allin`): exact match if within 5% / 0.15bb,
      otherwise linear interpolation between the two bracketing aggressive GT sizes (preserving
      `mapped_ev <= max(gt_evs_bb)` strictly), or clamp to nearest GT aggressive action.
    """
    lk = str(live_act.get("kind") or "").lower()
    if lk in ("fold", "check", "call"):
        for ga, ev in zip(gt_acts, gt_evs_bb):
            if str(ga.get("kind") or "").lower() == lk:
                return float(ev)
        # Fallback if e.g. short all-in call matched as allin in GT
        if lk == "call":
            for ga, ev in zip(gt_acts, gt_evs_bb):
                if str(ga.get("kind") or "").lower() in ("call", "allin"):
                    return float(ev)
        return float(min(gt_evs_bb))

    # Aggressive action: bet / raise / allin
    lto = float(live_act.get("to_bb") or 0.0)
    agg = sorted(
        [
            (float(ga.get("to_bb") or 0.0), float(ev), str(ga.get("kind") or "").lower())
            for ga, ev in zip(gt_acts, gt_evs_bb)
            if str(ga.get("kind") or "").lower() in ("bet", "raise", "allin")
        ],
        key=lambda x: x[0],
    )
    if not agg:
        # No aggressive action in GT (e.g. facing all-in): fall back to call/check
        for ga, ev in zip(gt_acts, gt_evs_bb):
            if str(ga.get("kind") or "").lower() in ("call", "check"):
                return float(ev)
        return float(min(gt_evs_bb))

    if lk == "allin":
        ai = [x for x in agg if x[2] == "allin"]
        if ai:
            return ai[-1][1]
        return agg[-1][1]

    # Exact / near-exact match
    nearest = min(agg, key=lambda x: abs(x[0] - lto))
    if abs(nearest[0] - lto) <= max(0.05 * max(lto, nearest[0]), 0.15):
        return nearest[1]

    # Linear interpolation between bracketing GT sizes
    if lto <= agg[0][0]:
        return agg[0][1]
    if lto >= agg[-1][0]:
        return agg[-1][1]
    for i in range(len(agg) - 1):
        x0, y0, _ = agg[i]
        x1, y1, _ = agg[i + 1]
        if x0 <= lto <= x1:
            if x1 - x0 <= 1e-9:
                return y0
            t = (lto - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return nearest[1]


def compute_combo_grade(
    live_acts: list[dict[str, Any]],
    live_probs: list[float],
    gt_acts: list[dict[str, Any]],
    gt_evs_bb: list[float],
    gt_probs: list[float],
    pot_now_bb: float,
) -> dict[str, Any]:
    """Compute exact EV loss (`mbb/hand`, `% of pot`), strategy TV distance, and safety flags
    for a single `(spot, combo)` decision."""
    if not live_acts or not live_probs or len(live_acts) != len(live_probs):
        return {
            "ev_loss_bb": pot_now_bb,
            "ev_loss_mbb": pot_now_bb * 1000.0,
            "ev_loss_pot_pct": 100.0,
            "tv_dist": 1.0,
            "illegal": True,
            "absurd_overjam": False,
            "dominated_leak": True,
        }

    psum = sum(max(0.0, float(p)) for p in live_probs)
    if psum <= 1e-9 or not math.isfinite(psum):
        return {
            "ev_loss_bb": pot_now_bb,
            "ev_loss_mbb": pot_now_bb * 1000.0,
            "ev_loss_pot_pct": 100.0,
            "tv_dist": 1.0,
            "illegal": True,
            "absurd_overjam": False,
            "dominated_leak": True,
        }
    norm_p = [max(0.0, float(p)) / psum for p in live_probs]

    best_ev = max(float(e) for e in gt_evs_bb)
    mapped_evs = [map_live_action_ev(a, gt_acts, gt_evs_bb) for a in live_acts]
    live_ev = sum(p * ev for p, ev in zip(norm_p, mapped_evs))
    ev_loss_bb = max(0.0, best_ev - live_ev)
    ev_loss_mbb = ev_loss_bb * 1000.0
    ev_loss_pot_pct = (ev_loss_bb / max(pot_now_bb, 1e-6)) * 100.0

    # Safety check 1: absurd >5x SPR all-in jam when non-allin alternatives exist
    has_non_allin = any(str(a.get("kind") or "").lower() != "allin" for a in live_acts)
    absurd_overjam = False
    if has_non_allin:
        for a, p in zip(live_acts, norm_p):
            if str(a.get("kind") or "").lower() == "allin" and p >= 0.05:
                to_bb = float(a.get("to_bb") or 0.0)
                if pot_now_bb > 0 and (to_bb / pot_now_bb) > 5.0:
                    absurd_overjam = True

    # Safety check 2: >=10% frequency on an action losing > max(15% pot, 2.0bb)
    dom_thresh = max(0.15 * pot_now_bb, 2.0)
    dominated_leak = any(
        p >= 0.10 and (best_ev - ev) > dom_thresh
        for p, ev in zip(norm_p, mapped_evs)
    )

    # Secondary diagnostic: coarse TV distance across action buckets (fold / check-call / bet-raise-allin)
    def _bucket(a: dict[str, Any]) -> str:
        k = str(a.get("kind") or "").lower()
        if k in ("fold", "check", "call"):
            return k
        return "agg"

    lb: dict[str, float] = {}
    for a, p in zip(live_acts, norm_p):
        b = _bucket(a)
        lb[b] = lb.get(b, 0.0) + p
    gb: dict[str, float] = {}
    gsum = sum(max(0.0, float(x)) for x in gt_probs) or 1.0
    for a, p in zip(gt_acts, gt_probs):
        b = _bucket(a)
        gb[b] = gb.get(b, 0.0) + max(0.0, float(p)) / gsum
    all_b = set(lb) | set(gb)
    tv_dist = 0.5 * sum(abs(lb.get(b, 0.0) - gb.get(b, 0.0)) for b in all_b)

    return {
        "ev_loss_bb": round(ev_loss_bb, 5),
        "ev_loss_mbb": round(ev_loss_mbb, 2),
        "ev_loss_pot_pct": round(ev_loss_pot_pct, 4),
        "tv_dist": round(tv_dist, 4),
        "illegal": False,
        "absurd_overjam": absurd_overjam,
        "dominated_leak": dominated_leak,
    }


# ------------------------------------------------------------------ 150-spot corpus blueprint
def _make_hu_base_ranges(pf_hu: dict[str, dict[str, Any]]) -> dict[str, tuple[str, str, str]]:
    """Build `(oop_range, ip_range, preflop_key)` tuples for 5 HU pot types from the trained
    200bb HU blueprint (falling back cleanly to calibrated ranges if unavailable)."""
    def _try(steps: list[tuple[str, str]], fb_oop: str, fb_ip: str, pkey: str) -> tuple[str, str, str]:
        got = _bp_preflop_ranges(pf_hu, steps, ["BB", "BTN"])
        if got is not None:
            return got["BB"], got["BTN"], pkey
        return FALLBACK_RANGES[fb_oop], FALLBACK_RANGES[fb_ip], pkey

    return {
        "srp": _try([("BTN", "r"), ("BB", "c")], "hu_bb_def", "hu_btn_open", "F:BTN.r/BB.c"),
        "3bet": _try([("BTN", "r"), ("BB", "r"), ("BTN", "c")], "hu_bb_3bet", "hu_btn_call3b", "F:BTN.r/BB.r/BTN.c"),
        "4bet": _try([("BTN", "r"), ("BB", "r"), ("BTN", "r"), ("BB", "c")], "hu_bb_call4b", "hu_btn_4bet", "F:BTN.r/BB.r/BTN.r/BB.c"),
        "limp": _try([("BTN", "c"), ("BB", "k")], "hu_limp_bb", "hu_limp_btn", "F:BTN.c"),
        "iso": _try([("BTN", "c"), ("BB", "r"), ("BTN", "c")], "hu_bb_3bet", "hu_limp_btn", "F:BTN.c/BB.r/BTN.c"),
    }


def _make_mw3_base_ranges(pf_mw: dict[str, dict[str, Any]]) -> dict[str, tuple[list[str], str]]:
    """Build `([seat0_oop, seat1_mid, seat2_ip], preflop_key)` tuples for 4 realistic 3-way
    pot types from our 8-seat blueprint (with calibrated fallbacks)."""
    def _try(steps: list[tuple[str, str]], order: list[str], fb: list[str], pkey: str) -> tuple[list[str], str]:
        got = _bp_preflop_ranges(pf_mw, steps, order)
        if got is not None:
            return [got[p] for p in order], pkey
        return [FALLBACK_RANGES[k] for k in fb], pkey

    return {
        "3w_co_btn_bb": _try(
            [("CO", "r"), ("BTN", "c"), ("BB", "c")],
            ["BB", "CO", "BTN"],
            ["mw_bb_3w_def", "mw_co_open", "mw_btn_cc"],
            "F:CO.r/BTN.c/BB.c",
        ),
        "3w_utg_btn_bb": _try(
            [("UTG", "r"), ("BTN", "c"), ("BB", "c")],
            ["BB", "UTG", "BTN"],
            ["mw_bb_3w_def", "mw_utg_open", "mw_btn_cc"],
            "F:UTG.r/BTN.c/BB.c",
        ),
        "3w_btn_sb_bb": _try(
            [("BTN", "r"), ("SB", "c"), ("BB", "c")],
            ["SB", "BB", "BTN"],
            ["mw_sb_3w_def", "mw_bb_3w_def", "mw_co_open"],
            "F:BTN.r/SB.c/BB.c",
        ),
        "3w_3bet": (
            [FALLBACK_RANGES["mw_3b_call"], FALLBACK_RANGES["mw_3b_call"], FALLBACK_RANGES["mw_3b_aggr"]],
            "F:CO.r/BTN.r/BB.c/CO.c",
        ),
    }


def build_spot_templates() -> list[dict[str, Any]]:
    """Construct the deterministic 150-spot template specification (30 HU Flop + 35 HU Turn +
    35 HU River + 25 3-Way Turn + 25 3-Way River)."""
    templates: list[dict[str, Any]] = []

    # ---- 1. 30 HU Flops ----
    # (pot_type, pot_bb, eff_bb, rake_pct, rake_cap, allow_donk, obs_flop, hero_player)
    hu_flop_defs: list[tuple[str, float, float, float, float, bool, list[dict[str, Any]], int]] = [
        # 10 SRPs (200bb unraked + 100bb raked)
        ("srp", 5.0, 197.5, 0.0, 0.0, False, [{"kind": "check", "to_bb": 0.0}], 1),
        ("srp", 5.0, 197.5, 0.0, 0.0, False, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.65}], 0),
        ("srp", 5.0, 197.5, 0.0, 0.0, False, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.35}], 0),
        ("srp", 5.0, 197.5, 0.0, 0.0, False, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 6.25}], 0),
        ("srp", 5.0, 197.5, 0.0, 0.0, False, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.65}, {"kind": "raise", "to_bb": 6.5}], 1),
        ("srp", 5.0, 197.5, 0.0, 0.0, False, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.35}, {"kind": "raise", "to_bb": 11.0}], 1),
        ("srp", 5.0, 197.5, 0.0, 0.0, False, [{"kind": "bet", "to_bb": 1.0}], 1),   # off-tree 20% OOP min-donk
        ("srp", 5.0, 197.5, 0.0, 0.0, False, [{"kind": "bet", "to_bb": 2.5}], 1),   # off-tree 50% OOP donk
        ("srp", 5.0, 97.5, 0.05, 3.0, False, [{"kind": "check", "to_bb": 0.0}], 1),  # 100bb raked
        ("srp", 5.0, 97.5, 0.05, 3.0, False, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.35}], 0),
        # 7 3-bet pots (OOP = BB is aggressor, allow_donk=True)
        ("3bet", 20.0, 190.0, 0.0, 0.0, True, [], 0),
        ("3bet", 20.0, 190.0, 0.0, 0.0, True, [{"kind": "bet", "to_bb": 5.0}], 1),
        ("3bet", 20.0, 190.0, 0.0, 0.0, True, [{"kind": "bet", "to_bb": 13.4}], 1),
        ("3bet", 20.0, 190.0, 0.0, 0.0, True, [{"kind": "check", "to_bb": 0.0}], 1),
        ("3bet", 20.0, 190.0, 0.0, 0.0, True, [{"kind": "bet", "to_bb": 6.6}, {"kind": "raise", "to_bb": 22.0}], 0),
        ("3bet", 20.0, 190.0, 0.0, 0.0, True, [{"kind": "bet", "to_bb": 6.6}, {"kind": "raise", "to_bb": 22.0}, {"kind": "raise", "to_bb": 58.0}], 1),
        ("3bet", 18.0, 91.0, 0.05, 3.0, True, [{"kind": "bet", "to_bb": 6.0}], 1),
        # 5 4-bet pots (IP = BTN is aggressor, allow_donk=False)
        ("4bet", 50.0, 175.0, 0.0, 0.0, False, [{"kind": "check", "to_bb": 0.0}], 1),
        ("4bet", 50.0, 175.0, 0.0, 0.0, False, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 12.5}], 0),
        ("4bet", 50.0, 175.0, 0.0, 0.0, False, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 33.5}], 0),
        ("4bet", 50.0, 175.0, 0.0, 0.0, False, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.5}, {"kind": "raise", "to_bb": 55.0}], 1),
        ("4bet", 44.0, 78.0, 0.05, 3.0, False, [{"kind": "check", "to_bb": 0.0}], 1),
        # 4 Limped pots
        ("limp", 2.0, 199.0, 0.0, 0.0, False, [{"kind": "check", "to_bb": 0.0}], 1),
        ("limp", 2.0, 199.0, 0.0, 0.0, False, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.35}], 0),
        ("limp", 2.0, 199.0, 0.0, 0.0, False, [{"kind": "bet", "to_bb": 1.0}], 1),
        ("limp", 2.0, 199.0, 0.0, 0.0, False, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.5}, {"kind": "raise", "to_bb": 5.0}], 1),
        # 4 Limp-Iso pots (BB aggressor)
        ("iso", 9.0, 195.5, 0.0, 0.0, True, [], 0),
        ("iso", 9.0, 195.5, 0.0, 0.0, True, [{"kind": "bet", "to_bb": 3.0}], 1),
        ("iso", 9.0, 195.5, 0.0, 0.0, True, [{"kind": "check", "to_bb": 0.0}], 1),
        ("iso", 9.0, 195.5, 0.0, 0.0, True, [{"kind": "bet", "to_bb": 6.0}, {"kind": "raise", "to_bb": 19.0}], 0),
    ]
    assert len(hu_flop_defs) == 30
    for i, (ptype, pot, eff, rp, rc, donk, obs, hp) in enumerate(hu_flop_defs):
        b5, tex = BOARD_POOL[i % len(BOARD_POOL)]
        templates.append({
            "spot_id": f"hu_flop_{i + 1:02d}",
            "category": "hu_flop",
            "pot_type": ptype,
            "texture": tex,
            "board": b5[:6],
            "starting_pot_bb": pot,
            "stacks_bb": [eff, eff],
            "rake_pct": rp,
            "rake_cap_bb": rc,
            "allow_oop_donk": donk,
            "obs_flop_for_carry": None,
            "obs_turn_for_carry": None,
            "actions": obs,
            "hero_player": hp,
        })

    # ---- 2. 35 HU Turns ----
    # (pot_type, flop_pot, flop_eff, flop_line, turn_obs, hero_player, rake_pct, rake_cap)
    # flop_line is executed to produce realistic flop-carried ranges entering Turn!
    hu_turn_defs: list[tuple[str, float, float, list[dict[str, Any]], list[dict[str, Any]], int, float, float]] = [
        # SRP check-check -> Turn (deep SPR ~39x)
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [{"kind": "check", "to_bb": 0.0}], 1, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [{"kind": "bet", "to_bb": 3.75}], 1, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [{"kind": "bet", "to_bb": 6.25}], 1, 0.0, 0.0),
        # SRP flop cbet 33% / call -> Turn (pot ~8.3, eff ~195.8)
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.65}, {"kind": "call", "to_bb": 1.65}], [], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.65}, {"kind": "call", "to_bb": 1.65}], [{"kind": "check", "to_bb": 0.0}], 1, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.65}, {"kind": "call", "to_bb": 1.65}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 6.2}], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.65}, {"kind": "call", "to_bb": 1.65}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 12.5}], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.65}, {"kind": "call", "to_bb": 1.65}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 6.2}, {"kind": "raise", "to_bb": 22.0}], 1, 0.0, 0.0),
        # SRP flop cbet 75% / call -> Turn (pot 12.5, eff 193.75)
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.75}, {"kind": "call", "to_bb": 3.75}], [{"kind": "check", "to_bb": 0.0}], 1, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.75}, {"kind": "call", "to_bb": 3.75}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 9.4}], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.75}, {"kind": "call", "to_bb": 3.75}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 18.75}], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.75}, {"kind": "call", "to_bb": 3.75}], [{"kind": "bet", "to_bb": 4.2}], 1, 0.0, 0.0),
        # SRP flop check-raise / call -> Turn (pot 27, eff 186.5)
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.35}, {"kind": "raise", "to_bb": 11.0}, {"kind": "call", "to_bb": 11.0}], [], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.35}, {"kind": "raise", "to_bb": 11.0}, {"kind": "call", "to_bb": 11.0}], [{"kind": "bet", "to_bb": 20.0}], 1, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.35}, {"kind": "raise", "to_bb": 11.0}, {"kind": "call", "to_bb": 11.0}], [{"kind": "bet", "to_bb": 20.0}, {"kind": "raise", "to_bb": 60.0}], 0, 0.0, 0.0),
        # 100bb Raked SRP Turns
        ("srp", 5.0, 97.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.35}, {"kind": "call", "to_bb": 3.35}], [{"kind": "check", "to_bb": 0.0}], 1, 0.05, 3.0),
        ("srp", 5.0, 97.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.35}, {"kind": "call", "to_bb": 3.35}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 8.8}], 0, 0.05, 3.0),
        # 3-bet pots (pot 20, eff 190 -> flop bet/call or x/x -> Turn)
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 6.6}, {"kind": "call", "to_bb": 6.6}], [], 0, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 6.6}, {"kind": "call", "to_bb": 6.6}], [{"kind": "bet", "to_bb": 25.0}], 1, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 6.6}, {"kind": "call", "to_bb": 6.6}], [{"kind": "check", "to_bb": 0.0}], 1, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 6.6}, {"kind": "call", "to_bb": 6.6}], [{"kind": "bet", "to_bb": 25.0}, {"kind": "raise", "to_bb": 75.0}], 0, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 13.4}, {"kind": "call", "to_bb": 13.4}], [], 0, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 13.4}, {"kind": "call", "to_bb": 13.4}], [{"kind": "bet", "to_bb": 35.0}], 1, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [], 0, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 10.0}, {"kind": "call", "to_bb": 10.0}], [{"kind": "check", "to_bb": 0.0}], 1, 0.0, 0.0),
        ("3bet", 18.0, 91.0, [{"kind": "bet", "to_bb": 6.0}, {"kind": "call", "to_bb": 6.0}], [{"kind": "bet", "to_bb": 22.0}], 1, 0.05, 3.0),
        # 4-bet pots (pot 50, eff 175 -> shallow-medium SPR ~2-3.5)
        ("4bet", 50.0, 175.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.5}, {"kind": "call", "to_bb": 16.5}], [], 0, 0.0, 0.0),
        ("4bet", 50.0, 175.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.5}, {"kind": "call", "to_bb": 16.5}], [{"kind": "check", "to_bb": 0.0}], 1, 0.0, 0.0),
        ("4bet", 50.0, 175.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.5}, {"kind": "call", "to_bb": 16.5}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 42.0}], 0, 0.0, 0.0),
        ("4bet", 50.0, 175.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [{"kind": "check", "to_bb": 0.0}], 1, 0.0, 0.0),
        # Limp & Limp-Iso pots
        ("limp", 2.0, 199.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.35}, {"kind": "call", "to_bb": 1.35}], [{"kind": "check", "to_bb": 0.0}], 1, 0.0, 0.0),
        ("limp", 2.0, 199.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.35}, {"kind": "call", "to_bb": 1.35}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.5}], 0, 0.0, 0.0),
        ("iso", 9.0, 195.5, [{"kind": "bet", "to_bb": 3.0}, {"kind": "call", "to_bb": 3.0}], [], 0, 0.0, 0.0),
        ("iso", 9.0, 195.5, [{"kind": "bet", "to_bb": 6.0}, {"kind": "call", "to_bb": 6.0}], [{"kind": "bet", "to_bb": 15.0}], 1, 0.0, 0.0),
    ]
    assert len(hu_turn_defs) == 35
    for i, (ptype, fpot, feff, fline, tobs, hp, rp, rc) in enumerate(hu_turn_defs):
        b5, tex = BOARD_POOL[(i + 7) % len(BOARD_POOL)]
        flop_added = _pot_now_bb(fpot, fline, 2) - fpot
        tpot = round(fpot + flop_added, 2)
        teff = round(feff - flop_added / 2.0, 2)
        templates.append({
            "spot_id": f"hu_turn_{i + 1:02d}",
            "category": "hu_turn",
            "pot_type": ptype,
            "texture": tex,
            "board": b5[:8],
            "starting_pot_bb": tpot,
            "stacks_bb": [teff, teff],
            "rake_pct": rp,
            "rake_cap_bb": rc,
            "allow_oop_donk": True,
            "flop_pot_bb": fpot,
            "flop_eff_bb": feff,
            "flop_allow_donk": ptype in ("3bet", "iso"),
            "obs_flop_for_carry": fline,
            "obs_turn_for_carry": None,
            "actions": tobs,
            "hero_player": hp,
        })

    # ---- 3. 35 HU Rivers ----
    # (pot_type, fpot, feff, fline, tline, robs, hero_player, rp, rc)
    hu_river_defs: list[tuple[str, float, float, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int, float, float]] = [
        # Deep-SPR SRP rivers (SPR 10x - 39x! Directly tests absurd-jam prevention & polarized 200% overbets)
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [{"kind": "check", "to_bb": 0.0}], 1, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.75}, {"kind": "call", "to_bb": 3.75}], [], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.75}, {"kind": "call", "to_bb": 3.75}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 15.6}], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.65}, {"kind": "call", "to_bb": 1.65}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 6.2}, {"kind": "call", "to_bb": 6.2}], [], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.65}, {"kind": "call", "to_bb": 1.65}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 6.2}, {"kind": "call", "to_bb": 6.2}], [{"kind": "check", "to_bb": 0.0}], 1, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.65}, {"kind": "call", "to_bb": 1.65}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 6.2}, {"kind": "call", "to_bb": 6.2}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 25.0}], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.65}, {"kind": "call", "to_bb": 1.65}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 6.2}, {"kind": "call", "to_bb": 6.2}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 41.0}], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.65}, {"kind": "call", "to_bb": 1.65}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 6.2}, {"kind": "call", "to_bb": 6.2}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 15.5}, {"kind": "raise", "to_bb": 52.0}], 1, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.75}, {"kind": "call", "to_bb": 3.75}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 15.0}, {"kind": "call", "to_bb": 15.0}], [{"kind": "check", "to_bb": 0.0}], 1, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.75}, {"kind": "call", "to_bb": 3.75}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 15.0}, {"kind": "call", "to_bb": 15.0}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 53.0}], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.75}, {"kind": "call", "to_bb": 3.75}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 15.0}, {"kind": "call", "to_bb": 15.0}], [{"kind": "bet", "to_bb": 14.0}], 1, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.35}, {"kind": "raise", "to_bb": 11.0}, {"kind": "call", "to_bb": 11.0}], [{"kind": "bet", "to_bb": 20.0}, {"kind": "call", "to_bb": 20.0}], [], 0, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.35}, {"kind": "raise", "to_bb": 11.0}, {"kind": "call", "to_bb": 11.0}], [{"kind": "bet", "to_bb": 20.0}, {"kind": "call", "to_bb": 20.0}], [{"kind": "bet", "to_bb": 50.0}], 1, 0.0, 0.0),
        ("srp", 5.0, 197.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.35}, {"kind": "raise", "to_bb": 11.0}, {"kind": "call", "to_bb": 11.0}], [{"kind": "bet", "to_bb": 20.0}, {"kind": "call", "to_bb": 20.0}], [{"kind": "bet", "to_bb": 50.0}, {"kind": "raise", "to_bb": 166.5}], 0, 0.0, 0.0),
        # 100bb Raked SRP Rivers
        ("srp", 5.0, 97.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.35}, {"kind": "call", "to_bb": 3.35}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 8.8}, {"kind": "call", "to_bb": 8.8}], [{"kind": "check", "to_bb": 0.0}], 1, 0.05, 3.0),
        ("srp", 5.0, 97.5, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.35}, {"kind": "call", "to_bb": 3.35}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 8.8}, {"kind": "call", "to_bb": 8.8}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 22.0}], 0, 0.05, 3.0),
        # 3-Bet Pot Rivers (medium & shallow SPR)
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 6.6}, {"kind": "call", "to_bb": 6.6}], [{"kind": "bet", "to_bb": 25.0}, {"kind": "call", "to_bb": 25.0}], [], 0, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 6.6}, {"kind": "call", "to_bb": 6.6}], [{"kind": "bet", "to_bb": 25.0}, {"kind": "call", "to_bb": 25.0}], [{"kind": "bet", "to_bb": 62.0}], 1, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 6.6}, {"kind": "call", "to_bb": 6.6}], [{"kind": "bet", "to_bb": 25.0}, {"kind": "call", "to_bb": 25.0}], [{"kind": "allin", "to_bb": 158.4}], 1, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 6.6}, {"kind": "call", "to_bb": 6.6}], [{"kind": "bet", "to_bb": 25.0}, {"kind": "call", "to_bb": 25.0}], [{"kind": "check", "to_bb": 0.0}], 1, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 6.6}, {"kind": "call", "to_bb": 6.6}], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [], 0, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 6.6}, {"kind": "call", "to_bb": 6.6}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 22.0}, {"kind": "call", "to_bb": 22.0}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 55.0}], 0, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 13.4}, {"kind": "call", "to_bb": 13.4}], [{"kind": "bet", "to_bb": 35.0}, {"kind": "call", "to_bb": 35.0}], [], 0, 0.0, 0.0),
        ("3bet", 20.0, 190.0, [{"kind": "bet", "to_bb": 13.4}, {"kind": "call", "to_bb": 13.4}], [{"kind": "bet", "to_bb": 35.0}, {"kind": "call", "to_bb": 35.0}], [{"kind": "bet", "to_bb": 40.0}, {"kind": "allin", "to_bb": 141.6}], 0, 0.0, 0.0),
        ("3bet", 18.0, 91.0, [{"kind": "bet", "to_bb": 6.0}, {"kind": "call", "to_bb": 6.0}], [{"kind": "bet", "to_bb": 22.0}, {"kind": "call", "to_bb": 22.0}], [{"kind": "allin", "to_bb": 63.0}], 1, 0.05, 3.0),
        # 4-Bet Pot Rivers (SPR 0.7 - 2.0)
        ("4bet", 50.0, 175.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.5}, {"kind": "call", "to_bb": 16.5}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 42.0}, {"kind": "call", "to_bb": 42.0}], [], 0, 0.0, 0.0),
        ("4bet", 50.0, 175.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.5}, {"kind": "call", "to_bb": 16.5}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 42.0}, {"kind": "call", "to_bb": 42.0}], [{"kind": "check", "to_bb": 0.0}, {"kind": "allin", "to_bb": 116.5}], 0, 0.0, 0.0),
        ("4bet", 50.0, 175.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.5}, {"kind": "call", "to_bb": 16.5}], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [], 0, 0.0, 0.0),
        ("4bet", 50.0, 175.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.5}, {"kind": "call", "to_bb": 16.5}], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 62.0}], 0, 0.0, 0.0),
        # Limp & Limp-Iso Deep Rivers (tests extreme SPR 20-45x!)
        ("limp", 2.0, 199.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.35}, {"kind": "call", "to_bb": 1.35}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.5}, {"kind": "call", "to_bb": 3.5}], [], 0, 0.0, 0.0),
        ("limp", 2.0, 199.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.35}, {"kind": "call", "to_bb": 1.35}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 3.5}, {"kind": "call", "to_bb": 3.5}], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 14.0}], 0, 0.0, 0.0),
        ("limp", 2.0, 199.0, [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], [{"kind": "bet", "to_bb": 1.5}, {"kind": "call", "to_bb": 1.5}], [{"kind": "bet", "to_bb": 6.0}], 1, 0.0, 0.0),
        ("iso", 9.0, 195.5, [{"kind": "bet", "to_bb": 3.0}, {"kind": "call", "to_bb": 3.0}], [{"kind": "bet", "to_bb": 11.0}, {"kind": "call", "to_bb": 11.0}], [], 0, 0.0, 0.0),
        ("iso", 9.0, 195.5, [{"kind": "bet", "to_bb": 6.0}, {"kind": "call", "to_bb": 6.0}], [{"kind": "bet", "to_bb": 16.0}, {"kind": "call", "to_bb": 16.0}], [{"kind": "bet", "to_bb": 40.0}], 1, 0.0, 0.0),
    ]
    assert len(hu_river_defs) == 35
    for i, (ptype, fpot, feff, fline, tline, robs, hp, rp, rc) in enumerate(hu_river_defs):
        b5, tex = BOARD_POOL[(i + 15) % len(BOARD_POOL)]
        f_add = _pot_now_bb(fpot, fline, 2) - fpot
        tpot = round(fpot + f_add, 2)
        teff = round(feff - f_add / 2.0, 2)
        t_add = _pot_now_bb(tpot, tline, 2) - tpot
        rpot = round(tpot + t_add, 2)
        reff = round(teff - t_add / 2.0, 2)
        templates.append({
            "spot_id": f"hu_river_{i + 1:02d}",
            "category": "hu_river",
            "pot_type": ptype,
            "texture": tex,
            "board": b5,
            "starting_pot_bb": rpot,
            "stacks_bb": [reff, reff],
            "rake_pct": rp,
            "rake_cap_bb": rc,
            "allow_oop_donk": True,
            "flop_pot_bb": fpot,
            "flop_eff_bb": feff,
            "turn_pot_bb": tpot,
            "turn_eff_bb": teff,
            "flop_allow_donk": ptype in ("3bet", "iso"),
            "obs_flop_for_carry": fline,
            "obs_turn_for_carry": tline,
            "actions": robs,
            "hero_player": hp,
        })

    # ---- 4. 25 3-Way Turns ----
    # (mw_type, pot_bb, stacks_bb, obs, hero_player, rake_pct, rake_cap)
    mw3_turn_defs: list[tuple[str, float, list[float], list[dict[str, Any]], int, float, float]] = [
        ("3w_co_btn_bb", 12.0, [95.0, 95.0, 95.0], [], 0, 0.05, 3.0),
        ("3w_co_btn_bb", 12.0, [95.0, 95.0, 95.0], [{"kind": "check", "to_bb": 0.0}], 1, 0.05, 3.0),
        ("3w_co_btn_bb", 12.0, [95.0, 95.0, 95.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], 2, 0.05, 3.0),
        ("3w_co_btn_bb", 16.0, [93.0, 93.0, 93.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 8.0}], 2, 0.05, 3.0),
        ("3w_co_btn_bb", 16.0, [93.0, 93.0, 93.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 8.0}, {"kind": "call", "to_bb": 8.0}], 0, 0.05, 3.0),
        ("3w_co_btn_bb", 18.0, [92.0, 42.0, 85.0], [{"kind": "check", "to_bb": 0.0}], 1, 0.05, 3.0),   # unequal stacks
        ("3w_co_btn_bb", 18.0, [92.0, 42.0, 85.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 12.0}], 2, 0.05, 3.0),
        ("3w_utg_btn_bb", 14.0, [94.0, 94.0, 94.0], [], 0, 0.05, 3.0),
        ("3w_utg_btn_bb", 14.0, [94.0, 94.0, 94.0], [{"kind": "check", "to_bb": 0.0}], 1, 0.05, 3.0),
        ("3w_utg_btn_bb", 14.0, [94.0, 94.0, 94.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 7.0}], 2, 0.05, 3.0),
        ("3w_utg_btn_bb", 14.0, [94.0, 94.0, 94.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 10.5}, {"kind": "call", "to_bb": 10.5}], 0, 0.05, 3.0),
        ("3w_utg_btn_bb", 20.0, [35.0, 90.0, 65.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 15.0}], 2, 0.05, 3.0),  # unequal stacks
        ("3w_utg_btn_bb", 14.0, [35.0, 35.0, 35.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], 2, 0.0, 0.0),  # 40bb tournament
        ("3w_btn_sb_bb", 11.0, [96.0, 96.0, 96.0], [], 0, 0.05, 3.0),
        ("3w_btn_sb_bb", 11.0, [96.0, 96.0, 96.0], [{"kind": "check", "to_bb": 0.0}], 1, 0.05, 3.0),
        ("3w_btn_sb_bb", 11.0, [96.0, 96.0, 96.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], 2, 0.05, 3.0),
        ("3w_btn_sb_bb", 15.0, [94.0, 94.0, 94.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 10.0}], 0, 0.05, 3.0),
        ("3w_btn_sb_bb", 15.0, [94.0, 94.0, 94.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 10.0}, {"kind": "call", "to_bb": 10.0}], 1, 0.05, 3.0),
        ("3w_btn_sb_bb", 15.0, [50.0, 100.0, 75.0], [{"kind": "bet", "to_bb": 5.0}], 1, 0.05, 3.0),   # OOP lead unequal
        ("3w_btn_sb_bb", 15.0, [50.0, 100.0, 75.0], [{"kind": "bet", "to_bb": 5.0}, {"kind": "call", "to_bb": 5.0}], 2, 0.05, 3.0),
        ("3w_3bet", 32.0, [85.0, 85.0, 85.0], [], 0, 0.05, 3.0),
        ("3w_3bet", 32.0, [85.0, 85.0, 85.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], 2, 0.05, 3.0),
        ("3w_3bet", 32.0, [85.0, 85.0, 85.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.0}], 0, 0.05, 3.0),
        ("3w_3bet", 36.0, [48.0, 82.0, 82.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 24.0}, {"kind": "call", "to_bb": 24.0}], 1, 0.05, 3.0),
        ("3w_3bet", 30.0, [32.0, 32.0, 32.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], 2, 0.0, 0.0),
    ]
    assert len(mw3_turn_defs) == 25
    for i, (mtype, pot, stks, obs, hp, rp, rc) in enumerate(mw3_turn_defs):
        b5, tex = BOARD_POOL[(i + 23) % len(BOARD_POOL)]
        templates.append({
            "spot_id": f"mw3_turn_{i + 1:02d}",
            "category": "mw3_turn",
            "pot_type": mtype,
            "texture": tex,
            "board": b5[:8],
            "starting_pot_bb": pot,
            "stacks_bb": list(stks),
            "rake_pct": rp,
            "rake_cap_bb": rc,
            "allow_oop_donk": True,
            "obs_flop_for_carry": None,
            "obs_turn_for_carry": None,
            "actions": obs,
            "hero_player": hp,
        })

    # ---- 5. 25 3-Way Rivers ----
    mw3_river_defs: list[tuple[str, float, list[float], list[dict[str, Any]], int, float, float]] = [
        ("3w_co_btn_bb", 18.0, [88.0, 88.0, 88.0], [], 0, 0.05, 3.0),
        ("3w_co_btn_bb", 18.0, [88.0, 88.0, 88.0], [{"kind": "check", "to_bb": 0.0}], 1, 0.05, 3.0),
        ("3w_co_btn_bb", 18.0, [88.0, 88.0, 88.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], 2, 0.05, 3.0),
        ("3w_co_btn_bb", 24.0, [84.0, 84.0, 84.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.0}], 2, 0.05, 3.0),
        ("3w_co_btn_bb", 24.0, [84.0, 84.0, 84.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.0}, {"kind": "call", "to_bb": 16.0}], 0, 0.05, 3.0),
        ("3w_co_btn_bb", 26.0, [85.0, 30.0, 72.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "allin", "to_bb": 30.0}], 2, 0.05, 3.0),  # side-pot jam
        ("3w_co_btn_bb", 26.0, [85.0, 30.0, 72.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "allin", "to_bb": 30.0}, {"kind": "call", "to_bb": 30.0}], 0, 0.05, 3.0),
        ("3w_utg_btn_bb", 22.0, [86.0, 86.0, 86.0], [], 0, 0.05, 3.0),
        ("3w_utg_btn_bb", 22.0, [86.0, 86.0, 86.0], [{"kind": "check", "to_bb": 0.0}], 1, 0.05, 3.0),
        ("3w_utg_btn_bb", 22.0, [86.0, 86.0, 86.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.5}], 2, 0.05, 3.0),
        ("3w_utg_btn_bb", 22.0, [86.0, 86.0, 86.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.5}, {"kind": "call", "to_bb": 16.5}], 0, 0.05, 3.0),
        ("3w_utg_btn_bb", 28.0, [24.0, 80.0, 58.0], [{"kind": "bet", "to_bb": 12.0}], 1, 0.05, 3.0),
        ("3w_utg_btn_bb", 20.0, [28.0, 28.0, 28.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], 2, 0.0, 0.0),
        ("3w_btn_sb_bb", 16.0, [90.0, 90.0, 90.0], [], 0, 0.05, 3.0),
        ("3w_btn_sb_bb", 16.0, [90.0, 90.0, 90.0], [{"kind": "check", "to_bb": 0.0}], 1, 0.05, 3.0),
        ("3w_btn_sb_bb", 16.0, [90.0, 90.0, 90.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], 2, 0.05, 3.0),
        ("3w_btn_sb_bb", 22.0, [88.0, 88.0, 88.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.5}], 0, 0.05, 3.0),
        ("3w_btn_sb_bb", 22.0, [88.0, 88.0, 88.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 16.5}, {"kind": "call", "to_bb": 16.5}], 1, 0.05, 3.0),
        ("3w_btn_sb_bb", 22.0, [40.0, 90.0, 65.0], [{"kind": "bet", "to_bb": 15.0}], 1, 0.05, 3.0),
        ("3w_btn_sb_bb", 22.0, [40.0, 90.0, 65.0], [{"kind": "bet", "to_bb": 15.0}, {"kind": "raise", "to_bb": 42.0}], 2, 0.05, 3.0),
        ("3w_3bet", 48.0, [72.0, 72.0, 72.0], [], 0, 0.05, 3.0),
        ("3w_3bet", 48.0, [72.0, 72.0, 72.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], 2, 0.05, 3.0),
        ("3w_3bet", 48.0, [72.0, 72.0, 72.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 36.0}], 0, 0.05, 3.0),
        ("3w_3bet", 52.0, [34.0, 68.0, 68.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}, {"kind": "allin", "to_bb": 68.0}], 0, 0.05, 3.0),
        ("3w_3bet", 44.0, [26.0, 26.0, 26.0], [{"kind": "check", "to_bb": 0.0}, {"kind": "check", "to_bb": 0.0}], 2, 0.0, 0.0),
    ]
    assert len(mw3_river_defs) == 25
    for i, (mtype, pot, stks, obs, hp, rp, rc) in enumerate(mw3_river_defs):
        b5, tex = BOARD_POOL[(i + 31) % len(BOARD_POOL)]
        templates.append({
            "spot_id": f"mw3_river_{i + 1:02d}",
            "category": "mw3_river",
            "pot_type": mtype,
            "texture": tex,
            "board": b5,
            "starting_pot_bb": pot,
            "stacks_bb": list(stks),
            "rake_pct": rp,
            "rake_cap_bb": rc,
            "allow_oop_donk": True,
            "obs_flop_for_carry": None,
            "obs_turn_for_carry": None,
            "actions": obs,
            "hero_player": hp,
        })

    assert len(templates) == 150
    return templates


# ------------------------------------------------------------------ offline ground-truth generator
def _carry_from_res(res: dict[str, Any], n: int) -> list[str] | None:
    carry = extract_carry(res, list(range(n)))
    if carry is None:
        return None
    out = []
    for p in range(n):
        h = carry["hands"].get(p)
        if not h:
            return None
        out.append(_combo_string(h))
    return out


def _gt_menu_for_hu_turn(spr: float, turn_agg_seen: int, wide_ok: bool) -> dict[str, Any]:
    """Superset ground-truth Turn menu covering every live Turn size (33, 50, 75, 125, 150)."""
    if wide_ok:
        return {
            "bet_pcts": [33.0, 50.0, 75.0, 125.0, 150.0],
            "raise_pcts": [60.0],
            "bet_allin": spr <= 4.0,
            "raise_allin": True,
            "max_raises": 3 if (turn_agg_seen >= 2 or spr <= 6.0) else 2,
        }
    return {
        "bet_pcts": [33.0, 75.0, 150.0],
        "raise_pcts": [60.0],
        "bet_allin": spr <= 4.0,
        "raise_allin": True,
        "max_raises": 3 if turn_agg_seen >= 2 else 2,
    }


def _gt_menu_for_hu_river(spr: float) -> dict[str, Any]:
    """Superset ground-truth River menu covering every live River size + intermediate sizes."""
    return {
        "bet_pcts": [25.0, 33.0, 50.0, 75.0, 100.0, 125.0, 150.0, 200.0],
        "raise_pcts": [60.0, 125.0],
        "bet_allin": True,
        "raise_allin": True,
        "max_raises": 3,
    }


def generate_suite(
    out_path: str = DEFAULT_SUITE_PATH,
    bp_hu_path: str | None = None,
    buckets_hu_path: str | None = None,
    bp_mw_path: str | None = None,
    buckets_mw_path: str | None = None,
    gtopen_port: int = DEFAULT_GTOPEN_BENCH_PORT,
    num_threads: int = 8,
    mw_gt_ms: int = 6000,
    hu_turn_gt_ms: int = 18000,
    hu_river_gt_ms: int = 15000,
    hu_flop_target_pct: float = 0.12,
    hu_flop_timeout_s: float = 35.0,
    categories: set[str] | None = None,
    limit: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Generate and solve the frozen 150-spot ground-truth suite offline on desktop hardware."""
    t_start = time.time()
    bp_hu = bp_hu_path or DEFAULT_HU200_BP
    bkt_hu = buckets_hu_path or DEFAULT_BUCKETS
    auto_mw_bp, auto_mw_bkt = find_best_blueprint(bp_mw_path, buckets_mw_path)

    srv_hu = SolverV2Server(
        blueprint_path=bp_hu if os.path.isfile(bp_hu) else None,
        buckets_file=bkt_hu if os.path.isfile(bkt_hu) else None,
    )
    srv_mw = SolverV2Server(
        blueprint_path=auto_mw_bp if (auto_mw_bp and os.path.isfile(auto_mw_bp)) else None,
        buckets_file=auto_mw_bkt if (auto_mw_bkt and os.path.isfile(auto_mw_bkt)) else None,
    )
    gpu_flop = GtopenFlopSolver(
        port=gtopen_port,
        target_exploit_pct=hu_flop_target_pct,
        max_iterations=1000,
        solve_timeout_s=hu_flop_timeout_s,
    )

    spots_out: list[dict[str, Any]] = []
    try:
        info_hu = srv_hu.start()
        pf_hu = srv_hu.request({"cmd": "preflop", "min_prob": 0.0}).get("lines") or {} if info_hu.get("has_blueprint") else {}
        info_mw = srv_mw.start()
        pf_mw = srv_mw.request({"cmd": "preflop", "min_prob": 0.0}).get("lines") or {} if info_mw.get("has_blueprint") else {}
        has_gpu = gpu_flop.start()

        if verbose:
            print(
                f"[spot_suite] started servers: hu_bp={info_hu.get('has_blueprint')} "
                f"mw_bp={info_mw.get('has_blueprint')} gtopen_gpu={has_gpu}",
                flush=True,
            )

        hu_base = _make_hu_base_ranges(pf_hu)
        mw_base = _make_mw3_base_ranges(pf_mw)
        templates = build_spot_templates()
        if categories:
            templates = [t for t in templates if t["category"] in categories]
        if limit is not None:
            templates = templates[:limit]

        # Carry cache during generation to avoid solving identical (board[:6], ptype, fline) twice
        carry_memo: dict[tuple, list[str]] = {}

        for idx, tmpl in enumerate(templates, start=1):
            st0 = time.time()
            cat = tmpl["category"]
            board = tmpl["board"]
            hp = int(tmpl["hero_player"])
            obs = list(tmpl["actions"])
            pot = float(tmpl["starting_pot_bb"])
            stacks = [float(x) for x in tmpl["stacks_bb"]]
            rp = float(tmpl["rake_pct"])
            rc = float(tmpl["rake_cap_bb"])

            if cat.startswith("hu_"):
                oop0, ip0, pkey = hu_base[tmpl["pot_type"]]
                ranges = [oop0, ip0]
            else:
                rlist, pkey = mw_base[tmpl["pot_type"]]
                ranges = list(rlist)

            # Build authentic narrowed ranges for HU Turn / HU River via upstream flop/turn carry
            if cat in ("hu_turn", "hu_river") and tmpl.get("obs_flop_for_carry"):
                f_board = board[:6]
                f_obs = tmpl["obs_flop_for_carry"]
                f_key = (f_board, tmpl["pot_type"], json.dumps(f_obs, sort_keys=True), rp, rc)
                if f_key in carry_memo:
                    ranges = list(carry_memo[f_key])
                else:
                    # Fast flop solve (GPU if available else solver_v2) purely to produce realistic carried ranges
                    f_res = None
                    if has_gpu:
                        f_res = gpu_flop.search_flop(
                            board=f_board,
                            pot_bb=float(tmpl["flop_pot_bb"]),
                            eff_bb=float(tmpl["flop_eff_bb"]),
                            range_oop=ranges[0],
                            range_ip=ranges[1],
                            allow_oop_donk=bool(tmpl.get("flop_allow_donk", False)),
                            obs_flop=f_obs,
                            hero_player=0,
                            hero_combo="",
                            rake_pct=rp,
                            rake_cap_bb=rc,
                        )
                    if f_res is None:
                        f_res = srv_hu.search({
                            "board": f_board,
                            "starting_pot_bb": float(tmpl["flop_pot_bb"]),
                            "stacks_bb": [float(tmpl["flop_eff_bb"])] * 2,
                            "ranges": ranges,
                            "actions": f_obs,
                            "rake_pct": rp,
                            "rake_cap_bb": rc,
                            "preflop_key": pkey,
                            "allow_oop_donk": bool(tmpl.get("flop_allow_donk", False)),
                            "time_budget_ms": 1500,
                            "k_continuations": 4,
                            "num_threads": num_threads,
                        })
                    carried = _carry_from_res(f_res, 2)
                    if carried is not None:
                        ranges = carried
                        carry_memo[f_key] = list(carried)

            if cat == "hu_river" and tmpl.get("obs_turn_for_carry"):
                t_board = board[:8]
                t_obs = tmpl["obs_turn_for_carry"]
                t_res = srv_hu.search({
                    "board": t_board,
                    "starting_pot_bb": float(tmpl["turn_pot_bb"]),
                    "stacks_bb": [float(tmpl["turn_eff_bb"])] * 2,
                    "ranges": ranges,
                    "actions": t_obs,
                    "rake_pct": rp,
                    "rake_cap_bb": rc,
                    "preflop_key": pkey,
                    "time_budget_ms": 2500,
                    "k_continuations": 4,
                    "num_threads": num_threads,
                })
                carried = _carry_from_res(t_res, 2)
                if carried is not None:
                    ranges = carried

            # Solve ground-truth reference
            gt_res: dict[str, Any] | None = None
            gt_engine = ""
            if cat == "hu_flop":
                if has_gpu:
                    gt_res = gpu_flop.search_flop(
                        board=board,
                        pot_bb=pot,
                        eff_bb=min(stacks),
                        range_oop=ranges[0],
                        range_ip=ranges[1],
                        allow_oop_donk=bool(tmpl["allow_oop_donk"]),
                        obs_flop=obs,
                        hero_player=hp,
                        hero_combo="",
                        rake_pct=rp,
                        rake_cap_bb=rc,
                    )
                    gt_engine = "gtopen_gpu_gt"
                if gt_res is None:
                    gt_res = srv_hu.search({
                        "board": board,
                        "starting_pot_bb": pot,
                        "stacks_bb": stacks,
                        "ranges": ranges,
                        "actions": obs,
                        "rake_pct": rp,
                        "rake_cap_bb": rc,
                        "preflop_key": pkey,
                        "allow_oop_donk": bool(tmpl["allow_oop_donk"]),
                        "time_budget_ms": 12000,
                        "k_continuations": 4,
                        "num_threads": num_threads,
                    })
                    gt_engine = "solver_v2_mccfr_gt"
            elif cat == "hu_turn":
                spr = min(stacks) / max(pot, 1e-6)
                agg_seen = sum(1 for a in obs if a["kind"] in ("bet", "raise", "allin"))
                # Try wide 5-size Turn menu; exact_hu returns exact if within 256MB, else retry 3-size
                for wide_ok in (True, False):
                    res_try = srv_hu.search({
                        "board": board,
                        "starting_pot_bb": pot,
                        "stacks_bb": stacks,
                        "ranges": ranges,
                        "actions": obs,
                        "rake_pct": rp,
                        "rake_cap_bb": rc,
                        "preflop_key": pkey,
                        "menu": _gt_menu_for_hu_turn(spr, agg_seen, wide_ok=wide_ok),
                        "target_exploit_pct": 0.05,
                        "time_budget_ms": hu_turn_gt_ms,
                        "num_threads": num_threads,
                    })
                    if res_try.get("exploit_pct") is not None or not wide_ok:
                        gt_res = res_try
                        gt_engine = "exact_hu_turn_gt_5sz" if (wide_ok and res_try.get("exploit_pct") is not None) else "exact_hu_turn_gt_3sz"
                        break
            elif cat == "hu_river":
                spr = min(stacks) / max(pot, 1e-6)
                gt_res = srv_hu.search({
                    "board": board,
                    "starting_pot_bb": pot,
                    "stacks_bb": stacks,
                    "ranges": ranges,
                    "actions": obs,
                    "rake_pct": rp,
                    "rake_cap_bb": rc,
                    "preflop_key": pkey,
                    "menu": _gt_menu_for_hu_river(spr),
                    "target_exploit_pct": 0.03,
                    "time_budget_ms": hu_river_gt_ms,
                    "num_threads": num_threads,
                })
                gt_engine = "exact_hu_river_gt"
            else:
                # 3-way Turn or 3-way River offline high-budget MCCFR reference
                gt_res = srv_mw.search({
                    "board": board,
                    "starting_pot_bb": pot,
                    "stacks_bb": stacks,
                    "ranges": ranges,
                    "actions": obs,
                    "rake_pct": rp,
                    "rake_cap_bb": rc,
                    "preflop_key": pkey,
                    "time_budget_ms": mw_gt_ms,
                    "k_continuations": 4,
                    "num_threads": num_threads,
                    "seed": 20261205 + idx * 97,
                })
                gt_engine = "solver_v2_mw3_mccfr_gt"

            assert gt_res is not None
            gt_acts = gt_res.get("actions") or []
            gt_hands = gt_res.get("hands") or []
            gt_player = gt_res.get("player")
            if gt_player is not None:
                hp = int(gt_player)
            selected = _select_hero_combos(gt_hands, k=4)
            if not gt_acts or not selected:
                raise RuntimeError(
                    f"ground-truth solve for {tmpl['spot_id']} produced empty actions/combos "
                    f"(street_ended={gt_res.get('street_ended')}, acts={len(gt_acts)}, hands={len(gt_hands)})"
                )

            spot_rec = {
                "spot_id": tmpl["spot_id"],
                "category": cat,
                "pot_type": tmpl["pot_type"],
                "texture": tmpl["texture"],
                "board": board,
                "starting_pot_bb": pot,
                "pot_now_bb": round(_pot_now_bb(pot, obs, len(stacks)), 2),
                "stacks_bb": stacks,
                "rake_pct": rp,
                "rake_cap_bb": rc,
                "allow_oop_donk": bool(tmpl["allow_oop_donk"]),
                "preflop_key": pkey,
                "ranges": ranges,
                "actions": obs,
                "hero_player": hp,
                "gt_engine": gt_engine,
                "gt_exploit_pct": gt_res.get("exploit_pct"),
                "gt_iterations": int(gt_res.get("iterations") or 0),
                "gt_elapsed_ms": round(float(gt_res.get("elapsed_ms") or (time.time() - st0) * 1000.0), 1),
                "gt_actions": [
                    {
                        "kind": str(a["kind"]).lower(),
                        "label": str(a.get("label") or ""),
                        "to_bb": round(float(a.get("to_bb") or 0.0), 2),
                    }
                    for a in gt_acts
                ],
                "hero_combos": [
                    {
                        "combo": _canon_combo(str(h["combo"])),
                        "weight": round(float(h.get("weight") or 0.0), 4),
                        "gt_strategy": [round(float(x), 4) for x in h["strategy"]],
                        "gt_evs_bb": [round(float(e), 4) for e in h["evs_bb"]],
                    }
                    for h in selected
                ],
            }
            spots_out.append(spot_rec)
            if verbose:
                ep = spot_rec["gt_exploit_pct"]
                ep_s = f"{ep:.3f}%" if ep is not None else "n/a"
                print(
                    f"  [{idx:3d}/{len(templates)}] {spot_rec['spot_id']:12s} {cat:9s} "
                    f"board={board:10s} pot={spot_rec['pot_now_bb']:5.1f} "
                    f"gt={gt_engine:20s} iters={spot_rec['gt_iterations']:6d} "
                    f"expl={ep_s:7s} combos={len(selected)} ({time.time() - st0:.2f}s)",
                    flush=True,
                )
    finally:
        gpu_flop.close()
        srv_hu.close()
        srv_mw.close()

    suite = {
        "version": SUITE_VERSION,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_secs": round(time.time() - t_start, 2),
        "num_spots": len(spots_out),
        "num_decisions": sum(len(s["hero_combos"]) for s in spots_out),
        "spots": spots_out,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(suite, f, separators=(",", ":"))
    os.replace(tmp, out_path)
    if verbose:
        print(
            f"[spot_suite] saved {len(spots_out)} spots ({suite['num_decisions']} decisions) "
            f"-> {out_path} in {suite['elapsed_secs']:.1f}s",
            flush=True,
        )
    return suite


# ------------------------------------------------------------------ live grader
def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] + frac * (s[hi] - s[lo])


def summarize_grades(records: list[dict[str, Any]], sla_ms: float = 5000.0) -> dict[str, Any]:
    """Aggregate per-spot grading results into category + overall metrics."""
    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"spots": 0, "decisions": 0}
        lats = [float(r["elapsed_ms"]) for r in rows]
        dec_ev_mbb = [float(d["ev_loss_mbb"]) for r in rows for d in r["decisions"]]
        dec_pot_pct = [float(d["ev_loss_pot_pct"]) for r in rows for d in r["decisions"]]
        dec_tv = [float(d["tv_dist"]) for r in rows for d in r["decisions"]]
        expls = [float(r["live_exploit_pct"]) for r in rows if r.get("live_exploit_pct") is not None]
        illegal = sum(1 for r in rows for d in r["decisions"] if d.get("illegal"))
        overjam = sum(1 for r in rows for d in r["decisions"] if d.get("absurd_overjam"))
        dom_leak = sum(1 for r in rows for d in r["decisions"] if d.get("dominated_leak"))
        sla_over = sum(1 for x in lats if x > sla_ms)
        return {
            "spots": len(rows),
            "decisions": len(dec_ev_mbb),
            "mean_ev_loss_mbb": round(statistics.mean(dec_ev_mbb), 2) if dec_ev_mbb else 0.0,
            "median_ev_loss_mbb": round(_percentile(dec_ev_mbb, 50), 2) if dec_ev_mbb else 0.0,
            "p95_ev_loss_mbb": round(_percentile(dec_ev_mbb, 95), 2) if dec_ev_mbb else 0.0,
            "max_ev_loss_mbb": round(max(dec_ev_mbb), 2) if dec_ev_mbb else 0.0,
            "mean_ev_loss_pot_pct": round(statistics.mean(dec_pot_pct), 4) if dec_pot_pct else 0.0,
            "mean_tv_dist": round(statistics.mean(dec_tv), 4) if dec_tv else 0.0,
            "mean_exploit_pct": round(statistics.mean(expls), 4) if expls else None,
            "p50_ms": round(_percentile(lats, 50), 1),
            "p95_ms": round(_percentile(lats, 95), 1),
            "max_ms": round(max(lats), 1),
            "sla_violations": sla_over,
            "illegal_actions": illegal,
            "absurd_overjams": overjam,
            "dominated_leaks": dom_leak,
        }

    cats = sorted({r["category"] for r in records})
    by_cat = {c: _agg([r for r in records if r["category"] == c]) for c in cats}
    hu_rows = [r for r in records if r["category"].startswith("hu_")]
    mw_rows = [r for r in records if r["category"].startswith("mw3_")]
    worst = sorted(
        [
            {
                "spot_id": r["spot_id"],
                "category": r["category"],
                "board": r["board"],
                "pot_now_bb": r["pot_now_bb"],
                "combo": d["combo"],
                "ev_loss_mbb": d["ev_loss_mbb"],
                "ev_loss_pot_pct": d["ev_loss_pot_pct"],
                "elapsed_ms": r["elapsed_ms"],
                "absurd_overjam": d["absurd_overjam"],
                "dominated_leak": d["dominated_leak"],
            }
            for r in records
            for d in r["decisions"]
        ],
        key=lambda x: x["ev_loss_mbb"],
        reverse=True,
    )[:15]
    return {
        "overall": _agg(records),
        "hu_overall": _agg(hu_rows),
        "mw3_overall": _agg(mw_rows),
        "by_category": by_cat,
        "worst_decisions": worst,
    }


def grade_suite(
    suite_path: str = DEFAULT_SUITE_PATH,
    out_path: str | None = None,
    bp_hu_path: str | None = None,
    buckets_hu_path: str | None = None,
    bp_mw_path: str | None = None,
    buckets_mw_path: str | None = None,
    flop_engine: str = "auto",
    turn_net_path: str | None = None,
    gtopen_port: int = DEFAULT_GTOPEN_BENCH_PORT,
    gtopen_target_pct: float = 0.45,
    flop_time_ms: int = 3500,
    turn_time_ms: int = 4000,
    river_time_ms: int = 2000,
    mw_time_ms: int = 4000,
    num_threads: int = 8,
    sla_ms: float = 5000.0,
    categories: set[str] | None = None,
    limit: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the live production engines under real-time budgets across the frozen 150-spot suite."""
    with open(suite_path, "r", encoding="utf-8") as f:
        suite = json.load(f)

    spots = list(suite["spots"])
    if categories:
        spots = [s for s in spots if s["category"] in categories]
    if limit is not None:
        spots = spots[:limit]

    bp_hu = bp_hu_path or DEFAULT_HU200_BP
    bkt_hu = buckets_hu_path or DEFAULT_BUCKETS
    auto_mw_bp, auto_mw_bkt = find_best_blueprint(bp_mw_path, buckets_mw_path)
    resolved_tvn = find_best_turn_net(turn_net_path)
    fe = str(flop_engine).lower()
    use_valuenet = fe == "valuenet" or (fe == "auto" and resolved_tvn is not None)
    if fe == "valuenet" and resolved_tvn is None:
        raise FileNotFoundError("flop_engine='valuenet' requested but no TurnValueNet (.tvn) found")

    need_hu = any(s["category"].startswith("hu_") for s in spots)
    need_mw = any(s["category"].startswith("mw3_") for s in spots)
    need_gpu = (fe == "gtopen" or (fe == "auto" and not use_valuenet)) and any(
        s["category"] == "hu_flop" for s in spots
    )

    srv_hu = SolverV2Server(
        blueprint_path=bp_hu if os.path.isfile(bp_hu) else None,
        buckets_file=bkt_hu if os.path.isfile(bkt_hu) else None,
        turn_net_path=resolved_tvn if use_valuenet else None,
    ) if need_hu else None
    srv_mw = SolverV2Server(
        blueprint_path=auto_mw_bp if (auto_mw_bp and os.path.isfile(auto_mw_bp)) else None,
        buckets_file=auto_mw_bkt if (auto_mw_bkt and os.path.isfile(auto_mw_bkt)) else None,
    ) if need_mw else None
    gpu_flop = GtopenFlopSolver(
        port=gtopen_port,
        target_exploit_pct=gtopen_target_pct,
    ) if need_gpu else None

    records: list[dict[str, Any]] = []
    t_all = time.time()
    try:
        if srv_hu is not None:
            srv_hu.start()
        if srv_mw is not None:
            srv_mw.start()
        has_gpu = gpu_flop.start() if gpu_flop is not None else False

        for idx, spot in enumerate(spots, start=1):
            cat = spot["category"]
            board = spot["board"]
            pot = float(spot["starting_pot_bb"])
            pot_now = float(spot["pot_now_bb"])
            stacks = [float(x) for x in spot["stacks_bb"]]
            ranges = list(spot["ranges"])
            obs = list(spot["actions"])
            hp = int(spot["hero_player"])
            rp = float(spot["rake_pct"])
            rc = float(spot["rake_cap_bb"])
            pkey = spot.get("preflop_key")
            allow_donk = bool(spot.get("allow_oop_donk", True))
            first_combo = spot["hero_combos"][0]["combo"]

            t0 = time.perf_counter()
            live_res: dict[str, Any] | None = None
            live_engine = ""
            if cat == "hu_flop" and has_gpu and gpu_flop is not None:
                live_res = gpu_flop.search_flop(
                    board=board,
                    pot_bb=pot,
                    eff_bb=min(stacks),
                    range_oop=ranges[0],
                    range_ip=ranges[1],
                    allow_oop_donk=allow_donk,
                    obs_flop=obs,
                    hero_player=hp,
                    hero_combo=first_combo,
                    rake_pct=rp,
                    rake_cap_bb=rc,
                )
                if live_res is not None:
                    live_engine = "gtopen_gpu"

            if live_res is None:
                srv = srv_hu if cat.startswith("hu_") else srv_mw
                assert srv is not None
                budget_ms = {
                    "hu_flop": flop_time_ms,
                    "hu_turn": turn_time_ms,
                    "hu_river": river_time_ms,
                    "mw3_turn": mw_time_ms,
                    "mw3_river": mw_time_ms,
                }[cat]
                req: dict[str, Any] = {
                    "board": board,
                    "starting_pot_bb": pot,
                    "stacks_bb": stacks,
                    "ranges": ranges,
                    "actions": obs,
                    "rake_pct": rp,
                    "rake_cap_bb": rc,
                    "time_budget_ms": int(budget_ms),
                    "k_continuations": 4,
                    "hero_player": hp,
                    "hero_combo": first_combo,
                    "num_threads": num_threads,
                    "seed": 1337 + idx,
                }
                if pkey:
                    req["preflop_key"] = pkey
                if cat == "hu_flop":
                    req["allow_oop_donk"] = allow_donk
                live_res = srv.search(req)
                if cat == "hu_flop" and use_valuenet:
                    live_engine = "flop_dl_valuenet"
                elif live_res.get("exploit_pct") is not None:
                    live_engine = "solver_v2_exact"
                else:
                    live_engine = "solver_v2_mccfr"

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            live_acts = live_res.get("actions") or []
            hands_by_key = {
                _combo_key(str(h["combo"])): h
                for h in (live_res.get("hands") or [])
                if len(str(h.get("combo") or "")) == 4
            }

            dec_grades: list[dict[str, Any]] = []
            for hc in spot["hero_combos"]:
                c_str = hc["combo"]
                lh = hands_by_key.get(_combo_key(c_str))
                lprobs = [float(x) for x in lh["strategy"]] if (lh and lh.get("strategy")) else []
                g = compute_combo_grade(
                    live_acts=live_acts,
                    live_probs=lprobs,
                    gt_acts=spot["gt_actions"],
                    gt_evs_bb=[float(e) for e in hc["gt_evs_bb"]],
                    gt_probs=[float(p) for p in hc["gt_strategy"]],
                    pot_now_bb=pot_now,
                )
                g["combo"] = c_str
                g["live_probs"] = [round(x, 3) for x in lprobs]
                dec_grades.append(g)

            rec = {
                "spot_id": spot["spot_id"],
                "category": cat,
                "pot_type": spot["pot_type"],
                "board": board,
                "pot_now_bb": pot_now,
                "live_engine": live_engine,
                "live_exploit_pct": live_res.get("exploit_pct"),
                "live_iterations": int(live_res.get("iterations") or 0),
                "elapsed_ms": round(elapsed_ms, 1),
                "mean_ev_loss_mbb": round(statistics.mean(d["ev_loss_mbb"] for d in dec_grades), 2),
                "decisions": dec_grades,
            }
            records.append(rec)
            if verbose:
                print(
                    f"  [{idx:3d}/{len(spots)}] {spot['spot_id']:12s} {live_engine:15s} "
                    f"ev_loss={rec['mean_ev_loss_mbb']:7.1f} mbb  "
                    f"t={elapsed_ms:6.0f}ms  "
                    f"overjam={sum(1 for d in dec_grades if d['absurd_overjam'])} "
                    f"dom={sum(1 for d in dec_grades if d['dominated_leak'])}",
                    flush=True,
                )
    finally:
        if gpu_flop is not None:
            gpu_flop.close()
        if srv_hu is not None:
            srv_hu.close()
        if srv_mw is not None:
            srv_mw.close()

    summary = summarize_grades(records, sla_ms=sla_ms)
    report = {
        "suite_path": os.path.abspath(suite_path),
        "graded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_secs": round(time.time() - t_all, 2),
        "config": {
            "flop_engine": flop_engine,
            "gtopen_target_pct": gtopen_target_pct,
            "flop_time_ms": flop_time_ms,
            "turn_time_ms": turn_time_ms,
            "river_time_ms": river_time_ms,
            "mw_time_ms": mw_time_ms,
            "sla_ms": sla_ms,
        },
        "summary": summary,
        "records": records,
    }
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    if verbose:
        ov = summary["overall"]
        print("\n=== FROZEN 150-SPOT GRADE SUMMARY ===", flush=True)
        print(
            f"OVERALL ({ov['spots']} spots / {ov['decisions']} decisions): "
            f"mean_ev_loss={ov['mean_ev_loss_mbb']:.1f} mbb ({ov['mean_ev_loss_pot_pct']:.3f}% pot) | "
            f"median={ov['median_ev_loss_mbb']:.1f} mbb | p95={ov['p95_ev_loss_mbb']:.1f} mbb | "
            f"latency p50={ov['p50_ms']:.0f}ms p95={ov['p95_ms']:.0f}ms max={ov['max_ms']:.0f}ms "
            f"(>{sla_ms:.0f}ms: {ov['sla_violations']}) | "
            f"illegal={ov['illegal_actions']} overjam={ov['absurd_overjams']} dom_leak={ov['dominated_leaks']}",
            flush=True,
        )
        for cname, cs in summary["by_category"].items():
            print(
                f"  {cname:10s}: {cs['mean_ev_loss_mbb']:7.1f} mbb ({cs['mean_ev_loss_pot_pct']:.3f}% pot) | "
                f"p50={cs['p50_ms']:5.0f}ms p95={cs['p95_ms']:5.0f}ms max={cs['max_ms']:5.0f}ms | "
                f"overjam={cs['absurd_overjams']} dom={cs['dominated_leaks']}",
                flush=True,
            )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Milestone 1 Frozen 150-Spot Suite Generator & Grader")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", action="store_true", help="Generate frozen 150-spot ground-truth JSON")
    mode.add_argument("--grade", metavar="SUITE_JSON", help="Grade live solver against frozen suite JSON")
    ap.add_argument("--out", default=None, help="Output JSON path")
    ap.add_argument("--categories", default=None, help="Comma-separated subset: hu_flop,hu_turn,hu_river,mw3_turn,mw3_river")
    ap.add_argument("--limit", type=int, default=None, help="Limit number of spots (for quick smoke runs)")
    ap.add_argument("--flop-engine", default="auto", choices=["auto", "valuenet", "gtopen", "v2"])
    ap.add_argument("--turn-net", default=None, help="Explicit TurnValueNet (.tvn) path override")
    ap.add_argument("--gtopen-port", type=int, default=DEFAULT_GTOPEN_BENCH_PORT)
    ap.add_argument("--gtopen-target-pct", type=float, default=0.45)
    ap.add_argument("--flop-ms", type=int, default=3500)
    ap.add_argument("--turn-ms", type=int, default=4000)
    ap.add_argument("--river-ms", type=int, default=2000)
    ap.add_argument("--mw-ms", type=int, default=4000)
    ap.add_argument("--mw-gt-ms", type=int, default=6000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--sla-ms", type=float, default=5000.0)
    ap.add_argument("--bp-hu", default=None)
    ap.add_argument("--buckets-hu", default=None)
    ap.add_argument("--bp-mw", default=None)
    ap.add_argument("--buckets-mw", default=None)
    args = ap.parse_args(argv)

    cats = {c.strip() for c in args.categories.split(",") if c.strip()} if args.categories else None
    if args.generate:
        generate_suite(
            out_path=args.out or DEFAULT_SUITE_PATH,
            bp_hu_path=args.bp_hu,
            buckets_hu_path=args.buckets_hu,
            bp_mw_path=args.bp_mw,
            buckets_mw_path=args.buckets_mw,
            gtopen_port=args.gtopen_port,
            num_threads=args.threads,
            mw_gt_ms=args.mw_gt_ms,
            categories=cats,
            limit=args.limit,
        )
        return 0

    grade_suite(
        suite_path=args.grade,
        out_path=args.out,
        bp_hu_path=args.bp_hu,
        buckets_hu_path=args.buckets_hu,
        bp_mw_path=args.bp_mw,
        buckets_mw_path=args.buckets_mw,
        flop_engine=args.flop_engine,
        turn_net_path=args.turn_net,
        gtopen_port=args.gtopen_port,
        gtopen_target_pct=args.gtopen_target_pct,
        flop_time_ms=args.flop_ms,
        turn_time_ms=args.turn_ms,
        river_time_ms=args.river_ms,
        mw_time_ms=args.mw_ms,
        num_threads=args.threads,
        sla_ms=args.sla_ms,
        categories=cats,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
