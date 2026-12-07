"""Multiway pot utilities: player/action ordering, fallback preflop ranges (`multiway_plan`),
Monte Carlo showdown equity, and pot odds.

Live 3-8 way postflop solving is handled directly by `solver_v2` (`preflop_hud/solver_v2.py`
and `preflop_hud/postflop.py`).
"""
from __future__ import annotations

import numpy as np

from .cards import class_combos
from .evaluator import evaluate7

STREETS = ("flop", "turn", "river")
EQUITY_SAMPLES = 8000

RANK_ORDER = "23456789TJQKA"
SUIT_ORDER = "cdhs"


def card_index(c):
    return RANK_ORDER.index(c[0].upper()) * 4 + SUIT_ORDER.index(c[1].lower())


def card_name(i):
    return RANK_ORDER[i // 4] + SUIT_ORDER[i % 4]


# ---------------------------------------------------------------- who was in, street by street
def players_at(hand, street):
    """Seats still in when the street began: those in now plus those who folded on it or later."""
    later = STREETS[STREETS.index(street):]
    gone = {a["seat"] for a in hand["actions"] if a["action"] == "fold" and a["street"] in later}
    return sorted(set(hand["in_hand"]) | gone)


def action_order(hand, seats):
    from .tracker import POSTFLOP_ORDER
    pos = hand["positions"]
    return sorted(seats, key=lambda s: POSTFLOP_ORDER.index(pos[str(s)]) if pos[str(s)] in POSTFLOP_ORDER else 99)


# ---------------------------------------------------------------- 1. fallback preflop ranges for multiway lines
LIMP_NOTE = ("{l} limped, which the charts almost never do from there (only the SB limps at these depths): "
             "{l}'s range is assumed to be the hands {l} would open-raise")


def multiway_plan(hand):
    """Fallback multiway preflop range plan when `solver_v2` line-by-line ranges don't cover the spot
    (e.g. 4-8 way pots, short stacks, non-8-max, or unmodelled limps): each flop player's range from
    their heads-up node against the first raiser (or as a limper). Returns ({pos: (key, action[, note])}, line)
    or (None, reason)."""
    positions = hand.get("positions") or {}
    n = len(positions)
    if not n:
        return None, "positions unknown"
    for note in hand.get("notes") or []:
        if note.startswith("joined"):
            return None, "the preflop action wasn't all seen (tracking started late): ranges unknown"
    sb, bb = ("BTN" if n == 2 else "SB"), "BB"
    seq = [(a["pos"], a["action"]) for a in hand["actions"] if a["street"] == "preflop" and a["action"] != "fold"]
    flop_pos = {positions.get(str(s)) for s in players_at(hand, "flop")}
    txt = ", ".join(f"{p} {a}" for p, a in seq) or "no preflop action seen"
    if any(p not in flop_pos for p, _ in seq):
        return None, f"preflop line {txt}: a player put chips in and folded later (not in the charts yet)"
    raises = [i for i, (_, a) in enumerate(seq) if a in ("raise", "allin")]
    if len(raises) > 1:
        return None, f"preflop line {txt}: 3-bet multiway pots aren't in the charts"
    plan = {}
    if not raises:                                  # limped pot
        for p, a in seq:
            if a == "call":
                plan[p] = (f"RFI:{sb}", "call") if p == sb else (f"RFI:{p}", "raise", LIMP_NOTE.format(l=p))
            elif a == "check" and p == bb:
                plan[p] = ("BB_VS_LIMP", "check", "the BB's checking range is the one it has against an SB limp")
        line = " ".join(["limped pot:", txt])
    else:
        ri = raises[0]
        r = seq[ri][0]
        limpers = [p for p, a in seq[:ri] if a == "call"]
        if not limpers:
            plan[r] = (f"RFI:{r}", "raise")
        elif r == bb:
            plan[r] = ("BB_VS_LIMP", "raise", "the BB's iso-raise range is the one it has against an SB limp")
        else:
            plan[r] = (f"RFI:{r}", "raise", f"{r}'s iso-raise range is assumed to be its open range")
        callers = []
        for p, a in seq[ri + 1:]:
            if a != "call":
                return None, f"preflop line {txt} isn't in the charts yet"
            if p in limpers:
                plan[p] = ((f"RFI:{sb}", "call", "the SB's limp-call range is assumed to be its limping range")
                           if p == sb else (f"RFI:{p}", "raise", LIMP_NOTE.format(l=p)))
            else:
                note = (f"{p} called after {callers[-1]} had called: its range is its call against a lone "
                        f"{r} raise") if callers else None
                plan[p] = (f"VS_OPEN:{p}:{r}", "call") + ((note,) if note else ())
            callers.append(p)
        line = txt
    if set(plan) != flop_pos:
        return None, f"preflop line {txt}: not every flop player's range could be placed"
    return plan, line


# ---------------------------------------------------------------- 2. equity and pot odds
def _combos(weights):
    """(cards[n, 2], weight[n]) from 169 class weights or {combo text: weight}."""
    if isinstance(weights, dict):
        items = [((card_index(c[0:2]), card_index(c[2:4])), w) for c, w in weights.items() if w > 0]
    else:
        items = [(cc, float(weights[k])) for k in range(169) if weights[k] > 0 for cc in class_combos(k)]
    if not items:
        return np.zeros((0, 2), int), np.zeros(0)
    return np.array([c for c, _ in items]), np.array([w for _, w in items], float)


def equity(hero, board, villains, samples=EQUITY_SAMPLES, seed=7):
    """Your share of the pot at showdown against every villain range (Monte Carlo, card removal
    between all hands and the board; ties split). Seeded, so the same spot gives the same number."""
    rng = np.random.default_rng(seed)
    dead = [card_index(hero[0:2]), card_index(hero[2:4])] + [card_index(c) for c in board]
    picks = []
    for w in villains:
        cards, wt = _combos(w)
        ok = ~np.isin(cards, dead).any(axis=1)
        cards, wt = cards[ok], wt[ok]
        if not len(cards) or wt.sum() <= 0:
            return None
        picks.append(cards[rng.choice(len(cards), samples, p=wt / wt.sum())])
    vc = np.concatenate(picks, axis=1)                                   # (N, 2 * villains)
    valid = np.array([len(set(r)) == len(r) for r in vc])                # villains don't share a card
    keys = rng.random((samples, 52))
    keys[:, dead] = 2.0
    np.put_along_axis(keys, vc, 2.0, axis=1)
    k = 5 - len(board)
    extra = np.argsort(keys, axis=1)[:, :k]
    common = np.concatenate([np.tile(np.array([card_index(c) for c in board], int), (samples, 1)), extra], axis=1)
    hs = evaluate7(np.concatenate([np.tile(dead[:2], (samples, 1)), common], axis=1))
    vs = np.stack([evaluate7(np.concatenate([vc[:, 2 * i:2 * i + 2], common], axis=1))
                   for i in range(len(villains))], axis=1)
    best = np.maximum(hs, vs.max(axis=1))
    share = np.where(hs == best, 1.0 / (1 + (vs == best[:, None]).sum(axis=1)), 0.0)
    return round(float(share[valid].mean()), 3) if valid.any() else None


def pot_odds(hand):
    """(to call, pot now) in bb for the hero on this street, or None when there's no bet to call."""
    street = hand["street"]
    start = ((hand.get("start") or {}).get(street) or {})
    pot = start.get("pot")
    if pot is None:
        return None
    put = {}
    for a in hand["actions"]:
        if a["street"] == street and a.get("to"):
            put[a["seat"]] = a["to"]
    hi = max(put.values(), default=0.0)
    to_call = hi - put.get(0, 0.0)
    stack = (start.get("stacks") or {}).get(0, (start.get("stacks") or {}).get("0"))
    if stack is not None:
        to_call = min(to_call, stack - put.get(0, 0.0))
    if to_call <= 1e-9:
        return None
    return round(to_call, 2), round(pot + sum(put.values()), 2)
