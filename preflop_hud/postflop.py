"""Live postflop advice, heads-up: GTOpen's postflop solver on the hand the tracker followed.

Each street is solved on its own, from that street's start, on a gto-server of the HUD's own:

  1. the flop: both players' ranges from the preflop line, each player's own reach at their last
     preflop decision times how often they took the action they took there, from the same preflop
     charts the HUD shows (GTOpen exports first, else the HUD solver's cache). The common lines map
     to the charts' heads-up nodes; any other line that ends heads-up (a squeeze, a cold call of a
     3-bet, a limp-reraise, a caller who folds to a raise behind) is followed play by play through
     a GTOpen export's lines (lines.py), when the export has it and it isn't too rare to be settled.
  2. the turn and river: each player's range is their reach at the end of the previous street's
     solved tree, combo by combo (so it holds the betting so far). A player who took a line the
     solver almost never takes keeps the range they had before it (noted).
  3. each street's spot: the board so far, the pot and stacks the street started with, a bet menu
     (rake in cash mode; chip EV in tournaments, ICM isn't applied postflop yet). A bet or raise
     the menu doesn't have is added to that street's menu and the street re-solved, so the tree
     holds the size that was really used (the old answer shows, marked, while it re-solves).
  4. solving runs in the background, quickly to ~2.5% of the pot first, then on to 0.3% while the
     advice is already shown; the street's logged actions are then followed down the tree to the
     hero's decision, and the hero's exact combo read: how often to take each action, each one's EV.

Anything it can't do yet comes back as a reason instead of advice.
"""
from __future__ import annotations

import atexit
import collections
import hashlib
import json
import os
import threading
import time

import numpy as np

from .cards import COMBO_WEIGHTS, HAND_INDEX, HAND_NAMES, hole_cards_to_class
from .solved import LINE_MIN_PROB, LINE_MIN_STEP, LINE_SURE_PROB, LINE_SURE_STEP
from .tracker import POSTFLOP_ORDER
from . import lines as L
from . import modes
from . import multiway as mw
from .multiway import players_at

CHIPS = 10                      # chips per big blind sent to GTOpen (its trees are scale-free)
PORT = 3741                     # the preflop batch uses 3739
HERO_FLOOR = 0.02               # the hero's class is kept in the hero's range at least this much
ROUGH_PCT, FINAL_PCT = 2.5, 0.3  # exploitability targets, % of the pot: a first answer, then refined
MAX_ITERS = (600, 2000)
PREFETCH_DEPTH = 4              # after a solve, read the street's nodes this many actions deep
SIZE_NOTE = 0.15                # an observed bet this far (relative) from the menu's nearest is re-solved
STREETS = ("flop", "turn", "river")
LOW_LINE = 0.02                 # a line a player takes less often than this: their earlier range is kept

# bet menus, % of the pot (raises: % of the pot after calling; "a" = all-in), and the raise cap.
# Deep pots with wide ranges (limped pots) make big trees: over BIG_TREE_MB of VRAM, the spot is
# rebuilt with the small menu, which roughly halves the tree and the solve time (and fits beside OCR).
SIZES = {"flop": ("33 75", "60"), "turn": ("75", "60"), "river": ("75", "60")}
SIZES_SMALL = {"flop": ("33", "60"), "turn": ("75", "a"), "river": ("75", "a")}
MAX_RAISES = {"full": 3, "small": 2}
BIG_TREE_MB = 6000
DEEP_SPR = 4.5                  # stack-to-pot ratio from which the small menu is used straight away
SMALL_NOTE = "deep pot: solved with a smaller bet menu (one 33% flop bet, all-in turn/river raises) to answer in seconds"
# trees rooted on the turn or river are tiny (thousands of nodes, ~0.1 s), so their menu is richer,
# and the player out of position may lead into the last street's bettor ("donk"). Flop trees don't
# get donk bets: they'd grow ~25% (a deep limped pot's first answer: 4.7 s -> 6.7 s), and the turn
# and river are solved again from their own start anyway.
LATER_SIZES = {"turn": ("33 75", "60 a"), "river": ("33 75 a", "60 a")}
LATER_MAX_RAISES = 4

RANK_ORDER = "23456789TJQKA"
SUIT_ORDER = "cdhs"


def card_index(c):
    """GTOpen's card numbering: rank * 4 + suit (2c = 0 ... As = 51)."""
    return RANK_ORDER.index(c[0].upper()) * 4 + SUIT_ORDER.index(c[1].lower())


# ---------------------------------------------------------------- 1. ranges from the preflop line
def _sb_name(n):
    return "BTN" if n == 2 else "SB"


LIMP_NOTE = ("{l} limped, which the charts almost never do from there (only the SB limps at these "
             "depths): {l}'s range is assumed to be the hands {l} would open-raise")


def preflop_plan(hand):
    """Which preflop node, and which action there, made each flop player's range.
    Returns ({pos: (node key, action)}, line text, notes) or (None, reason, [])."""
    plan, line = _preflop_plan(hand)
    notes = []
    if plan is not None:
        notes = [v[2] for v in plan.values() if len(v) > 2]          # assumed ranges, said on screen
        plan = {pos: v[:2] for pos, v in plan.items()}
    return plan, line, notes


def _preflop_plan(hand):
    positions = hand.get("positions") or {}
    n = len(positions)
    if not n:
        return None, "positions unknown"
    for note in hand.get("notes") or []:
        if note.startswith("joined"):
            return None, "the preflop action wasn't all seen (tracking started late): ranges unknown"
    seq = [(a["pos"], a["action"]) for a in hand["actions"] if a["street"] == "preflop" and a["action"] != "fold"]
    flop_pos = {positions.get(str(s)) for s in players_at(hand, "flop")}
    sb, bb = _sb_name(n), "BB"
    txt = ", ".join(f"{p} {a}" for p, a in seq) or "no preflop action seen"
    if any(p not in flop_pos for p, _ in seq):
        return None, f"preflop line {txt}: a player put chips in and folded later (not in the charts yet)"
    if len(seq) == 2 and seq[0][1] == "raise" and seq[1][1] == "call":
        o, c = seq[0][0], seq[1][0]
        return {o: (f"RFI:{o}", "raise"), c: (f"VS_OPEN:{c}:{o}", "call")}, f"{o} open, {c} call"
    if seq == [(sb, "call"), (bb, "check")]:
        return {sb: (f"RFI:{sb}", "call"), bb: ("BB_VS_LIMP", "check")}, f"{sb} limp, {bb} check"
    if seq == [(sb, "call"), (bb, "raise"), (sb, "call")]:
        return {sb: ("SB_VS_ISO", "call"), bb: ("BB_VS_LIMP", "raise")}, f"{sb} limp, {bb} raise, {sb} call"
    # a limp from any other seat: an equilibrium line only for the SB, so the solver's nodes after it
    # aren't converged. Assumed ranges instead: the limper plays the hands it would open-raise, an
    # iso-raise is the raiser's own open range (the BB's: its raise against an SB limp)
    if len(seq) in (2, 3) and seq[0][1] == "call" and seq[0][0] not in (sb, bb):
        lmp, other = seq[0][0], seq[1][0]
        note = LIMP_NOTE.format(l=lmp)
        if [a for _, a in seq] == ["call", "check"] and other == bb:
            return ({lmp: (f"RFI:{lmp}", "raise", note), bb: ("BB_VS_LIMP", "check",
                     "the BB's checking range is the one it has against an SB limp")}, f"{lmp} limp, {bb} check")
        if [a for _, a in seq] == ["call", "raise", "call"] and seq[2][0] == lmp:
            iso = (("BB_VS_LIMP", "raise", "the BB's iso-raise range is the one it has against an SB limp")
                   if other == bb else (f"RFI:{other}", "raise", f"{other}'s iso-raise range is assumed to be its open range"))
            return {lmp: (f"RFI:{lmp}", "raise", note), other: iso}, f"{lmp} limp, {other} raise, {lmp} call"
    if len(seq) == 3 and [a for _, a in seq] == ["raise", "raise", "call"] and seq[0][0] == seq[2][0]:
        o, t = seq[0][0], seq[1][0]
        return {o: (f"VS_3BET:{o}:{t}", "call"), t: (f"VS_OPEN:{t}:{o}", "raise")}, f"{o} open, {t} 3-bet, {o} call"
    return None, f"preflop line {txt} isn't in the preflop charts yet (over-limps, limp-reraises, 4-bets, cold calls)"


SIZE_OFF = 0.25                 # a preflop raise this far (relative) from the charts' size is noted
MULTI_NOTE = ("{who} made with two or more other players still in: GTOpen prices flops with 3 or more players "
              "at raw equity (no postflop play), so {those} less reliable (calling ranges come out too wide)")


def line_plan(hand):
    """Any preflop line, followed play by play: each flop player's range is made at their last
    preflop decision, and that decision is one node of a GTOpen export's lines (lines.key).

    Returns ({pos: {"key", "action", "faced", "others"}}, line text) or (None, reason). faced: the
    bet that player faced there in bb (None when a raise's size wasn't read); others: how many
    other players had chips in and hadn't folded when they made it."""
    positions = hand.get("positions") or {}
    if not positions:
        return None, "positions unknown"
    if any(note.startswith("joined") for note in hand.get("notes") or []):
        return None, "the preflop action wasn't all seen (tracking started late): ranges unknown"
    flop_pos = {positions.get(str(s)) for s in players_at(hand, "flop")}
    line, folded, last, level, checked = [], [], {}, 1.0, []
    for a in hand.get("actions") or []:
        if a.get("street") != "preflop":
            continue
        pos, act, to = a.get("pos"), a.get("action"), a.get("to")
        if act == "fold":
            folded.append(pos)
            continue
        if act == "call":
            kind = "c"
        elif act == "raise":
            kind = "r"
        elif act == "allin":
            kind = "j" if to is None or level is None or to > level + L.EPS else "c"
        elif act != "check":
            return None, f"preflop action {act!r} isn't one the charts have"
        others = len({p for p, _ in line} - set(folded) - {pos})
        if act == "check":                        # the big blind's option: it ends the action
            last[pos] = {"key": L.key(line, pos), "action": "check", "faced": level, "others": others}
            checked.append(pos)
            continue
        last[pos] = {"key": L.key(line, pos), "action": L.HUD_ACTION[kind], "faced": level, "others": others}
        line.append((pos, kind))
        if kind != "c":
            level = None if to is None or level is None else max(level, to)
    txt = ", ".join(filter(None, [L.describe(line)] + [f"{p} check" for p in checked])) or "no preflop action seen"
    gone = list(dict.fromkeys(p for p, _ in line if p in folded))
    if gone:
        txt += f" ({', '.join(gone)} folded)"
    if any(k == "j" for _, k in line):
        return None, f"preflop line {txt}: an all-in before the flop isn't covered (the charts' all-ins are for equal stacks)"
    if not flop_pos or any(p not in last for p in flop_pos):
        return None, f"preflop line {txt}: not every flop player's last decision was seen"
    return {p: last[p] for p in sorted(flop_pos, key=lambda p: last[p]["key"])}, txt


def _line_weights(pos, step, d):
    """A flop player's range from the line node d, judged like the line's chart is (solved.LINE_*).
    Returns (weights, {"rare", "prob", "size": a note or None, "multi": text or None}) or (None, reason)."""
    action = step["action"]
    if action not in d["actions"]:
        return None, f"the charts have no {action} for {pos} there"
    reach = np.asarray(d["reach"], float)
    strat = np.asarray(d["strategy"], float)[d["actions"].index(action)]
    here = COMBO_WEIGHTS * reach
    freq = float((here * strat).sum() / max(here.sum(), 1e-9))        # how often the solver makes this play
    rare, prob = min(float(d.get("rare", 1.0)), freq), float(d.get("prob", 1.0)) * freq
    if rare < LINE_MIN_STEP:
        return None, (f"it includes a play the solver makes {rare * 100:.1f}% of the time, too rare for the "
                      "ranges after it to be reliable")
    if prob < LINE_MIN_PROB:
        return None, "the solver reaches this line too rarely for its ranges to be reliable"
    info = {"rare": rare, "prob": prob, "size": None, "multi": None}
    faced, solved = step.get("faced"), float(d.get("facing") or 0.0)
    if faced and solved > 1.0 and faced > 1.0 and abs(faced - solved) / solved > SIZE_OFF:
        info["size"] = f"{pos}'s {action} is from charts solved for a {solved:g}bb bet; this one was {faced:g}bb"
    max_pf = int(d.get("max_postflop") or 2) if d.get("engine") == "solver_v2" else 2
    if step.get("others", 0) >= max_pf:
        info["multi"] = f"{pos}'s {action}"
    return np.clip(reach * strat, 0.0, 1.0), info


def _line_notes(infos):
    """The panel's notes for ranges read line by line: one for how rare the line is, one per raise
    size the charts didn't have, one for decisions priced as multiway pots."""
    notes = []
    rare, prob = min(i["rare"] for i in infos), min(i["prob"] for i in infos)
    if rare < LINE_SURE_STEP:
        notes.append(f"Rare line: it includes a play the solver makes {rare * 100:.1f}% of the time, so the "
                     "ranges are less settled than usual")
    elif prob < LINE_SURE_PROB:
        notes.append(f"Rare line (about 1 hand in {round(1 / prob, -3):,.0f}): the ranges are less settled than usual")
    notes += [i["size"] for i in infos if i["size"]]
    multi = [i["multi"] for i in infos if i["multi"]]
    if multi:
        notes.append(MULTI_NOTE.format(who=" and ".join(multi) + (" were" if len(multi) > 1 else " was"),
                                       those="those ranges are" if len(multi) > 1 else "that range is"))
    return notes


def _start_stack(hand, seat):
    pre = (hand.get("start") or {}).get("preflop") or {}
    return (pre.get("stacks") or {}).get(seat, (pre.get("stacks") or {}).get(str(seat)))


def _flop_stack(hand, seat):
    fl = (hand.get("start") or {}).get("flop") or {}
    return (fl.get("stacks") or {}).get(seat, (fl.get("stacks") or {}).get(str(seat)))


def _find_limp_v2_chart(v2_charts, n, eff, dead, game):
    """Find the best installed `solver_v2` `limp_5w` preflop chart for `(n, eff, dead, game)`.
    Tries the active profile first (e.g. Cash GTO `cash_limp_5w`), then falls back to `exploit`
    limp blueprints (e.g. `mtt_limp_5w_exploit`) when clean GTO/ICM charts have no early limps.
    Returns `(chart, chart_n, is_fallback_exploit)` or `(None, 0, False)`."""
    if v2_charts is None:
        return None, 0, False
    g = modes.normalize(game)
    tag = modes.gtopen_tag(g)
    prof = g.get("profile", "gto")
    chip_tag = "" if g["mode"] == "tournament" else tag

    def pick(t_use, p_use):
        cands = v2_charts._candidates(n, eff, dead, t_use, profile=p_use, prefer_limp=True)
        for fn, path in cands:
            if "_limp" not in os.path.basename(path).lower():
                continue
            ch = v2_charts._load(path)
            if ch.has_lines:
                return ch, fn
        return None, 0

    if not g["icm_stage"]:
        ch, fn = pick(tag, prof)
        if ch is not None:
            return ch, fn, False
    ch, fn = pick(chip_tag, "exploit")
    if ch is not None:
        return ch, fn, (prof != "exploit" or bool(g["icm_stage"]))
    return None, 0, False


def _try_limped_v2_ranges(hand, lookup, game):
    """Build 2-8 way limped / multi-limped pot ranges from an installed `solver_v2` `limp_5w`
    blueprint without failing all-or-nothing when Hero never over-limps a 3rd/4th limp (e.g.
    `L:LJ.c/HJ.c>CO` has Hero `call=0%` because Hero iso-raises, even though villains over-limp
    into `L:LJ.c/HJ.c/CO.c>BB`). Each player uses its exact solved node when available, falling
    back cleanly to the nearest over-limp / multi-limp BB node in the SAME limp blueprint."""
    solved_obj = getattr(lookup, "__self__", None)
    v2_charts = getattr(solved_obj, "v2_charts", None)
    if v2_charts is None:
        return None
    steps, lline = line_plan(hand)
    if steps is None or not (2 <= len(steps) <= 8):
        return None
    positions = hand.get("positions") or {}
    n = len(positions)
    if not n:
        return None
    sb = _sb_name(n)

    # Identify preflop limpers (calls before the first raise/allin) and any iso-raiser
    limpers = []
    iso_raiser = None
    for a in hand.get("actions") or []:
        if a.get("street") != "preflop":
            continue
        act, p = a.get("action"), a.get("pos")
        if act in ("raise", "allin"):
            if iso_raiser is None:
                iso_raiser = p
        elif act == "call" and iso_raiser is None:
            if p not in limpers:
                limpers.append(p)
    # Only engage on early-position limps or 2+ limper pots (SB-only complete is already exact).
    if not limpers or (len(limpers) == 1 and limpers[0] == sb):
        return None

    seat_of = {v: int(k) for k, v in positions.items()}
    stacks = []
    for pos in steps:
        s = _start_stack(hand, seat_of[pos])
        if s is None:
            to = max((a["to"] or 0.0 for a in hand["actions"] if a["street"] == "preflop" and a["pos"] == pos),
                     default=0.0)
            fs = _flop_stack(hand, seat_of[pos])
            s = None if fs is None else fs + to
        if s is not None:
            stacks.append(s)
    if len(stacks) < 2:
        return None
    eff = min(stacks)
    dead = ((hand.get("start") or {}).get("preflop") or {}).get("dead") or 0.0

    ch, fn, used_fallback = _find_limp_v2_chart(v2_charts, n, eff, dead, game)
    if ch is None:
        return None
    from .solver_v2 import remap_chart_key

    def query_node(raw_key, action, min_step=LINE_MIN_STEP):
        d = ch.line(remap_chart_key(raw_key, n, fn))
        if d is None or action not in d["actions"]:
            return None
        reach = np.asarray(d["reach"], float)
        strat = np.asarray(d["strategy"], float)[d["actions"].index(action)]
        here = COMBO_WEIGHTS * reach
        freq = float((here * strat).sum() / max(here.sum(), 1e-9))
        if freq < min_step or float(d.get("prob", 1.0)) * freq < LINE_MIN_PROB:
            return None
        return np.clip(reach * strat, 0.0, 1.0)

    weights = {}
    approximated = []
    for pos, step in steps.items():
        raw_key, act = step["key"], step["action"]
        w = query_node(raw_key, act)
        if w is not None:
            weights[pos] = w
            continue

        # Parse prefix tokens from `L:LJ.c/HJ.c>CO`
        body = raw_key[2:].split(">")[0] if raw_key.startswith("L:") else ""
        toks = [t for t in body.split("/") if t]
        prev_limps = [t[:-2] for t in toks if t.endswith(".c")]

        if act == "call" and pos in limpers and iso_raiser is None:
            # 3rd/4th over-limper where Hero iso-raises instead of over-limping: use this seat's
            # solved over-limp range facing a single limper (or open-limp) from the SAME blueprint.
            for prev in reversed(prev_limps):
                w = query_node(f"L:{prev}.c>{pos}", "call")
                if w is not None:
                    approximated.append(f"{pos} (from {pos} vs {prev} limp)")
                    break
            if w is None:
                w = query_node(f"L:>{pos}", "call")
                if w is not None:
                    approximated.append(f"{pos} (from {pos} open-limp)")
            if w is None and prev_limps:
                # Even tighter GTO limp chart: check slightly looser 0.3% floor before giving up
                for prev in reversed(prev_limps):
                    w = query_node(f"L:{prev}.c>{pos}", "call", min_step=0.003)
                    if w is not None:
                        approximated.append(f"{pos} (from {pos} vs {prev} limp)")
                        break
        elif act == "check" and pos == "BB" and prev_limps:
            # BB checking behind 3+ limpers when chart capped at 2 limpers: use longest multi-limp BB node!
            for k_len in range(min(len(prev_limps) - 1, 2), 0, -1):
                sub_key = "L:" + "/".join(f"{p}.c" for p in prev_limps[:k_len]) + ">BB"
                w = query_node(sub_key, "check")
                if w is not None:
                    approximated.append(f"BB check (from {k_len}-limper BB node)")
                    break
        elif act == "raise" and prev_limps:
            for k_len in range(min(len(prev_limps), 2), 0, -1):
                sub_key = "L:" + "/".join(f"{p}.c" for p in prev_limps[:k_len]) + f">{pos}"
                w = query_node(sub_key, "raise")
                if w is not None:
                    approximated.append(f"{pos} iso (from {k_len}-limper node)")
                    break
        elif act == "call" and iso_raiser is not None:
            cand_keys = []
            if pos in limpers:
                cand_keys.append(f"L:{pos}.c/{iso_raiser}.r>{pos}")
            for prev in reversed(prev_limps):
                if prev != pos:
                    cand_keys.append(f"L:{prev}.c/{iso_raiser}.r>{pos}")
            cand_keys.append(f"L:{iso_raiser}.r>{pos}")
            for ck in cand_keys:
                w = query_node(ck, "call")
                if w is not None:
                    approximated.append(f"{pos} call vs {iso_raiser} iso")
                    break

        if w is None:
            return None
        weights[pos] = w

    m = ch.meta
    v2_stack = float(m["stack"])
    iters = int(m.get("iterations") or 0)
    it_tag = f"{iters / 1e9:g}B" if iters >= 1_000_000_000 else f"{iters // 1_000_000}M"
    is_exp = "exploit" in os.path.basename(ch.path).lower() or str(m.get("profile") or "").lower() == "exploit"
    prof_lbl = " Exploit" if is_exp else ""
    notes = []
    if used_fallback:
        g = modes.normalize(game)
        if g["icm_stage"]:
            notes.append(f"Limped pot: preflop ranges from chip-EV solver_v2 {v2_stack:g}bb limp blueprint "
                         "(equal-stack ICM charts don't include early limps)")
        else:
            notes.append(f"Limped pot: preflop ranges from solver_v2 {v2_stack:g}bb limp blueprint "
                         "(clean GTO charts don't include early limps)")
    if approximated:
        notes.append(f"Multi-limp over-limp proxy in solver_v2 {v2_stack:g}bb limp blueprint: "
                     + ", ".join(approximated))
    if v2_stack and abs(eff - v2_stack) / v2_stack > 0.15:
        notes.append(f"preflop ranges from solver_v2 {v2_stack:g}bb blueprint (this pot started at {eff:g}bb)")
    return {
        "weights": weights,
        "line": lline,
        "source": f"solver_v2 {it_tag}{prof_lbl} {v2_stack:g}bb limp preflop charts",
        "eff_preflop": eff,
        "notes": notes,
    }


def _try_v2_line_ranges(hand, lookup, game, min_players=3):
    """Build exact 2-5 way preflop ranges line-by-line from our `solver_v2` preflop blueprints
    (covering multiway SRPs, 3-bet pots, and limped pots without the HU overcall proxy).
    Returns the ranges dict on full match, or None to fall back to `mw.multiway_plan`."""
    steps, lline = line_plan(hand)
    if steps is None or not (min_players <= len(steps) <= 5):
        return None
    positions = hand.get("positions") or {}
    n = len(positions)
    seat_of = {v: int(k) for k, v in positions.items()}
    stacks = []
    for pos in steps:
        s = _start_stack(hand, seat_of[pos])
        if s is None:
            to = max((a["to"] or 0.0 for a in hand["actions"] if a["street"] == "preflop" and a["pos"] == pos),
                     default=0.0)
            fs = _flop_stack(hand, seat_of[pos])
            s = None if fs is None else fs + to
        if s is not None:
            stacks.append(s)
    if len(stacks) < 2:
        return None
    eff = min(stacks)
    dead = ((hand.get("start") or {}).get("preflop") or {}).get("dead") or 0.0
    weights, sources, infos = {}, set(), []
    v2_stack = None
    for pos, step in steps.items():
        v2_key = "V2L:" + step["key"][2:] if step["key"].startswith("L:") else step["key"]
        node, src = lookup(n, eff, dead, game, v2_key)
        if node is None or node.get("engine") != "solver_v2":
            return None
        if int(node.get("max_postflop") or 3) < len(steps):
            return None
        w, more = _line_weights(pos, step, node)
        if w is None:
            return None
        weights[pos] = w
        infos.append(more)
        sources.add(src)
        if v2_stack is None and node.get("stack"):
            v2_stack = float(node["stack"])
    notes = _line_notes(infos)
    if v2_stack and abs(eff - v2_stack) / v2_stack > 0.15:
        notes.append(f"preflop ranges from solver_v2 {v2_stack:g}bb blueprint (this pot started at {eff:g}bb)")
    return {"weights": weights, "line": lline, "source": " + ".join(sorted(sources)),
            "eff_preflop": eff, "notes": notes}


def _try_preflop_lib_ranges(hand, lookup, game, allow_exploit=False):
    """Build exact multi-sizing 2-player Flop starting ranges directly from `ExactPreflopLibrary`
    (with Ganzfried-Sandholm pseudo-harmonic sizing interpolation + log-linear stack interpolation),
    covering 2.0/2.25/2.75/3.0 opens, 3-bets, 4-bets, 5-bets, and limp-isos in <0.2 ms.
    Returns ranges dict on hit, or None to fall back to standard chart lookup."""
    solved_obj = getattr(lookup, "__self__", None)
    lib = getattr(solved_obj, "preflop_lib", None)
    eligible_fn = getattr(solved_obj, "_lib_eligible", None)
    if lib is None or eligible_fn is None:
        return None
    g_check = modes.normalize(game)
    if not allow_exploit and g_check.get("profile") == "exploit":
        return None
    if any(note.startswith("joined") for note in hand.get("notes") or []):
        return None
    positions = hand.get("positions") or {}
    n = len(positions)
    flop_seats = players_at(hand, "flop")
    if len(flop_seats) != 2 or not n:
        return None
    flop_pos = [positions.get(str(s)) for s in flop_seats]
    if any(not p for p in flop_pos):
        return None

    stacks = []
    for s, pos in zip(flop_seats, flop_pos):
        st = _start_stack(hand, s)
        if st is None:
            to = max((a["to"] or 0.0 for a in hand["actions"] if a["street"] == "preflop" and a["pos"] == pos),
                     default=0.0)
            fs = _flop_stack(hand, s)
            st = None if fs is None else fs + to
        if st is not None:
            stacks.append(st)
    if len(stacks) < 2:
        return None
    eff = min(stacks)
    dead = ((hand.get("start") or {}).get("preflop") or {}).get("dead") or 0.0
    g = modes.normalize(game)
    ok, rp, rc = eligible_fn(n, eff, dead, g)
    if not ok:
        return None

    pre_steps = []
    level = 1.0
    line_pairs = []
    checked = []
    for a in hand.get("actions") or []:
        if a.get("street") != "preflop":
            continue
        pos, act, to = a.get("pos"), a.get("action"), a.get("to")
        if act == "fold":
            continue
        if act == "check":
            pre_steps.append((pos, "k", float(level)))
            checked.append(pos)
            continue
        if act == "call":
            amt = float(to) if to else level
            pre_steps.append((pos, "c", amt))
            line_pairs.append((pos, "c"))
        elif act == "raise":
            amt = float(to) if to else (2.5 if level <= 1.01 else round(level * 3.0, 2))
            level = max(level, amt)
            pre_steps.append((pos, "r", amt))
            line_pairs.append((pos, "r"))
        elif act == "allin":
            amt = float(to) if to else eff
            kind = "j" if amt > level + L.EPS else "c"
            level = max(level, amt)
            pre_steps.append((pos, kind, amt))
            line_pairs.append((pos, kind))
        else:
            return None
    if not pre_steps:
        return None

    res = lib.query(
        num_players=n,
        eff_stack_bb=eff,
        pre_steps=pre_steps,
        hero_pos=None,
        rake_pct=rp,
        rake_cap_bb=rc,
    )
    if res is None or not res.get("ranges"):
        return None

    weights = {}
    for pos in flop_pos:
        mpos = lib.map_pos(pos, n)
        vec = res["ranges"].get(mpos)
        if vec is None or float(np.sum(vec)) <= 1e-6:
            return None
        weights[pos] = np.clip(np.asarray(vec, dtype=float), 0.0, 1.0)

    txt = ", ".join(filter(None, [L.describe(line_pairs)] + [f"{p} check" for p in checked])) or "preflop"
    tbls = " + ".join(res.get("tables") or [])
    return {
        "weights": weights,
        "line": txt,
        "source": f"Exact Preflop Library ({tbls})",
        "eff_preflop": eff,
        "notes": [],
    }


def _try_side_pot_ranges(hand, lookup, game):
    """Build 3-8 way flop starting ranges when 1+ seats went all-in preflop while >=2 live seats
    continue into a postflop side pot. Seeds each all-in seat from its shove range (`RFI`/`VS_OPEN`
    allin) and each live seat from its call/iso range vs the jam at the real effective jam depth."""
    if any(note.startswith("joined") for note in hand.get("notes") or []):
        return None
    positions = hand.get("positions") or {}
    n = len(positions)
    flop_seats = players_at(hand, "flop")
    if not n or not (3 <= len(flop_seats) <= 8):
        return None
    flop_pos = {s: positions.get(str(s)) for s in flop_seats}
    if any(not p for p in flop_pos.values()):
        return None

    pre_acts = [a for a in (hand.get("actions") or []) if a.get("street") == "preflop"]
    allin_pre = {a["seat"] for a in pre_acts if a.get("action") == "allin" and a.get("seat") in flop_pos}
    shoved_post = {a["seat"] for a in (hand.get("actions") or []) if a.get("street") != "preflop" and a.get("action") == "allin"}
    for s in (set(hand.get("allin") or []) - shoved_post) & set(flop_seats):
        fs = _flop_stack(hand, s)
        if fs is None or fs <= 0.05:
            allin_pre.add(s)
    if not allin_pre:
        return None
    live_seats = [s for s in flop_seats if s not in allin_pre]
    if len(live_seats) < 2:
        return None

    # Reconstruct preflop starting stacks for each flop seat
    pre_stacks = {}
    for s, pos in flop_pos.items():
        st = _start_stack(hand, s)
        if st is None:
            to = max((float(a.get("to") or 0.0) for a in pre_acts if a.get("seat") == s), default=0.0)
            fs = 0.0 if s in allin_pre else _flop_stack(hand, s)
            st = None if fs is None else fs + to
        if st is not None and st > 0.05:
            pre_stacks[pos] = float(st)

    # Track preflop aggressive sequence
    seq = [(a.get("seat"), a.get("pos"), a.get("action"), a.get("to")) for a in pre_acts if a.get("action") != "fold"]
    if not seq:
        return None
    txt = ", ".join(f"{p} {act}" + (f" {to:g}" if to else "") for _, p, act, to in seq)
    dead = ((hand.get("start") or {}).get("preflop") or {}).get("dead") or 0.0
    sb = _sb_name(n)

    opener = None
    first_jammer = None
    last_jammer = None
    jam_level = 0.0
    iso_raiser = None
    limpers = set()
    for seat, pos, act, to in seq:
        tov = float(to or 0.0)
        if act == "raise":
            if opener is None and first_jammer is None:
                opener = pos
            elif first_jammer is not None and tov > jam_level + 0.05:
                iso_raiser = pos
        elif act == "allin":
            if first_jammer is None:
                first_jammer = pos
            last_jammer = pos
            jam_level = max(jam_level, tov, pre_stacks.get(pos, 0.0))
        elif act == "call" and opener is None and first_jammer is None:
            limpers.add(pos)

    jammer_ref = last_jammer or first_jammer or flop_pos[next(iter(allin_pre))]
    jam_depth = max(jam_level, pre_stacks.get(jammer_ref, 0.0), 10.0)

    def fetch_action_weights(eff_q, candidates):
        """Try ordered `(key, [action_priority...])` lookups; return `(weights, src)` or `(None, None)`."""
        for key, act_list in candidates:
            node, src = lookup(n, max(5.0, float(eff_q)), dead, game, key)
            if node is None:
                continue
            reach = np.asarray(node["reach"], float)
            strat_all = np.asarray(node["strategy"], float)
            acts = node["actions"]
            for want in act_list:
                if want == "allin+raise":
                    w_comb = np.zeros(169, dtype=float)
                    for sub_a in ("allin", "raise"):
                        if sub_a in acts:
                            w_comb += strat_all[acts.index(sub_a)]
                    w = np.clip(reach * np.clip(w_comb, 0.0, 1.0), 0.0, 1.0)
                    if float((w * COMBO_WEIGHTS).sum()) > 1e-3:
                        return w, src
                elif want in acts:
                    w = np.clip(reach * strat_all[acts.index(want)], 0.0, 1.0)
                    if float((w * COMBO_WEIGHTS).sum()) > 1e-3:
                        return w, src
        return None, None

    weights, sources = {}, set()
    for s, pos in flop_pos.items():
        p_stk = pre_stacks.get(pos, jam_depth)
        is_jammer = s in allin_pre
        if is_jammer:
            eff_q = min(p_stk, pre_stacks.get(opener, p_stk)) if (opener and opener != pos) else p_stk
            if opener is None or opener == pos:
                cands = [(f"RFI:{pos}", ["allin", "allin+raise", "raise"])]
            else:
                cands = [
                    (f"VS_OPEN:{pos}:{opener}", ["allin", "raise", "allin+raise"]),
                    (f"RFI:{pos}", ["allin", "raise"]),
                ]
        elif pos == iso_raiser:
            ref = opener or jammer_ref
            eff_q = min(p_stk, jam_depth)
            cands = [
                (f"VS_OPEN:{pos}:{ref}", ["raise", "allin"]),
                (f"RFI:{pos}", ["raise"]),
            ]
        elif pos == opener:
            eff_q = min(p_stk, jam_depth)
            cands = [
                (f"VS_3BETJAM:{pos}:{jammer_ref}", ["call"]),
                (f"VS_3BET:{pos}:{jammer_ref}", ["call", "allin"]),
                (f"VS_JAM:{pos}:{jammer_ref}", ["call"]),
                (f"RFI:{pos}", ["raise"]),
            ]
        elif iso_raiser is not None and pos != iso_raiser:
            eff_q = min(p_stk, pre_stacks.get(iso_raiser, p_stk))
            cands = [
                (f"VS_OPEN:{pos}:{iso_raiser}", ["call", "raise"]),
                (f"VS_JAM:{pos}:{jammer_ref}", ["call"]),
            ]
        elif opener is None:
            # Called a first-in jam
            eff_q = min(p_stk, jam_depth)
            cands = [
                (f"VS_JAM:{pos}:{jammer_ref}", ["call"]),
                (f"VS_OPEN:{pos}:{jammer_ref}", ["call", "raise"]),
            ]
        else:
            # Cold-caller of open + short jam, or limper who called a jam
            eff_q = min(p_stk, jam_depth)
            if pos in limpers and pos == sb:
                cands = [
                    (f"VS_JAM:{pos}:{jammer_ref}", ["call"]),
                    (f"RFI:{sb}", ["call", "raise"]),
                ]
            else:
                cands = [
                    (f"VS_JAM:{pos}:{jammer_ref}", ["call"]),
                    (f"VS_OPEN:{pos}:{opener}", ["call"]),
                ]
        w, src = fetch_action_weights(eff_q, cands)
        if w is None:
            w = np.full(169, 0.35, dtype=float)
            src = "estimated side-pot range"
        weights[pos] = w
        sources.add(src)

    allin_names = [flop_pos[s] for s in sorted(allin_pre)]
    live_stacks = [pre_stacks[flop_pos[s]] for s in live_seats if flop_pos[s] in pre_stacks]
    eff_live = min(live_stacks) if live_stacks else jam_depth
    note = (f"Side-pot flop ({', '.join(allin_names)} all-in preflop for {jam_depth:g}bb): "
            "ranges seeded from preflop jam/call charts")
    return {
        "weights": weights,
        "line": txt,
        "source": " + ".join(sorted(sources)),
        "eff_preflop": round(eff_live, 2),
        "notes": [note],
    }


def build_ranges(hand, lookup, game, multiway=False):
    """lookup(n, eff, dead, game, key) -> (node, source) | (None, reason), e.g. SolvedCharts.node.
    multiway: the flop had three or more players (tries side-pot all-in ranges when a seat went
    all-in preflop, then `solver_v2` line-by-line ranges for 3-5 way pots, falling back to `mw.multiway_plan`).
    Returns {"weights": {pos: array(169)}, "line", "source", "notes"} or (None, reason)."""
    g_norm = modes.normalize(game)
    if multiway:
        side_rng = _try_side_pot_ranges(hand, lookup, game)
        if side_rng is not None:
            return side_rng, None
        if 3 <= len(players_at(hand, "flop")) <= 5:
            v2_rng = _try_v2_line_ranges(hand, lookup, game)
            if v2_rng is not None:
                return v2_rng, None
        limp_rng = _try_limped_v2_ranges(hand, lookup, game)
        if limp_rng is not None:
            return limp_rng, None
        plan, line = mw.multiway_plan(hand)
        plan_notes = [] if plan is None else list(dict.fromkeys(v[2] for v in plan.values() if len(v) > 2))
        plan = None if plan is None else {p: v[:2] for p, v in plan.items()}
    else:
        lib_rng = _try_preflop_lib_ranges(hand, lookup, game)
        if lib_rng is not None:
            return lib_rng, None
        plan, line, plan_notes = preflop_plan(hand)
        # If `preflop_plan` only has an assumed early-limp proxy (or Exploit mode has a solved
        # limp line in `solver_v2`), prefer exact `solver_v2` limp blueprint ranges when available.
        if (
            plan is not None
            and any("limped" in n for n in plan_notes)
            and getattr(getattr(lookup, "__self__", None), "v2_charts", None) is not None
        ):
            v2_limp = _try_v2_line_ranges(hand, lookup, game, min_players=2)
            if v2_limp is not None:
                return v2_limp, None
            limp_fb = _try_limped_v2_ranges(hand, lookup, game)
            if limp_fb is not None:
                return limp_fb, None
    steps = None
    if plan is None and not multiway:
        # not one of the lines above: follow the hand's own line through a chart export's lines
        steps, lline = line_plan(hand)
        if steps is None:
            if g_norm.get("profile") == "exploit":
                lib_fb = _try_preflop_lib_ranges(hand, lookup, game, allow_exploit=True)
                if lib_fb is not None:
                    return lib_fb, None
            return None, lline
        plan, line, plan_notes = {p: (v["key"], v["action"]) for p, v in steps.items()}, lline, []
    if plan is None:
        return None, line
    positions = hand["positions"]
    n = len(positions)
    seat_of = {v: int(k) for k, v in positions.items()}
    stacks = []
    for pos in plan:
        s = _start_stack(hand, seat_of[pos])
        if s is None:                        # preflop stacks unread: the flop stack plus what went in
            to = max((a["to"] or 0.0 for a in hand["actions"] if a["street"] == "preflop" and a["pos"] == pos),
                     default=0.0)
            fs = _flop_stack(hand, seat_of[pos])
            s = None if fs is None else fs + to
        if s is not None:
            stacks.append(s)
    if len(stacks) < 2:
        return None, "stacks not read"
    eff = min(stacks)
    dead = ((hand.get("start") or {}).get("preflop") or {}).get("dead") or 0.0
    weights, sources, infos = {}, set(), []
    for pos, (key, action) in plan.items():
        node, src = lookup(n, eff, dead, game, key)
        if steps is not None:
            if node is None:
                if not multiway and g_norm.get("profile") == "exploit":
                    lib_fb = _try_preflop_lib_ranges(hand, lookup, game, allow_exploit=True)
                    if lib_fb is not None:
                        return lib_fb, None
                return None, f"preflop line {line}: {src}"
            weights[pos], more = _line_weights(pos, steps[pos], node)
            if weights[pos] is None:
                if not multiway and g_norm.get("profile") == "exploit":
                    lib_fb = _try_preflop_lib_ranges(hand, lookup, game, allow_exploit=True)
                    if lib_fb is not None:
                        return lib_fb, None
                return None, f"preflop line {line}: {more}"
            infos.append(more)
            sources.add(src)
            continue
        if node is None:
            if not multiway and g_norm.get("profile") == "exploit":
                lib_fb = _try_preflop_lib_ranges(hand, lookup, game, allow_exploit=True)
                if lib_fb is not None:
                    return lib_fb, None
            return None, f"no preflop chart for {key}: {src}"
        if action not in node["actions"]:
            return None, f"{key} has no {action} in the charts"
        strat = np.asarray(node["strategy"], float)[node["actions"].index(action)]
        weights[pos] = np.clip(np.asarray(node["reach"], float) * strat, 0.0, 1.0)
        sources.add(src)
    if infos:
        plan_notes = _line_notes(infos)
    return {"weights": weights, "line": line, "source": " + ".join(sorted(sources)), "eff_preflop": eff,
            "notes": plan_notes}, None


def _estimate_late_flop_ranges(hand, lookup, game):
    """Fallback approximate flop starting ranges when tracking joined after preflop was swept.

    Infers limped / single-raised / 3-bet structure from the flop starting pot and active seats'
    preflop order, attaching a clear caution note so the HUD keeps playing instead of stalling.
    """
    positions = hand.get("positions") or {}
    n = len(positions)
    if not n:
        return None
    flop_seats = players_at(hand, "flop")
    if not (2 <= len(flop_seats) <= 8):
        return None
    from .spot import POSITION_NAMES
    preflop_order = POSITION_NAMES.get(n) or []
    flop_pos = [positions.get(str(s)) for s in flop_seats]
    if any(not p for p in flop_pos):
        return None
    ordered_pos = sorted(flop_pos, key=lambda p: preflop_order.index(p) if p in preflop_order else 99)

    fl_st = (hand.get("start") or {}).get("flop") or {}
    pot = fl_st.get("pot")
    fl_stacks = fl_st.get("stacks") or {}
    stk_vals = [float(fl_stacks.get(s, fl_stacks.get(str(s)))) for s in flop_seats
                if fl_stacks.get(s, fl_stacks.get(str(s))) is not None]
    if not pot or len(stk_vals) < 2:
        return None
    pot = float(pot)
    eff = round(min(stk_vals) + pot / max(len(flop_seats), 2), 2)
    g = modes.normalize(game)
    dead = 0.0 if g["mode"] == "cash" else (1.0 if n >= 7 else (0.75 if n == 6 else 0.5))
    sb = _sb_name(n)

    opener = ordered_pos[0]
    plan = {}
    if pot <= 3.8 + 0.8 * max(0, len(ordered_pos) - 2):
        kind_lbl = "limped pot"
        for p in ordered_pos:
            if p == "BB":
                plan[p] = ("BB_VS_LIMP", "check")
            elif p == sb:
                plan[p] = (f"RFI:{sb}", "call")
            else:
                plan[p] = (f"RFI:{p}", "raise")
    elif len(ordered_pos) == 2 and pot >= 13.0:
        kind_lbl = "3-bet pot"
        plan[opener] = (f"VS_3BET:{opener}:{ordered_pos[1]}", "call")
        plan[ordered_pos[1]] = (f"VS_OPEN:{ordered_pos[1]}:{opener}", "raise")
    else:
        kind_lbl = "single-raised pot"
        plan[opener] = (f"RFI:{opener}", "raise")
        for p in ordered_pos[1:]:
            plan[p] = (f"VS_OPEN:{p}:{opener}", "call")

    weights, sources = {}, set()
    for pos, (key, action) in plan.items():
        node, src = lookup(n, eff, dead, game, key)
        if node is None or action not in node["actions"]:
            node2, src2 = (lookup(n, eff, dead, game, f"RFI:{pos}") if pos != "BB" else (None, None))
            if node2 is not None and "raise" in node2["actions"]:
                strat = np.asarray(node2["strategy"], float)[node2["actions"].index("raise")]
                w = np.clip(np.asarray(node2["reach"], float) * strat, 0.0, 1.0)
                weights[pos] = w if float(w.sum()) > 1e-4 else np.full(169, 0.5, dtype=float)
                sources.add(src2)
            else:
                weights[pos] = np.full(169, 0.5, dtype=float)
                sources.add("estimated wide range")
            continue
        strat = np.asarray(node["strategy"], float)[node["actions"].index(action)]
        w = np.clip(np.asarray(node["reach"], float) * strat, 0.0, 1.0)
        weights[pos] = w if float(w.sum()) > 1e-4 else np.full(169, 0.5, dtype=float)
        sources.add(src)

    note = (f"Tracking joined after preflop: assumed {kind_lbl} ({' vs '.join(ordered_pos)}) "
            f"from the {pot:g}bb flop pot")
    return {
        "weights": weights,
        "line": f"{kind_lbl} (estimated from {pot:g}bb pot)",
        "source": " + ".join(sorted(sources)),
        "eff_preflop": eff,
        "notes": [note],
    }


def range_string(w, eps=0.0005):
    out = []
    for name, f in zip(HAND_NAMES, w):
        if f >= 1 - eps:
            out.append(name)
        elif f > eps:
            out.append(f"{name}:{f:.3f}")
    return ",".join(out)


# ---------------------------------------------------------------- 2. the street's spot
def _street_stack(hand, seat, street):
    st = (hand.get("start") or {}).get(street) or {}
    return (st.get("stacks") or {}).get(seat, (st.get("stacks") or {}).get(str(seat)))


def check_hand(hand):
    """None when the current street can be solved for the hero, else the reason it can't (yet)."""
    if hand is None:
        return "no hand tracked yet"
    if hand.get("finished"):
        return "hand finished"
    street = hand.get("street")
    if street not in STREETS:
        return "waiting for the flop"
    if len(hand.get("board") or []) != 3 + STREETS.index(street):
        return f"waiting for the {street} card to be read"
    if 0 not in hand["in_hand"]:
        return "you're out of this hand"
    if len(hand["in_hand"]) < 2:
        return "hand over: everyone else folded"
    allin = set(hand.get("allin") or []) & set(hand["in_hand"])
    shoved_now = {a["seat"] for a in hand["actions"] if a["street"] == street and a["action"] == "allin"}
    live = [s for s in hand["in_hand"] if s not in allin]
    if 0 in allin or (len(live) < 2 and not allin & shoved_now):
        # the hero is all-in, or nobody with chips is left to bet against: nothing left to decide.
        # (A villain shoving this street leaves the hero a call-or-fold decision, which is advised;
        # in a 3-way pot one player all-in leaves the other two betting into a side pot.)
        return "a player is all-in: no decisions left"
    hero = hand.get("hero") or ""
    if len(hero) != 4 or "?" in hero:
        return "a hole card's suit wasn't read"
    if any("?" in c for c in hand["board"]):
        return "a board card wasn't read"
    if len({hero[0:2], hero[2:4], *hand["board"]}) != 2 + len(hand["board"]):
        return "hole cards and board overlap (misread)"
    return None


def _combo_string(hands, eps=1e-5):
    """GTOpen range text from {combo: weight}, combo by combo ("AhKh:0.12345")."""
    return ",".join(f"{c}:{w:.5f}" for c, w in hands.items() if w >= eps)


def _tokens(txt):
    return [t for t in txt.replace(",", " ").split() if t]


def off_tree_sizes(hand, street, players, req):
    """Bets and raises logged on this street that the request's menu doesn't hold (more than
    SIZE_NOTE from its nearest size): ({(player, "bet"|"raise"): [size tokens]}, notes).
    Follows GTOpen's sizing: a bet is % of the pot, a raise % of the pot after calling, on top
    of the call; anything within the all-in threshold of the stack is the all-in."""
    si = STREETS.index(street)
    pot0, eff = req["starting_pot"], req["effective_stack"]
    snap = req.get("allin_threshold", 85) / 100.0
    put, sb = [pot0 / 2, pot0 / 2], [0.0, 0.0]
    extra, notes = {}, []
    for a in hand["actions"]:
        p = players.get(a["seat"])
        if a["street"] != street or p is None:
            continue
        o = 1 - p
        if a["action"] == "call":
            put[p] += sb[o] - sb[p]
            sb[p] = sb[o]
            continue
        if a["action"] not in ("bet", "raise", "allin") or not a.get("to"):
            continue
        to = a["to"] * CHIPS
        max_to = sb[p] + eff - (put[p] - pot0 / 2)
        facing = sb[o] - sb[p]
        if facing > 1e-9 and to <= sb[o] + 1e-9:            # all-in for less than the bet: a call
            put[p] += to - sb[p]
            sb[p] = to
            continue
        side = "oop" if p == 0 else "ip"
        if facing <= 1e-9:
            field, base, start = "bet", put[0] + put[1], 0.0
        else:
            field, base, start = "raise", put[0] + put[1] + facing, sb[o]
        pct = (to - start) / base * 100
        allin = a["action"] == "allin" or to >= snap * max_to - 1e-9
        target = max_to if allin else to
        have = _tokens(req[side][si][field]) + extra.get((p, field), [])
        cands = []
        for t in have:
            c = max_to if t == "a" else start + float(t) / 100.0 * base
            cands.append(max_to if c >= snap * max_to - 1e-9 else c)
        if not cands or min(abs(c - target) for c in cands) / max(target, 1e-9) > SIZE_NOTE:
            extra.setdefault((p, field), []).append("a" if allin else f"{pct:.1f}")
            what = "all-in" if allin else f"{a['action']} {a['to']:g}bb ({pct:.0f}% of the pot)"
            notes.append(f"{a['pos']} {what}: not in the bet menu, so the {street} was solved with it added")
        put[p] += min(to, max_to) - sb[p]
        sb[p] = min(to, max_to)
    return extra, notes


def build_spot(hand, ranges, game, street="flop", carry=None):
    """The GTOpen /api/spot request for this street plus what the advice needs to read it back.
    ranges: the preflop ranges (build_ranges); carry: on the turn and river, the ranges the previous
    street's solve ended with ({"hands": {seat: {combo: weight}}, "notes"}, see PostflopEngine)."""
    si = STREETS.index(street)
    positions = hand["positions"]
    n = len(positions)
    seats = players_at(hand, street)
    pos = {s: positions[str(s)] for s in seats}
    if n == 2:
        oop = next(s for s in seats if pos[s] == "BB")
    else:
        oop = min(seats, key=lambda s: POSTFLOP_ORDER.index(pos[s]) if pos[s] in POSTFLOP_ORDER else 99)
    ip = next(s for s in seats if s != oop)
    pot = ((hand.get("start") or {}).get(street) or {}).get("pot")
    stacks = [_street_stack(hand, s, street) for s in (oop, ip)]
    if not pot or any(s is None for s in stacks):
        return None, f"the {street}'s pot or stacks weren't read"
    hero = hand["hero"]
    notes = list(ranges.get("notes") or [])
    hero_side = "oop" if oop == 0 else "ip"
    if carry is None:
        w = {p: ranges["weights"][pos[s]].copy() for p, s in (("oop", oop), ("ip", ip))}
        cls = hole_cards_to_class(hero[0], hero[2], hero[1] == hero[3])
        k = HAND_INDEX.get(cls)
        if k is not None and w[hero_side][k] < HERO_FLOOR:
            notes.append(f"{cls} is rarely in your range on this line ({w[hero_side][k] * 100:.1f}%): "
                         "kept in at a small weight to read its advice")
            w[hero_side][k] = HERO_FLOOR
        rng = {p: range_string(w[p]) for p in ("oop", "ip")}
    else:
        notes += carry.get("notes") or []
        rng = {}
        for p, s in (("oop", oop), ("ip", ip)):
            hands = dict(carry["hands"][s])
            if p == hero_side:
                want = {card_index(hero[0:2]), card_index(hero[2:4])}
                top = max(hands.values(), default=1.0) or 1.0
                c = next((c for c in hands if {card_index(c[0:2]), card_index(c[2:4])} == want), hero)
                if hands.get(c, 0.0) < HERO_FLOOR * top:
                    notes.append(f"{hero} is rarely in your range by now ({hands.get(c, 0.0) / top * 100:.1f}% "
                                 "of your likeliest hands): kept in at a small weight to read its advice")
                    hands[c] = HERO_FLOOR * top
            rng[p] = _combo_string(hands)
    from . import modes
    g = modes.normalize(game)
    rake = g["mode"] == "cash"
    if g["icm_stage"]:
        notes.append("ICM isn't applied postflop yet: chip EV")
    eff = min(stacks)

    def menu(sizes, donk=False):
        return [{"bet": sizes[st][0], "raise": sizes[st][1], "donk": sizes[st][0] if donk else ""}
                for st in STREETS]
    req = {"board": "".join(hand["board"][:3 + si]), "range_oop": rng["oop"], "range_ip": rng["ip"],
           "starting_pot": round(pot * CHIPS, 2), "effective_stack": round(eff * CHIPS, 2),
           "rake_pct": g["rake_pct"] if rake else 0.0, "rake_cap": g["rake_cap"] * CHIPS if rake else 0.0,
           "allin_threshold": 85, "add_allin": False}
    if si == 0:
        req.update(max_raises=MAX_RAISES["full"], oop=menu(SIZES), ip=menu(SIZES))
        small = dict(req, max_raises=MAX_RAISES["small"], oop=menu(SIZES_SMALL), ip=menu(SIZES_SMALL))
    else:
        later = dict(LATER_SIZES, flop=LATER_SIZES["turn"])     # the flop's entry isn't read below the root
        req.update(max_raises=LATER_MAX_RAISES, oop=menu(later, donk=True), ip=menu(later))
        small = None
    players = {oop: 0, ip: 1}
    extra, size_notes = off_tree_sizes(hand, street, players, req)
    for r in (req, small):
        if r is None:
            continue
        for (p, field), toks in extra.items():
            side = "oop" if p == 0 else "ip"
            r[side] = [dict(m) for m in r[side]]
            r[side][si][field] = " ".join(_tokens(r[side][si][field]) + toks)
    meta = {"kind": "hu", "players": players, "pos": pos, "hero_player": 0 if oop == 0 else 1, "street": street,
            "pot": pot, "eff": eff, "notes": notes + size_notes, "line": ranges["line"],
            "source": ranges["source"], "resized": bool(extra)}
    return {"request": req, "request_small": small, "meta": meta}, None


def job_key(hand, spot):
    """One solve: the hand, the street and everything sent to GTOpen (ranges, sizes, pot, stacks)."""
    import hashlib
    import json
    digest = hashlib.sha1(json.dumps([spot["request"], spot.get("request_small")], sort_keys=True)
                          .encode()).hexdigest()
    return (hand["id"], spot["meta"]["street"], digest)


# ---------------------------------------------------------------- 4. walking the solved tree
class NeedView(Exception):
    """The walk needs a node view the solver hasn't been asked for yet."""

    def __init__(self, path):
        super().__init__(path)
        self.path = path


def _step(i):
    return {"type": "action", "index": i}


def _tk(path):
    """A path as a hashable key (action steps by index, card steps by card)."""
    return tuple((s["type"], s.get("index", s.get("card"))) for s in path)


def _match(view, act):
    """Index of the tree action matching one logged action, and a note when the size is off-tree."""
    acts = view["actions"]
    kinds = [a["kind"] for a in acts]
    kind = act["action"]
    if kind in ("check", "call", "fold"):
        return (kinds.index(kind), None) if kind in kinds else (None, f"no {kind} in the tree here")
    sized = [i for i, a in enumerate(acts) if a["kind"] in ("bet", "raise")]
    if kind == "allin":
        if not sized:
            return (kinds.index("call"), None) if "call" in kinds else (None, "no all-in in the tree here")
        i = max(sized, key=lambda j: acts[j]["amount"])
    else:
        cand = [j for j in sized if acts[j]["kind"] == kind] or sized
        if not cand:
            return None, f"no {kind} in the tree here"
        i = min(cand, key=lambda j: abs(acts[j]["amount"] - (act.get("to") or 0.0) * CHIPS))
    to = (act.get("to") or 0.0) * CHIPS
    amt = acts[i]["amount"]
    note = None
    if to > 0 and abs(amt - to) / to > SIZE_NOTE:
        pot = view["pot"]
        note = (f"{act['pos']} {kind} {to / CHIPS:g}bb ({to / pot * 100:.0f}% pot): solved as the tree's "
                f"nearest size, {round(amt / CHIPS, 2):g}bb")
    return i, note


def walk(get, actions, players, hero_player, hero_turn, trail=None):
    """Follow a street's logged actions from the root. get(path) -> node view (may raise NeedView).
    trail, if given, collects every view passed (root first). Returns (view, path, notes) or
    (None, path, reason)."""
    path, notes = [], []
    view = get(path)
    if trail is not None:
        trail.append(view)
    for act in actions:
        p = players.get(act["seat"])
        if p is None:
            continue
        if view["node_type"] != "action":
            return None, path, "the logged actions go past the end of the street in the tree"
        for _ in range(2):
            if view["node_type"] != "action" or view["player"] == p:
                break
            # the player to act in the tree checked without it being seen: step past the check
            kinds = [a["kind"] for a in view["actions"]]
            if "check" not in kinds:
                return None, path, "the logged action order doesn't fit the tree"
            path = path + [_step(kinds.index("check"))]
            view = get(path)
            if trail is not None:
                trail.append(view)
        if view["node_type"] != "action" or view["player"] != p:
            return None, path, "the logged action order doesn't fit the tree"
        i, note = _match(view, act)
        if i is None:
            return None, path, note
        if note:
            notes.append(note)
        path = path + [_step(i)]
        view = get(path)
        if trail is not None:
            trail.append(view)
    for _ in range(2):
        if not (view["node_type"] == "action" and view["player"] != hero_player and hero_turn):
            break
        kinds = [a["kind"] for a in view["actions"]]
        if "check" not in kinds:
            break
        path = path + [_step(kinds.index("check"))]         # villain checked, the label wasn't seen yet
        view = get(path)
    return view, path, notes


def _label(a, view):
    amt = round(a["amount"] / CHIPS, 2)
    if a["kind"] in ("check", "fold"):
        return a["kind"].title()
    if a["kind"] == "call":
        return f"Call {amt:g}"
    if a["label"].lower().startswith("all-in"):
        return f"All-in {amt:g}"
    if a["kind"] == "bet":
        return f"Bet {amt:g} ({a['amount'] / view['pot'] * 100:.0f}%)"
    return f"Raise to {amt:g}"


def hero_advice(view, hero_player, hero_cards):
    """The hero's combo at a node where the hero acts: frequencies and EVs per action (bb)."""
    want = {card_index(hero_cards[0:2]), card_index(hero_cards[2:4])}
    hands = view["players"][hero_player]["hands"]
    h = next((x for x in hands if {x["c1"], x["c2"]} == want), None)
    if h is None or h.get("strategy") is None:
        return None
    evs = [None if e is None else e / CHIPS for e in (h.get("evs") or [None] * len(view["actions"]))]
    best = max((e for e in evs if e is not None), default=None)
    # how the whole range plays this node (reach-weighted)
    tot = np.zeros(len(view["actions"]))
    for x in hands:
        if x.get("strategy"):
            tot += np.asarray(x["strategy"]) * x["reach"]
    rng = tot / max(tot.sum(), 1e-12)
    rows = []
    for i, a in enumerate(view["actions"]):
        rows.append({"label": _label(a, view), "kind": a["kind"], "freq": round(h["strategy"][i], 3),
                     "ev": None if evs[i] is None else round(evs[i], 2),
                     "ev_loss": None if evs[i] is None or best is None else round(best - evs[i], 2),
                     "range_freq": round(float(rng[i]), 3)})
    return {"hand": hero_cards, "actions": rows, "equity": None if h.get("eq") is None else round(h["eq"], 3),
            "ev": None if h.get("ev") is None else round(h["ev"] / CHIPS, 2), "weight": h["weight"]}


# ---------------------------------------------------------------- 3. the background solver
class PostflopEngine:
    """Owns a persistent solver_v2 daemon (+ optional gto-server) and solves one street at a time;
    advise() never blocks.

    Hybrid routing when `solver_v2` is available (`use_v2=True` in live play):
      - Heads-up pots (`hu_engine="auto"` / `"solver_v2"`): sub-3.2s pure-CPU `TurnValueNet`
        1-street unabstracted DCFR+ on Flop + exact O(N) `exact_hu` CFR+ (with Reach-Safe
        off-tree re-solving) on Turn & River with exact street-to-street combo range carry-over
        (zero GPU VRAM overhead; set `hu_engine="gtopen"` to use GPU GTOpen instead).
      - 3-8 way pots (flop, turn, river): solved live by `solver_v2` with exact street-to-street
        combo range carry-over (M4 local_max / server_max blueprint continuations + exact_hu
        fold-down takeover when a multiway pot folds down to 2 players).
    """

    def __init__(self, lookup, gtopen_dir=None, port=PORT, api=None,
                 v2_server=None, use_v2=None, v2_blueprint=None, v2_buckets=None,
                 v2_turn_net=None, hu_engine=None, v2_time_ms=5000,
                 v2_registry=None, v2_data_dir=None, v2_max_loaded_gb=None):
        self.lookup = lookup
        self.gtopen_dir, self.port = gtopen_dir, port
        self._api = api                       # api(path, body) -> dict; tests pass a fake
        self._server = None
        self.version = 0                      # bumped whenever new results land
        self._cv = threading.Condition()
        self._want = None                     # (key, spot) the HUD wants solved
        self._job = None                      # key being / last solved
        self._phase = None                    # starting | building | solving | rough | refining | done | error
        self._error = None
        self._progress = {}
        self._views = {}                      # (key, phase tag, path) -> view
        self._view_tag = 0
        self._wanted_paths = []
        self._prefetch = collections.deque()  # flop nodes read ahead, so the walk rarely waits
        self._tree_note = None                # set when the small bet menu was used
        self._job_si = 0                      # the street the solved tree starts on (0 = flop)
        self._carry = {}                      # earlier street's solve key -> the ranges it ended with
        self._last_ok = {}                    # (hand id, street) -> (key, spot) of its last readable solve
        self._eq_cache = {}                   # (hand id, board, villains, ranges) -> equity
        self._warm = False
        self._thread = None
        self._atexit_registered = False

        # solver_v2 hybrid backend (disabled by default when a test injects fake `api=...`)
        self._v2_server = v2_server
        self._v2_owns_server = v2_server is None
        self._v2_blueprint = v2_blueprint
        self._v2_buckets = v2_buckets
        self._v2_turn_net = v2_turn_net
        self._v2_pinned_meta = None
        self._v2_registry = None
        self._v2_owns_registry = False
        self._v2_has_blueprint = bool(v2_server.blueprint_path) if v2_server is not None else False
        self._v2_has_turn_net = bool(v2_server.turn_net_path) if v2_server is not None else False
        self._v2_time_ms = int(v2_time_ms)
        if use_v2 is not None:
            self._use_v2 = bool(use_v2)
        elif v2_server is not None or v2_registry is not None:
            self._use_v2 = True
        elif api is not None:
            self._use_v2 = False
        else:
            from . import solver_v2 as v2
            self._use_v2 = os.path.isfile(v2.exe_path())

        if self._use_v2 and v2_server is None and not v2_blueprint:
            from . import solver_v2 as v2
            if v2_registry is not None:
                self._v2_registry = v2_registry
                self._v2_owns_registry = False
            else:
                self._v2_registry = v2.BlueprintRegistry(
                    data_dir=v2_data_dir,
                    turn_net_path=v2_turn_net,
                    max_loaded_gb=float(v2_max_loaded_gb) if v2_max_loaded_gb is not None else None,
                )
                self._v2_owns_registry = True
                self._register_close()
            self._v2_has_blueprint = bool(self._v2_registry.entries)
            self._v2_has_turn_net = bool(self._v2_registry.turn_net_path)

        he = str(hu_engine or "auto").strip().lower()
        if he in ("valuenet", "v2", "solver_v2"):
            self._hu_engine = "solver_v2"
        elif he == "gtopen":
            self._hu_engine = "gtopen"
        else:
            if api is not None:
                self._hu_engine = "gtopen"
            elif self._use_v2:
                from . import solver_v2 as v2
                has_tn = (
                    bool(v2_server.turn_net_path)
                    if v2_server is not None
                    else bool(self._v2_registry.turn_net_path if self._v2_registry is not None
                              else v2.find_best_turn_net(v2_turn_net))
                )
                self._hu_engine = "solver_v2" if has_tn else "gtopen"
            else:
                self._hu_engine = "gtopen"

        self._v2_cv = threading.Condition()
        self._v2_want = None                  # (v2_key, req_dict, meta, route)
        self._v2_running = None               # v2_key currently running
        self._v2_running_meta = None          # (hand_id, street, n_actions, n_players) of active job
        self._v2_running_srv = None           # active SolverV2Server daemon for cooperative cancel
        self._v2_results = {}                 # v2_key -> {"res": dict|None, "err": str|None, ...}
        self._v2_carry = {}                   # v2_key -> carry dict
        self._v2_street_start = {}            # (hand_id, street) -> pinned {"pot", "stacks"}
        self._v2_warm = False
        self._v2_warm_pending = False
        self._v2_warm_route = None
        self._v2_warm_bp = None
        self._v2_thread = None

    def _register_close(self):
        if not self._atexit_registered:
            self._atexit_registered = True
            atexit.register(self.close)

    # ------------------------------------------------------------ HUD side
    def warm(self, game=None, n_players=None, stack_bb=None):
        """Start the active postflop backend(s) ahead of the first flop."""
        if self._hu_engine == "gtopen":
            with self._cv:
                if not self._warm:
                    self._warm = True
                    self._ensure_thread()
                    self._cv.notify_all()
        if self._use_v2 and self._v2_server is None:
            route = self._route_from_game(game, n_players, stack_bb)
            sel = self._select_v2_blueprint(route) if self._v2_registry is not None else None
            target_bp = sel["path"] if sel is not None else "__default__"
            with self._v2_cv:
                if not self._v2_warm or (self._v2_registry is not None and target_bp != self._v2_warm_bp):
                    self._v2_warm = True
                    self._v2_warm_route = route
                    self._v2_warm_bp = target_bp
                    self._v2_warm_pending = True
                    self._ensure_v2_thread()
                    self._v2_cv.notify_all()

    def advise(self, hand, game):
        """Chart dict for the current postflop spot (advice, or the reason there isn't any)."""
        why = check_hand(hand)
        if why:
            return self._chart(hand, None, status="unsupported", message=why)
        if len(players_at(hand, "flop")) > 2:
            return self._advise_multiway(hand, game)
        ranges, why = build_ranges(hand, self.lookup, game)
        if ranges is None and self._use_v2 and why and "tracking started late" in why:
            ranges = _estimate_late_flop_ranges(hand, self.lookup, game)
        if ranges is None:
            return self._no_ranges(hand, why)
        if self._use_v2 and self._hu_engine == "solver_v2":
            return self._advise_v2(hand, ranges, game)
        street = hand["street"]
        carry = None
        for s in STREETS[:STREETS.index(street) + 1]:
            spot, why = build_spot(hand, ranges, game, s, carry)
            if spot is None:
                return self._chart(hand, None, status="unsupported", message=why)
            key = job_key(hand, spot)
            if s == street:
                break
            # an earlier street: the ranges its solve ended with go into the next street's solve
            carry, why = self._carry_of(hand, spot, key, carry)
            if carry is None:
                if why and self._use_v2:
                    with self._cv:
                        gto_err = self._phase == "error" and self._job == key
                    if gto_err:
                        fb_notes = list(ranges.get("notes") or []) + [
                            f"GTOpen unavailable ({why}): solved with solver_v2"
                        ]
                        return self._advise_v2(hand, ranges, game, notes=fb_notes)
                return self._carry_wait(hand, s, why)
        res = self._advise_stage(hand, spot, key)
        if self._use_v2 and res["postflop"]["status"] == "error":
            err_msg = res["postflop"].get("message") or "GTOpen error"
            fb_notes = list(ranges.get("notes") or []) + [
                f"GTOpen unavailable ({err_msg}): solved with solver_v2"
            ]
            return self._advise_v2(hand, ranges, game, notes=fb_notes)
        return res

    def _no_ranges(self, hand, why):
        # the HUD solver computing a missing preflop grid point: retry until it lands
        pending = "solving" in why or "queued" in why
        return self._chart(hand, None, status="solving" if pending else "unsupported",
                           message=f"Waiting for the preflop charts: {why}" if pending else why)

    def _carry_wait(self, hand, s, why):
        if why:
            return self._chart(hand, None, status="unsupported", message=why)
        nxt = STREETS[STREETS.index(s) + 1]
        with self._cv:
            prog = dict(self._progress)
        return self._chart(hand, None, status="solving", progress=prog,
                           message=f"Reading the ranges the {s} ended with, for the {nxt}…")

    def _advise_stage(self, hand, spot, key, equity=None):
        """The current street's solve: request it, follow the street's actions, read the hero's advice."""
        street = hand["street"]
        phase, err, prog, spot = self._request(key, spot)
        if phase == "error":
            return self._chart(hand, spot, status="error", message=err)
        if phase not in ("rough", "refining", "done"):
            old = self._previous_answer(hand, key, prog, equity)
            if old is not None:
                return old
            return self._chart(hand, spot, status="solving", message=f"Solving the {street}…", progress=prog,
                               equity=equity)
        meta = spot["meta"]
        acts = [a for a in hand["actions"] if a["street"] == street]
        try:
            view, path, notes = walk(lambda p: self._get_view(key, p), acts, meta["players"],
                                     meta["hero_player"], hand.get("hero_turn"))
        except NeedView:
            return self._chart(hand, spot, status="solving", message="Reading the solved tree…", progress=prog,
                               equity=equity)
        if view is None:
            return self._chart(hand, spot, status="unsupported", message=notes, progress=prog, equity=equity)
        with self._cv:
            self._last_ok = {k: v for k, v in self._last_ok.items() if k[0] == hand["id"]}
            self._last_ok[(hand["id"], street)] = (key, spot)
        if view["node_type"] != "action":
            return self._chart(hand, spot, status="waiting", message=f"{street.title()} betting is over",
                               notes=notes, progress=prog, equity=equity)
        if view["player"] != meta["hero_player"]:
            return self._chart(hand, spot, status="waiting", message="Waiting for another player to act",
                               notes=notes, progress=prog, equity=equity)
        adv = hero_advice(view, meta["hero_player"], hand["hero"])
        if adv is None:
            return self._chart(hand, spot, status="unsupported", message="your hand isn't in the solved range",
                               notes=notes, progress=prog, equity=equity)
        if adv.get("equity") is None and equity is not None and not equity.get("stale"):
            adv["equity"] = equity["equity"]
        return self._chart(hand, spot, status="ready", message=None, notes=notes, progress=prog, advice=adv,
                           refining=phase != "done", equity=equity)

    # ------------------------------------------------------------ 3-8 way pots (solver_v2)
    def _advise_multiway(self, hand, game):
        """3-8 players saw the flop: solve live via `solver_v2` with exact street-to-street combo
        range carry-over (showing showdown equity only if `solver_v2` is unavailable or >8 players)."""
        ranges, why = build_ranges(hand, self.lookup, game, multiway=True)
        if ranges is None and self._use_v2 and why and "tracking started late" in why:
            ranges = _estimate_late_flop_ranges(hand, self.lookup, game)
        if ranges is None:
            return self._no_ranges(hand, why)
        n_flop = len(players_at(hand, "flop"))
        notes = list(ranges.get("notes") or [])
        if self._use_v2 and 3 <= n_flop <= 8:
            return self._advise_v2(hand, ranges, game, notes=notes, multiway_fallback=True)
        reason = (f"{n_flop}-way pots exceed solver_v2's 8-player limit" if n_flop > 8
                  else "solver_v2 is not available for multiway solving")
        return self._chart(hand, None, status="equity", equity=self._equity(hand, ranges, None),
                           message=f"{reason}: your equity instead", notes=notes, ranges=ranges)

    def _equity(self, hand, ranges, carry):
        """Your equity against everyone else still in (their carried ranges if known, else preflop),
        and the pot odds when you face a bet. Cached per spot, so the number holds still."""
        seats = [s for s in hand["in_hand"] if s != 0]
        pos = hand["positions"]
        narrowed = carry is not None and all(s in carry["hands"] for s in seats)
        key = (hand["id"], tuple(hand["board"]), tuple(seats), narrowed and id(carry))
        with self._cv:
            hit = self._eq_cache.get(key)
        if hit is None:
            vill = [carry["hands"][s] if narrowed else ranges["weights"][pos[str(s)]] for s in seats]
            e = mw.equity(hand["hero"], hand["board"], vill)
            hit = {"equity": e, "players": len(seats), "narrowed": narrowed, "hand": hand["hero"]}
            with self._cv:
                self._eq_cache = {k: v for k, v in self._eq_cache.items() if k[0] == hand["id"]}
                self._eq_cache[key] = hit
        out = dict(hit)
        # a bet or raise from someone else on this street: their range is stronger than the one used
        out["stale"] = any(a["street"] == hand["street"] and a["seat"] != 0 and a["action"] in ("bet", "raise", "allin")
                           for a in hand["actions"])
        po = mw.pot_odds(hand)
        if po:
            out.update(to_call=po[0], pot=po[1], need=round(po[0] / (po[1] + po[0]), 3))
        return out

    def _request(self, key, spot):
        """Ask the worker for this solve (if it isn't the one wanted already); its phase now."""
        with self._cv:
            if self._want is None or self._want[0] != key:
                self._want = (key, spot)
                self._wanted_paths = []
                self._ensure_thread()
                self._cv.notify_all()
            phase, err, prog = self._phase if self._job == key else "queued", self._error, dict(self._progress)
            if self._job == key and self._tree_note:
                spot = dict(spot, meta=dict(spot["meta"], notes=spot["meta"]["notes"] + [self._tree_note]))
        return phase, err, prog, spot

    def _carry_of(self, hand, spot, key, prev_carry):
        """The ranges an earlier street's solve ended with, following that street's logged actions to
        the end of its betting: ({"hands": {seat: {combo: reach}}, "notes"}, None), (None, None) while
        it's being solved or read, or (None, reason). A player who took a line the solver almost never
        takes there (under LOW_LINE of their range) keeps the range they had before it: their reach after
        it is a handful of unconverged combos."""
        line = tuple((a["seat"], a["action"], a["to"]) for a in hand["actions"] if a["street"] == spot["meta"]["street"])
        if (key, line) in self._carry:
            return self._carry[(key, line)], None
        phase, err, _, spot = self._request(key, spot)
        if phase == "error":
            return None, err
        if phase not in ("rough", "refining", "done"):
            return None, None
        meta = spot["meta"]
        street = meta["street"]
        acts = [a for a in hand["actions"] if a["street"] == street]
        trail = []
        try:
            view, path, why = walk(lambda p: self._get_view(key, p), acts, meta["players"], meta["hero_player"],
                                   False, trail)
        except NeedView:
            return None, None
        if view is None:
            return None, f"the {street}'s actions don't fit its solved tree ({why}): no ranges for later streets"
        if view["node_type"] != "chance":
            return None, f"the {street}'s betting didn't end in its solved tree: no ranges for later streets"
        seat_of = {p: seat for seat, p in meta["players"].items()}
        notes = list((prev_carry or {}).get("notes") or [])
        hands = {}
        for p in (0, 1):
            src = view
            for a, b in zip(trail, trail[1:]):
                if a.get("node_type") != "action" or a.get("player") != p:
                    continue
                before = sum(x["reach"] for x in a["players"][p]["hands"])
                after = sum(x["reach"] for x in b["players"][p]["hands"])
                if before > 0 and after / before < LOW_LINE:
                    who = "you" if seat_of[p] == 0 else meta["pos"][seat_of[p]]
                    notes.append(f"on the {street} {who} took a line the solver almost never takes "
                                 f"({after / before * 100:.1f}% of the range): the range from before it is kept")
                    src = a
                    break
            hands[seat_of[p]] = {x["combo"]: float(x["reach"]) for x in src["players"][p]["hands"]}
        carry = {"hands": hands, "notes": notes}
        with self._cv:
            self._carry = {k: v for k, v in self._carry.items() if k[0][0] == hand["id"]}
            self._carry[(key, line)] = carry
        return carry, None

    def _previous_answer(self, hand, key, prog, equity=None):
        """While a street is re-solved with a bet size its first tree didn't have, the first tree's
        answer (that bet mapped to its nearest size), marked as re-solving. None if there isn't one."""
        with self._cv:
            prev = self._last_ok.get((hand["id"], hand["street"]))
        if prev is None or prev[0] == key:
            return None
        pkey, pspot = prev
        meta = pspot["meta"]
        acts = [a for a in hand["actions"] if a["street"] == hand["street"]]
        try:
            view, _, notes = walk(lambda p: self._cached_view(pkey, p), acts, meta["players"],
                                  meta["hero_player"], hand.get("hero_turn"))
        except NeedView:
            return None
        if view is None or view["node_type"] != "action" or view["player"] != meta["hero_player"]:
            return None
        adv = hero_advice(view, meta["hero_player"], hand["hero"])
        if adv is None:
            return None
        if adv.get("equity") is None and equity is not None and not equity.get("stale"):
            adv["equity"] = equity["equity"]
        return self._chart(hand, pspot, status="ready", message=f"Re-solving the {hand['street']} with the bet "
                           "size really used; meanwhile it's mapped to the nearest size", notes=notes,
                           progress=prog, advice=adv, refining=True, equity=equity)

    def _chart(self, hand, spot, status, message, notes=(), progress=None, advice=None, refining=False,
               equity=None, ranges=None):
        meta = (spot or {}).get("meta") or {}
        street = (hand or {}).get("street") or ""
        title = f"Postflop · {street}"
        pos = meta.get("pos")
        if not pos and hand and ranges is not None:        # equity only: the hand's own players
            pos = {s: hand["positions"][str(s)] for s in players_at(hand, street)}
        if pos and 0 in pos:
            vs = [p for s, p in pos.items() if s != 0]
            st = (hand.get("start") or {}).get(street) or {}
            pot = meta.get("pot", st.get("pot"))
            behind = meta.get("eff")
            if behind is None:
                stk = st.get("stacks") or {}
                vals = [stk.get(s, stk.get(str(s))) for s in pos]
                left = [v for v in vals if v is not None and v > 0.05]      # an all-in player has nothing behind
                behind = min(left) if left and all(v is not None for v in vals) else None
            way = f"{len(pos)}-way · " if len(pos) > 2 else ""
            title = (f"{street.title()} · {way}{pos[0]} vs {' and '.join(vs)}"
                     + (f" · {pot:g}bb pot" if pot else "") + (f", {behind:g}bb behind" if behind is not None else ""))
        src = meta or (ranges or {})
        pf = {"status": status, "message": message,
              "notes": list(dict.fromkeys(list(meta.get("notes") or []) + list(notes))),
              "line": src.get("line"), "ranges": src.get("source"), "progress": progress or {},
              "advice": advice, "refining": refining, "equity": equity}
        if meta.get("street", "flop") != "flop":
            pf["ranges"] = f"{meta.get('source')}, narrowed by each street's solve"
        if equity and status == "equity":
            if not equity.get("narrowed"):
                pf["notes"].append("equity is against their preflop ranges: the betting since isn't accounted "
                                   "for, so it's likely higher than your real equity")
            elif equity.get("stale"):
                pf["notes"].append(f"equity is against their ranges at the start of the {street}: this street's "
                                   "bets aren't accounted for, so it's likely higher than your real equity")
        if meta.get("kind") == "v2_flop_valuenet":
            method = "solver_v2 TurnValueNet · heads-up flop · unabstracted 1-street DCFR+"
        elif meta.get("kind") == "v2_exact_hu":
            method = "solver_v2 exact CFR+ · heads-up · unabstracted turn/river"
        elif meta.get("kind") == "v2":
            n_p = meta.get("n_players")
            way_txt = f"{n_p}-way" if n_p and n_p > 2 else "heads-up"
            bp_name = meta.get("blueprint")
            if meta.get("street") == "river":
                cont_txt = "exact river showdown"
            elif meta.get("has_blueprint"):
                bp_prof = " · Exploit" if meta.get("blueprint_profile") == "exploit" else ""
                cont_txt = f"blueprint ({bp_name}{bp_prof})" if bp_name else "blueprint continuations"
            else:
                cont_txt = "depth-limited search"
            method = f"solver_v2 · {way_txt} live search · {cont_txt}"
        elif meta:
            method = "GTOpen postflop solver · heads-up · each street solved from its start"
        else:
            method = "Postflop advice: heads-up GTOpen/solver_v2; 3-8 way live solver_v2"
        return {"actions": [], "freqs": None, "approx": False, "title": title, "method": method,
                "postflop": pf, "pending_solver": status == "solving"}

    # ------------------------------------------------------------ solver_v2 hybrid backend
    @staticmethod
    def _route_from_game(game, n_players=None, stack_bb=None):
        g = modes.normalize(game)
        mode = "mtt" if g["mode"] == "tournament" else "cash"
        n = int(n_players) if n_players else (8 if mode == "mtt" else 6)
        st = float(stack_bb) if (stack_bb is not None and float(stack_bb) > 0.5) else 100.0
        return {
            "mode": mode,
            "profile": g.get("profile", "gto"),
            "num_players": max(2, n),
            "stack_bb": st,
            "rake_pct": (float(g["rake_pct"]) / 100.0) if mode == "cash" else 0.0,
            "has_limp": False,
            "multiway_players": 2,
        }

    @staticmethod
    def _v2_route(hand, game, seats, pinned_start=None):
        g = modes.normalize(game)
        mode = "mtt" if g["mode"] == "tournament" else "cash"
        profile = g.get("profile", "gto")
        pos_map = hand.get("positions") or {}
        num_players = len(pos_map) if pos_map else len(seats)
        pre_st = (hand.get("start") or {}).get("preflop") or {}
        pre_stk = pre_st.get("stacks") or {}
        pre_vals = [float(pre_stk.get(s, pre_stk.get(str(s)))) for s in seats
                    if pre_stk.get(s, pre_stk.get(str(s))) is not None]
        if not pre_vals:
            st_cur = pinned_start if pinned_start is not None else ((hand.get("start") or {}).get(hand.get("street")) or {})
            stk_cur = st_cur.get("stacks") or {}
            pre_vals = [float(stk_cur.get(s, stk_cur.get(str(s)))) for s in seats
                        if stk_cur.get(s, stk_cur.get(str(s))) is not None]
        stack_bb = min((x for x in pre_vals if x > 0.05), default=100.0)
        rake_pct = (float(g["rake_pct"]) / 100.0) if mode == "cash" else 0.0
        has_limp = False
        raised_pre = False
        for a in hand.get("actions") or []:
            if a.get("street") != "preflop":
                continue
            act = a.get("action")
            if act in ("raise", "allin"):
                raised_pre = True
            elif act == "call" and not raised_pre:
                has_limp = True
                break
        return {
            "mode": mode,
            "profile": profile,
            "num_players": max(2, int(num_players)),
            "stack_bb": float(stack_bb),
            "rake_pct": rake_pct,
            "has_limp": has_limp,
            "multiway_players": max(2, len(seats)),
        }

    def _select_v2_blueprint(self, route):
        if self._v2_registry is not None:
            return self._v2_registry.select(**route)
        if self._v2_pinned_meta is not None:
            return self._v2_pinned_meta
        bp_path = self._v2_server.blueprint_path if self._v2_server is not None else self._v2_blueprint
        if bp_path:
            from . import solver_v2 as v2
            resolved = v2._resolve_asset(bp_path) or bp_path
            if os.path.isfile(resolved):
                self._v2_pinned_meta = v2.read_blueprint_header(resolved)
                return self._v2_pinned_meta
        return None

    @staticmethod
    def _v2_key(hand, street, req, bp_id=None):
        payload = {k: req.get(k) for k in ("board", "starting_pot_bb", "stacks_bb", "ranges",
                                           "actions", "rake_pct", "rake_cap_bb", "bubble_factors",
                                           "menu", "allow_oop_donk", "carry_only", "preflop_key",
                                           "hero_player", "hero_combo")}
        if bp_id is not None:
            payload["blueprint"] = bp_id
        body = json.dumps(payload, sort_keys=True)
        return (hand["id"], street, hashlib.sha1(body.encode()).hexdigest()[:16])

    @staticmethod
    def _next_to_act(hand, street, seats):
        """Return the seat index next to act on `street`, or None if betting on `street` is done."""
        allin = set(hand.get("allin") or [])
        folded = set()
        bets = {s: 0.0 for s in seats}
        high = 0.0
        acted = set()
        last = None
        for a in hand.get("actions") or []:
            if a.get("street") != street:
                continue
            s = a.get("seat")
            act = a.get("action")
            if s not in bets:
                continue
            if act == "fold":
                folded.add(s)
            else:
                acted.add(s)
                if act in ("bet", "raise", "call", "allin"):
                    to = float(a.get("to") or 0.0)
                    if to > bets[s]:
                        bets[s] = to
                    if to > high + 0.05:
                        high = to
                    if act == "allin":
                        allin.add(s)
            last = s
        active = [s for s in seats if s not in folded]
        live = [s for s in active if s not in allin]
        if len(active) <= 1:
            return None
        if len(live) <= 1 and all(bets[s] >= high - 0.05 for s in live):
            return None
        if all(s in acted and bets[s] >= high - 0.05 for s in live):
            return None
        start = (seats.index(last) + 1) % len(seats) if last in seats else 0
        for off in range(len(seats)):
            cand = seats[(start + off) % len(seats)]
            if cand in live and (cand not in acted or bets[cand] < high - 0.05):
                return cand
        return None

    def _advise_v2(self, hand, ranges, game, notes=None, multiway_fallback=False):
        """Solve any 2-8 way postflop spot (flop, turn, or river) via `solver_v2`, carrying exact
        combo ranges street-to-street from earlier completed streets."""
        from . import solver_v2 as v2

        street = hand["street"]
        base_notes = list(notes if notes is not None else (ranges.get("notes") or []))

        def cant_solve(reason, carry_cur=None):
            if multiway_fallback:
                return self._chart(hand, None, status="equity",
                                   equity=self._equity(hand, ranges, carry_cur),
                                   message=f"{reason}: your equity instead",
                                   notes=base_notes, ranges=ranges)
            return self._chart(hand, None, status="unsupported", message=reason,
                               notes=base_notes, ranges=ranges)

        carry = None
        for s in STREETS[:STREETS.index(street) + 1]:
            seats = mw.action_order(hand, players_at(hand, s))
            is_prior = (s != street)
            if is_prior:
                # Completed earlier street: instant carry-only lookup on cached tree (<2ms),
                # or bounded fast solve (<=1s) if the earlier street wasn't cached yet.
                street_ms = min(self._v2_time_ms, 1000)
            elif len(seats) == 2:
                street_ms = min(self._v2_time_ms, {"flop": 2200, "turn": 1800, "river": 1000}[s])
            else:
                street_ms = min(self._v2_time_ms, {"flop": 2200, "turn": 2200, "river": 1200}[s])

            # Pin starting pot/stacks once valid per (hand_id, street) so 0.01bb OCR median jitter
            # never invalidates `solver_v2`'s SearchCache mid-street.
            st_key = (hand["id"], s)
            with self._v2_cv:
                pinned = self._v2_street_start.get(st_key)
            if pinned is None:
                raw_st = (hand.get("start") or {}).get(s) or {}
                raw_pot = raw_st.get("pot")
                raw_stk = raw_st.get("stacks") or {}
                shoved_s = {
                    a.get("seat") for a in (hand.get("actions") or [])
                    if a.get("street") == s and a.get("action") == "allin"
                }
                prior_allin_s = set(hand.get("allin") or []) - shoved_s
                resolved_stk = {
                    seat: (0.0 if seat in prior_allin_s else raw_stk.get(seat, raw_stk.get(str(seat))))
                    for seat in seats
                }
                if raw_pot and all(v is not None for v in resolved_stk.values()):
                    pinned = {
                        "pot": round(float(raw_pot), 2),
                        "stacks": {seat: round(float(v), 2) for seat, v in resolved_stk.items()},
                    }
                    with self._v2_cv:
                        self._v2_street_start = {k: v for k, v in self._v2_street_start.items() if k[0] == hand["id"]}
                        self._v2_street_start[st_key] = pinned

            req, why = v2.build_search_request(
                hand, ranges, game, carry=carry, time_budget_ms=street_ms, street=s,
                carry_only=is_prior, pinned_start=pinned,
            )
            if req is None:
                return cant_solve(why or f"cannot build {s} request", carry)
            route = self._v2_route(hand, game, seats, pinned_start=pinned)
            bp_meta = self._select_v2_blueprint(route)
            bp_id = (
                bp_meta["path"] if bp_meta is not None
                else (self._v2_server.blueprint_path if self._v2_server is not None else None)
            )
            key = self._v2_key(hand, s, req, bp_id=bp_id)

            if is_prior:
                with self._v2_cv:
                    cached_carry = self._v2_carry.get(key)
                if cached_carry is not None:
                    carry = cached_carry
                    continue
                state, entry = self._request_v2(
                    key, req, meta=(hand["id"], s, len(req.get("actions") or []), len(seats)), route=route
                )
                if state == "pending":
                    nxt = STREETS[STREETS.index(s) + 1]
                    return self._chart(
                        hand, None, status="solving",
                        message=f"Solving the {s} ranges for the {nxt} (solver_v2)…",
                        equity=self._equity(hand, ranges, carry),
                        notes=base_notes, ranges=ranges,
                    )
                if entry.get("err"):
                    return cant_solve(entry["err"], carry)
                nxt_carry = v2.extract_carry(entry["res"], seats, notes=(carry or {}).get("notes"))
                if nxt_carry is None:
                    return cant_solve(f"could not extract {s} carry ranges", carry)
                with self._v2_cv:
                    self._v2_carry = {k: v for k, v in self._v2_carry.items() if k[0] == hand["id"]}
                    self._v2_carry[key] = nxt_carry
                carry = nxt_carry
                continue

            # Current street
            eq = self._equity(hand, ranges, carry)
            pos = {seat: hand["positions"][str(seat)] for seat in seats}
            st = pinned if pinned is not None else ((hand.get("start") or {}).get(street) or {})
            stk = st.get("stacks") or {}
            vals = [stk.get(seat, stk.get(str(seat))) for seat in seats]
            eff = min((x for x in vals if x is not None and x > 0.05), default=None)
            from . import icm
            _, icm_notes = icm.hand_bubble_factors(hand, game, seats, street=street)
            all_notes = list(base_notes) + list((carry or {}).get("notes") or []) + list(icm_notes)
            base_meta = {
                "kind": "v2",
                "n_players": len(seats),
                "pos": pos,
                "street": street,
                "pot": st.get("pot"),
                "eff": eff,
                "notes": all_notes,
                "line": ranges.get("line"),
                "source": ranges.get("source"),
                "profile": route["profile"],
            }
            # When actions have already occurred on this street and it is NOT Hero's turn, do not
            # enqueue a wasted solve for a villain's decision node (keep any root pre-warm intact!).
            cur_acts = req.get("actions") or []
            if cur_acts and not hand.get("hero_turn"):
                nxt_seat = self._next_to_act(hand, street, seats)
                if nxt_seat is not None and nxt_seat != 0:
                    return self._chart(hand, {"meta": base_meta}, status="waiting",
                                       message="Waiting for another player to act", equity=eq)
            state, entry = self._request_v2(
                key, req, meta=(hand["id"], s, len(cur_acts), len(seats)), route=route
            )
            if state == "pending":
                return self._chart(
                    hand, {"meta": base_meta}, status="solving",
                    message=f"Solving the {street} ({len(seats)}-way, solver_v2)…",
                    equity=eq, ranges=ranges,
                )
            if entry.get("err"):
                if multiway_fallback:
                    return cant_solve(entry["err"], carry)
                return self._chart(hand, {"meta": base_meta}, status="error",
                                   message=entry["err"], equity=eq, ranges=ranges)
            res = entry["res"]
            used_meta = entry.get("blueprint_meta") or bp_meta
            has_bp = bool(entry.get("has_blueprint"))
            has_tn = bool(entry.get("has_turn_net"))
            bp_name = entry.get("blueprint") or (os.path.basename(used_meta["path"]) if used_meta else None)
            bp_prof = used_meta.get("profile") if used_meta else None
            if route["profile"] == "exploit" and bp_prof != "exploit":
                exp_note = "Exploit profile: no exploit blueprint installed for this format yet — using GTO blueprint"
                if exp_note not in all_notes:
                    all_notes.append(exp_note)
            is_exact = res.get("exploit_pct") is not None
            is_turn_valuenet = (len(seats) == 2 and street == "flop" and is_exact and has_tn)
            base_meta["kind"] = (
                "v2_flop_valuenet" if is_turn_valuenet
                else ("v2_exact_hu" if is_exact else "v2")
            )
            base_meta["has_blueprint"] = has_bp
            base_meta["blueprint"] = bp_name
            base_meta["blueprint_profile"] = bp_prof
            prog = {
                "engine": "solver_v2",
                "exact_hu": is_exact and not is_turn_valuenet,
                "turn_valuenet": is_turn_valuenet,
                "n_players": len(seats),
                "street": street,
                "has_blueprint": has_bp,
                "blueprint": bp_name,
                "blueprint_profile": bp_prof,
                "blueprint_iters": used_meta.get("iterations") if used_meta else None,
                "blueprint_buckets": used_meta.get("buckets") if used_meta else None,
                "profile": route["profile"],
                "iteration": res.get("iterations"),
                "exploit_pct": res.get("exploit_pct"),
                "gpu": False,
                "secs": round(entry["secs"], 2),
            }
            spot_meta = {"meta": base_meta}
            if res.get("street_ended") or res.get("player") is None:
                return self._chart(hand, spot_meta, status="waiting",
                                   message=f"{street.title()} betting is over",
                                   progress=prog, equity=eq)
            if res.get("player") != seats.index(0):
                return self._chart(hand, spot_meta, status="waiting",
                                   message="Waiting for another player to act",
                                   progress=prog, equity=eq)
            adv_eq = None if (eq is None or eq.get("stale")) else eq.get("equity")
            adv = v2.format_hud_advice(res, hand, equity=adv_eq)
            if adv is None:
                return self._chart(hand, spot_meta, status="unsupported",
                                   message="your hand isn't in the solved range",
                                   progress=prog, equity=eq)
            return self._chart(hand, spot_meta, status="ready", message=None,
                               progress=prog, advice=adv, refining=False, equity=eq)

    def _request_v2(self, key, req, meta=None, route=None):
        """Return ('done', entry) if already solved, else enqueue on `_v2_worker` and return ('pending', None).
        Cooperatively cancels an obsolete in-flight solve (<30ms) unless it is a HU street-root
        pre-warm whose cached tree will immediately serve a check action."""
        should_cancel = False
        srv = None
        with self._v2_cv:
            hit = self._v2_results.get(key)
            if hit is not None:
                return "done", hit
            if self._v2_want is None or self._v2_want[0] != key:
                self._v2_want = (key, req, meta, route)
                if self._v2_running is not None and self._v2_running != key:
                    rm = self._v2_running_meta
                    acts = req.get("actions") or []
                    # Keep a HU root pre-warm running only if villain simply checked (on-tree cache hit).
                    keep_hu_check = (
                        rm is not None and meta is not None
                        and rm[0] == meta[0] and rm[1] == meta[1]
                        and rm[2] == 0 and rm[3] == 2 and meta[3] == 2
                        and not req.get("carry_only")
                        and len(acts) == 1 and acts[0].get("kind") == "check"
                    )
                    if not keep_hu_check:
                        should_cancel = True
                        srv = self._v2_running_srv or self._v2_server
                self._ensure_v2_thread()
                self._v2_cv.notify_all()
        if should_cancel and srv is not None and hasattr(srv, "cancel"):
            srv.cancel()
        return "pending", None

    def _ensure_v2_thread(self):
        if self._v2_thread is None or not self._v2_thread.is_alive():
            self._v2_thread = threading.Thread(target=self._v2_worker, daemon=True, name="postflop-solver-v2")
            self._v2_thread.start()

    def _get_v2_server(self, route=None):
        if self._v2_server is not None:
            self._v2_has_blueprint = bool(self._v2_server.blueprint_path)
            self._v2_has_turn_net = bool(self._v2_server.turn_net_path)
            if self._v2_pinned_meta is None and self._v2_server.blueprint_path and os.path.isfile(self._v2_server.blueprint_path):
                from . import solver_v2 as v2
                self._v2_pinned_meta = v2.read_blueprint_header(self._v2_server.blueprint_path)
            return self._v2_server, self._v2_pinned_meta
        if self._v2_registry is not None:
            r = route or self._v2_warm_route or {"mode": "cash", "profile": "gto", "num_players": 6, "stack_bb": 100.0}
            srv, meta = self._v2_registry.get_server(**r)
            self._v2_has_blueprint = bool(srv.blueprint_path)
            self._v2_has_turn_net = bool(srv.turn_net_path)
            return srv, meta
        from . import solver_v2 as v2
        bp, bkt = v2.find_best_blueprint(self._v2_blueprint, self._v2_buckets)
        tn = v2.find_best_turn_net(self._v2_turn_net)
        srv = v2.SolverV2Server(blueprint_path=bp, buckets_file=bkt, turn_net_path=tn)
        info = srv.start()
        self._v2_has_blueprint = bool(info.get("has_blueprint"))
        self._v2_has_turn_net = bool(info.get("has_turn_net"))
        self._v2_pinned_meta = v2.read_blueprint_header(bp) if bp else None
        self._v2_server = srv
        self._v2_owns_server = True
        self._register_close()
        return srv, self._v2_pinned_meta

    def _v2_worker(self):
        while True:
            warm_route = None
            with self._v2_cv:
                while (
                    (self._v2_want is None or self._v2_want[0] in self._v2_results)
                    and not self._v2_warm_pending
                ):
                    self._v2_cv.wait()
                if self._v2_want is not None and self._v2_want[0] not in self._v2_results:
                    key, req, meta, route = self._v2_want
                    self._v2_running = key
                    self._v2_running_meta = meta
                    self._v2_warm_pending = False
                else:
                    warm_route = self._v2_warm_route
                    self._v2_warm_pending = False
            if warm_route is not None:
                try:
                    self._get_v2_server(warm_route)
                except Exception:
                    pass
                continue
            t0 = time.time()
            srv = None
            used_meta = None
            try:
                srv, used_meta = self._get_v2_server(route)
                with self._v2_cv:
                    self._v2_running_srv = srv
                try:
                    res = srv.search(req)
                finally:
                    with self._v2_cv:
                        self._v2_running_srv = None
                if isinstance(res, dict) and res.get("cancelled"):
                    with self._v2_cv:
                        self._v2_running = None
                        self._v2_running_meta = None
                    continue
                entry = {
                    "res": res,
                    "err": None,
                    "secs": time.time() - t0,
                    "has_blueprint": bool(srv.blueprint_path),
                    "has_turn_net": bool(srv.turn_net_path),
                    "blueprint": os.path.basename(srv.blueprint_path) if srv.blueprint_path else None,
                    "blueprint_meta": used_meta,
                }
            except Exception as e:
                entry = {
                    "res": None,
                    "err": f"solver_v2: {type(e).__name__}: {e}",
                    "secs": time.time() - t0,
                    "has_blueprint": bool(srv.blueprint_path) if srv else False,
                    "has_turn_net": bool(srv.turn_net_path) if srv else False,
                    "blueprint": os.path.basename(srv.blueprint_path) if (srv and srv.blueprint_path) else None,
                    "blueprint_meta": used_meta,
                }
            with self._v2_cv:
                self._v2_results = {k: v for k, v in self._v2_results.items() if k[0] == key[0]}
                self._v2_results[key] = entry
                self._v2_running = None
                self._v2_running_meta = None
            with self._cv:
                self.version += 1

    def _cached_view(self, key, path):
        """A view already read for this solve (any read-through), never asking for one."""
        tkey = _tk(path)
        with self._cv:
            hits = [(k[1], v) for k, v in self._views.items() if k[0] == key and k[2] == tkey]
        if not hits:
            raise NeedView(path)
        return max(hits, key=lambda t: t[0])[1]

    def _get_view(self, key, path):
        tkey = _tk(path)
        with self._cv:
            v = self._views.get((key, self._view_tag, tkey))
            if v is not None:
                return v
            if tkey not in [_tk(p) for p in self._wanted_paths]:
                self._wanted_paths.append(path)
                self._cv.notify_all()
        raise NeedView(path)

    # ------------------------------------------------------------ worker side
    def _ensure_thread(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._worker, daemon=True, name="postflop-solver")
            self._thread.start()

    def api(self, path, body=None):
        if self._api is not None:
            return self._api(path, body)
        if self._server is None:
            from .gtopen import Server, find_gtopen_dir
            try:
                gdir = find_gtopen_dir(self.gtopen_dir)
            except SystemExit as e:
                raise RuntimeError(str(e))
            log = os.path.join(gdir, "saves", "postflop_server.log")
            os.makedirs(os.path.dirname(log), exist_ok=True)
            srv = Server(gdir, log, self.port)
            srv.__enter__()
            self._server = srv
            atexit.register(self.close)
        return self._server.api(path, body, timeout=120)

    def close(self):
        if self._server is not None:
            try:
                self._server.__exit__(None, None, None)
            finally:
                self._server = None
        if self._v2_server is not None and self._v2_owns_server:
            try:
                self._v2_server.close()
            finally:
                self._v2_server = None
        if self._v2_registry is not None and self._v2_owns_registry:
            try:
                self._v2_registry.close()
            finally:
                self._v2_registry = None

    def _set(self, **kw):
        with self._cv:
            for k, v in kw.items():
                setattr(self, k, v)
            self.version += 1

    def _superseded(self, key):
        with self._cv:
            return self._want is None or self._want[0] != key

    def _run_solve(self, key, target, max_iters, pausable=False):
        """One /api/solve to a target; False if a newer spot arrived meanwhile (solve stopped).
        pausable: the walk asking for a node pauses the solve to read it, then the solve continues
        (warm) -- the hero's advice never waits for the refinement."""
        body = {"max_iterations": max_iters, "target_exploit_pct": target, "check_every": 10}
        self.api("/api/solve", body)
        while True:
            st = self.api("/api/status")
            with self._cv:
                # GTOpen's status drops the GPU flag between runs: once seen this solve, keep it
                gpu = bool(st.get("gpu")) or st.get("engine") == "gpu" or bool(self._progress.get("gpu"))
                self._progress = {"iteration": st.get("iteration"), "exploit_pct": st.get("exploit_pct"),
                                  "gpu": gpu, "secs": round(time.time() - self._t0, 1)}
            if st.get("state") != "running":
                if st.get("error"):
                    raise RuntimeError(st["error"])
                return True
            if self._superseded(key):
                self.api("/api/stop", {})
                return False
            if pausable and self._missing_views(running=True):
                self.api("/api/stop", {})
                while self.api("/api/status").get("state") == "running":
                    time.sleep(0.05)
                self._fetch_views(key)
                self.api("/api/solve", body)
            time.sleep(0.15)

    def _fetch(self, key, tag, path):
        tkey = _tk(path)
        if (key, tag, tkey) in self._views:
            return False
        v = self.api("/api/node", {"path": path})
        with self._cv:
            self._views[(key, tag, tkey)] = v
        return True

    def _fetch_views(self, key, tag=None):
        """Read the wanted nodes into the cache under `tag` (default: the current one)."""
        with self._cv:
            paths = list(self._wanted_paths)
            tag = self._view_tag if tag is None else tag
        got = False
        for p in paths:
            if self._superseded(key):
                return
            got |= self._fetch(key, tag, p)
        if got:
            self._set()

    def _prefetch_one(self, key):
        with self._cv:
            if not self._prefetch:
                return
            path, tag = self._prefetch.popleft(), self._view_tag
        try:
            got = self._fetch(key, tag, path)
        except Exception:        # reading ahead is optional: a node the walk needs is read again
            return
        with self._cv:
            v = self._views.get((key, tag, _tk(path))) or {}
            if v.get("node_type") == "action" and v.get("street", 0) == self._job_si and len(path) < PREFETCH_DEPTH:
                self._prefetch.extend(path + [_step(i)] for i in range(len(v["actions"])))
        if got:
            self._set()

    def _worker(self):
        if self._warm and self._api is None:
            try:
                self.api("/api/version")
            except Exception:
                pass                     # reported when a flop needs it
        while True:
            with self._cv:
                while self._want is None or (self._want[0] == self._job and not self._missing_views()
                                             and not (self._prefetch and self._phase == "done")):
                    self._cv.wait()
                key, spot = self._want
            if key != self._job:
                self._solve_job(key, spot)
            else:
                try:
                    if self._phase in ("rough", "done"):
                        self._fetch_views(key)           # nodes the walk asked for come first
                    if self._phase == "done" and not self._missing_views():
                        self._prefetch_one(key)
                except Exception as e:  # keep the worker alive
                    self._set(_phase="error", _error=f"{type(e).__name__}: {e}")

    def _missing_views(self, running=False):
        if self._phase not in ("rough", "done") + (("refining",) if running else ()):
            return False
        return any((self._job, self._view_tag, _tk(p)) not in self._views
                   for p in self._wanted_paths)

    def _solve_job(self, key, spot):
        self._t0 = time.time()
        with self._cv:
            old = self._job
            self._job, self._error, self._progress = key, None, {}
            self._job_si = STREETS.index(spot["meta"]["street"])
            self._wanted_paths = [[]]           # the root: read as soon as the first solve lands
            # the previous solve's views stay: a re-solve with a new bet size shows its answer meanwhile
            self._views = {k: v for k, v in self._views.items() if k[0] in (key, old)}
            self._view_tag += 1
            self._prefetch.clear()
        try:
            self._set(_phase="building", _tree_note=None)
            req, small = spot["request"], spot.get("request_small")
            if small and req["effective_stack"] >= DEEP_SPR * req["starting_pot"]:
                self.api("/api/spot", small)        # deep: the full menu's tree would be too big anyway
                self._set(_tree_note=SMALL_NOTE)
            else:
                info = self.api("/api/spot", req)
                if (info or {}).get("vram_mb", 0) > BIG_TREE_MB and small:
                    self.api("/api/spot", small)
                    self._set(_tree_note=SMALL_NOTE)
            self._set(_phase="solving")
            if not self._run_solve(key, ROUGH_PCT, MAX_ITERS[0]):
                return
            self._set(_phase="rough", _view_tag=self._view_tag + 1)
            self._fetch_views(key)
            with self._cv:
                self._prefetch.clear()
            if self._superseded(key):
                return
            self._set(_phase="refining")
            if not self._run_solve(key, FINAL_PCT, MAX_ITERS[1], pausable=True):
                return
            # refined strategies: re-read the nodes, then switch over (the rough ones show meanwhile)
            with self._cv:
                self._prefetch.clear()
            self._fetch_views(key, self._view_tag + 1)
            with self._cv:
                self._prefetch.clear()
                self._prefetch.append([])           # then read the street's nodes ahead, from the root
            self._set(_phase="done", _view_tag=self._view_tag + 1)
            self._fetch_views(key)
        except Exception as e:
            self._set(_phase="error", _error=f"postflop solver: {type(e).__name__}: {e}")

