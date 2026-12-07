"""Preflop lines: the action so far, as a key into the GTOpen charts.

A line is the non-fold actions in the order they happened, [(position, kind), ...], with kind
"c" (call, limp or complete), "r" (raise) or "j" (all-in raise). Everyone who has had a turn and
isn't in the line folded, so a line plus the seat to act names exactly one node of the preflop tree:

    L:>CO                 folded to the CO
    L:UTG.r/HJ.c>BTN      UTG raised, HJ called, the BTN to act
    L:UTG.r/BTN.r>UTG     UTG raised, the BTN 3-bet, back on UTG

The HUD reads a line two ways. While the hero hasn't put chips in voluntarily, one frame is enough:
everyone in front has acted exactly once, in seat order, and their bets say what they did. Once the
action has come round again the order can't be read off one frame (limp-call and cold call look the
same), so the hand tracker's record is used, and only while it agrees with what is on screen.
"""
from __future__ import annotations

EPS = 0.05
KIND_TEXT = {"c": "call", "r": "raise", "j": "all-in"}
# GTOpen's action kinds, and the HUD tracker's action names
GTOPEN_KIND = {"call": "c", "raise": "r", "jam": "j"}
HUD_ACTION = {"c": "call", "r": "raise", "j": "allin"}


def key(line, actor):
    return "L:" + "/".join(f"{p}.{k}" for p, k in line) + ">" + actor


def parse(k):
    """key -> (line, actor)."""
    body, actor = k[2:].split(">")
    return [tuple(step.split(".")) for step in body.split("/") if step], actor


def describe(line, hero=None):
    """"UTG raise, HJ call"; a call with no raise in front is a limp; the hero's own steps read "you"."""
    out, raised = [], False
    for p, k in line:
        out.append(f"{'you' if p == hero else p} {'limp' if k == 'c' and not raised else KIND_TEXT[k]}")
        raised = raised or k in "rj"
    return ", ".join(out)


def aggressor(line):
    """Position of the last raiser, or None in an unraised pot."""
    return next((p for p, k in reversed(line) if k in "rj"), None)


def opponents(line, hero_pos):
    return list(dict.fromkeys(p for p, _ in line if p != hero_pos))


def from_frame(spot):
    """The line from one frame, valid while the hero hasn't acted voluntarily (see the module text).
    Uses the spot's players with chips in; None when it can't be read that way."""
    from .spot import POSITION_NAMES
    hero = spot.get("hero") or {}
    names = POSITION_NAMES.get(spot.get("n_players"))
    hp = spot.get("hero_pos")
    if not names or hp not in names or spot.get("type") in (None, "POSTFLOP", "UNKNOWN"):
        return None
    if hero.get("bet", 0.0) > hero.get("posted", 0.0) + EPS:
        return None                               # the hero is in already: second time round
    seen = list(spot.get("raises") or []) + list(spot.get("limpers") or [])
    if any(p.get("pos") not in names or names.index(p["pos"]) > names.index(hp) for p in seen):
        return None                               # chips in behind a hero who hasn't acted: a misread
    line, level = [], 1.0
    for p in sorted(seen, key=lambda p: names.index(p["pos"])):
        bet = p.get("bet") or 0.0
        if bet > level + EPS:
            line.append((p["pos"], "j" if p.get("all_in") else "r"))
            level = bet
        elif abs(bet - level) <= EPS or p.get("all_in"):
            line.append((p["pos"], "c"))          # a call, or an all-in for less
        else:
            return None                           # less than the bet and not all-in: can't be first-round
    return line


def from_hand(hand):
    """The line from the tracker's record of the hand; None when it didn't see the preflop action
    from the start."""
    if not hand or hand.get("finished"):
        return None
    if any(n.startswith("joined") for n in hand.get("notes") or []):
        return None
    line, level = [], 1.0
    for a in hand.get("actions") or []:
        if a.get("street") != "preflop":
            continue
        act, to = a.get("action"), a.get("to")
        if act in ("fold", "check"):
            continue
        if act == "call":
            kind = "c"
        elif act == "raise":
            kind = "r"
        elif act == "allin":
            kind = "j" if to is None or to > level + EPS else "c"
        else:
            return None
        if kind != "c" and to is not None:
            level = max(level, to)
        line.append((a.get("pos"), kind))
    return line


def _still_in(line, folded):
    return {p for p, _ in line} - set(folded)


def resolve(spot, hand=None):
    """The line to look the hero's chart up with, or None when it can't be told.

    First time round: read off the frame. After that: the tracker's line, if the players it has
    with chips in are the ones the frame shows and its last raiser made the bet the hero faces."""
    line = from_frame(spot)
    if line is not None:
        return line
    hp = spot.get("hero_pos")
    hero = spot.get("hero") or {}
    if spot.get("type") in (None, "POSTFLOP", "UNKNOWN", "WAITING") or not hp:
        return None
    tracked = from_hand(hand)
    if not tracked:
        return None
    folded = {a.get("pos") for a in hand.get("actions") or []
              if a.get("street") == "preflop" and a.get("action") == "fold"}
    on_screen = {p["pos"] for p in list(spot.get("raises") or []) + list(spot.get("limpers") or [])}
    if hero.get("bet", 0.0) > hero.get("posted", 0.0) + EPS:
        on_screen.add(hp)
    if _still_in(tracked, folded) != on_screen:
        return None
    # the bet the hero faces was made by the tracker's last raiser
    top = max((p.get("bet") or 0.0 for p in spot.get("raises") or []), default=0.0)
    made = {p["pos"]: p.get("bet") or 0.0 for p in spot.get("raises") or []}
    agg = aggressor(tracked)
    if agg is None or abs(made.get(agg, -1.0) - top) > EPS:
        return None
    return tracked
