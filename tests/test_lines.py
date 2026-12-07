"""The action so far as a chart key: python tests/test_lines.py

Lines are read off one frame while the hero hasn't acted, and from the hand tracker after that
(preflop_hud/lines.py). No screenshots or GTOpen needed.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from preflop_hud import lines as L   # noqa: E402

# ---------------------------------------------------------------- keys
line = [("UTG", "r"), ("HJ", "c")]
assert L.key(line, "BTN") == "L:UTG.r/HJ.c>BTN" and L.key([], "CO") == "L:>CO"
assert L.parse("L:UTG.r/HJ.c>BTN") == (line, "BTN") and L.parse("L:>CO") == ([], "CO")
assert L.describe(line) == "UTG raise, HJ call"
assert L.describe([("UTG", "c"), ("LJ", "c"), ("BTN", "r"), ("UTG", "c")]) == "UTG limp, LJ limp, BTN raise, UTG call"
assert L.describe([("CO", "j"), ("BTN", "c")]) == "CO all-in, BTN call"
assert L.aggressor(line) == "UTG" and L.aggressor([("UTG", "c")]) is None
assert L.opponents([("UTG", "r"), ("BTN", "r"), ("UTG", "c")], "BTN") == ["UTG"]
print("keys OK")


# ---------------------------------------------------------------- one frame, first time round
def seat(pos, bet, all_in=False, total=60.0):
    return {"pos": pos, "bet": bet, "all_in": all_in, "total": total}


def spot(hero_pos, raises=(), limpers=(), hero_bet=None, typ="VS_OPEN"):
    posted = {"SB": 0.5, "BB": 1.0}.get(hero_pos, 0.0)
    return {"type": typ, "n_players": 8, "hero_pos": hero_pos,
            "hero": {"pos": hero_pos, "bet": posted if hero_bet is None else hero_bet, "posted": posted, "total": 60.0},
            "raises": sorted(raises, key=lambda p: p["bet"]), "limpers": list(limpers)}


assert L.from_frame(spot("CO", typ="RFI")) == []
assert L.from_frame(spot("BTN", [seat("UTG", 2.3), seat("HJ", 2.3)])) == [("UTG", "r"), ("HJ", "c")]
# the frame lists the later seat last when two bets are equal: the line still has the opener raising
assert L.from_frame(spot("BB", [seat("CO", 2.3), seat("BTN", 2.3), seat("SB", 2.3)])) == \
    [("CO", "r"), ("BTN", "c"), ("SB", "c")]
assert L.from_frame(spot("BTN", [seat("UTG", 2.3), seat("HJ", 7.0)])) == [("UTG", "r"), ("HJ", "r")]
assert L.from_frame(spot("BB", [seat("CO", 3.5)], [seat("UTG", 1.0), seat("SB", 1.0)])) is None   # SB limped after a raise?
assert L.from_frame(spot("BB", [seat("CO", 3.5)], [seat("UTG", 1.0)])) == [("UTG", "c"), ("CO", "r")]
assert L.from_frame(spot("SB", limpers=[seat("UTG", 1.0), seat("LJ", 1.0)], typ="LIMPED")) == [("UTG", "c"), ("LJ", "c")]
assert L.from_frame(spot("BB", limpers=[seat("SB", 1.0)], typ="LIMPED")) == [("SB", "c")]
# all-in: a raise all-in is a jam, an all-in for less than the bet is a call
assert L.from_frame(spot("BB", [seat("CO", 14.0, all_in=True)], typ="VS_SHOVE")) == [("CO", "j")]
assert L.from_frame(spot("BB", [seat("UTG", 2.3), seat("BTN", 1.8, all_in=True)])) == [("UTG", "r"), ("BTN", "c")]
# the hero is in already (second time round), chips in behind the hero, or no decision: not from a frame
assert L.from_frame(spot("UTG", [seat("BTN", 7.0)], hero_bet=2.3, typ="VS_3BET")) is None
assert L.from_frame(spot("UTG", [seat("BTN", 2.3)])) is None
assert L.from_frame(dict(spot("BTN", [seat("UTG", 2.3)]), type="POSTFLOP")) is None
assert L.from_frame({"type": "UNKNOWN"}) is None
print("lines from a frame OK")


# ---------------------------------------------------------------- the tracker's record
def act(pos, action, to=None, seat_=1, street="preflop"):
    return {"street": street, "seat": seat_, "pos": pos, "action": action, "to": to, "inferred": False}


def hand(actions, notes=()):
    return {"id": 1, "actions": actions, "notes": list(notes)}


h = hand([act("UTG", "raise", 2.3), act("UTG1", "fold"), act("BTN", "raise", 7.0), act("SB", "fold"),
          act("BB", "call", 7.0)])
assert L.from_hand(h) == [("UTG", "r"), ("BTN", "r"), ("BB", "c")]
assert L.from_hand(hand([act("UTG", "call", 1.0), act("CO", "allin", 12.0), act("BTN", "allin", 9.0)])) == \
    [("UTG", "c"), ("CO", "j"), ("BTN", "c")]                     # BTN all-in for less: a call
assert L.from_hand(hand([act("SB", "call", 1.0), act("BB", "check")])) == [("SB", "c")]
assert L.from_hand(hand([act("UTG", "raise", 2.3)], ["joined after the first raise: earlier preflop actions are missing"])) is None
assert L.from_hand(dict(h, finished=True)) is None and L.from_hand(None) is None
# postflop actions aren't part of it
assert L.from_hand(hand([act("UTG", "raise", 2.3), act("BB", "call", 2.3), act("BB", "check", street="flop")])) == \
    [("UTG", "r"), ("BB", "c")]
print("lines from the tracker OK")

# ---------------------------------------------------------------- which one the HUD uses
# first time round the frame decides, whatever the tracker has
first = spot("BTN", [seat("UTG", 2.3), seat("HJ", 2.3)])
assert L.resolve(first, hand([act("UTG", "raise", 2.3)])) == [("UTG", "r"), ("HJ", "c")]
assert L.resolve(first) == [("UTG", "r"), ("HJ", "c")]
# the hero opened UTG, the BTN 3-bet and the BB called: only the tracker knows the order
again = spot("UTG", [seat("BTN", 7.0), seat("BB", 7.0)], hero_bet=2.3, typ="VS_3BET")
tracked = hand([act("UTG", "raise", 2.3, seat_=0), act("HJ", "fold"), act("BTN", "raise", 7.0), act("SB", "fold"),
                act("BB", "call", 7.0)])
assert L.resolve(again, tracked) == [("UTG", "r"), ("BTN", "r"), ("BB", "c")]
assert L.resolve(again) is None and L.resolve(again, dict(tracked, finished=True)) is None
# the tracker missed the BB's call (the frame shows BB chips it doesn't know about): not trusted
missed = hand(tracked["actions"][:-1])
assert L.resolve(again, missed) is None
# a player the tracker has in the line folded since: the frame no longer lists them, and that agrees
folded = hand(tracked["actions"] + [act("UTG", "call", 7.0, seat_=0), act("BTN", "fold")])
assert L.resolve(spot("UTG", [seat("BB", 7.0)], hero_bet=7.0, typ="VS_3BET"), folded) is None   # nobody raised the hero
# the hero opened and was only called: no bet to answer, so no line
called = hand([act("UTG", "raise", 2.3, seat_=0), act("BTN", "call", 2.3)])
assert L.resolve(spot("UTG", [seat("BTN", 2.3)], hero_bet=2.3, typ="VS_3BET"), called) is None
assert L.resolve({"type": "POSTFLOP", "hero_pos": "BTN"}, tracked) is None
print("frame first, tracker after, and only when they agree OK")
print("all tests passed")
