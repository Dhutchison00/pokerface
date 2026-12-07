"""GTOpen chart export/lookup: python tests/test_gtopen.py

No GTOpen needed: builds a synthetic export file and checks that the HUD prefers it, falls back
to its own solver for nodes the export lacks, and matches grid points the way the store intends.
"""
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TMP = tempfile.mkdtemp()
os.environ["HUD_GTOPEN_CHARTS"] = TMP

from preflop_hud import gtopen                              # noqa: E402
from preflop_hud.cards import HAND_INDEX, HAND_NAMES        # noqa: E402
from preflop_hud.solved import SolvedCharts                  # noqa: E402

# ---------------------------------------------------------------- class order
order = gtopen._gtopen_to_hud_order()
assert sorted(order) == list(range(169))
ranks = "23456789TJQKA"
assert HAND_NAMES[order[12 * 13 + 12]] == "AA"
assert HAND_NAMES[order[12 * 13 + 11]] == "AKs"     # row > col: suited
assert HAND_NAMES[order[11 * 13 + 12]] == "AKo"     # row < col: offsuit
assert HAND_NAMES[order[5 * 13 + 0]] == "72s" and HAND_NAMES[order[0 * 13 + 5]] == "72o"

# ---------------------------------------------------------------- lines
lines = gtopen.hud_lines(8, limp=False)
assert "RFI:UTG" in lines and "RFI:SB" not in lines and "BB_VS_LIMP" not in lines
assert not any(k.endswith(":SB") and k.startswith("VS_OPEN") for k in lines)   # no SB-opener lines
assert lines["VS_4BET:BB:CO"] == ([("CO", "raise"), ("BB", "raise"), ("CO", "jam")], "BB")
lines_l = gtopen.hud_lines(8, limp=True)
assert "RFI:SB" in lines_l and lines_l["SB_VS_ISO"] == ([("SB", "call"), ("BB", "raise")], "SB")
assert "RFI:BTN" in gtopen.hud_lines(2, limp=True) and "RFI:BTN" not in gtopen.hud_lines(2, limp=False)
cfg = gtopen.game_config(8, 60, 1.0, limp=True)
assert cfg["open_raises"] == [2.3] and cfg["open_raises_by_seat"][6] == [3.0] and cfg["ante"] == 0.125
assert cfg["raise_mults_oop"] == [4.0] and abs(cfg["limper_extra"] - 1.2) < 1e-9
assert gtopen.game_name(8, 60, 1.0, True) == "hud_v1_n8_s60_d1p00_limp"
print("mapping OK")


# ---------------------------------------------------------------- synthetic export
def write_export(n, stack, dead, limp, keys):
    arrays, spots = {}, {}
    for key, raise_hands in keys.items():
        strat = np.zeros((2, 169), np.float32)
        strat[0] = 1.0
        for h in raise_hands:
            strat[:, HAND_INDEX[h]] = [0.0, 1.0]
        safe = key.replace(":", "__")
        arrays[f"{safe}__strategy"] = strat
        arrays[f"{safe}__reach"] = np.ones(169, np.float32)
        spots[key] = {"actions": ["fold", "raise"], "low_reach": False}
    meta = {"source": "gtopen", "export_version": gtopen.EXPORT_VERSION, "n": n, "stack": stack, "dead": dead,
            "limp": limp, "iterations": 100, "gap_total": 0.01, "params": {}, "spots": spots}
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez_compressed(os.path.join(TMP, gtopen.game_name(n, stack, dead, limp) + ".npz"), **arrays)


write_export(8, 21, 1.0, False, {"RFI:CO": ["AA", "KK"]})
write_export(8, 21, 1.0, True, {"RFI:CO": ["AA"]})          # same grid point with limps: preferred
write_export(8, 21, 2.5, False, {"RFI:CO": ["72o"]})        # far-off antes: never chosen for 1.0

store = gtopen.GtopenStore(TMP)
assert store.get(8, 21, 1.0).meta["limp"] is True
assert store.get(8, 21, 0.75).meta["dead"] == 1.0           # 0.12/player x 7 rounds to 0.75: still matches
assert store.get(8, 21, 2.4).meta["dead"] == 2.5
assert store.get(8, 25, 1.0) is None and store.get(7, 21, 1.0) is None
print("store matching OK")

charts = SolvedCharts(gtopen_dir=TMP)
rfi = {"type": "RFI", "eff_bb": 20.5, "n_players": 8, "hero_pos": "CO", "hero": {"bet": 0.0},
       "raises": [], "limpers": [], "dead": 1.0}
ch, msg = charts.chart(rfi)
assert ch and ch["source"] == "gtopen", (ch, msg)
assert ch["actions"] == ["raise", "fold"]
# the limp export (AA only) wins over the no-limp one (AA, KK)
assert ch["freqs"][HAND_INDEX["AA"]] == [1.0, 0.0] and ch["freqs"][HAND_INDEX["KK"]] == [0.0, 1.0]
assert ch["ev"] is None and "ev_actions" not in ch and "GTOpen" in ch["method"] and "limps" in ch["method"]
btn = dict(rfi, hero_pos="BTN")                              # not in the export: the HUD's own solver
ch2, msg2 = charts.chart(btn)
assert ch2 is None or ch2["source"] == "hud", ch2
print("HUD prefers GTOpen, falls back for missing nodes OK:", ch["method"], "|", (ch2 or {}).get("method", msg2))

# ---------------------------------------------------------------- re-exporting a chart the HUD has loaded
# export() writes next to the chart and replaces it. Both stores above have this chart loaded, and on
# Windows a file that is still open can't be replaced.
path = os.path.join(TMP, gtopen.game_name(8, 21, 1.0, True) + ".npz")
assert store.get(8, 21, 1.0).spot("RFI:CO")["strategy"][1, HAND_INDEX["KK"]] == 0.0
with np.load(path) as z:
    arrays = {k: z[k] for k in z.files}
arrays["RFI__CO__strategy"] = arrays["RFI__CO__strategy"].copy()
arrays["RFI__CO__strategy"][:, HAND_INDEX["KK"]] = [0.0, 1.0]
tmp = path + ".tmp.npz"
np.savez_compressed(tmp, **arrays)
os.replace(tmp, path)
assert gtopen.GtopenChart(path).spot("RFI:CO")["strategy"][1, HAND_INDEX["KK"]] == 1.0
print("re-export over a loaded chart OK")

# ---------------------------------------------------------------- resuming a checkpointed solve
# A loaded save already has its iterations, and GTOpen reports the GPU only once the solve is set up:
# the first status of a resumed chunk shows neither progress nor the GPU, which isn't a CPU fallback.
import time    # noqa: E402
import types   # noqa: E402


class FakeServer:
    calls = []

    def __init__(self, *a, **k):
        self.running, self.polls, self.iteration = False, 0, 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def api(self, path, body=None, timeout=None):
        FakeServer.calls.append(path)
        if path == "/api/preflop/solve":
            self.running, self.polls = True, 0
        if path != "/api/preflop/status":
            return {}
        if not self.running:
            done = {"stop_reason": "target_reached", "gap_total": 0.01, "gaps": [0.01]} if self.iteration > 200 else {}
            return dict(done, state="idle", iteration=self.iteration)
        self.polls += 1
        if self.polls == 1:
            return {"state": "running", "iteration": 200}                 # still setting up
        if self.polls == 2:
            return {"state": "running", "iteration": 200, "gpu": True}    # on the GPU
        self.running, self.iteration = False, 300
        return {"state": "idle", "iteration": 300, "gpu": True, "gap_total": 0.01, "stop_reason": "target_reached"}


gdir = tempfile.mkdtemp()
os.makedirs(os.path.join(gdir, "saves", "preflop"))
open(os.path.join(gdir, "saves", "preflop", gtopen.game_name(8, 60, 1.0, True) + ".gtop"), "w").close()
real = gtopen.Server, gtopen.time
gtopen.Server = FakeServer
gtopen.time = types.SimpleNamespace(sleep=lambda s: None, time=time.time, strftime=time.strftime)
try:
    ok = gtopen.solve(8, 60, 1.0, True, gdir)
finally:
    gtopen.Server, gtopen.time = real
assert ok and "/api/preflop/stop" not in FakeServer.calls, FakeServer.calls
assert "/api/preflop/load" in FakeServer.calls and "/api/preflop/save" in FakeServer.calls
print("resumed solve waits for the GPU report OK")

# ---------------------------------------------------------------- lines: multiway nodes by the action so far
# A small three-seat tree served the way GTOpen serves one: each node view has the actor, the actions
# with how often each is taken, the line's probability and a strategy.
from preflop_hud import lines as L   # noqa: E402

END = None


def nd(actor, *acts):
    return {"actor": actor, "acts": acts}


TREE = nd("BTN",
          ("fold", .5, nd("SB", ("fold", .6, END),
                                ("call", .3, nd("BB", ("check", .7, END),
                                                      ("raise", .3, nd("SB", ("fold", .5, END), ("call", .5, END))))),
                                ("raise", .1, nd("BB", ("fold", .8, END), ("call", .2, END))))),
          ("call", .004, nd("SB", ("fold", .9, END), ("raise", .1, nd("BTN", ("fold", .5, END), ("call", .5, END))))),
          ("raise", .496, nd("SB",
                             ("fold", .8, nd("BB", ("fold", .7, END), ("call", .25, END),
                                                   ("raise", .05, nd("BTN", ("fold", .5, END), ("call", .5, END))))),
                             ("call", .15, nd("BB", ("fold", .6, END), ("call", .3, END),
                                                    ("raise", .1, nd("BTN", ("fold", .5, END),
                                                                            ("call", .5, nd("SB", ("fold", .5, END),
                                                                                                  ("call", .5, END))))))),
                             ("jam", .05, nd("BB", ("fold", .9, END), ("call", .1, END))))))


class FakeTree:
    """api("/api/preflop/node", {"path": [...]}) over TREE."""
    calls = 0

    def api(self, path, body=None, timeout=None):
        assert path == "/api/preflop/node"
        FakeTree.calls += 1
        node, prob, put = TREE, 1.0, {"BTN": 0.1, "SB": 0.6, "BB": 1.1}      # 0.1bb antes in what's put in
        for i in body["path"]:
            kind, freq, child = node["acts"][i]
            if kind in ("call", "raise", "jam"):
                put[node["actor"]] = {"call": max(put.values()), "raise": max(put.values()) * 2.5, "jam": 20.1}[kind]
            node, prob = child, prob * freq
        if node is END:
            return {"kind": "pot_share"}
        acts = node["acts"]
        # every class plays the node's frequencies, nudged per class so each node's strategy is its own
        rng = np.random.default_rng(len(body["path"]) * 97 + sum(body["path"]))
        s = np.array([[f] * 169 for _, f, _ in acts]) * rng.uniform(0.9, 1.1, (len(acts), 169))
        s /= s.sum(0)
        return {"kind": "action", "actor_pos": node["actor"], "branch_probability": prob,
                "actions": [{"kind": k, "freq": f, "to": 0.0, "label": k} for k, f, _ in acts],
                "strategy": s.ravel().tolist(), "reach": [1.0] * 169, "invested": list(put.values())}


recs = gtopen.export_lines(FakeTree(), min_prob=0.01, ante=0.1)
by_key = {r["key"]: r for r in recs}
assert set(by_key) == {"L:>BTN", "L:>SB", "L:SB.c>BB", "L:SB.c/BB.r>SB", "L:SB.r>BB", "L:BTN.r>SB", "L:BTN.r>BB",
                       "L:BTN.r/BB.r>BTN", "L:BTN.r/SB.c>BB", "L:BTN.r/SB.j>BB"}, sorted(by_key)
# the BTN's open-limp (0.4% of hands) and everything behind it is below the bar; so is the squeeze line
assert not any(k.startswith("L:BTN.c") for k in by_key) and "L:BTN.r/SB.c/BB.r>BTN" not in by_key
squeeze = gtopen.export_lines(FakeTree(), min_prob=0.001, ante=0.1)
sq = {r["key"]: r for r in squeeze}["L:BTN.r/SB.c/BB.r>BTN"]
assert abs(sq["prob"] - .496 * .15 * .1) < 1e-9 and abs(sq["rare"] - .1) < 1e-9
assert "L:BTN.r/SB.c/BB.r/BTN.c>SB" in {r["key"] for r in squeeze}
assert abs(by_key["L:BTN.r>SB"]["facing"] - 2.65) < 1e-9          # put in 1.1 x 2.5 = 2.75, less the 0.1 ante
assert by_key["L:>BTN"]["rare"] == 1.0 and by_key["L:BTN.r/SB.c>BB"]["rare"] == .15
assert by_key["L:SB.c>BB"]["actions"] == ["check", "raise"] and by_key["L:BTN.r/SB.j>BB"]["actions"] == ["fold", "call"]
# every key, walked again from the key alone, is the node it was exported from
order = gtopen._gtopen_to_hud_order()
for r in squeeze:
    line, actor = L.parse(r["key"])
    assert L.key(line, actor) == r["key"]
    v, why = gtopen._walk(FakeTree(), [(p, {"c": "call", "r": "raise", "j": "jam"}[k]) for p, k in line], actor)
    assert v is not None, (r["key"], why)
    names, strat, _ = gtopen._node_arrays(v, order)
    assert names == r["actions"] and np.allclose(strat, r["strategy"]), r["key"]
print(f"lines: {len(squeeze)} nodes exported from the fake tree, each key walks back to its node OK")

# ---------------------------------------------------------------- lines in a chart file, and the HUD's lookup
LDIR = tempfile.mkdtemp()


def write_line_export(n, stack, dead, line_recs, with_lines=True):
    arrays = {"RFI__UTG__strategy": np.ones((1, 169), np.float32), "RFI__UTG__reach": np.ones(169, np.float32)}
    meta = {"source": "gtopen", "export_version": gtopen.EXPORT_VERSION, "n": n, "stack": stack, "dead": dead,
            "limp": True, "iterations": 100, "gap_total": 0.01, "params": {},
            "spots": {"RFI:UTG": {"actions": ["fold"], "low_reach": False}}}
    if with_lines:
        arrays.update(gtopen.pack_lines(line_recs, 1e-5))
        meta["lines"] = {"count": len(line_recs), "min_prob": 1e-5}
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    path = os.path.join(LDIR, gtopen.game_name(n, stack, dead, True) + ".npz")
    np.savez_compressed(path, **arrays)
    return path


def line_rec(key, prob, rare, facing=2.3, call=("AKs", "QQ"), raise_=("AA", "KK")):
    s = np.zeros((3, 169))
    s[0] = 1.0
    for h in call:
        s[:, HAND_INDEX[h]] = [0, 1, 0]
    for h in raise_:
        s[:, HAND_INDEX[h]] = [0, 0, 1]
    return {"key": key, "actions": ["fold", "call", "raise"], "strategy": s, "reach": np.ones(169),
            "prob": prob, "rare": rare, "facing": facing}


p21 = write_line_export(8, 21, 1.0, [
    line_rec("L:UTG.r/HJ.c>BTN", 0.005, 0.05),
    line_rec("L:UTG.r/HJ.c/BTN.c>BB", 0.0002, 0.015),          # a 1.5% step: shown, with the caution
    line_rec("L:UTG.c/LJ.c>SB", 0.0001, 0.005),                # a 0.5% step: no chart
    line_rec("L:HJ.c>BTN", 0.01, 0.03, facing=1.0)])
write_line_export(8, 25, 1.0, [], with_lines=False)             # an export from before lines existed
assert gtopen.has_lines(p21) and not gtopen.has_lines(os.path.join(LDIR, gtopen.game_name(8, 25, 1.0, True) + ".npz"))
gc = gtopen.GtopenChart(p21)
assert gc.has_lines and gc.spot("RFI:UTG") is not None and gc.line("L:nope>BB") is None
got = gc.line("L:UTG.r/HJ.c>BTN")
assert got["actions"] == ["fold", "call", "raise"] and got["rare"] == 0.05 and got["prob"] == 0.005
assert got["strategy"][2, HAND_INDEX["AA"]] == 1.0 and got["strategy"][0, HAND_INDEX["72o"]] == 1.0

mw_charts = SolvedCharts(gtopen_dir=LDIR)


def seat(pos, bet, total=21.0, all_in=False):
    return {"pos": pos, "bet": bet, "total": total, "all_in": all_in}


def spot_for(hero_pos, raises=(), limpers=(), stack=21.0, typ="VS_OPEN"):
    raises = sorted(raises, key=lambda p: p["bet"])
    sp = {"type": typ, "n_players": 8, "hero_pos": hero_pos, "dead": 1.0, "eff_bb": stack,
          "hero": {"pos": hero_pos, "bet": {"SB": 0.5, "BB": 1.0}.get(hero_pos, 0.0),
                   "posted": {"SB": 0.5, "BB": 1.0}.get(hero_pos, 0.0), "total": stack},
          "raises": list(raises), "limpers": list(limpers)}
    if raises:
        sp["villain"] = raises[-1]
    return sp


# open plus a cold caller: read off the frame, found in the export
sq_spot = spot_for("BTN", raises=[seat("UTG", 2.3), seat("HJ", 2.3)])
assert L.from_frame(sq_spot) == [("UTG", "r"), ("HJ", "c")]
ch, msg = mw_charts.chart(sq_spot)
assert ch and ch["source"] == "gtopen" and ch["multiway"] is True and msg is None, (ch, msg)
assert ch["title"] == "BTN vs UTG raise, HJ call · 21bb" and "priced by equity" in ch["method"], ch["title"]
assert ch["note"].startswith("Multiway pot") and ch["actions"] == ["raise", "call", "fold"]
assert ch["freqs"][HAND_INDEX["AA"]] == [1.0, 0.0, 0.0] and ch["freqs"][HAND_INDEX["QQ"]] == [0.0, 1.0, 0.0]
# a bigger open than the solved one says so
big = spot_for("BTN", raises=[seat("UTG", 4.0), seat("HJ", 4.0)])
assert "Solved for a 2.3bb bet; this one is 4bb" in mw_charts.chart(big)[0]["note"]
# a rarer line is shown with a caution, a too-rare one not at all (the approximate model takes over)
ch, msg = mw_charts.chart(spot_for("BB", raises=[seat("UTG", 2.3), seat("HJ", 2.3), seat("BTN", 2.3)]))
assert ch and "Rare line" in ch["note"] and "1.5%" in ch["note"], (ch and ch["note"], msg)
ch, msg = mw_charts.chart(spot_for("SB", limpers=[seat("UTG", 1.0), seat("LJ", 1.0)], typ="LIMPED"))
assert ch is None and "UTG limp, LJ limp" in msg and "0.5%" in msg, msg
# one limper in front, not the SB: not multiway, and not one of the HUD's own nodes either
ch, msg = mw_charts.chart(spot_for("BTN", limpers=[seat("HJ", 1.0)], typ="LIMPED"))
assert ch and ch["multiway"] is False and ch["title"] == "BTN vs HJ limp · 21bb" and ch["note"] is None, (ch, msg)
# a line the export doesn't have, and a depth whose export has no lines: no chart, and the reason
ch, msg = mw_charts.chart(spot_for("BTN", raises=[seat("UTG", 2.3), seat("LJ", 2.3)]))
assert ch is None and "too rarely" in msg, msg
ch, msg = mw_charts.chart(spot_for("BTN", raises=[seat("UTG", 2.3, 25.0), seat("HJ", 2.3, 25.0)], stack=25.0))
assert ch is None and "no GTOpen export with multiway lines" in msg, msg
# the line the server resolved (spot["line"]) wins over reading the frame; None means it couldn't be told
back = dict(spot_for("BTN", raises=[seat("UTG", 2.3), seat("HJ", 2.3)]), line=None)
assert mw_charts.chart(back)[0] is None
# all-ins: the charts have them for the whole stack. A jam for about that (or more than the hero
# has) is that spot; a short stack's shove among bigger stacks isn't, and gets no chart
write_line_export(8, 21, 1.0, [line_rec("L:UTG.j/HJ.c>BB", 0.0003, 0.03, facing=21.0)])
jam_charts = SolvedCharts(gtopen_dir=LDIR)
full = spot_for("BB", raises=[seat("UTG", 20.0, all_in=True), seat("HJ", 20.0)], typ="VS_SHOVE")
assert L.from_frame(full) == [("UTG", "j"), ("HJ", "c")]
ch, msg = jam_charts.chart(full)
assert ch and ch["title"] == "BB vs UTG all-in, HJ call · 21bb" and "Solved for" not in ch["note"], (ch, msg)
deep = spot_for("BB", raises=[seat("UTG", 40.0, 40.0, all_in=True), seat("HJ", 40.0, 40.0)], typ="VS_SHOVE")
assert jam_charts.chart(deep)[0] is not None            # they cover the hero: still a 21bb all-in to call
short = spot_for("BB", raises=[seat("UTG", 6.0, 6.0, all_in=True), seat("HJ", 6.0)], typ="VS_SHOVE")
ch, msg = jam_charts.chart(short)
assert ch is None and "the all-in is 6bb" in msg and "whole 21bb stack" in msg, (ch, msg)
# back on the opener after a call and a squeeze (the tracker's line): the hero's own step reads "you"
write_line_export(8, 21, 1.0, [line_rec("L:UTG.r/BTN.c/BB.r>UTG", 0.0002, 0.04, facing=9.2)])
again = dict(spot_for("UTG", raises=[seat("BTN", 2.3), seat("BB", 9.2)], typ="VS_3BET"),
             line=[("UTG", "r"), ("BTN", "c"), ("BB", "r")])
again["hero"].update(bet=2.3)
ch, msg = SolvedCharts(gtopen_dir=LDIR).chart(again)
assert ch and ch["title"] == "UTG · you raise, BTN call, BB raise · 21bb", (ch and ch["title"], msg)
# the same lines as postflop ranges (postflop.build_ranges): a line key gets the line's node with
# how often it happens, and never falls back to the HUD's own solver, which has no such node
nc = SolvedCharts(gtopen_dir=LDIR)
d, src = nc.node(8, 21.0, 1.0, None, "L:UTG.r/BTN.c/BB.r>UTG")
assert d and d["prob"] == 0.0002 and d["rare"] == 0.04 and d["facing"] == 9.2 and "line by line" in src, (d, src)
assert d["actions"] == ["fold", "call", "raise"] and d["strategy"][1, HAND_INDEX["QQ"]] == 1.0
d, why = nc.node(8, 21.0, 1.0, None, "L:UTG.r/LJ.c>BTN")
assert d is None and "don't have this line" in why, why
d, why = nc.node(8, 25.0, 1.0, None, "L:UTG.r/HJ.c>BTN")
assert d is None and "no GTOpen export with lines of play for a 8-handed table at 25bb" in why, why
d, why = nc.node(6, 21.0, 1.0, None, "L:UTG.r/HJ.c>BTN")
assert d is None and "6-handed" in why, why
print("lines: charts from the export, the caution, the bar and the fallbacks OK")

# ---------------------------------------------------------------- batch --add-lines
# A stack exported before lines existed is skipped by a plain batch (it resumes a stopped run) and
# redone with add_lines: exported again when its save was kept, solved again when it wasn't.
bdir = tempfile.mkdtemp()
os.makedirs(os.path.join(bdir, "saves", "preflop"))
real_dir, real_solve, real_export = gtopen.OUT_DIR, gtopen.solve, gtopen.export
did = []
gtopen.OUT_DIR = LDIR                    # 21bb: with lines; 25bb: without; 30bb: not exported
gtopen.solve = lambda n, s, *a, **k: did.append(("solve", s)) or True
gtopen.export = lambda n, s, *a, **k: did.append(("export", s)) or os.path.join(LDIR, "x.npz")
try:
    gtopen.batch(8, [21, 25, 30], 1.0, True, bdir)
    assert did == [("solve", 30), ("export", 30)], did
    del did[:]
    gtopen.batch(8, [21, 25], 1.0, True, bdir, add_lines=True)
    assert did == [("solve", 25), ("export", 25)], did              # 21bb has lines already
    del did[:]
    for ext in (".gtop", ".result.json"):                            # the 25bb save was kept, and is finished
        open(os.path.join(bdir, "saves", "preflop", gtopen.game_name(8, 25, 1.0, True) + ext), "w").close()
    gtopen.batch(8, [25], 1.0, True, bdir, add_lines=True, keep_saves=True)
    assert did == [("export", 25)], did
finally:
    gtopen.OUT_DIR, gtopen.solve, gtopen.export = real_dir, real_solve, real_export
print("batch --add-lines redoes only the exports without lines OK")
print("all tests passed")
