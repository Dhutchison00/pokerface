"""The confidence level shown next to a suggestion: python tests/test_confidence.py

rate() reads what a chart says about itself. These check each level on charts shaped like the ones
the HUD publishes, and on real ones from the chart code where no GTOpen or screenshots are needed.
"""
import inspect
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from preflop_hud import confidence, postflop, solved          # noqa: E402
from preflop_hud.confidence import rate                        # noqa: E402
from preflop_hud.solved import SolvedCharts, MULTIWAY_NOTE     # noqa: E402
from preflop_hud.strategy import Engine                        # noqa: E402

FREQS = [[1.0, 0.0]] * 169


def lv(c):
    return c and c["level"]


# ---------------------------------------------------------------- nothing to rate
assert rate(None) is None
assert rate({"actions": [], "freqs": None, "title": "No decision", "method": "-"}) is None
print("no suggestion, no rating OK")


# ---------------------------------------------------------------- postflop
def pf_chart(status="ready", pct=0.3, refining=False, notes=(), message=None, advice=True, equity=None,
             method="GTOpen postflop solver · heads-up · each street solved from its start"):
    adv = {"hand": "KsJs", "actions": [{"label": "Check", "kind": "check", "freq": 1.0}]} if advice else None
    return {"actions": [], "freqs": None, "title": "Flop · BTN vs BB", "method": method,
            "postflop": {"status": status, "message": message, "notes": list(notes), "advice": adv,
                         "refining": refining, "equity": equity,
                         "progress": {} if pct is None else {"iteration": 400, "exploit_pct": pct}}}


c = rate(pf_chart(pct=0.3))
assert lv(c) == "solved" and c["label"] == "Solved" and c["detail"] == "0.30% of the pot from equilibrium" and not c["reasons"], c
assert lv(rate(pf_chart(pct=0.5))) == "solved"                       # the bar itself counts
# while refining, the advice shown is the first, rougher answer and the percentage is the running
# solve's: not solved yet, however low the number
c = rate(pf_chart(pct=0.3, refining=True))
assert lv(c) == "caution" and c["detail"].startswith("refining") and "0.3% of the pot" in c["detail"], c
assert lv(rate(pf_chart(pct=1.8, refining=True))) == "caution"
c = rate(pf_chart(pct=0.9))                                           # stopped at the iteration cap, short of the bar
assert lv(c) == "caution" and c["detail"].startswith("0.9% of the pot") and "stopped short" in c["detail"], c
# a solve is only as good as its ranges: the HUD's own preflop solver behind it is a gap
hud_ranges = pf_chart(pct=0.3)
hud_ranges["postflop"]["ranges"] = "HUD solver 35bb preflop charts"
c = rate(hud_ranges)
assert lv(c) == "caution" and "HUD's own solver" in c["detail"], c
gt_ranges = pf_chart(pct=0.3)
gt_ranges["postflop"]["ranges"] = "GTOpen 60bb preflop charts, narrowed by each street's solve"
assert lv(rate(gt_ranges)) == "solved"
c = rate(pf_chart(pct=0.3, notes=["UTG limped: UTG's range is assumed to be the hands UTG would open-raise"]))
assert lv(c) == "caution" and c["detail"].startswith("UTG limped") and len(c["reasons"]) == 1, c
c = rate(pf_chart(pct=0.3, message="Re-solving the turn with the bet size really used; meanwhile it's mapped to the nearest size"))
assert lv(c) == "caution" and "mapped to the nearest size" in c["detail"], c
c = rate(pf_chart(pct=2.0, refining=True, notes=["deep pot: solved with a smaller bet menu"]))
assert lv(c) == "caution" and len(c["reasons"]) == 2, c            # every reason is kept
assert lv(rate(pf_chart(pct=None))) == "caution"                     # accuracy not reported: not called solved
c = rate(pf_chart(status="equity", advice=False, equity={"equity": 0.37, "players": 2},
                  message="3-way flop: no solver strategy here"))
assert lv(c) == "estimate" and c["label"] == "Estimate" and "equity only" in c["detail"], c
c = rate(pf_chart(status="solving", advice=False, message="Solving the flop…"))
assert lv(c) == "pending" and c["detail"] == "Solving the flop…", c
assert rate(pf_chart(status="waiting", advice=False, message="Waiting for another player to act")) is None
assert rate(pf_chart(status="unsupported", advice=False, message="you're out of this hand")) is None
print("postflop: solved within the bar, caution with any gap, estimate on equity only OK")


# ---------------------------------------------------------------- preflop, charts shaped like the HUD's
def pre(**kw):
    return dict({"title": "CO first in · 60bb", "actions": ["raise", "fold"], "freqs": FREQS, "approx": False}, **kw)


GT = "GTOpen solver · Tournament · chip EV · 8-handed, equal 60bb stacks, 1bb antes · limps · learned flop values"
c = rate(pre(solver=True, source="gtopen", method=GT, note=None), {"hand": "AKs"}, {"eff_bb": 58.0})
assert lv(c) == "solved" and c["detail"] == "GTOpen chart for this spot", c
c = rate(pre(solver=True, source="gtopen", method=GT, multiway=True, note=MULTIWAY_NOTE), None, {"hero_pos": "BTN"})
assert lv(c) == "caution" and c["detail"].startswith("Multiway pot"), c
# the big blind's multiway charts fold 0-1% of hands: an estimate, whatever else the chart says
c = rate(pre(solver=True, source="gtopen", method=GT, multiway=True, note=MULTIWAY_NOTE), None, {"hero_pos": "BB"})
assert lv(c) == "estimate" and "almost never folds" in c["detail"] and len(c["reasons"]) == 2, c
assert lv(rate(pre(solver=True, source="gtopen", method=GT), None, {"hero_pos": "BB"})) == "solved"   # heads-up BB: fine
# freqs as an array (not a list) is rated all the same
import numpy as np    # noqa: E402
assert lv(rate(pre(solver=True, source="gtopen", method=GT, freqs=np.array(FREQS)))) == "solved"
c = rate(pre(solver=True, source="gtopen", method=GT,
             note="Rare line: it includes a play the solver makes 1.5% of the time, so this chart is less settled "
                  "than usual. Solved for a 2.3bb bet; this one is 4bb"))
assert lv(c) == "caution" and len(c["reasons"]) == 2 and c["reasons"][1].startswith("Solved for a 2.3bb"), c
c = rate(pre(solver=True, source="gtopen", method=GT.replace("60bb", "100bb")), None, {"eff_bb": 200.0})
assert lv(c) == "caution" and "solved for 100bb stacks" in c["detail"] and "200bb" in c["detail"], c
assert lv(rate(pre(solver=True, source="gtopen", method=GT), None, {"eff_bb": 66.0})) == "solved"   # within the grid's spacing
c = rate(pre(solver=True, source="gtopen", method=GT), {"hand": "72o", "unreached": True})
assert lv(c) == "caution" and "rarely reaches" in c["detail"], c
assert lv(rate(pre(solver=True, source="gtopen", method=GT), {"hand": "AK", "suit_unsure": True})) == "caution"
c = rate(pre(solver=True, source="hud", method="Solver: live jam/fold equilibrium with the real stacks"))
assert lv(c) == "solved" and "real stacks" in c["detail"], c
c = rate(pre(solver=True, source="hud",
             method="Solver (CFR) · Tournament · chip EV · 4-handed, equal 35bb stacks · postflop modelled"),
         None, {"eff_bb": 35.6})
assert lv(c) == "caution" and c["detail"].startswith("modelled flops"), c
c = rate(pre(solver=True, source="hud", method="Solver (CFR) · … · postflop modelled",
             note="ICM: no solve for this spot at this stage, showing chip EV"))
assert lv(c) == "caution" and c["detail"].startswith("ICM") and len(c["reasons"]) == 2, c
c = rate(pre(approx=True, method="Approximate open-raise model"))
assert lv(c) == "estimate" and "approximate model" in c["detail"] and c["reasons"] == ["Approximate open-raise model"], c
c = rate(pre(approx=True, method="Raise model + Nash jam EV", pending_solver=True,
             note="Approximate model shown: solving 8-handed 21bb (first time only)…"))
assert lv(c) == "estimate" and c["detail"].startswith("solving this spot"), c
c = rate(pre(override=True, method="Override: co.json"))
assert lv(c) == "yours" and c["label"] == "Your ranges", c
print("preflop: GTOpen and jam/fold solved; the HUD's solver, multiway, rare and off-depth caution; the model an estimate OK")

# ---------------------------------------------------------------- the real chart code
# an 8-handed heads-up node from the shipped GTOpen charts, and the same with a far deeper stack
charts = SolvedCharts()
spot = {"type": "RFI", "eff_bb": 58.0, "n_players": 8, "hero_pos": "CO", "hero": {"bet": 0.0},
        "raises": [], "limpers": [], "dead": 1.0}
ch, msg = charts.chart(spot)
assert ch and ch["source"] == "gtopen", (ch, msg)
assert lv(rate(ch, None, spot)) == "solved", rate(ch, None, spot)
deep = dict(spot, eff_bb=180.0)
c = rate(charts.chart(deep)[0], None, deep)
assert lv(c) == "caution" and "solved for 100bb stacks" in c["detail"], c
# the approximate model's own charts
c = rate(Engine().solve(dict(spot, behind=[], pot=2.5, hero={"bet": 0.0, "total": 58.0}), use_solver=False))
assert lv(c) == "estimate", c
# rate() tells a few chart kinds apart by words in their method line: those words are still written
src = inspect.getsource(solved)
assert "live jam/fold equilibrium" in src and "equal {" in src and "postflop modelled" in src
assert "solver_v2" in inspect.getsource(postflop)
assert confidence.SOLVED_PCT >= postflop.FINAL_PCT   # a finished solve rates solved
# the server puts the rating in every state it publishes
from preflop_hud import server                                 # noqa: E402
app = server.App()
app._publish({"status": "live", "chart": ch, "hero": None, "spot": spot})
assert app.state["confidence"]["level"] == "solved", app.state["confidence"]
app._publish({"status": "settling"}, keep_chart=True)           # the chart is kept: so is its rating
assert app.state["confidence"]["level"] == "solved"
app._publish({"status": "live", "chart": {"actions": [], "freqs": None, "title": "No decision", "method": "-"}})
assert app.state["confidence"] is None
# a rating that fails must not stop the state going out (the capture loop's error path publishes too)
real_rate = confidence.rate
confidence.rate = lambda *a: 1 / 0
try:
    app._publish({"status": "live", "chart": ch, "hero": None, "spot": spot})
finally:
    confidence.rate = real_rate
assert app.state["status"] == "live" and app.state["confidence"] is None
print("real charts rate as expected, the server publishes the rating, and the method lines rate() reads are still written OK")
print("all tests passed")
