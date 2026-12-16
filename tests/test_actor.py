"""Unit and screenshot tests for live-turn action control detection, GTO sampling,
slider sizing, and Auto-Act execution:
    python tests/test_actor.py
"""
import os
import random
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from preflop_hud import actor, server  # noqa: E402
from preflop_hud.reader import read_bet_box_bb, read_table  # noqa: E402
from preflop_hud.tracker import hero_turn  # noqa: E402


# ------------------------------------------------------------ 1. preflop sizing
cash = {"mode": "cash", "icm_stage": None, "rake_pct": 5.0, "rake_cap": 3.0}
tour = {"mode": "tournament", "icm_stage": None, "rake_pct": 0.0, "rake_cap": 0.0}
assert actor.preflop_raise_size_bb({"type": "RFI", "hero_pos": "CO", "eff_bb": 100, "n_players": 8}, cash) == 2.5
assert actor.preflop_raise_size_bb({"type": "RFI", "hero_pos": "CO", "eff_bb": 15, "n_players": 8}, tour) == 2.0
assert actor.preflop_raise_size_bb({"type": "RFI", "hero_pos": "SB", "eff_bb": 40, "n_players": 8}, tour) == 3.0
assert actor.preflop_raise_size_bb({"type": "LIMPED", "hero_pos": "BB", "limpers": [{"pos": "SB"}]}, cash) == 3.5
assert actor.preflop_raise_size_bb({"type": "LIMPED", "hero_pos": "BB", "limpers": [{}, {}, {}]}, cash) == 5.5
assert actor.preflop_raise_size_bb(
    {"type": "VS_OPEN", "hero_pos": "BTN", "villain": {"bet": 2.5}, "raises": [{"bet": 2.5}]}, cash) == 7.5
assert actor.preflop_raise_size_bb(
    {"type": "VS_OPEN", "hero_pos": "BB", "villain": {"bet": 2.5}, "raises": [{"bet": 2.5}]}, cash) == 10.0
print("preflop sizing OK")


# ------------------------------------------------------------ 2. GTO mixed sampling (preflop & postflop)
rng = random.Random(42)
spot_pre = {"type": "RFI", "hero_pos": "CO", "eff_bb": 40, "n_players": 8, "hero_total": 40.0}
chart_pre = {"freqs": [[0.7, 0.3]], "actions": ["raise", "fold"]}
hero_pre = {"hand": "KTs", "freqs": {"raise": 0.7, "fold": 0.3}}
counts = {"raise": 0, "fold": 0}
for _ in range(2000):
    d = actor.choose_action(spot_pre, chart_pre, hero_pre, cash, rng=rng)
    counts[d["action"]] += 1
    if d["action"] == "raise":
        assert d["target_bb"] == 2.5
assert 0.65 < counts["raise"] / 2000 < 0.75, counts

# Short-stack raise that commits >= 90% of stack upgrades to all-in
short_spot = {"type": "VS_OPEN", "hero_pos": "BB", "eff_bb": 9.0, "hero_total": 9.0,
              "villain": {"bet": 2.5}, "raises": [{"bet": 2.5}]}
d_short = actor.choose_action(short_spot, chart_pre, {"freqs": {"raise": 1.0}}, cash, rng=rng)
assert d_short["action"] == "allin" and d_short["target_bb"] is None, d_short

# Pending preflop solver waits until timeout, then falls back
w_pre = actor.choose_action(spot_pre, dict(chart_pre, pending_solver=True), hero_pre, cash, wait_elapsed=0.5)
assert w_pre and w_pre.get("wait")
ok_pre = actor.choose_action(spot_pre, dict(chart_pre, pending_solver=True), hero_pre, cash, wait_elapsed=4.0, rng=rng)
assert ok_pre and not ok_pre.get("wait")

# Postflop: waits while solving/refining (<3s), samples proportionally when ready, parses BB & all-in
spot_pf = {"type": "POSTFLOP", "street": "flop", "hero_total": 25.0}
assert actor.choose_action(spot_pf, {"postflop": {"status": "solving"}}, None, cash).get("wait")
assert actor.choose_action(spot_pf, {"postflop": {"status": "unsupported"}}, None, cash) is None
pf_ready = {
    "postflop": {
        "status": "ready", "refining": False,
        "advice": {"hand": "AsKd", "actions": [
            {"label": "Check", "kind": "check", "freq": 0.2},
            {"label": "Bet 3.6 (50%)", "kind": "bet", "freq": 0.5},
            {"label": "All-in 25", "kind": "bet", "freq": 0.3},
        ]},
    }
}
pf_counts = {"check": 0, "bet": 0, "allin": 0}
for _ in range(2000):
    d = actor.choose_action(spot_pf, pf_ready, None, cash, rng=rng)
    pf_counts[d["action"]] += 1
    if d["action"] == "bet":
        assert d["target_bb"] == 3.5  # 3.6 rounded to nearest 0.5 BB
assert 0.45 < pf_counts["bet"] / 2000 < 0.55 and 0.25 < pf_counts["allin"] / 2000 < 0.35, pf_counts
print("GTO mixed sampling (preflop & postflop) OK")


# ------------------------------------------------------------ 3. click planning & execution
controls = {
    "buttons": {
        "fold": {"kind": "fold", "center": [900.0, 930.0], "box": [800, 900, 1000, 960]},
        "check": {"kind": "check", "center": [1120.0, 930.0], "box": [1020, 900, 1220, 960]},
        "raise": {"kind": "raise", "center": [1340.0, 930.0], "box": [1240, 900, 1440, 960], "amount": 2.0},
    },
    "slider": {
        "minus": [1050.0, 860.0], "plus": [1290.0, 860.0], "allin": [1400.0, 805.0],
        "bet_box": [1340, 835, 1440, 885], "current_bb": 2.0, "step_bb": 0.5,
    },
}
# Never fold when free Check exists
p_fold = actor.plan_clicks({"action": "fold"}, controls)
assert p_fold["ok"] and p_fold["action"] == "check" and p_fold["steps"][0]["xy"] == [1120.0, 930.0]
# Raise from 2.0 -> 3.5 BB = 3 clicks of '+' + 1 click of Raise
p_raise = actor.plan_clicks({"action": "raise", "target_bb": 3.5}, controls)
assert p_raise["ok"] and [s["target"] for s in p_raise["steps"]] == [
    "slider_plus", "slider_plus", "slider_plus", "raise"
]
# Lower from 2.0 -> 1.5 BB = 1 click of '-' + 1 click of Raise
p_down = actor.plan_clicks({"action": "raise", "target_bb": 1.5}, controls)
assert p_down["ok"] and [s["target"] for s in p_down["steps"]] == ["slider_minus", "raise"]
# All-in uses ALL-IN preset then Raise confirm
p_jam = actor.plan_clicks({"action": "allin"}, controls)
assert p_jam["ok"] and [s["target"] for s in p_jam["steps"]] == ["preset_allin", "raise"]

# Execute with negative multi-monitor region offset and verify physical coordinates
clicks = []
region = {"left": -1920, "top": 100, "width": 1500, "height": 1000}
res = actor.execute_decision(
    {"action": "raise", "target_bb": 3.0, "summary": "Raise 3 BB"},
    controls, region,
    click_fn=lambda x, y: clicks.append((x, y)),
    step_delay=0.0, confirm_delay=0.0,
)
assert res["ok"] and clicks == [(-630, 960), (-630, 960), (-580, 1030)], (res, clicks)

# Abort mid-sequence when should_continue turns False (must NOT click confirm)
clicks.clear()
flag = [True]
def _click_then_stop(x, y):
    clicks.append((x, y))
    flag[0] = False
res_abort = actor.execute_decision(
    {"action": "allin", "summary": "All-in"},
    controls, region,
    click_fn=_click_then_stop,
    should_continue=lambda: flag[0],
    step_delay=0.0, confirm_delay=0.0,
)
assert not res_abort["ok"] and res_abort["aborted"] and len(clicks) == 1, (res_abort, clicks)
print("click planning, multi-monitor coordinates & abort guard OK")


# ------------------------------------------------------------ 4. real UI screenshots (tournament & cash)
ui_dir = os.path.join(ROOT, "samples", "ui")
paths = {k: os.path.join(ui_dir, f) for k, f in (
    ("t_act", "tournament_act.png"), ("t_pre", "tournament_pre_hero_act.png"),
    ("c_act", "cash_act.png"), ("c_pre", "cash_before_hero_act.png"),
)}
if all(os.path.exists(p) for p in paths.values()):
    imgs = {k: cv2.imread(p) for k, p in paths.items()}

    # Pre-action screenshots: MUST NOT detect live blue buttons, hero_turn MUST be False
    for k in ("t_pre", "c_pre"):
        st = read_table(imgs[k])
        assert st.action_controls is None and not hero_turn(st), (k, st.action_controls, hero_turn(st))

    # Live hero-turn screenshots: MUST detect blue buttons, slider -/+/ALL-IN, and bet_box == 2.0 BB
    st_ta = read_table(imgs["t_act"])
    assert hero_turn(st_ta) and st_ta.action_controls is not None
    assert set(st_ta.action_controls["buttons"]) == {"fold", "call", "raise"}
    assert st_ta.to_call_hint == 1.0
    assert st_ta.action_controls["slider"]["current_bb"] == 2.0
    assert read_bet_box_bb(imgs["t_act"], st_ta.action_controls["slider"]["bet_box"], st_ta.bb, st_ta.unit) == 2.0

    # Pulsing blue window-edge glow along the right border (both 2px gap and touching) must NOT merge
    # with the Raise/All-In button, and dropping "Raise" from full-frame OCR must recover via crop fallback.
    from preflop_hud.reader import find_action_controls  # noqa: E402
    ta_glow = imgs["t_act"].copy()
    cv2.rectangle(ta_glow, (ta_glow.shape[1] - 5, 650), (ta_glow.shape[1] - 1, ta_glow.shape[0] - 1),
                  (235, 130, 20), -1)  # bright blue vertical border glow right next to Raise button
    no_raise_texts = [dict(t, used=None) for t in st_ta.texts if t["n"] != "RAISE"]
    ac_glow = find_action_controls(ta_glow, st_ta.felt, no_raise_texts, st_ta.bb, st_ta.unit)
    assert ac_glow and set(ac_glow["buttons"]) == {"fold", "call", "raise"}, ac_glow
    assert ac_glow["buttons"]["raise"]["amount"] == 2.0 and ac_glow["slider"] is not None, ac_glow

    st_ca = read_table(imgs["c_act"])
    assert hero_turn(st_ca) and st_ca.action_controls is not None
    assert set(st_ca.action_controls["buttons"]) == {"fold", "check", "raise"}
    assert st_ca.action_controls["slider"]["current_bb"] == 2.0
    assert read_bet_box_bb(imgs["c_act"], st_ca.action_controls["slider"]["bet_box"], st_ca.bb, st_ca.unit) == 2.0

    # End-to-end App auto-act loop:
    # 1) starts OFF -> 0 clicks; 2) pre-action with auto_act ON -> 0 clicks;
    # 3) live turn -> clicks ONCE (never double-clicks); 4) recording disables auto_act
    app = server.App()
    app.cfg = {"region": {"left": 100, "top": 50, "width": 1510, "height": 1003}}
    app._act_sync = True
    fired = []
    app._click_fn = lambda x, y: fired.append((x, y))
    assert app.auto_act is False

    # Pre-action frame with auto_act ON: 0 clicks
    assert app.toggle_auto_act(True)["ok"]
    app._frame = lambda: imgs["t_pre"]
    app.tick(); app.tick()
    assert not fired, f"must never click on pre-action frame: {fired}"

    # Live turn frame (tournament_act: 7d5h HJ 8.7bb RFI -> Fold): clicks Fold ONCE
    app._frame = lambda: imgs["t_act"]
    app.tick(); app.tick()
    assert len(fired) >= 1 and app.last_action and app.last_action["ok"], (fired, app.last_action)
    first_clicks = list(fired)
    # Re-reading same settled live-turn frame MUST NOT double-click
    app._last_parse_t -= server.REREAD_SECS + 1.0
    app.tick()
    assert fired == first_clicks, f"double-clicked same decision: {fired} vs {first_clicks}"
    # Verify Fold click landed inside Fold blue button (+ region offset 100, 50)
    if app.last_action["action"] == "fold":
        bx0, by0, bx1, by1 = st_ta.action_controls["buttons"]["fold"]["box"]
        cx, cy = fired[-1]
        assert (100 + bx0 <= cx <= 100 + bx1) and (50 + by0 <= cy <= 50 + by1), (fired[-1], (bx0, by0, bx1, by1))

    # Starting recording automatically turns Auto-Act OFF and refuses re-enabling
    app.toggle_recording()
    try:
        assert app.auto_act is False
        assert not app.toggle_auto_act(True)["ok"]
    finally:
        rec_dir = app.recording
        app.toggle_recording()
        if rec_dir and os.path.isdir(rec_dir):
            import shutil
            shutil.rmtree(rec_dir, ignore_errors=True)
    print("real UI screenshots & App auto-act safety loop OK")

print("all tests passed")
