"""Tests for Real Asymmetric-Stack ICM (preflop + postflop Bubble Factors) and Preflop All-In Side Pots.

Run: python tests/test_icm_and_sidepots.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from preflop_hud import icm, postflop as pf, solved, solver, solver_v2 as v2
from preflop_hud.cards import COMBO_WEIGHTS as W, HAND_INDEX
from preflop_hud.reader import Seat, TableState
from preflop_hud.spot import derive_spot
from preflop_hud.tracker import Tracker


def _test_mh_icm_math():
    # 1. Textbook 3-player 50/30/20 [5000, 3000, 2000]
    eq = icm.icm_equities([5000, 3000, 2000], [50.0, 30.0, 20.0])
    assert abs(eq[0] - 38.392857) < 1e-4, eq
    assert abs(eq[1] - 32.75) < 1e-4, eq
    assert abs(eq[2] - 28.857143) < 1e-4, eq
    assert abs(sum(eq) - 100.0) < 1e-9

    # 2. Quadrature vs exact recursion on extreme unequal stacks (6p and 8p)
    for stacks, payouts in [
        ([100, 40, 30, 20, 15, 5], [50.0, 30.0, 20.0]),
        ([120, 50, 45, 30, 25, 18, 8, 4], [30.0, 20.0, 14.0, 11.0, 8.5, 6.5, 5.5, 4.5]),
    ]:
        ex = icm._exact_mh_small(np.array(stacks, float), np.array(payouts, float))
        qd = icm._quadrature_mh(np.array(stacks, float), np.array(payouts, float), 0, 0.0)
        err = float(np.max(np.abs(ex - qd)))
        assert err < 1e-7, f"quadrature error too large: {err}"

    # 3. Pairwise Bubble Factors across stages: covered medium stack vs chip leader >> chip leader vs covered
    tbl = [90.0, 35.0, 30.0, 18.0, 10.0, 3.0]
    for stage in ("ft", "t2", "bubble"):
        spec = icm.stage_icm_spec(stage, tbl)
        assert spec is not None
        bf_lead_vs_mid = icm.pairwise_bubble_factor(
            tbl, spec["payouts"], 0, 1, field_count=spec["field_count"], field_stack=spec["field_stack"]
        )
        bf_mid_vs_lead = icm.pairwise_bubble_factor(
            tbl, spec["payouts"], 1, 0, field_count=spec["field_count"], field_stack=spec["field_stack"]
        )
        assert bf_mid_vs_lead > bf_lead_vs_mid + 0.15, (stage, bf_lead_vs_mid, bf_mid_vs_lead)
        assert bf_mid_vs_lead > 1.30, (stage, bf_mid_vs_lead)

    # 4. Folded micro-stack increases medium stack's Bubble Factor against chip leader
    spec_no_micro = icm.stage_icm_spec("ft", [90.0, 35.0, 35.0, 35.0])
    spec_micro = icm.stage_icm_spec("ft", [90.0, 35.0, 35.0, 3.0])
    bf_no = icm.pairwise_bubble_factor([90.0, 35.0, 35.0, 35.0], spec_no_micro["payouts"], 1, 0)
    bf_with = icm.pairwise_bubble_factor([90.0, 35.0, 35.0, 3.0], spec_micro["payouts"], 1, 0)
    assert bf_with > bf_no + 0.10, (bf_no, bf_with)
    print(f"MH ICM & Bubble Factor math OK (FT mid-vs-lead BF: {bf_no:.2f}x -> {bf_with:.2f}x with 3bb micro-stack)")


def _test_spot_and_tracker_table_stacks():
    # 1. derive_spot attaches full `table_stacks` including already-folded short stacks
    seats = [
        Seat(idx=0, present=True, stack=30.0, bet=0.0, has_cards=True),
        Seat(idx=1, present=True, stack=75.0, bet=0.5, has_cards=True),
        Seat(idx=2, present=True, stack=40.0, bet=1.0, has_cards=True),
        Seat(idx=3, present=True, stack=2.5, bet=0.0, labels=["fold"], has_cards=False),
    ]
    st = TableState(ok=True, seats=seats, hero_cards={"ranks": ["A", "K"]}, sb_seat=1, bb_seat=2,
                    button_seat=0, pot=2.0, sb=0.5, bb=1.0, ante=0.125)
    sp = derive_spot(st)
    assert sp["type"] == "RFI" and sp["hero_pos"] == "BTN", sp
    assert sp["table_stacks"] == {"CO": 2.5, "BTN": 30.0, "SB": 75.5, "BB": 41.0}, sp["table_stacks"]

    # 2. Tracker records full `table_stacks` on preflop and flop (keeping folded 2.5bb CO stack!)
    pos = {"0": "BTN", "1": "SB", "2": "BB", "3": "CO"}
    tr = Tracker()
    obs0 = {
        "t": 0.3, "ok": True, "hero": "AhKd", "pot": 2.0, "board": [], "positions": pos,
        "seats": [
            {"idx": 0, "present": True, "stack": 30.0, "bet": 0.0, "labels": [], "has_cards": True, "all_in": False},
            {"idx": 1, "present": True, "stack": 75.0, "bet": 0.5, "labels": ["sb"], "has_cards": True, "all_in": False},
            {"idx": 2, "present": True, "stack": 40.0, "bet": 1.0, "labels": ["bb"], "has_cards": True, "all_in": False},
            {"idx": 3, "present": True, "stack": 2.5, "bet": 0.0, "labels": ["fold"], "has_cards": False, "all_in": False},
        ],
    }
    tr.update(obs0)
    obs1 = dict(obs0, t=0.6, pot=6.0, board=["As", "7d", "2c"], seats=[
        {"idx": 0, "present": True, "stack": 27.5, "bet": 0.0, "labels": [], "has_cards": True, "all_in": False},
        {"idx": 1, "present": True, "stack": 75.0, "bet": 0.0, "labels": ["fold"], "has_cards": False, "all_in": False},
        {"idx": 2, "present": True, "stack": 38.5, "bet": 0.0, "labels": [], "has_cards": True, "all_in": False},
        {"idx": 3, "present": True, "stack": 2.5, "bet": 0.0, "labels": ["fold"], "has_cards": False, "all_in": False},
    ])
    tr.update(obs1)
    h = tr.state()
    pre_tbl = h["start"]["preflop"]["table_stacks"]
    assert abs(pre_tbl[3] - 2.5) < 1e-6 and abs(pre_tbl[1] - 75.5) < 1e-6, pre_tbl
    print("spot & tracker table_stacks capture OK")


def _test_live_asymmetric_icm_preflop():
    # 1. Winner-take-all ICM matches Chip EV identically (< 1e-12)
    t_cev, c_cev = solver.live_jamfold([12.0, 12.0, 12.0], [0.0, 0.5, 1.0], 0.375, iters=150)
    wta = {"payouts": [100.0], "field_count": 0, "field_stack": 0.0, "other_stacks": []}
    t_wta, c_wta = solver.live_jamfold([12.0, 12.0, 12.0], [0.0, 0.5, 1.0], 0.375, iters=150, icm_spec=wta)
    d_cev = solver.node_export(c_cev, t_cev.dec[0])
    d_wta = solver.node_export(c_wta, t_wta.dec[0])
    assert float(np.max(np.abs(d_cev["strategy"] - d_wta["strategy"]))) < 1e-10
    assert float(np.max(np.abs(d_cev["ev"] - d_wta["ev"]))) < 1e-10

    def action_pct(d, act):
        ai = d["actions"].index(act)
        return float((d["strategy"][ai] * W).sum() / W.sum() * 100.0)

    # 2. Asymmetric FT RFI: covered medium stack tightens, chip leader widens vs Chip EV
    spec_cov = icm.stage_icm_spec("ft", [12.0, 60.0, 40.0, 3.0])
    spec_cov["other_stacks"] = [3.0]
    spec_lead = icm.stage_icm_spec("ft", [60.0, 12.0, 12.0, 3.0])
    spec_lead["other_stacks"] = [3.0]
    tc, cc = solver.live_jamfold([12.0, 60.0, 40.0], [0.0, 0.5, 1.0], 0.5, iters=250, icm_spec=spec_cov)
    tl, cl = solver.live_jamfold([60.0, 12.0, 12.0], [0.0, 0.5, 1.0], 0.5, iters=250, icm_spec=spec_lead)
    p_cev = action_pct(d_cev, "allin")
    p_cov = action_pct(solver.node_export(cc, tc.dec[0]), "allin")
    p_lead = action_pct(solver.node_export(cl, tl.dec[0]), "allin")
    assert p_cov < p_cev - 15.0 and p_lead > p_cev + 20.0, (p_cev, p_cov, p_lead)

    # 3. SolvedCharts dispatches asymmetric FT RFI and VS_JAM to live ICM, and adds BF note on deep spots
    charts = solved.SolvedCharts()
    ft_game = {"mode": "tournament", "icm_stage": "ft"}
    spot_rfi = {
        "type": "RFI", "eff_bb": 12.0, "n_players": 4, "hero_pos": "BTN",
        "hero": {"seat": 0, "pos": "BTN", "bet": 0.0, "total": 12.0, "posted": 0.0},
        "behind": [
            {"seat": 1, "pos": "SB", "bet": 0.5, "total": 60.0, "posted": 0.5},
            {"seat": 2, "pos": "BB", "bet": 1.0, "total": 40.0, "posted": 1.0},
        ],
        "table_stacks": {"CO": 3.0, "BTN": 12.0, "SB": 60.0, "BB": 40.0},
        "raises": [], "limpers": [], "pot": 2.0, "dead": 0.5,
    }
    ch_rfi, _ = charts.chart(spot_rfi, ft_game)
    assert ch_rfi and ch_rfi.get("icm_live") is True and "Malmuth-Harville ICM" in ch_rfi["method"]
    assert ch_rfi["pct"]["allin"] < 20.0, ch_rfi["pct"]

    spot_vs_jam = {
        "type": "VS_SHOVE", "eff_bb": 15.0, "n_players": 4, "hero_pos": "BB",
        "hero": {"seat": 0, "pos": "BB", "bet": 1.0, "total": 15.0, "posted": 1.0},
        "villain": {"seat": 2, "pos": "BTN", "bet": 60.0, "total": 60.0, "posted": 0.0, "all_in": True},
        "behind": [],
        "raises": [{"seat": 2, "pos": "BTN", "bet": 60.0, "total": 60.0, "posted": 0.0, "all_in": True}],
        "limpers": [],
        "table_stacks": {"CO": 3.0, "BTN": 60.0, "SB": 40.0, "BB": 15.0},
        "pot": 62.0, "dead": 0.5, "hero_opened": False,
    }
    ch_jam_icm, _ = charts.chart(spot_vs_jam, ft_game)
    ch_jam_cev, _ = charts.chart(spot_vs_jam, {"mode": "tournament"})
    assert ch_jam_icm and ch_jam_icm.get("icm_live") is True
    assert ch_jam_icm["pct"]["call"] < ch_jam_cev["pct"]["call"] - 10.0, (ch_jam_cev["pct"], ch_jam_icm["pct"])

    # Deep asymmetric FT spot: BF callout note appended when equal-stack chart is served
    spot_deep = dict(spot_rfi, eff_bb=30.0,
                     hero={"seat": 0, "pos": "BTN", "bet": 0.0, "total": 30.0, "posted": 0.0},
                     behind=[
                         {"seat": 1, "pos": "SB", "bet": 0.5, "total": 90.0, "posted": 0.5},
                         {"seat": 2, "pos": "BB", "bet": 1.0, "total": 80.0, "posted": 1.0},
                     ],
                     table_stacks={"CO": 3.0, "BTN": 30.0, "SB": 90.0, "BB": 80.0})
    bf_note = charts._asymmetric_icm_bf_note(spot_deep, ft_game)
    assert bf_note and "Asymmetric stacks (Final table)" in bf_note and "play tighter" in bf_note, bf_note
    print(f"Live asymmetric ICM preflop OK (RFI {p_cev:.1f}%->{p_cov:.1f}%/{p_lead:.1f}%, "
          f"VS_JAM call {ch_jam_cev['pct']['call']:.1f}%->{ch_jam_icm['pct']['call']:.1f}%)")


def _test_postflop_bubble_factors_and_sidepots_live():
    # 1. Verify postflop Bubble Factor request wiring + live solver_v2.exe shift
    hu_hand = {
        "id": 101, "hero": "KhQd", "street": "river", "board": ["Ks", "9d", "4c", "2h", "7s"],
        "in_hand": [0, 1], "allin": [], "hero_turn": True, "notes": [],
        "positions": {"0": "BTN", "1": "BB", "2": "CO", "3": "SB"},
        "actions": [
            {"street": "preflop", "seat": 2, "pos": "CO", "action": "fold", "to": None},
            {"street": "preflop", "seat": 0, "pos": "BTN", "action": "raise", "to": 2.2},
            {"street": "preflop", "seat": 3, "pos": "SB", "action": "fold", "to": None},
            {"street": "preflop", "seat": 1, "pos": "BB", "action": "call", "to": 2.2},
            {"street": "river", "seat": 1, "pos": "BB", "action": "bet", "to": 10.0},
        ],
        "start": {
            "preflop": {
                "pot": 2.0, "dead": 0.5,
                "stacks": {0: 25.0, 1: 90.0},
                "table_stacks": {0: 25.0, 1: 90.0, 2: 3.0, 3: 40.0},
            },
            "river": {
                "pot": 10.0,
                "stacks": {0: 15.0, 1: 80.0},
                "table_stacks": {0: 15.0, 1: 80.0, 2: 3.0, 3: 40.0},
            },
        },
    }
    w_oop = np.zeros(169)
    for h in ("AA", "65o", "53o"):
        w_oop[HAND_INDEX[h]] = 1.0
    w_ip = np.zeros(169)
    for h in ("KQo", "KJo", "KTo"):
        w_ip[HAND_INDEX[h]] = 1.0
    ranges_hu = {"weights": {"BB": w_oop, "BTN": w_ip}, "line": "BTN raise, BB call", "source": "test", "notes": []}

    req_cev, why = v2.build_search_request(hu_hand, ranges_hu, {"mode": "tournament"}, street="river")
    assert why is None and "bubble_factors" not in req_cev, req_cev
    req_ft, why = v2.build_search_request(hu_hand, ranges_hu, {"mode": "tournament", "icm_stage": "ft"}, street="river")
    assert why is None and "bubble_factors" in req_ft, req_ft
    # seats = [1 (BB, 80bb), 0 (BTN, 15bb)] with 3bb folded micro-stack -> BTN (seat 0, index 1) has high BF!
    bf_bb, bf_btn = req_ft["bubble_factors"]
    assert bf_btn > bf_bb + 0.30 and bf_btn > 1.50, req_ft["bubble_factors"]

    # Run real compiled solver_v2.exe on both Chip EV and FT ICM Bubble Factors
    srv = v2.SolverV2Server()
    srv.start()
    try:
        menu_pot = {"bet_pcts": [100.0], "raise_pcts": [], "bet_allin": False, "raise_allin": False, "max_raises": 1}
        r_cev = srv.search(dict(req_cev, actions=[], menu=menu_pot, max_iterations=400, safe_resolve=False))
        r_ft = srv.search(dict(req_ft, actions=[], menu=menu_pot, max_iterations=400, safe_resolve=False))
        bet_c = next(a["freq"] for a in r_cev["actions"] if a["kind"] == "bet")
        bet_f = next(a["freq"] for a in r_ft["actions"] if a["kind"] == "bet")
        assert bet_f > bet_c + 0.05, f"real solver_v2.exe must bet wider under FT BF={req_ft['bubble_factors']}: {bet_c} vs {bet_f}"
        print(f"Live solver_v2.exe postflop Bubble Factors OK (BF={req_ft['bubble_factors']}, OOP bet {bet_c*100:.1f}%->{bet_f*100:.1f}%)")

        # 2. End-to-end 3-way Preflop All-In Side Pot (UTG 12bb jams, CO 50bb calls, BB Hero 45bb calls)
        #    Note: UTG's flop stack is intentionally OMITTED from `start["flop"]["stacks"]` to test
        #    automatic `0.0` recovery for prior all-in seats (when OCR sees "ALL-IN" instead of "0")!
        def sidepot_lookup(n, eff, dead, game, key):
            # Minimal realistic preflop charts for UTG jam & CO/BB calls
            if key == "RFI:UTG":
                s = np.zeros((2, 169))
                for h in ("AA", "KK", "QQ", "JJ", "TT", "99", "88", "AKs", "AQs", "AJs", "ATs", "KQs", "AKo", "AQo"):
                    s[1, HAND_INDEX[h]] = 1.0
                s[0] = 1.0 - s[1]
                return {"actions": ["fold", "allin"], "strategy": s, "reach": np.ones(169)}, "test-jam"
            if key.startswith("VS_JAM:"):
                s = np.zeros((2, 169))
                for h in ("AA", "KK", "QQ", "JJ", "TT", "99", "AKs", "AQs", "AJs", "KQs", "AKo", "AQo"):
                    s[1, HAND_INDEX[h]] = 1.0
                s[0] = 1.0 - s[1]
                return {"actions": ["fold", "call"], "strategy": s, "reach": np.ones(169)}, "test-call"
            if key.startswith("VS_OPEN:"):
                s = np.zeros((3, 169))
                for h in ("AA", "KK", "QQ", "JJ", "TT", "AKs", "AQs", "KQs", "AKo"):
                    s[2, HAND_INDEX[h]] = 1.0
                for h in ("99", "88", "77", "AJs", "ATs", "QJs", "JTs"):
                    s[1, HAND_INDEX[h]] = 1.0
                s[0] = 1.0 - s[1] - s[2]
                return {"actions": ["fold", "call", "allin"], "strategy": s, "reach": np.ones(169)}, "test-3bjam"
            if key.startswith("VS_3BETJAM:"):
                s = np.zeros((2, 169))
                for h in ("AA", "KK", "QQ", "JJ", "TT", "AKs", "AQs", "AKo"):
                    s[1, HAND_INDEX[h]] = 1.0
                s[0] = 1.0 - s[1]
                return {"actions": ["fold", "call"], "strategy": s, "reach": np.ones(169)}, "test-3bcall"
            return None, "missing"

        sp_hand = {
            "id": 202, "hero": "AcAh", "street": "river", "board": ["As", "Kd", "7c", "4h", "2s"],
            "in_hand": [0, 3, 5], "allin": [3], "hero_turn": True, "notes": [],
            "positions": {"0": "BB", "1": "UTG1", "2": "LJ", "3": "UTG", "4": "HJ", "5": "CO", "6": "BTN", "7": "SB"},
            "actions": [
                {"street": "preflop", "seat": 3, "pos": "UTG", "action": "allin", "to": 12.0},
                {"street": "preflop", "seat": 5, "pos": "CO", "action": "call", "to": 12.0},
                {"street": "preflop", "seat": 0, "pos": "BB", "action": "call", "to": 12.0},
            ],
            "start": {
                "preflop": {
                    "pot": 2.5, "dead": 1.0,
                    "stacks": {0: 45.0, 3: 12.0, 5: 50.0},
                    "table_stacks": {0: 45.0, 1: 30.0, 2: 28.0, 3: 12.0, 4: 4.0, 5: 50.0, 6: 80.0, 7: 35.0},
                },
                "flop": {
                    "pot": 37.5,
                    "stacks": {0: 33.0, 5: 38.0},  # UTG (seat 3) intentionally omitted (ALL-IN badge)
                },
                "turn": {
                    "pot": 37.5,
                    "stacks": {0: 33.0, 5: 38.0},
                },
                "river": {
                    "pot": 37.5,
                    "stacks": {0: 33.0, 5: 38.0},
                },
            },
        }
        assert pf.check_hand(sp_hand) is None, pf.check_hand(sp_hand)
        rng_sp, why = pf.build_ranges(sp_hand, sidepot_lookup, {"mode": "tournament", "icm_stage": "ft"}, multiway=True)
        assert why is None and rng_sp is not None, (rng_sp, why)
        assert set(rng_sp["weights"]) == {"UTG", "CO", "BB"}, rng_sp["weights"].keys()
        assert any("Side-pot flop" in n for n in rng_sp["notes"]), rng_sp["notes"]

        req_sp, why = v2.build_search_request(
            sp_hand, rng_sp, {"mode": "tournament", "icm_stage": "ft"}, street="river", time_budget_ms=1000
        )
        assert why is None and req_sp is not None, (req_sp, why)
        # Postflop order: BB (seat 0), UTG (seat 3, all-in -> 0.0), CO (seat 5)
        assert req_sp["stacks_bb"] == [33.0, 0.0, 38.0], req_sp["stacks_bb"]
        assert "bubble_factors" in req_sp
        assert req_sp["bubble_factors"][1] == 1.0, req_sp["bubble_factors"]  # all-in UTG has BF=1.0
        assert req_sp["bubble_factors"][0] > 1.15 and req_sp["bubble_factors"][2] > 1.10, req_sp["bubble_factors"]

        # Solve live through real PostflopEngine + solver_v2.exe!
        # Use a clean single-street flop side-pot hand so PostflopEngine solves in 1 shot.
        sp_flop = dict(sp_hand, street="flop", board=["As", "Kd", "7c"])
        eng = pf.PostflopEngine(sidepot_lookup, v2_server=srv, use_v2=True, v2_time_ms=800)
        try:
            out = None
            for _ in range(40):
                out = eng.advise(sp_flop, {"mode": "tournament", "icm_stage": "ft"})
                if out["postflop"]["status"] != "solving":
                    break
                time.sleep(0.1)
            assert out["postflop"]["status"] == "ready", out
            adv = out["postflop"]["advice"]
            assert adv is not None and len(adv["actions"]) >= 2, adv
            notes = out["postflop"]["notes"]
            assert any("Side-pot flop" in n for n in notes), notes
            assert any("ICM postflop (Final table)" in n for n in notes), notes
            print(f"End-to-end 3-way preflop all-in side pot + FT ICM OK ({len(adv['actions'])} actions, notes={notes})")
        finally:
            eng.close()

        # 3. Also test Open + short 3-bet jam + 2 callers (`CO raise 2.2, BTN allin 10, BB call 10, CO call 10`)
        sp_3b = dict(sp_flop, id=203, in_hand=[0, 5, 6], allin=[6], actions=[
            {"street": "preflop", "seat": 5, "pos": "CO", "action": "raise", "to": 2.2},
            {"street": "preflop", "seat": 6, "pos": "BTN", "action": "allin", "to": 10.0},
            {"street": "preflop", "seat": 0, "pos": "BB", "action": "call", "to": 10.0},
            {"street": "preflop", "seat": 5, "pos": "CO", "action": "call", "to": 10.0},
        ], start={
            "preflop": {"pot": 2.5, "dead": 1.0, "stacks": {0: 45.0, 5: 50.0, 6: 10.0}},
            "flop": {"pot": 31.5, "stacks": {0: 35.0, 5: 40.0}},
        })
        rng_3b, why_3b = pf.build_ranges(sp_3b, sidepot_lookup, {"mode": "tournament"}, multiway=True)
        assert why_3b is None and set(rng_3b["weights"]) == {"CO", "BTN", "BB"}, (rng_3b, why_3b)
        print("Open + short 3-bet jam + 2 callers side-pot ranges OK")
    finally:
        srv.close()


if __name__ == "__main__":
    _test_mh_icm_math()
    _test_spot_and_tracker_table_stacks()
    _test_live_asymmetric_icm_preflop()
    _test_postflop_bubble_factors_and_sidepots_live()
    print("ALL ICM & SIDE-POT TESTS PASSED!")
