"""Unit tests for Milestone 1 verification harness:
  - `benchmarks.sim` (exact NLHE state machine, side pots, rake, ACPC export)
  - `benchmarks.spot_suite` (150-spot corpus integrity, EV-loss grading, safety invariants)
  - `benchmarks.lbr` (exact River/Turn equity, LBR crushing exploitable bots, zero peeking)
  - `benchmarks.offline_arena` (duplicate HU & 6-max raked unequal-stack cyclic rotation)
  - `benchmarks.hu_bot.HU200Bot.query_range_policy`
"""
from __future__ import annotations

import os
import unittest
from typing import Any

import numpy as np

from benchmarks.hu_bot import HU200Bot, parse_action_history
from benchmarks.lbr import exact_equity_vs_range, run_lbr_eval
from benchmarks.offline_arena import ScriptedAgent, run_arena
from benchmarks.sim import (
    COMBO_TO_IDX,
    NLHEHand,
    combo_idx_from_str,
    settle_pot_chips,
)
from benchmarks.spot_suite import (
    build_spot_templates,
    compute_combo_grade,
    map_live_action_ev,
    summarize_grades,
)
from preflop_hud.multiway import card_index


# ------------------------------------------------------------------ deterministic toy bots for LBR tests
class _AlwaysFoldPostflopBot:
    """Checks/calls preflop (or folds vs huge bets), checks when able postflop,
    and folds 100% to ANY postflop bet -> LBR MUST crush this bot!"""

    def __init__(self) -> None:
        self.saw_hidden_hole_cards_on_query = True

    def act(self, resp: dict[str, Any]) -> dict[str, Any]:
        gs = resp["game_state"]
        legal = gs["legal_actions"]
        if gs["street"] == "preflop":
            if "k" in legal:
                return {"action": "k", "amount": None}
            if "c" in legal:
                return {"action": "c", "amount": None}
            return {"action": "f", "amount": None}
        if "k" in legal:
            return {"action": "k", "amount": None}
        if "f" in legal:
            return {"action": "f", "amount": None}
        return {"action": "c", "amount": None}

    def query_range_policy(
        self,
        resp: dict[str, Any],
        actor_pos: str,
        public_only: bool = True,
        time_budget_override_ms: int | None = None,
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        if public_only:
            for p in resp["game_state"]["players"]:
                if p.get("hole_cards"):
                    self.saw_hidden_hole_cards_on_query = False
        chosen = self.act(resp)
        return [chosen], np.ones((1326, 1), dtype=np.float64)


class _AlwaysCallBot:
    """Never folds and never bets -> LBR MUST value-bet/jam strong hands and crush it!"""

    def act(self, resp: dict[str, Any]) -> dict[str, Any]:
        legal = resp["game_state"]["legal_actions"]
        if "k" in legal:
            return {"action": "k", "amount": None}
        return {"action": "c", "amount": None}

    def query_range_policy(
        self,
        resp: dict[str, Any],
        actor_pos: str,
        public_only: bool = True,
        time_budget_override_ms: int | None = None,
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        chosen = self.act(resp)
        return [chosen], np.ones((1326, 1), dtype=np.float64)


class TestM1Harness(unittest.TestCase):
    # -------------------------------------------------------------- 1. NLHE simulator & side pots
    def test_side_pots_rake_and_conservation(self) -> None:
        # 3-way all-in: seat 0 puts 1000 (best hand), seat 1 puts 3000 (2nd), seat 2 puts 5000 (3rd)
        # Seat 2 gets 2000 uncalled back! Contested = 1000+3000+3000 = 7000.
        # Rake = min(7000 * 0.05 = 350, cap=300) = 300. Keep ratio = 6700 / 7000.
        # Main pot = 3000 -> seat 0 wins 3000 * (6700/7000)
        # Side pot = 4000 -> seat 1 wins 4000 * (6700/7000)
        net, rake = settle_pot_chips(
            num_players=3,
            invested=[1000, 3000, 5000],
            folded=[False, False, False],
            hand_scores=[900, 500, 100],
            rake_pct=0.05,
            rake_cap_chips=300,
            saw_flop=True,
        )
        self.assertAlmostEqual(rake, 300.0, places=6)
        self.assertAlmostEqual(sum(net) + rake, 0.0, places=6)
        keep = 6700.0 / 7000.0
        self.assertAlmostEqual(net[0], 3000.0 * keep - 1000.0, places=4)
        self.assertAlmostEqual(net[1], 4000.0 * keep - 3000.0, places=4)
        self.assertAlmostEqual(net[2], 2000.0 - 5000.0, places=4)

        # No-flop-no-drop: preflop fold -> 0 rake
        net_nf, rake_nf = settle_pot_chips(
            num_players=2,
            invested=[100, 250],
            folded=[True, False],
            hand_scores=[0, 0],
            rake_pct=0.05,
            rake_cap_chips=300,
            saw_flop=False,
        )
        self.assertEqual(rake_nf, 0.0)
        self.assertAlmostEqual(net_nf[0], -100.0, places=6)
        self.assertAlmostEqual(net_nf[1], 100.0, places=6)

    def test_hu_service_response_roundtrip_with_parse_action_history(self) -> None:
        # Deal fixed non-overlapping cards
        holes = [
            (card_index("Kh"), card_index("Qh")),  # seat 0 = BB
            (card_index("As"), card_index("Kd")),  # seat 1 = BTN/SB
        ]
        board5 = [card_index(c) for c in ("Ac", "7d", "2s", "Jh", "3c")]
        hand = NLHEHand(
            hand_id=42,
            num_players=2,
            stacks_init=[20000, 20000],
            holes=holes,
            board5=board5,
            sb_chips=50,
            bb_chips=100,
        )
        # Preflop: BTN opens to 250 (2.5bb), BB calls -> Flop pot = 5.0bb, stacks = 197.5bb
        self.assertEqual(hand.to_act, 1)
        hand.apply("b", 250)
        self.assertEqual(hand.to_act, 0)
        hand.apply("c")
        self.assertEqual(hand.street, 1)
        self.assertEqual(hand.to_act, 0)

        # Flop: BB checks, BTN bets 165 (1.65bb), BB calls -> Turn pot = 8.3bb
        hand.apply("k")
        hand.apply("b", 165)
        hand.apply("c")
        self.assertEqual(hand.street, 2)
        hand.apply("k")
        self.assertEqual(hand.to_act, 1)

        resp = hand.to_hu_service_response(seat=1, hide_hole_cards=False)
        parsed = parse_action_history(
            resp["game_state"]["action_history"],
            float(resp["game"]["starting_stack"]),
            [float(x) for x in resp["game"]["blinds"]],
        )
        self.assertAlmostEqual(parsed["start_pots"]["flop"], 5.0, places=4)
        self.assertAlmostEqual(parsed["start_pots"]["turn"], 8.3, places=4)
        self.assertAlmostEqual(parsed["start_stacks"]["turn"][0], 195.85, places=4)
        self.assertEqual(parsed["obs"]["turn"], [{"kind": "check", "to_bb": 0.0}])

    # -------------------------------------------------------------- 2. Spot suite corpus & EV grading
    def test_150_spot_templates_stratification_and_validity(self) -> None:
        tmpls = build_spot_templates()
        self.assertEqual(len(tmpls), 150)
        counts: dict[str, int] = {}
        seen_ids: set[str] = set()
        for t in tmpls:
            sid = t["spot_id"]
            self.assertNotIn(sid, seen_ids)
            seen_ids.add(sid)
            cat = t["category"]
            counts[cat] = counts.get(cat, 0) + 1
            b = t["board"]
            expected_len = 6 if "flop" in cat else (8 if "turn" in cat else 10)
            self.assertEqual(len(b), expected_len, sid)
            cards = [b[i : i + 2] for i in range(0, len(b), 2)]
            self.assertEqual(len(set(cards)), len(cards), f"duplicate board cards in {sid}: {b}")
            n = len(t["stacks_bb"])
            self.assertEqual(n, 2 if cat.startswith("hu_") else 3)
            self.assertTrue(0 <= t["hero_player"] < n)
            self.assertGreater(t["starting_pot_bb"], 0.0)
            self.assertTrue(all(s > 0.0 for s in t["stacks_bb"]))

        self.assertEqual(
            counts,
            {"hu_flop": 30, "hu_turn": 35, "hu_river": 35, "mw3_turn": 25, "mw3_river": 25},
        )

    def test_ev_loss_math_interpolation_and_safety_flags(self) -> None:
        gt_acts = [
            {"kind": "check", "to_bb": 0.0},
            {"kind": "bet", "to_bb": 7.5},
            {"kind": "bet", "to_bb": 12.5},
            {"kind": "allin", "to_bb": 150.0},
        ]
        gt_evs = [4.0, 5.0, 4.6, -2.0]
        gt_probs = [0.0, 1.0, 0.0, 0.0]

        # 1. Exact optimal strategy -> 0 mbb loss, zero safety flags
        g_opt = compute_combo_grade(gt_acts, [0.0, 1.0, 0.0, 0.0], gt_acts, gt_evs, gt_probs, pot_now_bb=10.0)
        self.assertAlmostEqual(g_opt["ev_loss_mbb"], 0.0, places=6)
        self.assertFalse(g_opt["absurd_overjam"])
        self.assertFalse(g_opt["dominated_leak"])

        # 2. Midpoint off-tree bet (10.0bb halfway between 7.5 -> 5.0 and 12.5 -> 4.6 => 4.8bb -> 200 mbb loss)
        mid_ev = map_live_action_ev({"kind": "bet", "to_bb": 10.0}, gt_acts, gt_evs)
        self.assertAlmostEqual(mid_ev, 4.8, places=6)
        g_mid = compute_combo_grade(
            [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 10.0}],
            [0.0, 1.0],
            gt_acts, gt_evs, gt_probs, pot_now_bb=10.0,
        )
        self.assertAlmostEqual(g_mid["ev_loss_mbb"], 200.0, places=2)

        # 3. Absurd 15x SPR all-in jam with 15% frequency -> flags both absurd_overjam and dominated_leak!
        g_jam = compute_combo_grade(gt_acts, [0.0, 0.85, 0.0, 0.15], gt_acts, gt_evs, gt_probs, pot_now_bb=10.0)
        self.assertTrue(g_jam["absurd_overjam"])
        self.assertTrue(g_jam["dominated_leak"])
        self.assertAlmostEqual(g_jam["ev_loss_bb"], 0.15 * (5.0 - (-2.0)), places=4)

        # Summary aggregation sanity
        summary = summarize_grades([
            {"spot_id": "s1", "category": "hu_river", "board": "AsKd7c4h2s", "pot_now_bb": 10.0,
             "elapsed_ms": 120.0, "live_exploit_pct": 0.08, "decisions": [{**g_opt, "combo": "AhKh"}]},
            {"spot_id": "s2", "category": "hu_river", "board": "AsKd7c4h2s", "pot_now_bb": 10.0,
             "elapsed_ms": 6200.0, "live_exploit_pct": 0.10, "decisions": [{**g_jam, "combo": "QhJh"}]},
        ], sla_ms=5000.0)
        self.assertEqual(summary["overall"]["sla_violations"], 1)
        self.assertEqual(summary["overall"]["absurd_overjams"], 1)
        self.assertEqual(summary["overall"]["dominated_leaks"], 1)

    # -------------------------------------------------------------- 3. LBR exact equity & exploit bounds
    def test_lbr_exact_river_and_turn_equity(self) -> None:
        # River: AsAh vs single combo KsKh on Qd7c4s2h9d -> exact 1.0
        w = np.zeros(1326, dtype=np.float64)
        w[combo_idx_from_str("KsKh")] = 1.0
        b5 = [card_index(c) for c in ("Qd", "7c", "4s", "2h", "9d")]
        eq_r = exact_equity_vs_range((card_index("As"), card_index("Ah")), b5, w)
        self.assertAlmostEqual(eq_r, 1.0, places=6)

        # Turn exact 44-card enumeration:
        # AsKs vs QdQc on Jh 7s 2s 3d:
        # Remaining 44 cards: 9 spades (flush) + 3 non-spade Aces + 3 non-spade Kings = 15 outs (no Qc/Qd since opponent holds them, and Qs is a spade -> AsKs flush beats trips QQ!)
        # Wait: Qs gives QdQc a set AND gives AsKs the nut flush (flush beats set)! So ALL 9 spades + 3 Aces + 3 Kings = 15/44!
        w_qq = np.zeros(1326, dtype=np.float64)
        w_qq[combo_idx_from_str("QdQc")] = 1.0
        b4 = [card_index(c) for c in ("Jh", "7s", "2s", "3d")]
        eq_t = exact_equity_vs_range((card_index("As"), card_index("Ks")), b4, w_qq)
        self.assertAlmostEqual(eq_t, 15.0 / 44.0, places=6)

    def test_lbr_crushes_always_fold_and_call_station_without_peeking(self) -> None:
        fold_bot = _AlwaysFoldPostflopBot()
        rep_fold = run_lbr_eval(
            bot=fold_bot,
            deals=30,
            probe_streets={1, 2, 3},
            probe_sizes=["33", "75"],
            stack_bb=100.0,
            seed=77,
            verbose=False,
        )
        self.assertTrue(fold_bot.saw_hidden_hole_cards_on_query)
        # Always-fold postflop bleeds every pot to any 33% probe bet -> LBR must crush it!
        self.assertGreater(rep_fold["lbr_bb_per_100"], 50.0)

        call_bot = _AlwaysCallBot()
        rep_call = run_lbr_eval(
            bot=call_bot,
            deals=30,
            probe_streets={2, 3},
            probe_sizes=["75", "allin"],
            stack_bb=100.0,
            seed=99,
            verbose=False,
        )
        # Against a calling station, LBR value-jams monsters and checks back weak hands -> huge winrate!
        self.assertGreater(rep_call["lbr_bb_per_100"], 50.0)

    # -------------------------------------------------------------- 4. Duplicate HU & 6-max raked arena
    def test_offline_arena_duplicate_hu_and_6max_raked_unequal_stacks(self) -> None:
        # 1. HU duplicate (unraked): strict zero-sum
        hu_rep = run_arena(
            agents=[ScriptedAgent("over_3bettor", seed=1), ScriptedAgent("min_donker", seed=2)],
            deals=12,
            stack_bb=200.0,
            rake_pct=0.0,
            rake_cap_bb=0.0,
            rotate=True,
            seed=123,
            verbose=False,
        )
        self.assertEqual(hu_rep["config"]["hands"], 24)
        self.assertEqual(sum(r["illegal_actions"] for r in hu_rep["results"]), 0)
        self.assertAlmostEqual(sum(r["bb_per_100"] for r in hu_rep["results"]), 0.0, places=1)

        # 2. 6-max full cyclic rotation with unequal stacks & 5% cap 3bb cash rake!
        mw_agents = [
            ScriptedAgent("tag", seed=10),
            ScriptedAgent("min_donker", seed=11),
            ScriptedAgent("over_3bettor", seed=12),
            ScriptedAgent("trap_slowplayer", seed=13),
            ScriptedAgent("overbettor", seed=14),
            ScriptedAgent("call_station", seed=15),
        ]
        mw_rep = run_arena(
            agents=mw_agents,
            deals=4,
            stacks_bb=[100.0, 45.0, 135.0, 80.0, 100.0, 62.0],
            rake_pct=0.05,
            rake_cap_bb=3.0,
            rotate=True,
            seed=456,
            verbose=False,
        )
        self.assertEqual(mw_rep["config"]["hands"], 24)
        self.assertEqual(sum(r["illegal_actions"] for r in mw_rep["results"]), 0)
        # Sum of 6 agents' bb/100 equals -avg_table_rake_bb100 (each agent plays 1/6 of table rake?
        # Wait: agent_sum[a] = sum over 6 rotations of net_bb; deal_mean[a] = agent_sum[a] / 6;
        # sum_a deal_mean[a] = (1/6) * sum_rot sum_seat net_bb = -(1/6) * sum_rot rake_bb = -avg_table_rake!
        # Let's verify that exact identity!)
        total_net_bb100 = sum(r["bb_per_100"] for r in mw_rep["results"])
        self.assertAlmostEqual(total_net_bb100, -mw_rep["avg_table_rake_bb100"], delta=0.15)
        self.assertGreater(mw_rep["avg_table_rake_bb100"], 0.0)

    # -------------------------------------------------------------- 5. Real HU200Bot range policy check
    def test_hu200bot_query_range_policy_preflop_and_river(self) -> None:
        with HU200Bot(flop_engine="v2", river_time_ms=500, num_threads=4, seed=7) as bot:
            holes = [
                (card_index("Kh"), card_index("Qh")),
                (card_index("As"), card_index("Kd")),
            ]
            board5 = [card_index(c) for c in ("Ac", "7d", "2s", "Jh", "3c")]
            hand = NLHEHand(
                hand_id=101,
                num_players=2,
                stacks_init=[20000, 20000],
                holes=holes,
                board5=board5,
            )
            # Preflop BTN open public policy
            acts_pf, probs_pf = bot.query_range_policy(
                hand.to_hu_service_response(1, hide_hole_cards=True),
                actor_pos="BTN",
                public_only=True,
            )
            self.assertEqual(probs_pf.shape[0], 1326)
            self.assertEqual(probs_pf.shape[1], len(acts_pf))
            self.assertTrue(np.allclose(probs_pf.sum(axis=1), 1.0, atol=1e-5))

            # Advance to River and verify River exact_hu range policy
            hand.apply("b", 250)
            hand.apply("c")
            hand.apply("k")
            hand.apply("k")
            hand.apply("k")
            hand.apply("k")
            self.assertEqual(hand.street, 3)
            acts_rv, probs_rv = bot.query_range_policy(
                hand.to_hu_service_response(0, hide_hole_cards=True),
                actor_pos="BB",
                public_only=True,
                time_budget_override_ms=400,
            )
            self.assertEqual(probs_rv.shape[0], 1326)
            self.assertEqual(probs_rv.shape[1], len(acts_rv))
            self.assertTrue(np.allclose(probs_rv.sum(axis=1), 1.0, atol=1e-5))

            # Verify M2 Reach-Safe defense against an off-tree Turn all-in shove (exact LBR leak!)
            hand_jam = NLHEHand(
                hand_id=102,
                num_players=2,
                stacks_init=[20000, 20000],
                holes=holes,
                board5=board5,
            )
            # Track BB's exact Bayesian belief (preflop call -> flop check -> turn bet) with board card removal!
            from benchmarks.lbr import mask_belief_card_removal
            hand_jam.apply("b", 250)  # BTN opens 2.5bb
            acts_pf_bb, probs_pf_bb = bot.query_range_policy(
                hand_jam.to_hu_service_response(0, hide_hole_cards=True),
                actor_pos="BB",
                public_only=True,
            )
            call_pf_col = next(i for i, a in enumerate(acts_pf_bb) if a["action"] == "c")
            bb_belief = probs_pf_bb[:, call_pf_col].copy()
            hand_jam.apply("c")       # BB calls -> pot 5bb
            hand_jam.apply("k")       # Flop BB check
            hand_jam.apply("k")       # Flop BTN check
            acts_tb, probs_tb = bot.query_range_policy(
                hand_jam.to_hu_service_response(0, hide_hole_cards=True),
                actor_pos="BB",
                public_only=True,
                time_budget_override_ms=1500,
            )
            bet_col = max((i for i, a in enumerate(acts_tb) if a["action"] == "b"), key=lambda i: int(acts_tb[i]["amount"]))
            bet_amt = int(acts_tb[bet_col]["amount"])
            bb_belief = mask_belief_card_removal(bb_belief * probs_tb[:, bet_col], (-1, -1), hand_jam.visible_board)
            bb_belief = bb_belief / max(float(bb_belief.sum()), 1e-12)

            hand_jam.apply("b", bet_amt)  # Turn BB bets on-tree size -> pot = 5bb + bet_amt
            hand_jam.apply("b", 19750)    # Turn BTN off-tree all-in shove 197.5bb!
            acts_j, probs_j = bot.query_range_policy(
                hand_jam.to_hu_service_response(0, hide_hole_cards=True),
                actor_pos="BB",
                public_only=True,
                time_budget_override_ms=2500,
            )
            fold_cols = [i for i, a in enumerate(acts_j) if a["action"] == "f"]
            self.assertTrue(fold_cols)
            pot_before_jam = 5.0 + bet_amt / 100.0
            mdf = pot_before_jam / (pot_before_jam + 197.5)
            weighted_fold = float(np.dot(bb_belief, probs_j[:, fold_cols].sum(axis=1)))
            self.assertLess(
                weighted_fold,
                1.0 - mdf * 0.90,
                f"Reach-Safe Turn jam defense folded too much: fold={weighted_fold:.4f}, MDF={mdf:.4f}",
            )

    # -------------------------------------------------------------- 6. Milestone 3 Exact Preflop Library
    def test_m3_exact_hu_preflop_and_pseudo_harmonic_interpolation(self) -> None:
        from preflop_hud.cards import COMBO_WEIGHTS
        from preflop_hud.preflop_library import ExactPreflopLibrary, pseudo_harmonic_weight

        # Pseudo-harmonic boundary & monotonicity properties
        self.assertAlmostEqual(pseudo_harmonic_weight(2.25, 2.25, 2.75), 1.0, places=6)
        self.assertAlmostEqual(pseudo_harmonic_weight(2.75, 2.25, 2.75), 0.0, places=6)
        w1 = pseudo_harmonic_weight(2.40, 2.25, 2.75)
        w2 = pseudo_harmonic_weight(2.60, 2.25, 2.75)
        self.assertTrue(0.0 < w2 < w1 < 1.0)

        lib = ExactPreflopLibrary()
        self.assertTrue(lib.has_tables(2, 0.0, 0.0))
        self.assertTrue(lib.has_tables(2, 0.05, 3.0))

        # Check HU 200bb unraked root: zero 20% limp leak, multi-sizing opens present
        q_root = lib.query(2, 200.0, [], hero_pos="BTN", rake_pct=0.0, rake_cap_bb=0.0)
        self.assertIsNotNone(q_root)
        assert q_root is not None
        self.assertEqual(q_root["tables"], ["hu_s200_r0.npz"])
        w = COMBO_WEIGHTS
        root_freqs = {
            (a, amt): float((row * w).sum() / w.sum())
            for a, amt, row in zip(q_root["actions"], q_root["amounts_bb"], q_root["strategy"])
        }
        limp_freq = sum(v for (a, _), v in root_freqs.items() if a == "call")
        self.assertLess(limp_freq, 0.03, f"HU 200bb limp leak: {limp_freq:.4f}")

        # Monotonic BB fold rate vs opens (2.0 < 2.25 < 2.50 [off-tree interpolated] < 2.75 < 3.0)
        def bb_fold_vs(sz: float) -> float:
            q = lib.query(2, 200.0, [("BTN", "r", sz)], hero_pos="BB", rake_pct=0.0, rake_cap_bb=0.0, actual_high_bet_bb=sz)
            assert q is not None
            fi = q["actions"].index("fold")
            return float((q["strategy"][fi] * w).sum() / w.sum())

        f20, f225, f25, f275, f30 = [bb_fold_vs(x) for x in (2.0, 2.25, 2.50, 2.75, 3.0)]
        self.assertTrue(f20 < f225 < f25 < f275 < f30, f"non-monotonic BB folds: {(f20, f225, f25, f275, f30)}")

        # Monotonic BTN fold rate vs OOP 3-bets (7.5 < 9.0 < 10.0 [off-tree interpolated] < 11.25)
        def btn_fold_vs_3b(sz: float) -> float:
            q = lib.query(
                2, 200.0, [("BTN", "r", 2.25), ("BB", "r", sz)],
                hero_pos="BTN", rake_pct=0.0, rake_cap_bb=0.0, actual_high_bet_bb=sz,
            )
            assert q is not None
            fi = q["actions"].index("fold")
            rw = q["ranges"]["BTN"] * w
            return float((q["strategy"][fi] * rw).sum() / max(float(rw.sum()), 1e-12))

        fb75, fb90, fb100, fb1125 = [btn_fold_vs_3b(x) for x in (7.5, 9.0, 10.0, 11.25)]
        self.assertTrue(fb75 < fb90 < fb100 < fb1125, f"non-monotonic BTN vs 3b folds: {(fb75, fb90, fb100, fb1125)}")
        # Must fix old 60.4% over-folding vs 9bb 3-bet!
        self.assertLess(fb90, 0.56, f"BTN still over-folding vs 9bb 3-bet: {fb90:.4f}")

        # Verify non-allin 5-bet (~50.6bb) exists at 200bb deep!
        q_5b = lib.query(
            2, 200.0,
            [("BTN", "r", 2.25), ("BB", "r", 9.0), ("BTN", "r", 22.5)],
            hero_pos="BB", rake_pct=0.0, rake_cap_bb=0.0, actual_high_bet_bb=22.5,
        )
        assert q_5b is not None
        self.assertIn("raise", q_5b["actions"], "200bb HU must include a non-allin 5-bet sizing")
        r5_amt = q_5b["amounts_bb"][q_5b["actions"].index("raise")]
        self.assertTrue(40.0 <= r5_amt <= 65.0, f"unexpected 5-bet sizing: {r5_amt}")

    def test_m3_6max_8max_multistack_preflop_and_rake(self) -> None:
        from preflop_hud.cards import COMBO_WEIGHTS
        from preflop_hud.preflop_library import ExactPreflopLibrary

        lib = ExactPreflopLibrary()
        self.assertTrue(lib.has_tables(6, 0.05, 3.0))
        self.assertTrue(lib.has_tables(8, 0.05, 3.0))
        w = COMBO_WEIGHTS

        # 8-max positional RFI monotonicity (UTG < UTG1 < LJ < HJ < CO < BTN < SB)
        rfis_8 = []
        for pos in ("UTG", "UTG1", "LJ", "HJ", "CO", "BTN", "SB"):
            q = lib.query(8, 100.0, [], hero_pos=pos, rake_pct=0.05, rake_cap_bb=3.0)
            assert q is not None
            ri = q["actions"].index("raise")
            rfis_8.append(float((q["strategy"][ri] * w).sum() / w.sum()))
        for a, b in zip(rfis_8, rfis_8[1:]):
            self.assertLess(a, b, f"8-max RFI not strictly monotonic: {rfis_8}")

        # 6-max raked SB must be raise-or-fold (no 67% MTT limp!)
        q_sb = lib.query(6, 100.0, [], hero_pos="SB", rake_pct=0.05, rake_cap_bb=3.0)
        assert q_sb is not None
        self.assertNotIn("call", q_sb["actions"])

        # Multi-stack log-linear interpolation at 80bb must blend 60bb & 100bb tables cleanly
        q_80 = lib.query(6, 80.0, [("BTN", "r", 2.5)], hero_pos="BB", rake_pct=0.05, rake_cap_bb=3.0, actual_high_bet_bb=2.5)
        assert q_80 is not None
        self.assertEqual(q_80["tables"], ["cash6_s60_r5c3.npz", "cash6_s100_r5c3.npz"])
        self.assertTrue(np.allclose(q_80["strategy"].sum(axis=0), 1.0, atol=1e-4))

    def test_m3_hu_and_6max_live_agent_integration(self) -> None:
        from benchmarks.offline_arena import MultiwayLiveAgent, ScriptedAgent, run_arena

        # Verify HU200Bot in exact preflop mode matches query_range_policy cleanly on a 4-bet node
        with HU200Bot(flop_engine="v2", preflop_mode="exact", river_time_ms=300, num_threads=4, seed=11) as bot:
            holes = [(card_index("Ah"), card_index("As")), (card_index("Kh"), card_index("Ks"))]
            board5 = [card_index(c) for c in ("7c", "4d", "2s", "Jh", "9c")]
            hand = NLHEHand(hand_id=301, num_players=2, stacks_init=[20000, 20000], holes=holes, board5=board5)
            hand.apply("b", 225)
            hand.apply("b", 900)
            hand.apply("b", 2250)
            acts, probs = bot.query_range_policy(
                hand.to_hu_service_response(0, hide_hole_cards=True),
                actor_pos="BB",
                public_only=True,
            )
            self.assertEqual(probs.shape[0], 1326)
            self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-5))
            # Must contain a non-allin 5-bet raise action between 4000 and 6500 chips!
            raise_amts = [int(a["amount"]) for a in acts if a["action"] == "b" and a["amount"] is not None]
            self.assertTrue(any(4000 <= x <= 6500 for x in raise_amts), f"missing 5-bet in acts={acts}")

        # Verify MultiwayLiveAgent (exact multi-stack preflop + 6max cash BP) plays unequal-stack raked 6-max cleanly
        agents = [
            MultiwayLiveAgent(name="mw_live", postflop_time_ms=250, num_threads=4, seed=21, preflop_mode="exact"),
            ScriptedAgent("tag", seed=22),
            ScriptedAgent("min_donker", seed=23),
            ScriptedAgent("over_3bettor", seed=24),
            ScriptedAgent("trap_slowplayer", seed=25),
            ScriptedAgent("call_station", seed=26),
        ]
        rep = run_arena(
            agents=agents,
            deals=1,
            stacks_bb=[100.0, 45.0, 135.0, 80.0, 100.0, 62.0],
            rake_pct=0.05,
            rake_cap_bb=3.0,
            rotate=True,
            seed=999,
            verbose=False,
        )
        self.assertEqual(rep["config"]["hands"], 6)
        self.assertEqual(sum(r["illegal_actions"] for r in rep["results"]), 0)

    # -------------------------------------------------------------- 7. Milestone 4 Texture/Blocker v2 + Fold-Down + Server-Max
    def test_m4_exact_hu_folddown_and_v2_buckets_integration(self) -> None:
        from preflop_hud.solver_v2 import DATA_DIR, SolverV2Server, find_best_blueprint

        bp, bkt = find_best_blueprint()
        self.assertIsNotNone(bp)
        self.assertIsNotNone(bkt)
        # If local_max 300bkt v2 blueprint exists, verify it pairs with buckets_300_v2.bkt
        loc_bp = os.path.join(DATA_DIR, "bp_n6_s100_cash_local_max_300bkt.bp")
        if os.path.isfile(loc_bp):
            self.assertIn("300bkt", os.path.basename(bp or ""))
            self.assertIn("buckets_300_v2.bkt", os.path.basename(bkt or ""))

        with SolverV2Server(blueprint_path=bp, buckets_file=bkt) as srv:
            # 3-way River where Seat 0 bets 12bb and Seat 1 folds -> Seat 2 faces HU vs Seat 0!
            res = srv.search({
                "board": "As7d2cKh4s",
                "starting_pot_bb": 20.0,
                "stacks_bb": [80.0, 60.0, 90.0],
                "ranges": [
                    "AA,KK,77,22,44,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,87s",
                    "AA,KK,QQ,JJ,TT,99,88,AKs,AQs,KQs,QJs,JTs",
                    "AA,KK,77,22,44,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,87s,AcAh",
                ],
                "actions": [{"kind": "bet", "to_bb": 12.0}, {"kind": "fold"}],
                "rake_pct": 0.05,
                "rake_cap_bb": 3.0,
                "hero_player": 2,
                "hero_combo": "AcAh",
                "time_budget_ms": 1200,
                "num_threads": 4,
            })
            self.assertEqual(res.get("player"), 2)
            self.assertEqual(len(res.get("carry_ranges") or []), 3)
            self.assertIsNotNone(res.get("exploit_pct"), "3-way river fold-down must dispatch to exact_hu")
            self.assertLess(float(res["exploit_pct"]), 0.5)
            acts = [a["kind"] for a in res.get("actions") or []]
            hfreqs = res.get("hero_freqs") or []
            self.assertIn("fold", acts)
            self.assertLess(float(hfreqs[acts.index("fold")]), 0.01)

    def test_m4_server_max_presets_and_launcher_ready(self) -> None:
        from preflop_hud.solver_v2 import ROOT, estimate

        for preset, max_live_gb in [
            ("6max_cash_local_max", 4.0),
            ("6max_cash_server_max", 18.0),
            ("8max_cash_server_max", 18.0),
            ("hu200_server_max", 2.0),
        ]:
            info = estimate(preset=preset)
            self.assertLessEqual(
                float(info["inference_ram_gb"]),
                max_live_gb,
                f"{preset} live RAM {info['inference_ram_gb']} GB exceeds {max_live_gb} GB",
            )
            self.assertGreater(int(info["total_nodes"]), 1000)

        self.assertTrue(os.path.isfile(os.path.join(ROOT, "scripts", "train_server_max.sh")))
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "scripts", "train_turn_valuenet_server.sh")))
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "docs", "SERVER_TRAINING.md")))

    def test_m5_turn_valuenet_flop_end_to_end_and_sla(self) -> None:
        import time
        from preflop_hud.solver_v2 import DATA_DIR, find_best_turn_net

        tvn = find_best_turn_net()
        if tvn is None:
            smoke = os.path.join(DATA_DIR, "turn_valuenet_smoke200.tvn")
            if os.path.isfile(smoke):
                tvn = smoke
            else:
                self.skipTest("No TurnValueNet (.tvn) file built yet")
        else:
            self.assertNotIn("smoke", os.path.basename(tvn).lower())

        with HU200Bot(
            flop_engine="valuenet",
            turn_net_path=tvn,
            flop_time_ms=2500,
            turn_time_ms=1000,
            river_time_ms=600,
            num_threads=4,
            seed=20261206,
        ) as bot:
            info = bot.start()
            self.assertTrue(info.get("turn_valuenet"))
            self.assertFalse(info.get("gtopen_flop"))

            holes = [
                (card_index("Qh"), card_index("Jh")),  # seat 0 = BB (OOP)
                (card_index("As"), card_index("Ks")),  # seat 1 = BTN (IP)
            ]
            board5 = [card_index(c) for c in ("Ad", "7c", "2s", "9h", "3d")]
            hand = NLHEHand(
                hand_id=505,
                num_players=2,
                stacks_init=[20000, 20000],
                holes=holes,
                board5=board5,
                bb_chips=100,
            )
            # BTN (seat 1) raises to 2.5bb, BB (seat 0) calls -> Flop Ad 7c 2s, BB checks -> BTN acts with AsKs!
            hand.apply("b", 250)
            hand.apply("c")
            hand.apply("k")
            self.assertEqual(hand.street, 1)
            self.assertEqual(hand.to_act, 1)

            t0 = time.perf_counter()
            resp_flop = hand.to_hu_service_response(1, hide_hole_cards=False)
            act_flop = bot.act(resp_flop)
            dt_flop = time.perf_counter() - t0
            self.assertLess(dt_flop, 5.0, f"M5 TurnValueNet Flop exceeded 5s SLA: {dt_flop:.2f}s")
            self.assertIn(act_flop["action"], {"k", "b"})

            # Public range policy query on the same Flop node should hit cache fast!
            acts, pol = bot.query_range_policy(
                hand.to_hu_service_response(1, hide_hole_cards=True),
                actor_pos="BTN",
                public_only=True,
            )
            self.assertGreaterEqual(len(acts), 2)
            self.assertEqual(pol.shape[0], 1326)
            self.assertAlmostEqual(float(pol[combo_idx_from_str("AsKs")].sum()), 1.0, places=3)

            # Check back Flop -> advance to Turn -> verify seamless Turn exact_hu takeover!
            hand.apply("k")
            self.assertEqual(hand.street, 2)
            resp_turn = hand.to_hu_service_response(0, hide_hole_cards=False)
            act_turn = bot.act(resp_turn)
            self.assertIn(act_turn["action"], {"k", "b"})

    def test_hud_wiring_m3_m4_m5_preflop_lib_and_turn_valuenet(self):
        """End-to-end HUD verification of all 3 wired upgrades:
          1. ExactPreflopLibrary in SolvedCharts (HU/6max cash + off-tree pseudo-harmonic sizing + 4-bets)
          2. Exported M4 6-max cash multiway `.npz` in SolverV2ChartStore (`CO.r/BTN.c>BB`)
          3. TurnValueNet HU Flop + exact_hu HU Turn primary routing in PostflopEngine (zero GTOpen GPU)
        """
        import time
        from preflop_hud import confidence
        from preflop_hud.postflop import PostflopEngine, build_ranges
        from preflop_hud.solved import SolvedCharts
        from preflop_hud.solver_v2 import find_best_turn_net

        sc = SolvedCharts()
        cash_r5 = {"mode": "cash", "icm_stage": None, "rake_pct": 5.0, "rake_cap": 3.0}
        cash_r0 = {"mode": "cash", "icm_stage": None, "rake_pct": 0.0, "rake_cap": 0.0}

        # 1a. HU 200bb off-tree open facing BB -> ExactPreflopLibrary (pseudo-harmonic sizing)
        hu_vs_open = {
            "type": "VS_OPEN",
            "eff_bb": 180.0,
            "n_players": 2,
            "hero_pos": "BB",
            "hero": {"bet": 1.0, "total": 180.0},
            "villain": {"pos": "BTN", "bet": 2.6, "total": 180.0},
            "raises": [{"pos": "BTN", "bet": 2.6, "total": 180.0}],
            "limpers": [],
            "dead": 0.0,
        }
        ch_hu, err_hu = sc.chart(hu_vs_open, cash_r0)
        self.assertIsNone(err_hu)
        self.assertIsNotNone(ch_hu)
        self.assertEqual(ch_hu["source"], "preflop_lib")
        self.assertEqual(confidence.rate(ch_hu, None, hu_vs_open)["level"], "solved")

        # 1b. 6-max 100bb cash RFI -> ExactPreflopLibrary
        cash6_rfi = {
            "type": "RFI",
            "eff_bb": 100.0,
            "n_players": 6,
            "hero_pos": "CO",
            "hero": {"bet": 0.0, "total": 100.0},
            "raises": [],
            "limpers": [],
            "dead": 0.0,
        }
        ch_6, err_6 = sc.chart(cash6_rfi, cash_r5)
        self.assertIsNone(err_6)
        self.assertEqual(ch_6["source"], "preflop_lib")
        self.assertEqual(confidence.rate(ch_6, None, cash6_rfi)["level"], "solved")

        # 2. 6-max 100bb 3-way multiway line (CO open, BTN call, BB acting) -> exported M4 solver_v2 .npz!
        mw6_spot = {
            "type": "VS_OPEN",
            "eff_bb": 100.0,
            "n_players": 6,
            "hero_pos": "BB",
            "hero": {"bet": 1.0, "total": 100.0},
            "villain": {"pos": "CO", "bet": 2.5, "total": 100.0},
            "raises": [{"pos": "CO", "bet": 2.5, "total": 100.0}],
            "limpers": [{"pos": "BTN", "bet": 2.5, "total": 100.0}],
            "line": [("CO", "r"), ("BTN", "c")],
            "dead": 0.0,
        }
        ch_mw, err_mw = sc.chart(mw6_spot, cash_r5)
        self.assertIsNone(err_mw)
        self.assertEqual(ch_mw["source"], "solver_v2")
        self.assertEqual(confidence.rate(ch_mw, None, mw6_spot)["level"], "solved")

        # 3. PostflopEngine: HU 200bb 4-bet pot -> ExactPreflopLibrary ranges + TurnValueNet Flop + exact_hu Turn!
        tvn = find_best_turn_net()
        if not tvn:
            self.skipTest("no TurnValueNet .tvn found")

        hand_flop = {
            "id": 909,
            "street": "flop",
            "hero": "AsKs",
            "hero_turn": True,
            "board": ["Ah", "7d", "2c"],
            "positions": {"0": "BTN", "1": "BB"},
            "in_hand": [0, 1],
            "notes": [],
            "start": {
                "preflop": {"stacks": {0: 200.0, 1: 200.0}, "pot": 1.5, "dead": 0.0},
                "flop": {"stacks": {0: 175.0, 1: 175.0}, "pot": 50.0},
            },
            "actions": [
                {"street": "preflop", "seat": 0, "pos": "BTN", "action": "raise", "to": 2.5},
                {"street": "preflop", "seat": 1, "pos": "BB", "action": "raise", "to": 10.0},
                {"street": "preflop", "seat": 0, "pos": "BTN", "action": "raise", "to": 25.0},
                {"street": "preflop", "seat": 1, "pos": "BB", "action": "call", "to": 25.0},
                {"street": "flop", "seat": 1, "pos": "BB", "action": "check", "to": 0.0},
            ],
        }
        rngs, why = build_ranges(hand_flop, sc.node, cash_r0)
        self.assertIsNone(why)
        self.assertIn("Exact Preflop Library", rngs["source"])

        eng = PostflopEngine(sc.node, v2_time_ms=3000)
        try:
            self.assertEqual(eng._hu_engine, "solver_v2")
            t0 = time.perf_counter()
            res = eng.advise(hand_flop, cash_r0)
            while res["postflop"]["status"] == "solving" and (time.perf_counter() - t0) < 12.0:
                time.sleep(0.1)
                res = eng.advise(hand_flop, cash_r0)
            self.assertEqual(res["postflop"]["status"], "ready", res["postflop"])
            pr = res["postflop"]["progress"]
            self.assertEqual(pr["engine"], "solver_v2")
            self.assertTrue(pr["turn_valuenet"])
            self.assertIsNone(eng._server)  # GPU GTOpen was NEVER started!
            self.assertIn("TurnValueNet", res["method"])
            self.assertEqual(confidence.rate(res)["level"], "solved")

            # Advance to Turn (BTN checks back Flop, BB checks Turn -> BTN acts on Turn via exact_hu!)
            hand_turn = dict(hand_flop)
            hand_turn["street"] = "turn"
            hand_turn["board"] = ["Ah", "7d", "2c", "9s"]
            hand_turn["start"] = dict(hand_flop["start"], turn={"stacks": {0: 175.0, 1: 175.0}, "pot": 50.0})
            hand_turn["actions"] = list(hand_flop["actions"]) + [
                {"street": "flop", "seat": 0, "pos": "BTN", "action": "check", "to": 0.0},
                {"street": "turn", "seat": 1, "pos": "BB", "action": "check", "to": 0.0},
            ]
            t1 = time.perf_counter()
            res_t = eng.advise(hand_turn, cash_r0)
            while res_t["postflop"]["status"] == "solving" and (time.perf_counter() - t1) < 12.0:
                time.sleep(0.1)
                res_t = eng.advise(hand_turn, cash_r0)
            self.assertEqual(res_t["postflop"]["status"], "ready", res_t["postflop"])
            prt = res_t["postflop"]["progress"]
            self.assertEqual(prt["engine"], "solver_v2")
            self.assertTrue(prt["exact_hu"])
            self.assertFalse(prt["turn_valuenet"])
            self.assertEqual(confidence.rate(res_t)["level"], "solved")
        finally:
            eng.close()

        # Config override `hu_engine="gtopen"` must still route HU back to GTOpen cleanly!
        eng_gto = PostflopEngine(sc.node, hu_engine="gtopen")
        self.assertEqual(eng_gto._hu_engine, "gtopen")
        eng_gto.close()


if __name__ == "__main__":
    unittest.main()
