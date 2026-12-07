"""Unit & integration tests for the GTO Wizard Benchmark runner and 200bb HU bot."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.gtopen_flop import (
    GtopenFlopSolver,
    _apply_off_tree,
    _build_tier_request,
    _off_tree_flop_additions,
    FLOP_TIERS,
    soft_carry_update_dict,
)
from benchmarks.gtowizard_eval import BaselineAgent, _mean_se_bb100, run_benchmark
from benchmarks.hu_bot import HU200Bot, _allow_oop_donk, _clamp_legal_act, parse_action_history
from preflop_hud.multiway import card_index
from preflop_hud.solver_v2 import SolverV2Server


class FakeResearcherClient:
    """Deterministic fake GTO Wizard Researcher API playing a 4-street HU 200BB hand."""

    def __init__(self):
        self.submitted: list[tuple[int, dict]] = []
        self._hand_seq = 0
        self._step = 0

    def create_hand(self, game_name: str = "HUNL 200BB") -> dict:
        self._hand_seq += 1
        self._step = 0
        return {
            "hand_id": 1000 + self._hand_seq,
            "game": {
                "game_id": 1,
                "game_name": game_name,
                "game_format": "HUNL",
                "starting_stack": 20000.0,
                "blinds": [50.0, 100.0],
                "stack_reset_per_hand": True,
            },
            "game_state": {
                "street": "preflop",
                "common_pot": 0.0,
                "total_pot": 150.0,
                "board_cards": "",
                "is_hand_over": False,
                "players": [
                    {"name": "Hero", "stack": 19950.0, "position": "SB", "hole_cards": "AhKh"},
                    {"name": "GTO Wizard", "stack": 19900.0, "position": "BB", "hole_cards": None},
                ],
                "legal_actions": ["f", "c", "b"],
                "raise_range": {"min": 200.0, "max": 20000.0},
                "action_history": [],
                "has_gto_wizard_folded": False,
                "winnings": None,
                "aivat_score": None,
            },
        }

    def act(self, hand_id: int, payload: dict) -> dict:
        self.submitted.append((hand_id, payload))
        self._step += 1
        game = {
            "game_id": 1,
            "game_name": "HUNL 200BB",
            "game_format": "HUNL",
            "starting_stack": 20000.0,
            "blinds": [50.0, 100.0],
            "stack_reset_per_hand": True,
        }
        # Step 1: after preflop raise/call -> flop facing BB check
        if self._step == 1:
            return {
                "hand_id": hand_id,
                "game": game,
                "game_state": {
                    "street": "flop",
                    "common_pot": 500.0,
                    "total_pot": 500.0,
                    "board_cards": "Kd9h4c",
                    "is_hand_over": False,
                    "players": [
                        {"name": "Hero", "stack": 19750.0, "position": "SB", "hole_cards": "AhKh"},
                        {"name": "GTO Wizard", "stack": 19750.0, "position": "BB", "hole_cards": None},
                    ],
                    "legal_actions": ["k", "b"],
                    "raise_range": {"min": 100.0, "max": 19750.0},
                    "action_history": ["b250", "c", "_", "k"],
                    "has_gto_wizard_folded": False,
                    "winnings": None,
                    "aivat_score": None,
                },
            }
        # Step 2: after flop action -> turn facing BB check
        if self._step == 2:
            return {
                "hand_id": hand_id,
                "game": game,
                "game_state": {
                    "street": "turn",
                    "common_pot": 1200.0,
                    "total_pot": 1200.0,
                    "board_cards": "Kd9h4c2s",
                    "is_hand_over": False,
                    "players": [
                        {"name": "Hero", "stack": 19400.0, "position": "SB", "hole_cards": "AhKh"},
                        {"name": "GTO Wizard", "stack": 19400.0, "position": "BB", "hole_cards": None},
                    ],
                    "legal_actions": ["k", "b"],
                    "raise_range": {"min": 100.0, "max": 19400.0},
                    "action_history": ["b250", "c", "_", "k", "b350", "c", "_", "k"],
                    "has_gto_wizard_folded": False,
                    "winnings": None,
                    "aivat_score": None,
                },
            }
        # Step 3: after turn action -> river facing BB bet 600
        if self._step == 3:
            return {
                "hand_id": hand_id,
                "game": game,
                "game_state": {
                    "street": "river",
                    "common_pot": 1200.0,
                    "total_pot": 1800.0,
                    "board_cards": "Kd9h4c2s7d",
                    "is_hand_over": False,
                    "players": [
                        {"name": "Hero", "stack": 19400.0, "position": "SB", "hole_cards": "AhKh"},
                        {"name": "GTO Wizard", "stack": 18800.0, "position": "BB", "hole_cards": None},
                    ],
                    "legal_actions": ["f", "c", "b"],
                    "raise_range": {"min": 1200.0, "max": 19400.0},
                    "action_history": ["b250", "c", "_", "k", "b350", "c", "_", "k", "k", "_", "b600"],
                    "has_gto_wizard_folded": False,
                    "winnings": None,
                    "aivat_score": None,
                },
            }
        # Step 4: hand ends with winnings + AIVAT score
        return {
            "hand_id": hand_id,
            "game": game,
            "game_state": {
                "street": "river",
                "common_pot": 2400.0,
                "total_pot": 2400.0,
                "board_cards": "Kd9h4c2s7d",
                "is_hand_over": True,
                "players": [
                    {"name": "GTO Wizard", "stack": 18800.0, "position": "BB", "hole_cards": "QdJd"},
                    {"name": "Hero", "stack": 21200.0, "position": "SB", "hole_cards": "AhKh"},
                ],
                "legal_actions": [],
                "raise_range": None,
                "action_history": ["b250", "c", "_", "k", "b350", "c", "_", "k", "k", "_", "b600", "c"],
                "has_gto_wizard_folded": False,
                "winnings": 1200.0,
                "aivat_score": 450.0,
            },
        }


class TestGtoWizardEval(unittest.TestCase):
    def test_parse_action_history_exact_pots_and_stacks(self):
        hist = ["b250", "b1000", "c", "_", "k", "b700", "c", "_", "b1500", "c", "_", "k"]
        p = parse_action_history(hist, starting_stack=20000.0, blinds=[50.0, 100.0])
        self.assertEqual(p["bb_chips"], 100.0)
        self.assertAlmostEqual(p["start_pots"]["flop"], 20.0)
        self.assertEqual(p["start_stacks"]["flop"], [190.0, 190.0])
        self.assertAlmostEqual(p["start_pots"]["turn"], 34.0)
        self.assertEqual(p["start_stacks"]["turn"], [183.0, 183.0])
        self.assertAlmostEqual(p["start_pots"]["river"], 64.0)
        self.assertEqual(p["start_stacks"]["river"], [168.0, 168.0])
        self.assertEqual(p["obs"]["flop"], [
            {"kind": "check", "to_bb": 0.0},
            {"kind": "bet", "to_bb": 7.0},
            {"kind": "call", "to_bb": 7.0},
        ])
        self.assertEqual(p["obs"]["river"], [{"kind": "check", "to_bb": 0.0}])

    def test_clamp_legal_act_enforces_bounds(self):
        # Clamps below min and above max
        a1 = _clamp_legal_act("bet", 0.5, ["k", "b"], {"min": 100.0, "max": 20000.0}, 100.0)
        self.assertEqual(a1, {"action": "b", "amount": 100})
        a2 = _clamp_legal_act("raise", 250.0, ["f", "c", "b"], {"min": 600.0, "max": 19500.0}, 100.0)
        self.assertEqual(a2, {"action": "b", "amount": 19500})
        a3 = _clamp_legal_act("allin", 0.0, ["f", "c", "b"], {"min": 600.0, "max": 19500.0}, 100.0)
        self.assertEqual(a3, {"action": "b", "amount": 19500})
        # Illegal raise falls back to call
        a4 = _clamp_legal_act("raise", 10.0, ["f", "c"], None, 100.0)
        self.assertEqual(a4, {"action": "c", "amount": None})
        # Illegal fold falls back to check
        a5 = _clamp_legal_act("fold", 0.0, ["k", "b"], {"min": 100.0, "max": 1000.0}, 100.0)
        self.assertEqual(a5, {"action": "k", "amount": None})

    def test_allow_oop_donk_rules_and_bb_srp_check(self):
        # SRP, limped, 4-bet by BTN -> OOP (BB) is NOT preflop aggressor -> no flop donk
        self.assertFalse(_allow_oop_donk([("BTN", "r", 2.5), ("BB", "c", 2.5)]))
        self.assertFalse(_allow_oop_donk([("BTN", "c", 1.0), ("BB", "k", 1.0)]))
        self.assertFalse(_allow_oop_donk([("BTN", "r", 2.5), ("BB", "r", 10.0), ("BTN", "r", 25.0), ("BB", "c", 25.0)]))
        # 3-bet by BB, limp-iso by BB, 5-bet by BB -> BB IS preflop aggressor -> allow OOP c-bet
        self.assertTrue(_allow_oop_donk([("BTN", "r", 2.5), ("BB", "r", 10.0), ("BTN", "c", 10.0)]))
        self.assertTrue(_allow_oop_donk([("BTN", "c", 1.0), ("BB", "r", 3.5), ("BTN", "c", 3.5)]))
        self.assertTrue(_allow_oop_donk([
            ("BTN", "r", 2.5), ("BB", "r", 10.0), ("BTN", "r", 25.0), ("BB", "r", 62.5), ("BTN", "c", 62.5)
        ]))

        # BB acting first on an unopened SRP flop immediately checks without calling the solver
        class FailServer:
            def search(self, _req):
                raise AssertionError("solver should not be called for BB unopened SRP flop check")

        bot = HU200Bot(server=FailServer())
        srp_resp = {
            "hand_id": 9999,
            "game": {"starting_stack": 20000.0, "blinds": [50.0, 100.0]},
            "game_state": {
                "street": "flop",
                "board_cards": "2cAhQh",
                "is_hand_over": False,
                "players": [
                    {"name": "Hero", "position": "BB", "hole_cards": "Qc6h"},
                    {"name": "GTO Wizard", "position": "SB", "hole_cards": None},
                ],
                "legal_actions": ["k", "b"],
                "raise_range": {"min": 100.0, "max": 19725.0},
                "action_history": ["b275", "c", "_"],
            },
        }
        self.assertEqual(bot.act(srp_resp), {"action": "k", "amount": None})

        parsed_srp = parse_action_history(["b275", "c", "_"], 20000.0, [50.0, 100.0])
        req_srp = bot._build_v2_req("flop", "2cAhQh", parsed_srp, ["AA", "KK"], 0, "Qc6h", 1000)
        self.assertIs(req_srp["allow_oop_donk"], False)

        parsed_3b = parse_action_history(["b275", "b1100", "c", "_"], 20000.0, [50.0, 100.0])
        req_3b = bot._build_v2_req("flop", "2cAhQh", parsed_3b, ["AA", "KK"], 0, "Qc6h", 1000)
        self.assertIs(req_3b["allow_oop_donk"], True)

    def test_mean_se_bb100(self):
        m, se = _mean_se_bb100([10.0, -2.0, 4.0, 0.0])
        self.assertAlmostEqual(m, 300.0)
        self.assertGreater(se, 0.0)

    def test_end_to_end_hu200_bot_and_runner_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = os.path.join(td, "eval.jsonl")
            with SolverV2Server(blueprint_path=None) as srv:
                bot = HU200Bot(
                    flop_time_ms=250,
                    carry_time_ms=250,
                    turn_time_ms=600,
                    river_time_ms=600,
                    num_threads=4,
                    server=srv,
                )
                client = FakeResearcherClient()
                summary = run_benchmark(bot, client, num_hands=2, out_jsonl=log_path, verbose=False)
                self.assertEqual(summary["hands_ok"], 2)
                self.assertEqual(summary["hands_failed"], 0)
                self.assertAlmostEqual(summary["raw_bb_per_100"], 1200.0)
                self.assertAlmostEqual(summary["aivat_bb_per_100"], 450.0)
                # 4 decisions per hand x 2 hands = 8 legal actions submitted
                self.assertEqual(len(client.submitted), 8)
                for _hid, req in client.submitted:
                    self.assertIn(req["action"], ("f", "k", "c", "b"))
                    if req["action"] == "b":
                        self.assertIsInstance(req["amount"], int)
                    else:
                        self.assertIsNone(req["amount"])
                with open(log_path, "r", encoding="utf-8") as f:
                    rows = [json.loads(line) for line in f]
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0]["aivat_bb"], 4.5)
                self.assertEqual(rows[0]["hero_pos"], "SB")
                self.assertEqual(rows[0]["hole_cards"], "AhKh")
                self.assertEqual(rows[0]["villain_cards"], "QdJd")

        # Baseline agent sanity
        base_client = FakeResearcherClient()
        s2 = run_benchmark(BaselineAgent("check_call"), base_client, num_hands=1, verbose=False)
        self.assertEqual(s2["hands_ok"], 1)

    def test_serve_tree_reuse_cache_hit(self):
        with SolverV2Server(blueprint_path=None) as srv:
            base = {
                "board": "Kh9h4c2s7d",
                "starting_pot_bb": 20.0,
                "stacks_bb": [80.0, 80.0],
                "ranges": ["KK,99,44,KQs,QJs,Ah5h", "AA,KK,QQ,AKs,KQs,AhJh"],
                "hero_player": 0,
                "hero_combo": "KdQd",
                "time_budget_ms": 1000,
                "num_threads": 2,
            }
            r1 = srv.search(dict(base, actions=[]))
            self.assertFalse(r1["cache_hit"])
            r2 = srv.search(dict(base, actions=[{"kind": "check"}, {"kind": "bet", "to_bb": 15.0}]))
            self.assertTrue(r2["cache_hit"])
            self.assertIsNotNone(r2.get("hero_freqs"))
            r3 = srv.search(dict(base, actions=[
                {"kind": "check"}, {"kind": "bet", "to_bb": 15.0}, {"kind": "call", "to_bb": 15.0}
            ]))
            self.assertTrue(r3["cache_hit"])
            self.assertTrue(r3["street_ended"])

    def test_gtopen_flop_vram_tiering_offtree_and_tree_reuse(self):
        # 1. Off-tree flop donk injection when allow_oop_donk=False + exact GTOpen max_raises counting:
        #    bet + raise + 3-bet = 2 raises (fits max_raises=2); 4-bet = 3 raises (bumps to max_raises=3).
        req_srp = _build_tier_request("2cAhQh", 5.5, 197.25, "AA,KK", "AA,KK", False, FLOP_TIERS[2])
        self.assertEqual(req_srp["oop"][0]["bet"], "")
        extra3, raises3 = _off_tree_flop_additions(
            req_srp,
            [
                {"kind": "bet", "to_bb": 2.0},     # OOP donk (not a raise)
                {"kind": "raise", "to_bb": 6.5},   # IP raise #1
                {"kind": "raise", "to_bb": 18.0},  # OOP 3-bet (raise #2 -> fits max_raises=2!)
            ],
        )
        self.assertEqual(raises3, 2)
        self.assertIn((0, "bet"), extra3)
        patched3 = _apply_off_tree(req_srp, extra3, raises3)
        self.assertEqual(patched3["max_raises"], 2)
        self.assertTrue(patched3["oop"][0]["bet"])

        extra4, raises4 = _off_tree_flop_additions(
            req_srp,
            [
                {"kind": "bet", "to_bb": 2.0},
                {"kind": "raise", "to_bb": 6.5},
                {"kind": "raise", "to_bb": 18.0},
                {"kind": "raise", "to_bb": 45.0},  # IP 4-bet (raise #3 > max_raises=2 -> bump to 3)
            ],
        )
        self.assertEqual(raises4, 3)
        self.assertEqual(_apply_off_tree(req_srp, extra4, raises4)["max_raises"], 3)

        # 2. Soft Bayesian carry continuity, polarization, and trembling-hand trap retention
        prior = {f"c{i}": 1.0 for i in range(100)}
        nxt = {"c0": 0.75, "c1": 0.75}
        blended = soft_carry_update_dict(prior, nxt)
        pol_frac = (blended["c0"] + blended["c1"]) / sum(blended.values())
        self.assertGreater(pol_frac, 0.90)
        self.assertGreater(blended["c50"], 0.0)

        # Normal 50% action keeps ~98% mass on Bayes-selected combos, retains ~2% trap weight
        # on in-prior p=0 combos, and never hallucinates combos absent from prior.
        nxt_norm = {f"c{i}": 1.0 for i in range(50)}
        b_norm = soft_carry_update_dict(prior, nxt_norm)
        self.assertGreater(b_norm["c75"], 0.0)
        self.assertLess(b_norm["c75"], b_norm["c0"] * 0.03)
        self.assertNotIn("c_absent", b_norm)

        # 3. Fake GTOpen API: Tier 1 exceeds VRAM -> auto-drops to Tier 2, solves once,
        #    and reuses the solved tree across Flop act -> Flop carry (0 extra solves).
        c_ah, c_kh = card_index("Ah"), card_index("Kh")
        c_qd, c_jd = card_index("Qd"), card_index("Jd")
        spot_calls = []
        solve_calls = []

        def fake_gtopen_api(path, body=None):
            if path == "/api/spot":
                spot_calls.append(body)
                # Multi-bet flop tiers ("25 67 125", "33 75") -> simulate 8000 MB (> 4500 MB cap)
                vram = 8000.0 if len(body["ip"][0]["bet"].split()) > 1 else 3400.0
                return {"nodes": 180000, "vram_mb": vram}
            if path == "/api/solve":
                solve_calls.append(body)
                return {"ok": True}
            if path == "/api/status":
                return {"state": "done", "iteration": 60, "exploit_pct": 0.34, "gpu": True}
            if path == "/api/node":
                idxs = tuple(s["index"] for s in body["path"])
                p0_root = [{"combo": "QdJd", "c1": c_qd, "c2": c_jd, "weight": 1.0, "reach": 1.0, "strategy": [1.0]}]
                p1_root = [{"combo": "AhKh", "c1": c_ah, "c2": c_kh, "weight": 1.0, "reach": 1.0, "strategy": [0.25, 0.75], "evs": [30.0, 35.0]}]
                if idxs == ():
                    return {
                        "node_type": "action", "player": 0, "pot": 50.0,
                        "actions": [{"label": "Check", "kind": "check", "amount": 0.0}],
                        "players": [{"hands": p0_root}, {"hands": p1_root}],
                    }
                if idxs == (0,):
                    return {
                        "node_type": "action", "player": 1, "pot": 50.0,
                        "actions": [
                            {"label": "Check", "kind": "check", "amount": 0.0},
                            {"label": "Bet 16.5 (33%)", "kind": "bet", "amount": 16.5},
                        ],
                        "players": [{"hands": p0_root}, {"hands": p1_root}],
                    }
                if idxs == (0, 1):
                    p0_def = [{"combo": "QdJd", "c1": c_qd, "c2": c_jd, "weight": 1.0, "reach": 1.0, "strategy": [0.2, 0.8]}]
                    return {
                        "node_type": "action", "player": 0, "pot": 66.5,
                        "actions": [
                            {"label": "Fold", "kind": "fold", "amount": 0.0},
                            {"label": "Call", "kind": "call", "amount": 16.5},
                        ],
                        "players": [{"hands": p0_def}, {"hands": p1_root}],
                    }
                return {
                    "node_type": "chance", "pot": 83.0, "actions": [],
                    "players": [{"hands": p0_root}, {"hands": p1_root}],
                }
            raise AssertionError(f"unexpected path {path}")

        fs = GtopenFlopSolver(vram_cap_mb=4500, api=fake_gtopen_api)
        # Flop action (IP facing BB check)
        r1 = fs.search_flop("Kd9h4c", 5.0, 197.5, "QdJd", "AhKh", False, [{"kind": "check", "to_bb": 0.0}], 1, "AhKh")
        self.assertIsNotNone(r1)
        self.assertEqual(r1["engine"], "gtopen_gpu")
        self.assertEqual(r1["tier"], "std_1bet_tr")
        self.assertFalse(r1["cache_hit"])
        self.assertEqual(len(spot_calls), 3)  # Tier 0 & Tier 1 skipped (>4500MB), Tier 2 accepted
        self.assertEqual(len(solve_calls), 1)
        self.assertAlmostEqual(r1["hero_freqs"][1], 0.75)

        # Flop -> Turn carry on on-tree line (check, bet 1.65, call 1.65) -> instant cache hit!
        r2 = fs.search_flop(
            "Kd9h4c", 5.0, 197.5, "QdJd", "AhKh", False,
            [{"kind": "check", "to_bb": 0.0}, {"kind": "bet", "to_bb": 1.65}, {"kind": "call", "to_bb": 1.65}],
            1, "AhKh",
        )
        self.assertIsNotNone(r2)
        self.assertTrue(r2["cache_hit"])
        self.assertTrue(r2["street_ended"])
        self.assertEqual(len(solve_calls), 1)  # Zero extra solves!
        self.assertEqual(fs.stats["gpu_solves"], 1)
        self.assertEqual(fs.stats["cache_hits"], 1)

        # Facing a Flop 3-bet (raises_seen >= 2) automatically tightens target_exploit_pct to <= 0.15
        # and raises max_iterations >= 500 instead of reusing the looser 0.45% root solve.
        fs._ensure_solved(
            "Kd9h4c", 5.0, 197.5, "QdJd", "AhKh", False,
            [
                {"kind": "check", "to_bb": 0.0},
                {"kind": "bet", "to_bb": 1.65},
                {"kind": "raise", "to_bb": 6.0},
                {"kind": "raise", "to_bb": 15.0},
            ],
        )
        self.assertEqual(len(solve_calls), 2)
        self.assertLessEqual(solve_calls[-1]["target_exploit_pct"], 0.15)
        self.assertGreaterEqual(solve_calls[-1]["max_iterations"], 500)

    def test_multi_sizing_preflop_matching_and_sizing(self):
        """Verify HU200Bot routes distinct open sizes (2.25 vs 2.75bb) and 3-bet sizes (4x vs 5x)
        to distinct blueprint nodes, tracks distinct ranges, and emits exact blueprint amounts."""
        bot = HU200Bot(flop_engine="v2", server=None)
        ones = [1.0] * 169
        zeros = [0.0] * 169
        # Fake multi-sizing preflop tree matching solver_v2 hu200_multi export format
        bot._cfg = {"preflop_commit_frac": 0.40}
        bot._preflop_lines = {
            "L:>BTN": {
                "actions": ["fold", "call", "raise", "raise"],
                "amounts_bb": [0.0, 1.0, 2.25, 2.75],
                "tokens": ["f", "c", "r225", "r275"],
                "facing": 1.0,
                "strategy": [zeros, zeros, zeros, ones],  # Always picks 2.75bb open
            },
            "L:BTN.r225>BB": {
                "actions": ["fold", "call", "raise", "raise"],
                "amounts_bb": [0.0, 2.25, 9.0, 11.25],
                "tokens": ["f", "c", "r900", "r1125"],
                "facing": 2.25,
                "strategy": [zeros, zeros, ones, zeros],  # Always picks 4x (9.0bb) vs 2.25bb
            },
            "L:BTN.r275>BB": {
                "actions": ["fold", "call", "raise", "raise"],
                "amounts_bb": [0.0, 2.75, 11.0, 13.75],
                "tokens": ["f", "c", "r1100", "r1375"],
                "facing": 2.75,
                "strategy": [zeros, zeros, zeros, ones],  # Always picks 5x (13.75bb) vs 2.75bb
            },
        }
        # 1. BTN opens -> emits exact 2.75bb (275 chips)
        p0 = parse_action_history([], 20000.0, [50.0, 100.0])
        a_open = bot._act_preflop("AsKs", "BTN", p0, ["f", "c", "b"], {"min": 200, "max": 20000})
        self.assertEqual(a_open, {"action": "b", "amount": 275})

        # 2. BB facing 2.25bb open routes to L:BTN.r225>BB -> emits 9.0bb (900 chips)
        p225 = parse_action_history(["b225"], 20000.0, [50.0, 100.0])
        k225, _ = bot._preflop_key_and_ranges(p225["pre_steps"], next_pos="BB")
        self.assertEqual(k225, "L:BTN.r225>BB")
        a_3b_225 = bot._act_preflop("AsKs", "BB", p225, ["f", "c", "b"], {"min": 350, "max": 20000})
        self.assertEqual(a_3b_225, {"action": "b", "amount": 900})

        # 3. BB facing 2.75bb open routes to L:BTN.r275>BB -> emits 13.75bb (1375 chips)
        p275 = parse_action_history(["b275"], 20000.0, [50.0, 100.0])
        k275, _ = bot._preflop_key_and_ranges(p275["pre_steps"], next_pos="BB")
        self.assertEqual(k275, "L:BTN.r275>BB")
        a_3b_275 = bot._act_preflop("AsKs", "BB", p275, ["f", "c", "b"], {"min": 450, "max": 20000})
        self.assertEqual(a_3b_275, {"action": "b", "amount": 1375})


if __name__ == "__main__":
    unittest.main()
