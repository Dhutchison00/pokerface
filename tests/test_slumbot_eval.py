"""Unit tests for the Slumbot HUNL 200BB API adapter (`benchmarks/slumbot_eval.py`)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from benchmarks.gtowizard_eval import BaselineAgent
from benchmarks.hu_bot import parse_action_history
from benchmarks.slumbot_eval import (
    BIG_BLIND,
    SMALL_BLIND,
    STACK_SIZE,
    bot_act_to_slumbot_incr,
    parse_slumbot_action,
    run_benchmark,
    slumbot_to_bot_resp,
)


class TestSlumbotProtocol(unittest.TestCase):
    def test_preflop_open_and_limp_option(self):
        p0 = parse_slumbot_action("")
        self.assertEqual(p0["street"], "preflop")
        self.assertEqual(p0["pos"], 1)  # SB acts first preflop
        self.assertEqual(p0["legal_actions"], ["f", "c", "b"])
        self.assertEqual(p0["raise_range"], {"min": 200, "max": STACK_SIZE})

        # SB limps -> BB gets check/raise option (no fold/call!)
        p1 = parse_slumbot_action("c")
        self.assertEqual(p1["street"], "preflop")
        self.assertEqual(p1["pos"], 0)
        self.assertEqual(p1["legal_actions"], ["k", "b"])
        self.assertEqual(p1["raise_range"], {"min": 200, "max": STACK_SIZE})

        # SB opens 250 -> BB min 3-bet is 250 + (250 - 100) = 400
        p2 = parse_slumbot_action("b250")
        self.assertEqual(p2["street"], "preflop")
        self.assertEqual(p2["pos"], 0)
        self.assertEqual(p2["legal_actions"], ["f", "c", "b"])
        self.assertEqual(p2["raise_range"], {"min": 400, "max": STACK_SIZE})

        # SB shoves all-in 20000 -> BB can only fold or call (no raise!)
        p_allin = parse_slumbot_action("b20000")
        self.assertEqual(p_allin["legal_actions"], ["f", "c"])
        self.assertIsNone(p_allin["raise_range"])

    def test_postflop_street_total_and_min_raise(self):
        # Preflop b200c/ -> flop open
        pf = parse_slumbot_action("b200c/")
        self.assertEqual(pf["street"], "flop")
        self.assertEqual(pf["pos"], 0)  # BB acts first postflop
        self.assertEqual(pf["prev_total"], 200)
        self.assertEqual(pf["remaining"], 19_800)
        self.assertEqual(pf["legal_actions"], ["k", "b"])
        self.assertEqual(pf["raise_range"], {"min": 100, "max": 19_800})

        # Without trailing '/' works identically
        pf_noslash = parse_slumbot_action("b200c")
        self.assertEqual(pf_noslash["street"], "flop")
        self.assertEqual(pf_noslash["pos"], 0)
        self.assertEqual(pf_noslash["remaining"], 19_800)

        # Flop BB bets 100, SB raises to 400 -> BB faces 400, last_bet_size=300, min reraise=700
        p_xr = parse_slumbot_action("b200c/b100b400")
        self.assertEqual(p_xr["street"], "flop")
        self.assertEqual(p_xr["pos"], 0)
        self.assertEqual(p_xr["legal_actions"], ["f", "c", "b"])
        self.assertEqual(p_xr["raise_range"], {"min": 700, "max": 19_800})
        self.assertEqual(p_xr["action_history"], ["b200", "c", "_", "b100", "b400"])

        # Turn after b200c/b100b400c/ -> prev_total = 600, remaining = 19,400
        pt = parse_slumbot_action("b200c/b100b400c/")
        self.assertEqual(pt["street"], "turn")
        self.assertEqual(pt["pos"], 0)
        self.assertEqual(pt["prev_total"], 600)
        self.assertEqual(pt["remaining"], 19_400)

        # Compatibility with HU200Bot's `parse_action_history`
        hu = parse_action_history(pt["action_history"], STACK_SIZE, [SMALL_BLIND, BIG_BLIND])
        self.assertAlmostEqual(hu["start_pots"]["flop"], 4.0)
        self.assertAlmostEqual(hu["start_pots"]["turn"], 12.0)
        self.assertAlmostEqual(hu["start_stacks"]["turn"][0], 194.0)
        self.assertAlmostEqual(hu["start_stacks"]["turn"][1], 194.0)

    def test_terminal_and_river_showdown(self):
        p_fold = parse_slumbot_action("b200f")
        self.assertTrue(p_fold["hand_over"])
        self.assertEqual(p_fold["pos"], -1)

        p_riv = parse_slumbot_action("b200c/b100b400c/kb1200c/kk")
        self.assertTrue(p_riv["hand_over"])
        self.assertEqual(p_riv["street"], "river")
        self.assertEqual(p_riv["pos"], -1)

    def test_bot_resp_and_clamping(self):
        slum = {
            "action": "b250c/kb200",
            "client_pos": 0,
            "hole_cards": ["Ah", "Kd"],
            "board": ["As", "7c", "2d"],
        }
        parsed = parse_slumbot_action(slum["action"])
        resp = slumbot_to_bot_resp(7, slum, parsed)
        self.assertEqual(resp["hand_id"], 7)
        self.assertEqual(resp["game_state"]["street"], "flop")
        self.assertEqual(resp["game_state"]["board_cards"], "As7c2d")
        self.assertEqual(resp["game_state"]["players"][0]["position"], "BB")
        self.assertEqual(resp["game_state"]["players"][0]["hole_cards"], "AhKd")
        # Raise below min (400) gets clamped to 400; above max (19750) clamped to 19750
        self.assertEqual(bot_act_to_slumbot_incr({"action": "b", "amount": 250}, parsed), "b400")
        self.assertEqual(bot_act_to_slumbot_incr({"action": "b", "amount": 99999}, parsed), "b19750")
        # Illegal fold facing check maps to check
        p_chk = parse_slumbot_action("b250c/")
        self.assertEqual(bot_act_to_slumbot_incr({"action": "f", "amount": None}, p_chk), "k")

    def test_mocked_benchmark_and_resume(self):
        class FakeSlumbotClient:
            def __init__(self):
                self.token = "tok-1"
                self.h = 0
                self.step = 0

            def login(self):
                return None

            def new_hand(self):
                self.h += 1
                self.step = 0
                if self.h % 2 == 1:
                    return {
                        "action": "b200",
                        "client_pos": 0,
                        "hole_cards": ["As", "Ks"],
                        "board": [],
                        "token": self.token,
                    }
                return {
                    "action": "",
                    "client_pos": 1,
                    "hole_cards": ["Qd", "Jc"],
                    "board": [],
                    "token": self.token,
                }

            def act(self, incr):
                self.step += 1
                if self.h % 2 == 1:
                    if self.step == 1:
                        return {
                            "old_action": "b200",
                            "action": "b200c/",
                            "client_pos": 0,
                            "hole_cards": ["As", "Ks"],
                            "board": ["Ah", "7d", "2c"],
                        }
                    return {
                        "old_action": "b200c/",
                        "action": "b200c/kk/kk/kk",
                        "client_pos": 0,
                        "hole_cards": ["As", "Ks"],
                        "bot_hole_cards": ["9s", "8s"],
                        "board": ["Ah", "7d", "2c", "5h", "3s"],
                        "winnings": 200,
                        "baseline_winnings": 150,
                    }
                return {
                    "old_action": "",
                    "action": "ck/kk/kk/kk",
                    "client_pos": 1,
                    "hole_cards": ["Qd", "Jc"],
                    "bot_hole_cards": ["Kc", "Tc"],
                    "board": ["Qh", "6d", "4c", "2s", "9d"],
                    "winnings": 100,
                    "baseline_winnings": 50,
                }

        with tempfile.TemporaryDirectory() as td:
            out_path = os.path.join(td, "slumbot_test.jsonl")
            client = FakeSlumbotClient()
            s1 = run_benchmark(BaselineAgent("check_call"), client, num_hands=2, out_jsonl=out_path, verbose=False)
            self.assertEqual(s1["hands_ok"], 2)
            self.assertAlmostEqual(s1["raw_bb_per_100"], 150.0, places=2)

            # Resume up to 4 hands
            s2 = run_benchmark(
                BaselineAgent("check_call"), client, num_hands=4, out_jsonl=out_path, resume=True, verbose=False
            )
            self.assertEqual(s2["hands_ok"], 4)
            self.assertEqual(s2["hands_new"], 2)
            with open(out_path, encoding="utf-8") as f:
                lines = [json.loads(l) for l in f if l.strip()]
            self.assertEqual(len(lines), 4)


if __name__ == "__main__":
    unittest.main()
