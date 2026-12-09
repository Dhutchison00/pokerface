"""Unit tests for benchmarks/pokerbench_eval.py."""
from __future__ import annotations

import unittest

from benchmarks.pokerbench_eval import (
    PokerBenchEvaluator,
    parse_postflop_label,
    parse_postflop_row,
    parse_preflop_label,
    parse_preflop_line,
    select_stratified_postflop_indices,
    snap_to_available_moves,
)


class TestPokerBenchParsers(unittest.TestCase):
    def test_preflop_label_parsing(self) -> None:
        self.assertEqual(parse_preflop_label("fold"), ("fold", 0.0))
        self.assertEqual(parse_preflop_label("call"), ("call", 0.0))
        self.assertEqual(parse_preflop_label("check"), ("check", 0.0))
        self.assertEqual(parse_preflop_label("3.0bb"), ("raise", 3.0))
        self.assertEqual(parse_preflop_label("allin"), ("raise", 100.0))
        self.assertEqual(parse_preflop_label("raise 14.0"), ("raise", 14.0))

    def test_postflop_label_parsing(self) -> None:
        self.assertEqual(parse_postflop_label("Check"), ("check", 0.0))
        self.assertEqual(parse_postflop_label("Fold"), ("fold", 0.0))
        self.assertEqual(parse_postflop_label("Call"), ("call", 0.0))
        self.assertEqual(parse_postflop_label("Bet 24"), ("bet", 24.0))
        self.assertEqual(parse_postflop_label("Raise 29"), ("raise", 29.0))

    def test_parse_preflop_line_complex(self) -> None:
        pf = parse_preflop_line("UTG/2.0bb/BTN/call/SB/13.0bb/BB/allin/UTG/fold/BTN/fold")
        self.assertEqual(pf["high_bet_bb"], 100.0)
        self.assertTrue(pf["has_allin"])
        self.assertEqual(pf["num_raises"], 3)
        self.assertEqual(pf["last_aggressor"], "BB")
        self.assertAlmostEqual(pf["pot_bb"], 2.0 + 2.0 + 13.0 + 100.0)
        self.assertEqual(pf["folded"], {"UTG", "BTN"})

    def test_parse_postflop_row_river(self) -> None:
        row = {
            "preflop_action": "HJ/2.0bb/BB/call",
            "board_flop": "Ks7h2d",
            "board_turn": "Jc",
            "board_river": "7c",
            "aggressor_position": "OOP",
            "postflop_action": "OOP_CHECK/IP_CHECK/dealcards/Jc/OOP_CHECK/IP_BET_5/OOP_RAISE_14/IP_CALL/dealcards/7c/OOP_CHECK",
            "evaluation_at": "River",
            "available_moves": "['Check', 'Bet 24']",
            "pot_size": "32",
            "hero_position": "IP",
            "holding": "8h8c",
            "correct_decision": "Check",
        }
        parsed = parse_postflop_row(row)
        self.assertEqual(parsed["oop_pos"], "BB")
        self.assertEqual(parsed["ip_pos"], "HJ")
        self.assertFalse(parsed["oop_was_pf_agg"])
        self.assertEqual(parsed["hero_player"], 1)
        self.assertAlmostEqual(parsed["start_pots"]["flop"], 4.5)
        self.assertAlmostEqual(parsed["start_pots"]["turn"], 4.5)
        self.assertAlmostEqual(parsed["start_pots"]["river"], 32.5)
        self.assertAlmostEqual(parsed["start_stacks"]["river"][0], 84.0)
        self.assertAlmostEqual(parsed["start_stacks"]["river"][1], 84.0)
        self.assertEqual(parsed["facing_bb"], 0.0)

    def test_parse_postflop_row_sb_vs_bb_and_first_raise(self) -> None:
        row = {
            "preflop_action": "SB/3.0bb/BB/call",
            "board_flop": "AhKh2d",
            "board_turn": "5c",
            "board_river": "9s",
            "aggressor_position": "OOP",
            "postflop_action": "OOP_CHECK/IP_RAISE_97",
            "evaluation_at": "Flop",
            "available_moves": "['Fold', 'Call']",
            "pot_size": "103",
            "hero_position": "OOP",
            "holding": "AcKd",
            "correct_decision": "Call",
        }
        parsed = parse_postflop_row(row)
        self.assertEqual(parsed["oop_pos"], "SB")
        self.assertEqual(parsed["ip_pos"], "BB")
        self.assertTrue(parsed["oop_was_pf_agg"])
        self.assertEqual(parsed["obs"]["flop"][1]["kind"], "allin")
        self.assertAlmostEqual(parsed["facing_bb"], 97.0)

    def test_snap_to_available_moves(self) -> None:
        self.assertEqual(snap_to_available_moves("raise", 2.5, ["2.0bb", "fold"], is_preflop=True), "2.0bb")
        self.assertEqual(snap_to_available_moves("bet", 20.0, ["Check", "Bet 24"], is_preflop=False), "Bet 24")
        self.assertEqual(snap_to_available_moves("raise", 40.0, ["Fold", "Call", "Raise 29"], is_preflop=False), "Raise 29")

    def test_stratified_selection_preserves_count_and_streets(self) -> None:
        rows = (
            [{"evaluation_at": "Flop", "correct_decision": "Check"}] * 100
            + [{"evaluation_at": "Turn", "correct_decision": "Call"}] * 400
            + [{"evaluation_at": "River", "correct_decision": "Fold"}] * 500
        )
        idxs = select_stratified_postflop_indices(rows, 100)
        self.assertEqual(len(idxs), 100)
        self.assertEqual(len(set(idxs)), 100)
        streets = [rows[i]["evaluation_at"] for i in idxs]
        self.assertEqual(streets.count("Flop"), 10)
        self.assertEqual(streets.count("Turn"), 40)
        self.assertEqual(streets.count("River"), 50)


class TestPokerBenchPreflopEvalSmoke(unittest.TestCase):
    def test_preflop_premium_call_and_rfi(self) -> None:
        with PokerBenchEvaluator(load_postflop_server=False) as ev:
            # Premium KK facing all-in -> call
            r_kk = {
                "prev_line": "UTG/2.0bb/BTN/call/SB/13.0bb/BB/allin/UTG/fold/BTN/fold",
                "hero_pos": "SB",
                "hero_holding": "KdKc",
                "correct_decision": "call",
                "num_players": "2",
                "num_bets": "4",
                "available_moves": "['call', 'fold']",
                "pot_size": "117.0",
            }
            out_kk = ev.eval_preflop_row(0, r_kk)
            self.assertEqual(out_kk["pred_cat"], "call")
            self.assertTrue(out_kk["aa"])

            # Unopened BTN with KsTs -> raise
            r_btn = {
                "prev_line": "",
                "hero_pos": "BTN",
                "hero_holding": "KsTs",
                "correct_decision": "2.5bb",
                "num_players": "1",
                "num_bets": "0",
                "available_moves": "['2.5bb', 'fold']",
                "pot_size": "1.5",
            }
            out_btn = ev.eval_preflop_row(1, r_btn)
            self.assertEqual(out_btn["pred_cat"], "raise")
            self.assertTrue(out_btn["aa"])

            # SB limp -> BB option with 72o -> check
            r_bvb = {
                "prev_line": "SB/call",
                "hero_pos": "BB",
                "hero_holding": "7d2c",
                "correct_decision": "check",
                "num_players": "2",
                "num_bets": "0",
                "available_moves": "['5.0bb', '3.0bb', 'check', 'fold']",
                "pot_size": "2.0",
            }
            out_bvb = ev.eval_preflop_row(2, r_bvb)
            self.assertEqual(out_bvb["pred_cat"], "check")
            self.assertTrue(out_bvb["aa"])


if __name__ == "__main__":
    unittest.main()
