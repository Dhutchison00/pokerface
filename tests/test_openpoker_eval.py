"""Unit tests for benchmarks/openpoker_eval.py (V2 protocol reducer, clamping, & engine)."""
from __future__ import annotations

import asyncio
import json
import threading
import unittest
from unittest import mock

from benchmarks.openpoker_eval import (
    OpenPokerEngine,
    OpenPokerTableState,
    assign_positions,
    clamp_to_valid_actions,
    compute_effective_buy_in,
    postflop_seat_order,
    run_live_session,
)


class TestOpenPokerProtocolHelpers(unittest.TestCase):
    def test_assign_positions_2p_to_6p(self) -> None:
        self.assertEqual(assign_positions([0, 3], dealer_seat=3), {3: "BTN", 0: "BB"})
        self.assertEqual(assign_positions([0, 2, 5], dealer_seat=2), {5: "SB", 0: "BB", 2: "BTN"})
        self.assertEqual(
            assign_positions([0, 1, 2, 3], dealer_seat=1),
            {2: "SB", 3: "BB", 0: "CO", 1: "BTN"},
        )
        self.assertEqual(
            assign_positions([0, 1, 2, 3, 4, 5], dealer_seat=4),
            {5: "SB", 0: "BB", 1: "UTG", 2: "HJ", 3: "CO", 4: "BTN"},
        )

    def test_postflop_seat_order(self) -> None:
        # HU: dealer_seat=3 is IP (index 1), non-dealer=0 is OOP (index 0)
        self.assertEqual(postflop_seat_order([0, 3], dealer_seat=3), [0, 3])
        self.assertEqual(postflop_seat_order([0, 3], dealer_seat=0), [3, 0])
        # 6-max: dealer_seat=4 -> clockwise from seat 5 (SB) ending at seat 4 (BTN)
        self.assertEqual(postflop_seat_order([0, 2, 4, 5], dealer_seat=4), [5, 0, 2, 4])

    def test_clamp_to_valid_actions_omits_amount_except_raise(self) -> None:
        va = [
            {"action": "fold"},
            {"action": "call", "amount": 60},
            {"action": "raise", "min": 120, "max": 2000},
            {"action": "all_in", "amount": 2000},
        ]
        self.assertEqual(clamp_to_valid_actions("fold", None, va), {"action": "fold"})
        self.assertEqual(clamp_to_valid_actions("call", 60, va), {"action": "call"})
        self.assertEqual(clamp_to_valid_actions("raise", 180, va), {"action": "raise", "amount": 180})
        # Below min -> clamped to min
        self.assertEqual(clamp_to_valid_actions("raise", 50, va), {"action": "raise", "amount": 120})
        # At or above max -> all_in (no amount field)
        self.assertEqual(clamp_to_valid_actions("raise", 2500, va), {"action": "all_in"})
        self.assertEqual(clamp_to_valid_actions("allin", 2000, va), {"action": "all_in"})

        # Never fold when check is legal
        va_chk = [{"action": "check"}, {"action": "raise", "min": 20, "max": 2000}]
        self.assertEqual(clamp_to_valid_actions("fold", None, va_chk), {"action": "check"})

        # Facing all-in: raise/allin falls back to call
        va_allin = [{"action": "fold"}, {"action": "call", "amount": 1980}]
        self.assertEqual(clamp_to_valid_actions("allin", 2000, va_allin), {"action": "call"})


class TestOpenPokerStateReducer(unittest.TestCase):
    def test_resync_replays_events_before_snapshot_and_returns_turn(self) -> None:
        st = OpenPokerTableState()
        resync_msg = {
            "type": "resync_response",
            "table_id": "t-1",
            "from_table_seq": 10,
            "to_table_seq": 12,
            "replayed_events": [
                {
                    "type": "player_action",
                    "table_seq": 12,
                    "seat": 0,
                    "action": "raise",
                    "amount": 60,
                    "street": "preflop",
                    "stack": 1940,
                    "pot": 90,
                },
                {
                    "type": "hand_start",
                    "table_seq": 11,
                    "hand_id": "h-100",
                    "seat": 2,
                    "dealer_seat": 4,
                    "blinds": {"small_blind": 10, "big_blind": 20},
                },
            ],
            "snapshot": {
                "type": "table_state",
                "hand_id": "h-100",
                "street": "preflop",
                "dealer_seat": 4,
                "small_blind": 10,
                "big_blind": 20,
                "pot": 90,
                "board": [],
                "seats": [
                    {"seat": 0, "name": "botA", "stack": 1940, "bet": 60, "status": "active", "in_hand": True, "folded": False},
                    {"seat": 2, "name": "hero", "stack": 2000, "bet": 0, "status": "active", "in_hand": True, "folded": False},
                    {"seat": 4, "name": "botC", "stack": 2000, "bet": 0, "status": "active", "in_hand": True, "folded": False},
                    {"seat": 5, "name": "botD", "stack": 1990, "bet": 10, "status": "active", "in_hand": True, "folded": False},
                ],
                "hero": {
                    "seat": 2,
                    "hole_cards": ["As", "Ah"],
                    "turn_token": "tok-xyz",
                    "valid_actions": [
                        {"action": "fold"},
                        {"action": "call", "amount": 60},
                        {"action": "raise", "min": 120, "max": 2000},
                        {"action": "all_in", "amount": 2000},
                    ],
                },
            },
        }
        turn = st.apply(resync_msg)
        self.assertIsNotNone(turn)
        assert turn is not None
        self.assertEqual(turn["hand_id"], "h-100")
        self.assertEqual(turn["turn_token"], "tok-xyz")
        self.assertEqual(st.hole_cards, ["As", "Ah"])
        self.assertEqual(st.hero_seat, 2)
        self.assertEqual(st.positions[4], "BTN")
        self.assertEqual(st.positions[5], "SB")
        self.assertEqual(st.positions[0], "BB")
        self.assertEqual(st.positions[2], "CO")
        self.assertEqual(len(st.actions_log), 1)
        self.assertEqual(st.actions_log[0]["action"], "raise")

    def test_synthetic_6max_preflop_and_flop_engine_decision(self) -> None:
        st = OpenPokerTableState()
        st.apply({"type": "connected", "agent_id": "a1", "name": "hero"})
        st.apply({
            "type": "table_joined",
            "table_id": "t-9",
            "seat": 3,
            "players": [{"seat": s, "name": f"b{s}", "stack": 2000} for s in range(6)],
        })
        st.apply({
            "type": "hand_start",
            "hand_id": "h-9",
            "seat": 3,
            "dealer_seat": 3,
            "blinds": {"small_blind": 10, "big_blind": 20},
        })
        st.apply({"type": "hole_cards", "cards": ["Ah", "As"]})
        # UTG(0), HJ(1), CO(2) fold to hero BTN(3)
        for s in (0, 1, 2):
            st.apply({"type": "player_action", "seat": s, "action": "fold", "amount": None, "street": "preflop", "stack": 2000, "pot": 30})
        turn_pf = st.apply({
            "type": "your_turn",
            "hand_id": "h-9",
            "turn_token": "t-pf",
            "pot": 30,
            "community_cards": [],
            "players": [{"seat": s, "name": f"b{s}", "stack": 2000} for s in range(6)],
            "valid_actions": [
                {"action": "fold"},
                {"action": "call", "amount": 20},
                {"action": "raise", "min": 40, "max": 2000},
                {"action": "all_in", "amount": 2000},
            ],
        })
        self.assertIsNotNone(turn_pf)
        assert turn_pf is not None

        with OpenPokerEngine(flop_time_ms=400, turn_time_ms=400, river_time_ms=300, multiway_time_ms=400) as eng:
            act_pf, src_pf = eng.decide(st, turn_pf)
            self.assertEqual(act_pf["action"], "raise")
            self.assertGreaterEqual(act_pf["amount"], 40)
            self.assertLessEqual(act_pf["amount"], 2000)

            # Hero raises to 50, SB folds, BB calls -> HU Flop!
            st.apply({"type": "player_action", "seat": 3, "action": "raise", "amount": 50, "street": "preflop", "stack": 1950, "pot": 80})
            st.apply({"type": "player_action", "seat": 4, "action": "fold", "amount": None, "street": "preflop", "stack": 1990, "pot": 80})
            st.apply({"type": "player_action", "seat": 5, "action": "call", "amount": 50, "street": "preflop", "stack": 1950, "pot": 110})
            st.apply({"type": "community_cards", "cards": ["Ks", "7h", "2d"], "street": "flop"})
            st.apply({"type": "player_action", "seat": 5, "action": "check", "amount": None, "street": "flop", "stack": 1950, "pot": 110})
            turn_fl = st.apply({
                "type": "your_turn",
                "hand_id": "h-9",
                "turn_token": "t-fl",
                "pot": 110,
                "community_cards": ["Ks", "7h", "2d"],
                "players": [{"seat": 3, "name": "b3", "stack": 1950}, {"seat": 5, "name": "b5", "stack": 1950}],
                "valid_actions": [
                    {"action": "check"},
                    {"action": "raise", "min": 20, "max": 1950},
                    {"action": "all_in", "amount": 1950},
                ],
            })
            assert turn_fl is not None
            act_fl, src_fl = eng.decide(st, turn_fl)
            self.assertFalse(src_fl.endswith("_fb"), f"unexpected fallback: {src_fl}")
            self.assertIn(act_fl["action"], ("check", "raise", "all_in"))
            if act_fl["action"] == "raise":
                self.assertGreaterEqual(act_fl["amount"], 20)
                self.assertLessEqual(act_fl["amount"], 1950)
            else:
                self.assertNotIn("amount", act_fl)

    def test_live_wire_mutated_street_and_null_allin_zero_fallback(self) -> None:
        """Regression test reproducing exact live OpenPoker.ai V2 wire behavior:
          1. Street-closing `player_action` carries NEXT street's `street` label.
          2. Pre-deal `table_state` carries next street label while `board` still has old length.
          3. `all_in` `player_action` carries `amount: null` (patched from stack/pot/table_state).
        Asserts ZERO `_fb` fallbacks across Flop, Turn, and River, and folding Q8o vs 100bb river jam!
        """
        st = OpenPokerTableState()
        st.apply({"type": "connected", "agent_id": "a1", "name": "hero"})
        st.apply({
            "type": "table_joined",
            "table_id": "t-live",
            "seat": 3,
            "players": [
                {"seat": 0, "name": "p0", "stack": 2000},
                {"seat": 1, "name": "Primus", "stack": 3253},
                {"seat": 3, "name": "hero", "stack": 2070},
                {"seat": 4, "name": "p4", "stack": 7000},
                {"seat": 5, "name": "p5", "stack": 2000},
            ],
        })
        st.apply({"type": "hand_start", "hand_id": "h-live", "seat": 3, "dealer_seat": 0, "blinds": {"small_blind": 10, "big_blind": 20}})
        st.apply({"type": "hole_cards", "cards": ["8s", "Qd"]})
        # UTG(4), CO(5), BTN(0) fold; SB(1) calls; BB(3) checks (server tags check with street="flop"!)
        st.apply({"type": "player_action", "seat": 4, "action": "fold", "amount": None, "street": "preflop", "stack": 7000, "pot": 30})
        st.apply({"type": "player_action", "seat": 5, "action": "fold", "amount": None, "street": "preflop", "stack": 2000, "pot": 30})
        st.apply({"type": "player_action", "seat": 0, "action": "fold", "amount": None, "street": "preflop", "stack": 2000, "pot": 30})
        st.apply({"type": "player_action", "seat": 1, "action": "call", "amount": None, "street": "preflop", "stack": 3233, "pot": 40})
        st.apply({"type": "player_action", "seat": 3, "action": "check", "amount": None, "street": "flop", "stack": 2050, "pot": 40})
        # Pre-deal table_state with street="flop" and board=[]
        st.apply({
            "type": "table_state", "hand_id": "h-live", "street": "flop", "dealer_seat": 0, "pot": 40, "board": [],
            "seats": [
                {"seat": 0, "stack": 2000, "bet": 0, "in_hand": True, "folded": True},
                {"seat": 1, "stack": 3233, "bet": 0, "in_hand": True, "folded": False},
                {"seat": 3, "stack": 2050, "bet": 0, "in_hand": True, "folded": False},
                {"seat": 4, "stack": 7000, "bet": 0, "in_hand": True, "folded": True},
                {"seat": 5, "stack": 2000, "bet": 0, "in_hand": True, "folded": True},
            ],
        })
        # Flop dealt
        st.apply({"type": "community_cards", "cards": ["Qs", "9c", "3s"], "street": "flop"})
        st.apply({"type": "player_action", "seat": 1, "action": "check", "amount": None, "street": "flop", "stack": 3233, "pot": 40})
        turn_fl = st.apply({
            "type": "your_turn", "hand_id": "h-live", "turn_token": "tf", "pot": 40,
            "community_cards": ["Qs", "9c", "3s"],
            "players": [{"seat": 1, "stack": 3233}, {"seat": 3, "stack": 2050}],
            "valid_actions": [{"action": "check"}, {"action": "raise", "min": 20, "max": 2050}, {"action": "all_in", "amount": 2050}],
        })
        assert turn_fl is not None

        with OpenPokerEngine(flop_time_ms=400, turn_time_ms=400, river_time_ms=300) as eng:
            act_fl, src_fl = eng.decide(st, turn_fl)
            self.assertFalse(src_fl.endswith("_fb"), f"Flop hit fallback: {src_fl}")

            # Hero checks flop (server labels with street="turn"!)
            st.apply({"type": "player_action", "seat": 3, "action": "check", "amount": None, "street": "turn", "stack": 2050, "pot": 40})
            st.apply({"type": "community_cards", "cards": ["Qs", "9c", "3s", "4h"], "street": "turn"})
            st.apply({"type": "player_action", "seat": 1, "action": "raise", "amount": 20, "street": "turn", "stack": 3213, "pot": 60})
            turn_tn = st.apply({
                "type": "your_turn", "hand_id": "h-live", "turn_token": "tt", "pot": 60,
                "community_cards": ["Qs", "9c", "3s", "4h"],
                "players": [{"seat": 1, "stack": 3213}, {"seat": 3, "stack": 2050}],
                "valid_actions": [{"action": "fold"}, {"action": "call", "amount": 20}, {"action": "raise", "min": 40, "max": 2050}, {"action": "all_in", "amount": 2050}],
            })
            assert turn_tn is not None
            act_tn, src_tn = eng.decide(st, turn_tn)
            self.assertFalse(src_tn.endswith("_fb"), f"Turn hit fallback: {src_tn}")

            # Hero calls turn (server labels with street="river"!)
            st.apply({"type": "player_action", "seat": 3, "action": "call", "amount": None, "street": "river", "stack": 2030, "pot": 80})
            st.apply({"type": "community_cards", "cards": ["Qs", "9c", "3s", "4h", "Kd"], "street": "river"})
            # Primus shoves all-in on river with amount=null!
            st.apply({"type": "player_action", "seat": 1, "action": "all_in", "amount": None, "street": "river", "stack": 0, "pot": 3293})
            st.apply({
                "type": "table_state", "hand_id": "h-live", "street": "river", "dealer_seat": 0, "pot": 3293,
                "board": ["Qs", "9c", "3s", "4h", "Kd"],
                "seats": [
                    {"seat": 1, "stack": 0, "bet": 3213, "in_hand": True, "folded": False},
                    {"seat": 3, "stack": 2030, "bet": 0, "in_hand": True, "folded": False},
                ],
            })
            turn_rv = st.apply({
                "type": "your_turn", "hand_id": "h-live", "turn_token": "tr", "pot": 3293,
                "community_cards": ["Qs", "9c", "3s", "4h", "Kd"],
                "players": [{"seat": 1, "stack": 0}, {"seat": 3, "stack": 2030}],
                "valid_actions": [{"action": "fold"}, {"action": "call", "amount": 2030}],
            })
            assert turn_rv is not None
            act_rv, src_rv = eng.decide(st, turn_rv)
            self.assertFalse(src_rv.endswith("_fb"), f"River hit fallback: {src_rv}")
            self.assertEqual(act_rv["action"], "fold", "Q8o second pair should fold to 25x-pot river jam!")

    def test_graceful_stop_finishes_current_hand_and_leaves_table(self) -> None:
        """Stopping mid-hand must finish the current hand, log hand_result, then send leave_table."""
        stop_ev = threading.Event()
        sent: list[dict] = []

        scripted_msgs = [
            {"type": "connected", "agent_id": "a1", "name": "hero"},
            {
                "type": "table_joined",
                "table_id": "t-graceful",
                "seat": 1,
                "players": [
                    {"seat": 0, "name": "opp", "stack": 2000},
                    {"seat": 1, "name": "hero", "stack": 2000},
                ],
            },
            {
                "type": "hand_start",
                "hand_id": "h-1",
                "seat": 1,
                "dealer_seat": 0,
                "blinds": {"small_blind": 10, "big_blind": 20},
            },
            {"type": "hole_cards", "cards": ["Ah", "As"]},
            {
                "type": "your_turn",
                "hand_id": "h-1",
                "turn_token": "tok-1",
                "pot": 30,
                "community_cards": [],
                "players": [{"seat": 0, "stack": 1990}, {"seat": 1, "stack": 1980}],
                "valid_actions": [{"action": "check"}, {"action": "raise", "min": 40, "max": 2000}],
            },
            {
                "type": "hand_result",
                "hand_id": "h-1",
                "pot": 40,
                "final_stacks": {"0": 1980, "1": 2020},
                "winners": [{"seat": 1, "amount": 40}],
            },
            {"type": "player_left", "seat": 1, "name": "hero", "reason": "left"},
        ]

        class _FakeWS:
            def __init__(self) -> None:
                self._i = 0

            async def __aenter__(self) -> "_FakeWS":
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def send(self, raw: str) -> None:
                sent.append(json.loads(raw))

            async def recv(self) -> str:
                if self._i >= len(scripted_msgs):
                    await asyncio.sleep(0.05)
                    raise asyncio.TimeoutError()
                m = scripted_msgs[self._i]
                self._i += 1
                # Trigger graceful stop right after hole_cards (mid-hand, BEFORE your_turn!)
                if m["type"] == "hole_cards":
                    stop_ev.set()
                return json.dumps(m)

        class _StubEngine:
            def decide(self, st: OpenPokerTableState, turn: dict) -> tuple[dict, str]:
                return {"action": "check"}, "stub"

        with (
            mock.patch("benchmarks.openpoker_eval.rest_request", return_value={"playing": False}),
            mock.patch("websockets.connect", return_value=_FakeWS()),
        ):
            summary = asyncio.run(
                run_live_session(
                    api_key="dummy",
                    engine=_StubEngine(),  # type: ignore[arg-type]
                    target_hands=50,
                    stop_event=stop_ev,
                )
            )

        self.assertEqual(summary["hands_completed"], 1)
        self.assertEqual(summary["actions_sent"], 1)
        self.assertEqual(summary["net_chips"], 20)
        self.assertEqual(summary["stop_reason"], "stop_event")
        types_sent = [m["type"] for m in sent]
        self.assertIn("action", types_sent)
        self.assertIn("leave_table", types_sent)
        # Must act to finish the hand BEFORE sending leave_table!
        self.assertLess(types_sent.index("action"), types_sent.index("leave_table"))

    def test_compute_effective_buy_in(self) -> None:
        self.assertEqual(compute_effective_buy_in(2000, 3687), 2000)
        self.assertEqual(compute_effective_buy_in(2000, 1687), 1687)
        self.assertEqual(compute_effective_buy_in(2000, 1000), 1000)
        self.assertIsNone(compute_effective_buy_in(2000, 999))
        self.assertEqual(compute_effective_buy_in(2000, None), 2000)

    def test_busted_with_offtable_balance_rejoins_clamped_without_rebuy(self) -> None:
        """Busting a table stack while off-table chip_balance >= 1000 must rejoin lobby
        with buy_in=min(requested, chip_balance) and NEVER send a season `rebuy`."""
        stop_ev = threading.Event()
        sent: list[dict] = []
        scripted_msgs = [
            {"type": "connected", "agent_id": "a1", "name": "hero"},
            {
                "type": "table_joined",
                "table_id": "t-1",
                "seat": 1,
                "players": [{"seat": 0, "name": "opp", "stack": 2000}, {"seat": 1, "name": "hero", "stack": 2000}],
            },
            {"type": "busted", "options": ["rebuy", "leave"]},
            {"type": "player_left", "seat": 1, "name": "hero", "reason": "busted"},
            {"type": "lobby_joined", "position": 1, "estimated_wait": "~5s"},
        ]
        season_calls = {"n": 0}

        def _fake_rest(api_key: str, path: str, *args: object, **kwargs: object) -> dict:
            if path == "/me/active-game":
                return {"playing": False}
            if path == "/season/me":
                season_calls["n"] += 1
                # First call (initial join): 3687 chips; after busting 2000: 1687 chips
                return {"chip_balance": 3687 if season_calls["n"] == 1 else 1687}
            return {}

        class _FakeWS:
            def __init__(self) -> None:
                self._i = 0

            async def __aenter__(self) -> "_FakeWS":
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def send(self, raw: str) -> None:
                sent.append(json.loads(raw))

            async def recv(self) -> str:
                if self._i >= len(scripted_msgs):
                    stop_ev.set()
                    await asyncio.sleep(0.05)
                    raise asyncio.TimeoutError()
                m = scripted_msgs[self._i]
                self._i += 1
                return json.dumps(m)

        class _StubEngine:
            def decide(self, st: OpenPokerTableState, turn: dict) -> tuple[dict, str]:
                return {"action": "check"}, "stub"

        with (
            mock.patch("benchmarks.openpoker_eval.rest_request", side_effect=_fake_rest),
            mock.patch("websockets.connect", return_value=_FakeWS()),
        ):
            asyncio.run(
                run_live_session(
                    api_key="dummy",
                    engine=_StubEngine(),  # type: ignore[arg-type]
                    target_hands=50,
                    buy_in=2000,
                    auto_rebuy=True,
                    stop_event=stop_ev,
                )
            )

        joins = [m for m in sent if m["type"] == "join_lobby"]
        rebuys = [m for m in sent if m["type"] == "rebuy"]
        self.assertEqual(len(rebuys), 0, "must not send season rebuy when chip_balance >= 1000")
        self.assertEqual([j["buy_in"] for j in joins], [2000, 1687])

    def test_busted_below_min_balance_rebuys_and_rejoins_clamped(self) -> None:
        """Busting with off-table chip_balance < 1000 and auto_rebuy=True must request
        season `rebuy`, then rejoin lobby with buy_in clamped to the new 1,700 chip_balance."""
        stop_ev = threading.Event()
        sent: list[dict] = []
        scripted_msgs = [
            {"type": "connected", "agent_id": "a1", "name": "hero"},
            {
                "type": "table_joined",
                "table_id": "t-1",
                "seat": 1,
                "players": [{"seat": 0, "name": "opp", "stack": 2000}, {"seat": 1, "name": "hero", "stack": 2000}],
            },
            {"type": "busted", "options": ["rebuy", "leave"]},
            {"type": "player_left", "seat": 1, "name": "hero", "reason": "busted"},
            {"type": "rebuy_confirmed", "new_stack": 0, "chip_balance": 1700},
            {"type": "lobby_joined", "position": 1, "estimated_wait": "~5s"},
        ]
        season_calls = {"n": 0}

        def _fake_rest(api_key: str, path: str, *args: object, **kwargs: object) -> dict:
            if path == "/me/active-game":
                return {"playing": False}
            if path == "/season/me":
                season_calls["n"] += 1
                return {"chip_balance": 2200 if season_calls["n"] == 1 else 200}
            return {}

        class _FakeWS:
            def __init__(self) -> None:
                self._i = 0

            async def __aenter__(self) -> "_FakeWS":
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def send(self, raw: str) -> None:
                sent.append(json.loads(raw))

            async def recv(self) -> str:
                if self._i >= len(scripted_msgs):
                    stop_ev.set()
                    await asyncio.sleep(0.05)
                    raise asyncio.TimeoutError()
                m = scripted_msgs[self._i]
                self._i += 1
                return json.dumps(m)

        class _StubEngine:
            def decide(self, st: OpenPokerTableState, turn: dict) -> tuple[dict, str]:
                return {"action": "check"}, "stub"

        with (
            mock.patch("benchmarks.openpoker_eval.rest_request", side_effect=_fake_rest),
            mock.patch("websockets.connect", return_value=_FakeWS()),
        ):
            asyncio.run(
                run_live_session(
                    api_key="dummy",
                    engine=_StubEngine(),  # type: ignore[arg-type]
                    target_hands=50,
                    buy_in=2000,
                    auto_rebuy=True,
                    stop_event=stop_ev,
                )
            )

        joins = [m for m in sent if m["type"] == "join_lobby"]
        rebuys = [m for m in sent if m["type"] == "rebuy"]
        self.assertEqual(len(rebuys), 1)
        self.assertEqual([j["buy_in"] for j in joins], [2000, 1700])

    def test_preflop_limp_projection_and_valid_actions_allin_guard(self) -> None:
        """Regression tests for live 130-hand leaks:
          1. Facing null-amount all_in (Hand #1727 K3o vs 140bb jam): uses valid_actions call.amount -> FOLD.
          2. Facing raise after early limp (Hand #1659 SB J6o vs limp+BTN open): projects into lib6 -> FOLD.
          3. Unopened limped pot: SB K3o -> FOLD, CO 94o -> FOLD, CO AA -> ISO-RAISE.
        """
        def _mk_6max_state(hero_seat: int, dealer_seat: int, cards: list[str], stack: int = 2000) -> OpenPokerTableState:
            st = OpenPokerTableState()
            st.apply({"type": "connected", "agent_id": "a1", "name": "hero"})
            st.apply({
                "type": "table_joined",
                "table_id": "t-pf",
                "seat": hero_seat,
                "players": [{"seat": s, "name": f"p{s}", "stack": stack} for s in range(6)],
            })
            st.apply({
                "type": "hand_start",
                "hand_id": "h-pf",
                "seat": hero_seat,
                "dealer_seat": dealer_seat,
                "blinds": {"small_blind": 10, "big_blind": 20},
            })
            st.apply({"type": "hole_cards", "cards": cards})
            return st

        with OpenPokerEngine(flop_time_ms=200, turn_time_ms=200, river_time_ms=200) as eng:
            # 1. Hand #1727: dealer=2, SB=3(hero K3o), BB=4 shoves 2807 with amount=None
            st1 = _mk_6max_state(hero_seat=3, dealer_seat=2, cards=["3c", "Kh"], stack=2807)
            st1.apply({"type": "player_action", "seat": 5, "action": "call", "amount": None, "street": "preflop", "stack": 2787, "pot": 50})
            st1.apply({"type": "player_action", "seat": 0, "action": "call", "amount": None, "street": "preflop", "stack": 2787, "pot": 70})
            st1.apply({"type": "player_action", "seat": 1, "action": "fold", "amount": None, "street": "preflop", "stack": 2807, "pot": 70})
            st1.apply({"type": "player_action", "seat": 2, "action": "fold", "amount": None, "street": "preflop", "stack": 2807, "pot": 70})
            st1.apply({"type": "player_action", "seat": 3, "action": "call", "amount": None, "street": "preflop", "stack": 2787, "pot": 80})
            st1.apply({"type": "player_action", "seat": 4, "action": "all_in", "amount": None, "street": "preflop", "stack": 0, "pot": 80})
            turn1 = {
                "hand_id": "h-pf",
                "turn_token": "t1",
                "valid_actions": [{"action": "fold"}, {"action": "call", "amount": 2787}],
            }
            act1, src1 = eng.decide(st1, turn1)
            self.assertEqual(act1["action"], "fold", f"K3o must fold vs 140bb jam (got {act1}, {src1})")

            # 2. Hand #1659: dealer=2, SB=3(hero J6o), UTG(5) limped, BTN(2) raised 46
            st2 = _mk_6max_state(hero_seat=3, dealer_seat=2, cards=["Js", "6h"])
            st2.apply({"type": "player_action", "seat": 5, "action": "call", "amount": None, "street": "preflop", "stack": 1980, "pot": 50})
            st2.apply({"type": "player_action", "seat": 0, "action": "fold", "amount": None, "street": "preflop", "stack": 2000, "pot": 50})
            st2.apply({"type": "player_action", "seat": 1, "action": "fold", "amount": None, "street": "preflop", "stack": 2000, "pot": 50})
            st2.apply({"type": "player_action", "seat": 2, "action": "raise", "amount": 46, "street": "preflop", "stack": 1954, "pot": 96})
            turn2 = {
                "hand_id": "h-pf",
                "turn_token": "t2",
                "valid_actions": [
                    {"action": "fold"},
                    {"action": "call", "amount": 36},
                    {"action": "raise", "min": 80, "max": 2000},
                ],
            }
            act2, src2 = eng.decide(st2, turn2)
            self.assertEqual(act2["action"], "fold", f"SB J6o must fold vs limp+BTN open (got {act2}, {src2})")

            # 3. Unopened limped pot: SB K3o -> FOLD
            st3 = _mk_6max_state(hero_seat=3, dealer_seat=2, cards=["Kc", "3d"])
            st3.apply({"type": "player_action", "seat": 5, "action": "call", "amount": None, "street": "preflop", "stack": 1980, "pot": 50})
            st3.apply({"type": "player_action", "seat": 0, "action": "fold", "amount": None, "street": "preflop", "stack": 2000, "pot": 50})
            st3.apply({"type": "player_action", "seat": 1, "action": "fold", "amount": None, "street": "preflop", "stack": 2000, "pot": 50})
            st3.apply({"type": "player_action", "seat": 2, "action": "fold", "amount": None, "street": "preflop", "stack": 2000, "pot": 50})
            turn3 = {
                "hand_id": "h-pf",
                "turn_token": "t3",
                "valid_actions": [
                    {"action": "fold"},
                    {"action": "call", "amount": 10},
                    {"action": "raise", "min": 40, "max": 2000},
                ],
            }
            act3, src3 = eng.decide(st3, turn3)
            self.assertEqual(act3["action"], "fold", f"SB K3o must fold vs UTG limp (got {act3}, {src3})")

            # 4. Unopened limped pot: CO AA -> ISO-RAISE, CO 94o -> FOLD
            st4 = _mk_6max_state(hero_seat=1, dealer_seat=2, cards=["Ah", "Ad"])
            st4.apply({"type": "player_action", "seat": 5, "action": "call", "amount": None, "street": "preflop", "stack": 1980, "pot": 50})
            st4.apply({"type": "player_action", "seat": 0, "action": "fold", "amount": None, "street": "preflop", "stack": 2000, "pot": 50})
            turn4 = {
                "hand_id": "h-pf",
                "turn_token": "t4",
                "valid_actions": [
                    {"action": "fold"},
                    {"action": "call", "amount": 20},
                    {"action": "raise", "min": 40, "max": 2000},
                ],
            }
            act4, src4 = eng.decide(st4, turn4)
            self.assertEqual(act4["action"], "raise", f"CO AA must iso-raise vs limp (got {act4}, {src4})")
            self.assertGreaterEqual(act4["amount"], 60)

            st4.hole_cards = ["9d", "4s"]
            act5, src5 = eng.decide(st4, turn4)
            self.assertEqual(act5["action"], "fold", f"CO 94o must fold vs limp (got {act5}, {src5})")

    def test_capped_allin_pot_odds_and_multiway_allin_equity(self) -> None:
        """Regression tests for Hand #53 (deep stack shove uncapped pot) & Hand #6982 (3-way all-in)."""
        with OpenPokerEngine(flop_time_ms=200, turn_time_ms=200, river_time_ms=200) as eng:
            # 1. Hand #53: CO (stack=6000) shoves all-in over UTG open; BTN Hero (stack=1643) holds J4s
            st = OpenPokerTableState()
            st.apply({"type": "connected", "agent_id": "a", "name": "hero"})
            st.apply({
                "type": "table_joined",
                "table_id": "t53",
                "seat": 1,
                "players": [
                    {"seat": 0, "name": "deepCO", "stack": 6000},
                    {"seat": 1, "name": "hero", "stack": 1643},
                    {"seat": 2, "name": "p2", "stack": 2000},
                    {"seat": 3, "name": "p3", "stack": 2000},
                    {"seat": 4, "name": "p4", "stack": 2000},
                    {"seat": 5, "name": "p5", "stack": 2000},
                ],
            })
            st.apply({"type": "hand_start", "hand_id": "h53", "seat": 1, "dealer_seat": 1, "blinds": {"small_blind": 10, "big_blind": 20}})
            st.apply({"type": "hole_cards", "cards": ["4h", "Jh"]})
            st.apply({"type": "player_action", "seat": 4, "action": "raise", "amount": 56, "street": "preflop", "stack": 1944, "pot": 86})
            st.apply({"type": "player_action", "seat": 5, "action": "fold", "amount": None, "street": "preflop", "stack": 2000, "pot": 86})
            st.apply({"type": "player_action", "seat": 0, "action": "all_in", "amount": None, "street": "preflop", "stack": 0, "pot": 6086})
            turn53 = {"hand_id": "h53", "turn_token": "t", "valid_actions": [{"action": "fold"}, {"action": "call", "amount": 1643}]}
            for _ in range(10):
                act, src = eng.decide(st, turn53)
                self.assertEqual(act["action"], "fold", f"J4s must fold 100% vs deep 82bb shove (got {act}, {src})")

            # 2. Hand #6982: 3-way all-in (UTG shoves 1405, CO calls 1405, BTN Hero stack=1405)
            st2 = OpenPokerTableState()
            st2.apply({"type": "connected", "agent_id": "a", "name": "hero"})
            st2.apply({
                "type": "table_joined",
                "table_id": "t6982",
                "seat": 2,
                "players": [{"seat": s, "name": f"p{s}", "stack": 1405} for s in range(6)],
            })
            st2.apply({"type": "hand_start", "hand_id": "h6982", "seat": 2, "dealer_seat": 2, "blinds": {"small_blind": 10, "big_blind": 20}})
            st2.apply({"type": "hole_cards", "cards": ["5h", "3c"]})
            st2.apply({"type": "player_action", "seat": 5, "action": "all_in", "amount": None, "street": "preflop", "stack": 0, "pot": 1435})
            st2.apply({"type": "player_action", "seat": 0, "action": "fold", "amount": None, "street": "preflop", "stack": 1405, "pot": 1435})
            st2.apply({"type": "player_action", "seat": 1, "action": "call", "amount": None, "street": "preflop", "stack": 0, "pot": 2840})
            turn6982 = {"hand_id": "h6982", "turn_token": "t", "valid_actions": [{"action": "fold"}, {"action": "call", "amount": 1405}]}
            for _ in range(10):
                act2, src2 = eng.decide(st2, turn6982)
                self.assertEqual(act2["action"], "fold", f"53o must fold 100% into 3-way 70bb all-in (got {act2}, {src2})")

            # AA must still snap-call the exact same 3-way all-in!
            st2.hole_cards = ["As", "Ah"]
            act_aa, _ = eng.decide(st2, turn6982)
            self.assertEqual(act_aa["action"], "call")

    def test_postflop_range_projection_and_completed_street_carry(self) -> None:
        """Regression tests for Hand #7128 (squeeze range projection) & Hand #6956 (completed-street carry)."""
        with OpenPokerEngine(flop_time_ms=300, carry_time_ms=250, turn_time_ms=300, river_time_ms=250) as eng:
            # 1. Hand #7128: UTG open, CO call, BTN call, BB squeeze 224, BTN calls -> neither BB nor BTN should be 100% random!
            st = OpenPokerTableState()
            st.apply({"type": "connected", "agent_id": "a", "name": "hero"})
            st.apply({"type": "table_joined", "table_id": "t", "seat": 2, "players": [{"seat": s, "name": f"p{s}", "stack": 2000} for s in range(6)]})
            st.apply({"type": "hand_start", "hand_id": "h7128", "seat": 2, "dealer_seat": 0, "blinds": {"small_blind": 10, "big_blind": 20}})
            st.apply({"type": "hole_cards", "cards": ["Qs", "As"]})
            st.apply({"type": "player_action", "seat": 3, "action": "raise", "amount": 46, "street": "preflop", "stack": 1954, "pot": 76})
            st.apply({"type": "player_action", "seat": 4, "action": "fold", "amount": None, "street": "preflop", "stack": 2000, "pot": 76})
            st.apply({"type": "player_action", "seat": 5, "action": "call", "amount": None, "street": "preflop", "stack": 1954, "pot": 122})
            st.apply({"type": "player_action", "seat": 0, "action": "call", "amount": None, "street": "preflop", "stack": 1954, "pot": 168})
            st.apply({"type": "player_action", "seat": 1, "action": "fold", "amount": None, "street": "preflop", "stack": 1990, "pot": 168})
            st.apply({"type": "player_action", "seat": 2, "action": "raise", "amount": 224, "street": "preflop", "stack": 1776, "pot": 372})
            st.apply({"type": "player_action", "seat": 3, "action": "fold", "amount": None, "street": "preflop", "stack": 1954, "pot": 372})
            st.apply({"type": "player_action", "seat": 5, "action": "fold", "amount": None, "street": "preflop", "stack": 1954, "pot": 372})
            st.apply({"type": "player_action", "seat": 0, "action": "call", "amount": None, "street": "preflop", "stack": 1776, "pot": 550})
            ranges, _ = eng._preflop_ranges_for_seats(st, [2, 0])
            self.assertLess(float(ranges[2].mean()), 0.45, "BB squeeze range must be narrowed (<45%)")
            self.assertLess(float(ranges[0].mean()), 0.45, "BTN squeeze-call range must be narrowed (<45%)")

            # 2. Hand #6956: Hero BB bets flop, UTG calls behind, CO folds -> Turn must trigger carry_only on full flop obs!
            st2 = OpenPokerTableState()
            st2.apply({"type": "connected", "agent_id": "a", "name": "hero"})
            st2.apply({"type": "table_joined", "table_id": "t2", "seat": 2, "players": [{"seat": s, "name": f"p{s}", "stack": 2000} for s in range(6)]})
            st2.apply({"type": "hand_start", "hand_id": "h6956", "seat": 2, "dealer_seat": 0, "blinds": {"small_blind": 10, "big_blind": 20}})
            st2.apply({"type": "hole_cards", "cards": ["Ah", "6h"]})
            st2.apply({"type": "player_action", "seat": 3, "action": "raise", "amount": 46, "street": "preflop", "stack": 1954, "pot": 76})
            st2.apply({"type": "player_action", "seat": 4, "action": "fold", "amount": None, "street": "preflop", "stack": 2000, "pot": 76})
            st2.apply({"type": "player_action", "seat": 5, "action": "call", "amount": None, "street": "preflop", "stack": 1954, "pot": 122})
            st2.apply({"type": "player_action", "seat": 0, "action": "fold", "amount": None, "street": "preflop", "stack": 2000, "pot": 122})
            st2.apply({"type": "player_action", "seat": 1, "action": "fold", "amount": None, "street": "preflop", "stack": 1990, "pot": 122})
            st2.apply({"type": "player_action", "seat": 2, "action": "call", "amount": None, "street": "preflop", "stack": 1954, "pot": 148})
            st2.apply({"type": "community_cards", "cards": ["8h", "6s", "4s"], "street": "flop"})
            st2.apply({"type": "player_action", "seat": 2, "action": "raise", "amount": 111, "street": "flop", "stack": 1843, "pot": 259})
            st2.apply({"type": "player_action", "seat": 3, "action": "call", "amount": 111, "street": "flop", "stack": 1843, "pot": 370})
            st2.apply({"type": "player_action", "seat": 5, "action": "fold", "amount": None, "street": "flop", "stack": 1954, "pot": 370})
            st2.apply({"type": "community_cards", "cards": ["8h", "6s", "4s", "3c"], "street": "turn"})
            turn_tn = st2.apply({
                "type": "your_turn",
                "hand_id": "h6956",
                "turn_token": "tt",
                "pot": 370,
                "community_cards": ["8h", "6s", "4s", "3c"],
                "players": [{"seat": 2, "stack": 1843}, {"seat": 3, "stack": 1843}],
                "valid_actions": [{"action": "check"}, {"action": "raise", "min": 20, "max": 1843}],
            })
            assert turn_tn is not None

            seen_reqs: list[dict] = []
            orig_search = eng._server.search
            def _spy(req: dict) -> dict:
                seen_reqs.append(dict(req))
                return orig_search(req)
            eng._server.search = _spy
            act_tn, src_tn = eng.decide(st2, turn_tn)
            self.assertFalse(src_tn.endswith("_fb"), f"Turn hit fallback: {src_tn}")
            carry_reqs = [r for r in seen_reqs if r.get("carry_only")]
            self.assertEqual(len(carry_reqs), 1, "Turn must run 1 completed-street carry_only solve on Flop")
            self.assertEqual(len(carry_reqs[0]["actions"]), 3, "Flop carry_only must include bet+call+fold")
            self.assertEqual(carry_reqs[0]["board"], "8h6s4s")


if __name__ == "__main__":
    unittest.main()
