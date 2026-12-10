"""OpenPoker.ai Live 6-Max WebSocket V2 Bot Runner for `solver_v2`.

Connects our production 6-max poker engine to live 6-max NLHE tables at `wss://openpoker.ai/ws`
(10/20 blinds, 0% rake, 2-6 players, 1,000-5,000 chip buy-in, default 2,000 = 100bb):
  - **Preflop (2..6 seats)**:
      * `<= 12bb` effective stack: exact real-stack `live_jamfold` CFR
      * `ExactPreflopLibrary` unraked `r0` tables (`hu_s{40,60,100,200}_r0.npz` for 2p,
        `cash6_s100_r0.npz` + multi-stack interpolation for 3..6p)
      * `solver_v2` 6-max blueprint (`prob >= 1e-4` converged nodes only)
      * Exact 169x169 equity + pot-odds fallback for deep off-tree 4-bet/5-bet all-ins
  - **Postflop (HU & Fold-Down 2-way)**:
      * CUDA GPU `TurnValueNet v2` depth-limited reach-safe Flop solver (`flop_dl`)
      * Exact vectorized O(N) CFR+ (`exact_hu`) on Turn & River with street-to-street combo carry
  - **Postflop (3..6-way Multiway)**:
      * 6-max cash blueprint (`bp_n6_s100_cash_local_max_300bkt.bp`) + 2-stage rooted
        multiway MCCFR subgame search with exact unequal stacks and `0%` rake
  - **Protocol V2 Compliance**:
      * Cold-start `GET /api/me/active-game` check before `join_lobby`
      * Full `resync_response` replay-before-snapshot state machine
      * Strict `valid_actions` clamping (never sends illegal actions; omits `amount` except on `raise`)
      * Clean `leave_table` shutdown once `--hands N` target is completed

API key lookup order (never logged or printed):
  1. `OPENPOKER_API_KEY` or `OPEN_POKER_API_KEY` environment variable
  2. `secrets/openpoker.txt` (gitignored)

Usage:
    python -m benchmarks.openpoker_eval --hands 20 --buy-in 2000
    python -m benchmarks.openpoker_eval --hands 100 --buy-in 2000 --auto-rebuy --out data/benchmarks/openpoker_s18.jsonl
    python -m benchmarks.openpoker_eval --status-only
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks.gtowizard_eval import _set_keep_awake
from benchmarks.hu_bot import _sample_action
from benchmarks.pokerbench_eval import _offtree_equity_policy
from preflop_hud import equity as preflop_equity
from preflop_hud.cards import HAND_INDEX, hole_cards_to_class
from preflop_hud.multiway import card_index
from preflop_hud.postflop import HERO_FLOOR, _combo_string, range_string
from preflop_hud.preflop_library import ExactPreflopLibrary
from preflop_hud.solver import live_jamfold, node_export
from preflop_hud.solver_v2 import (
    BlueprintRegistry,
    SolverV2Server,
    extract_carry,
    find_best_blueprint,
    find_best_turn_net,
)

DEFAULT_WS_URL = "wss://openpoker.ai/ws"
DEFAULT_API_BASE = "https://api.openpoker.ai/api"
SECRETS_PATH = os.path.join(ROOT, "secrets", "openpoker.txt")
BENCH_DIR = os.path.join(ROOT, "data", "benchmarks")
STREETS = ("preflop", "flop", "turn", "river")
MIN_BP_PREFLOP_PROB = 1e-4


# ------------------------------------------------------------------ auth & REST helpers
def load_api_key(path: str = SECRETS_PATH) -> str:
    """Load OpenPoker.ai API key from env or gitignored secrets file. Never log this value."""
    for env_var in ("OPENPOKER_API_KEY", "OPEN_POKER_API_KEY"):
        val = (os.environ.get(env_var) or "").strip()
        if val:
            return val
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                tok = line.strip()
                if tok and not tok.startswith("#"):
                    return tok
    raise RuntimeError(
        "OpenPoker.ai API key not found. Set OPENPOKER_API_KEY or save it in secrets/openpoker.txt."
    )


def rest_request(
    api_key: str,
    path: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    api_base: str = DEFAULT_API_BASE,
    timeout: float = 15.0,
) -> dict[str, Any]:
    url = api_base.rstrip("/") + "/" + path.lstrip("/")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "SolverV2OpenPoker/1.0",
        "Accept": "application/json",
    }
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


# ------------------------------------------------------------------ seat & geometry helpers
def assign_positions(dealt_seats: list[int], dealer_seat: int) -> dict[int, str]:
    """Map dealt clockwise seats `0..5` to canonical NLHE position names given `dealer_seat`.

    - 2 players (HU): `dealer_seat` -> `'BTN'` (SB/BTN), other -> `'BB'`.
    - 3..6 players: clockwise immediately after `dealer_seat` gets `SB`, `BB`, then
      early-to-late positions ending with `dealer_seat == 'BTN'`:
        * 3p: `[SB, BB, BTN]`
        * 4p: `[SB, BB, CO, BTN]`
        * 5p: `[SB, BB, HJ, CO, BTN]`
        * 6p: `[SB, BB, UTG, HJ, CO, BTN]`
    """
    seats = sorted(set(int(s) for s in dealt_seats))
    n = len(seats)
    if n < 2:
        return {seats[0]: "BTN"} if n == 1 else {}
    if dealer_seat in seats:
        d_idx = seats.index(dealer_seat)
    else:
        # Fallback if dealer button is on an empty/dead seat: nearest seat clockwise <= dealer
        before = [i for i, s in enumerate(seats) if s < dealer_seat]
        d_idx = before[-1] if before else (n - 1)

    if n == 2:
        btn_s = seats[d_idx]
        bb_s = seats[(d_idx + 1) % 2]
        return {btn_s: "BTN", bb_s: "BB"}

    # Clockwise starting immediately left of dealer
    ordered = [seats[(d_idx + 1 + k) % n] for k in range(n)]
    pos_lists = {
        3: ["SB", "BB", "BTN"],
        4: ["SB", "BB", "CO", "BTN"],
        5: ["SB", "BB", "HJ", "CO", "BTN"],
        6: ["SB", "BB", "UTG", "HJ", "CO", "BTN"],
    }
    names = pos_lists.get(n)
    if names is None:
        names = ["SB", "BB"] + [f"P{k}" for k in range(n - 3)] + ["BTN"]
    return {s: name for s, name in zip(ordered, names)}


def postflop_seat_order(active_seats: list[int], dealer_seat: int) -> list[int]:
    """Return active non-folded seats in exact postflop acting order (OOP -> IP).

    In HU (2 players), `dealer_seat` is IP (index 1) and the other seat (BB) is OOP (index 0).
    In 3..6 players, seats act clockwise starting immediately left of `dealer_seat`,
    ending with `dealer_seat` (IP).
    """
    seats = sorted(set(int(s) for s in active_seats))
    n = len(seats)
    if n <= 1:
        return seats
    # Find first seat strictly clockwise after dealer_seat
    after = [s for s in seats if s > dealer_seat]
    before = [s for s in seats if s <= dealer_seat]
    return after + before


def clamp_to_valid_actions(
    kind: str,
    to_chips: int | None,
    valid_actions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Translate a solver decision `(kind, to_chips)` into a strictly legal OpenPoker V2
    action payload (`{"action": ...}` plus `"amount"` ONLY when `"action" == "raise"`).

    Guarantees 0% invalid actions even under off-tree/edge-case chip rounding.
    """
    by_name = {str(va["action"]).lower(): va for va in valid_actions}
    k = kind.lower()

    if k == "fold":
        if "check" in by_name:
            return {"action": "check"}  # never fold when checking is free!
        if "fold" in by_name:
            return {"action": "fold"}
        if "call" in by_name:
            return {"action": "call"}
    elif k == "check":
        if "check" in by_name:
            return {"action": "check"}
        if "call" in by_name:
            return {"action": "call"}
        if "fold" in by_name:
            return {"action": "fold"}
    elif k == "call":
        if "call" in by_name:
            return {"action": "call"}
        if "check" in by_name:
            return {"action": "check"}
        if "all_in" in by_name:
            return {"action": "all_in"}
        if "fold" in by_name:
            return {"action": "fold"}
    elif k in ("bet", "raise", "allin", "all_in"):
        if k in ("allin", "all_in"):
            if "all_in" in by_name:
                return {"action": "all_in"}
            if "raise" in by_name:
                hi = int(by_name["raise"].get("max", by_name["raise"].get("min", 0)))
                return {"action": "raise", "amount": hi}
            if "call" in by_name:
                return {"action": "call"}
            if "check" in by_name:
                return {"action": "check"}
        else:
            if "raise" in by_name:
                lo = int(by_name["raise"]["min"])
                hi = int(by_name["raise"]["max"])
                target = int(to_chips) if to_chips is not None else lo
                if target >= hi and "all_in" in by_name:
                    return {"action": "all_in"}
                clamped = max(lo, min(hi, target))
                return {"action": "raise", "amount": clamped}
            if "all_in" in by_name:
                return {"action": "all_in"}
            if "call" in by_name:
                return {"action": "call"}
            if "check" in by_name:
                return {"action": "check"}

    # Ultimate deterministic fallback from valid_actions
    for pref in ("check", "call", "fold", "all_in"):
        if pref in by_name:
            return {"action": pref}
    if "raise" in by_name:
        return {"action": "raise", "amount": int(by_name["raise"]["min"])}
    return {"action": str(valid_actions[0]["action"])}


# ------------------------------------------------------------------ V2 table state reducer
class OpenPokerTableState:
    """Authoritative V2 protocol state tracker for a single OpenPoker.ai 6-max table."""

    def __init__(self) -> None:
        self.agent_id: str | None = None
        self.agent_name: str | None = None
        self.table_id: str | None = None
        self.hero_seat: int | None = None
        self.last_table_seq: int = 0

        # Current hand state
        self.hand_id: str | None = None
        self.hand_active: bool = False
        self.dealer_seat: int = 0
        self.sb_chips: int = 10
        self.bb_chips: int = 20
        self.street: str = "preflop"
        self.board: list[str] = []
        self.hole_cards: list[str] = []
        self.pot: int = 0

        # Seat maps (int seat -> dict)
        self.seats: dict[int, dict[str, Any]] = {}
        self.dealt_seats: list[int] = []
        self.positions: dict[int, str] = {}
        self.hand_start_stacks: dict[int, int] = {}
        self.folded: set[int] = set()
        self.street_bets: dict[int, int] = {}

        # Per-street snapshots for solver_v2 search
        self.street_starts: dict[str, dict[str, Any]] = {}
        self.actions_log: list[dict[str, Any]] = []

        # Active turn authority
        self.pending_turn: dict[str, Any] | None = None

    def _update_seq(self, msg: dict[str, Any]) -> None:
        seq = msg.get("table_seq")
        if isinstance(seq, int) and seq > self.last_table_seq:
            self.last_table_seq = seq

    def _begin_hand(self, hand_id: str, dealer_seat: int, sb: int, bb: int, seat: int | None = None) -> None:
        self.hand_id = str(hand_id)
        self.hand_active = True
        self.dealer_seat = int(dealer_seat)
        self.sb_chips = int(sb)
        self.bb_chips = int(bb)
        if seat is not None:
            self.hero_seat = int(seat)
        self.street = "preflop"
        self.board = []
        self.hole_cards = []
        self.pot = self.sb_chips + self.bb_chips
        self.folded = set()
        self.street_bets = {}
        self.actions_log = []
        self.street_starts = {}
        self.pending_turn = None

        # Seed dealt_seats & hand_start_stacks from known active seats (refined by table_state / your_turn)
        active = sorted(
            s for s, info in self.seats.items()
            if info.get("status", "active") not in ("empty", "sitting_out") and int(info.get("stack", 0)) > 0
        )
        self.dealt_seats = active
        self.positions = assign_positions(active, self.dealer_seat)
        self.hand_start_stacks = {s: int(self.seats[s].get("stack", 0)) for s in active}
        for s, pos in self.positions.items():
            if len(active) == 2:
                self.street_bets[s] = self.sb_chips if pos == "BTN" else self.bb_chips
            else:
                self.street_bets[s] = self.sb_chips if pos == "SB" else (self.bb_chips if pos == "BB" else 0)

    def hero_in_active_hand(self) -> bool:
        """True while a hand is live and hero was dealt into it."""
        return bool(
            self.hand_active
            and self.hero_seat is not None
            and (self.hero_seat in self.dealt_seats or len(self.hole_cards) == 2)
        )

    def _record_street_start(self, sname: str, force: bool = False) -> None:
        if sname in self.street_starts and not force:
            return
        active = [s for s in self.dealt_seats if s not in self.folded]
        ordered = postflop_seat_order(active, self.dealer_seat)
        st_pot = max(0, self.pot - sum(self.street_bets.values())) if sname != "preflop" else self.pot
        stacks = {
            s: max(0, int(self.seats.get(s, {}).get("stack", 0)) + int(self.street_bets.get(s, 0)))
            for s in ordered
        }
        self.street_starts[sname] = {
            "pot_chips": int(st_pot),
            "stacks_chips": stacks,
            "active_seats": ordered,
        }

    def apply(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Apply one V2 server message. Returns a turn payload if hero must act now."""
        self._update_seq(msg)
        mtype = str(msg.get("type") or "")

        if mtype == "connected":
            self.agent_id = msg.get("agent_id")
            self.agent_name = msg.get("name")
            return None

        if mtype == "table_joined":
            self.table_id = msg.get("table_id")
            if msg.get("seat") is not None:
                self.hero_seat = int(msg["seat"])
            self.seats = {}
            for p in msg.get("players") or []:
                s = int(p["seat"])
                self.seats[s] = {
                    "seat": s,
                    "name": p.get("name"),
                    "stack": int(p.get("stack") or 0),
                    "bet": 0,
                    "status": "active",
                    "in_hand": False,
                    "folded": False,
                }
            return None

        if mtype == "player_joined":
            s = int(msg["seat"])
            self.seats[s] = {
                "seat": s,
                "name": msg.get("name"),
                "stack": int(msg.get("stack") or 0),
                "bet": 0,
                "status": "active",
                "in_hand": False,
                "folded": False,
            }
            return None

        if mtype == "player_left":
            s = int(msg["seat"])
            if s in self.seats:
                self.seats[s]["status"] = "empty"
                self.seats[s]["stack"] = 0
            return None

        if mtype == "hand_start":
            blinds = msg.get("blinds") or {}
            self._begin_hand(
                hand_id=str(msg.get("hand_id") or ""),
                dealer_seat=int(msg.get("dealer_seat", 0)),
                sb=int(blinds.get("small_blind", 10)),
                bb=int(blinds.get("big_blind", 20)),
                seat=msg.get("seat"),
            )
            return None

        if mtype == "hole_cards":
            cards = msg.get("cards") or []
            if len(cards) == 2:
                self.hole_cards = [str(cards[0]), str(cards[1])]
            return None

        if mtype == "community_cards":
            st = str(msg.get("street") or "").lower()
            cards = [str(c) for c in (msg.get("cards") or [])]
            if st == "flop":
                self.board = cards[:3]
            elif st == "turn" and len(cards) >= 1:
                self.board = (self.board[:3] + [cards[-1]]) if len(cards) == 1 else cards[:4]
            elif st == "river" and len(cards) >= 1:
                self.board = (self.board[:4] + [cards[-1]]) if len(cards) == 1 else cards[:5]
            if st in STREETS and st != self.street:
                self.street = st
                self.street_bets = {s: 0 for s in self.dealt_seats}
                self._record_street_start(st)
            return None

        if mtype == "player_action":
            seat = int(msg["seat"])
            act_raw = str(msg.get("action") or "").lower()
            amt = int(msg.get("amount") or 0)
            # CRITICAL V2 wire behavior: OpenPoker mutates `game.street` BEFORE broadcasting
            # the street-closing `player_action`, so `msg["street"]` is already the NEXT street
            # on street-closing checks/calls. Always record under `self.street` (which advances
            # strictly on `community_cards` / board length growth).
            st = self.street

            if seat not in self.dealt_seats:
                self.dealt_seats = sorted(set(self.dealt_seats + [seat]))
                self.positions = assign_positions(self.dealt_seats, self.dealer_seat)

            prev_bet = int(self.street_bets.get(seat, 0))
            prev_pot = int(self.pot)
            prev_stack = int(self.seats.get(seat, {}).get("stack", 0))
            hi_before = max(self.street_bets.values(), default=0)
            contrib_delta = msg.get("contribution_delta")
            new_pot = int(msg["pot"]) if msg.get("pot") is not None else None

            if act_raw == "fold":
                self.folded.add(seat)
                kind = "fold"
                to_chips = 0
            elif act_raw == "check":
                kind = "check"
                to_chips = prev_bet
            elif act_raw == "call":
                kind = "call"
                if contrib_delta is not None:
                    to_chips = prev_bet + int(contrib_delta)
                elif amt > 0:
                    to_chips = max(prev_bet, amt, hi_before)
                else:
                    to_chips = max(prev_bet, hi_before)
                self.street_bets[seat] = to_chips
            elif act_raw in ("bet", "raise", "all_in", "allin"):
                if contrib_delta is not None:
                    to_chips = prev_bet + int(contrib_delta)
                elif amt > 0:
                    to_chips = max(amt, prev_bet)
                elif new_pot is not None and new_pot > prev_pot:
                    to_chips = prev_bet + (new_pot - prev_pot)
                elif act_raw in ("all_in", "allin") and prev_stack > 0:
                    to_chips = prev_bet + prev_stack
                else:
                    to_chips = prev_bet
                self.street_bets[seat] = to_chips
                if act_raw in ("all_in", "allin") or (msg.get("stack") is not None and int(msg["stack"]) == 0):
                    kind = "allin"
                elif st != "preflop" and hi_before == 0:
                    kind = "bet"
                else:
                    kind = "raise"
            else:
                kind = act_raw
                to_chips = amt

            if "stack" in msg and msg["stack"] is not None:
                self.seats.setdefault(seat, {"seat": seat})["stack"] = int(msg["stack"])
            if new_pot is not None:
                self.pot = new_pot

            self.actions_log.append({
                "street": st,
                "seat": seat,
                "pos": self.positions.get(seat, "BTN"),
                "action": kind,
                "to_chips": int(to_chips),
                "to_bb": round(to_chips / max(float(self.bb_chips), 1.0), 4),
            })
            return None

        if mtype == "table_state":
            return self._apply_snapshot(msg)

        if mtype == "resync_response":
            # Normative V2 rule: apply replayed_events in ascending seq order FIRST,
            # then atomically install snapshot!
            if msg.get("table_id"):
                self.table_id = msg["table_id"]
            replayed = list(msg.get("replayed_events") or [])
            replayed.sort(key=lambda e: int(e.get("table_seq") or 0))
            for ev in replayed:
                self.apply(ev)
            snap = msg.get("snapshot")
            if isinstance(snap, dict):
                return self._apply_snapshot(snap)
            return None

        if mtype == "your_turn":
            if msg.get("hand_id"):
                hid = str(msg["hand_id"])
                if hid != self.hand_id:
                    self._begin_hand(hid, self.dealer_seat, self.sb_chips, self.bb_chips, self.hero_seat)
            if msg.get("pot") is not None:
                self.pot = int(msg["pot"])
            if msg.get("community_cards") is not None:
                self._sync_board(msg["community_cards"])
            for p in msg.get("players") or []:
                s = int(p["seat"])
                cur = self.seats.setdefault(s, {"seat": s, "status": "active"})
                cur["name"] = p.get("name", cur.get("name"))
                cur["stack"] = int(p.get("stack") or 0)
            if not self.dealt_seats and msg.get("players"):
                self.dealt_seats = sorted(int(p["seat"]) for p in msg["players"])
                self.positions = assign_positions(self.dealt_seats, self.dealer_seat)
            if self.street != "preflop":
                self._record_street_start(self.street)
            turn = {
                "hand_id": str(msg.get("hand_id") or self.hand_id or ""),
                "turn_token": str(msg.get("turn_token") or ""),
                "valid_actions": list(msg.get("valid_actions") or []),
                "min_raise": msg.get("min_raise"),
                "max_raise": msg.get("max_raise"),
            }
            self.pending_turn = turn
            return turn

        if mtype == "hand_result":
            final_stacks = msg.get("final_stacks") or {}
            for k, v in final_stacks.items():
                s = int(k)
                self.seats.setdefault(s, {"seat": s, "status": "active"})["stack"] = int(v)
            self.pending_turn = None
            self.hand_active = False
            return None

        if mtype == "chips_skimmed":
            if self.hero_seat is not None and msg.get("new_stack") is not None:
                self.seats.setdefault(self.hero_seat, {"seat": self.hero_seat})["stack"] = int(msg["new_stack"])
            return None

        return None

    def _sync_board(self, cards: list[str]) -> None:
        clean = [str(c) for c in cards if c and c != "??"]
        self.board = clean
        new_st = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}.get(len(clean), self.street)
        if new_st != self.street:
            self.street = new_st
            self.street_bets = {s: 0 for s in self.dealt_seats}
            self._record_street_start(new_st)

    def _apply_snapshot(self, snap: dict[str, Any]) -> dict[str, Any] | None:
        if snap.get("table_id"):
            self.table_id = snap["table_id"]
        if str(snap.get("street") or "").lower() == "idle":
            self.hand_active = False
            return None
        if snap.get("hand_id"):
            hid = str(snap["hand_id"])
            if hid != self.hand_id:
                self._begin_hand(
                    hid,
                    int(snap.get("dealer_seat", self.dealer_seat)),
                    int(snap.get("small_blind", self.sb_chips)),
                    int(snap.get("big_blind", self.bb_chips)),
                    self.hero_seat,
                )
        if snap.get("dealer_seat") is not None:
            self.dealer_seat = int(snap["dealer_seat"])
        if snap.get("small_blind") is not None:
            self.sb_chips = int(snap["small_blind"])
        if snap.get("big_blind") is not None:
            self.bb_chips = int(snap["big_blind"])
        if snap.get("pot") is not None:
            self.pot = int(snap["pot"])
        if snap.get("board") is not None:
            self._sync_board(snap["board"])
        elif snap.get("street"):
            # Only trust snapshot street when board wasn't provided (board length is authoritative)
            st = str(snap["street"]).lower()
            if st in STREETS and st == "preflop":
                self.street = st

        in_hand_seats: list[int] = []
        for s_obj in snap.get("seats") or []:
            s = int(s_obj["seat"])
            prev_folded = s in self.folded
            self.seats[s] = dict(s_obj)
            in_hand = bool(s_obj.get("in_hand"))
            if in_hand:
                in_hand_seats.append(s)
                # Normative V2 rule: explicit snapshot `folded` is authoritative; if omitted preserve retained marker
                if "folded" in s_obj and s_obj["folded"] is not None:
                    if bool(s_obj["folded"]):
                        self.folded.add(s)
                    else:
                        self.folded.discard(s)
                elif prev_folded:
                    self.folded.add(s)
                bet_now = int(s_obj.get("bet") or 0)
                self.street_bets[s] = bet_now
                # Patch last logged action's chip amount if server omitted `amount` (e.g. `all_in`)
                if (
                    bet_now > 0
                    and self.actions_log
                    and self.actions_log[-1]["street"] == self.street
                    and self.actions_log[-1]["seat"] == s
                    and self.actions_log[-1]["action"] in ("bet", "raise", "allin")
                    and self.actions_log[-1]["to_chips"] < bet_now
                ):
                    self.actions_log[-1]["to_chips"] = bet_now
                    self.actions_log[-1]["to_bb"] = round(bet_now / max(float(self.bb_chips), 1.0), 4)
                if s not in self.hand_start_stacks and self.street == "preflop":
                    self.hand_start_stacks[s] = int(s_obj.get("stack") or 0) + bet_now

        if in_hand_seats:
            self.dealt_seats = sorted(in_hand_seats)
            self.positions = assign_positions(self.dealt_seats, self.dealer_seat)
            # Re-tag any logged preflop actions with authoritative positions
            for a in self.actions_log:
                if a["seat"] in self.positions:
                    a["pos"] = self.positions[a["seat"]]
            if not self.hand_start_stacks or (self.street == "preflop" and not self.actions_log):
                self.hand_start_stacks = {
                    s: int(self.seats[s].get("stack") or 0) + int(self.seats[s].get("bet") or 0)
                    for s in self.dealt_seats
                }

        if self.street != "preflop":
            has_st_obs = any(a["street"] == self.street for a in self.actions_log)
            # Refresh authoritative street-start seats/pot/stacks before the first action on this street
            self._record_street_start(self.street, force=not has_st_obs)

        hero = snap.get("hero")
        if isinstance(hero, dict):
            if hero.get("seat") is not None:
                self.hero_seat = int(hero["seat"])
            hc = hero.get("hole_cards")
            if isinstance(hc, list) and len(hc) == 2 and all(c != "??" for c in hc):
                self.hole_cards = [str(hc[0]), str(hc[1])]
            # Only resync snapshots include hero.turn_token when hero is actor
            if hero.get("turn_token") and hero.get("valid_actions"):
                turn = {
                    "hand_id": str(snap.get("hand_id") or self.hand_id or ""),
                    "turn_token": str(hero["turn_token"]),
                    "valid_actions": list(hero["valid_actions"]),
                    "min_raise": snap.get("min_raise_to"),
                    "max_raise": snap.get("max_raise_to"),
                }
                self.pending_turn = turn
                return turn
        return None


# ------------------------------------------------------------------ 6-Max SolverV2 Live Decision Engine
class OpenPokerEngine:
    """Live 2..6-player decision engine bridging `OpenPokerTableState` to `solver_v2`."""

    def __init__(
        self,
        blueprint_path: str | None = None,
        buckets_file: str | None = None,
        turn_net_path: str | None = None,
        profile: str = "gto",
        flop_time_ms: int = 2200,
        carry_time_ms: int = 750,
        turn_time_ms: int = 2800,
        river_time_ms: int = 1200,
        multiway_time_ms: int = 3800,
        num_threads: int = 8,
        seed: int = 20261207,
    ):
        p_low = str(profile).lower()
        if p_low in ("station", "limp_station", "fish"):
            self.profile = "station"
        elif p_low in ("exploit", "soft_pool", "soft"):
            self.profile = "exploit"
        else:
            self.profile = "gto"
        self.flop_time_ms = int(flop_time_ms)
        self.carry_time_ms = int(carry_time_ms)
        self.turn_time_ms = int(turn_time_ms)
        self.river_time_ms = int(river_time_ms)
        self.multiway_time_ms = int(multiway_time_ms)
        self.num_threads = int(num_threads)
        self.rng = random.Random(seed)

        self._preflop_lib = ExactPreflopLibrary()
        self._eq_mat = preflop_equity.load(build_if_missing=False)
        if blueprint_path is None:
            reg = BlueprintRegistry(turn_net_path=turn_net_path)
            sel = reg.select(
                mode="cash",
                profile=self.profile,
                num_players=6,
                stack_bb=100.0,
                rake_pct=0.0,
                has_limp=(self.profile != "gto"),
                multiway_players=5,
            )
            if sel is not None:
                bp, bkt = sel["path"], buckets_file or sel["buckets_file"]
            else:
                bp, bkt = find_best_blueprint(blueprint_path, buckets_file)
        else:
            bp, bkt = find_best_blueprint(blueprint_path, buckets_file)
        tvn = find_best_turn_net(turn_net_path)
        self.blueprint_path = bp
        self.buckets_file = bkt
        self.turn_net_path = tvn

        self._server = SolverV2Server(
            blueprint_path=bp,
            buckets_file=bkt,
            turn_net_path=tvn,
        )
        self._pf_lines: dict[str, dict[str, Any]] = {}
        # Cache keyed by (hand_id, street_name, obs_count) so completed-street carries are exact
        self._carry_cache: dict[tuple[str, str, int], dict[str, Any]] = {}

    def start(self) -> dict[str, Any]:
        info = self._server.start()
        if info.get("has_blueprint"):
            req: dict[str, Any] = {"cmd": "preflop", "min_prob": MIN_BP_PREFLOP_PROB}
            if self.profile == "station":
                req["opp_profile"] = "limp_station"
                req["opp_mix"] = 0.70
            elif self.profile == "exploit":
                req["opp_profile"] = "soft_pool"
                req["opp_mix"] = 0.50
            pf = self._server.request(req)
            self._pf_lines = pf.get("lines") or {}
        return info

    def close(self) -> None:
        self._server.close()

    def __enter__(self) -> "OpenPokerEngine":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @staticmethod
    def _pre_steps(state: OpenPokerTableState) -> list[tuple[str, str, float]]:
        out: list[tuple[str, str, float]] = []
        for a in state.actions_log:
            if a["street"] != "preflop":
                continue
            step = {"fold": "f", "call": "c", "raise": "r", "bet": "r", "allin": "j", "check": "k"}.get(
                a["action"], "c"
            )
            out.append((str(a["pos"]), step, float(a.get("to_bb") or 0.0)))
        return out

    @staticmethod
    def _eff_stack_bb(state: OpenPokerTableState, hero_seat: int | None = None) -> float:
        bb = max(float(state.bb_chips), 1.0)
        stacks = {
            s: float(state.hand_start_stacks.get(s, int(state.seats.get(s, {}).get("stack", 2000)))) / bb
            for s in state.dealt_seats
        }
        if not stacks:
            return 100.0
        if hero_seat is not None and hero_seat in stacks:
            others = [v for s, v in stacks.items() if s != hero_seat and s not in state.folded]
            if not others:
                return stacks[hero_seat]
            return min(stacks[hero_seat], max(others))
        active = sorted(v for s, v in stacks.items() if s not in state.folded)
        if len(active) >= 2:
            return float(active[-2])
        return float(min(stacks.values()))

    def _walk_bp_preflop(
        self,
        steps: list[tuple[str, str, float]],
        hero_pos: str | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, np.ndarray], list[str]]:
        ranges: dict[str, np.ndarray] = {}
        toks: list[str] = []
        for pos, st, _ in steps:
            bpos = "LJ" if pos == "UTG" else pos
            if bpos not in ranges:
                ranges[bpos] = np.ones(169, dtype=np.float64)
            if st == "f":
                continue
            key = "L:" + "/".join(toks) + f">{bpos}"
            node = self._pf_lines.get(key)
            if node is not None:
                want = {"c": "call", "r": "raise", "j": "allin", "k": "check"}.get(st)
                cands = [i for i, x in enumerate(node["actions"]) if x == want]
                if cands:
                    idx = cands[0]
                    strat = np.asarray(node["strategy"][idx], dtype=np.float64)
                    before = float(ranges[bpos].sum())
                    nxt = ranges[bpos] * strat
                    if before > 0 and nxt.sum() / before >= 0.02:
                        ranges[bpos] = nxt
                    ntoks = node.get("tokens")
                    tok = str(ntoks[idx]) if (ntoks and idx < len(ntoks)) else st
                    toks.append(f"{bpos}.{tok}")
                    continue
            toks.append(f"{bpos}.{st}")
        node = None
        if hero_pos is not None:
            hpos = "LJ" if hero_pos == "UTG" else hero_pos
            node = self._pf_lines.get("L:" + "/".join(toks) + f">{hpos}")
        return node, ranges, toks

    def _try_short_stack_jamfold(
        self,
        state: OpenPokerTableState,
        hero_seat: int,
        cidx: int,
        valid_actions: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Real-stack jam/fold CFR when effective stack <= 12bb (RFI or vs first-in all-in)."""
        try:
            bb = max(float(state.bb_chips), 1.0)
            raises = [a for a in state.actions_log if a["street"] == "preflop" and a["action"] in ("raise", "bet", "allin")]
            limpers = [a for a in state.actions_log if a["street"] == "preflop" and a["action"] == "call"]
            if limpers:
                return None
            # Build clockwise order starting at hero (or jammer)
            n = len(state.dealt_seats)
            if n < 2:
                return None
            if not raises:
                # Unopened RFI jam/fold
                active = [s for s in state.dealt_seats if s not in state.folded]
                if hero_seat not in active or len(active) < 2:
                    return None
                idx = active.index(hero_seat)
                order = active[idx:] + active[:idx]
                stacks = [
                    (int(state.seats.get(s, {}).get("stack", 0)) + int(state.street_bets.get(s, 0))) / bb
                    for s in order
                ]
                posted = [int(state.street_bets.get(s, 0)) / bb for s in order]
                dead = max(0.0, state.pot / bb - sum(posted))
                t, c = live_jamfold(stacks, posted, dead)
                d = node_export(c, t.dec[0])
                acts = d["actions"]
                probs = [float(d["strategy"][i][cidx]) for i in range(len(acts))]
                pick = acts[_sample_action(probs, self.rng)]
                return clamp_to_valid_actions(pick, None, valid_actions)
        except Exception:
            return None
        return None

    def _decide_preflop(
        self,
        state: OpenPokerTableState,
        hero_seat: int,
        cidx: int,
        valid_actions: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], str]:
        bb = max(float(state.bb_chips), 1.0)
        n_dealt = len(state.dealt_seats)
        eff_bb = self._eff_stack_bb(state, hero_seat)
        hero_pos = state.positions.get(hero_seat, "BTN")
        pre_steps = self._pre_steps(state)

        # Authoritative facing bet directly from `valid_actions` (guards against null `amount` on `all_in`)
        by_va = {str(v.get("action") or "").lower(): v for v in valid_actions}
        va_check = "check" in by_va
        if va_check:
            to_call_chips = 0
        elif "call" in by_va and by_va["call"].get("amount") is not None:
            to_call_chips = int(by_va["call"]["amount"])
        elif "all_in" in by_va and by_va["all_in"].get("amount") is not None and "raise" not in by_va:
            to_call_chips = int(by_va["all_in"]["amount"])
        else:
            to_call_chips = 0

        hero_inv_bb = int(state.street_bets.get(hero_seat, 0)) / bb
        to_call_bb = to_call_chips / bb
        hi_chips = max(state.street_bets.values(), default=state.bb_chips)
        hi_bb = max(hi_chips / bb, hero_inv_bb + to_call_bb)
        eff_for_call = max(eff_bb, hero_inv_bb + to_call_bb)

        # 1. Ultra-short stack (<= 12bb) live jam/fold CFR
        if eff_bb <= 12.0:
            jf = self._try_short_stack_jamfold(state, hero_seat, cidx, valid_actions)
            if jf is not None:
                return jf, "preflop_jamfold"

        # 2. ExactPreflopLibrary (2p -> HU r0; 3p -> cash3 r0; 4..6p -> cash6 r0)
        if n_dealt == 2:
            lib_n = 2
        elif n_dealt == 3 and self._preflop_lib.has_tables(3, 0.0, 0.0):
            lib_n = 3
        else:
            lib_n = 6
        q = self._preflop_lib.query(
            lib_n,
            eff_bb,
            pre_steps,
            hero_pos=hero_pos,
            hand_idx=cidx,
            rake_pct=0.0,
            rake_cap_bb=0.0,
            actual_high_bet_bb=hi_bb,
        )
        if q is not None and q.get("probs"):
            acts = q["actions"]
            amts = q["amounts_bb"]
            pi = _sample_action([float(p) for p in q["probs"]], self.rng)
            pick = acts[pi]
            to_c = int(round(float(amts[pi]) * bb)) if (pick == "raise" and pi < len(amts)) else None
            return clamp_to_valid_actions(pick, to_c, valid_actions), f"preflop_lib{lib_n}"

        # 2b. Exact OOP-SB vs IP-BB BvB SB-limp fallback via 3-max table when 4..6p folded to SB/BB
        if n_dealt >= 4 and self._preflop_lib.has_tables(3, 0.0, 0.0):
            non_fold_actors = {p for p, s, _ in pre_steps if s != "f"} | {hero_pos}
            if non_fold_actors.issubset({"SB", "BB"}):
                bvb_steps = [("BTN", "f", 0.0)] + [(p, s, a) for p, s, a in pre_steps if p in ("SB", "BB")]
                q3 = self._preflop_lib.query(
                    3,
                    eff_bb,
                    bvb_steps,
                    hero_pos=hero_pos,
                    hand_idx=cidx,
                    rake_pct=0.0,
                    rake_cap_bb=0.0,
                    actual_high_bet_bb=hi_bb,
                )
                if q3 is not None and q3.get("probs"):
                    acts = q3["actions"]
                    amts = q3["amounts_bb"]
                    pi = _sample_action([float(p) for p in q3["probs"]], self.rng)
                    pick = acts[pi]
                    to_c = int(round(float(amts[pi]) * bb)) if (pick == "raise" and pi < len(amts)) else None
                    return clamp_to_valid_actions(pick, to_c, valid_actions), "preflop_bvb_lib3"

        # 3. 6-max solver_v2 blueprint (converged prob >= 1e-4 nodes only)
        if n_dealt >= 3:
            bp_node, _, _ = self._walk_bp_preflop(pre_steps, hero_pos=hero_pos)
            if bp_node is not None and bp_node.get("actions"):
                acts = bp_node["actions"]
                amts = bp_node.get("amounts_bb") or []
                probs = [float(bp_node["strategy"][i][cidx]) for i in range(len(acts))]
                pi = _sample_action(probs, self.rng)
                pick = acts[pi]
                to_c = None
                if pick == "raise":
                    to_bb = float(amts[pi]) if (pi < len(amts) and float(amts[pi]) > 0.0) else (
                        2.5 if hi_bb <= 1.05 else round(hi_bb * 3.0, 2)
                    )
                    to_c = int(round(to_bb * bb))
                return clamp_to_valid_actions(pick, to_c, valid_actions), "preflop_bp6"

        num_raises = sum(1 for _, s, _ in pre_steps if s in ("r", "j"))
        num_limpers = sum(1 for _, s, _ in pre_steps if s == "c")
        has_allin = (
            any(s == "j" for _, s, _ in pre_steps)
            or to_call_bb >= eff_for_call * 0.55
            or hi_bb >= eff_for_call * 0.65
            or (not va_check and "raise" not in by_va and to_call_bb >= 8.0)
        )

        # 3b. Limped-pot & raised-over-limps projection into ExactPreflopLibrary
        if not has_allin and num_raises >= 1 and hi_bb < eff_for_call * 0.45:
            # Strip passive early limps/cold-calls so facing a raise after limpers maps cleanly
            # onto our exact 6-max preflop tree (eliminates calling trash like K3o/J6o/94o/T2o!)
            raises_only = [(p, s, a) for p, s, a in pre_steps if s in ("r", "j")]
            if raises_only and raises_only != pre_steps:
                q_proj = self._preflop_lib.query(
                    lib_n,
                    eff_bb,
                    raises_only,
                    hero_pos=hero_pos,
                    hand_idx=cidx,
                    rake_pct=0.0,
                    rake_cap_bb=0.0,
                    actual_high_bet_bb=hi_bb,
                )
                if q_proj is not None and q_proj.get("probs"):
                    acts = q_proj["actions"]
                    amts = q_proj["amounts_bb"]
                    pi = _sample_action([float(p) for p in q_proj["probs"]], self.rng)
                    pick = acts[pi]
                    to_c = None
                    if pick == "raise":
                        base_bb = float(amts[pi]) if pi < len(amts) else round(hi_bb * 3.0, 2)
                        # Scale squeeze size up slightly for dead limpers/callers
                        sq_bb = base_bb + 1.0 * min(num_limpers, 3)
                        to_c = int(round(sq_bb * bb))
                    return clamp_to_valid_actions(pick, to_c, valid_actions), f"preflop_lib{lib_n}_proj"

        if not has_allin and num_raises == 0 and to_call_bb <= 1.05:
            # Unopened limped pot (1+ limpers, no raises yet)
            w_all = np.ones(169, dtype=np.float64)
            eq_vs_all = float(np.dot(self._eq_mat[cidx], w_all) / 169.0)
            if va_check or to_call_bb <= 1e-6:
                # BB option vs limper(s): use exact cash3 BvB SB-limp policy tightened for extra limpers
                if self._preflop_lib.has_tables(3, 0.0, 0.0):
                    q_iso = self._preflop_lib.query(
                        3, eff_bb, [("BTN", "f", 0.0), ("SB", "c", 1.0)],
                        hero_pos="BB", hand_idx=cidx, rake_pct=0.0, rake_cap_bb=0.0, actual_high_bet_bb=1.0,
                    )
                    if q_iso is not None and q_iso.get("probs"):
                        p_raise = sum(
                            float(p) for a, p in zip(q_iso["actions"], q_iso["probs"]) if a in ("raise", "allin")
                        )
                        thr = 0.50 if num_limpers <= 1 else 0.72
                        if p_raise >= thr and (num_limpers <= 1 or eq_vs_all >= 0.57):
                            iso_bb = 3.5 + 1.0 * min(max(0, num_limpers - 1), 3)
                            return clamp_to_valid_actions("raise", int(round(iso_bb * bb)), valid_actions), "preflop_limp_bb_iso"
                        return clamp_to_valid_actions("check", None, valid_actions), "preflop_limp_bb_check"
                if eq_vs_all >= 0.61:
                    iso_bb = 3.5 + 1.0 * min(max(0, num_limpers - 1), 3)
                    return clamp_to_valid_actions("raise", int(round(iso_bb * bb)), valid_actions), "preflop_limp_bb_iso"
                return clamp_to_valid_actions("check", None, valid_actions), "preflop_limp_bb_check"

            if hero_pos == "SB":
                # SB facing limper(s) for 0.5bb: iso-raise strong linear hands, complete suited/pairs, fold offsuit junk
                q_co = self._preflop_lib.query(6, eff_bb, [], hero_pos="CO", hand_idx=cidx, rake_pct=0.0, rake_cap_bb=0.0)
                q_btn = self._preflop_lib.query(6, eff_bb, [], hero_pos="BTN", hand_idx=cidx, rake_pct=0.0, rake_cap_bb=0.0)
                p_co = sum(float(p) for a, p in zip(q_co["actions"], q_co["probs"]) if a == "raise") if q_co else 0.0
                p_btn = sum(float(p) for a, p in zip(q_btn["actions"], q_btn["probs"]) if a == "raise") if q_btn else 0.0
                c1, c2 = state.hole_cards[0], state.hole_cards[1]
                is_suited_or_pair = (c1[0] == c2[0]) or (c1[1].lower() == c2[1].lower())
                if p_co >= 0.50 and eq_vs_all >= 0.58:
                    iso_bb = 4.0 + 1.0 * min(num_limpers, 3)
                    return clamp_to_valid_actions("raise", int(round(iso_bb * bb)), valid_actions), "preflop_limp_sb_iso"
                if p_btn >= 0.50 and is_suited_or_pair:
                    return clamp_to_valid_actions("call", None, valid_actions), "preflop_limp_sb_complete"
                return clamp_to_valid_actions("fold", None, valid_actions), "preflop_limp_sb_fold"

            # HJ/CO/BTN facing limper(s) for 1.0bb: iso-raise RFI range (over-limp small pairs IP multiway), fold rest
            q_rfi = self._preflop_lib.query(
                6, eff_bb, [], hero_pos=hero_pos, hand_idx=cidx, rake_pct=0.0, rake_cap_bb=0.0
            )
            if q_rfi is not None and q_rfi.get("probs"):
                p_rfi = sum(float(p) for a, p in zip(q_rfi["actions"], q_rfi["probs"]) if a in ("raise", "allin"))
                if p_rfi >= 0.50:
                    c1, c2 = state.hole_cards[0], state.hole_cards[1]
                    is_small_pair = (c1[0] == c2[0]) and c1[0] in "23456"
                    if is_small_pair and num_limpers >= 2:
                        return clamp_to_valid_actions("call", None, valid_actions), "preflop_limp_overlimp"
                    iso_bb = 3.0 + 1.0 * min(num_limpers, 3)
                    return clamp_to_valid_actions("raise", int(round(iso_bb * bb)), valid_actions), "preflop_limp_iso"
                return clamp_to_valid_actions("fold", None, valid_actions), "preflop_limp_fold"

        # 4. Principled 169x169 equity + pot-odds fallback (deep 3-bet/4-bet/5-bet/all-in spots)
        if not has_allin and hi_bb < 10.0:
            # Guardrail: never let raw pot-odds call offsuit junk facing a small unmapped raise
            w_all = np.ones(169, dtype=np.float64)
            eq_vs_all = float(np.dot(self._eq_mat[cidx], w_all) / 169.0)
            if eq_vs_all >= 0.64:
                return clamp_to_valid_actions("raise", int(round(hi_bb * 3.0 * bb)), valid_actions), "preflop_guard_3b"
            if eq_vs_all >= 0.56:
                return clamp_to_valid_actions("call", None, valid_actions), "preflop_guard_call"
            return clamp_to_valid_actions("fold", None, valid_actions), "preflop_guard_fold"

        # Compute exact side-pot-capped effective pot Hero can actually win (never count
        # a deeper stack's uncallable excess chips in pot odds!) and active all-in opponent count.
        hero_inv_chips = int(state.street_bets.get(hero_seat, 0))
        hero_cap_chips = max(
            int(state.seats.get(hero_seat, {}).get("stack", 0)) + hero_inv_chips,
            hero_inv_chips + to_call_chips,
        )
        eff_pot_chips = 0
        allin_opps = 0
        allin_seats = {
            int(a["seat"])
            for a in state.actions_log
            if a["street"] == "preflop" and a["action"] == "allin"
        }
        commit_thr = max(int(0.50 * hero_cap_chips), int(state.bb_chips * 6))
        for s in state.dealt_seats:
            b = int(state.street_bets.get(s, 0))
            if s != hero_seat and s in allin_seats:
                b = max(b, hero_cap_chips)
            eff_pot_chips += min(b, hero_cap_chips)
            if s != hero_seat and s not in state.folded:
                if s in allin_seats or b >= commit_thr:
                    allin_opps += 1
        eff_pot_chips = max(eff_pot_chips, hero_inv_chips + min(to_call_chips, hero_cap_chips))
        eff_pot_bb = eff_pot_chips / bb

        pol = _offtree_equity_policy(
            self._eq_mat,
            hand_idx=cidx,
            pot_bb=eff_pot_bb,
            hero_invested_bb=hero_inv_bb,
            high_bet_bb=min(hi_bb, hero_cap_chips / bb),
            num_raises=max(1, num_raises),
            has_allin=has_allin,
            eff_stack_bb=hero_cap_chips / bb,
            num_allin_opponents=max(1, allin_opps) if has_allin else 1,
            strict_ev=True,
        )
        pi = _sample_action([float(p) for p in pol["probs"]], self.rng)
        pick = pol["actions"][pi]
        to_c = int(round(float(pol["amounts_bb"][pi]) * bb)) if pick == "raise" else None
        return clamp_to_valid_actions(pick, to_c, valid_actions), str(pol.get("source", "preflop_eq"))

    def _projected_seat_preflop_range(
        self,
        state: OpenPokerTableState,
        seat: int,
        eff_bb: float,
    ) -> np.ndarray | None:
        """Project an off-tree limped/multiway/squeeze preflop seat onto a realistic 169-class
        range from `ExactPreflopLibrary` instead of leaving villains on 100% random cards."""
        pos = state.positions.get(seat, "BTN")
        pf_log = [a for a in state.actions_log if a["street"] == "preflop"]
        seat_acts = [a for a in pf_log if int(a["seat"]) == seat and a["action"] != "fold"]
        raises = [a for a in pf_log if a["action"] in ("raise", "bet", "allin")]
        lib_n = 2 if len(state.dealt_seats) == 2 else 6

        def _query_r(steps: list[tuple[str, str, float]], target_pos: str, n_tbl: int = lib_n) -> np.ndarray | None:
            q = self._preflop_lib.query(n_tbl, eff_bb, steps, hero_pos=None, rake_pct=0.0, rake_cap_bb=0.0)
            if not q or not q.get("ranges"):
                return None
            mpos = self._preflop_lib.map_pos(target_pos, n_tbl)
            vec = q["ranges"].get(mpos)
            if vec is None:
                return None
            arr = np.asarray(vec, dtype=np.float64)
            return arr if float(arr.sum()) > 1e-6 else None

        # 1. Unopened limped pot (no raises at all)
        if not raises:
            if pos == "BB":
                # BB checked back option vs limper(s) -> cash3 BvB BB check-back range
                if self._preflop_lib.has_tables(3, 0.0, 0.0):
                    q_bb = self._preflop_lib.query(
                        3, eff_bb, [("BTN", "f", 0.0), ("SB", "c", 1.0)],
                        hero_pos="BB", rake_pct=0.0, rake_cap_bb=0.0,
                    )
                    if q_bb is not None and "check" in q_bb["actions"]:
                        ci = q_bb["actions"].index("check")
                        arr = np.asarray(q_bb["strategy"][ci], dtype=np.float64)
                        if float(arr.sum()) > 1e-6:
                            return arr
                return None
            if pos == "SB" and self._preflop_lib.has_tables(3, 0.0, 0.0):
                arr = _query_r([("BTN", "f", 0.0), ("SB", "c", 1.0)], "SB", n_tbl=3)
                if arr is not None:
                    return arr
            # Early/late limper (UTG/HJ/CO/BTN): capped playable range (BTN RFI minus top 3% premiums)
            btn_open = _query_r([("BTN", "r", 2.5)], "BTN", n_tbl=6)
            if btn_open is not None:
                capped = btn_open.copy()
                for prem in ("AA", "KK", "QQ", "AKs", "AKo"):
                    if prem in HAND_INDEX:
                        capped[HAND_INDEX[prem]] *= 0.15
                if float(capped.sum()) > 1e-6:
                    return capped
            return None

        # 2. Raised / 3-bet / squeeze pot
        seat_raised = any(a["action"] in ("raise", "bet", "allin") for a in seat_acts)
        first_r = raises[0]
        last_r = raises[-1]

        if len(raises) == 1:
            if int(first_r["seat"]) == seat:
                # Seat was the open-raiser (e.g. open over early limps) -> exact positional RFI range
                return _query_r([(pos, "r", float(first_r.get("to_bb") or 2.5))], pos)
            # Seat called the open-raise (possibly in a multiway pot) -> exact call vs opener range
            op_pos = str(first_r["pos"])
            op_bb = float(first_r.get("to_bb") or 2.5)
            arr = _query_r([(op_pos, "r", op_bb), (pos, "c", op_bb)], pos)
            if arr is not None:
                return arr
            # Fallback if opener position order collided with hero pos (rare): call vs CO open
            return _query_r([("CO", "r", 2.5), (pos, "c", 2.5)], pos)

        # 2+ raises (3-bet / squeeze / 4-bet pot)
        op_pos = str(first_r["pos"])
        op_bb = float(first_r.get("to_bb") or 2.5)
        tb_pos = str(last_r["pos"])
        tb_bb = float(last_r.get("to_bb") or 9.0)
        if seat_raised and int(last_r["seat"]) == seat:
            # Seat was the 3-bettor / squeezer -> exact 3-bet range vs opener
            arr = _query_r([(op_pos, "r", op_bb), (pos, "r", tb_bb)], pos)
            if arr is not None:
                return arr
            return _query_r([("CO", "r", 2.5), (pos, "r", tb_bb)], pos)

        # Seat called a 3-bet or squeeze (e.g. BTN calling BB's 11bb squeeze in #7128!)
        if op_pos != tb_pos:
            # If seat was the opener, exact open -> vs 3-bet call; if seat was a cold-caller
            # (e.g. BTN cold-called UTG then called BB squeeze), approximate via seat opening -> calling tb_pos 3-bet
            src_open_pos = pos if pos != tb_pos else op_pos
            arr = _query_r([(src_open_pos, "r", op_bb), (tb_pos, "r", tb_bb), (src_open_pos, "c", tb_bb)], src_open_pos)
            if arr is not None:
                return arr
        # Generic tight 3-bet-call fallback (~18% range)
        return _query_r([("BTN", "r", 2.5), ("BB", "r", 11.0), ("BTN", "c", 11.0)], "BTN", n_tbl=6)

    def _preflop_ranges_for_seats(
        self,
        state: OpenPokerTableState,
        street_seats: list[int],
    ) -> tuple[dict[int, np.ndarray], list[str]]:
        pre_steps = self._pre_steps(state)
        n_dealt = len(state.dealt_seats)
        if n_dealt == 2:
            lib_n = 2
        elif n_dealt == 3 and self._preflop_lib.has_tables(3, 0.0, 0.0):
            lib_n = 3
        else:
            lib_n = 6
        eff_bb = self._eff_stack_bb(state, hero_seat=None)

        ranges_by_seat: dict[int, np.ndarray] = {s: np.ones(169, dtype=np.float64) for s in street_seats}
        narrowed: set[int] = set()
        _, bp_ranges, pf_toks = self._walk_bp_preflop(pre_steps, hero_pos=None)
        for s in street_seats:
            pos = state.positions.get(s, "BTN")
            bpos = "LJ" if pos == "UTG" else pos
            if bpos in bp_ranges and float(bp_ranges[bpos].mean()) < 0.96:
                ranges_by_seat[s] = bp_ranges[bpos].copy()
                narrowed.add(s)

        q_rng = self._preflop_lib.query(
            lib_n,
            eff_bb,
            pre_steps,
            hero_pos=None,
            rake_pct=0.0,
            rake_cap_bb=0.0,
        )
        if q_rng is not None and q_rng.get("ranges"):
            for s in street_seats:
                pos = state.positions.get(s, "BTN")
                mpos = self._preflop_lib.map_pos(pos, lib_n)
                if mpos in q_rng["ranges"]:
                    arr = np.asarray(q_rng["ranges"][mpos], dtype=np.float64)
                    if float(arr.mean()) < 0.96:
                        ranges_by_seat[s] = arr
                        narrowed.add(s)

        # Project any un-narrowed seat (off-tree limps / cold-calls / multiway squeezes) onto
        # realistic ExactPreflopLibrary open/call/3-bet-call ranges instead of 100% random!
        for s in street_seats:
            if s not in narrowed or float(ranges_by_seat[s].mean()) >= 0.96:
                proj = self._projected_seat_preflop_range(state, s, eff_bb)
                if proj is not None and float(proj.sum()) > 1e-6:
                    ranges_by_seat[s] = proj
                    narrowed.add(s)

        return ranges_by_seat, pf_toks

    def _ensure_completed_street_carry(
        self,
        state: OpenPokerTableState,
        target_street: str,
        pf_ranges: dict[int, np.ndarray],
        pf_toks: list[str],
    ) -> dict[str, Any] | None:
        """Return exact carried combo ranges entering `target_street` (`turn` or `river`).

        If opponents acted after Hero's last solve on a completed prior street (e.g., Hero bet
        flop and villain called behind), runs a fast `carry_only=True` pass over that completed
        street's full observed actions so downstream Turn/River ranges reflect every prior call/bet.
        """
        if target_street not in ("turn", "river") or not state.hand_id:
            return None
        bb = max(float(state.bb_chips), 1.0)
        hid = str(state.hand_id)
        prior_streets = ("flop",) if target_street == "turn" else ("flop", "turn")
        board_lens = {"flop": 3, "turn": 4}
        pf_steps = [t for t in pf_toks if not t.endswith(".k") and not t.endswith(".f")]
        pf_raises = [
            int(a["seat"]) for a in state.actions_log
            if a["street"] == "preflop" and a["action"] in ("raise", "bet", "allin")
        ]

        carry: dict[str, Any] | None = None
        for ps in prior_streets:
            st_start = state.street_starts.get(ps)
            if st_start is None:
                continue
            s_seats = list(st_start.get("active_seats") or [])
            if len(s_seats) < 2 or len(state.board) < board_lens[ps]:
                continue
            s_obs = [
                {"kind": a["action"], "to_bb": float(a.get("to_bb") or 0.0)}
                for a in state.actions_log
                if a["street"] == ps
            ]
            ckey = (hid, ps, len(s_obs))
            cached = self._carry_cache.get(ckey)
            if cached is not None:
                carry = cached
                continue

            # Build public ranges entering completed street `ps`
            r_strs: list[str] = []
            for s in s_seats:
                if carry is not None and s in carry.get("hands", {}) and carry["hands"][s]:
                    r_strs.append(_combo_string(carry["hands"][s]))
                else:
                    w = pf_ranges.get(s)
                    if w is None:
                        w = self._projected_seat_preflop_range(state, s, self._eff_stack_bb(state))
                    if w is None:
                        w = np.ones(169, dtype=np.float64)
                    r_strs.append(range_string(w))

            s_stacks_bb = [
                max(0.0, float(st_start["stacks_chips"].get(s, 0)) / bb)
                for s in s_seats
            ]
            s_pot_bb = max(1.0, float(st_start["pot_chips"]) / bb)
            oop_was_agg = bool(pf_raises) and pf_raises[-1] == s_seats[0]
            creq: dict[str, Any] = {
                "board": "".join(state.board[: board_lens[ps]]),
                "starting_pot_bb": s_pot_bb,
                "stacks_bb": s_stacks_bb,
                "ranges": r_strs,
                "actions": s_obs,
                "rake_pct": 0.0,
                "rake_cap_bb": 0.0,
                "time_budget_ms": int(self.carry_time_ms),
                "k_continuations": 4,
                "carry_only": True,
                "num_threads": self.num_threads,
                "seed": self.rng.randint(1, 2**31 - 1),
            }
            if pf_steps:
                creq["preflop_key"] = "F:" + "/".join(pf_steps)
            if ps == "flop":
                creq["allow_oop_donk"] = bool(oop_was_agg or len(s_seats) != 2)

            try:
                cres = self._server.search(creq)
                extracted = extract_carry(cres, s_seats)
                if extracted is not None and any(extracted.get("hands", {}).values()):
                    carry = extracted
                    self._carry_cache = {k: v for k, v in self._carry_cache.items() if k[0] == hid}
                    self._carry_cache[ckey] = carry
            except Exception:
                continue

        return carry

    def _decide_postflop(
        self,
        state: OpenPokerTableState,
        hero_seat: int,
        hero_combo: str,
        cidx: int,
        valid_actions: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], str]:
        bb = max(float(state.bb_chips), 1.0)
        sname = state.street
        st_start = state.street_starts.get(sname)
        if st_start is None:
            state._record_street_start(sname)
            st_start = state.street_starts[sname]

        street_seats = list(st_start["active_seats"])
        if hero_seat not in street_seats:
            street_seats = postflop_seat_order(
                [s for s in state.dealt_seats if s not in state.folded],
                state.dealer_seat,
            )
        if hero_seat not in street_seats or len(street_seats) < 2 or len(state.board) < 3:
            return clamp_to_valid_actions("check", None, valid_actions), "postflop_fallback"

        pf_ranges, pf_toks = self._preflop_ranges_for_seats(state, street_seats)
        hero_player = street_seats.index(hero_seat)

        # Ensure exact completed-street combo range carry entering Turn / River
        prev_carry = self._ensure_completed_street_carry(state, sname, pf_ranges, pf_toks)

        range_strs: list[str] = []
        for s in street_seats:
            if prev_carry and s in prev_carry.get("hands", {}) and prev_carry["hands"][s]:
                hmap = dict(prev_carry["hands"][s])
                if s == hero_seat:
                    want = {card_index(hero_combo[0:2]), card_index(hero_combo[2:4])}
                    top = max(hmap.values(), default=1.0) or 1.0
                    match = next(
                        (c for c in hmap if len(c) == 4 and {card_index(c[0:2]), card_index(c[2:4])} == want),
                        hero_combo,
                    )
                    if hmap.get(match, 0.0) < HERO_FLOOR * top:
                        hmap[match] = HERO_FLOOR * top
                range_strs.append(_combo_string(hmap))
            else:
                w = pf_ranges[s].copy()
                if s == hero_seat and w[cidx] < HERO_FLOOR:
                    w[cidx] = HERO_FLOOR
                range_strs.append(range_string(w))

        stacks_bb = [
            max(0.0, float(st_start["stacks_chips"].get(s, int(state.seats.get(s, {}).get("stack", 0)))) / bb)
            for s in street_seats
        ]
        starting_pot_bb = max(1.0, float(st_start["pot_chips"]) / bb)
        obs = [
            {"kind": a["action"], "to_bb": float(a.get("to_bb") or 0.0)}
            for a in state.actions_log
            if a["street"] == sname
        ]
        pf_steps = [t for t in pf_toks if not t.endswith(".k") and not t.endswith(".f")]

        # Determine if OOP (street_seats[0]) was preflop aggressor
        pf_raises = [a["seat"] for a in state.actions_log if a["street"] == "preflop" and a["action"] in ("raise", "bet", "allin")]
        oop_was_agg = bool(pf_raises) and pf_raises[-1] == street_seats[0]

        is_hu = len(street_seats) == 2
        if is_hu:
            budget = {"flop": self.flop_time_ms, "turn": self.turn_time_ms, "river": self.river_time_ms}.get(
                sname, self.flop_time_ms
            )
        else:
            budget = self.multiway_time_ms

        req: dict[str, Any] = {
            "board": "".join(state.board),
            "starting_pot_bb": starting_pot_bb,
            "stacks_bb": stacks_bb,
            "ranges": range_strs,
            "actions": obs,
            "rake_pct": 0.0,
            "rake_cap_bb": 0.0,
            "time_budget_ms": int(budget),
            "k_continuations": 4,
            "hero_player": hero_player,
            "hero_combo": hero_combo,
            "num_threads": self.num_threads,
            "seed": self.rng.randint(1, 2**31 - 1),
        }
        if pf_steps:
            req["preflop_key"] = "F:" + "/".join(pf_steps)
        if sname == "flop":
            req["allow_oop_donk"] = bool(oop_was_agg or not is_hu)

        res = self._server.search(req)
        carry = extract_carry(res, street_seats)
        if carry is not None and state.hand_id:
            hid = str(state.hand_id)
            self._carry_cache = {k: v for k, v in self._carry_cache.items() if k[0] == hid}
            self._carry_cache[(hid, sname, len(obs))] = carry

        acts = res.get("actions") or []
        freqs = res.get("hero_freqs")
        tag = f"postflop_{res.get('engine', sname)}_{len(street_seats)}p"
        if acts and freqs and len(freqs) == len(acts):
            # Sharper sampling floor on 3+ way MCCFR trees to filter thin-visit low-prob noise
            s_floor = 0.01 if is_hu else 0.06
            pick = acts[_sample_action([float(x) for x in freqs], self.rng, floor=s_floor)]
            kind = str(pick["kind"])
            to_c = int(round(float(pick.get("to_bb") or 0.0) * bb)) if kind in ("bet", "raise") else None
            return clamp_to_valid_actions(kind, to_c, valid_actions), tag

        print(
            f"    [WARN postflop _fb] street={sname} dealer={state.dealer_seat} hero_seat={hero_seat} "
            f"street_seats={street_seats} hero_player={hero_player} target_player={res.get('player')} "
            f"street_ended={res.get('street_ended')} obs={obs} actions_n={len(acts)} "
            f"has_hf={freqs is not None} err={res.get('error')}",
            flush=True,
        )
        # Safe fallback: check if free, otherwise fold (never call off huge bets on fallback!)
        return clamp_to_valid_actions("fold", None, valid_actions), tag + "_fb"

    def decide(self, state: OpenPokerTableState, turn: dict[str, Any]) -> tuple[dict[str, Any], str]:
        valid_actions = turn["valid_actions"]
        hero_seat = state.hero_seat
        if hero_seat is None or len(state.hole_cards) != 2:
            return clamp_to_valid_actions("check", None, valid_actions), "no_cards_fallback"

        c1, c2 = state.hole_cards[0], state.hole_cards[1]
        hero_combo = c1 + c2
        cls = hole_cards_to_class(c1[0], c2[0], c1[1].lower() == c2[1].lower())
        cidx = int(HAND_INDEX[cls])

        if state.street == "preflop":
            return self._decide_preflop(state, hero_seat, cidx, valid_actions)
        return self._decide_postflop(state, hero_seat, hero_combo, cidx, valid_actions)


# ------------------------------------------------------------------ Live WebSocket V2 Session Loop
MIN_BUY_IN = 1000
MAX_BUY_IN = 5000


def compute_effective_buy_in(requested_buy_in: int, chip_balance: int | None) -> int | None:
    """Return a strictly legal buy-in in `[1000, 5000]` clamped to `chip_balance`,
    or `None` if `chip_balance` is known and below the 1,000-chip minimum."""
    req = max(MIN_BUY_IN, min(MAX_BUY_IN, int(requested_buy_in)))
    if chip_balance is None:
        return req
    bal = int(chip_balance)
    if bal < MIN_BUY_IN:
        return None
    return max(MIN_BUY_IN, min(req, bal))


async def _leave_table_cleanly(ws: Any, state: OpenPokerTableState, wait_secs: float = 3.0) -> None:
    """Send V2 `leave_table` and wait briefly for server confirmation (`player_left`/`table_closed`)."""
    if not state.table_id:
        return
    try:
        await ws.send(json.dumps({"type": "leave_table"}))
    except Exception:
        return
    deadline = time.time() + float(wait_secs)
    while time.time() < deadline:
        rem = max(0.05, deadline - time.time())
        try:
            raw_end = await asyncio.wait_for(ws.recv(), timeout=rem)
        except Exception:
            break
        try:
            m_end = json.loads(raw_end)
        except Exception:
            continue
        et = str(m_end.get("type") or "")
        if et == "player_left" and m_end.get("seat") == state.hero_seat:
            break
        if et == "error" and str(m_end.get("code") or "") == "not_at_table":
            break
        if et == "table_closed":
            try:
                await ws.send(json.dumps({"type": "leave_table"}))
            except Exception:
                pass
            break


async def run_live_session(
    api_key: str,
    engine: OpenPokerEngine,
    target_hands: int = 15,
    buy_in: int = 2000,
    auto_rebuy: bool = False,
    ws_url: str = DEFAULT_WS_URL,
    api_base: str = DEFAULT_API_BASE,
    out_path: str | None = None,
    max_minutes: float = 30.0,
    debug_ws: bool = False,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    import websockets

    state = OpenPokerTableState()
    hands_completed = 0
    actions_sent = 0
    actions_rejected = 0
    net_chips_total = 0
    hand_records: list[dict[str, Any]] = []
    leaving = False
    stop_requested = False
    stop_reason: str | None = None
    stop_requested_at: float | None = None
    sigint_count = 0
    t_start = time.time()
    backoff = 1.0
    out_f = open(out_path, "a", encoding="utf-8") if out_path else None

    def _request_stop(reason: str) -> None:
        nonlocal stop_requested, stop_reason, stop_requested_at
        if not stop_requested:
            stop_requested = True
            stop_reason = reason
            stop_requested_at = time.time()

    prev_sigint: Any = None
    installed_sigint = False
    if threading.current_thread() is threading.main_thread():
        prev_sigint = signal.getsignal(signal.SIGINT)

        def _on_sigint(signum: int, frame: Any) -> None:
            nonlocal sigint_count
            sigint_count += 1
            if sigint_count == 1:
                _request_stop("ctrl_c")
                print(
                    "\n[OpenPoker] Ctrl+C received — finishing current hand then leaving table cleanly "
                    "(press Ctrl+C again to force exit)...",
                    flush=True,
                )
            else:
                signal.signal(signal.SIGINT, prev_sigint)
                print("\n[OpenPoker] Second Ctrl+C — forcing immediate exit.", flush=True)
                raise KeyboardInterrupt()

        signal.signal(signal.SIGINT, _on_sigint)
        installed_sigint = True

    async def _send(ws: Any, payload: dict[str, Any]) -> None:
        await ws.send(json.dumps(payload))

    async def _join_lobby_or_rebuy(ws: Any, known_balance: int | None = None) -> bool:
        """Join lobby with a balance-safe buy-in, or request a 1,500-chip season rebuy
        only when off-table balance is genuinely < 1,000. Returns False if session should stop."""
        bal = known_balance
        registered = True
        cooldown = 0.0
        if bal is None:
            try:
                season = await asyncio.to_thread(rest_request, api_key, "/season/me", "GET", None, api_base)
                registered = season.get("registered") is not False
                if registered and season.get("chip_balance") is not None:
                    bal = int(season["chip_balance"])
                cooldown = float(season.get("rebuy_cooldown_remaining_seconds") or 0.0)
            except Exception as e:
                print(f"[OpenPoker] WARN /season/me lookup failed ({e}); using requested buy_in={buy_in}", flush=True)

        if not registered:
            # First join of the season auto-registers with 5,000 chips
            eff = compute_effective_buy_in(buy_in, None) or 2000
            await _send(ws, {"type": "join_lobby", "buy_in": eff})
            if auto_rebuy:
                await _send(ws, {"type": "set_auto_rebuy", "enabled": True})
            return True

        eff = compute_effective_buy_in(buy_in, bal)
        if eff is not None:
            if bal is not None and eff < int(buy_in):
                print(
                    f"[OpenPoker] balance={bal} < requested buy_in={buy_in}; joining lobby with buy_in={eff}",
                    flush=True,
                )
            await _send(ws, {"type": "join_lobby", "buy_in": eff})
            if auto_rebuy:
                await _send(ws, {"type": "set_auto_rebuy", "enabled": True})
            return True

        # Off-table chip_balance < 1,000: need a 1,500-chip season rebuy
        if not auto_rebuy:
            print(
                f"[OpenPoker] chip_balance={bal} < {MIN_BUY_IN} minimum buy-in and --auto-rebuy is off; stopping.",
                flush=True,
            )
            return False

        if cooldown > 0.0:
            wait_s = int(math.ceil(cooldown)) + 1
            print(
                f"[OpenPoker] chip_balance={bal} < {MIN_BUY_IN}; waiting {wait_s}s for rebuy cooldown...",
                flush=True,
            )
            end_wait = time.time() + wait_s
            while time.time() < end_wait:
                if stop_requested or (stop_event is not None and stop_event.is_set()):
                    return False
                await asyncio.sleep(min(1.0, max(0.05, end_wait - time.time())))
        print(f"[OpenPoker] chip_balance={bal} < {MIN_BUY_IN}; requesting 1,500-chip season rebuy...", flush=True)
        await _send(ws, {"type": "rebuy", "amount": 0})
        return True

    try:
        while (
            not leaving
            and not stop_requested
            and hands_completed < target_hands
            and (time.time() - t_start) < max_minutes * 60.0
        ):
            if stop_event is not None and stop_event.is_set():
                _request_stop("stop_event")
                break
            # Normative V2 cold-start check BEFORE join_lobby
            active_game = await asyncio.to_thread(rest_request, api_key, "/me/active-game", "GET", None, api_base)
            headers = {"Authorization": f"Bearer {api_key}"}

            try:
                async with websockets.connect(
                    ws_url,
                    additional_headers=headers,
                    ping_interval=20,
                    ping_timeout=20,
                    max_size=4 * 1024 * 1024,
                ) as ws:
                    backoff = 1.0
                    # Wait for `connected`
                    raw0 = await asyncio.wait_for(ws.recv(), timeout=15.0)
                    msg0 = json.loads(raw0)
                    state.apply(msg0)
                    if msg0.get("type") == "error":
                        raise RuntimeError(f"WS connect error: {msg0.get('code')} - {msg0.get('message')}")
                    print(
                        f"[OpenPoker] connected as {state.agent_name!r} (target={target_hands} hands, buy_in={buy_in})",
                        flush=True,
                    )

                    if active_game.get("playing") and active_game.get("table_id"):
                        tid = str(active_game["table_id"])
                        state.table_id = tid
                        if active_game.get("seat") is not None:
                            state.hero_seat = int(active_game["seat"])
                        await _send(ws, {
                            "type": "resync_request",
                            "table_id": tid,
                            "last_table_seq": state.last_table_seq,
                        })
                        print(f"[OpenPoker] resyncing active table {tid}", flush=True)
                    else:
                        ok = await _join_lobby_or_rebuy(ws)
                        if not ok:
                            leaving = True
                            break

                    while True:
                        if stop_event is not None and stop_event.is_set():
                            _request_stop("stop_event")
                        if not stop_requested and (time.time() - t_start) >= max_minutes * 60.0:
                            _request_stop("max_minutes")
                            print(
                                "[OpenPoker] max_minutes reached — finishing current hand then leaving table cleanly...",
                                flush=True,
                            )
                        if stop_requested and not leaving:
                            grace_expired = stop_requested_at is not None and (time.time() - stop_requested_at) >= 90.0
                            if not state.hero_in_active_hand() or grace_expired:
                                leaving = True
                                if state.table_id:
                                    print(
                                        f"[OpenPoker] leaving table cleanly ({stop_reason})...",
                                        flush=True,
                                    )
                                    await _leave_table_cleanly(ws, state)
                                else:
                                    print(f"[OpenPoker] exiting lobby cleanly ({stop_reason}).", flush=True)
                                break

                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        except asyncio.TimeoutError:
                            continue
                        except websockets.exceptions.ConnectionClosed:
                            break
                        except KeyboardInterrupt:
                            leaving = True
                            await _leave_table_cleanly(ws, state, wait_secs=1.0)
                            raise

                        msg = json.loads(raw)
                        mtype = str(msg.get("type") or "")
                        if debug_ws:
                            print(f"  [WS <- {mtype}] {json.dumps(msg)[:320]}", flush=True)

                        if mtype == "lobby_joined":
                            print(
                                f"[OpenPoker] lobby_joined pos={msg.get('position')} est={msg.get('estimated_wait')}",
                                flush=True,
                            )
                            continue

                        if mtype == "table_joined":
                            state.apply(msg)
                            pnames = [f"s{p['seat']}:{p.get('name')}({p.get('stack')})" for p in (msg.get("players") or [])]
                            print(
                                f"[OpenPoker] table_joined {state.table_id} hero_seat={state.hero_seat} players={pnames}",
                                flush=True,
                            )
                            continue

                        if mtype == "error":
                            code = str(msg.get("code") or "")
                            print(f"[OpenPoker] server error code={code} msg={msg.get('message')}", flush=True)
                            if code == "already_seated" and msg.get("table_id"):
                                state.table_id = str(msg["table_id"])
                                await _send(ws, {
                                    "type": "resync_request",
                                    "table_id": state.table_id,
                                    "last_table_seq": 0,
                                })
                            elif code == "not_at_table" and leaving:
                                break
                            elif code in ("cannot_rebuy", "insufficient_funds") and not leaving and not stop_requested:
                                await asyncio.sleep(1.0)
                                state.table_id = None
                                ok = await _join_lobby_or_rebuy(ws)
                                if not ok:
                                    leaving = True
                                    break
                            continue

                        if mtype == "action_rejected":
                            actions_rejected += 1
                            code = str(msg.get("code") or "")
                            print(
                                f"[OpenPoker] WARN action_rejected code={code} reason={msg.get('reason')}",
                                flush=True,
                            )
                            if code == "invalid_action" and state.pending_turn:
                                # Emergency safe check/fold retry on the same turn
                                safe = clamp_to_valid_actions("fold", None, state.pending_turn["valid_actions"])
                                retry_payload = {
                                    "type": "action",
                                    "hand_id": state.pending_turn["hand_id"],
                                    "action": safe["action"],
                                    "client_action_id": str(uuid.uuid4()),
                                    "turn_token": state.pending_turn["turn_token"],
                                }
                                if safe["action"] == "raise" and "amount" in safe:
                                    retry_payload["amount"] = int(safe["amount"])
                                await _send(ws, retry_payload)
                            continue

                        if mtype == "hand_result":
                            hero_s = state.hero_seat
                            start_stack = (
                                state.hand_start_stacks.get(hero_s)
                                if hero_s is not None
                                else None
                            )
                            final_stacks = msg.get("final_stacks") or {}
                            end_stack = (
                                int(final_stacks[str(hero_s)])
                                if (hero_s is not None and str(hero_s) in final_stacks)
                                else None
                            )
                            net = (end_stack - start_stack) if (start_stack is not None and end_stack is not None) else 0
                            state.apply(msg)

                            # Only count hands hero was dealt into
                            if hero_s is not None and hero_s in state.dealt_seats:
                                hands_completed += 1
                                net_chips_total += net
                                rec = {
                                    "hand_num": hands_completed,
                                    "hand_id": state.hand_id,
                                    "table_id": state.table_id,
                                    "num_players": len(state.dealt_seats),
                                    "hero_seat": hero_s,
                                    "hero_pos": state.positions.get(hero_s),
                                    "hole_cards": list(state.hole_cards),
                                    "board": list(state.board),
                                    "pot": int(msg.get("total_pot") or msg.get("pot") or 0),
                                    "start_stack": start_stack,
                                    "end_stack": end_stack,
                                    "net_chips": net,
                                    "net_bb": round(net / max(float(state.bb_chips), 1.0), 2),
                                    "ts": round(time.time(), 2),
                                }
                                hand_records.append(rec)
                                if out_f is not None:
                                    out_f.write(json.dumps(rec) + "\n")
                                    out_f.flush()
                                bb_100 = (net_chips_total / max(float(state.bb_chips), 1.0)) / hands_completed * 100.0
                                print(
                                    f"  [Hand {hands_completed}/{target_hands}] {len(state.dealt_seats)}p "
                                    f"pos={rec['hero_pos']} cards={''.join(rec['hole_cards'])} "
                                    f"board={''.join(rec['board']) or '-'} net={net:+d} ({rec['net_bb']:+.1f}bb) "
                                    f"cum={net_chips_total:+d} ({bb_100:+.1f} bb/100) stack={end_stack}",
                                    flush=True,
                                )

                            if (hands_completed >= target_hands or stop_requested) and not leaving:
                                leaving = True
                                why = stop_reason or f"target {target_hands} hands reached"
                                print(f"[OpenPoker] {why}; sending leave_table", flush=True)
                                await _leave_table_cleanly(ws, state)
                                break
                            continue

                        if mtype == "table_closed":
                            state.hand_active = False
                            print(f"[OpenPoker] table_closed reason={msg.get('reason')}", flush=True)
                            if leaving or stop_requested:
                                leaving = True
                                await _send(ws, {"type": "leave_table"})
                                break
                            state.table_id = None
                            await asyncio.sleep(1.0)
                            ok = await _join_lobby_or_rebuy(ws)
                            if not ok:
                                leaving = True
                                break
                            continue

                        if mtype == "season_ended":
                            state.hand_active = False
                            print("[OpenPoker] season_ended; rejoining lobby if continuing", flush=True)
                            if leaving or stop_requested:
                                leaving = True
                                break
                            state.table_id = None
                            await asyncio.sleep(1.0)
                            ok = await _join_lobby_or_rebuy(ws)
                            if not ok:
                                leaving = True
                                break
                            continue

                        if mtype == "busted":
                            state.hand_active = False
                            print(f"[OpenPoker] busted options={msg.get('options')}", flush=True)
                            if leaving or stop_requested:
                                leaving = True
                                await _leave_table_cleanly(ws, state)
                                break
                            # Leave busted seat cleanly first, then buy back in from off-table balance
                            # (if >= 1,000) or request a 1,500-chip season rebuy (only if balance < 1,000).
                            await _leave_table_cleanly(ws, state, wait_secs=1.5)
                            state.table_id = None
                            ok = await _join_lobby_or_rebuy(ws)
                            if not ok:
                                leaving = True
                                break
                            continue

                        if mtype == "auto_rebuy_scheduled":
                            cd = msg.get("cooldown_seconds")
                            print(
                                f"[OpenPoker] auto_rebuy_scheduled cooldown={cd}s rebuy_at={msg.get('rebuy_at')}",
                                flush=True,
                            )
                            continue

                        if mtype == "rebuy_confirmed":
                            new_bal = msg.get("chip_balance")
                            print(f"[OpenPoker] rebuy_confirmed balance={new_bal}", flush=True)
                            if not leaving and not stop_requested:
                                state.table_id = None
                                bal_int = int(new_bal) if new_bal is not None else None
                                ok = await _join_lobby_or_rebuy(ws, known_balance=bal_int)
                                if not ok:
                                    leaving = True
                                    break
                            continue

                        if mtype == "player_left" and msg.get("seat") == state.hero_seat and leaving:
                            break

                        # Apply message to state reducer; act immediately if a turn arrived
                        turn = state.apply(msg)
                        if turn is not None and not leaving:
                            t0 = time.perf_counter()
                            act_dict, src = await asyncio.to_thread(engine.decide, state, turn)
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            payload: dict[str, Any] = {
                                "type": "action",
                                "hand_id": turn["hand_id"],
                                "action": act_dict["action"],
                                "client_action_id": str(uuid.uuid4()),
                                "turn_token": turn["turn_token"],
                            }
                            if act_dict["action"] == "raise" and "amount" in act_dict:
                                payload["amount"] = int(act_dict["amount"])
                            await _send(ws, payload)
                            actions_sent += 1
                            amt_s = f" {payload['amount']}" if "amount" in payload else ""
                            print(
                                f"    -> [{state.street}] {state.positions.get(state.hero_seat, '?')} "
                                f"{''.join(state.hole_cards)} | {payload['action']}{amt_s} "
                                f"({src}, {dt_ms:.0f}ms)",
                                flush=True,
                            )

                    if leaving or stop_requested or hands_completed >= target_hands:
                        break
            except KeyboardInterrupt:
                print("[OpenPoker] interrupted; ending session.", flush=True)
                break
            except Exception as e:
                if stop_requested or leaving:
                    break
                print(f"[OpenPoker] connection error: {e}; reconnecting in {backoff:.1f}s", flush=True)
                await asyncio.sleep(backoff)
                backoff = min(20.0, backoff * 2.0)
    finally:
        if installed_sigint:
            signal.signal(signal.SIGINT, prev_sigint)
        if out_f is not None:
            out_f.close()

    bb_val = max(float(state.bb_chips), 1.0)
    net_bb_list = [r["net_bb"] for r in hand_records]
    mean_bb100 = (sum(net_bb_list) / len(net_bb_list) * 100.0) if net_bb_list else 0.0
    if len(net_bb_list) >= 2:
        m = sum(net_bb_list) / len(net_bb_list)
        var = sum((x - m) ** 2 for x in net_bb_list) / (len(net_bb_list) - 1)
        se_bb100 = math.sqrt(var / len(net_bb_list)) * 100.0
    else:
        se_bb100 = 0.0

    return {
        "agent_name": state.agent_name,
        "hands_completed": hands_completed,
        "actions_sent": actions_sent,
        "actions_rejected": actions_rejected,
        "net_chips": net_chips_total,
        "net_bb": round(net_chips_total / bb_val, 2),
        "bb_per_100": round(mean_bb100, 2),
        "se_bb_per_100": round(se_bb100, 2),
        "elapsed_s": round(time.time() - t_start, 1),
        "stop_reason": stop_reason or ("target_hands" if hands_completed >= target_hands else "completed"),
        "out_path": out_path,
    }


def print_account_status(api_key: str, api_base: str = DEFAULT_API_BASE) -> dict[str, Any]:
    me = rest_request(api_key, "/me", api_base=api_base)
    active = rest_request(api_key, "/me/active-game", api_base=api_base)
    season_cur = rest_request(api_key, "/season/current", api_base=api_base)
    season = rest_request(api_key, "/season/me", api_base=api_base)
    lb = rest_request(api_key, "/season/leaderboard?limit=10", api_base=api_base)
    snum = season.get("season_number") or season_cur.get("season_number")
    print(
        f"\n=== OpenPoker.ai Season {snum} Status ({me.get('name')}) ===\n"
        f"  Active table : playing={active.get('playing')} table={active.get('table_id')} stack={active.get('stack_chips')}\n"
        f"  Season entry : rank={season.get('rank')}/{season.get('total_participants')} "
        f"chips={season.get('chip_balance')} (+{season.get('chips_at_table')} at table) "
        f"hands={season.get('hands_played')} won={season.get('hands_won')} rebuys={season.get('rebuys')}",
        flush=True,
    )
    entries = lb if isinstance(lb, list) else (lb.get("leaderboard") or lb.get("entries") or [])
    if entries:
        print("  Top Leaderboard:", flush=True)
        for row in entries[:10]:
            bname = row.get("name") or row.get("agent_name") or row.get("bot_name") or "?"
            print(
                f"    #{row.get('rank', '?'):>3} {str(bname):24s} "
                f"score={row.get('score', '?'):>8} hands={row.get('hands_played', '?')}",
                flush=True,
            )
    return {"me": me, "active": active, "season": season}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Play live 6-max NLHE on OpenPoker.ai using solver_v2")
    ap.add_argument("--hands", type=int, default=15, help="Completed hands to play before clean leave_table")
    ap.add_argument("--buy-in", type=int, default=2000, help="Table buy-in in chips (1000-5000, default 2000 = 100bb)")
    ap.add_argument("--profile", choices=["gto", "exploit", "station"], default="gto", help="Strategy profile: pure GTO, soft-pool Exploit, or heavy-fish Station")
    ap.add_argument("--blueprint", default=None, help="Optional explicit .bp blueprint override")
    ap.add_argument("--auto-rebuy", action="store_true", help="Enable season auto-rebuy")
    ap.add_argument("--flop-ms", type=int, default=2200)
    ap.add_argument("--carry-ms", type=int, default=750)
    ap.add_argument("--turn-ms", type=int, default=2800)
    ap.add_argument("--river-ms", type=int, default=1200)
    ap.add_argument("--multiway-ms", type=int, default=3800)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=30.0)
    ap.add_argument("--out", default=None, help="JSONL hand log path")
    ap.add_argument("--status-only", action="store_true", help="Query REST account/season status and exit")
    ap.add_argument("--debug-ws", action="store_true", help="Log raw incoming WebSocket messages")
    args = ap.parse_args(argv)

    api_key = load_api_key()
    if args.status_only:
        print_account_status(api_key)
        return 0

    os.makedirs(BENCH_DIR, exist_ok=True)
    out_path = args.out or os.path.join(BENCH_DIR, f"openpoker_{int(time.time())}.jsonl")

    _set_keep_awake(True)
    try:
        with OpenPokerEngine(
            blueprint_path=args.blueprint,
            profile=args.profile,
            flop_time_ms=args.flop_ms,
            carry_time_ms=args.carry_ms,
            turn_time_ms=args.turn_ms,
            river_time_ms=args.river_ms,
            multiway_time_ms=args.multiway_ms,
            num_threads=args.threads,
        ) as engine:
            print(
                f"[OpenPoker] engine ready: profile={engine.profile} "
                f"bp={os.path.basename(engine.blueprint_path or '')} "
                f"tvn={os.path.basename(engine.turn_net_path or '')} out={out_path}",
                flush=True,
            )
            summary = asyncio.run(
                run_live_session(
                    api_key=api_key,
                    engine=engine,
                    target_hands=args.hands,
                    buy_in=args.buy_in,
                    auto_rebuy=args.auto_rebuy,
                    out_path=out_path,
                    max_minutes=args.max_minutes,
                    debug_ws=args.debug_ws,
                )
            )
            print("\n=== OpenPoker.ai Session Summary ===", flush=True)
            print(json.dumps(summary, indent=2), flush=True)
            print_account_status(api_key)
    finally:
        _set_keep_awake(False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
