"""Shared exact No-Limit Texas Hold'em hand simulator (`2..=8` seats) for Milestone 1 LBR & Arena.

Features:
  - Arbitrary seat count `N` (`2..=8`), arbitrary unequal starting stacks, blinds, and antes.
  - Exact NLHE betting rules (min-raise tracking, incomplete all-in raise handling, street closes).
  - Exact multiway main + side-pot settlement with vectorized 7-card `evaluate7` and cash rake
    (`rake_pct`, `rake_cap_bb`, no-flop-no-drop) with strict chip conservation (`sum(net) == -rake`).
  - Native export to:
      1. `GameServiceResponse` dict (2-player ACPC / GTO Wizard format consumed by `HU200Bot`).
      2. `preflop_hud` hand dict (6/8-max format consumed by `solver_v2.build_search_request`).
  - Canonical 1,326-combo indexing matching `preflop_hud.multiway.card_index` (`rank*4 + suit`).
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from preflop_hud.cards import HAND_INDEX, hole_cards_to_class
from preflop_hud.evaluator import evaluate7
from preflop_hud.multiway import card_index

RANKS = "23456789TJQKA"
SUITS = "cdhs"
CARD_STRS: list[str] = [RANKS[c // 4] + SUITS[c % 4] for c in range(52)]

# Canonical 1,326 combos `(c1, c2)` with `0 <= c1 < c2 < 52`
COMBO_CARDS: list[tuple[int, int]] = [(c1, c2) for c1 in range(52) for c2 in range(c1 + 1, 52)]
COMBO_STRS: list[str] = [CARD_STRS[c2] + CARD_STRS[c1] for c1, c2 in COMBO_CARDS]
COMBO_TO_IDX: dict[tuple[int, int], int] = {pair: i for i, pair in enumerate(COMBO_CARDS)}
COMBO_CLASS_IDX: np.ndarray = np.array(
    [
        HAND_INDEX[hole_cards_to_class(RANKS[c2 // 4], RANKS[c1 // 4], (c1 % 4) == (c2 % 4))]
        for c1, c2 in COMBO_CARDS
    ],
    dtype=np.int32,
)
COMBO_C1: np.ndarray = np.array([c1 for c1, _ in COMBO_CARDS], dtype=np.int32)
COMBO_C2: np.ndarray = np.array([c2 for _, c2 in COMBO_CARDS], dtype=np.int32)

# Standard preflop position names by table size (seat 0 = BTN/SB in HU, seat 0 = SB in 3+ max,
# matching `solver_v2` & `preflop_hud.spot.POSITION_NAMES` postflop order!)
# Postflop order is always 0, 1, ..., N-1:
#   - 2 players: seat 0 = BB (OOP), seat 1 = BTN/SB (IP). Preflop acts seat 1 (BTN) first, then seat 0 (BB).
#   - N >= 3 players: seat 0 = SB, seat 1 = BB, seat 2 = UTG, ..., seat N-1 = BTN.
#     Preflop acts seat 2 (UTG) first, wrapping around to seat 0 (SB), seat 1 (BB).
POS_BY_N: dict[int, list[str]] = {
    2: ["BB", "BTN"],
    3: ["SB", "BB", "BTN"],
    4: ["SB", "BB", "CO", "BTN"],
    5: ["SB", "BB", "HJ", "CO", "BTN"],
    6: ["SB", "BB", "UTG", "HJ", "CO", "BTN"],
    7: ["SB", "BB", "UTG", "LJ", "HJ", "CO", "BTN"],
    8: ["SB", "BB", "UTG", "UTG1", "LJ", "HJ", "CO", "BTN"],
}

STREET_NAMES = ("preflop", "flop", "turn", "river")


def combo_idx_from_cards(c1: int, c2: int) -> int:
    return COMBO_TO_IDX[(c1, c2) if c1 < c2 else (c2, c1)]


def combo_idx_from_str(s: str) -> int:
    return combo_idx_from_cards(card_index(s[0:2]), card_index(s[2:4]))


def format_cards(cards: list[int]) -> str:
    return "".join(CARD_STRS[c] for c in cards)


def deal_deck(rng: random.Random, num_players: int) -> tuple[list[tuple[int, int]], list[int]]:
    """Deal `(holes, board5)` cleanly without replacement."""
    deck = list(range(52))
    rng.shuffle(deck)
    holes = []
    for p in range(num_players):
        a, b = deck[2 * p], deck[2 * p + 1]
        holes.append((a, b) if a < b else (b, a))
    board5 = deck[2 * num_players : 2 * num_players + 5]
    return holes, board5


def settle_pot_chips(
    num_players: int,
    invested: list[int],
    folded: list[bool],
    hand_scores: list[int],
    rake_pct: float = 0.0,
    rake_cap_chips: int = 0,
    saw_flop: bool = True,
) -> tuple[list[float], float]:
    """Exact multiway main + side-pot settlement in chips.

    Returns `(net_chips[num_players], rake_taken_chips)` satisfying:
        `sum(net_chips) == -rake_taken_chips` strictly!
    """
    active = [p for p in range(num_players) if not folded[p]]
    total_pot = sum(invested)
    if not active or total_pot <= 0:
        return [0.0] * num_players, 0.0

    # Uncontested pot (everyone else folded): no flop = no drop; if postflop, apply rake only if saw_flop
    if len(active) == 1:
        w = active[0]
        rake = 0.0
        if saw_flop and rake_pct > 0.0:
            # Uncalled excess over second-highest investment is returned before raking
            sorted_inv = sorted(invested, reverse=True)
            uncalled = max(0, sorted_inv[0] - (sorted_inv[1] if len(sorted_inv) > 1 else 0))
            contested = max(0, total_pot - uncalled)
            rake = min(contested * rake_pct, float(rake_cap_chips)) if rake_cap_chips > 0 else contested * rake_pct
        net = [-float(invested[p]) for p in range(num_players)]
        net[w] += float(total_pot) - rake
        return net, rake

    # Multi-way or HU showdown: return any uncalled bet first, then slice into side-pot layers
    sorted_inv = sorted(invested, reverse=True)
    uncalled = max(0, sorted_inv[0] - (sorted_inv[1] if len(sorted_inv) > 1 else 0))
    eff_inv = list(invested)
    returned = [0.0] * num_players
    if uncalled > 0:
        top_p = invested.index(sorted_inv[0])
        eff_inv[top_p] -= uncalled
        returned[top_p] += float(uncalled)

    contested_pot = float(sum(eff_inv))
    rake_total = 0.0
    if saw_flop and rake_pct > 0.0 and contested_pot > 0.0:
        rake_total = contested_pot * rake_pct
        if rake_cap_chips > 0:
            rake_total = min(rake_total, float(rake_cap_chips))
    keep_ratio = (contested_pot - rake_total) / contested_pot if contested_pot > 0.0 else 1.0

    levels = sorted({v for v in eff_inv if v > 0})
    winnings = list(returned)
    prev = 0
    for lvl in levels:
        layer_chips = sum(max(0, min(eff_inv[p], lvl) - prev) for p in range(num_players))
        if layer_chips <= 0:
            prev = lvl
            continue
        eligible = [p for p in active if eff_inv[p] >= lvl]
        if not eligible:
            # All contributors at this layer folded (shouldn't happen after uncalled return, guard anyway)
            eligible = active
        best = max(hand_scores[p] for p in eligible)
        winners = [p for p in eligible if hand_scores[p] == best]
        share = (float(layer_chips) * keep_ratio) / len(winners)
        for w in winners:
            winnings[w] += share
        prev = lvl

    net = [winnings[p] - float(invested[p]) for p in range(num_players)]
    return net, rake_total


@dataclass
class NLHEHand:
    """Exact state machine for one No-Limit Hold'em hand (`2..=8` players) in integer chips."""

    hand_id: int
    num_players: int
    stacks_init: list[int]          # starting stack per seat (postflop order: 0=BB,1=BTN for HU; 0=SB,1=BB,... for 3+)
    holes: list[tuple[int, int]]    # (c1, c2) per seat
    board5: list[int]               # full 5-card runout (revealed street by street)
    sb_chips: int = 50
    bb_chips: int = 100
    ante_chips: int = 0
    rake_pct: float = 0.0
    rake_cap_chips: int = 0

    # Mutable hand state
    street: int = 0                 # 0=preflop, 1=flop, 2=turn, 3=river
    stacks: list[int] = field(default_factory=list)
    total_inv: list[int] = field(default_factory=list)
    street_inv: list[int] = field(default_factory=list)
    folded: list[bool] = field(default_factory=list)
    allin: list[bool] = field(default_factory=list)
    acted: list[bool] = field(default_factory=list)
    high_bet: int = 0
    last_raise_inc: int = 0
    to_act: int | None = None
    finished: bool = False
    saw_flop: bool = False
    net_chips: list[float] = field(default_factory=list)
    rake_chips: float = 0.0

    # Street-start snapshots & structured action logs
    acpc_history: list[str] = field(default_factory=list)
    actions_log: list[dict[str, Any]] = field(default_factory=list)
    street_starts: dict[str, dict[str, Any]] = field(default_factory=dict)
    positions: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = self.num_players
        assert 2 <= n <= 8
        assert len(self.stacks_init) == n
        assert len(self.holes) == n
        assert len(self.board5) == 5
        self.positions = list(POS_BY_N[n])
        self.stacks = list(self.stacks_init)
        self.total_inv = [0] * n
        self.street_inv = [0] * n
        self.folded = [False] * n
        self.allin = [False] * n
        self.acted = [False] * n
        self.last_raise_inc = self.bb_chips

        # Snapshot preflop starting stacks (before blinds)
        self.street_starts["preflop"] = {
            "pot": 0.0,
            "stacks": {str(p): round(self.stacks[p] / self.bb_chips, 4) for p in range(n)},
            "active_seats": list(range(n)),
        }

        # Post antes (dead money included in total_inv, NOT street_inv)
        if self.ante_chips > 0:
            for p in range(n):
                a = min(self.ante_chips, self.stacks[p])
                self.stacks[p] -= a
                self.total_inv[p] += a
                if self.stacks[p] == 0:
                    self.allin[p] = True

        # Post blinds: HU -> seat 1 = BTN/SB, seat 0 = BB; 3+ -> seat 0 = SB, seat 1 = BB
        sb_seat = 1 if n == 2 else 0
        bb_seat = 0 if n == 2 else 1
        sb_post = min(self.sb_chips, self.stacks[sb_seat])
        self.stacks[sb_seat] -= sb_post
        self.total_inv[sb_seat] += sb_post
        self.street_inv[sb_seat] += sb_post
        if self.stacks[sb_seat] == 0:
            self.allin[sb_seat] = True

        bb_post = min(self.bb_chips, self.stacks[bb_seat])
        self.stacks[bb_seat] -= bb_post
        self.total_inv[bb_seat] += bb_post
        self.street_inv[bb_seat] += bb_post
        if self.stacks[bb_seat] == 0:
            self.allin[bb_seat] = True

        self.high_bet = max(self.street_inv)
        self.last_raise_inc = self.bb_chips

        # First actor preflop: HU -> BTN/SB (seat 1); 3+ -> UTG (seat 2 % n)
        first = 1 if n == 2 else (2 % n)
        self.to_act = self._find_next_actor(start_at=first, include_start=True)
        if self.to_act is None:
            self._finish_runout()

    def clone(self) -> "NLHEHand":
        return copy.deepcopy(self)

    @property
    def pot_chips(self) -> int:
        return sum(self.total_inv)

    @property
    def pot_bb(self) -> float:
        return self.pot_chips / self.bb_chips

    @property
    def visible_board(self) -> list[int]:
        if self.street == 0:
            return []
        return self.board5[: self.street + 2]

    def _active_seats(self) -> list[int]:
        return [p for p in range(self.num_players) if not self.folded[p]]

    def _can_act_seats(self) -> list[int]:
        return [p for p in range(self.num_players) if not self.folded[p] and not self.allin[p]]

    def _find_next_actor(self, start_at: int, include_start: bool = False) -> int | None:
        active = self._active_seats()
        if len(active) <= 1:
            return None
        can_act = self._can_act_seats()
        if not can_act:
            return None
        # If only 1 player isn't all-in and they already matched high_bet, betting is closed!
        if len(can_act) == 1 and self.street_inv[can_act[0]] >= self.high_bet:
            return None
        n = self.num_players
        offsets = range(0, n) if include_start else range(1, n + 1)
        for off in offsets:
            p = (start_at + off) % n
            if self.folded[p] or self.allin[p]:
                continue
            if (not self.acted[p]) or (self.street_inv[p] < self.high_bet):
                return p
        return None

    def legal_info(self) -> tuple[list[str], dict[str, int] | None]:
        """Return `(legal_actions, raise_range)` matching GTO Wizard / ACPC semantics.
        `raise_range` bounds are in **street total chips** (`min`, `max`)."""
        if self.finished or self.to_act is None:
            return [], None
        p = self.to_act
        facing = max(0, self.high_bet - self.street_inv[p])
        max_to = self.street_inv[p] + self.stacks[p]
        other_can_act = any(
            q != p and not self.folded[q] and not self.allin[q]
            for q in range(self.num_players)
        )

        legal: list[str] = []
        if facing > 0:
            legal.append("f")
            legal.append("c")
        else:
            legal.append("k")

        rr: dict[str, int] | None = None
        if max_to > self.high_bet and other_can_act:
            if self.high_bet == 0:
                min_to = min(max_to, self.bb_chips)
            else:
                min_to = min(max_to, self.high_bet + max(self.last_raise_inc, self.bb_chips))
            legal.append("b")
            rr = {"min": int(min_to), "max": int(max_to)}
        return legal, rr

    def apply(self, action: str, amount: int | None = None) -> None:
        """Apply a legal ACPC action (`'f'`, `'k'`, `'c'`, `'b'` with street-total `amount` in chips)."""
        if self.finished or self.to_act is None:
            raise RuntimeError("cannot act on finished hand")
        p = self.to_act
        legal, rr = self.legal_info()
        act = str(action).lower()
        if act not in legal:
            raise ValueError(f"illegal action {act!r} (legal={legal}, p={p}, street={self.street})")

        sname = STREET_NAMES[self.street]
        facing = max(0, self.high_bet - self.street_inv[p])
        self.acted[p] = True

        if act == "f":
            self.folded[p] = True
            self.acpc_history.append("f")
            self.actions_log.append({"street": sname, "seat": p, "pos": self.positions[p], "action": "fold", "to": 0.0})
        elif act == "k":
            self.acpc_history.append("k")
            self.actions_log.append({"street": sname, "seat": p, "pos": self.positions[p], "action": "check", "to": 0.0})
        elif act == "c":
            add = min(facing, self.stacks[p])
            self.stacks[p] -= add
            self.total_inv[p] += add
            self.street_inv[p] += add
            if self.stacks[p] == 0:
                self.allin[p] = True
            self.acpc_history.append("c")
            self.actions_log.append({
                "street": sname,
                "seat": p,
                "pos": self.positions[p],
                "action": "allin" if self.allin[p] and add < facing else "call",
                "to": round(self.street_inv[p] / self.bb_chips, 4),
            })
        elif act == "b":
            assert rr is not None
            if amount is None:
                to_chips = rr["min"]
            else:
                to_chips = max(rr["min"], min(rr["max"], int(round(amount))))
            prev_hi = self.high_bet
            add = to_chips - self.street_inv[p]
            self.stacks[p] -= add
            self.total_inv[p] += add
            self.street_inv[p] = to_chips
            if self.stacks[p] == 0:
                self.allin[p] = True
            if to_chips > self.high_bet:
                inc = to_chips - self.high_bet
                if inc >= self.last_raise_inc or self.high_bet == 0:
                    self.last_raise_inc = max(inc, self.bb_chips)
                self.high_bet = to_chips
            self.acpc_history.append(f"b{to_chips}")
            if self.allin[p]:
                lkind = "allin"
            elif prev_hi == 0:
                lkind = "bet"
            else:
                lkind = "raise"
            self.actions_log.append({
                "street": sname,
                "seat": p,
                "pos": self.positions[p],
                "action": lkind,
                "to": round(to_chips / self.bb_chips, 4),
            })

        # Check hand termination or street advance
        active = self._active_seats()
        if len(active) <= 1:
            self._finish_settle()
            return

        nxt = self._find_next_actor(start_at=p, include_start=False)
        if nxt is not None:
            self.to_act = nxt
            return

        # Street closed
        if self.street == 3:
            self._finish_settle()
            return

        # Advance streets (auto-runout if <= 1 non-allin player remains)
        while self.street < 3:
            self.street += 1
            if self.street == 1:
                self.saw_flop = True
            self.acpc_history.append("_")
            self.street_inv = [0] * self.num_players
            self.acted = [False] * self.num_players
            self.high_bet = 0
            self.last_raise_inc = self.bb_chips
            sname_new = STREET_NAMES[self.street]
            self.street_starts[sname_new] = {
                "pot": round(self.pot_chips / self.bb_chips, 4),
                "stacks": {str(q): round(self.stacks[q] / self.bb_chips, 4) for q in range(self.num_players)},
                "active_seats": self._active_seats(),
            }
            if len(self._can_act_seats()) >= 2:
                self.to_act = self._find_next_actor(start_at=0, include_start=True)
                if self.to_act is not None:
                    return
        self._finish_settle()

    def _finish_runout(self) -> None:
        if len(self._active_seats()) > 1:
            self.saw_flop = True
            self.street = 3
        self._finish_settle()

    def _finish_settle(self) -> None:
        self.finished = True
        self.to_act = None
        active = self._active_seats()
        scores = [0] * self.num_players
        if len(active) > 1:
            arr = np.array(
                [[self.holes[p][0], self.holes[p][1], *self.board5] for p in active],
                dtype=np.int32,
            )
            ev = evaluate7(arr)
            for p, sc in zip(active, ev):
                scores[p] = int(sc)
        self.net_chips, self.rake_chips = settle_pot_chips(
            num_players=self.num_players,
            invested=self.total_inv,
            folded=self.folded,
            hand_scores=scores,
            rake_pct=self.rake_pct,
            rake_cap_chips=self.rake_cap_chips,
            saw_flop=self.saw_flop,
        )

    def net_bb(self) -> list[float]:
        return [x / self.bb_chips for x in self.net_chips]

    def to_hu_service_response(
        self,
        seat: int,
        hide_hole_cards: bool = False,
        hero_name: str = "Hero",
        opp_name: str = "Villain",
    ) -> dict[str, Any]:
        """Export current HU state in GTO Wizard / ACPC `GameServiceResponse` format for `HU200Bot`."""
        assert self.num_players == 2
        legal, rr = self.legal_info()
        players = []
        for s in (1, 0):  # BTN/SB then BB
            pos = "SB" if s == 1 else "BB"
            is_hero = s == seat
            c_str = "" if (hide_hole_cards or not is_hero) else (CARD_STRS[self.holes[s][1]] + CARD_STRS[self.holes[s][0]])
            players.append({
                "name": hero_name if is_hero else opp_name,
                "position": pos,
                "stack": self.stacks[s],
                "hole_cards": c_str if c_str else None,
            })
        return {
            "hand_id": self.hand_id,
            "game": {
                "starting_stack": max(self.stacks_init),
                "blinds": [self.sb_chips, self.bb_chips],
            },
            "game_state": {
                "street": STREET_NAMES[self.street],
                "pot": self.pot_chips,
                "board_cards": format_cards(self.visible_board),
                "action_history": list(self.acpc_history),
                "legal_actions": legal,
                "raise_range": rr,
                "players": players,
            },
        }

    def to_preflop_hud_hand(self, hero_seat: int) -> dict[str, Any]:
        """Export current 2..8 player state in `preflop_hud` hand format (with hero remapped to seat 0
        or kept with explicit seat indices for `solver_v2` multiway search)."""
        c1, c2 = self.holes[hero_seat]
        return {
            "hand_id": self.hand_id,
            "street": STREET_NAMES[self.street],
            "board": [CARD_STRS[c] for c in self.visible_board],
            "hero_seat": hero_seat,
            "hero": CARD_STRS[c2] + CARD_STRS[c1],
            "positions": {str(p): self.positions[p] for p in range(self.num_players)},
            "start": copy.deepcopy(self.street_starts),
            "actions": list(self.actions_log),
            "folded": list(self.folded),
            "stacks_bb": [round(self.stacks[p] / self.bb_chips, 4) for p in range(self.num_players)],
            "pot_bb": round(self.pot_chips / self.bb_chips, 4),
        }
