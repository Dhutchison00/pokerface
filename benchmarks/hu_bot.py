"""200bb Heads-Up No-Limit Hold'em (ACPC / GTO Wizard Benchmark) bot powered by `solver_v2`.

Combines:
  - Dedicated 2-player 200bb 0-ante `solver_v2` blueprint preflop (with exact preflop range tracking)
  - Live depth-limited MCCFR subgame search on the Flop (with 200-bucket 200bb blueprint continuations)
  - Exact O(N) vectorized CFR+ (`exact_hu.rs`) on the Turn (all 48 rivers) and River (<0.1% exploit)
  - Exact street-to-street combo range carry-over (Preflop -> Flop -> Turn -> River)
  - Strict ACPC legal-action clamping so every emitted move is guaranteed valid
"""
from __future__ import annotations

import math
import os
import random
from typing import Any

import numpy as np

from benchmarks.gtopen_flop import DEFAULT_GTOPEN_BENCH_PORT, GtopenFlopSolver
from preflop_hud.cards import HAND_INDEX, hole_cards_to_class
from preflop_hud.multiway import card_index
from preflop_hud.postflop import HERO_FLOOR, _combo_string, range_string
from preflop_hud.preflop_library import ExactPreflopLibrary
from preflop_hud.solver_v2 import DATA_DIR, SolverV2Server, extract_carry, find_best_turn_net

_MULTI_HU200_BP = os.path.join(DATA_DIR, "bp_n2_s200_hu200_multi_400bkt.bp")
_LEGACY_HU200_BP = os.path.join(DATA_DIR, "bp_n2_s200_rich_200bkt.bp")
_MULTI_BUCKETS = os.path.join(DATA_DIR, "buckets_400_deep.bkt")
_LEGACY_BUCKETS = os.path.join(DATA_DIR, "buckets_200_deep.bkt")


def default_hu200_bp() -> str:
    return _MULTI_HU200_BP if os.path.isfile(_MULTI_HU200_BP) else _LEGACY_HU200_BP


def default_hu200_buckets() -> str:
    return _MULTI_BUCKETS if os.path.isfile(_MULTI_BUCKETS) else _LEGACY_BUCKETS


DEFAULT_HU200_BP = default_hu200_bp()
DEFAULT_BUCKETS = default_hu200_buckets()
LOW_LINE = 0.02


def parse_action_history(
    history: list[str],
    starting_stack: float,
    blinds: list[float],
) -> dict[str, Any]:
    """Parse GTO Wizard Benchmark `action_history` (`['b250', 'c', '_', 'k', ...]`) into
    per-street observed actions, exact street starting pots, and exact street starting stacks
    in postflop order `[OOP=BB, IP=SB/BTN]`.

    All chip amounts are returned in BB (`chips / bb`).
    """
    sb_c = float(min(blinds))
    bb_c = float(max(blinds))
    stack_bb = float(starting_stack) / bb_c
    sb_bb = sb_c / bb_c
    bb_bb = 1.0

    # Split history by '_' street delimiter -> [preflop, flop, turn, river]
    raw_streets: list[list[str]] = [[]]
    for tok in history:
        if tok == "_":
            raw_streets.append([])
        else:
            raw_streets[-1].append(tok)
    while len(raw_streets) < 4:
        raw_streets.append([])

    # Replay preflop: actor 0 = SB/BTN, actor 1 = BB
    inv = [sb_bb, bb_bb]  # [SB, BB]
    pre_steps: list[tuple[str, str, float]] = []  # (pos 'BTN'|'BB', step 'c'|'r'|'j'|'k'|'f', to_bb)
    actor = 0
    for tok in raw_streets[0]:
        pos = "BTN" if actor == 0 else "BB"
        hi = max(inv[0], inv[1])
        if tok == "f":
            pre_steps.append((pos, "f", inv[actor]))
        elif tok == "k":
            pre_steps.append((pos, "k", inv[actor]))
        elif tok == "c":
            inv[actor] = min(hi, stack_bb)
            pre_steps.append((pos, "c", inv[actor]))
        elif tok.startswith("b"):
            to_bb = min(float(tok[1:]) / bb_c, stack_bb)
            inv[actor] = to_bb
            kind = "j" if to_bb >= stack_bb - 1e-6 else "r"
            pre_steps.append((pos, kind, to_bb))
        actor = 1 - actor

    # Postflop order is [0=BB (OOP), 1=BTN/SB (IP)]
    start_pots = {}
    start_stacks = {}
    obs_by_street: dict[str, list[dict[str, Any]]] = {}

    cur_pot = inv[0] + inv[1]
    cur_stacks = [max(0.0, stack_bb - inv[1]), max(0.0, stack_bb - inv[0])]  # [BB, BTN]

    for si, sname in enumerate(("flop", "turn", "river"), start=1):
        start_pots[sname] = cur_pot
        start_stacks[sname] = list(cur_stacks)
        s_bet = [0.0, 0.0]
        hi = 0.0
        obs: list[dict[str, Any]] = []
        p = 0  # OOP (BB) acts first on every postflop street
        for tok in raw_streets[si]:
            if tok == "f":
                obs.append({"kind": "fold", "to_bb": 0.0})
            elif tok == "k":
                obs.append({"kind": "check", "to_bb": 0.0})
            elif tok == "c":
                to_bb = min(hi, cur_stacks[p])
                s_bet[p] = to_bb
                obs.append({"kind": "call", "to_bb": round(to_bb, 4)})
            elif tok.startswith("b"):
                to_bb = min(float(tok[1:]) / bb_c, cur_stacks[p])
                if to_bb >= cur_stacks[p] - 1e-6:
                    kind = "allin"
                elif hi <= 1e-9:
                    kind = "bet"
                else:
                    kind = "raise"
                s_bet[p] = to_bb
                hi = max(hi, to_bb)
                obs.append({"kind": kind, "to_bb": round(to_bb, 4)})
            p = 1 - p
        obs_by_street[sname] = obs
        cur_pot = cur_pot + s_bet[0] + s_bet[1]
        cur_stacks = [max(0.0, cur_stacks[0] - s_bet[0]), max(0.0, cur_stacks[1] - s_bet[1])]

    return {
        "bb_chips": bb_c,
        "stack_bb": stack_bb,
        "pre_steps": pre_steps,
        "pre_inv": {"BTN": inv[0], "BB": inv[1]},
        "start_pots": start_pots,
        "start_stacks": start_stacks,
        "obs": obs_by_street,
    }


def _allow_oop_donk(pre_steps: list[tuple[str, str, float]]) -> bool:
    """Allow OOP (BB) flop leads only when BB was the last preflop aggressor
    (3-bet, limp-iso, 5-bet). In SRPs, limped pots, and 4-bet pots, GTO checks
    OOP ~98.5-100% on the flop (observed villain donks are still injected)."""
    raises = [pos for pos, step, _ in pre_steps if step in ("r", "j")]
    return bool(raises) and raises[-1] == "BB"


def _clean_cards(raw: str | None) -> str:
    return "".join(ch for ch in str(raw or "") if not ch.isspace() and ch != ",")


def _hero_info(game_state: dict[str, Any]) -> tuple[str, str]:
    """Return `(hero_combo, hero_pos)` where `hero_pos` is `'BTN'` (SB/IP) or `'BB'` (OOP)."""
    players = game_state["players"]
    hero = next((p for p in players if p.get("name") != "GTO Wizard" and p.get("hole_cards")), None)
    if hero is None:
        hero = next((p for p in players if p.get("hole_cards")), None)
    if hero is None:
        raise ValueError("no player with visible hole_cards in game_state")
    pos_raw = str(hero.get("position") or "").upper()
    if pos_raw in ("SB", "BTN", "BTN/SB", "DEALER", "IP"):
        pos = "BTN"
    elif pos_raw in ("BB", "OOP"):
        pos = "BB"
    else:
        # Infer from preflop action parity if position name is non-standard
        pre_cnt = 0
        for tok in game_state.get("action_history") or []:
            if tok == "_":
                break
            pre_cnt += 1
        pos = "BTN" if (game_state["street"] == "preflop" and pre_cnt % 2 == 0) else "BB"
    return _clean_cards(hero["hole_cards"]), pos


def _combo_floor(hands: dict[str, float], hero_combo: str) -> dict[str, float]:
    out = dict(hands)
    if len(hero_combo) == 4:
        want = {card_index(hero_combo[0:2]), card_index(hero_combo[2:4])}
        top = max(out.values(), default=1.0) or 1.0
        match = next((c for c in out if len(c) == 4 and {card_index(c[0:2]), card_index(c[2:4])} == want), hero_combo)
        if out.get(match, 0.0) < HERO_FLOOR * top:
            out[match] = HERO_FLOOR * top
    return out


def _sample_action(probs: list[float], rng: random.Random, floor: float = 0.01) -> int:
    clean = [p if p >= floor else 0.0 for p in probs]
    s = sum(clean)
    if s <= 1e-12:
        return int(max(range(len(probs)), key=lambda i: probs[i]))
    u = rng.random() * s
    acc = 0.0
    for i, p in enumerate(clean):
        acc += p
        if u <= acc:
            return i
    return len(clean) - 1


def _clamp_legal_act(
    kind: str,
    to_bb: float,
    legal_actions: list[str],
    raise_range: dict[str, float] | None,
    bb_chips: float,
) -> dict[str, Any]:
    """Translate a solver action `(kind, to_bb)` into a guaranteed-legal API `ActRequest` dict."""
    k = kind.lower()
    if k == "fold":
        return {"action": "f" if "f" in legal_actions else ("k" if "k" in legal_actions else "c"), "amount": None}
    if k == "check":
        return {"action": "k" if "k" in legal_actions else ("c" if "c" in legal_actions else "f"), "amount": None}
    if k == "call":
        return {"action": "c" if "c" in legal_actions else ("k" if "k" in legal_actions else "f"), "amount": None}
    # Bet / Raise / All-in
    if "b" in legal_actions and raise_range is not None:
        lo = int(math.ceil(float(raise_range["min"])))
        hi = int(math.floor(float(raise_range["max"])))
        if lo > hi:
            lo = hi = int(round(float(raise_range["max"])))
        if k == "allin":
            amt = hi
        else:
            amt = int(round(to_bb * bb_chips))
            amt = max(lo, min(hi, amt))
        return {"action": "b", "amount": int(amt)}
    # Raising not legal (e.g. facing all-in): fall back to call or check
    return {"action": "c" if "c" in legal_actions else ("k" if "k" in legal_actions else "f"), "amount": None}


class HU200Bot:
    """Live 200bb Heads-Up poker bot for the GTO Wizard Benchmark.

    Modes:
      - `live` (default): 2p 200bb blueprint preflop + live `solver_v2` Flop search + exact `exact_hu`
        CFR+ on Turn & River with exact street-to-street combo range carry-over.
      - `blueprint`: fast blueprint preflop + short postflop search (for rapid baseline comparisons).
    """

    def __init__(
        self,
        blueprint_path: str | None = None,
        buckets_file: str | None = None,
        flop_time_ms: int = 3000,
        carry_time_ms: int = 1500,
        turn_time_ms: int = 4000,
        river_time_ms: int = 2000,
        num_threads: int = 8,
        seed: int = 20261203,
        allow_srp_donk: bool = False,
        flop_engine: str = "auto",
        turn_net_path: str | None = None,
        gtopen_port: int = DEFAULT_GTOPEN_BENCH_PORT,
        gtopen_target_pct: float = 0.45,
        gtopen_vram_mb: int | None = None,
        flop_solver: GtopenFlopSolver | None = None,
        server: SolverV2Server | None = None,
        preflop_mode: str = "auto",
        preflop_lib_dir: str | None = None,
        rake_pct: float = 0.0,
        rake_cap_bb: float = 0.0,
    ):
        self.blueprint_path = blueprint_path if blueprint_path is not None else default_hu200_bp()
        self.buckets_file = buckets_file if buckets_file is not None else default_hu200_buckets()
        self.flop_time_ms = int(flop_time_ms)
        self.carry_time_ms = int(carry_time_ms)
        self.turn_time_ms = int(turn_time_ms)
        self.river_time_ms = int(river_time_ms)
        self.num_threads = int(num_threads)
        self.allow_srp_donk = bool(allow_srp_donk)
        self.flop_engine = str(flop_engine).lower()
        self.preflop_mode = str(preflop_mode).lower()
        self.preflop_lib_dir = preflop_lib_dir
        self.rake_pct = float(rake_pct)
        self.rake_cap_bb = float(rake_cap_bb)
        self._preflop_lib: ExactPreflopLibrary | None = None
        self._use_exact_preflop: bool = False
        self.rng = random.Random(seed)

        resolved_tvn = find_best_turn_net(turn_net_path)
        use_valuenet = (
            self.flop_engine == "valuenet"
            or (self.flop_engine == "auto" and flop_solver is None and resolved_tvn is not None)
        )
        if self.flop_engine == "valuenet" and resolved_tvn is None:
            raise FileNotFoundError(
                "flop_engine='valuenet' requested but no TurnValueNet (.tvn) file found in data/solver_v2/"
            )
        self.turn_net_path = resolved_tvn if use_valuenet else None

        self._owns_server = server is None
        self._server = server or SolverV2Server(
            blueprint_path=self.blueprint_path if os.path.isfile(self.blueprint_path) else None,
            buckets_file=self.buckets_file if os.path.isfile(self.buckets_file) else None,
            turn_net_path=self.turn_net_path,
        )
        if flop_solver is not None:
            self._flop_solver: GtopenFlopSolver | None = flop_solver
            self._owns_flop_solver = False
        elif not use_valuenet and (
            self.flop_engine == "gtopen" or (self.flop_engine == "auto" and server is None)
        ):
            self._flop_solver = GtopenFlopSolver(
                port=gtopen_port,
                target_exploit_pct=gtopen_target_pct,
                vram_cap_mb=gtopen_vram_mb,
            )
            self._owns_flop_solver = True
        else:
            self._flop_solver = None
            self._owns_flop_solver = False
        self._preflop_lines: dict[str, dict[str, Any]] = {}
        self._cfg: dict[str, Any] = {}
        # Per-hand street carry cache: (hand_id, street_completed) -> {"hands": {0: {...}, 1: {...}}}
        self._carry_cache: dict[tuple[int, str], dict[str, Any]] = {}

    def start(self) -> dict[str, Any]:
        info = self._server.start()
        if info.get("has_blueprint"):
            pf = self._server.request({"cmd": "preflop", "min_prob": 0.0})
            self._preflop_lines = pf.get("lines") or {}
            self._cfg = pf.get("config") or {}
        if self.preflop_mode in ("auto", "exact"):
            lib = ExactPreflopLibrary(self.preflop_lib_dir)
            if lib.has_tables(2, self.rake_pct, self.rake_cap_bb):
                self._preflop_lib = lib
                self._use_exact_preflop = True
            elif self.preflop_mode == "exact":
                raise FileNotFoundError(
                    f"Exact HU preflop library not found in {lib.lib_dir}; run "
                    "`python -m preflop_hud.preflop_library solve-hu`"
                )
        info["exact_preflop"] = self._use_exact_preflop
        info["turn_valuenet"] = bool(info.get("has_turn_net"))
        if self._flop_solver is not None:
            info["gtopen_flop"] = self._flop_solver.start()
        else:
            info["gtopen_flop"] = False
        return info

    def close(self) -> None:
        if self._flop_solver is not None and self._owns_flop_solver:
            self._flop_solver.close()
        if self._owns_server:
            self._server.close()

    def __enter__(self) -> "HU200Bot":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # ------------------------------------------------------------ preflop
    def _match_preflop_action(
        self,
        node: dict[str, Any],
        step: str,
        to_bb: float,
    ) -> tuple[int | None, str]:
        """Match an observed preflop step (`c`/`r`/`j`/`k`, `to_bb`) to a concrete action index and
        canonical blueprint token (`r`, `r225`, `r900`, `c`, `j`, `k`), supporting both single-sizing
        and multi-sizing blueprints seamlessly."""
        acts = node["actions"]
        toks = node.get("tokens")
        amts = node.get("amounts_bb")
        act_name = {"c": "call", "r": "raise", "j": "allin", "k": "check"}.get(step)
        if act_name == "raise":
            cand = [i for i, a in enumerate(acts) if a == "raise"]
            if cand:
                if len(cand) > 1 and amts and len(amts) == len(acts) and to_bb > 0.0:
                    # Pick closest sizing in log-space (scale-invariant across opens & 3-bets)
                    idx = min(
                        cand,
                        key=lambda i: abs(math.log(max(float(amts[i]), 0.1)) - math.log(max(to_bb, 0.1))),
                    )
                else:
                    idx = cand[0]
                tok = str(toks[idx]) if (toks and idx < len(toks)) else step
                return idx, tok
        if act_name in acts:
            idx = acts.index(act_name)
            tok = str(toks[idx]) if (toks and idx < len(toks)) else step
            return idx, tok
        return None, step

    def _preflop_key_and_ranges(
        self,
        pre_steps: list[tuple[str, str, float]],
        next_pos: str | None = None,
        stack_bb: float = 200.0,
    ) -> tuple[str | None, dict[str, np.ndarray]]:
        """Walk the preflop tree along `pre_steps`, tracking both players' 169-class ranges
        (`{'BTN': array(169), 'BB': array(169)}`) with exact multi-sizing & pseudo-harmonic
        matching when `ExactPreflopLibrary` is enabled."""
        ranges = {"BTN": np.ones(169, dtype=float), "BB": np.ones(169, dtype=float)}
        tokens: list[str] = []
        for pos, step, to_bb in pre_steps:
            if step in ("f",):
                continue
            key = "L:" + "/".join(tokens) + f">{pos}"
            node = self._preflop_lines.get(key)
            if node is not None:
                idx, tok = self._match_preflop_action(node, step, to_bb)
                if idx is not None and not self._use_exact_preflop:
                    strat = np.asarray(node["strategy"][idx], dtype=float)
                    before = ranges[pos].sum()
                    nxt = ranges[pos] * strat
                    if before > 0 and nxt.sum() / before >= LOW_LINE:
                        ranges[pos] = nxt
                tokens.append(f"{pos}.{tok}")
            else:
                tokens.append(f"{pos}.{step}")
        self._last_pf_tokens = list(tokens)
        cur_key = ("L:" + "/".join(tokens) + f">{next_pos}") if next_pos else None

        if self._use_exact_preflop and self._preflop_lib is not None:
            q = self._preflop_lib.query(
                2,
                float(stack_bb),
                pre_steps,
                hero_pos=None,
                rake_pct=self.rake_pct,
                rake_cap_bb=self.rake_cap_bb,
            )
            if q is not None and "BTN" in q["ranges"] and "BB" in q["ranges"]:
                ranges = {"BTN": np.asarray(q["ranges"]["BTN"], dtype=float), "BB": np.asarray(q["ranges"]["BB"], dtype=float)}
        return cur_key, ranges

    def _preflop_raise_to_bb(
        self,
        hero_pos: str,
        pre_steps: list[tuple[str, str, float]],
        pre_inv: dict[str, float],
        stack_bb: float,
    ) -> float:
        """Compute realistic 200bb HU raise size in BB matching our blueprint's sizing geometry."""
        raises = [s for s in pre_steps if s[1] in ("r", "j")]
        hi = max(pre_inv["BTN"], pre_inv["BB"])
        if not raises:
            # First raise: BTN open (2.5bb) or BB iso vs limp (4.5bb / config)
            return float(self._cfg.get("bb_iso_size_bb", 3.5)) if hero_pos == "BB" else float(self._cfg.get("open_size_bb", 2.5))
        if len(raises) == 1:
            # 3-bet: 4.0x OOP (BB), 3.2x IP (BTN)
            mult = float(self._cfg.get("threebet_oop", 4.0)) if hero_pos == "BB" else float(self._cfg.get("threebet_ip", 3.2))
            target = hi * mult
        else:
            # 4-bet / 5-bet: 2.5x previous raise
            target = hi * float(self._cfg.get("fourbet_mult", 2.5))
        if target >= stack_bb * float(self._cfg.get("preflop_commit_frac", 0.40)):
            return stack_bb
        return round(target, 2)

    def _act_preflop(
        self,
        hero_combo: str,
        hero_pos: str,
        parsed: dict[str, Any],
        legal_actions: list[str],
        raise_range: dict[str, float] | None,
    ) -> dict[str, Any]:
        cls = hole_cards_to_class(hero_combo[0], hero_combo[2], hero_combo[1] == hero_combo[3])
        cidx = HAND_INDEX[cls]
        actual_hi = max(parsed["pre_inv"]["BTN"], parsed["pre_inv"]["BB"])

        if self._use_exact_preflop and self._preflop_lib is not None:
            q = self._preflop_lib.query(
                2,
                float(parsed["stack_bb"]),
                parsed["pre_steps"],
                hero_pos=hero_pos,
                hand_idx=cidx,
                rake_pct=self.rake_pct,
                rake_cap_bb=self.rake_cap_bb,
                actual_high_bet_bb=actual_hi,
            )
            if q is not None and q.get("probs"):
                acts = q["actions"]
                amts = q["amounts_bb"]
                pick_i = _sample_action(q["probs"], self.rng)
                pick = acts[pick_i]
                to_bb = float(amts[pick_i]) if pick_i < len(amts) else 0.0
                if pick == "raise" and to_bb >= parsed["stack_bb"] - 1e-6:
                    pick = "allin"
                return _clamp_legal_act(pick, to_bb, legal_actions, raise_range, parsed["bb_chips"])

        key, _ = self._preflop_key_and_ranges(parsed["pre_steps"], next_pos=hero_pos, stack_bb=parsed["stack_bb"])
        node = self._preflop_lines.get(key) if key else None

        if node is not None:
            acts = node["actions"]
            probs = [float(node["strategy"][i][cidx]) for i in range(len(acts))]
            pick_i = _sample_action(probs, self.rng)
            pick = acts[pick_i]
            if pick == "raise":
                amts = node.get("amounts_bb")
                if amts and pick_i < len(amts) and float(amts[pick_i]) > 0.0:
                    to_bb = float(amts[pick_i])
                    # Preserve multiplier cleanly when facing an off-tree open/3-bet size
                    node_facing = float(node.get("facing") or 1.0)
                    if node_facing > 1.05 and actual_hi > 1.05 and abs(actual_hi - node_facing) > 0.05:
                        to_bb = round(to_bb * (actual_hi / node_facing), 2)
                    if to_bb >= parsed["stack_bb"] * float(self._cfg.get("preflop_commit_frac", 0.40)):
                        to_bb = parsed["stack_bb"]
                else:
                    to_bb = self._preflop_raise_to_bb(hero_pos, parsed["pre_steps"], parsed["pre_inv"], parsed["stack_bb"])
                kind = "allin" if to_bb >= parsed["stack_bb"] - 1e-6 else "raise"
                return _clamp_legal_act(kind, to_bb, legal_actions, raise_range, parsed["bb_chips"])
            return _clamp_legal_act(pick, 0.0, legal_actions, raise_range, parsed["bb_chips"])

        # Fallback for deep off-tree preflop lines (e.g. 6-bet+): play tight premium jam/call
        if cls in ("AA", "KK"):
            return _clamp_legal_act("allin", parsed["stack_bb"], legal_actions, raise_range, parsed["bb_chips"])
        if cls in ("QQ", "AKs", "AKo"):
            return _clamp_legal_act("call", 0.0, legal_actions, raise_range, parsed["bb_chips"])
        return _clamp_legal_act("fold", 0.0, legal_actions, raise_range, parsed["bb_chips"])

    # ------------------------------------------------------------ postflop
    def _build_v2_req(
        self,
        street: str,
        board: str,
        parsed: dict[str, Any],
        ranges_oop_ip: list[str],
        hero_player: int,
        hero_combo: str,
        time_budget_ms: int,
        carry_only: bool = False,
    ) -> dict[str, Any]:
        pf_toks = getattr(self, "_last_pf_tokens", None)
        if pf_toks:
            pf_steps = [t for t in pf_toks if not t.endswith(".k") and not t.endswith(".f")]
        else:
            pf_steps = [f"{p}.{s}" for p, s, _ in parsed["pre_steps"] if s in ("c", "r", "j")]
        req: dict[str, Any] = {
            "board": board,
            "starting_pot_bb": float(parsed["start_pots"][street]),
            "stacks_bb": [float(x) for x in parsed["start_stacks"][street]],
            "ranges": ranges_oop_ip,
            "actions": parsed["obs"][street],
            "rake_pct": float(self.rake_pct),
            "rake_cap_bb": float(self.rake_cap_bb),
            "time_budget_ms": int(time_budget_ms),
            "k_continuations": 4,
            "hero_player": hero_player,
            "hero_combo": hero_combo if len(hero_combo) == 4 else None,
            "num_threads": self.num_threads,
        }
        if pf_steps:
            req["preflop_key"] = "F:" + "/".join(pf_steps)
        if street == "flop":
            req["allow_oop_donk"] = self.allow_srp_donk or _allow_oop_donk(parsed["pre_steps"])
        if carry_only:
            req["carry_only"] = True
        return req

    def _solve_street(
        self,
        street: str,
        board: str,
        parsed: dict[str, Any],
        ranges_oop_ip: list[str],
        hero_player: int,
        hero_combo: str,
        time_budget_ms: int,
        carry_only: bool = False,
    ) -> dict[str, Any]:
        """Dispatch HU Flops to exact GTOpen GPU when available (falling back transparently to
        `solver_v2`), and HU Turn/River to `solver_v2`'s exact O(N) vectorized `exact_hu`."""
        if street == "flop" and self._flop_solver is not None:
            allow_donk = self.allow_srp_donk or _allow_oop_donk(parsed["pre_steps"])
            pot_bb = float(parsed["start_pots"]["flop"])
            eff_bb = float(min(parsed["start_stacks"]["flop"]))
            res = self._flop_solver.search_flop(
                board=board,
                pot_bb=pot_bb,
                eff_bb=eff_bb,
                range_oop=ranges_oop_ip[0],
                range_ip=ranges_oop_ip[1],
                allow_oop_donk=allow_donk,
                obs_flop=parsed["obs"]["flop"],
                hero_player=hero_player,
                hero_combo=hero_combo,
            )
            if res is not None:
                return res
        req = self._build_v2_req(
            street, board, parsed, ranges_oop_ip, hero_player, hero_combo, time_budget_ms,
            carry_only=carry_only,
        )
        return self._server.search(req)

    def _ranges_for_street(
        self,
        hand_id: int,
        target_street: str,
        board_full: str,
        parsed: dict[str, Any],
        hero_player: int,
        hero_combo: str,
    ) -> list[str]:
        """Compute exact `[OOP=BB, IP=BTN]` range strings entering `target_street`, solving
        completed earlier streets once and caching their carried combo ranges."""
        _, pre_ranges = self._preflop_key_and_ranges(parsed["pre_steps"], stack_bb=parsed["stack_bb"])
        oop_w = pre_ranges["BB"].copy()
        ip_w = pre_ranges["BTN"].copy()
        if len(hero_combo) == 4:
            cls = hole_cards_to_class(hero_combo[0], hero_combo[2], hero_combo[1] == hero_combo[3])
            cidx = HAND_INDEX[cls]
            if hero_player == 0 and oop_w[cidx] < HERO_FLOOR:
                oop_w[cidx] = HERO_FLOOR
            elif hero_player == 1 and ip_w[cidx] < HERO_FLOOR:
                ip_w[cidx] = HERO_FLOOR

        cur_strs = [range_string(oop_w), range_string(ip_w)]
        if target_street == "flop":
            return cur_strs

        streets = ("flop", "turn", "river")
        target_i = streets.index(target_street)
        carry: dict[str, Any] | None = None

        cache_tag = "hero" if len(hero_combo) == 4 else "pub"
        for si in range(target_i):
            s = streets[si]
            ckey = (hand_id, s, cache_tag)
            if ckey in self._carry_cache:
                carry = self._carry_cache[ckey]
            else:
                if carry is not None:
                    h0 = _combo_floor(carry["hands"][0], hero_combo) if hero_player == 0 else carry["hands"][0]
                    h1 = _combo_floor(carry["hands"][1], hero_combo) if hero_player == 1 else carry["hands"][1]
                    cur_strs = [_combo_string(h0), _combo_string(h1)]
                budget = self.carry_time_ms if s == "flop" else self.turn_time_ms
                res = self._solve_street(
                    s, board_full[: 2 * (3 + si)], parsed, cur_strs, hero_player, hero_combo, budget,
                    carry_only=True,
                )
                extracted = extract_carry(res, [0, 1])
                if extracted is not None and extracted["hands"][0] and extracted["hands"][1]:
                    carry = extracted
                    # Prune old hands from carry cache so RAM stays tiny
                    self._carry_cache = {k: v for k, v in self._carry_cache.items() if k[0] == hand_id}
                    self._carry_cache[ckey] = carry
            if carry is not None:
                h0 = _combo_floor(carry["hands"][0], hero_combo) if hero_player == 0 else carry["hands"][0]
                h1 = _combo_floor(carry["hands"][1], hero_combo) if hero_player == 1 else carry["hands"][1]
                cur_strs = [_combo_string(h0), _combo_string(h1)]

        return cur_strs

    def act(self, resp: dict[str, Any]) -> dict[str, Any]:
        """Compute a guaranteed-legal `ActRequest` dict (`{"action": ..., "amount": ...}`)
        from a raw `GameServiceResponse` JSON dict."""
        hand_id = int(resp["hand_id"])
        game = resp["game"]
        gs = resp["game_state"]
        street = gs["street"]
        legal = list(gs["legal_actions"])
        rr = gs.get("raise_range")

        hero_combo, hero_pos = _hero_info(gs)
        parsed = parse_action_history(
            gs.get("action_history") or [],
            float(game["starting_stack"]),
            [float(x) for x in game["blinds"]],
        )

        if street == "preflop":
            return self._act_preflop(hero_combo, hero_pos, parsed, legal, rr)

        hero_player = 0 if hero_pos == "BB" else 1
        # In HU SRPs, limped pots, and 4-bet pots where BB is not the preflop aggressor,
        # OOP checks ~98.5-100% of flops in GTO; short-circuit immediately without wasting a flop solve.
        if (
            street == "flop"
            and hero_player == 0
            and not parsed["obs"]["flop"]
            and "k" in legal
            and not (self.allow_srp_donk or _allow_oop_donk(parsed["pre_steps"]))
        ):
            return {"action": "k", "amount": None}

        board = _clean_cards(gs.get("board_cards"))
        ranges_oop_ip = self._ranges_for_street(hand_id, street, board, parsed, hero_player, hero_combo)
        budget = {"flop": self.flop_time_ms, "turn": self.turn_time_ms, "river": self.river_time_ms}[street]
        res = self._solve_street(street, board, parsed, ranges_oop_ip, hero_player, hero_combo, budget)

        acts = res.get("actions") or []
        freqs = res.get("hero_freqs")
        if acts and freqs and len(freqs) == len(acts):
            pick = acts[_sample_action([float(x) for x in freqs], self.rng)]
            return _clamp_legal_act(pick["kind"], float(pick.get("to_bb") or 0.0), legal, rr, parsed["bb_chips"])

        # Safety fallback if target node wasn't matched (should not happen)
        return _clamp_legal_act("check" if "k" in legal else "call", 0.0, legal, rr, parsed["bb_chips"])

    def query_range_policy(
        self,
        resp: dict[str, Any],
        actor_pos: str,
        public_only: bool = True,
        time_budget_override_ms: int | None = None,
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Return `(legal_actions_list, combo_probs[1326, len(actions)])` for `actor_pos` (`'BTN'|'BB'`)
        at `resp` using the exact same blueprint / GPU Flop / `exact_hu` Turn+River engines as `act()`.

        Used by Local Best Response (`benchmarks/lbr.py`) to maintain exact Bayesian belief updates
        and query `P_bot(fold | c)` for hypothetical off-tree LBR probes WITHOUT peeking at the bot's
        private hole cards (`public_only=True` passes `hero_combo=""`).
        """
        from benchmarks.sim import COMBO_CLASS_IDX, combo_idx_from_str

        hand_id = int(resp["hand_id"])
        game = resp["game"]
        gs = resp["game_state"]
        street = gs["street"]
        legal = list(gs["legal_actions"])
        rr = gs.get("raise_range")
        hero_pos = "BTN" if str(actor_pos).upper() in ("SB", "BTN", "BTN/SB", "IP") else "BB"
        hero_combo = ""
        if not public_only:
            try:
                hero_combo, hero_pos = _hero_info(gs)
            except Exception:
                hero_combo = ""

        parsed = parse_action_history(
            gs.get("action_history") or [],
            float(game["starting_stack"]),
            [float(x) for x in game["blinds"]],
        )

        # ---- Preflop: exact 169-class GPU library (or blueprint fallback) expanded across 1,326 combos ----
        if street == "preflop":
            actual_hi = max(parsed["pre_inv"]["BTN"], parsed["pre_inv"]["BB"])
            if self._use_exact_preflop and self._preflop_lib is not None:
                q = self._preflop_lib.query(
                    2,
                    float(parsed["stack_bb"]),
                    parsed["pre_steps"],
                    hero_pos=hero_pos,
                    hand_idx=None,
                    rake_pct=self.rake_pct,
                    rake_cap_bb=self.rake_cap_bb,
                    actual_high_bet_bb=actual_hi,
                )
                if q is not None:
                    clamped_acts = []
                    for a, amt in zip(q["actions"], q["amounts_bb"]):
                        kind = "allin" if (a == "raise" and float(amt) >= parsed["stack_bb"] - 1e-6) else a
                        clamped_acts.append(_clamp_legal_act(kind, float(amt), legal, rr, parsed["bb_chips"]))
                    strat_169 = np.asarray(q["strategy"], dtype=np.float64)
                    probs = strat_169[:, COMBO_CLASS_IDX].T.copy()
                    return _merge_clamped_policy(clamped_acts, probs)

            key, _ = self._preflop_key_and_ranges(parsed["pre_steps"], next_pos=hero_pos, stack_bb=parsed["stack_bb"])
            node = self._preflop_lines.get(key) if key else None
            if node is not None:
                acts = node["actions"]
                amts = node.get("amounts_bb")
                node_facing = float(node.get("facing") or 1.0)
                clamped_acts: list[dict[str, Any]] = []
                for i, a in enumerate(acts):
                    if a == "raise":
                        if amts and i < len(amts) and float(amts[i]) > 0.0:
                            to_bb = float(amts[i])
                            if node_facing > 1.05 and actual_hi > 1.05 and abs(actual_hi - node_facing) > 0.05:
                                to_bb = round(to_bb * (actual_hi / node_facing), 2)
                            if to_bb >= parsed["stack_bb"] * float(self._cfg.get("preflop_commit_frac", 0.40)):
                                to_bb = parsed["stack_bb"]
                        else:
                            to_bb = self._preflop_raise_to_bb(
                                hero_pos, parsed["pre_steps"], parsed["pre_inv"], parsed["stack_bb"]
                            )
                        kind = "allin" if to_bb >= parsed["stack_bb"] - 1e-6 else "raise"
                        clamped_acts.append(_clamp_legal_act(kind, to_bb, legal, rr, parsed["bb_chips"]))
                    else:
                        clamped_acts.append(_clamp_legal_act(a, 0.0, legal, rr, parsed["bb_chips"]))

                strat_169 = np.asarray(node["strategy"], dtype=np.float64)  # (na, 169)
                probs = strat_169[:, COMBO_CLASS_IDX].T.copy()  # (1326, na)
                # Merge duplicate clamped actions (e.g. two raises clamped to same all-in)
                return _merge_clamped_policy(clamped_acts, probs)

            # Deep off-tree preflop fallback matching `_act_preflop`
            act_jam = _clamp_legal_act("allin", parsed["stack_bb"], legal, rr, parsed["bb_chips"])
            act_call = _clamp_legal_act("call", 0.0, legal, rr, parsed["bb_chips"])
            act_fold = _clamp_legal_act("fold", 0.0, legal, rr, parsed["bb_chips"])
            probs = np.zeros((1326, 3), dtype=np.float64)
            jam_ids = {HAND_INDEX["AA"], HAND_INDEX["KK"]}
            call_ids = {HAND_INDEX["QQ"], HAND_INDEX["AKs"], HAND_INDEX["AKo"]}
            for ci in range(1326):
                cid = int(COMBO_CLASS_IDX[ci])
                if cid in jam_ids:
                    probs[ci, 0] = 1.0
                elif cid in call_ids:
                    probs[ci, 1] = 1.0
                else:
                    probs[ci, 2] = 1.0
            return _merge_clamped_policy([act_jam, act_call, act_fold], probs)

        # ---- Postflop ----
        hero_player = 0 if hero_pos == "BB" else 1
        if (
            street == "flop"
            and hero_player == 0
            and not parsed["obs"]["flop"]
            and "k" in legal
            and not (self.allow_srp_donk or _allow_oop_donk(parsed["pre_steps"]))
        ):
            probs = np.ones((1326, 1), dtype=np.float64)
            return [{"action": "k", "amount": None}], probs

        board = _clean_cards(gs.get("board_cards"))
        ranges_oop_ip = self._ranges_for_street(hand_id, street, board, parsed, hero_player, hero_combo)
        budget = (
            int(time_budget_override_ms)
            if time_budget_override_ms is not None
            else {"flop": self.flop_time_ms, "turn": self.turn_time_ms, "river": self.river_time_ms}[street]
        )
        res = self._solve_street(street, board, parsed, ranges_oop_ip, hero_player, hero_combo, budget)

        acts = res.get("actions") or []
        hands = res.get("hands") or []
        if not acts:
            fb = _clamp_legal_act("check" if "k" in legal else "call", 0.0, legal, rr, parsed["bb_chips"])
            return [fb], np.ones((1326, 1), dtype=np.float64)

        clamped_acts = [
            _clamp_legal_act(a["kind"], float(a.get("to_bb") or 0.0), legal, rr, parsed["bb_chips"])
            for a in acts
        ]
        na = len(clamped_acts)
        # Compute range-average fallback distribution for any off-range combo
        avg = np.zeros(na, dtype=np.float64)
        wsum = 0.0
        for h in hands:
            st = h.get("strategy")
            if st and len(st) == na:
                raw_w = h.get("weight")
                w = 1.0 if raw_w is None else max(float(raw_w), 0.0)
                if w > 0.0:
                    avg += w * np.asarray(st, dtype=np.float64)
                    wsum += w
        if wsum > 0.0 and avg.sum() > 1e-9:
            avg /= avg.sum()
        else:
            avg[:] = 1.0 / na

        probs = np.broadcast_to(avg, (1326, na)).copy()
        for h in hands:
            c = str(h.get("combo") or "")
            st = h.get("strategy")
            if len(c) == 4 and st and len(st) == na:
                v = np.maximum(0.0, np.asarray(st, dtype=np.float64))
                s = float(v.sum())
                if s > 1e-9:
                    probs[combo_idx_from_str(c)] = v / s

        return _merge_clamped_policy(clamped_acts, probs)


def _merge_clamped_policy(
    clamped_acts: list[dict[str, Any]],
    probs: np.ndarray,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Merge identical `(action, amount)` columns after ACPC clamping and renormalize rows."""
    order: list[tuple[str, int | None]] = []
    idx_map: dict[tuple[str, int | None], int] = {}
    for a in clamped_acts:
        key = (str(a["action"]), None if a["amount"] is None else int(a["amount"]))
        if key not in idx_map:
            idx_map[key] = len(order)
            order.append(key)
    merged = np.zeros((probs.shape[0], len(order)), dtype=np.float64)
    for col, a in enumerate(clamped_acts):
        key = (str(a["action"]), None if a["amount"] is None else int(a["amount"]))
        merged[:, idx_map[key]] += probs[:, col]
    row_sums = merged.sum(axis=1, keepdims=True)
    bad = row_sums[:, 0] <= 1e-12
    if np.any(bad):
        merged[bad, :] = 1.0 / len(order)
        row_sums = merged.sum(axis=1, keepdims=True)
    merged /= row_sums
    out_acts = [{"action": k[0], "amount": k[1]} for k in order]
    return out_acts, merged
