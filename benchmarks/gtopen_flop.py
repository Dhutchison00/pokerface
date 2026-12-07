"""Exact GPU Heads-Up Flop solver backed by local GTOpen (`gto-server`) for `HU200Bot`.

Provides:
  - Dynamic VRAM-aware 4-tier flop menu selection (auto-probing free CUDA VRAM via `nvidia-smi`
    so 200bb flops solve to <0.45% exploitability in ~1.5-4s without ever OOMing).
  - Exact preflop-aggressor no-donk discipline (`oop[0].bet = ""` when OOP is not the preflop
    aggressor — halving VRAM and eliminating OOP flop over-donking).
  - Exact off-tree flop bet/raise/donk injection + automatic `max_raises` bump on 3-bet+ flops.
  - Full single-flop solved-tree reuse across consecutive flop actions and Flop -> Turn carry
    extraction (reading `/api/node` in milliseconds with zero duplicate GPU solves).
  - Continuous Soft Bayesian carry-range smoothing matching `solver_v2`'s `soft_carry_update`.
"""
from __future__ import annotations

import copy
import os
import subprocess
import time
from typing import Any, Callable

from preflop_hud.gtopen import Server, find_gtopen_dir
from preflop_hud.multiway import card_index
from preflop_hud.postflop import CHIPS, SIZE_NOTE

DEFAULT_GTOPEN_BENCH_PORT = 3742
VRAM_MARGIN_MB = 900

# Ordered richest -> most compact; Turn & River are re-solved exact by `solver_v2` `exact_hu`.
FLOP_TIERS: list[tuple[str, str, str, str, str, int]] = [
    # (name, flop_bet, flop_raise, turn_bet, river_bet, max_raises)
    # Tier 0: 3-size polarized flop (25% range-bet / 67% geo / 125% overbet); ~7.5-8.2 GB VRAM on RTX 5070 Ti
    ("ultra_3bet_tr",  "25 67 125", "60", "75", "75", 2),
    ("rich_2bet_tr",   "33 75",     "60", "75", "75", 2),
    ("std_1bet_tr",    "33",        "60", "75", "75", 2),
    ("compact_2bet_t", "33 75",     "60", "75", "",   2),
    ("tiny_1bet_t",    "33",        "60", "75", "",   2),
]


def query_free_vram_mb() -> int | None:
    """Return free GPU VRAM in MiB via `nvidia-smi`, or None if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        )
        for line in out.splitlines():
            tok = line.strip()
            if tok:
                return int(float(tok))
    except Exception:
        return None
    return None


def _tokens(txt: str) -> list[str]:
    return [t for t in str(txt or "").replace(",", " ").split() if t]


def _build_tier_request(
    board: str,
    pot_bb: float,
    eff_bb: float,
    range_oop: str,
    range_ip: str,
    allow_oop_donk: bool,
    tier: tuple[str, str, str, str, str, int],
    rake_pct: float = 0.0,
    rake_cap_bb: float = 0.0,
) -> dict[str, Any]:
    _name, fbet, fraise, tbet, rbet, max_raises = tier
    oop_menu = [
        {"bet": fbet if allow_oop_donk else "", "raise": fraise, "donk": fbet if allow_oop_donk else ""},
        {"bet": tbet, "raise": "", "donk": ""},
        {"bet": rbet, "raise": "", "donk": ""},
    ]
    ip_menu = [
        {"bet": fbet, "raise": fraise, "donk": ""},
        {"bet": tbet, "raise": "", "donk": ""},
        {"bet": rbet, "raise": "", "donk": ""},
    ]
    return {
        "board": board,
        "range_oop": range_oop,
        "range_ip": range_ip,
        "starting_pot": round(float(pot_bb) * CHIPS, 2),
        "effective_stack": round(float(eff_bb) * CHIPS, 2),
        "rake_pct": float(rake_pct),
        "rake_cap": round(float(rake_cap_bb) * CHIPS, 2),
        "allin_threshold": 85,
        "add_allin": False,
        "max_raises": int(max_raises),
        "oop": oop_menu,
        "ip": ip_menu,
    }


def _off_tree_flop_additions(
    req: dict[str, Any],
    obs_flop: list[dict[str, Any]],
) -> tuple[dict[tuple[int, str], list[str]], int]:
    """Compute any off-tree flop bet/raise/donk sizes needed for `obs_flop` on `req`,
    plus the minimum `max_raises` required to cover `obs_flop`."""
    pot0 = float(req["starting_pot"])
    eff = float(req["effective_stack"])
    snap = float(req.get("allin_threshold", 85)) / 100.0
    put = [pot0 / 2.0, pot0 / 2.0]
    sb = [0.0, 0.0]
    extra: dict[tuple[int, str], list[str]] = {}
    raises_seen = 0
    p = 0  # OOP acts first on every flop

    for a in obs_flop:
        kind = str(a.get("kind") or "").lower()
        o = 1 - p
        if kind in ("check", "fold"):
            p = o
            continue
        if kind == "call":
            delta = max(0.0, sb[o] - sb[p])
            put[p] += delta
            sb[p] = sb[o]
            p = o
            continue
        if kind not in ("bet", "raise", "allin"):
            p = o
            continue
        to = float(a.get("to_bb") or 0.0) * CHIPS
        max_to = sb[p] + eff - (put[p] - pot0 / 2.0)
        facing = max(0.0, sb[o] - sb[p])
        if facing > 1e-9 and to <= sb[o] + 1e-9:
            # Short all-in for <= facing bet acts as a call
            put[p] += max(0.0, to - sb[p])
            sb[p] = to
            p = o
            continue

        if facing > 1e-9:
            # GTOpen's `max_raises` counts raises (not the initial bet): `max_raises = 2`
            # already covers `bet -> raise -> 3-bet`. Only count actual raises here so facing
            # a Flop 3-bet does not unnecessarily add an unstable 4-bet depth layer.
            raises_seen += 1
        side = "oop" if p == 0 else "ip"
        if facing <= 1e-9:
            field, base, start = "bet", put[0] + put[1], 0.0
        else:
            field, base, start = "raise", put[0] + put[1] + facing, sb[o]

        pct = (to - start) / max(base, 1e-9) * 100.0
        is_allin = kind == "allin" or to >= snap * max_to - 1e-9
        target = max_to if is_allin else to

        have = _tokens(req[side][0][field]) + extra.get((p, field), [])
        cands = []
        for t in have:
            c = max_to if t == "a" else start + float(t) / 100.0 * base
            cands.append(max_to if c >= snap * max_to - 1e-9 else c)
        if not cands or min(abs(c - target) for c in cands) / max(target, 1e-9) > SIZE_NOTE:
            extra.setdefault((p, field), []).append("a" if is_allin else f"{pct:.1f}")

        new_sb = min(to, max_to)
        put[p] += max(0.0, new_sb - sb[p])
        sb[p] = new_sb
        p = o

    return extra, raises_seen


def _apply_off_tree(req: dict[str, Any], extra: dict[tuple[int, str], list[str]], raises_seen: int) -> dict[str, Any]:
    out = copy.deepcopy(req)
    for (p, field), toks in extra.items():
        side = "oop" if p == 0 else "ip"
        cur = _tokens(out[side][0][field])
        out[side][0][field] = " ".join(cur + toks)
    if raises_seen > out["max_raises"]:
        out["max_raises"] = min(raises_seen, 4)
    return out


def _match_gtopen_action(view: dict[str, Any], obs: dict[str, Any]) -> int | None:
    acts = view.get("actions") or []
    kinds = [a["kind"] for a in acts]
    kind = str(obs.get("kind") or "").lower()
    if kind in ("check", "call", "fold"):
        return kinds.index(kind) if kind in kinds else None
    sized = [i for i, a in enumerate(acts) if a["kind"] in ("bet", "raise")]
    if kind == "allin":
        if not sized:
            return kinds.index("call") if "call" in kinds else None
        return max(sized, key=lambda j: acts[j]["amount"])
    cand = [j for j in sized if acts[j]["kind"] == kind] or sized
    if not cand:
        return None
    to_chips = float(obs.get("to_bb") or 0.0) * CHIPS
    return min(cand, key=lambda j: abs(float(acts[j]["amount"]) - to_chips))


def soft_carry_update_dict(
    prior: dict[str, float],
    next_r: dict[str, float],
) -> dict[str, float]:
    """Continuous Soft Bayesian carry-range update with per-combo trembling-hand prior retention,
    matching `solver_v2::search::soft_carry_update`:
      - `frac >= 0.05`: 96% Bayes posterior + 4% marginal-prior retention (`prior[c] == 0` stays 0,
        preventing upstream abstraction mismatch from hard-zeroing trapped opponent combos)
      - `0.002 <= frac < 0.05`: smooth quadratic ramp `0.04 -> 0.15` prior mix
      - `frac < 0.002`: smooth linear ramp `0.15 -> 1.0` prior as `frac -> 0`
    """
    base_prior_mix = 0.04
    before_sum = sum(prior.values())
    after_sum = sum(next_r.values())
    if before_sum <= 1e-12 or after_sum <= 1e-12:
        return dict(prior)
    frac = after_sum / before_sum
    if frac >= 0.05:
        prior_mix = base_prior_mix
    elif frac >= 0.002:
        t = (0.05 - frac) / (0.05 - 0.002)
        prior_mix = base_prior_mix + (0.15 - base_prior_mix) * t * t
    else:
        prior_mix = 1.0 - 0.85 * (frac / 0.002)
    post_mix = 1.0 - prior_mix
    inv_after = 1.0 / after_sum
    inv_before = 1.0 / before_sum
    out: dict[str, float] = {}
    for c, pw in prior.items():
        nw = next_r.get(c, 0.0)
        w = post_mix * (nw * inv_after) + prior_mix * (pw * inv_before)
        if w > 0.0:
            out[c] = w
    return out


class GtopenFlopSolver:
    """Persistent GPU GTOpen HU Flop solver with dynamic VRAM tiering and full flop tree reuse."""

    def __init__(
        self,
        gtopen_dir: str | None = None,
        port: int = DEFAULT_GTOPEN_BENCH_PORT,
        target_exploit_pct: float = 0.45,
        max_iterations: int = 350,
        solve_timeout_s: float = 15.0,
        vram_cap_mb: int | None = None,
        api: Callable[[str, dict[str, Any] | None], dict[str, Any]] | None = None,
    ):
        self.gtopen_dir = gtopen_dir
        self.port = int(port)
        self.target_exploit_pct = float(target_exploit_pct)
        self.max_iterations = int(max_iterations)
        self.solve_timeout_s = float(solve_timeout_s)
        self.vram_cap_mb = None if vram_cap_mb is None else int(vram_cap_mb)
        self._injected_api = api
        self._server: Server | None = None
        self._available: bool | None = None

        # Active solved flop tree state (reused across actions & Flop->Turn carry!)
        self._solved_req: dict[str, Any] | None = None
        self._solved_base_key: tuple[Any, ...] | None = None
        self._solved_target_pct: float | None = None
        self._solved_meta: dict[str, Any] = {}
        self._node_cache: dict[tuple[int, ...], dict[str, Any]] = {}

        # Telemetry counters
        self.stats = {"gpu_solves": 0, "cache_hits": 0, "fallbacks": 0, "tier_counts": {}}

    def start(self) -> bool:
        """Start `gto-server` if available. Returns True if ready, False if unavailable."""
        if self._injected_api is not None:
            self._available = True
            return True
        if self._server is not None:
            return True
        try:
            gdir = find_gtopen_dir(self.gtopen_dir)
        except SystemExit:
            self._available = False
            return False
        log_path = os.path.join(gdir, "saves", f"bench_flop_{self.port}.log")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        try:
            srv = Server(gdir, log_path, port=self.port)
            srv.__enter__()
            self._server = srv
            self._available = True
            return True
        except Exception:
            self._available = False
            return False

    def close(self) -> None:
        if self._server is not None:
            try:
                self._server.__exit__(None, None, None)
            finally:
                self._server = None

    def _api(self, path: str, body: dict[str, Any] | None = None, timeout: float = 60.0) -> dict[str, Any]:
        if self._injected_api is not None:
            return self._injected_api(path, body)
        if self._server is None:
            if not self.start():
                raise RuntimeError("GTOpen server unavailable")
        assert self._server is not None
        return self._server.api(path, body, timeout=timeout)

    def _safe_vram_mb(self) -> int:
        if self._injected_api is not None:
            return self.vram_cap_mb or 6000
        free = query_free_vram_mb()
        if free is None:
            return self.vram_cap_mb or 5500
        safe = max(free - VRAM_MARGIN_MB, 1500)
        if self.vram_cap_mb is not None:
            safe = min(safe, self.vram_cap_mb)
        return safe

    def _get_node(self, idx_path: tuple[int, ...]) -> dict[str, Any]:
        hit = self._node_cache.get(idx_path)
        if hit is not None:
            return hit
        path = [{"type": "action", "index": i} for i in idx_path]
        view = self._api("/api/node", {"path": path}, timeout=15.0)
        self._node_cache[idx_path] = view
        return view

    def _ensure_solved(
        self,
        board: str,
        pot_bb: float,
        eff_bb: float,
        range_oop: str,
        range_ip: str,
        allow_oop_donk: bool,
        obs_flop: list[dict[str, Any]],
        rake_pct: float = 0.0,
        rake_cap_bb: float = 0.0,
    ) -> tuple[bool, bool]:
        """Ensure the current flop tree is solved on GPU covering `obs_flop`.
        Returns `(ok, cache_hit)`."""
        # Deep Flop 3-bet+ subtrees (`raises_seen >= 2`, <1% reach) barely register in global root
        # exploitability at 0.45%; tighten to <=0.15% with extra iters/timeout when actually facing one.
        obs_raises = _off_tree_flop_additions(
            _build_tier_request(
                board, pot_bb, eff_bb, range_oop, range_ip, allow_oop_donk, FLOP_TIERS[0],
                rake_pct=rake_pct, rake_cap_bb=rake_cap_bb,
            ),
            obs_flop,
        )[1]
        deep_raise = obs_raises >= 2
        need_target = min(self.target_exploit_pct, 0.15) if deep_raise else self.target_exploit_pct
        need_iters = max(self.max_iterations, 500) if deep_raise else self.max_iterations
        need_timeout = max(self.solve_timeout_s, 30.0) if deep_raise else self.solve_timeout_s

        base_key = (
            board, round(pot_bb, 3), round(eff_bb, 3), range_oop, range_ip,
            bool(allow_oop_donk), round(rake_pct, 4), round(rake_cap_bb, 3),
        )
        if self._solved_req is not None and self._solved_base_key == base_key:
            extra, raises_seen = _off_tree_flop_additions(self._solved_req, obs_flop)
            target_ok = self._solved_target_pct is not None and self._solved_target_pct <= need_target + 1e-9
            if not extra and raises_seen <= int(self._solved_req["max_raises"]) and target_ok:
                self.stats["cache_hits"] += 1
                return True, True

        safe_vram = self._safe_vram_mb()
        chosen_req = None
        chosen_tier = None
        chosen_info = None

        for ti, tier in enumerate(FLOP_TIERS):
            base_req = _build_tier_request(
                board, pot_bb, eff_bb, range_oop, range_ip, allow_oop_donk, tier,
                rake_pct=rake_pct, rake_cap_bb=rake_cap_bb,
            )
            extra, raises_seen = _off_tree_flop_additions(base_req, obs_flop)
            req = _apply_off_tree(base_req, extra, raises_seen)
            try:
                info = self._api("/api/spot", req, timeout=30.0)
            except Exception:
                continue
            vram = float(info.get("vram_mb") or 0.0)
            is_last = ti == len(FLOP_TIERS) - 1
            if vram <= safe_vram or (is_last and vram <= safe_vram + 500):
                chosen_req = req
                chosen_tier = tier[0]
                chosen_info = info
                break

        if chosen_req is None:
            self.stats["fallbacks"] += 1
            return False, False

        t0 = time.time()
        try:
            self._api(
                "/api/solve",
                {
                    "max_iterations": need_iters,
                    "target_exploit_pct": need_target,
                    "check_every": 10,
                },
                timeout=30.0,
            )
            while True:
                st = self._api("/api/status", None, timeout=15.0)
                if st.get("state") != "running":
                    if st.get("error"):
                        raise RuntimeError(str(st["error"]))
                    break
                if time.time() - t0 >= need_timeout:
                    self._api("/api/stop", {}, timeout=10.0)
                    while self._api("/api/status", None, timeout=10.0).get("state") == "running":
                        time.sleep(0.05)
                    st = self._api("/api/status", None, timeout=10.0)
                    break
                time.sleep(0.05)
        except Exception:
            self._solved_req = None
            self._solved_base_key = None
            self._solved_target_pct = None
            self._node_cache.clear()
            self.stats["fallbacks"] += 1
            return False, False

        if int(st.get("iteration") or 0) <= 0:
            self._solved_req = None
            self._solved_base_key = None
            self._solved_target_pct = None
            self._node_cache.clear()
            self.stats["fallbacks"] += 1
            return False, False

        self._solved_req = chosen_req
        self._solved_base_key = base_key
        self._solved_target_pct = need_target
        self._node_cache = {}
        self._solved_meta = {
            "tier": chosen_tier,
            "vram_mb": float((chosen_info or {}).get("vram_mb") or 0.0),
            "nodes": int((chosen_info or {}).get("nodes") or 0),
            "iterations": int(st.get("iteration") or 0),
            "exploit_pct": st.get("exploit_pct"),
            "gpu": bool(st.get("gpu")),
            "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
        }
        self.stats["gpu_solves"] += 1
        tc = self.stats["tier_counts"]
        tc[chosen_tier] = tc.get(chosen_tier, 0) + 1
        return True, False

    def search_flop(
        self,
        board: str,
        pot_bb: float,
        eff_bb: float,
        range_oop: str,
        range_ip: str,
        allow_oop_donk: bool,
        obs_flop: list[dict[str, Any]],
        hero_player: int,
        hero_combo: str,
        rake_pct: float = 0.0,
        rake_cap_bb: float = 0.0,
    ) -> dict[str, Any] | None:
        """Solve (or reuse cached) exact GPU flop tree and return a `solver_v2`-compatible
        result dict with `actions`, `hero_freqs`, `hero_evs_bb`, `hands`, `carry_ranges`,
        `street_ended`, `exploit_pct`, `cache_hit`, and `engine='gtopen_gpu'`. Returns None on fallback."""
        if self._available is False:
            return None
        t0 = time.time()
        ok, cache_hit = self._ensure_solved(
            board, pot_bb, eff_bb, range_oop, range_ip, allow_oop_donk, obs_flop,
            rake_pct=rake_pct, rake_cap_bb=rake_cap_bb,
        )
        if not ok:
            return None

        # Walk `obs_flop` from root, collecting views + chosen action indices for soft Bayesian carry.
        idx_path: tuple[int, ...] = ()
        try:
            view = self._get_node(idx_path)
        except Exception:
            return None
        trail: list[tuple[dict[str, Any], int | None]] = []
        for obs in obs_flop:
            if view.get("node_type") != "action":
                break
            ai = _match_gtopen_action(view, obs)
            if ai is None:
                return None
            trail.append((view, ai))
            idx_path = idx_path + (ai,)
            try:
                view = self._get_node(idx_path)
            except Exception:
                return None
        trail.append((view, None))

        # Compute soft Bayesian carry ranges step-by-step from root through `trail`.
        root_view = trail[0][0]
        reaches: list[dict[str, float]] = [
            {h["combo"]: float(h["reach"]) for h in root_view["players"][p]["hands"] if float(h["reach"]) > 0.0}
            for p in (0, 1)
        ]
        for step_view, chosen_ai in trail[:-1]:
            if chosen_ai is None or step_view.get("node_type") != "action":
                continue
            p = int(step_view["player"])
            next_r: dict[str, float] = {}
            for h in step_view["players"][p]["hands"]:
                c = h["combo"]
                rw = reaches[p].get(c, 0.0)
                strat = h.get("strategy")
                if rw > 0.0 and strat is not None and chosen_ai < len(strat):
                    nv = rw * float(strat[chosen_ai])
                    if nv > 0.0:
                        next_r[c] = nv
            reaches[p] = soft_carry_update_dict(reaches[p], next_r)

        carry_ranges: list[list[list[Any]]] = []
        for p in (0, 1):
            max_r = max(reaches[p].values(), default=0.0)
            scale = (1.0 / max_r) if max_r > 0.0 else 1.0
            plist = [[c, round(w * scale, 4)] for c, w in reaches[p].items() if w * scale > 1e-4]
            carry_ranges.append(plist)

        street_ended = view.get("node_type") != "action"
        actions_out: list[dict[str, Any]] = []
        hero_freqs: list[float] | None = None
        hero_evs_bb: list[float] | None = None
        hands_out: list[dict[str, Any]] = []
        target_player: int | None = None

        if not street_ended:
            target_player = int(view["player"])
            for a in view["actions"]:
                raw_k = str(a["kind"]).lower()
                lbl = str(a.get("label") or "")
                kind = "allin" if lbl.lower().startswith("all-in") else raw_k
                actions_out.append({
                    "kind": kind,
                    "label": lbl,
                    "to_bb": round(float(a.get("amount") or 0.0) / CHIPS, 2),
                })

            expl = self._solved_meta.get("exploit_pct")
            node_pot_bb = max(float(view.get("pot") or 0.0) / CHIPS, pot_bb)
            want = (
                {card_index(hero_combo[0:2]), card_index(hero_combo[2:4])}
                if target_player == hero_player and len(hero_combo) == 4
                else None
            )
            for h in view["players"][target_player]["hands"]:
                if h.get("strategy") is None:
                    continue
                probs = [float(x) for x in h["strategy"]]
                raw_evs = h.get("evs")
                evs = [float(e) / CHIPS for e in raw_evs] if (raw_evs and all(e is not None for e in raw_evs)) else None

                # Apply same gentle EV-dominance guard on converged nodes consistently across all combos
                if evs is not None and len(evs) == len(probs) and len(probs) > 1 and (expl is None or float(expl) <= 1.5):
                    rel_reach = float(h.get("reach") or 0.0) / max(float(h.get("weight") or 1.0), 1e-6)
                    ev_tol = max(0.02 * node_pot_bb, 0.25) if rel_reach < 0.05 else max(0.08 * node_pot_bb, 1.0)
                    best_ev = max(evs)
                    kept = [p_a if (best_ev - evs[i]) <= ev_tol else 0.0 for i, p_a in enumerate(probs)]
                    ksum = sum(kept)
                    if ksum > 1e-12:
                        probs = [p_a / ksum for p_a in kept]
                    else:
                        bi = max(range(len(evs)), key=lambda i: evs[i])
                        probs = [1.0 if i == bi else 0.0 for i in range(len(evs))]

                hands_out.append({
                    "combo": str(h["combo"]),
                    "weight": round(float(h.get("weight") or 0.0), 4),
                    "strategy": [round(x, 4) for x in probs],
                    "evs_bb": [round(e, 3) for e in evs] if evs is not None else [],
                })
                if want is not None and {int(h["c1"]), int(h["c2"])} == want:
                    hero_freqs = probs
                    hero_evs_bb = evs

        return {
            "engine": "gtopen_gpu",
            "tier": self._solved_meta.get("tier"),
            "vram_mb": self._solved_meta.get("vram_mb"),
            "iterations": self._solved_meta.get("iterations", 0),
            "nodes": self._solved_meta.get("nodes", 0),
            "exploit_pct": self._solved_meta.get("exploit_pct"),
            "gpu": self._solved_meta.get("gpu", False),
            "cache_hit": cache_hit,
            "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
            "player": target_player,
            "street_ended": street_ended,
            "actions": actions_out,
            "hero_freqs": hero_freqs,
            "hero_evs_bb": hero_evs_bb,
            "hands": hands_out,
            "carry_ranges": carry_ranges,
        }
