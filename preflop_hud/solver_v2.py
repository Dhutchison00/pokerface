"""Python bridge for `solver_v2` (Pluribus-style blueprint + real-time depth-limited k-continuation search).

    python -m preflop_hud.solver_v2 estimate --preset lean --players 8 --stack 40
    python -m preflop_hud.solver_v2 build-buckets --buckets 200 --samples 40000
    python -m preflop_hud.solver_v2 train --preset lean --players 8 --stack 40 --iters 2000000
    python -m preflop_hud.solver_v2 export-charts --blueprint data/solver_v2/bp_n8_s40_lean.bp
    python -m preflop_hud.solver_v2 match --blueprint data/solver_v2/bp_n8_s40_lean.bp --deals 5000

Designed around Scope #2:
  - 8-seat preflop table capped at 3-way postflop with a lean/medium postflop menu locally
    (~0.2-1.6 GB RAM on desktop, fits comfortably inside 32 GB RAM and leverages the 7800X3D's
    96 MB L3 cache).
  - Scales directly to richer postflop menus (`--preset rich` or `--preset server`, or a custom
    JSON `--config` with richer bet/raise menus, more buckets, or `--max-postflop 4`) on a
    high-RAM server with zero code changes.
  - Real-time depth-limited search solves the current street unabstracted with exact real stacks
    (including asymmetric stacks & side pots), off-tree bet injection, and k=4 biased blueprint
    continuations at turn/river leaves.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np

from . import modes
from .cards import HAND_NAMES, hole_cards_to_class
from .gtopen import EXPORT_VERSION
from .multiway import action_order, card_index, players_at
from .postflop import HERO_FLOOR, _combo_string, range_string
from .solver import DEFAULT_PARAMS
from .spot import POSITION_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRATE_DIR = os.path.join(ROOT, "solver_v2")
DATA_DIR = os.environ.get("SOLVER_V2_DATA_DIR") or os.path.join(ROOT, "data", "solver_v2")
DEFAULT_BUCKETS = os.path.join(DATA_DIR, "buckets_200_deep.bkt")
MIN_CHART_ITERS = 200_000_000   # skip under-trained test exports (e.g. 20M lean) for live preflop charts


def _bkt_count_from_name(fn: str) -> int:
    import re
    m = re.search(r"(\d+)bkt", fn.lower())
    return int(m.group(1)) if m else 100


class SolverV2ChartStore:
    """Finds high-iteration exported `solver_v2` `.npz` preflop charts (with multiway lines).

    Matches `(n, eff, dead, tag)` against trained blueprints meeting `min_iters` (default 200M
    deals), accepting a blueprint of stack `S` when `eff >= 0.5 * S` (so our 100bb blueprints
    serve deep `>= 50bb` 6/8-max pots while leaving shorter stacks on ExactPreflopLibrary/GTOpen).
    """

    def __init__(
        self,
        directory: str = DATA_DIR,
        dead_tolerance: float = 0.5,
        min_iters: int = MIN_CHART_ITERS,
    ):
        self.dir = directory
        self.tol = dead_tolerance
        self.min_iters = int(min_iters)
        self._index: list[tuple[int, float, float, int, int, str, str]] | None = None
        self._mtime: float | None = None
        self._cache: dict[str, Any] = {}

    def _refresh(self) -> None:
        try:
            mtime = os.stat(self.dir).st_mtime
        except OSError:
            mtime = None
        if self._index is None or mtime != self._mtime:
            self._index, self._mtime = self._scan(), mtime
            self._cache = {}

    def _scan(self) -> list[tuple[int, float, float, int, int, str, str, str]]:
        index = []
        if os.path.isdir(self.dir):
            for fn in sorted(os.listdir(self.dir)):
                if not fn.endswith(".npz") or fn.endswith(".tmp.npz"):
                    continue
                path = os.path.join(self.dir, fn)
                try:
                    with np.load(path) as z:
                        m = json.loads(bytes(z["meta"]).decode())
                    if (
                        m.get("export_version") == EXPORT_VERSION
                        and m.get("engine") == "solver_v2"
                        and int(m.get("iterations") or 0) >= self.min_iters
                        and "lines__index" in z.files
                    ):
                        prof = str(m.get("profile") or "").lower()
                        if not prof:
                            fn_l = fn.lower()
                            prof = "exploit" if ("exploit" in fn_l or "soft_pool" in fn_l or "limp_station" in fn_l) else "gto"
                        index.append((
                            int(m["n"]),
                            float(m["stack"]),
                            float(m["dead"]),
                            int(m.get("iterations") or 0),
                            _bkt_count_from_name(fn),
                            str(m.get("tag") or ""),
                            prof,
                            path,
                        ))
                except Exception:
                    continue
        return index

    def get(self, n: int, eff: float, dead: float, tag: str = "", profile: str = "gto") -> Any:
        from .gtopen import GtopenChart
        self._refresh()
        assert self._index is not None
        want_prof = (profile or "gto").lower()
        best = None
        for (fn, fs, fd, iters, bkts, ft, fprof, path) in self._index:
            if fn != n or abs(fd - dead) > self.tol:
                continue
            tag_exact = (ft == tag)
            if not tag_exact:
                # Allow a cash chart with slightly different rake cap as fallback within cash mode.
                if not (tag.startswith("_cash_") and ft.startswith("_cash_")):
                    continue
            if eff < 0.5 * fs:
                continue
            prof_mismatch = (fprof != want_prof)
            if want_prof == "gto" and prof_mismatch:
                # Never leak an exploit chart into a pure GTO query!
                continue
            rel_stack = abs(eff - fs) / max(fs, 1.0)
            rank = (prof_mismatch, not tag_exact, rel_stack, abs(fd - dead), -bkts, -iters)
            if best is None or rank < best[0]:
                best = (rank, path)
        if best is None:
            return None
        path = best[1]
        if path not in self._cache:
            self._cache[path] = GtopenChart(path)
        return self._cache[path]


def _cargo_env() -> dict[str, str]:
    env = dict(os.environ)
    cargo_bin = os.path.join(os.path.expanduser("~"), ".cargo", "bin")
    if os.path.isdir(cargo_bin) and cargo_bin not in env.get("PATH", ""):
        env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")
    return env


def exe_path() -> str:
    name = "solver_v2.exe" if os.name == "nt" else "solver_v2"
    return os.path.join(CRATE_DIR, "target", "release", name)


def build_exe() -> str:
    """Compile the Rust `solver_v2` release binary."""
    subprocess.run(
        ["cargo", "build", "--release"],
        cwd=CRATE_DIR,
        env=_cargo_env(),
        check=True,
    )
    path = exe_path()
    if not os.path.isfile(path):
        raise RuntimeError(f"build succeeded but binary not found at {path}")
    return path


def find_exe(auto_build: bool = False) -> str:
    p = exe_path()
    if os.path.isfile(p):
        return p
    if auto_build:
        return build_exe()
    raise FileNotFoundError(
        f"solver_v2 binary not found at {p}. Build it with: python -m preflop_hud.solver_v2 build"
    )


def _resolve_asset(path: str | None) -> str | None:
    if not path:
        return None
    for cand in (path, os.path.join(ROOT, path), os.path.join(DATA_DIR, path)):
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def _infer_buckets_for_bp(bp_path: str) -> str | None:
    import re
    name = os.path.basename(bp_path).lower()
    m = re.search(r"(\d+)bkt", name)
    cands: list[str] = []
    if m:
        n = int(m.group(1))
        cands.extend([f"buckets_{n}_v2.bkt", f"buckets_{n}_deep.bkt", f"buckets_{n}_hu.bkt", f"buckets_{n}.bkt"])
    if "desktop_deep" in name:
        cands.extend(["buckets_100.bkt", "buckets_200_deep.bkt", "buckets_200.bkt"])
    elif "lean" in name:
        cands.extend(["buckets_200.bkt", "buckets_200_deep.bkt"])
    cands.extend([
        "buckets_1600_v2.bkt",
        "buckets_1200_v2.bkt",
        "buckets_1000_v2.bkt",
        "buckets_800_v2.bkt",
        "buckets_600_v2.bkt",
        "buckets_400_v2.bkt",
        "buckets_300_v2.bkt",
        "buckets_200_v2.bkt",
        "buckets_200_deep.bkt",
        "buckets_200.bkt",
        "buckets_100.bkt",
    ])
    for fn in cands:
        p = os.path.join(DATA_DIR, fn)
        if os.path.isfile(p):
            return p
    return None


def find_best_blueprint(
    bp_path: str | None = None,
    buckets_file: str | None = None,
) -> tuple[str | None, str | None]:
    """Auto-discover the strongest trained `solver_v2` blueprint and matching buckets file.
    Explicit `bp_path` / `buckets_file` overrides are resolved first if present."""
    bkt_override = _resolve_asset(buckets_file)
    bp_override = _resolve_asset(bp_path)
    if bp_override:
        return bp_override, bkt_override or _infer_buckets_for_bp(bp_override)

    preferred = (
        ("bp_n6_s100_cash_5w_server_1600bkt.bp", "buckets_1600_v2.bkt"),
        ("bp_n6_s100_cash_5w_server_1200bkt.bp", "buckets_1200_v2.bkt"),
        ("bp_n6_s100_cash_5w_server_800bkt.bp", "buckets_800_v2.bkt"),
        ("bp_n6_s100_cash_server_max_800bkt.bp", "buckets_800_v2.bkt"),
        ("bp_n8_s100_cash_5w_server_400bkt.bp", "buckets_400_v2.bkt"),
        ("bp_n8_s100_cash_server_max_400bkt.bp", "buckets_400_v2.bkt"),
        ("bp_n6_s100_cash_local_max_300bkt.bp", "buckets_300_v2.bkt"),
        ("bp_n6_s100_cash_local_max_600bkt.bp", "buckets_600_v2.bkt"),
        ("bp_n6_s100_cash_r5c3_200bkt.bp", "buckets_200_deep.bkt"),
        ("bp_n8_s100_desktop_deep_200bkt.bp", "buckets_200_deep.bkt"),
        ("bp_n8_s100_desktop_deep.bp", "buckets_100.bkt"),
        ("bp_n8_s40_lean.bp", "buckets_200.bkt"),
    )
    for bp_name, bkt_name in preferred:
        bp = os.path.join(DATA_DIR, bp_name)
        if os.path.isfile(bp):
            bkt = bkt_override or _resolve_asset(bkt_name) or _infer_buckets_for_bp(bp)
            return bp, bkt

    if os.path.isdir(DATA_DIR):
        bps = [
            os.path.join(DATA_DIR, fn)
            for fn in os.listdir(DATA_DIR)
            if fn.endswith(".bp") and os.path.isfile(os.path.join(DATA_DIR, fn))
        ]
        if bps:
            bp = max(bps, key=os.path.getsize)
            return bp, bkt_override or _infer_buckets_for_bp(bp)
    return None, bkt_override


def read_blueprint_header(bp_path: str) -> dict[str, Any] | None:
    """Read compact JSON config & metadata directly from a `SV2BPR01` `.bp` header (<0.1 ms)."""
    try:
        size_bytes = os.path.getsize(bp_path)
        with open(bp_path, "rb") as f:
            if f.read(8) != b"SV2BPR01":
                return None
            raw_len = f.read(4)
            if len(raw_len) < 4:
                return None
            cfg_len = struct.unpack("<I", raw_len)[0]
            cfg = json.loads(f.read(cfg_len).decode("utf-8"))
            tail = f.read(24)
            iterations, n_pol, n_pre = struct.unpack("<QQQ", tail) if len(tail) == 24 else (0, 0, 0)
    except Exception:
        return None

    fn_l = os.path.basename(bp_path).lower()
    preset = str(cfg.get("preset") or "").lower()
    ante_bb = float(cfg.get("ante_bb") or 0.0)
    rake_pct = float(cfg.get("rake_pct") or 0.0)
    is_mtt = (ante_bb > 0.0) or ("mtt" in fn_l) or ("mtt" in preset)
    is_cash = (not is_mtt) or (rake_pct > 0.0) or ("cash" in fn_l) or ("cash" in preset) or ("hu200" in preset)
    mode = "mtt" if (is_mtt and not ("cash" in fn_l or "cash" in preset or rake_pct > 0.0)) else ("cash" if is_cash else "mtt")
    if "limp_station" in fn_l or "station" in fn_l:
        profile = "exploit"
        subprofile = "limp_station"
    elif "exploit" in fn_l or "soft_pool" in fn_l:
        profile = "exploit"
        subprofile = "soft_pool"
    else:
        profile = "gto"
        subprofile = "gto"
    return {
        "path": os.path.abspath(bp_path),
        "buckets_file": _infer_buckets_for_bp(bp_path),
        "mode": mode,
        "profile": profile,
        "subprofile": subprofile,
        "num_players": int(cfg.get("num_players") or 6),
        "stack_bb": float(cfg.get("stack_bb") or 100.0),
        "ante_bb": ante_bb,
        "rake_pct": rake_pct,
        "rake_cap_bb": float(cfg.get("rake_cap_bb") or 0.0),
        "limp_mode": str(cfg.get("limp_mode") or "none").lower(),
        "max_postflop_players": int(cfg.get("max_postflop_players") or 3),
        "buckets": int(cfg.get("flop_buckets") or _bkt_count_from_name(fn_l)),
        "preset": preset,
        "iterations": int(iterations),
        "file_size_gb": size_bytes / 1e9,
    }


class BlueprintRegistry:
    """Multi-format, multi-stack blueprint router with a 32 GB desktop-safe LRU daemon cache.

    Supports all 4 versions (`mode='cash'|'mtt'` x `profile='gto'|'exploit'`) across 2..8 players,
    10..300bb stacks, raked/r0 cash, limped/standard pots, and 5-way postflop blueprints.
    """

    def __init__(
        self,
        data_dir: str = DATA_DIR,
        turn_net_path: str | None = None,
        max_loaded_gb: float = 20.0,
    ):
        self.data_dir = data_dir
        self.turn_net_path = find_best_turn_net(turn_net_path)
        self.max_loaded_gb = float(max_loaded_gb)
        self._entries: list[dict[str, Any]] = []
        self._daemons: OrderedDict[str, tuple[SolverV2Server, float]] = OrderedDict()
        self._lock = threading.Lock()
        self.scan()

    def scan(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        if os.path.isdir(self.data_dir):
            for fn in sorted(os.listdir(self.data_dir)):
                if not fn.endswith(".bp") or "smoke" in fn.lower():
                    continue
                full = os.path.join(self.data_dir, fn)
                if not os.path.isfile(full):
                    continue
                meta = read_blueprint_header(full)
                if meta is not None:
                    entries.append(meta)
        with self._lock:
            self._entries = entries
        return entries

    @property
    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._entries)

    def select(
        self,
        mode: str = "cash",
        profile: str = "gto",
        num_players: int = 6,
        stack_bb: float = 100.0,
        rake_pct: float | None = None,
        has_limp: bool = False,
        multiway_players: int = 2,
    ) -> dict[str, Any] | None:
        """Select the strongest available `.bp` matching `(mode, profile, seats, stack, rake, limp, mw)`."""
        want_mode = "mtt" if str(mode).lower() in ("mtt", "tournament", "tourney") else "cash"
        p_low = str(profile).lower()
        if p_low in ("station", "limp_station", "fish"):
            want_prof, want_sub = "exploit", "limp_station"
        elif p_low in ("exploit", "soft_pool", "soft"):
            want_prof, want_sub = "exploit", "soft_pool"
        else:
            want_prof, want_sub = "gto", "gto"
        want_r0 = (rake_pct is not None and float(rake_pct) <= 1e-6) or want_mode == "mtt"

        with self._lock:
            cands = list(self._entries)
        if not cands:
            return None

        def _score(e: dict[str, Any]) -> tuple:
            e_sub = e.get("subprofile") or e["profile"]
            if e_sub == want_sub:
                prof_miss = 0
            elif e["profile"] == want_prof:
                prof_miss = 1
            else:
                prof_miss = 3 if want_prof == "gto" else 2
            mode_miss = 0 if e["mode"] == want_mode else 1
            # For Cash, prefer matching unraked (r0) vs raked (5%/3bb) regime
            e_is_r0 = e["rake_pct"] <= 1e-6
            rake_miss = 0 if (e_is_r0 == want_r0) else 1
            # Seat matching: exact match best; otherwise smallest seat count >= num_players (fold-prefix)
            en = e["num_players"]
            if en == num_players:
                seat_pen = (0, 0)
            elif en > num_players:
                seat_pen = (1, en - num_players)
            else:
                seat_pen = (2, num_players - en)
            # Limp match
            if has_limp:
                limp_pen = 0 if e["limp_mode"] == "all" else (1 if e["limp_mode"] == "sb" else 2)
            else:
                limp_pen = 0 if e["limp_mode"] != "all" else 1
            # Multiway depth coverage (e.g. prefer mp>=5 when 4-5 players see the flop)
            mw_pen = 0 if e["max_postflop_players"] >= multiway_players else (multiway_players - e["max_postflop_players"])
            # Stack proximity in log-space (bucketed cleanly around solved grid points)
            st_dist = abs(math.log(max(stack_bb, 5.0) / max(e["stack_bb"], 5.0)))
            st_bucket = round(st_dist, 2)
            return (
                prof_miss,
                mode_miss,
                seat_pen,
                limp_pen if want_prof == "exploit" or has_limp else 0,
                rake_miss,
                mw_pen,
                st_bucket,
                limp_pen,
                -e["buckets"],
                -e["iterations"],
            )

        best = min(cands, key=_score)
        # Never accidentally serve an exploit blueprint when pure GTO was explicitly requested
        if want_prof == "gto" and best["profile"] != "gto":
            gto_only = [e for e in cands if e["profile"] == "gto"]
            if gto_only:
                best = min(gto_only, key=_score)
        return best

    def get_server(
        self,
        mode: str = "cash",
        profile: str = "gto",
        num_players: int = 6,
        stack_bb: float = 100.0,
        rake_pct: float | None = None,
        has_limp: bool = False,
        multiway_players: int = 2,
    ) -> tuple[SolverV2Server, dict[str, Any] | None]:
        """Return a running `SolverV2Server` for the best matching blueprint, evicting LRU daemons
        whenever total resident RAM would exceed `max_loaded_gb` (safe for 32 GB desktops)."""
        meta = self.select(
            mode=mode,
            profile=profile,
            num_players=num_players,
            stack_bb=stack_bb,
            rake_pct=rake_pct,
            has_limp=has_limp,
            multiway_players=multiway_players,
        )
        key = meta["path"] if meta is not None else "__no_bp__"
        need_gb = float(meta["file_size_gb"]) * 1.15 if meta is not None else 0.1

        with self._lock:
            if key in self._daemons:
                self._daemons.move_to_end(key)
                srv, _ = self._daemons[key]
                return srv, meta

            # Evict least-recently-used daemons until new blueprint fits cleanly inside RAM cap
            def _loaded_gb() -> float:
                return sum(gb for _, gb in self._daemons.values())

            while self._daemons and (_loaded_gb() + need_gb > self.max_loaded_gb):
                _, (old_srv, _) = self._daemons.popitem(last=False)
                try:
                    old_srv.close()
                except Exception:
                    pass

            srv = SolverV2Server(
                blueprint_path=meta["path"] if meta is not None else None,
                buckets_file=meta["buckets_file"] if meta is not None else None,
                turn_net_path=self.turn_net_path,
            )
            srv.start()
            self._daemons[key] = (srv, need_gb)
            return srv, meta

    def close(self) -> None:
        with self._lock:
            while self._daemons:
                _, (srv, _) = self._daemons.popitem(last=False)
                try:
                    srv.close()
                except Exception:
                    pass

    def __enter__(self) -> "BlueprintRegistry":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def find_best_turn_net(turn_net_path: str | None = None) -> str | None:
    """Auto-discover the strongest trained `TurnValueNet` (`.tvn`, `SV2TVN02`) file.
    Skips temporary smoke-test files (`*smoke*`) during automatic discovery."""
    override = _resolve_asset(turn_net_path)
    if override:
        return override

    preferred = (
        "turn_valuenet_server_ultra.tvn",
        "turn_valuenet_server_max.tvn",
        "turn_valuenet_local_max.tvn",
        "turn_valuenet_local_v1.tvn",
        "turn_valuenet_v1.tvn",
    )
    for fn in preferred:
        p = os.path.join(DATA_DIR, fn)
        if os.path.isfile(p):
            return p

    if os.path.isdir(DATA_DIR):
        tvns = [
            os.path.join(DATA_DIR, fn)
            for fn in os.listdir(DATA_DIR)
            if fn.endswith(".tvn")
            and "smoke" not in fn.lower()
            and os.path.isfile(os.path.join(DATA_DIR, fn))
        ]
        if tvns:
            return max(tvns, key=os.path.getsize)
    return None


def _run_json(args: list[str], stdin_text: str | None = None, stream_stderr: bool = True) -> dict[str, Any]:
    cmd = [find_exe(), *args]
    proc = subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        stdout=subprocess.PIPE,
        stderr=None if stream_stderr else subprocess.PIPE,
        check=True,
    )
    out = proc.stdout.strip()
    if not out:
        return {}
    return json.loads(out.splitlines()[-1])


# ---------------------------------------------------------------- high-level operations
def estimate(
    preset: str = "lean",
    players: int | None = None,
    stack: float | None = None,
    buckets: int | None = None,
    limp: str | None = None,
    max_postflop: int | None = None,
    max_3bet_postflop: int | None = None,
    config: str | None = None,
) -> dict[str, Any]:
    args = ["estimate"]
    if config:
        args += ["--config", config]
    else:
        args += ["--preset", preset]
        if players is not None:
            args += ["--players", str(players)]
        if stack is not None:
            args += ["--stack", str(stack)]
    if buckets is not None:
        args += ["--buckets", str(buckets)]
    if limp is not None:
        args += ["--limp", limp]
    if max_postflop is not None:
        args += ["--max-postflop", str(max_postflop)]
    if max_3bet_postflop is not None:
        args += ["--max-3bet-postflop", str(max_3bet_postflop)]
    return _run_json(args, stream_stderr=False)


def build_buckets(
    out_path: str = DEFAULT_BUCKETS,
    buckets: int = 200,
    samples: int = 40_000,
    kmeans_iters: int = 25,
    threads: int | None = None,
    seed: int = 20261203,
) -> dict[str, Any]:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    args = [
        "build-buckets",
        "--buckets", str(buckets),
        "--samples", str(samples),
        "--kmeans-iters", str(kmeans_iters),
        "--seed", str(seed),
        "--out", out_path,
    ]
    if threads is not None:
        args += ["--threads", str(threads)]
    return _run_json(args)


def blueprint_name(players: int, stack: float, preset: str, limp: str = "sb", game: dict | None = None) -> str:
    g = modes.normalize(game)
    tag = modes.gtopen_tag(g)
    s_txt = f"{int(stack)}" if float(stack).is_integer() else f"{stack:g}".replace(".", "p")
    l_txt = f"_{limp}" if limp != "sb" else ""
    return f"bp_n{players}_s{s_txt}_{preset}{l_txt}{tag}"


def train_blueprint(
    out_bp: str | None = None,
    preset: str = "lean",
    players: int = 8,
    stack: float = 40.0,
    iters: int = 1_000_000,
    buckets_file: str | None = None,
    buckets: int | None = None,
    ante: float | None = None,
    rake_pct: float | None = None,
    rake_cap: float | None = None,
    limp: str | None = None,
    max_postflop: int | None = None,
    max_3bet_postflop: int | None = None,
    threads: int | None = None,
    batch: int | None = None,
    discount_every: int | None = None,
    prune_warmup: int | None = None,
    ckpt: str | None = None,
    ckpt_every: int | None = None,
    resume: str | None = None,
    snap_dir: str | None = None,
    snaps: int = 0,
    opp_profile: str | None = None,
    opp_mix: float | None = None,
    config: str | None = None,
    seed: int = 20261203,
    quiet: bool = False,
) -> dict[str, Any]:
    os.makedirs(DATA_DIR, exist_ok=True)
    if out_bp is None:
        out_bp = os.path.join(DATA_DIR, blueprint_name(players, stack, preset, limp or "sb") + ".bp")
    os.makedirs(os.path.dirname(os.path.abspath(out_bp)), exist_ok=True)

    args = ["train", "--iters", str(iters), "--seed", str(seed), "--out", out_bp]
    if config:
        args += ["--config", config]
    else:
        args += ["--preset", preset, "--players", str(players), "--stack", str(stack)]
    if buckets_file:
        args += ["--buckets-file", buckets_file]
    if buckets is not None:
        args += ["--buckets", str(buckets)]
    if ante is not None:
        args += ["--ante", str(ante)]
    if rake_pct is not None:
        args += ["--rake-pct", str(rake_pct)]
    if rake_cap is not None:
        args += ["--rake-cap", str(rake_cap)]
    if limp is not None:
        args += ["--limp", limp]
    if max_postflop is not None:
        args += ["--max-postflop", str(max_postflop)]
    if max_3bet_postflop is not None:
        args += ["--max-3bet-postflop", str(max_3bet_postflop)]
    if threads is not None:
        args += ["--threads", str(threads)]
    if batch is not None:
        args += ["--batch", str(batch)]
    if discount_every is not None:
        args += ["--discount-every", str(discount_every)]
    if prune_warmup is not None:
        args += ["--prune-warmup", str(prune_warmup)]
    if ckpt:
        args += ["--ckpt", ckpt]
    if ckpt_every is not None:
        args += ["--ckpt-every", str(ckpt_every)]
    if resume:
        args += ["--resume", resume]
    if snap_dir and snaps > 0:
        args += ["--snap-dir", snap_dir, "--snaps", str(snaps)]
    if opp_profile:
        args += ["--opp-profile", opp_profile]
    if opp_mix is not None:
        args += ["--opp-mix", str(opp_mix)]
    if quiet:
        args.append("--quiet")
    if os.name == "nt":
        # Keep the PC from idle-sleeping during multi-hour local training runs.
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass
    try:
        res = _run_json(args, stream_stderr=not quiet)
    finally:
        if os.name == "nt":
            try:
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass
    res["blueprint"] = out_bp
    return res


def export_preflop_npz(
    bp_path: str,
    out_npz: str | None = None,
    buckets_file: str | None = None,
    buckets: int | None = None,
    min_prob: float = 1e-5,
    opp_profile: str = "gto",
    opp_mix: float | None = None,
) -> str:
    """Export a trained v2 blueprint's preflop tree into the exact `.npz` chart format
    loaded by `preflop_hud.gtopen.GtopenChart` (both `lines` and standard HU `spots`)."""
    args = ["export-preflop", "--blueprint", bp_path, "--min-prob", str(min_prob)]
    if buckets_file:
        args += ["--buckets-file", buckets_file]
    if buckets is not None:
        args += ["--buckets", str(buckets)]
    if opp_profile and opp_profile.lower() != "gto":
        args += ["--opp-profile", opp_profile]
        if opp_mix is not None:
            args += ["--opp-mix", str(opp_mix)]
    raw = _run_json(args, stream_stderr=False)

    cfg = raw["config"]
    n = int(cfg["num_players"])
    stack = int(round(float(cfg["stack_bb"])))
    dead = round(float(cfg["ante_bb"]) * n, 3)
    limp = cfg.get("limp_mode", "sb") != "none"
    lines_map: dict[str, Any] = raw["lines"]
    names = POSITION_NAMES[n]
    sb_name = "BTN" if n == 2 else "SB"

    arrays: dict[str, np.ndarray] = {}
    spots_meta: dict[str, Any] = {}

    # 1. Map standard HU spot keys (`RFI:*`, `VS_OPEN:*:*`, `VS_3BET:*:*`, `BB_VS_LIMP`, `SB_VS_ISO`)
    def save_spot(hud_key: str, line_key: str):
        rec = lines_map.get(line_key)
        if rec is None:
            return
        safe = hud_key.replace(":", "__")
        strat = np.asarray(rec["strategy"], dtype=np.float32)
        reach = np.asarray(rec["reach"], dtype=np.float32)
        arrays[f"{safe}__strategy"] = strat
        arrays[f"{safe}__reach"] = reach
        spots_meta[hud_key] = {
            "actions": rec["actions"],
            "low_reach": bool(rec.get("prob", 1.0) < 1e-4),
        }

    for i, o in enumerate(names[:-1]):
        save_spot(f"RFI:{o}", f"L:>{o}")
        for d in names[i + 1:]:
            save_spot(f"VS_OPEN:{d}:{o}", f"L:{o}.r>{d}")
            save_spot(f"VS_3BET:{o}:{d}", f"L:{o}.r/{d}.r>{o}")
            save_spot(f"VS_JAM:{d}:{o}", f"L:{o}.j>{d}")
    save_spot("BB_VS_LIMP", f"L:{sb_name}.c>BB")
    save_spot("SB_VS_ISO", f"L:{sb_name}.c/BB.r>{sb_name}")

    # 2. Pack all lines (including 3-way multiway calls, squeezes, overcalls) into lines__* arrays
    keys_sorted = sorted(lines_map.keys())
    idx_keys, idx_actions, idx_row, idx_prob, idx_rare, idx_facing = [], [], [], [], [], []
    strat_rows, reach_rows = [], []
    row_cursor = 0
    for k in keys_sorted:
        rec = lines_map[k]
        s = np.clip(np.asarray(rec["strategy"], dtype=np.float32), 0.0, 1.0)
        r = np.clip(np.asarray(rec["reach"], dtype=np.float32), 0.0, 1.0)
        idx_keys.append(k)
        idx_actions.append(rec["actions"])
        idx_row.append(row_cursor)
        idx_prob.append(float(rec.get("prob", 0.0)))
        idx_rare.append(float(rec.get("rare", 0.0)))
        idx_facing.append(float(rec.get("facing", 0.0)))
        strat_rows.append(np.round(s * 255.0).astype(np.uint8))
        reach_rows.append(np.round(r * 255.0).astype(np.uint8))
        row_cursor += len(rec["actions"])

    if strat_rows:
        arrays["lines__strategy"] = np.concatenate(strat_rows, axis=0)
        arrays["lines__reach"] = np.stack(reach_rows, axis=0)
        idx_obj = {
            "keys": idx_keys,
            "actions": idx_actions,
            "row": idx_row,
            "prob": idx_prob,
            "rare": idx_rare,
            "facing": idx_facing,
        }
        arrays["lines__index"] = np.frombuffer(json.dumps(idx_obj).encode(), dtype=np.uint8)

    rake_raw = float(cfg.get("rake_pct") or 0.0)
    rake_pct = rake_raw * 100.0 if 0.0 < rake_raw < 1.0 else rake_raw
    rake_cap = float(cfg.get("rake_cap_bb") or 0.0)
    preset_s = str(cfg.get("preset", "lean"))
    is_cash_bp = (rake_pct > 0.0) or ("cash" in preset_s.lower()) or ("hu200" in preset_s.lower())
    tag = (
        modes.gtopen_tag({"mode": "cash", "rake_pct": rake_pct, "rake_cap": rake_cap})
        if is_cash_bp
        else ""
    )

    prof_s = "exploit" if (
        (opp_profile and opp_profile.lower() != "gto")
        or "exploit" in os.path.basename(bp_path).lower()
    ) else "gto"
    meta = {
        "export_version": EXPORT_VERSION,
        "engine": "solver_v2",
        "preset": preset_s,
        "profile": prof_s,
        "n": n,
        "stack": stack,
        "dead": dead,
        "limp": limp,
        "tag": tag,
        "iterations": int(raw.get("iterations", 0)),
        "gap_total": 0.0,
        "params": DEFAULT_PARAMS,
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "spots": spots_meta,
        "skipped": {},
        "lines": {"count": len(keys_sorted), "min_prob": min_prob},
    }
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)

    if out_npz is None:
        os.makedirs(DATA_DIR, exist_ok=True)
        d_str = f"{dead:.2f}".replace(".", "p")
        bkt_tag = ""
        b_cnt = _bkt_count_from_name(os.path.basename(bp_path))
        if b_cnt and f"{b_cnt}bkt" in os.path.basename(bp_path).lower():
            bkt_tag = f"_{b_cnt}bkt"
        prof_tag = "_exploit" if prof_s == "exploit" else ""
        out_npz = os.path.join(DATA_DIR, f"v2_n{n}_s{stack}_d{d_str}_{preset_s}{bkt_tag}{prof_tag}{tag}.npz")
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    tmp = out_npz + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out_npz)
    return out_npz


def run_match(
    bp_path: str,
    buckets_file: str | None = None,
    buckets: int | None = None,
    deals: int = 5000,
    agents: str | None = None,
    threads: int | None = None,
    seed: int = 20261203,
) -> dict[str, Any]:
    args = ["match", "--blueprint", bp_path, "--deals", str(deals), "--seed", str(seed)]
    if buckets_file:
        args += ["--buckets-file", buckets_file]
    if buckets is not None:
        args += ["--buckets", str(buckets)]
    if agents:
        args += ["--agents", agents]
    if threads is not None:
        args += ["--threads", str(threads)]
    return _run_json(args, stream_stderr=False)


# ---------------------------------------------------------------- live persistent server
class SolverV2Server:
    """Persistent subprocess daemon holding an `InferenceBlueprint` (and optional `TurnValueNet`)
    resident in RAM and answering real-time depth-limited subgame search requests."""

    def __init__(
        self,
        blueprint_path: str | None = None,
        buckets_file: str | None = None,
        buckets: int | None = None,
        turn_net_path: str | None = None,
    ):
        self.blueprint_path = blueprint_path
        self.buckets_file = buckets_file
        self.buckets = buckets
        self.turn_net_path = turn_net_path
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._stdin_lock = threading.Lock()
        self._req_seq = 0
        self._active_req_id = 0

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return {
                    "ready": True,
                    "has_blueprint": self.blueprint_path is not None,
                    "has_turn_net": self.turn_net_path is not None,
                }
            cmd = [find_exe(), "serve"]
            if self.blueprint_path:
                cmd += ["--blueprint", self.blueprint_path]
            if self.buckets_file:
                cmd += ["--buckets-file", self.buckets_file]
            if self.buckets is not None:
                cmd += ["--buckets", str(self.buckets)]
            if self.turn_net_path:
                cmd += ["--turn-net", self.turn_net_path]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            assert self._proc.stdout is not None
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"solver_v2 serve exited immediately: {err}")
            return json.loads(line)

    def __enter__(self) -> "SolverV2Server":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._proc is None:
                return
            proc = self._proc
            self._proc = None
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write('{"cmd":"quit"}\n')
                    proc.stdin.flush()
                    proc.wait(timeout=3.0)
            except Exception:
                proc.kill()
                proc.wait(timeout=2.0)
            finally:
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass

    def cancel(self, req_id: int | None = None) -> bool:
        """Cooperatively interrupt an in-flight `search` (<30 ms) without desynchronizing stdout."""
        with self._stdin_lock:
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                return False
            cid = self._active_req_id if req_id is None else int(req_id)
            if cid <= 0:
                return False
            try:
                proc.stdin.write(json.dumps({"cmd": "cancel", "req_id": cid}) + "\n")
                proc.stdin.flush()
                return True
            except OSError:
                return False

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        with self._lock:
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            send_payload = dict(payload)
            is_search = send_payload.get("cmd") == "search"
            with self._stdin_lock:
                if is_search:
                    self._req_seq += 1
                    req_id = self._req_seq
                    send_payload["req_id"] = req_id
                    self._active_req_id = req_id
                self._proc.stdin.write(json.dumps(send_payload) + "\n")
                self._proc.stdin.flush()
            try:
                line = self._proc.stdout.readline()
            finally:
                if is_search:
                    with self._stdin_lock:
                        self._active_req_id = 0
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"solver_v2 serve closed unexpectedly: {err}")
            resp = json.loads(line)
            if "error" in resp:
                raise RuntimeError(resp["error"])
            return resp

    def search(self, req: dict[str, Any]) -> dict[str, Any]:
        payload = dict(req)
        payload["cmd"] = "search"
        return self.request(payload)


# ---------------------------------------------------------------- HUD / hand adapter
def build_search_request(
    hand: dict[str, Any],
    ranges: dict[str, Any],
    game: dict[str, Any] | None = None,
    carry: dict[str, Any] | None = None,
    time_budget_ms: int = 5000,
    k_continuations: int = 4,
    menu: dict[str, Any] | None = None,
    street: str | None = None,
    carry_only: bool = False,
    pinned_start: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Translate a tracked `preflop_hud` hand + ranges into a `solver_v2` SearchRequest (2-8 players).
    Pass `street` explicitly to solve an earlier completed street (e.g. flop) for range carry-over."""
    street = street or hand.get("street")
    if street not in ("flop", "turn", "river"):
        return None, f"not on a postflop street ({street})"
    si = ("flop", "turn", "river").index(street)
    board = hand.get("board") or []
    if len(board) < 3 + si:
        return None, f"waiting for {street} board cards"

    seats = action_order(hand, players_at(hand, street))
    if not (2 <= len(seats) <= 8):
        return None, f"{len(seats)}-way pot outside solver_v2 search range (2..8 players)"
    if 0 not in seats:
        return None, "hero not in hand"

    st = pinned_start if pinned_start is not None else ((hand.get("start") or {}).get(street) or {})
    pot = st.get("pot")
    stk = st.get("stacks") or {}
    stacks = [stk.get(s, stk.get(str(s))) for s in seats]
    if not pot or any(x is None for x in stacks):
        return None, f"missing {street} starting pot or stacks"

    pos = {s: hand["positions"][str(s)] for s in seats}
    hero = hand.get("hero") or ""
    rng_strs = []
    for s in seats:
        if carry is None:
            w = np.asarray(ranges["weights"][pos[s]], float).copy()
            if s == 0 and len(hero) == 4:
                from .cards import HAND_INDEX
                cls = hole_cards_to_class(hero[0], hero[2], hero[1] == hero[3])
                k = HAND_INDEX.get(cls)
                if k is not None and w[k] < HERO_FLOOR:
                    w[k] = HERO_FLOOR
            rng_strs.append(range_string(w))
        else:
            raw_hands = (carry.get("hands") or {}).get(s)
            if raw_hands is None:
                raw_hands = (carry.get("hands") or {}).get(str(s))
            if not raw_hands:
                return None, f"missing carried range for seat {s} on {street}"
            hands = dict(raw_hands)
            if s == 0 and len(hero) == 4:
                want = {card_index(hero[0:2]), card_index(hero[2:4])}
                top = max(hands.values(), default=1.0) or 1.0
                c = next((c for c in hands if {card_index(c[0:2]), card_index(c[2:4])} == want), hero)
                if hands.get(c, 0.0) < HERO_FLOOR * top:
                    hands[c] = HERO_FLOOR * top
            rng_strs.append(_combo_string(hands))

    # Build preflop_key (`F:UTG.r/HJ.c/BB.c`) so search finds matching blueprint continuation subtree.
    pf_steps = []
    last_pf_agg = None
    for a in hand.get("actions") or []:
        if a.get("street") != "preflop":
            continue
        act = a.get("action")
        if act == "call":
            pf_steps.append(f"{a['pos']}.c")
        elif act == "raise":
            pf_steps.append(f"{a['pos']}.r")
            last_pf_agg = a.get("pos")
        elif act == "allin":
            pf_steps.append(f"{a['pos']}.j")
            last_pf_agg = a.get("pos")
    preflop_key = "F:" + "/".join(pf_steps) if pf_steps else None

    obs = []
    for a in hand.get("actions") or []:
        if a.get("street") != street:
            continue
        obs.append({"kind": a["action"], "to_bb": float(a.get("to") or 0.0)})

    g = modes.normalize(game)
    is_cash = g["mode"] == "cash"
    req: dict[str, Any] = {
        "board": "".join(board[:3 + si]),
        "starting_pot_bb": float(pot),
        "stacks_bb": [float(x) for x in stacks],
        "ranges": rng_strs,
        "actions": obs,
        "rake_pct": (float(g["rake_pct"]) / 100.0) if is_cash else 0.0,
        "rake_cap_bb": float(g["rake_cap"]) if is_cash else 0.0,
        "time_budget_ms": int(time_budget_ms),
        "k_continuations": int(k_continuations),
        "hero_player": seats.index(0),
        "hero_combo": hero if len(hero) == 4 else None,
    }
    if preflop_key:
        req["preflop_key"] = preflop_key
    if len(seats) == 2 and street == "flop" and pf_steps:
        req["allow_oop_donk"] = (last_pf_agg is not None and last_pf_agg == pos[seats[0]])
    if carry_only:
        req["carry_only"] = True
    if menu is not None:
        req["menu"] = menu
    return req, None


def extract_carry(
    res: dict[str, Any],
    seats: list[int],
    notes: list[str] | None = None,
) -> dict[str, Any] | None:
    """Convert `solver_v2`'s `carry_ranges` into the `postflop` carry dict
    `{"hands": {seat: {combo: weight}}, "notes": [...]}` for the next street."""
    raw = res.get("carry_ranges")
    if not raw or len(raw) != len(seats):
        return None
    hands: dict[int, dict[str, float]] = {}
    for seat, entries in zip(seats, raw):
        d: dict[str, float] = {}
        for e in entries:
            if isinstance(e, dict):
                combo, w = str(e["combo"]), float(e.get("weight", 0.0))
            else:
                combo, w = str(e[0]), float(e[1])
            if w > 0.0:
                d[combo] = w
        hands[seat] = d
    return {"hands": hands, "notes": list(notes or [])}


def _hud_action_label(a: dict[str, Any], pot_bb: float | None = None) -> str:
    kind = str(a.get("kind") or "").lower()
    to_bb = round(float(a.get("to_bb") or 0.0), 2)
    raw_lbl = str(a.get("label") or "")
    if kind in ("check", "fold"):
        return kind.title()
    if kind == "call":
        return f"Call {to_bb:g}"
    if kind == "allin" or raw_lbl.lower().startswith("all"):
        return f"All-in {to_bb:g}"
    if kind == "bet":
        toks = raw_lbl.split()
        pct = next((t for t in toks if t.endswith("%")), None)
        if pct is None and pot_bb and pot_bb > 0:
            pct = f"{to_bb / pot_bb * 100:.0f}%"
        return f"Bet {to_bb:g} ({pct})" if pct else f"Bet {to_bb:g}"
    return f"Raise to {to_bb:g}"


def format_hud_advice(
    res: dict[str, Any],
    hand: dict[str, Any],
    equity: float | None = None,
) -> dict[str, Any] | None:
    """Convert a `SolverV2Server.search` response into `postflop.hero_advice`'s exact HUD shape."""
    acts = res.get("actions") or []
    hero_freqs = res.get("hero_freqs")
    if not acts or not hero_freqs or len(hero_freqs) != len(acts):
        return None
    hero = hand.get("hero") or ""
    street = hand.get("street")
    pot_bb = ((hand.get("start") or {}).get(street) or {}).get("pot") if street else None
    hero_evs = res.get("hero_evs_bb")
    has_evs = bool(hero_evs and len(hero_evs) == len(acts))
    best_ev = max(hero_evs) if has_evs else None

    rows = []
    for i, a in enumerate(acts):
        ev = float(hero_evs[i]) if has_evs else None
        rows.append({
            "label": _hud_action_label(a, pot_bb=pot_bb),
            "kind": str(a.get("kind") or ""),
            "freq": round(float(hero_freqs[i]), 3),
            "ev": None if ev is None else round(ev, 2),
            "ev_loss": None if (ev is None or best_ev is None) else round(best_ev - ev, 2),
            "range_freq": round(float(a.get("freq") or 0.0), 3),
        })

    weight = 1.0
    if len(hero) == 4:
        want = {card_index(hero[0:2]), card_index(hero[2:4])}
        for h in res.get("hands") or []:
            c = h.get("combo") or ""
            if len(c) == 4 and {card_index(c[0:2]), card_index(c[2:4])} == want:
                weight = float(h.get("weight", 1.0))
                break

    exp_ev = None
    if has_evs:
        exp_ev = round(sum(float(f) * float(e) for f, e in zip(hero_freqs, hero_evs)), 2)

    return {
        "hand": hero,
        "actions": rows,
        "equity": None if equity is None else round(float(equity), 3),
        "ev": exp_ev,
        "weight": weight,
    }


def advise_multiway_v2(
    server: SolverV2Server,
    hand: dict[str, Any],
    ranges: dict[str, Any],
    game: dict[str, Any] | None = None,
    carry: dict[str, Any] | None = None,
    time_budget_ms: int = 5000,
    menu: dict[str, Any] | None = None,
    street: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Run real-time depth-limited k-continuation search for a tracked hand (2-8 players)
    and format the result cleanly for HUD/bot consumption."""
    req, why = build_search_request(
        hand, ranges, game, carry, time_budget_ms=time_budget_ms, menu=menu, street=street
    )
    if req is None:
        return None, why
    res = server.search(req)
    hero_freqs = res.get("hero_freqs")
    hero_evs = res.get("hero_evs_bb")
    acts = res.get("actions") or []
    best_ev = max(hero_evs) if hero_evs else None
    formatted_actions = []
    for i, a in enumerate(acts):
        ev = hero_evs[i] if hero_evs and i < len(hero_evs) else None
        formatted_actions.append({
            "label": a["label"],
            "kind": a["kind"],
            "to_bb": a["to_bb"],
            "range_freq": a["freq"],
            "freq": hero_freqs[i] if hero_freqs and i < len(hero_freqs) else None,
            "ev_bb": ev,
            "ev_loss_bb": round(best_ev - ev, 3) if (best_ev is not None and ev is not None) else None,
        })
    return {
        "engine": "solver_v2",
        "iterations": res.get("iterations"),
        "elapsed_ms": res.get("elapsed_ms"),
        "nodes": res.get("nodes"),
        "leaves": res.get("leaves"),
        "player": res.get("player"),
        "street_ended": bool(res.get("street_ended", False)),
        "exploit_pct": res.get("exploit_pct"),
        "actions": formatted_actions,
        "hands": res.get("hands") or [],
        "carry_ranges": res.get("carry_ranges") or [],
    }, None


def write_server_config(
    out_path: str,
    preset: str = "rich",
    players: int = 8,
    stack: float = 60.0,
    buckets: int = 200,
    max_postflop: int = 3,
) -> str:
    """Write a complete JSON config file (ready to edit & run on a high-RAM cloud server)."""
    info = estimate(
        preset=preset,
        players=players,
        stack=stack,
        buckets=buckets,
        max_postflop=max_postflop,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(info["config"], f, indent=2)
    return out_path


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m preflop_hud.solver_v2", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build", help="Compile the Rust solver_v2 release binary")

    PRESETS = (
        "lean", "medium", "desktop_deep", "rich", "3max", "server",
        "6max_cash", "8max_cash", "6max_cash_local_max",
        "6max_cash_server_max", "8max_cash_server_max",
        "hu200_multi", "hu200_server_max", "hu_mtt_server",
        "6max_cash_5w_server", "6max_cash_clean_5w", "6max_cash_limp_5w",
        "8max_cash_5w_server", "8max_cash_deep_5w", "8max_cash_limp_5w",
        "8max_mtt_5w_server", "8max_mtt_limp_5w",
        "4max_mtt_server", "3max_mtt_server",
    )
    p_est = sub.add_parser("estimate", help="Dry-run betting tree size and RAM budget")
    p_est.add_argument("--preset", default="lean", choices=PRESETS)
    p_est.add_argument("--players", type=int, default=8)
    p_est.add_argument("--stack", type=float, default=40.0)
    p_est.add_argument("--buckets", type=int)
    p_est.add_argument("--limp", choices=("none", "sb", "all"))
    p_est.add_argument("--max-postflop", type=int)
    p_est.add_argument("--max-3bet-postflop", type=int)
    p_est.add_argument("--config")

    p_bkt = sub.add_parser("build-buckets", help="Build potential-aware k-means card abstraction")
    p_bkt.add_argument("--buckets", type=int, default=200)
    p_bkt.add_argument("--samples", type=int, default=40_000)
    p_bkt.add_argument("--kmeans-iters", type=int, default=25)
    p_bkt.add_argument("--threads", type=int)
    p_bkt.add_argument("--out", default=DEFAULT_BUCKETS)

    p_tr = sub.add_parser("train", help="Train blueprint via parallel Linear MCCFR")
    p_tr.add_argument("--preset", default="lean", choices=PRESETS)
    p_tr.add_argument("--players", type=int, default=8)
    p_tr.add_argument("--stack", type=float, default=40.0)
    p_tr.add_argument("--iters", type=int, default=1_000_000)
    p_tr.add_argument("--buckets-file")
    p_tr.add_argument("--buckets", type=int)
    p_tr.add_argument("--ante", type=float)
    p_tr.add_argument("--rake-pct", type=float)
    p_tr.add_argument("--rake-cap", type=float)
    p_tr.add_argument("--limp", choices=("none", "sb", "all"))
    p_tr.add_argument("--max-postflop", type=int)
    p_tr.add_argument("--max-3bet-postflop", type=int)
    p_tr.add_argument("--threads", type=int)
    p_tr.add_argument("--batch", type=int)
    p_tr.add_argument("--discount-every", type=int)
    p_tr.add_argument("--prune-warmup", type=int)
    p_tr.add_argument("--ckpt")
    p_tr.add_argument("--ckpt-every", type=int)
    p_tr.add_argument("--resume")
    p_tr.add_argument("--snap-dir")
    p_tr.add_argument("--snaps", type=int, default=0)
    p_tr.add_argument("--opp-profile", choices=("gto", "soft_pool", "limp_station"))
    p_tr.add_argument("--opp-mix", type=float)
    p_tr.add_argument("--config")
    p_tr.add_argument("--out")

    p_exp = sub.add_parser("export-charts", help="Export blueprint preflop charts to HUD .npz format")
    p_exp.add_argument("--blueprint", required=True)
    p_exp.add_argument("--buckets-file")
    p_exp.add_argument("--buckets", type=int)
    p_exp.add_argument("--min-prob", type=float, default=1e-5)
    p_exp.add_argument("--opp-profile", choices=("gto", "soft_pool", "limp_station"), default="gto")
    p_exp.add_argument("--opp-mix", type=float)
    p_exp.add_argument("--out")

    p_mat = sub.add_parser("match", help="Run duplicate-deal multi-way bb/100 match arena")
    p_mat.add_argument("--blueprint", required=True)
    p_mat.add_argument("--buckets-file")
    p_mat.add_argument("--buckets", type=int)
    p_mat.add_argument("--deals", type=int, default=5000)
    p_mat.add_argument("--agents")
    p_mat.add_argument("--threads", type=int)

    p_cfg = sub.add_parser("write-config", help="Write editable JSON config for desktop or server runs")
    p_cfg.add_argument("--preset", default="rich", choices=PRESETS)
    p_cfg.add_argument("--players", type=int, default=8)
    p_cfg.add_argument("--stack", type=float, default=60.0)
    p_cfg.add_argument("--buckets", type=int, default=200)
    p_cfg.add_argument("--max-postflop", type=int, default=3)
    p_cfg.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(build_exe())
    elif a.cmd == "estimate":
        r = estimate(a.preset, a.players, a.stack, a.buckets, a.limp, a.max_postflop, a.max_3bet_postflop, a.config)
        print(json.dumps({k: v for k, v in r.items() if k != "config"}, indent=2))
    elif a.cmd == "build-buckets":
        print(json.dumps(build_buckets(a.out, a.buckets, a.samples, a.kmeans_iters, a.threads), indent=2))
    elif a.cmd == "train":
        r = train_blueprint(
            out_bp=a.out, preset=a.preset, players=a.players, stack=a.stack, iters=a.iters,
            buckets_file=a.buckets_file, buckets=a.buckets, ante=a.ante, rake_pct=a.rake_pct,
            rake_cap=a.rake_cap, limp=a.limp, max_postflop=a.max_postflop,
            max_3bet_postflop=a.max_3bet_postflop, threads=a.threads, batch=a.batch,
            discount_every=a.discount_every, prune_warmup=a.prune_warmup, ckpt=a.ckpt,
            ckpt_every=a.ckpt_every, resume=a.resume, snap_dir=a.snap_dir, snaps=a.snaps,
            opp_profile=a.opp_profile, opp_mix=a.opp_mix, config=a.config,
        )
        print(json.dumps(r, indent=2))
    elif a.cmd == "export-charts":
        print(export_preflop_npz(a.blueprint, a.out, a.buckets_file, a.buckets, a.min_prob, a.opp_profile, a.opp_mix))
    elif a.cmd == "match":
        print(json.dumps(run_match(a.blueprint, a.buckets_file, a.buckets, a.deals, a.agents, a.threads), indent=2))
    elif a.cmd == "write-config":
        print(write_server_config(a.out, a.preset, a.players, a.stack, a.buckets, a.max_postflop))


if __name__ == "__main__":
    main()
