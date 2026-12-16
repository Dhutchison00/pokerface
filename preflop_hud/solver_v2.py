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
_REPO_DATA_DIR = os.path.join(ROOT, "data", "solver_v2")
_V2_ASSET_EXTS = (".bp", ".npz", ".bkt", ".tvn")
_SKIP_SUBDIR_TOKENS = ("tmp", "shard", "smoke", "__pycache__")
_UNSET = object()


def _clean_dir_entry(entry: str) -> str:
    """Clean a user-supplied directory path (strips whitespace/quotes, expands ~ and env vars,
    and resolves relative paths against the repository root when not present relative to CWD)."""
    s = str(entry).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    if not s:
        return ""
    s = os.path.expandvars(os.path.expanduser(s))
    if not os.path.isabs(s):
        if os.path.isdir(s):
            s = os.path.abspath(s)
        else:
            s = os.path.abspath(os.path.join(ROOT, s))
    return s


def _normalize_dirs(
    dirs: str | list[str] | tuple[str, ...] | None,
    default: str | list[str] = _REPO_DATA_DIR,
) -> list[str]:
    """Normalize a single directory path or sequence of paths into a deduplicated priority list."""
    raw: list[str] = []
    if dirs is None:
        raw = list(default) if isinstance(default, (list, tuple)) else [default]
    elif isinstance(dirs, (list, tuple)):
        raw = [c for d in dirs if d for c in [_clean_dir_entry(str(d))] if c]
    else:
        s = str(dirs).strip()
        parts = [p for p in s.split(os.pathsep)] if os.pathsep in s else [s]
        raw = [c for p in parts for c in [_clean_dir_entry(p)] if c]
    if not raw:
        raw = list(default) if isinstance(default, (list, tuple)) else [default]
    out: list[str] = []
    seen: set[str] = set()
    for d in raw:
        norm = os.path.normcase(os.path.abspath(d))
        if norm not in seen:
            seen.add(norm)
            out.append(d)
    return out


def _dir_has_v2_assets(path: str) -> bool:
    """Fast check for whether `path` directly contains at least one solver_v2 asset file."""
    try:
        with os.scandir(path) as it:
            for ent in it:
                if not ent.is_file():
                    continue
                nl = ent.name.lower()
                if nl.endswith(".tmp.npz"):
                    continue
                if nl.endswith((".bp", ".tvn")) and "smoke" in nl:
                    continue
                if nl.endswith(_V2_ASSET_EXTS):
                    return True
    except OSError:
        return False
    return False


def _expand_search_dirs(dirs: list[str] | tuple[str, ...]) -> list[str]:
    """Expand configured root directories to also include immediate extracted zip subfolders
    (e.g. `D:\\PokerData\\solver_v2_ultra_mtt\\` and `D:\\PokerData\\solver_v2_ultra_cash\\`)
    or a nested `data/solver_v2` layout, while keeping each configured root highest priority."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(p: str) -> None:
        norm = os.path.normcase(os.path.abspath(p))
        if norm not in seen:
            seen.add(norm)
            out.append(p)

    for d in dirs:
        _add(d)
        if not os.path.isdir(d):
            continue
        try:
            children = sorted(
                (ent for ent in os.scandir(d) if ent.is_dir(follow_symlinks=False)),
                key=lambda e: e.name.lower(),
            )
        except OSError:
            continue
        for ent in children:
            nl = ent.name.lower()
            if nl.startswith(".") or any(tok in nl for tok in _SKIP_SUBDIR_TOKENS):
                continue
            if _dir_has_v2_assets(ent.path):
                _add(ent.path)
            if nl == "data":
                nested = os.path.join(ent.path, "solver_v2")
                if os.path.isdir(nested) and _dir_has_v2_assets(nested):
                    _add(nested)
    return out


def _config_data_dirs(config_path: str | None = None) -> list[str]:
    """Resolve default `solver_v2` data directories in priority order:
      1. `SOLVER_V2_DATA_DIR` / `HUD_DATA_DIR` environment variable (if set),
      2. `"solver_v2_data_dir"` (or `"data_dir"`) from `config.json` (if present),
      3. Repo-local `data/solver_v2` fallback.
    Ensures CLI, eval scripts, and direct `BlueprintRegistry()`/`find_best_turn_net()` calls
    automatically use the configured external Ultra library (e.g. `A:\\Poker\\data\\solver_v2`)."""
    dirs: list[str] = []
    env_d = os.environ.get("SOLVER_V2_DATA_DIR") or os.environ.get("HUD_DATA_DIR")
    if env_d:
        dirs.extend(p.strip() for p in env_d.split(os.pathsep) if p.strip())
    else:
        cfg_file = config_path or os.path.join(ROOT, "config.json")
        try:
            with open(cfg_file, encoding="utf-8") as f:
                cfg = json.load(f)
            cfg_d = cfg.get("solver_v2_data_dir") if "solver_v2_data_dir" in cfg else cfg.get("data_dir")
            if isinstance(cfg_d, (list, tuple)):
                dirs.extend(str(x).strip() for x in cfg_d if str(x).strip())
            elif isinstance(cfg_d, str) and cfg_d.strip():
                dirs.append(cfg_d.strip())
        except (OSError, ValueError):
            pass
    dirs.append(_REPO_DATA_DIR)
    return _normalize_dirs(dirs, default=_REPO_DATA_DIR)


DATA_DIRS = _config_data_dirs()
DATA_DIR = DATA_DIRS[0]
DEFAULT_BUCKETS = os.path.join(DATA_DIR, "buckets_200_deep.bkt")
MIN_CHART_ITERS = 200_000_000   # skip under-trained test exports (e.g. 20M lean) for live preflop charts


def set_data_dirs(dirs: str | list[str] | tuple[str, ...] | None = None) -> list[str]:
    """Update the active module-level `solver_v2` data directories at runtime (e.g. after saving config.json)."""
    global DATA_DIRS, DATA_DIR, DEFAULT_BUCKETS
    resolved = _config_data_dirs() if dirs is None else _normalize_dirs(dirs, default=_REPO_DATA_DIR)
    DATA_DIRS = resolved
    DATA_DIR = DATA_DIRS[0]
    DEFAULT_BUCKETS = os.path.join(DATA_DIR, "buckets_200_deep.bkt")
    return list(DATA_DIRS)


def _active_data_dirs() -> list[str]:
    """Return active search directories, preserving unit-test monkeypatching of `DATA_DIR`."""
    if os.path.normcase(os.path.abspath(DATA_DIR)) != os.path.normcase(os.path.abspath(DATA_DIRS[0])):
        return _normalize_dirs(DATA_DIR)
    return list(DATA_DIRS)


def inspect_data_dir(
    configured: str | list[str] | tuple[str, ...] | None = None,
    search_dirs: list[str] | tuple[str, ...] | None = None,
    bp_entries: list[dict[str, Any]] | None = None,
    turn_net_path: str | None | object = _UNSET,
) -> dict[str, Any]:
    """Summarize the solver_v2 assets found in the configured data folder (and extracted subfolders)."""
    cfg_raw: list[str] = []
    if isinstance(configured, (list, tuple)):
        cfg_raw = [c for x in configured if x for c in [_clean_dir_entry(str(x))] if c]
    elif isinstance(configured, str) and configured.strip():
        parts = [p for p in configured.split(os.pathsep)] if os.pathsep in configured else [configured]
        cfg_raw = [c for p in parts for c in [_clean_dir_entry(p)] if c]

    missing_dirs = [d for d in cfg_raw if not os.path.isdir(d)]
    base_dirs = _normalize_dirs(search_dirs) if search_dirs is not None else _normalize_dirs([*cfg_raw, _REPO_DATA_DIR])
    eff_dirs = _expand_search_dirs(base_dirs)
    existing_dirs = [d for d in eff_dirs if os.path.isdir(d)]

    bp_names: set[str] = set()
    cfg_bp_names: set[str] = set()
    npz_names: set[str] = set()
    bkt_names: set[str] = set()
    zip_names: list[str] = []
    seen_zips: set[str] = set()

    for d in cfg_raw:
        if not os.path.isdir(d):
            continue
        try:
            for fn in sorted(os.listdir(d)):
                fl = fn.lower()
                if fl.endswith(".zip") and fl not in seen_zips and os.path.isfile(os.path.join(d, fn)):
                    seen_zips.add(fl)
                    zip_names.append(fn)
        except OSError:
            pass

    for d in _expand_search_dirs(cfg_raw):
        if not os.path.isdir(d):
            continue
        try:
            for fn in os.listdir(d):
                fl = fn.lower()
                if fl.endswith(".bp") and "smoke" not in fl:
                    cfg_bp_names.add(fl)
        except OSError:
            pass

    for d in existing_dirs:
        try:
            for fn in os.listdir(d):
                fl = fn.lower()
                if fl.endswith(".bp") and "smoke" not in fl:
                    bp_names.add(fl)
                elif fl.endswith(".npz") and not fl.endswith(".tmp.npz"):
                    npz_names.add(fl)
                elif fl.endswith(".bkt"):
                    bkt_names.add(fl)
        except OSError:
            pass

    tvn = find_best_turn_net(search_dirs=base_dirs) if turn_net_path is _UNSET else turn_net_path
    bp_count = len(bp_entries) if bp_entries is not None else len(bp_names)
    mtt_count = sum(1 for e in bp_entries if e["mode"] == "mtt") if bp_entries is not None else None
    cash_count = sum(1 for e in bp_entries if e["mode"] == "cash") if bp_entries is not None else None
    gto_count = sum(1 for e in bp_entries if e["profile"] == "gto") if bp_entries is not None else None
    exploit_count = sum(1 for e in bp_entries if e["profile"] == "exploit") if bp_entries is not None else None

    return {
        "configured": configured if isinstance(configured, (str, list)) else "",
        "configured_exists": (not cfg_raw) or (len(missing_dirs) < len(cfg_raw)),
        "missing_dirs": missing_dirs,
        "resolved_dirs": existing_dirs,
        "blueprints": bp_count,
        "configured_blueprints": len(cfg_bp_names) if cfg_raw else bp_count,
        "mtt_blueprints": mtt_count,
        "cash_blueprints": cash_count,
        "gto_blueprints": gto_count,
        "exploit_blueprints": exploit_count,
        "preflop_charts": len(npz_names),
        "buckets": len(bkt_names),
        "turn_net": os.path.basename(tvn) if tvn else None,
        "has_turn_net": bool(tvn),
        "zip_files": zip_names,
    }


def _bkt_count_from_name(fn: str) -> int:
    import re
    m = re.search(r"(\d+)bkt", fn.lower())
    return int(m.group(1)) if m else 100


def remap_chart_key(key: str, table_n: int, chart_n: int) -> str:
    """Remap a preflop spot/line key from `table_n` players to a larger `chart_n`-player chart.
    For `n in 3..6` mapped to `6` or `8`, all positions (`BTN..LJ`) are exact suffixes; only
    7-handed (`UTG, LJ..BB`) remaps its first seat `UTG` -> `UTG1` in an 8-handed chart."""
    if table_n == 7 and chart_n == 8 and "UTG" in key:
        import re
        return re.sub(r"\bUTG\b", "UTG1", key)
    return key


class SolverV2ChartStore:
    """Finds high-iteration exported `solver_v2` `.npz` preflop charts (with multiway lines).

    Matches `(n, eff, dead, tag)` against trained blueprints meeting `min_iters` (default 200M
    deals), accepting a blueprint of stack `S` when `eff >= 0.5 * S` (so our 100bb blueprints
    serve deep `>= 50bb` 6/8-max pots while leaving shorter stacks on ExactPreflopLibrary/GTOpen).
    Accepts one directory or a priority list of directories (earlier directories win on duplicate names).
    """

    def __init__(
        self,
        directory: str | list[str] | tuple[str, ...] | None = None,
        dead_tolerance: float = 0.5,
        min_iters: int = MIN_CHART_ITERS,
    ):
        self.dirs = _normalize_dirs(directory) if directory is not None else _active_data_dirs()
        self.dir = self.dirs[0]
        self.tol = dead_tolerance
        self.min_iters = int(min_iters)
        self._index: list[tuple[int, float, float, int, int, str, str, bool, str]] | None = None
        self._dir_sig: Any = None
        self._cache: dict[str, Any] = {}

    def set_dirs(self, directory: str | list[str] | tuple[str, ...] | None) -> None:
        """Switch chart search directories at runtime and invalidate cached charts."""
        self.dirs = _normalize_dirs(directory) if directory is not None else _active_data_dirs()
        self.dir = self.dirs[0]
        self._index = None
        self._dir_sig = None
        self._cache = {}

    def _compute_dir_sig(self) -> Any:
        parts: list[Any] = []
        for root_d in self.dirs:
            try:
                parts.append(("root", root_d, os.stat(root_d).st_mtime_ns))
            except OSError:
                parts.append(("root", root_d, None))
        for d in _expand_search_dirs(self.dirs):
            try:
                st = os.stat(d)
                npzs = tuple(sorted(
                    fn for fn in os.listdir(d)
                    if fn.endswith(".npz") and not fn.endswith(".tmp.npz")
                ))
                parts.append((d, st.st_mtime_ns, npzs))
            except OSError:
                parts.append((d, None, ()))
        return tuple(parts)

    def _refresh(self) -> None:
        sig = self._compute_dir_sig()
        if self._index is None or sig != self._dir_sig:
            self._index, self._dir_sig = self._scan(), sig
            self._cache = {}

    def _scan(self) -> list[tuple[int, float, float, int, int, str, str, bool, str]]:
        index = []
        seen_names: set[str] = set()
        for d in _expand_search_dirs(self.dirs):
            if not os.path.isdir(d):
                continue
            for fn in sorted(os.listdir(d)):
                if not fn.endswith(".npz") or fn.endswith(".tmp.npz"):
                    continue
                key_name = fn.lower()
                if key_name in seen_names:
                    continue
                path = os.path.join(d, fn)
                try:
                    with np.load(path) as z:
                        m = json.loads(bytes(z["meta"]).decode())
                    if (
                        m.get("export_version") == EXPORT_VERSION
                        and m.get("engine") == "solver_v2"
                        and int(m.get("iterations") or 0) >= self.min_iters
                        and "lines__index" in z.files
                    ):
                        fn_l = fn.lower()
                        prof = str(m.get("profile") or "").lower()
                        if not prof:
                            prof = "exploit" if ("exploit" in fn_l or "soft_pool" in fn_l or "limp_station" in fn_l) else "gto"
                        limp_all = ("_limp" in fn_l) or ("limp" in str(m.get("preset") or "").lower())
                        seen_names.add(key_name)
                        index.append((
                            int(m["n"]),
                            float(m["stack"]),
                            float(m["dead"]),
                            int(m.get("iterations") or 0),
                            _bkt_count_from_name(fn),
                            str(m.get("tag") or ""),
                            prof,
                            limp_all,
                            path,
                        ))
                except Exception:
                    continue
        return index

    def _candidates(
        self,
        n: int,
        eff: float,
        dead: float,
        tag: str = "",
        profile: str = "gto",
        prefer_limp: bool = False,
    ) -> list[tuple[int, str]]:
        """Rank all matching charts, allowing larger-table subtrees (`fn > n` for `n >= 3`) when
        no exact table-size chart exists (e.g. 5/6/7p MTT -> 8-max MTT, 3/4/5p Cash -> 6-max Cash)."""
        self._refresh()
        assert self._index is not None
        want_prof = (profile or "gto").lower()
        ranked: list[tuple[Any, int, str]] = []
        for (fn, fs, fd, iters, bkts, ft, fprof, limp_all, path) in self._index:
            if n == 2:
                if fn != 2:
                    continue
            else:
                if fn < n:
                    continue
            if abs(fd - dead) > self.tol:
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
            table_gap = fn - n
            rel_stack = abs(eff - fs) / max(fs, 1.0)
            limp_miss = (not limp_all) if prefer_limp else False
            rank = (prof_mismatch, not tag_exact, table_gap, rel_stack, abs(fd - dead), limp_miss, -bkts, -iters)
            ranked.append((rank, fn, path))
        ranked.sort(key=lambda item: item[0])
        return [(fn, path) for _, fn, path in ranked]

    def _load(self, path: str) -> Any:
        from .gtopen import GtopenChart
        if path not in self._cache:
            self._cache[path] = GtopenChart(path)
        return self._cache[path]

    def get(
        self,
        n: int,
        eff: float,
        dead: float,
        tag: str = "",
        profile: str = "gto",
        prefer_limp: bool = False,
    ) -> Any:
        cands = self._candidates(n, eff, dead, tag, profile=profile, prefer_limp=prefer_limp)
        if not cands:
            return None
        return self._load(cands[0][1])

    def get_for_line(
        self,
        n: int,
        eff: float,
        dead: float,
        tag: str,
        key: str,
        profile: str = "gto",
        min_step: float = 0.0,
        min_prob: float = 0.0,
    ) -> tuple[Any, dict[str, Any] | None]:
        """Find the best matching chart that actually contains preflop line `key` (remapping
        7-handed `UTG` -> `UTG1` on 8-max charts and checking `limp_5w` charts for early limps)."""
        # Early-position limp (anything other than SB complete / HU BTN limp) benefits from `limp_5w`.
        prefer_limp = (
            ".c" in key
            and not key.startswith("L:SB.c>")
            and not key.startswith("L:SB.c/")
            and not (n == 2 and key.startswith("L:BTN.c"))
        )
        cands = self._candidates(n, eff, dead, tag, profile=profile, prefer_limp=prefer_limp)
        for fn, path in cands:
            ch = self._load(path)
            if not ch.has_lines:
                continue
            mkey = remap_chart_key(key, n, fn)
            d = ch.line(mkey)
            if d is None:
                continue
            if d.get("rare", 1.0) >= min_step and d.get("prob", 1.0) >= min_prob:
                return ch, d
        return None, None

    def get_for_spot(
        self,
        n: int,
        eff: float,
        dead: float,
        tag: str,
        key: str,
        profile: str = "gto",
    ) -> tuple[Any, dict[str, Any] | None]:
        """Find the best matching chart that contains HU/grid `key` (remapping 7p `UTG` -> `UTG1`)."""
        cands = self._candidates(n, eff, dead, tag, profile=profile, prefer_limp=False)
        for fn, path in cands:
            ch = self._load(path)
            mkey = remap_chart_key(key, n, fn)
            d = ch.spot(mkey)
            if d is not None:
                return ch, d
        return None, None


def _cargo_env() -> dict[str, str]:
    env = dict(os.environ)
    cargo_bin = os.path.join(os.path.expanduser("~"), ".cargo", "bin")
    if os.path.isdir(cargo_bin) and cargo_bin not in env.get("PATH", ""):
        env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")
    return env


def prebuilt_exe_path() -> str | None:
    """Path to the checked-in portable prebuilt `solver_v2` binary, if available for this OS."""
    if os.name == "nt":
        return os.path.join(CRATE_DIR, "bin", "win64", "solver_v2.exe")
    return None


def exe_path() -> str:
    """Return the locally compiled release binary if present, else the prebuilt Windows binary."""
    name = "solver_v2.exe" if os.name == "nt" else "solver_v2"
    built = os.path.join(CRATE_DIR, "target", "release", name)
    if os.path.isfile(built):
        return built
    pre = prebuilt_exe_path()
    if pre and os.path.isfile(pre):
        return pre
    return built


def build_exe() -> str:
    """Compile the Rust `solver_v2` release binary."""
    subprocess.run(
        ["cargo", "build", "--release"],
        cwd=CRATE_DIR,
        env=_cargo_env(),
        check=True,
    )
    name = "solver_v2.exe" if os.name == "nt" else "solver_v2"
    path = os.path.join(CRATE_DIR, "target", "release", name)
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


def _resolve_asset(
    path: str | None,
    search_dirs: str | list[str] | tuple[str, ...] | None = None,
) -> str | None:
    if not path:
        return None
    base = _normalize_dirs(search_dirs) if search_dirs is not None else _active_data_dirs()
    dirs = _expand_search_dirs(base)
    for cand in (path, os.path.join(ROOT, path), *(os.path.join(d, path) for d in dirs)):
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def _infer_buckets_for_bp(
    bp_path: str,
    search_dirs: str | list[str] | tuple[str, ...] | None = None,
) -> str | None:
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
    bp_dir = os.path.dirname(os.path.abspath(bp_path))
    extra = _normalize_dirs(search_dirs) if search_dirs is not None else _active_data_dirs()
    all_dirs = _expand_search_dirs(_normalize_dirs([bp_dir, *extra]))
    for d in all_dirs:
        for fn in cands:
            p = os.path.join(d, fn)
            if os.path.isfile(p):
                return p
    return None


def find_best_blueprint(
    bp_path: str | None = None,
    buckets_file: str | None = None,
    search_dirs: str | list[str] | tuple[str, ...] | None = None,
) -> tuple[str | None, str | None]:
    """Auto-discover the strongest trained `solver_v2` blueprint and matching buckets file.
    Explicit `bp_path` / `buckets_file` overrides are resolved first if present."""
    base_dirs = _normalize_dirs(search_dirs) if search_dirs is not None else _active_data_dirs()
    bkt_override = _resolve_asset(buckets_file, search_dirs=base_dirs)
    bp_override = _resolve_asset(bp_path, search_dirs=base_dirs)
    if bp_override:
        return bp_override, bkt_override or _infer_buckets_for_bp(bp_override, search_dirs=base_dirs)

    dirs = _expand_search_dirs(base_dirs)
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
        for d in dirs:
            bp = os.path.join(d, bp_name)
            if os.path.isfile(bp):
                bkt = bkt_override or _resolve_asset(bkt_name, search_dirs=base_dirs) or _infer_buckets_for_bp(bp, search_dirs=base_dirs)
                return bp, bkt

    bps: list[str] = []
    for d in dirs:
        if os.path.isdir(d):
            bps.extend(
                os.path.join(d, fn)
                for fn in os.listdir(d)
                if fn.endswith(".bp") and "smoke" not in fn.lower() and os.path.isfile(os.path.join(d, fn))
            )
    if bps:
        bp = max(bps, key=os.path.getsize)
        return bp, bkt_override or _infer_buckets_for_bp(bp, search_dirs=base_dirs)
    return None, bkt_override


def read_blueprint_header(
    bp_path: str,
    search_dirs: str | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any] | None:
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
        "buckets_file": _infer_buckets_for_bp(bp_path, search_dirs=search_dirs),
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
        "policy_entries": int(n_pol),
        "preflop_entries": int(n_pre),
        "file_size_gb": size_bytes / 1e9,
    }


def detect_system_ram_gb() -> float | None:
    """Return total installed physical RAM in GiB (cross-platform, zero external dependencies)."""
    try:
        if os.name == "nt":
            import ctypes

            class _MemStatEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatEx()
            stat.dwLength = ctypes.sizeof(_MemStatEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(float(stat.ullTotalPhys) / (1024.0 ** 3), 2)
        else:
            if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
                total = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
                if total > 0:
                    return round(float(total) / (1024.0 ** 3), 2)
            if os.path.isfile("/proc/meminfo"):
                with open("/proc/meminfo", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("MemTotal:"):
                            kb = float(line.split()[1])
                            return round(kb / (1024.0 ** 2), 2)
    except Exception:
        pass
    return None


def default_max_loaded_gb(system_ram_gb: float | None = None) -> float:
    """Choose a safe resident RAM budget for `BlueprintRegistry` from installed physical RAM.

    Reserves ~3.5 GB for the OS, browser, poker client, and OCR (~45% of total RAM, clamped to
    2.0..24.0 GB): ~3 GB on 8 GB PCs, ~7 GB on 16 GB PCs, ~14 GB on 32 GB PCs, ~24 GB on 64 GB+.
    """
    ram = detect_system_ram_gb() if system_ram_gb is None else float(system_ram_gb)
    if ram is None or ram <= 0.0:
        return 8.0
    budget = min(ram * 0.45, max(2.0, ram - 4.0))
    return round(max(2.0, min(24.0, budget)), 1)


def default_use_mmap() -> bool:
    """Whether `solver_v2` maps `.bp` policy arrays via OS mmap (disabled if `SOLVER_V2_NO_MMAP=1`)."""
    return os.environ.get("SOLVER_V2_NO_MMAP", "").strip().lower() not in ("1", "true", "yes")


def estimate_daemon_ram_gb(meta: dict[str, Any] | None, use_mmap: bool | None = None) -> float:
    """Estimate a `solver_v2 serve` daemon's physical heap RAM footprint in GB.

    With `mmap` enabled (default), `policy` (9-15 GB) and `preflop_exact` (0.1-0.9 GB) are
    demand-paged read-only from SSD, so private RAM is only the `GameTree` node array plus
    bucket centroids, TurnValueNet (~56 MB), and SearchCache (~0.25 GB base).
    """
    if meta is None:
        return 0.25
    mmap_on = default_use_mmap() if use_mmap is None else bool(use_mmap)
    fsize = float(meta.get("file_size_gb") or 0.0)
    if not mmap_on:
        return round(fsize * 1.15 + 0.25, 3)
    n_pol = int(meta.get("policy_entries") or 0)
    bkts = max(int(meta.get("buckets") or 200), 100)
    if n_pol > 0:
        # Empirically calibrated against live Windows WorkingSet measurements:
        #   6m 100bb 1600bkt (9.44B entries, 9.48 GB file) -> ~0.65 GB WorkingSet
        #   8m 100bb 400bkt  (14.20B entries, 15.21 GB file) -> ~2.45 GB WorkingSet
        tree_gb = (n_pol / (bkts * 3.2)) * 200.0 / 1e9
    else:
        tree_gb = fsize * min(0.18, 60.0 / bkts)
    return round(max(0.30, tree_gb + 0.30), 3)


class BlueprintRegistry:
    """Multi-format, multi-stack blueprint router with an auto-RAM-budgeted LRU daemon cache.

    Supports all 4 versions (`mode='cash'|'mtt'` x `profile='gto'|'exploit'`) across 2..8 players,
    10..300bb stacks, raked/r0 cash, limped/standard pots, and 5-way postflop blueprints.
    """

    def __init__(
        self,
        data_dir: str | list[str] | tuple[str, ...] | None = None,
        turn_net_path: str | None = None,
        max_loaded_gb: float | None = None,
        use_mmap: bool | None = None,
    ):
        self.data_dirs = _normalize_dirs(data_dir) if data_dir is not None else _active_data_dirs()
        self.data_dir = self.data_dirs[0]
        self._turn_net_override = turn_net_path
        self.turn_net_path = find_best_turn_net(turn_net_path, search_dirs=self.data_dirs)
        self.system_ram_gb = detect_system_ram_gb()
        self.use_mmap = default_use_mmap() if use_mmap is None else bool(use_mmap)
        self.max_loaded_gb = (
            default_max_loaded_gb(self.system_ram_gb)
            if max_loaded_gb is None
            else float(max_loaded_gb)
        )
        self._entries: list[dict[str, Any]] = []
        self._dir_sig: Any = None
        self._daemons: OrderedDict[str, tuple[SolverV2Server, float]] = OrderedDict()
        self._entries_lock = threading.Lock()
        self._lock = threading.Lock()
        self.scan()

    def set_dirs(
        self,
        data_dir: str | list[str] | tuple[str, ...] | None,
        turn_net_path: str | None | object = _UNSET,
    ) -> list[dict[str, Any]]:
        """Update search directories at runtime, close stale daemons, and rescan."""
        self.close()
        self.data_dirs = _normalize_dirs(data_dir) if data_dir is not None else _active_data_dirs()
        self.data_dir = self.data_dirs[0]
        if turn_net_path is not _UNSET:
            self._turn_net_override = turn_net_path  # type: ignore[assignment]
        with self._entries_lock:
            self._dir_sig = None
        return self.scan()

    def _compute_dir_sig(self) -> Any:
        parts: list[Any] = []
        for root_d in self.data_dirs:
            try:
                parts.append(("root", root_d, os.stat(root_d).st_mtime_ns))
            except OSError:
                parts.append(("root", root_d, None))
        for d in _expand_search_dirs(self.data_dirs):
            try:
                st = os.stat(d)
                files = tuple(sorted(
                    fn for fn in os.listdir(d)
                    if (fn.endswith(".bp") or fn.endswith(".tvn")) and "smoke" not in fn.lower()
                ))
                parts.append((d, st.st_mtime_ns, files))
            except OSError:
                parts.append((d, None, ()))
        return tuple(parts)

    def _refresh(self) -> None:
        sig = self._compute_dir_sig()
        with self._entries_lock:
            if sig == self._dir_sig:
                return
        self.scan()

    def scan(self) -> list[dict[str, Any]]:
        sig = self._compute_dir_sig()
        entries: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for d in _expand_search_dirs(self.data_dirs):
            if not os.path.isdir(d):
                continue
            for fn in sorted(os.listdir(d)):
                if not fn.endswith(".bp") or "smoke" in fn.lower():
                    continue
                key_name = fn.lower()
                if key_name in seen_names:
                    continue
                full = os.path.join(d, fn)
                if not os.path.isfile(full):
                    continue
                meta = read_blueprint_header(full, search_dirs=self.data_dirs)
                if meta is not None:
                    seen_names.add(key_name)
                    entries.append(meta)
        tvn = find_best_turn_net(self._turn_net_override, search_dirs=self.data_dirs)
        with self._entries_lock:
            self._entries = entries
            self._dir_sig = sig
            self.turn_net_path = tvn
        return entries

    @property
    def entries(self) -> list[dict[str, Any]]:
        self._refresh()
        with self._entries_lock:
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
        self._refresh()
        want_mode = "mtt" if str(mode).lower() in ("mtt", "tournament", "tourney") else "cash"
        p_low = str(profile).lower()
        if p_low in ("station", "limp_station", "fish"):
            want_prof, want_sub = "exploit", "limp_station"
        elif p_low in ("exploit", "soft_pool", "soft"):
            want_prof, want_sub = "exploit", "soft_pool"
        else:
            want_prof, want_sub = "gto", "gto"
        want_r0 = (rake_pct is not None and float(rake_pct) <= 1e-6) or want_mode == "mtt"

        with self._entries_lock:
            cands = list(self._entries)
        if not cands:
            return None

        # Respect the machine's RAM budget: prefer blueprints whose estimated daemon footprint fits
        # cleanly inside `max_loaded_gb`, falling back gracefully if all installed files are larger.
        fitting = [e for e in cands if estimate_daemon_ram_gb(e, use_mmap=self.use_mmap) <= self.max_loaded_gb]
        if fitting:
            cands = fitting
        else:
            smallest = min(cands, key=lambda e: estimate_daemon_ram_gb(e, use_mmap=self.use_mmap))
            if estimate_daemon_ram_gb(smallest, use_mmap=self.use_mmap) > self.max_loaded_gb * 1.25:
                return None
            cands = [smallest]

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

    def status(
        self,
        mode: str = "cash",
        profile: str = "gto",
        num_players: int = 6,
        stack_bb: float = 100.0,
        rake_pct: float | None = None,
        has_limp: bool = False,
        multiway_players: int = 2,
    ) -> dict[str, Any]:
        """Compact non-blocking summary of available blueprints and the active selection."""
        all_entries = self.entries
        sel = self.select(
            mode=mode,
            profile=profile,
            num_players=num_players,
            stack_bb=stack_bb,
            rake_pct=rake_pct,
            has_limp=has_limp,
            multiway_players=multiway_players,
        )
        want_prof = "exploit" if str(profile).lower() in ("exploit", "soft_pool", "soft", "station", "limp_station", "fish") else "gto"
        return {
            "count": len(all_entries),
            "dirs": [d for d in _expand_search_dirs(self.data_dirs) if os.path.isdir(d)],
            "files": [os.path.basename(e["path"]) for e in all_entries],
            "gto_count": sum(1 for e in all_entries if e["profile"] == "gto"),
            "exploit_count": sum(1 for e in all_entries if e["profile"] == "exploit"),
            "mtt_count": sum(1 for e in all_entries if e["mode"] == "mtt"),
            "cash_count": sum(1 for e in all_entries if e["mode"] == "cash"),
            "has_exploit": any(e["profile"] == "exploit" for e in all_entries),
            "has_mtt": any(e["mode"] == "mtt" for e in all_entries),
            "has_cash": any(e["mode"] == "cash" for e in all_entries),
            "turn_net": os.path.basename(self.turn_net_path) if self.turn_net_path else None,
            "has_turn_net": bool(self.turn_net_path),
            "selected": os.path.basename(sel["path"]) if sel else None,
            "selected_dir": os.path.dirname(sel["path"]) if sel else None,
            "selected_mode": sel["mode"] if sel else None,
            "selected_profile": sel["profile"] if sel else None,
            "selected_players": sel["num_players"] if sel else None,
            "selected_stack": sel["stack_bb"] if sel else None,
            "selected_buckets": sel["buckets"] if sel else None,
            "selected_iterations": sel["iterations"] if sel else None,
            "selected_ram_gb": estimate_daemon_ram_gb(sel, use_mmap=self.use_mmap) if sel else None,
            "profile_matched": bool(sel and sel["profile"] == want_prof),
            "mmap": self.use_mmap,
            "max_loaded_gb": self.max_loaded_gb,
            "system_ram_gb": self.system_ram_gb,
        }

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
        need_gb = estimate_daemon_ram_gb(meta, use_mmap=self.use_mmap) if meta is not None else 0.25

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
                use_mmap=self.use_mmap,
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


def find_best_turn_net(
    turn_net_path: str | None = None,
    search_dirs: str | list[str] | tuple[str, ...] | None = None,
) -> str | None:
    """Auto-discover the strongest trained `TurnValueNet` (`.tvn`, `SV2TVN02`) file.
    Skips temporary smoke-test files (`*smoke*`) during automatic discovery."""
    base_dirs = _normalize_dirs(search_dirs) if search_dirs is not None else _active_data_dirs()
    dirs = _expand_search_dirs(base_dirs)
    if turn_net_path:
        for cand in (turn_net_path, os.path.join(ROOT, turn_net_path), *(os.path.join(d, turn_net_path) for d in dirs)):
            if os.path.isfile(cand):
                return os.path.abspath(cand)

    preferred = (
        "turn_valuenet_server_ultra.tvn",
        "turn_valuenet_server_max.tvn",
        "turn_valuenet_local_max.tvn",
        "turn_valuenet_local_v1.tvn",
        "turn_valuenet_v1.tvn",
    )
    for fn in preferred:
        for d in dirs:
            p = os.path.join(d, fn)
            if os.path.isfile(p):
                return p

    tvns: list[str] = []
    for d in dirs:
        if os.path.isdir(d):
            tvns.extend(
                os.path.join(d, fn)
                for fn in os.listdir(d)
                if fn.endswith(".tvn")
                and "smoke" not in fn.lower()
                and os.path.isfile(os.path.join(d, fn))
            )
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
        "max_postflop": int(cfg.get("max_postflop_players") or 3),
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
        use_mmap: bool | None = None,
    ):
        self.blueprint_path = blueprint_path
        self.buckets_file = buckets_file
        self.buckets = buckets
        self.turn_net_path = turn_net_path
        self.use_mmap = default_use_mmap() if use_mmap is None else bool(use_mmap)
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
            if not self.use_mmap:
                cmd += ["--no-mmap"]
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
    shoved_now = {
        a.get("seat") for a in (hand.get("actions") or [])
        if a.get("street") == street and a.get("action") == "allin"
    }
    prior_allin = set(hand.get("allin") or []) - shoved_now
    stacks = [0.0 if s in prior_allin else stk.get(s, stk.get(str(s))) for s in seats]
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
    cur_active = list(seats)
    cur_allin = {s for s, st_v in zip(seats, stacks) if float(st_v) <= 0.05}
    cur_acted: set[int] = set()
    cur_high = 0.0
    cur_last: int | None = None
    for a in hand.get("actions") or []:
        if a.get("street") != street:
            continue
        seat = a.get("seat")
        act = a.get("action")
        to_bb = float(a.get("to") or 0.0)
        # Belt-and-suspenders alignment: if an earlier player's check on an unbet street wasn't
        # recorded in `actions`, insert it so `solver_v2` never attributes a later bet to them.
        if seat in cur_active and cur_high <= 0.05 and seat not in cur_acted:
            start = (seats.index(cur_last) + 1) % len(seats) if cur_last in seats else 0
            rot = seats[start:] + seats[:start]
            for p in rot[:rot.index(seat)]:
                if p in cur_active and p not in cur_allin and p not in cur_acted:
                    obs.append({"kind": "check", "to_bb": 0.0})
                    cur_acted.add(p)
                    cur_last = p
        obs.append({"kind": act, "to_bb": to_bb})
        if seat in cur_active:
            if act == "fold":
                cur_active.remove(seat)
            else:
                cur_acted.add(seat)
                if act in ("bet", "raise", "call", "allin"):
                    if to_bb > cur_high + 0.05:
                        cur_high = to_bb
                    if act == "allin":
                        cur_allin.add(seat)
            cur_last = seat

    from . import icm

    g = modes.normalize(game)
    is_cash = g["mode"] == "cash"
    bfs, _ = icm.hand_bubble_factors(hand, g, seats, street=street)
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
    if any(b > 1.001 for b in bfs):
        req["bubble_factors"] = bfs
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
