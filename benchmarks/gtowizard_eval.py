"""GTO Wizard Benchmark (Researcher API) evaluation runner for `solver_v2`.

Plays automated HUNL 200BB matches against GTO Wizard AI via https://researcher.gtowizard.com,
reads your API key silently from `secrets/gtowizard.txt` (or `GTOWIZARD_API_KEY`), logs every
completed hand to JSONL under `data/benchmarks/`, and reports both raw and server-side AIVAT
luck-adjusted winrates (bb/100 +- SE).

Usage:
    python -m benchmarks.gtowizard_eval --hands 20
    python -m benchmarks.gtowizard_eval --hands 200 --flop-ms 3000 --turn-ms 4000
    python -m benchmarks.gtowizard_eval --hands 50 --agent fast
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks.hu_bot import DEFAULT_BUCKETS, DEFAULT_HU200_BP, HU200Bot

DEFAULT_API_URL = "https://researcher.gtowizard.com"
DEFAULT_GAME_NAME = "HUNL 200BB"
DEFAULT_KEY_FILE = os.path.join(ROOT, "secrets", "gtowizard.txt")
BENCH_DIR = os.path.join(ROOT, "data", "benchmarks")
RETRYABLE_HTTP = {429, 500, 502, 503, 504}


def _set_keep_awake(enable: bool) -> None:
    if os.name != "nt":
        return
    try:
        import ctypes
        flags = (0x80000000 | 0x00000001) if enable else 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def load_api_key(key_file: str = DEFAULT_KEY_FILE) -> str:
    """Load the GTO Wizard Researcher API key from env or file without ever echoing it."""
    env_key = (os.environ.get("GTOWIZARD_API_KEY") or "").strip()
    if env_key:
        return env_key
    if not os.path.isfile(key_file):
        raise FileNotFoundError(
            f"GTO Wizard API key not found at {key_file} (or set GTOWIZARD_API_KEY)"
        )
    with open(key_file, "r", encoding="utf-8") as f:
        for line in f:
            tok = line.strip()
            if tok and not tok.startswith("#"):
                if "=" in tok:
                    tok = tok.split("=", 1)[1].strip()
                return tok
    raise ValueError(f"GTO Wizard API key file {key_file} is empty")


class BaselineAgent:
    """Simple protocol-compatible baseline agents (check_call, random, fold)."""

    def __init__(self, kind: str, seed: int = 42):
        self.kind = kind
        self.rng = random.Random(seed)

    def start(self) -> dict[str, Any]:
        return {"ready": True, "agent": self.kind}

    def close(self) -> None:
        pass

    def act(self, resp: dict[str, Any]) -> dict[str, Any]:
        gs = resp["game_state"]
        legal = gs["legal_actions"]
        rr = gs.get("raise_range")
        if self.kind == "check_call":
            return {"action": "k" if "k" in legal else "c", "amount": None}
        if self.kind == "fold":
            return {"action": "f" if "f" in legal else "k", "amount": None}
        if self.kind == "random":
            a = self.rng.choice(legal)
            if a == "b" and rr is not None:
                lo = int(math.ceil(float(rr["min"])))
                hi = int(math.floor(float(rr["max"])))
                return {"action": "b", "amount": self.rng.randint(min(lo, hi), max(lo, hi))}
            return {"action": a, "amount": None}
        raise ValueError(f"unknown baseline agent '{self.kind}'")


class ResearcherAPIClient:
    """Minimal stdlib HTTP client for https://researcher.gtowizard.com with exponential backoff."""

    def __init__(
        self,
        api_key: str,
        api_url: str = DEFAULT_API_URL,
        timeout: float = 180.0,
        max_retries: int = 20,
    ):
        self.api_key = api_key
        self.api_url = api_url.rstrip("/")
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.api_url}{path}"
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "X-API-Key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "solver-v2-benchmark/1.0",
        }
        delay = 2.0
        for attempt in range(1, self.max_retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
                if e.code in RETRYABLE_HTTP and attempt < self.max_retries:
                    print(
                        f"  [retry {attempt}/{self.max_retries}] HTTP {e.code} on {path}; waiting {delay:.1f}s...",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay)
                    delay = min(32.0, delay * 2.0)
                    continue
                raise RuntimeError(f"HTTP {e.code} on {path}: {body}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as e:
                if attempt < self.max_retries:
                    print(
                        f"  [retry {attempt}/{self.max_retries}] network error on {path}: {e}; waiting {delay:.1f}s...",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay)
                    delay = min(32.0, delay * 2.0)
                    continue
                raise
        raise RuntimeError(f"exhausted retries on {path}")

    def create_hand(self, game_name: str = DEFAULT_GAME_NAME) -> dict[str, Any]:
        return self._post("/hands", {"game_name": game_name})

    def act(self, hand_id: int, action_payload: dict[str, Any]) -> dict[str, Any]:
        return self._post(f"/hands/{hand_id}/act", action_payload)


def _mean_se_bb100(vals_bb: list[float]) -> tuple[float, float]:
    n = len(vals_bb)
    if n == 0:
        return 0.0, 0.0
    mean = sum(vals_bb) / n
    if n == 1:
        return mean * 100.0, 0.0
    var = sum((x - mean) ** 2 for x in vals_bb) / (n - 1)
    se = math.sqrt(var / n)
    return mean * 100.0, se * 100.0


def run_benchmark(
    agent: Any,
    client: ResearcherAPIClient,
    num_hands: int,
    game_name: str = DEFAULT_GAME_NAME,
    out_jsonl: str | None = None,
    resume: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run until `num_hands` completed hands are recorded against GTO Wizard AI, logging per-hand
    JSONL (resumable with `resume=True`) and returning raw + server-side AIVAT summary stats."""
    if out_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)

    raw_bb: list[float] = []
    aivat_bb: list[float] = []
    records: list[dict[str, Any]] = []
    if resume and out_jsonl and os.path.isfile(out_jsonl):
        with open(out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                records.append(rec)
                raw_bb.append(float(rec["winnings_bb"]))
                if rec.get("aivat_bb") is not None:
                    aivat_bb.append(float(rec["aivat_bb"]))
        if verbose and records:
            am, as_ = _mean_se_bb100(aivat_bb)
            print(f"[resume] loaded {len(records)} completed hands from {out_jsonl} (AIVAT={am:+.2f}+/-{as_:.2f} bb/100)", flush=True)

    failures = 0
    max_failures = max(25, num_hands // 10)
    t_all = time.time()
    new_hands = 0

    _set_keep_awake(True)
    agent.start()
    try:
        while len(records) < num_hands and failures < max_failures:
            i = len(records) + 1
            t0 = time.time()
            hand_id = None
            decisions = 0
            try:
                resp = client.create_hand(game_name)
                hand_id = int(resp["hand_id"])
                bb = float(max(resp["game"]["blinds"]))
                while not resp["game_state"]["is_hand_over"]:
                    act_req = agent.act(resp)
                    decisions += 1
                    resp = client.act(hand_id, act_req)
                gs = resp["game_state"]
                players = gs.get("players") or []
                hero = next((p for p in players if p.get("name") != "GTO Wizard"), None)
                if hero is None:
                    hero = next((p for p in players if p.get("hole_cards")), {})
                villain = next((p for p in players if p is not hero), {})
                w_bb = float(gs["winnings"]) / bb if gs.get("winnings") is not None else 0.0
                a_bb = float(gs["aivat_score"]) / bb if gs.get("aivat_score") is not None else None
                raw_bb.append(w_bb)
                if a_bb is not None:
                    aivat_bb.append(a_bb)
                elapsed = round(time.time() - t0, 2)
                rec = {
                    "idx": i,
                    "hand_id": hand_id,
                    "hero_pos": hero.get("position"),
                    "hole_cards": hero.get("hole_cards"),
                    "villain_cards": villain.get("hole_cards"),
                    "board_cards": gs.get("board_cards"),
                    "street_end": gs.get("street"),
                    "action_history": gs.get("action_history"),
                    "decisions": decisions,
                    "winnings_bb": round(w_bb, 4),
                    "aivat_bb": None if a_bb is None else round(a_bb, 4),
                    "elapsed_s": elapsed,
                }
                records.append(rec)
                new_hands += 1
                if out_jsonl:
                    with open(out_jsonl, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                if verbose:
                    rm, rs = _mean_se_bb100(raw_bb)
                    am, as_ = _mean_se_bb100(aivat_bb)
                    a_str = f"{a_bb:+6.2f}bb" if a_bb is not None else "   n/a "
                    print(
                        f"[{i:4d}/{num_hands}] id={hand_id} {str(hero.get('position') or '?'):>3s} "
                        f"{str(hero.get('hole_cards') or '??'):>4s} brd={str(gs.get('board_cards') or '-'):10s} "
                        f"win={w_bb:+7.2f}bb aivat={a_str} ({elapsed:4.1f}s) | "
                        f"AIVAT={am:+6.1f}+/-{as_:5.1f}  RAW={rm:+6.1f}+/-{rs:5.1f} bb/100",
                        flush=True,
                    )
            except Exception as e:
                failures += 1
                print(f"[fail {failures}/{max_failures}] (hand_id={hand_id}): {e}", file=sys.stderr, flush=True)
                time.sleep(min(10.0, 2.0 * failures))
    finally:
        agent.close()
        _set_keep_awake(False)

    total_s = time.time() - t_all
    rm, rs = _mean_se_bb100(raw_bb)
    am, as_ = _mean_se_bb100(aivat_bb)
    by_pos: dict[str, dict[str, float | int]] = {}
    for pos_name in ("SB", "BB"):
        sub = [r["aivat_bb"] for r in records if r.get("hero_pos") == pos_name and r.get("aivat_bb") is not None]
        if sub:
            pm, ps = _mean_se_bb100(sub)
            by_pos[pos_name] = {"hands": len(sub), "aivat_bb_per_100": round(pm, 2), "se": round(ps, 2)}

    flop_solver = getattr(agent, "_flop_solver", None)
    flop_gpu_stats = dict(flop_solver.stats) if flop_solver is not None else None
    summary = {
        "hands_ok": len(records),
        "hands_new": new_hands,
        "hands_failed": failures,
        "total_secs": round(total_s, 2),
        "secs_per_hand": round(total_s / max(new_hands, 1), 2),
        "raw_bb_per_100": round(rm, 2),
        "raw_se_bb_per_100": round(rs, 2),
        "aivat_bb_per_100": round(am, 2),
        "aivat_se_bb_per_100": round(as_, 2),
        "by_pos": by_pos,
        "flop_gpu": flop_gpu_stats,
        "log_path": out_jsonl,
    }
    if verbose and records:
        print("\n=== GTO Wizard Benchmark Summary ===")
        print(f"Hands:      {summary['hands_ok']} ok / {summary['hands_failed']} failed ({summary['secs_per_hand']:.2f} s/hand)")
        print(f"AIVAT:      {summary['aivat_bb_per_100']:+.2f} +/- {summary['aivat_se_bb_per_100']:.2f} bb/100")
        print(f"Raw:        {summary['raw_bb_per_100']:+.2f} +/- {summary['raw_se_bb_per_100']:.2f} bb/100")
        for pos_name, stats in by_pos.items():
            print(f"  {pos_name:3s} ({stats['hands']:4d}h): AIVAT {stats['aivat_bb_per_100']:+.2f} +/- {stats['se']:.2f} bb/100")
        if flop_gpu_stats is not None:
            print(
                f"Flop GPU:   {flop_gpu_stats['gpu_solves']} solves, {flop_gpu_stats['cache_hits']} cache hits, "
                f"{flop_gpu_stats['fallbacks']} fallbacks, tiers={flop_gpu_stats['tier_counts']}"
            )
        if out_jsonl:
            print(f"Log file:   {out_jsonl}")
        worst = sorted([r for r in records if r["aivat_bb"] is not None], key=lambda r: r["aivat_bb"])[:10]
        if worst:
            print("Worst 10 AIVAT hands:")
            for r in worst:
                print(
                    f"  id={r['hand_id']} {r['hero_pos']} {r['hole_cards']} vs {r.get('villain_cards') or '??'} "
                    f"brd={r['board_cards'] or '-'} aivat={r['aivat_bb']:+.2f}bb hist={' '.join(r['action_history'] or [])}"
                )
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run solver_v2 against the GTO Wizard Benchmark Researcher API.")
    ap.add_argument("--hands", type=int, default=20, help="Number of hands to play (default: 20)")
    ap.add_argument("--agent", choices=("solver_v2", "fast", "check_call", "random", "fold"), default="solver_v2")
    ap.add_argument("--blueprint", default=None, help="Path to 2-player 200bb solver_v2 blueprint (default: auto-select multi-sizing bp)")
    ap.add_argument("--buckets", default=None, help="Path to matching buckets file (default: auto-select matching buckets)")
    ap.add_argument("--flop-engine", choices=("auto", "valuenet", "gtopen", "v2"), default="auto", help="Flop solver engine: auto (TurnValueNet if present else GTOpen GPU), valuenet, gtopen, or v2 (default: auto)")
    ap.add_argument("--flop-target-pct", type=float, default=0.45, help="GTOpen GPU flop exploitability target %% (default: 0.45)")
    ap.add_argument("--vram-mb", type=int, default=None, help="Optional GPU VRAM cap in MB for GTOpen flops (default: auto-detect free VRAM)")
    ap.add_argument("--flop-ms", type=int, default=3000, help="Flop live search budget in ms for solver_v2 fallback (default: 3000)")
    ap.add_argument("--carry-ms", type=int, default=1500, help="Completed-flop carry search budget in ms for solver_v2 fallback (default: 1500)")
    ap.add_argument("--turn-ms", type=int, default=4500, help="Turn exact_hu search budget in ms (default: 4500)")
    ap.add_argument("--river-ms", type=int, default=2000, help="River exact_hu search budget in ms (default: 2000)")
    ap.add_argument("--threads", type=int, default=8, help="Solver CPU threads (default: 8)")
    ap.add_argument("--seed", type=int, default=20261203, help="RNG seed for mixed-strategy sampling")
    ap.add_argument("--key-file", default=DEFAULT_KEY_FILE, help="Path to API key file (default: secrets/gtowizard.txt)")
    ap.add_argument("--url", default=DEFAULT_API_URL, help="Researcher API base URL")
    ap.add_argument("--game", default=DEFAULT_GAME_NAME, help="Game name (default: 'HUNL 200BB')")
    ap.add_argument("--out", default=None, help="Output JSONL path (default: data/benchmarks/gtowiz_<agent>_<ts>.jsonl)")
    ap.add_argument("--resume", action="store_true", help="Resume an existing --out JSONL file up to --hands")
    args = ap.parse_args(argv)

    api_key = load_api_key(args.key_file)
    client = ResearcherAPIClient(api_key=api_key, api_url=args.url)

    if args.agent == "solver_v2":
        agent: Any = HU200Bot(
            blueprint_path=args.blueprint,
            buckets_file=args.buckets,
            flop_time_ms=args.flop_ms,
            carry_time_ms=args.carry_ms,
            turn_time_ms=args.turn_ms,
            river_time_ms=args.river_ms,
            num_threads=args.threads,
            seed=args.seed,
            flop_engine=args.flop_engine,
            gtopen_target_pct=args.flop_target_pct,
            gtopen_vram_mb=args.vram_mb,
        )
    elif args.agent == "fast":
        agent = HU200Bot(
            blueprint_path=args.blueprint,
            buckets_file=args.buckets,
            flop_time_ms=600,
            carry_time_ms=400,
            turn_time_ms=1500,
            river_time_ms=1000,
            num_threads=args.threads,
            seed=args.seed,
            flop_engine="v2",
        )
    else:
        agent = BaselineAgent(args.agent, seed=args.seed)

    out_path = args.out
    if out_path is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(BENCH_DIR, f"gtowiz_{args.agent}_{ts}.jsonl")

    run_benchmark(
        agent, client, num_hands=args.hands, game_name=args.game,
        out_jsonl=out_path, resume=args.resume, verbose=True,
    )


if __name__ == "__main__":
    main()
