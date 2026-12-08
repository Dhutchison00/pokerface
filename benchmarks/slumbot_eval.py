"""Slumbot (HUNL 200BB Public API) evaluation runner for `solver_v2`.

Plays automated 200bb Heads-Up No-Limit Hold'em matches (`50/100` blinds, `20,000` chips)
against Slumbot via https://slumbot.com/slumbot/api/, logs every completed hand to JSONL
under `data/benchmarks/`, and reports raw winrate (`bb/100 +- SE`) plus positional and
street breakdowns.

Usage:
    python -m benchmarks.slumbot_eval --hands 20
    python -m benchmarks.slumbot_eval --hands 2000 --flop-engine valuenet --flop-ms 2500 --turn-ms 3000
    python -m benchmarks.slumbot_eval --hands 2000 --out data/benchmarks/slumbot_m5.jsonl --resume
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks.gtowizard_eval import BaselineAgent, _mean_se_bb100, _set_keep_awake
from benchmarks.hu_bot import HU200Bot

DEFAULT_API_URL = "https://slumbot.com"
BENCH_DIR = os.path.join(ROOT, "data", "benchmarks")
SMALL_BLIND = 50
BIG_BLIND = 100
STACK_SIZE = 20_000
STREETS = ("preflop", "flop", "turn", "river")
RETRYABLE_HTTP = {429, 500, 502, 503, 504}


def parse_slumbot_action(action: str) -> dict[str, Any]:
    """Parse a Slumbot compact action string (e.g. ``'b200c/kb150b450c/kk'``) into exact
    street state, next actor (`pos`: 0=BB, 1=SB/BTN, -1=hand over), legal actions,
    legal `raise_range`, and GTO-Wizard-compatible `action_history` tokens.

    Slumbot uses street-total chip amounts for every ``bX`` token (both preflop and postflop),
    blinds `50/100`, starting stack `20,000`, and `/` between streets. Handles action strings
    both with and without a trailing `/`.
    """
    st = 0
    prev_total = 0
    street_last_bet_to = BIG_BLIND
    total_last_bet_to = BIG_BLIND
    last_bet_size = BIG_BLIND - SMALL_BLIND
    last_bettor = 0
    pos = 1  # SB/BTN acts first preflop
    hand_over = False
    street_done = False
    street_tokens: list[list[str]] = [[]]

    def _advance_street() -> None:
        nonlocal st, prev_total, street_last_bet_to, last_bet_size, last_bettor, pos, street_done
        st += 1
        prev_total += street_last_bet_to
        street_last_bet_to = 0
        last_bet_size = 0
        last_bettor = -1
        pos = 0  # BB (OOP) acts first on every postflop street
        street_done = False
        street_tokens.append([])

    i = 0
    n = len(action)
    while i < n:
        ch = action[i]
        if ch == "/":
            _advance_street()
            i += 1
            continue
        if street_done:
            _advance_street()
        if ch == "f":
            street_tokens[-1].append("f")
            hand_over = True
            pos = -1
            i += 1
        elif ch == "k":
            street_tokens[-1].append("k")
            if st == 0:
                # BB checked option after SB limp -> preflop ends
                street_done = True
            elif pos == 0:
                pos = 1
            else:
                street_done = True
                if st >= 3:
                    hand_over = True
                    pos = -1
            i += 1
        elif ch == "c":
            street_tokens[-1].append("c")
            if st == 0 and street_last_bet_to == BIG_BLIND and pos == 1:
                # SB limped to 100 -> BB still has option
                pos = 0
            else:
                street_done = True
                if st >= 3 or total_last_bet_to >= STACK_SIZE:
                    hand_over = True
                    pos = -1
            i += 1
        elif ch == "b":
            j = i + 1
            while j < n and action[j].isdigit():
                j += 1
            if j == i + 1:
                raise ValueError(f"malformed Slumbot bet token at index {i} in {action!r}")
            amt = int(action[i + 1 : j])
            street_tokens[-1].append(f"b{amt}")
            last_bet_size = amt - street_last_bet_to
            street_last_bet_to = amt
            total_last_bet_to = prev_total + amt
            last_bettor = pos
            pos = 1 - pos
            i = j
        else:
            raise ValueError(f"unexpected Slumbot action char {ch!r} at index {i} in {action!r}")

    if street_done and not hand_over and st < 3:
        _advance_street()

    # Flatten streets with '_' delimiter (matching `benchmarks.hu_bot.parse_action_history`)
    action_history: list[str] = []
    for si, toks in enumerate(street_tokens):
        if si > 0:
            action_history.append("_")
        action_history.extend(toks)

    remaining = max(0, STACK_SIZE - prev_total)
    legal_actions: list[str] = []
    raise_range: dict[str, int] | None = None
    if not hand_over and st < 4:
        facing_bet = not (
            street_last_bet_to == 0
            or (st == 0 and street_last_bet_to == BIG_BLIND and pos == 0)
        )
        if facing_bet:
            legal_actions.extend(["f", "c"])
        else:
            legal_actions.append("k")
        if street_last_bet_to < remaining:
            min_inc = max(last_bet_size, BIG_BLIND)
            min_to = min(street_last_bet_to + min_inc, remaining)
            max_to = remaining
            if min_to <= max_to and max_to > street_last_bet_to:
                legal_actions.append("b")
                raise_range = {"min": int(min_to), "max": int(max_to)}

    return {
        "st": st,
        "street": STREETS[min(st, 3)],
        "pos": -1 if hand_over else pos,
        "hand_over": hand_over,
        "prev_total": prev_total,
        "street_last_bet_to": street_last_bet_to,
        "total_last_bet_to": total_last_bet_to,
        "last_bet_size": last_bet_size,
        "last_bettor": last_bettor,
        "remaining": remaining,
        "action_history": action_history,
        "legal_actions": legal_actions,
        "raise_range": raise_range,
    }


def slumbot_to_bot_resp(
    hand_id: int,
    slum_resp: dict[str, Any],
    parsed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Translate a Slumbot API response into the exact dict format `HU200Bot.act()` expects."""
    parsed = parsed or parse_slumbot_action(str(slum_resp.get("action") or ""))
    client_pos = int(slum_resp["client_pos"])
    hero_pos = "BB" if client_pos == 0 else "SB"
    vil_pos = "SB" if client_pos == 0 else "BB"
    hole_cards = "".join(str(c) for c in (slum_resp.get("hole_cards") or []))
    board_cards = "".join(str(c) for c in (slum_resp.get("board") or []))
    return {
        "hand_id": int(hand_id),
        "game": {
            "name": "HUNL 200BB",
            "starting_stack": STACK_SIZE,
            "blinds": [SMALL_BLIND, BIG_BLIND],
        },
        "game_state": {
            "street": parsed["street"],
            "board_cards": board_cards,
            "action_history": list(parsed["action_history"]),
            "legal_actions": list(parsed["legal_actions"]),
            "raise_range": parsed["raise_range"],
            "players": [
                {"name": "Hero", "position": hero_pos, "hole_cards": hole_cards},
                {"name": "Slumbot", "position": vil_pos, "hole_cards": None},
            ],
        },
    }


def bot_act_to_slumbot_incr(act: dict[str, Any], parsed: dict[str, Any]) -> str:
    """Convert a `HU200Bot` action dict (`{'action', 'amount'}`) into a guaranteed-legal
    Slumbot `incr` string (`'f'`, `'k'`, `'c'`, or `'b<int>'`)."""
    kind = str(act.get("action") or "").lower()
    legal = parsed["legal_actions"]
    rr = parsed["raise_range"]
    if kind == "b" and "b" in legal and rr is not None:
        raw = act.get("amount")
        amt = int(round(float(raw))) if raw is not None else int(rr["min"])
        amt = max(int(rr["min"]), min(int(rr["max"]), amt))
        return f"b{amt}"
    if kind in legal and kind != "b":
        return kind
    for fb in ("k", "c", "f"):
        if fb in legal:
            return fb
    if "b" in legal and rr is not None:
        return f"b{int(rr['min'])}"
    raise ValueError(f"no legal Slumbot action available for parsed state: {parsed}")


class SlumbotAPIClient:
    """Minimal stdlib HTTP client for https://slumbot.com with retries & exponential backoff."""

    def __init__(
        self,
        api_url: str = DEFAULT_API_URL,
        username: str | None = None,
        password: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 12,
    ):
        self.api_url = api_url.rstrip("/")
        self.username = username
        self.password = password
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.token: str | None = None

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.api_url}{path}"
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "pokerface-slumbot-bench/1.0",
        }
        backoff = 1.0
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    raw = r.read().decode("utf-8")
                obj = json.loads(raw)
                if obj.get("token"):
                    self.token = str(obj["token"])
                return obj
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")[:400]
                if e.code in RETRYABLE_HTTP and attempt + 1 < self.max_retries:
                    time.sleep(min(30.0, backoff))
                    backoff *= 1.8
                    continue
                raise RuntimeError(f"Slumbot {path} HTTP {e.code}: {body}") from e
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as e:
                if attempt + 1 < self.max_retries:
                    time.sleep(min(30.0, backoff))
                    backoff *= 1.8
                    continue
                raise RuntimeError(f"Slumbot {path} network error: {e}") from e
        raise RuntimeError(f"Slumbot {path} exhausted retries")

    def login(self) -> dict[str, Any] | None:
        if not (self.username and self.password):
            return None
        resp = self._post(
            "/slumbot/api/login",
            {"username": self.username, "password": self.password},
        )
        if "error_msg" in resp:
            raise RuntimeError(f"Slumbot login failed: {resp['error_msg']}")
        return resp

    def new_hand(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.token:
            payload["token"] = self.token
        return self._post("/slumbot/api/new_hand", payload)

    def act(self, incr: str) -> dict[str, Any]:
        payload: dict[str, Any] = {"incr": incr}
        if self.token:
            payload["token"] = self.token
        return self._post("/slumbot/api/act", payload)


def run_benchmark(
    agent: Any,
    client: SlumbotAPIClient,
    num_hands: int = 20,
    out_jsonl: str | None = None,
    resume: bool = False,
    verbose: bool = True,
    max_failures: int = 15,
    hand_delay_s: float = 0.0,
) -> dict[str, Any]:
    """Play `num_hands` complete HUNL 200BB hands against Slumbot and report `bb/100 +- SE`."""
    if out_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)

    records: list[dict[str, Any]] = []
    if resume and out_jsonl and os.path.isfile(out_jsonl):
        with open(out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                t = line.strip()
                if t:
                    records.append(json.loads(t))
        if verbose:
            print(f"[slumbot] resumed {len(records)} existing hands from {out_jsonl}", flush=True)

    raw_bb: list[float] = [float(r["winnings_bb"]) for r in records if r.get("winnings_bb") is not None]
    base_bb: list[float] = [
        float(r["baseline_winnings_bb"]) for r in records if r.get("baseline_winnings_bb") is not None
    ]

    info = agent.start()
    if verbose:
        print(f"[slumbot] agent ready: {info}", flush=True)
    client.login()

    t_all = time.time()
    failures = 0
    new_hands = 0
    next_hand_id = max((int(r.get("hand_id", 0)) for r in records), default=0) + 1
    _set_keep_awake(True)
    try:
        while len(records) < num_hands:
            if failures >= max_failures:
                raise RuntimeError(f"Aborting after {failures} hand errors")
            hand_id = next_hand_id
            next_hand_id += 1
            t_hand = time.time()
            try:
                resp = client.new_hand()
                if "error_msg" in resp:
                    raise RuntimeError(f"new_hand error: {resp['error_msg']}")
                decisions: list[dict[str, Any]] = []
                steps = 0
                while "winnings" not in resp:
                    steps += 1
                    if steps > 40:
                        raise RuntimeError(f"hand {hand_id} exceeded 40 decisions: {resp}")
                    parsed = parse_slumbot_action(str(resp.get("action") or ""))
                    if parsed["hand_over"]:
                        raise RuntimeError(f"parsed hand_over without winnings: {resp}")
                    client_pos = int(resp["client_pos"])
                    if parsed["pos"] != client_pos:
                        raise RuntimeError(
                            f"turn mismatch on hand {hand_id}: client_pos={client_pos}, "
                            f"parsed_pos={parsed['pos']}, action={resp.get('action')!r}"
                        )
                    bot_resp = slumbot_to_bot_resp(hand_id, resp, parsed=parsed)
                    t_dec = time.time()
                    act = agent.act(bot_resp)
                    dec_ms = round((time.time() - t_dec) * 1000.0, 1)
                    incr = bot_act_to_slumbot_incr(act, parsed)
                    decisions.append({
                        "street": parsed["street"],
                        "action": act["action"],
                        "amount": act.get("amount"),
                        "incr": incr,
                        "ms": dec_ms,
                    })
                    resp = client.act(incr)
                    if "error_msg" in resp:
                        raise RuntimeError(
                            f"act({incr!r}) error on {parsed['street']} "
                            f"(prev_action={resp.get('old_action')!r}): {resp['error_msg']}"
                        )

                elapsed = round(time.time() - t_hand, 2)
                w_chips = float(resp["winnings"])
                w_bb = w_chips / BIG_BLIND
                b_chips = resp.get("baseline_winnings")
                b_bb = None if b_chips is None else float(b_chips) / BIG_BLIND
                raw_bb.append(w_bb)
                if b_bb is not None:
                    base_bb.append(b_bb)

                final_parsed = parse_slumbot_action(str(resp.get("action") or ""))
                client_pos = int(resp["client_pos"])
                hero_pos = "BB" if client_pos == 0 else "SB"
                hole_str = "".join(str(c) for c in (resp.get("hole_cards") or []))
                vil_str = "".join(str(c) for c in (resp.get("bot_hole_cards") or []))
                board_str = "".join(str(c) for c in (resp.get("board") or []))

                rec = {
                    "hand_id": hand_id,
                    "hero_pos": hero_pos,
                    "hole_cards": hole_str,
                    "villain_cards": vil_str or None,
                    "board_cards": board_str,
                    "street_end": final_parsed["street"],
                    "slumbot_action": str(resp.get("action") or ""),
                    "action_history": final_parsed["action_history"],
                    "decisions": decisions,
                    "winnings_bb": round(w_bb, 4),
                    "baseline_winnings_bb": None if b_bb is None else round(b_bb, 4),
                    "elapsed_s": elapsed,
                }
                records.append(rec)
                new_hands += 1
                if out_jsonl:
                    with open(out_jsonl, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                if verbose:
                    rm, rs = _mean_se_bb100(raw_bb)
                    print(
                        f"[{len(records):4d}/{num_hands}] id={hand_id:4d} {hero_pos:>3s} "
                        f"{hole_str:>4s} vs {(vil_str or '??'):>4s} brd={(board_str or '-'):10s} "
                        f"win={w_bb:+7.2f}bb ({elapsed:4.1f}s) | RAW={rm:+7.1f}+/-{rs:5.1f} bb/100",
                        flush=True,
                    )
                if hand_delay_s > 0.0:
                    time.sleep(hand_delay_s)
            except Exception as e:
                failures += 1
                print(
                    f"[slumbot fail {failures}/{max_failures}] (hand_id={hand_id}): {e}",
                    file=sys.stderr,
                    flush=True,
                )
                # Reset token if Slumbot session got stuck mid-hand
                client.token = None
                time.sleep(min(10.0, 2.0 * failures))
    finally:
        agent.close()
        _set_keep_awake(False)

    total_s = time.time() - t_all
    rm, rs = _mean_se_bb100(raw_bb)
    bm, bs = _mean_se_bb100(base_bb)
    by_pos: dict[str, dict[str, float | int]] = {}
    for pos_name in ("SB", "BB"):
        sub = [float(r["winnings_bb"]) for r in records if r.get("hero_pos") == pos_name]
        if sub:
            pm, ps = _mean_se_bb100(sub)
            by_pos[pos_name] = {"hands": len(sub), "raw_bb_per_100": round(pm, 2), "se": round(ps, 2)}

    by_street: dict[str, dict[str, float | int]] = {}
    for sname in STREETS:
        sub = [float(r["winnings_bb"]) for r in records if r.get("street_end") == sname]
        if sub:
            sm, ss = _mean_se_bb100(sub)
            by_street[sname] = {"hands": len(sub), "raw_bb_per_100": round(sm, 2), "se": round(ss, 2)}

    summary = {
        "hands_ok": len(records),
        "hands_new": new_hands,
        "hands_failed": failures,
        "total_secs": round(total_s, 2),
        "secs_per_hand": round(total_s / max(new_hands, 1), 2),
        "raw_bb_per_100": round(rm, 2),
        "raw_se_bb_per_100": round(rs, 2),
        "baseline_bb_per_100": round(bm, 2) if base_bb else None,
        "baseline_se_bb_per_100": round(bs, 2) if base_bb else None,
        "by_pos": by_pos,
        "by_street": by_street,
        "log_path": out_jsonl,
    }
    if verbose and records:
        print("\n=== Slumbot Benchmark Summary ===")
        print(f"Hands:      {summary['hands_ok']} ok / {summary['hands_failed']} failed ({summary['secs_per_hand']:.2f} s/hand)")
        print(f"Raw:        {summary['raw_bb_per_100']:+.2f} +/- {summary['raw_se_bb_per_100']:.2f} bb/100")
        for pos_name, stats in by_pos.items():
            print(f"  {pos_name:3s} ({stats['hands']:4d}h): RAW {stats['raw_bb_per_100']:+.2f} +/- {stats['se']:.2f} bb/100")
        for sname, stats in by_street.items():
            print(f"  end={sname:7s} ({stats['hands']:4d}h): RAW {stats['raw_bb_per_100']:+.2f} +/- {stats['se']:.2f} bb/100")
        if out_jsonl:
            print(f"Log file:   {out_jsonl}")
        worst = sorted(records, key=lambda r: float(r["winnings_bb"]))[:10]
        if worst:
            print("Worst 10 hands:")
            for r in worst:
                print(
                    f"  id={r['hand_id']} {r['hero_pos']} {r['hole_cards']} vs {r.get('villain_cards') or '??'} "
                    f"brd={r['board_cards'] or '-'} win={r['winnings_bb']:+.2f}bb act={r['slumbot_action']}"
                )
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run solver_v2 against Slumbot (HUNL 200BB public API).")
    ap.add_argument("--hands", type=int, default=20, help="Number of hands to play (default: 20)")
    ap.add_argument("--agent", choices=("solver_v2", "fast", "check_call", "random", "fold"), default="solver_v2")
    ap.add_argument("--blueprint", default=None, help="Path to 2-player 200bb solver_v2 blueprint")
    ap.add_argument("--buckets", default=None, help="Path to matching buckets file")
    ap.add_argument(
        "--flop-engine",
        choices=("auto", "valuenet", "gtopen", "v2"),
        default="auto",
        help="Flop solver engine: auto (TurnValueNet if present), valuenet, gtopen, or v2 (default: auto)",
    )
    ap.add_argument("--flop-ms", type=int, default=2500, help="Flop TurnValueNet/v2 budget in ms (default: 2500)")
    ap.add_argument("--carry-ms", type=int, default=1200, help="Completed-flop carry budget in ms on cache miss (default: 1200)")
    ap.add_argument("--turn-ms", type=int, default=4500, help="Turn exact_hu budget in ms (default: 4500)")
    ap.add_argument("--river-ms", type=int, default=1500, help="River exact_hu budget in ms (default: 1500)")
    ap.add_argument("--threads", type=int, default=8, help="Solver CPU threads (default: 8)")
    ap.add_argument("--seed", type=int, default=20261207, help="RNG seed for mixed-strategy sampling")
    ap.add_argument("--url", default=DEFAULT_API_URL, help="Slumbot API base URL")
    ap.add_argument("--username", default=None, help="Optional Slumbot account username")
    ap.add_argument("--password", default=None, help="Optional Slumbot account password")
    ap.add_argument("--delay", type=float, default=0.0, help="Optional pause in seconds between hands")
    ap.add_argument("--out", default=None, help="Output JSONL path (default: data/benchmarks/slumbot_<agent>_<ts>.jsonl)")
    ap.add_argument("--resume", action="store_true", help="Resume an existing --out JSONL file up to --hands")
    args = ap.parse_args(argv)

    client = SlumbotAPIClient(api_url=args.url, username=args.username, password=args.password)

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
            flop_engine="valuenet",
        )
    else:
        agent = BaselineAgent(args.agent, seed=args.seed)

    out_path = args.out
    if out_path is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(BENCH_DIR, f"slumbot_{args.agent}_{ts}.jsonl")

    run_benchmark(
        agent,
        client,
        num_hands=args.hands,
        out_jsonl=out_path,
        resume=args.resume,
        verbose=True,
        hand_delay_s=args.delay,
    )


if __name__ == "__main__":
    main()
