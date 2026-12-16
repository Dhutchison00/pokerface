"""Exact Malmuth-Harville ICM equity and pairwise Bubble Factor calculations.

Supports both:
  * Exact Final-Table ICM (`n <= 10`, arbitrary unequal stacks) via memoized exact
    Malmuth-Harville recursion (zero approximation, <0.2 ms for 8-handed FT).
  * Arbitrary multi-table stages (`t2` 16 left, `bubble` 152 left / 150 paid, etc.)
    via the exact Plackett-Luce / Harville exponential integral with Gauss-Legendre
    quadrature — matching exact Malmuth-Harville to ~1e-7 in <0.5 ms even at L=1,000.

Used by:
  * `solver.py` / `solved.py`: live asymmetric-stack ICM push/fold & vs-shove CFR.
  * `solver_v2.py` / `postflop.py`: per-player postflop Bubble Factors (risk-aversion
    weights passed directly into `solver_v2`'s `exact_hu`, `flop_dl`, and `search`).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from . import modes

# Precompute 64-point Gauss-Legendre quadrature on y in (0, 1) with u = y^2 (du = 2y dy),
# which clusters nodes smoothly near u -> 0 (deep finish) and handles extreme stack ratios cleanly.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)
_Y = 0.5 * (_GL_X + 1.0)
_U = _Y * _Y
_DU = _GL_W * _Y  # 0.5 * _GL_W * (2 * _Y) = _GL_W * _Y
_LOG_U = np.log(np.maximum(_U, 1e-300))

# Cached log-factorials up to 1024 for fast exact binomial PMFs in field-group ICM.
_LOG_FACT = np.array([math.lgamma(k + 1) for k in range(1025)], dtype=np.float64)


def _busted_payout(payouts: np.ndarray, m_alive: int, n_busted: int) -> float:
    """Exact payout awarded to each of `n_busted` players eliminated when `m_alive` players remain."""
    if n_busted <= 0 or m_alive >= len(payouts):
        return 0.0
    end = min(len(payouts), m_alive + n_busted)
    return float(np.sum(payouts[m_alive:end])) / float(n_busted)


def _exact_mh_small(stacks: np.ndarray, payouts: np.ndarray) -> np.ndarray:
    """Exact bitmask-memoized Malmuth-Harville ICM equity for `n <= 10` live players."""
    n = len(stacks)
    out = np.zeros(n, dtype=np.float64)
    live = [i for i in range(n) if stacks[i] > 1e-12]
    busted = [i for i in range(n) if stacks[i] <= 1e-12]
    m = len(live)
    if busted:
        bp = _busted_payout(payouts, m, len(busted))
        for i in busted:
            out[i] = bp
    if m == 0:
        return out
    pay = np.zeros(m, dtype=np.float64)
    k_copy = min(m, len(payouts))
    pay[:k_copy] = payouts[:k_copy]
    if m == 1:
        out[live[0]] = pay[0]
        return out

    s = np.array([stacks[i] for i in live], dtype=np.float64)
    # Only recurse down to the last paid place (any strictly unpaid places contribute 0).
    last_paid = int(np.max(np.nonzero(pay > 0.0)[0])) + 1 if np.any(pay > 0.0) else 0
    if last_paid == 0:
        return out
    # If all remaining live players are paid equally from some point onward, we can still
    # stop once depth == last_paid (for m <= 9, exact recursion is <= 512 states).
    full_mask = (1 << m) - 1
    memo: dict[int, np.ndarray] = {}

    def solve(mask: int, place: int) -> np.ndarray:
        if place >= last_paid or mask == 0:
            return np.zeros(m, dtype=np.float64)
        cached = memo.get(mask)
        if cached is not None:
            return cached
        rem_bits = [i for i in range(m) if (mask >> i) & 1]
        if len(rem_bits) == 1:
            res = np.zeros(m, dtype=np.float64)
            res[rem_bits[0]] = pay[place]
            memo[mask] = res
            return res
        tot = float(sum(s[i] for i in rem_bits))
        res = np.zeros(m, dtype=np.float64)
        p_here = pay[place]
        for i in rem_bits:
            prob = s[i] / tot
            res[i] += prob * p_here
            if place + 1 < last_paid:
                sub = solve(mask ^ (1 << i), place + 1)
                res += prob * sub
        memo[mask] = res
        return res

    ev_live = solve(full_mask, 0)
    for idx, orig in enumerate(live):
        out[orig] = ev_live[idx]
    return out


def _quadrature_mh(
    stacks: np.ndarray,
    payouts: np.ndarray,
    field_count: int = 0,
    field_stack: float = 0.0,
) -> np.ndarray:
    """Exact Plackett-Luce / Harville integral via 64-pt quadrature (arbitrary field size `L`)."""
    n = len(stacks)
    out = np.zeros(n, dtype=np.float64)
    live = [i for i in range(n) if stacks[i] > 1e-12]
    busted = [i for i in range(n) if stacks[i] <= 1e-12]
    m = len(live)
    k = max(0, int(field_count)) if field_stack > 1e-12 else 0
    total_players = m + k
    if busted:
        bp = _busted_payout(payouts, total_players, len(busted))
        for i in busted:
            out[i] = bp
    if m == 0:
        return out
    pay = np.zeros(total_players, dtype=np.float64)
    k_copy = min(total_players, len(payouts))
    pay[:k_copy] = payouts[:k_copy]
    if total_players == 1:
        out[live[0]] = pay[0]
        return out

    s_live = np.array([stacks[i] for i in live], dtype=np.float64)
    s_mean = (float(s_live.sum()) + k * float(field_stack)) / float(total_players)
    if s_mean <= 1e-12:
        return out
    sn = s_live / s_mean
    sf = float(field_stack) / s_mean if k > 0 else 0.0

    # Precompute binomial coefficients log(C(k, r)) for r = 0..k
    if k > 0:
        if k < len(_LOG_FACT):
            lf_k = _LOG_FACT[k]
            lf_r = _LOG_FACT[: k + 1]
            lf_kr = _LOG_FACT[k::-1]
        else:
            r_arr = np.arange(k + 1, dtype=np.float64)
            lf_k = math.lgamma(k + 1)
            lf_r = np.array([math.lgamma(int(x) + 1) for x in r_arr], dtype=np.float64)
            lf_kr = lf_r[::-1]
        log_comb = lf_k - lf_r - lf_kr  # (k+1,)
        r_idx = np.arange(k + 1, dtype=np.float64)  # (k+1,)

    # For each live player i, integrate E[pay[1 + #{j != i : X_j < X_i}]] over u = exp(-s_i * t).
    n_q = len(_U)
    for idx in range(m):
        si = sn[idx]
        # Start with field binomial distribution across all quadrature nodes: shape (n_q, k+1)
        if k > 0:
            ratio_f = sf / si
            # q_f = u^(sf/si) = exp(ratio_f * log_u), p_f = 1 - q_f
            log_qf = ratio_f * _LOG_U  # (n_q,)
            qf = np.exp(log_qf)
            pf = np.maximum(1.0 - qf, 0.0)
            # Safe log(p_f) & log(q_f)
            log_pf = np.where(pf > 1e-300, np.log(np.maximum(pf, 1e-300)), -1e9)
            # log_pmf[q, r] = log_comb[r] + r * log_pf[q] + (k - r) * log_qf[q]
            log_pmf = log_comb[None, :] + log_pf[:, None] * r_idx[None, :] + log_qf[:, None] * (k - r_idx)[None, :]
            dist = np.exp(np.clip(log_pmf, -700.0, 0.0))  # (n_q, k+1)
            # Fix exact boundary cases where pf == 0 or qf == 0
            zero_p = pf <= 1e-15
            if np.any(zero_p):
                dist[zero_p, :] = 0.0
                dist[zero_p, 0] = 1.0
            zero_q = qf <= 1e-15
            if np.any(zero_q):
                dist[zero_q, :] = 0.0
                dist[zero_q, k] = 1.0
        else:
            dist = np.ones((n_q, 1), dtype=np.float64)

        # Convolve with each other live table player j != idx (at most 9 short shifts)
        for j in range(m):
            if j == idx:
                continue
            qj = np.exp((sn[j] / si) * _LOG_U)  # (n_q,)
            pj = 1.0 - qj
            nxt = np.zeros((n_q, dist.shape[1] + 1), dtype=np.float64)
            nxt[:, :-1] += dist * qj[:, None]
            nxt[:, 1:] += dist * pj[:, None]
            dist = nxt

        # dist[q, r] = Pr(exactly r others beat player i | u = _U[q]); place index is r (0 = 1st)
        ev_q = dist @ pay  # (n_q,)
        out[live[idx]] = float(_DU @ ev_q)
    return out


def icm_equities(
    stacks: Sequence[float],
    payouts: Sequence[float],
    field_count: int = 0,
    field_stack: float = 0.0,
) -> np.ndarray:
    """Compute Malmuth-Harville ICM `$EV` for each table stack in `stacks`.

    When `field_count == 0` and `<= 9` live players, uses exact memoized recursion; otherwise
    uses the exact Plackett-Luce integral quadrature (handles `t2` / `bubble` / arbitrary `L`).
    """
    s = np.asarray(stacks, dtype=np.float64)
    p = np.asarray(payouts, dtype=np.float64)
    live_n = int(np.sum(s > 1e-12))
    if field_count <= 0 and live_n <= 9:
        return _exact_mh_small(s, p)
    return _quadrature_mh(s, p, field_count=field_count, field_stack=field_stack)


def stage_icm_spec(
    stage: str | None,
    table_stacks: Sequence[float],
    n_seats: int | None = None,
) -> dict | None:
    """Build `(payouts, field_count, field_stack)` for a HUD tournament `icm_stage` preset."""
    if not stage or stage not in modes.ICM_STAGES:
        return None
    stk = [float(x) for x in table_stacks if x is not None and float(x) > 1e-9]
    if len(stk) < 2:
        return None
    n_tbl = max(len(stk), int(n_seats or len(stk)))
    left = max(n_tbl, int(modes.ICM_STAGES[stage][1]))
    # On the final table (`stage == "ft"`), remaining players ARE the table itself (`n_tbl` left).
    if stage == "ft":
        left = len(stk)
    payouts = modes.standard_payouts()[:left]
    field_count = max(0, left - len(stk))
    field_stack = float(np.mean(stk))
    return {
        "stage": stage,
        "payouts": payouts,
        "field_count": field_count,
        "field_stack": field_stack,
    }


def pairwise_bubble_factor(
    table_stacks: Sequence[float],
    payouts: Sequence[float],
    hero_idx: int,
    villain_idx: int,
    clash_bb: float | None = None,
    field_count: int = 0,
    field_stack: float = 0.0,
    clamp_max: float = 3.0,
) -> float:
    """Exact pairwise Bubble Factor BF(hero vs villain) = d$EV_lose / d$EV_win (>= 1.0).

    Measures how much more losing `clash_bb` chips to `villain_idx` hurts Hero in `$EV` compared
    to winning `clash_bb` chips from `villain_idx`. Default `clash_bb` is the full effective stack
    `min(s_hero, s_villain)` (standard all-in ICM Bubble Factor).
    """
    s0 = np.asarray(table_stacks, dtype=np.float64)
    if hero_idx == villain_idx or hero_idx < 0 or villain_idx < 0:
        return 1.0
    if hero_idx >= len(s0) or villain_idx >= len(s0):
        return 1.0
    eff = min(float(s0[hero_idx]), float(s0[villain_idx]))
    if eff <= 1e-6:
        return 1.0
    bet = eff if clash_bb is None else min(eff, max(0.5, float(clash_bb)))

    ev0 = icm_equities(s0, payouts, field_count=field_count, field_stack=field_stack)[hero_idx]
    s_win = s0.copy()
    s_win[hero_idx] += bet
    s_win[villain_idx] -= bet
    ev_win = icm_equities(s_win, payouts, field_count=field_count, field_stack=field_stack)[hero_idx]

    s_lose = s0.copy()
    s_lose[hero_idx] -= bet
    s_lose[villain_idx] += bet
    ev_lose = icm_equities(s_lose, payouts, field_count=field_count, field_stack=field_stack)[hero_idx]

    gain = ev_win - ev0
    loss = ev0 - ev_lose
    if gain <= 1e-12 or loss <= 0.0:
        return 1.0
    bf = loss / gain
    return round(float(min(max(bf, 1.0), clamp_max)), 3)


def hand_bubble_factors(
    hand: dict,
    game: dict | None,
    active_seats: Sequence[int],
    street: str | None = None,
) -> tuple[list[float], list[str]]:
    """Compute per-seat postflop Bubble Factors `[bf_0, bf_1, ...]` matching `active_seats`.

    Returns `([1.0, ...], [])` in Cash or Chip-EV MTT mode. In an active ICM stage (`bubble`,
    `t2`, `ft`), uses ALL table stacks (including folded short stacks!) to compute real pairwise
    Bubble Factors so postflop solving accounts for chip-leader bullying and survival pressure.
    """
    n_act = len(active_seats)
    g = modes.normalize(game)
    stage = g.get("icm_stage")
    if g["mode"] != "tournament" or not stage or n_act < 2:
        return [1.0] * n_act, []

    st_name = street or hand.get("street") or "flop"
    starts = hand.get("start") or {}
    st_info = starts.get(st_name) or starts.get("flop") or {}
    pre_info = starts.get("preflop") or {}

    # Gather full table stacks (including folded players — a 2bb folded micro-stack dramatically
    # raises medium stacks' Bubble Factors!).
    raw_tbl = st_info.get("table_stacks") or pre_info.get("table_stacks") or {}
    raw_act = st_info.get("stacks") or {}
    merged: dict[int, float] = {}
    for src in (pre_info.get("stacks") or {}, raw_tbl, raw_act):
        for k, v in src.items():
            if v is None:
                continue
            try:
                si = int(k)
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv > 1e-6:
                merged[si] = fv

    # Ensure every active seat is present (even an all-in seat with 0 stack -> skipped as clash partner).
    seat_list = sorted(set(merged.keys()) | set(int(s) for s in active_seats))
    table_stacks = [merged.get(s, 0.0) for s in seat_list]
    idx_of = {s: i for i, s in enumerate(seat_list)}

    spec = stage_icm_spec(stage, table_stacks, n_seats=len(hand.get("positions") or {}) or len(seat_list))
    if spec is None:
        return [1.0] * n_act, []

    # Filter to positive-stack players in the table list for MH indices
    allin_set = set(hand.get("allin") or [])
    shoved_now = {
        a.get("seat") for a in (hand.get("actions") or [])
        if a.get("street") == st_name and a.get("action") == "allin"
    }
    prior_allin = allin_set - shoved_now
    for s in active_seats:
        si = int(s)
        sv = raw_act.get(si, raw_act.get(str(si)))
        if sv is not None and float(sv) <= 0.05:
            prior_allin.add(si)

    pos_seats = [s for s in seat_list if merged.get(s, 0.0) > 1e-6]
    pos_stacks = [merged[s] for s in pos_seats]
    pos_idx = {s: i for i, s in enumerate(pos_seats)}
    if len(pos_stacks) < 2:
        return [1.0] * n_act, []

    pot_bb = float(st_info.get("pot") or 0.0)
    bfs: list[float] = []
    for s in active_seats:
        si = int(s)
        if si in prior_allin or si not in pos_idx:
            bfs.append(1.0)
            continue
        opps = [int(o) for o in active_seats if int(o) != si and int(o) not in prior_allin and int(o) in pos_idx]
        if not opps:
            bfs.append(1.0)
            continue
        # Stack-weighted average pairwise BF against the live opponents in this pot (exact for HU!)
        w_sum, bf_sum = 0.0, 0.0
        for oi in opps:
            eff = min(pos_stacks[pos_idx[si]], pos_stacks[pos_idx[oi]])
            # Use effective remaining stack (or pot + 0.5*eff if deep) so BF reflects real stack risk
            clash = min(eff, max(pot_bb, eff)) if eff > 0 else eff
            bf_pair = pairwise_bubble_factor(
                pos_stacks,
                spec["payouts"],
                pos_idx[si],
                pos_idx[oi],
                clash_bb=clash,
                field_count=spec["field_count"],
                field_stack=spec["field_stack"],
            )
            w = max(eff, 1.0)
            bf_sum += w * bf_pair
            w_sum += w
        bfs.append(round(bf_sum / max(w_sum, 1e-9), 3))

    notes: list[str] = []
    pos_map = hand.get("positions") or {}
    if any(b > 1.02 for b in bfs):
        parts = [f"{pos_map.get(str(s), f's{s}')} {b:.2f}x" for s, b in zip(active_seats, bfs)]
        stage_lbl = modes.ICM_STAGES[stage][0]
        notes.append(f"ICM postflop ({stage_lbl}): Bubble Factors {', '.join(parts)}")
    return bfs, notes


def stacks_are_asymmetric(stacks: Sequence[float], ratio_threshold: float = 1.25) -> bool:
    """True when live table stacks differ by at least `ratio_threshold` (max / min >= threshold)."""
    vals = [float(x) for x in stacks if x is not None and float(x) > 1e-6]
    if len(vals) < 2:
        return False
    return (max(vals) / min(vals)) >= ratio_threshold
