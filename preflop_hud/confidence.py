"""How far to trust the suggestion on screen, as one of a few levels the page shows large.

    solved    a converged solve of this spot with nothing assumed: a postflop solve within
              SOLVED_PCT of the pot of equilibrium, a GTOpen heads-up preflop chart, a live
              jam/fold equilibrium with the real stacks
    caution   a solve, but with a known gap. Every reason is listed: still refining, a bet mapped
              to another size, assumed ranges, 4+ way approximated continuations, a rare preflop
              line, the HUD's own solver (whose flops are a model), a hand that rarely gets here...
    estimate  no solve of this spot: the approximate preflop model, or equity only after the flop
    pending   a solve is running and there is nothing to show yet
    yours     the user's own range file

rate() reads only what a chart already says about itself (its source, its notes, the solver's
progress), so it holds for any chart the HUD publishes. A note on a chart is always a caveat:
whoever built the chart wrote it because something about the spot didn't match the solve.
"""
from __future__ import annotations

import re

SOLVED_PCT = 0.5        # postflop: at most this far from equilibrium, in % of the pot, to count as solved
VALUENET_SOLVED_PCT = 1.5  # TurnValueNet 1-street HU Flop DCFR+ threshold (% of pot)
V2_MIN_ITERS = 50_000   # solver_v2: minimum MCCFR iterations for a converged 2-3 way live solve
OFF_DEPTH = 0.15        # preflop: a chart solved for stacks more than this far from the real ones

LABELS = {"solved": "Solved", "caution": "Caution", "estimate": "Estimate", "pending": "Solving",
          "yours": "Your ranges"}


def _out(level, detail, reasons=()):
    return {"level": level, "label": LABELS[level], "detail": detail, "reasons": [r for r in reasons if r]}


def _split(note):
    """A chart's note can hold several sentences joined with ". ": one reason each."""
    return [p.strip() for p in str(note).split(". ") if p.strip()] if note else []


def _fmt_iters(n):
    n = int(n or 0)
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M iters"
    if n >= 10_000:
        return f"{n // 1000:,}k iters"
    return f"{n:,} iters"


def _postflop(chart, pf):
    status, adv = pf.get("status"), pf.get("advice")
    pr = pf.get("progress") or {}
    pct = pr.get("exploit_pct")
    is_v2 = pr.get("engine") == "solver_v2"
    if adv:
        reasons = []
        solved_detail = None
        # (the key words first: beside the level there is often room for only a few)
        if pct is None:
            if is_v2:
                it = int(pr.get("iteration") or 0)
                secs = pr.get("secs")
                n_p = int(pr.get("n_players") or 0)
                st = pr.get("street") or ""
                has_bp = bool(pr.get("has_blueprint"))
                it_txt = _fmt_iters(it) if it else "live search"
                sec_txt = f" in {secs:g}s" if secs is not None else ""
                way_txt = f"{n_p}-way" if n_p > 2 else "HU"
                bp_iters = int(pr.get("blueprint_iters") or 0)
                if bp_iters >= 1_000_000_000:
                    bp_tag = f"{bp_iters / 1e9:g}B"
                elif bp_iters >= 1_000_000:
                    bp_tag = f"{bp_iters // 1_000_000}M"
                else:
                    bp_tag = "5B"
                bp_prof = " Exploit" if pr.get("blueprint_profile") == "exploit" else ""
                if st == "river" and it >= V2_MIN_ITERS:
                    solved_detail = f"solver_v2 · {way_txt} river ({it_txt}{sec_txt}) · high confidence"
                elif has_bp and n_p <= 3 and it >= V2_MIN_ITERS:
                    st_txt = f" {st}" if st else ""
                    solved_detail = f"solver_v2 · {way_txt}{st_txt} ({it_txt}{sec_txt}) · {bp_tag}{bp_prof} blueprint"
                elif n_p >= 4:
                    reasons.append(f"solver_v2 {way_txt} search ({it_txt}{sec_txt}; 4+ way continuations approximated)")
                elif not has_bp:
                    reasons.append(f"solver_v2 search without blueprint continuations ({it_txt}{sec_txt})")
                else:
                    reasons.append(f"solver_v2 search stopped early ({it_txt}{sec_txt})")
            else:
                reasons.append("the solver didn't report how close to equilibrium this is")
        elif pf.get("refining"):
            # the advice on screen is the first, rougher answer until the refined one replaces it; the
            # percentage is the running solve's, so a low number here doesn't make this advice solved
            reasons.append(f"refining: this is the first answer, the solve is at {float(pct):.1f}% of the pot "
                           f"(solved is {SOLVED_PCT:g}%)")
        elif float(pct) > (VALUENET_SOLVED_PCT if (is_v2 and pr.get("turn_valuenet")) else SOLVED_PCT):
            bar = VALUENET_SOLVED_PCT if (is_v2 and pr.get("turn_valuenet")) else SOLVED_PCT
            reasons.append(f"{float(pct):.1f}% of the pot from equilibrium (solved is {bar:g}%): "
                           "the solve stopped short")
        else:
            if is_v2 and pr.get("turn_valuenet"):
                solved_detail = f"{float(pct):.2f}% of the pot from equilibrium · solver_v2 TurnValueNet"
            elif is_v2 and pr.get("exact_hu"):
                solved_detail = f"{float(pct):.2f}% of the pot from equilibrium · solver_v2 exact CFR+"
            else:
                solved_detail = f"{float(pct):.2f}% of the pot from equilibrium"
        if pf.get("message"):
            reasons.append(pf["message"])           # e.g. re-solving with the bet size really used
        reasons += list(pf.get("notes") or [])
        if "HUD solver" in (pf.get("ranges") or ""):
            # a solve is only as good as the ranges it starts from
            reasons.append("preflop ranges from the HUD's own solver (modelled flops), not a GTOpen chart")
        if not reasons:
            return _out("solved", solved_detail)
        return _out("caution", reasons[0], reasons)
    if status == "solving":
        return _out("pending", pf.get("message") or "solving…")
    if status == "equity" or (pf.get("equity") or {}).get("equity") is not None:
        reasons = [pf.get("message") or "no solved strategy for this spot"] + list(pf.get("notes") or [])
        return _out("estimate", "equity only: no solved strategy for this spot", reasons)
    return None                                     # waiting, unsupported, error: no suggestion to rate


def rate(chart, hero=None, spot=None):
    """The confidence in the chart's suggestion: {"level", "label", "detail", "reasons"}, or None
    when there is no suggestion on screen (no decision, waiting for another player).
    hero: the hero's entry for this chart; spot: the spot it answers (for the real stack depth)."""
    if not chart:
        return None
    pf = chart.get("postflop")
    if pf:
        return _postflop(chart, pf)
    freqs = chart.get("freqs")
    if freqs is None or len(freqs) == 0:
        return None
    notes = _split(chart.get("note"))
    if chart.get("override"):
        return _out("yours", "from your range file", notes)
    if not chart.get("solver"):
        # the approximate model: also what fills in while a missing solution is computed
        detail = "solving this spot: the approximate model meanwhile" if chart.get("pending_solver") \
            else "approximate model: this spot has no solved chart"
        return _out("estimate", detail, notes or [chart.get("method")])
    if chart.get("multiway") and (spot or {}).get("hero_pos") == "BB" and chart.get("source") != "solver_v2":
        # measured on the exports: with a caller in, the big blind folds 0-1% of hands at every depth
        # (32-44% heads-up). The solve is real, its answer here isn't usable
        return _out("estimate", "big blind, multiway: this chart almost never folds",
                    ["Big blind in a multiway pot: GTOpen prices these flops at raw equity, so the chart calls "
                     "with nearly everything (it folds 0-1% of hands). Don't go by its calls"] + notes)
    reasons = list(notes)
    method = chart.get("method") or ""
    if chart.get("source") == "preflop_lib":
        detail = "Exact Preflop Library · multi-sizing GPU solve"
    elif chart.get("source") == "solver_v2":
        detail = ("solver_v2 Exploit blueprint · preflop & multiway"
                  if chart.get("profile") == "exploit"
                  else "solver_v2 blueprint · multiway postflop played out")
    elif chart.get("source") == "gtopen":
        detail = "GTOpen chart for this spot"
    elif "jam/fold equilibrium" in method:
        detail = "jam/fold equilibrium with the real stacks"
    else:
        detail = "the HUD's own solver"
        reasons.append("modelled flops: the HUD's own solver scores pots that see a flop with a hand-tuned "
                       "model, not a solve")
    # the grid has equal stacks at set depths: far from the real effective stack is a different spot
    solved_for = re.search(r"equal (\d+(?:\.\d+)?)bb stacks", method)
    eff = (spot or {}).get("eff_bb")
    if solved_for and eff:
        grid = float(solved_for.group(1))
        if abs(eff - grid) / grid > OFF_DEPTH:
            reasons.append(f"solved for {grid:g}bb stacks, the nearest depth there is: this is {eff:g}bb")
    if hero and hero.get("unreached"):
        reasons.append("your hand rarely reaches this spot: its frequencies are unreliable, go by EV")
    if hero and hero.get("suit_unsure"):
        reasons.append("suits unclear: your hand is assumed offsuit")
    if reasons:
        return _out("caution", reasons[0], reasons)
    return _out("solved", detail)
