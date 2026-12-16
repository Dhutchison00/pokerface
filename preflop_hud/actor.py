"""Execute HUD-recommended actions on a live poker testing table when it is the hero's turn.

Design:
  * Live turn only: refuses to act unless bright-blue live action buttons (`action_controls`) are
    detected on screen (dark-grey pre-action checkboxes are always ignored).
  * Mixed-strategy GTO sampling: draws proportionally from the solver's action frequencies.
  * Sizing: uses the ALL-IN preset for shoves, and the slider -/+ buttons (0.5 BB per click)
    against the bet-readout box (with a closed-loop verification read) for custom bet/raise sizes.
  * Coordinates: every button/slider point in `action_controls` is in capture-image pixels; adding
    `region['left']` / `region['top']` maps directly to physical screen pixels (per-monitor DPI
    aware via `capture.make_dpi_aware()`).
"""
from __future__ import annotations

import ctypes
import random
import re
import sys
import time

from . import modes
from .capture import make_dpi_aware
from .reader import _find_blue_button_rects, read_bet_box_bb
from .solver import DEFAULT_PARAMS, _size

SLIDER_STEP_BB = 0.5
MAX_SLIDER_STEPS = 40      # safety cap (±20 BB per pass)
POSTFLOP_REFINE_WAIT_S = 3.0
PREFLOP_SOLVE_WAIT_S = 3.0

_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")


def round_half_bb(x: float) -> float:
    return round(float(x) * 2.0) / 2.0


def preflop_raise_size_bb(spot: dict, game: dict | None) -> float:
    """Target preflop raise-to size in BB matching the HUD solver's tree parameters, rounded to 0.5 BB."""
    params = dict(DEFAULT_PARAMS, **modes.solver_params(game))
    t = spot.get("type")
    pos = spot.get("hero_pos") or ""
    eff = float(spot.get("eff_bb") or 40.0)
    n_players = int(spot.get("n_players") or 8)
    villain_bet = float((spot.get("villain") or {}).get("bet") or 0.0)
    limpers = spot.get("limpers") or []
    raises = spot.get("raises") or []

    if t == "RFI":
        if pos == "SB" and n_players > 2:
            raw = _size(params["sb_open_size"], eff)
        else:
            raw = _size(params["open_size"], eff)
    elif t == "LIMPED":
        raw = float(params["bb_iso"]) + max(0, len(limpers) - 1) * 1.0
    elif t == "VS_OPEN":
        mult = float(params["threebet_oop"] if pos in ("SB", "BB") else params["threebet_ip"])
        base = villain_bet if villain_bet > 1.0 else 2.5
        callers = max(0, len(raises) - 1) + len(limpers)
        raw = base * mult + callers * base * 0.5
    elif t == "VS_3BET":
        base = villain_bet if villain_bet > 2.0 else 7.5
        raw = base * 2.5
    else:
        raw = max(2.0, villain_bet * 2.5) if villain_bet > 0 else 2.5

    return max(2.0, round_half_bb(raw))


def _weighted_pick(items: list[tuple[float, object]], rng: random.Random):
    pos = [(w, x) for w, x in items if w > 0]
    if not pos:
        return None
    total = sum(w for w, _ in pos)
    r = rng.random() * total
    acc = 0.0
    for w, x in pos:
        acc += w
        if r <= acc:
            return x
    return pos[-1][1]


def choose_action(
    spot: dict,
    chart: dict | None,
    hero: dict | None,
    game: dict | None,
    *,
    rng: random.Random | None = None,
    wait_elapsed: float = 0.0,
) -> dict | None:
    """Choose an action proportionally to solver frequencies for preflop or postflop.

    Returns:
      * None if no actionable decision exists (e.g. WAITING, UNKNOWN, unsupported postflop spot)
      * {"wait": True, "reason": ...} while a live solve is still running
      * {"action": "fold"|"check"|"call"|"bet"|"raise"|"allin", "target_bb": float|None,
         "label": str, "freq": float, "summary": str, "street": str}
    """
    if not spot or not chart:
        return None
    rng = rng or random.Random()
    stype = spot.get("type")
    hero_total = float(spot.get("hero_total") or (spot.get("hero") or {}).get("total") or 0.0)

    # ------------------------------------------------------------ Postflop
    if stype == "POSTFLOP":
        pf = chart.get("postflop") or {}
        status = pf.get("status")
        pa = pf.get("advice")
        if status in ("solving", "waiting", "starting", "building"):
            return {"wait": True, "reason": pf.get("message") or f"postflop {status}"}
        if status != "ready" or not pa or not pa.get("actions"):
            return None
        if pf.get("refining"):
            secs = float((pf.get("progress") or {}).get("secs") or 0.0)
            if secs < POSTFLOP_REFINE_WAIT_S:
                return {"wait": True, "reason": "refining postflop solve"}
        rows = [r for r in pa["actions"] if float(r.get("freq") or 0.0) > 0.0]
        if not rows:
            return None
        chosen = _weighted_pick([(float(r["freq"]), r) for r in rows], rng)
        if chosen is None:
            return None
        lbl = str(chosen.get("label") or "")
        kind = str(chosen.get("kind") or "").lower()
        target_bb = None
        if lbl.lower().startswith("all-in"):
            act = "allin"
        elif kind in ("fold", "check", "call"):
            act = kind
        elif kind in ("bet", "raise"):
            act = kind
            m = _NUM_RE.search(lbl)
            if m:
                target_bb = round_half_bb(float(m.group(1)))
                if hero_total > 0 and target_bb >= hero_total - 0.5:
                    act, target_bb = "allin", None
        else:
            return None
        mix = " / ".join(f"{r['label']} {round(float(r['freq']) * 100)}%"
                         for r in sorted(rows, key=lambda x: -float(x["freq"])) if float(r["freq"]) >= 0.01)
        return {
            "action": act,
            "target_bb": target_bb,
            "label": lbl or act.title(),
            "freq": float(chosen["freq"]),
            "summary": f"{lbl} ({mix})",
            "street": str(spot.get("street") or "postflop"),
        }

    # ------------------------------------------------------------ Preflop
    if stype not in ("RFI", "VS_OPEN", "VS_3BET", "VS_SHOVE", "LIMPED"):
        return None
    if chart.get("pending_solver") and wait_elapsed < PREFLOP_SOLVE_WAIT_S:
        return {"wait": True, "reason": "waiting for preflop solver"}
    if not hero or not hero.get("freqs") or not chart.get("freqs"):
        return None
    freqs = {k: float(v) for k, v in hero["freqs"].items() if float(v) > 0.0}
    if not freqs:
        return None
    act = _weighted_pick([(v, k) for k, v in freqs.items()], rng)
    if act is None:
        return None
    target_bb = None
    if act == "raise":
        target_bb = preflop_raise_size_bb(spot, game)
        if hero_total > 0 and target_bb >= hero_total * 0.90:
            act, target_bb = "allin", None
    lbl = f"Raise {target_bb:g} BB" if act == "raise" and target_bb is not None else act.title()
    mix = " / ".join(f"{k} {round(v * 100)}%" for k, v in sorted(freqs.items(), key=lambda x: -x[1]) if v >= 0.01)
    return {
        "action": act,
        "target_bb": target_bb,
        "label": lbl,
        "freq": freqs.get(act, 0.0),
        "summary": f"{lbl} ({mix})",
        "street": "preflop",
    }


def plan_clicks(decision: dict, controls: dict | None, current_bb: float | None = None) -> dict:
    """Plan the exact click sequence in capture-image coordinates for a chosen decision."""
    if not controls or not controls.get("buttons"):
        return {"ok": False, "reason": "no live blue action buttons"}
    buttons = controls["buttons"]
    slider = controls.get("slider")
    act = decision["action"]
    target_bb = decision.get("target_bb")

    # Never fold when a free check is available
    if act == "fold" and "check" in buttons:
        act = "check"

    if act == "fold":
        b = buttons.get("fold")
        if not b:
            return {"ok": False, "reason": "fold button not found"}
        return {"ok": True, "action": "fold", "target_bb": None,
                "steps": [{"op": "click", "target": "fold", "xy": b["center"]}],
                "confirm": b["center"]}

    if act == "check":
        b = buttons.get("check") or buttons.get("call")
        if not b:
            return {"ok": False, "reason": "check button not found"}
        return {"ok": True, "action": b["kind"], "target_bb": None,
                "steps": [{"op": "click", "target": b["kind"], "xy": b["center"]}],
                "confirm": b["center"]}

    if act == "call":
        b = buttons.get("call") or buttons.get("check") or buttons.get("allin")
        if not b:
            return {"ok": False, "reason": "call button not found"}
        return {"ok": True, "action": b["kind"], "target_bb": None,
                "steps": [{"op": "click", "target": b["kind"], "xy": b["center"]}],
                "confirm": b["center"]}

    if act == "allin":
        if "allin" in buttons:
            b = buttons["allin"]
            return {"ok": True, "action": "allin", "target_bb": None,
                    "steps": [{"op": "click", "target": "allin", "xy": b["center"]}],
                    "confirm": b["center"]}
        confirm = buttons.get("raise") or buttons.get("bet")
        if confirm and slider and slider.get("allin"):
            return {
                "ok": True, "action": "allin", "target_bb": None,
                "steps": [
                    {"op": "click", "target": "preset_allin", "xy": slider["allin"]},
                    {"op": "click", "target": confirm["kind"], "xy": confirm["center"]},
                ],
                "confirm": confirm["center"],
            }
        # Facing an all-in shove where only Fold + Call exist (calling puts hero all-in)
        if "call" in buttons:
            b = buttons["call"]
            return {"ok": True, "action": "call", "target_bb": None,
                    "steps": [{"op": "click", "target": "call", "xy": b["center"]}],
                    "confirm": b["center"]}
        return {"ok": False, "reason": "no all-in or raise button available"}

    if act in ("bet", "raise"):
        confirm = buttons.get(act) or buttons.get("raise") or buttons.get("bet")
        if not confirm:
            if "allin" in buttons:
                b = buttons["allin"]
                return {"ok": True, "action": "allin", "target_bb": None,
                        "steps": [{"op": "click", "target": "allin", "xy": b["center"]}],
                        "confirm": b["center"]}
            return {"ok": False, "reason": f"no {act} button available"}
        steps = []
        delta_steps = 0
        cur = current_bb if current_bb is not None else (slider.get("current_bb") if slider else None)
        if cur is None:
            cur = confirm.get("amount")
        step_bb = float((slider or {}).get("step_bb") or SLIDER_STEP_BB)
        if target_bb is not None and cur is not None and slider:
            delta_steps = int(round((float(target_bb) - float(cur)) / step_bb))
            delta_steps = max(-MAX_SLIDER_STEPS, min(MAX_SLIDER_STEPS, delta_steps))
            if delta_steps > 0 and slider.get("plus"):
                for _ in range(delta_steps):
                    steps.append({"op": "click", "target": "slider_plus", "xy": slider["plus"]})
            elif delta_steps < 0 and slider.get("minus"):
                for _ in range(-delta_steps):
                    steps.append({"op": "click", "target": "slider_minus", "xy": slider["minus"]})
        steps.append({"op": "click", "target": confirm["kind"], "xy": confirm["center"]})
        return {
            "ok": True, "action": confirm["kind"], "target_bb": target_bb,
            "current_bb": cur, "slider_delta_steps": delta_steps,
            "steps": steps, "confirm": confirm["center"],
        }

    return {"ok": False, "reason": f"unknown action {act!r}"}


# ----------------------------------------------------------------- Win32 mouse clicker
class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]


def win32_click(screen_x: int, screen_y: int, hold_s: float = 0.025) -> None:
    """Move cursor to physical pixel (screen_x, screen_y) and send a left mouse click."""
    if sys.platform != "win32":
        raise RuntimeError("win32_click is only supported on Windows")
    make_dpi_aware()
    user32 = ctypes.windll.user32
    user32.SetCursorPos(int(screen_x), int(screen_y))
    time.sleep(0.02)
    extra = ctypes.c_ulong(0)
    down = _INPUT(type=0, union=_INPUT_UNION(mi=_MOUSEINPUT(0, 0, 0, 0x0002, 0, ctypes.pointer(extra))))
    up = _INPUT(type=0, union=_INPUT_UNION(mi=_MOUSEINPUT(0, 0, 0, 0x0004, 0, ctypes.pointer(extra))))
    user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT))
    time.sleep(hold_s)
    user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT))


def execute_decision(
    decision: dict,
    controls: dict | None,
    region: dict,
    *,
    click_fn=None,
    grab_fn=None,
    felt=None,
    bb: float | None = None,
    unit: str = "BB",
    should_continue=None,
    step_delay: float = 0.055,
    confirm_delay: float = 0.14,
) -> dict:
    """Execute a chosen decision on screen with closed-loop bet-box verification for slider sizing."""
    if not region:
        return {"ok": False, "reason": "no capture region"}
    click = click_fn or win32_click
    cont = should_continue or (lambda: True)
    ox, oy = float(region["left"]), float(region["top"])

    def _screen_pt(xy):
        return int(round(ox + xy[0])), int(round(oy + xy[1]))

    def _do_click(xy):
        if not cont():
            return False
        sx, sy = _screen_pt(xy)
        click(sx, sy)
        return True

    slider = (controls or {}).get("slider")
    cur_bb = slider.get("current_bb") if slider else None
    if cur_bb is None and decision["action"] in ("bet", "raise") and slider and grab_fn is not None:
        cur_bb = read_bet_box_bb(grab_fn(), slider.get("bet_box"), bb, unit)

    plan = plan_clicks(decision, controls, current_bb=cur_bb)
    if not plan["ok"]:
        return plan

    clicks_done = 0
    steps = plan["steps"]
    pre_steps, confirm_step = steps[:-1], steps[-1]

    # 1. Execute preset or slider -/+ clicks
    for stp in pre_steps:
        if not _do_click(stp["xy"]):
            return {"ok": False, "aborted": True, "reason": "aborted before confirm", "clicks": clicks_done}
        clicks_done += 1
        time.sleep(confirm_delay if stp["target"] == "preset_allin" else step_delay)

    actual_bb = cur_bb
    # 2. Closed-loop bet-box verification after slider -/+ clicks (up to 1 correction pass)
    if (decision["action"] in ("bet", "raise") and decision.get("target_bb") is not None
            and slider and slider.get("bet_box") and grab_fn is not None and pre_steps):
        time.sleep(confirm_delay)
        if not cont():
            return {"ok": False, "aborted": True, "reason": "aborted during verify", "clicks": clicks_done}
        frame = grab_fn()
        if frame is not None:
            # Verify live blue buttons are still up before correcting/confirming
            if felt is not None and not _blue_buttons_visible(frame, felt, min_buttons=1):
                return {"ok": False, "aborted": True, "reason": "hero turn ended before confirm", "clicks": clicks_done}
            actual_bb = read_bet_box_bb(frame, slider["bet_box"], bb, unit)
            step_bb = float(slider.get("step_bb") or SLIDER_STEP_BB)
            if actual_bb is not None and abs(actual_bb - float(decision["target_bb"])) >= step_bb * 0.75:
                # Only retry if the slider actually moved (not clamped at stack min/max)
                if cur_bb is None or abs(actual_bb - cur_bb) >= 0.25:
                    corr = int(round((float(decision["target_bb"]) - actual_bb) / step_bb))
                    corr = max(-10, min(10, corr))
                    btn_pt = slider["plus"] if corr > 0 else slider["minus"]
                    for _ in range(abs(corr)):
                        if not _do_click(btn_pt):
                            return {"ok": False, "aborted": True, "reason": "aborted during correction",
                                    "clicks": clicks_done}
                        clicks_done += 1
                        time.sleep(step_delay)
                    time.sleep(confirm_delay)
                    frame2 = grab_fn()
                    if frame2 is not None:
                        v2 = read_bet_box_bb(frame2, slider["bet_box"], bb, unit)
                        if v2 is not None:
                            actual_bb = v2

    # 3. Final live-turn guard before clicking the confirm button
    if pre_steps and grab_fn is not None and felt is not None:
        if not _blue_buttons_visible(grab_fn(), felt, min_buttons=1):
            return {"ok": False, "aborted": True, "reason": "hero turn ended before confirm", "clicks": clicks_done}

    if not _do_click(confirm_step["xy"]):
        return {"ok": False, "aborted": True, "reason": "aborted before confirm", "clicks": clicks_done}
    clicks_done += 1

    return {
        "ok": True,
        "action": plan["action"],
        "target_bb": plan.get("target_bb"),
        "actual_bb": actual_bb,
        "clicks": clicks_done,
        "summary": decision.get("summary") or plan["action"],
    }


def _blue_buttons_visible(img, felt, min_buttons: int = 2) -> bool:
    """Fast pixel-only check (no OCR) that live blue action buttons are still on screen."""
    return len(_find_blue_button_rects(img, felt)) >= min_buttons
