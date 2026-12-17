"""Map a detected spot onto the preflop solver.

* Short-stack jam/fold spots are solved live (CFR, ~0.5 s) with the real stacks.
* Everything else is looked up in the precomputed grid (equal stacks, nearest
  stack depth).  Missing grid points are solved in the background and the
  caller falls back to the approximate model meanwhile.
"""
from __future__ import annotations

import os
import numpy as np

from . import icm
from . import lines as L
from . import modes
from .cards import COMBO_WEIGHTS as W
from .solver import SolverStore, live_jamfold, node_export, DEFAULT_PARAMS, _size
from .spot import POSITION_NAMES

ACTION_ORDER = ["allin", "raise", "call", "check", "fold"]
LIVE_RFI_MAX = 9.5          # below this effective stack: pure jam/fold with real stacks
LIVE_VS_JAM_MAX = 20.0      # first-in jams up to this size: solved live with real stacks
LIVE_ICM_RFI_MAX = 15.0     # asymmetric-stack ICM RFI up to this depth: live Malmuth-Harville CFR
LIVE_ICM_VS_JAM_MAX = 25.0  # asymmetric-stack ICM vs first-in jam up to this depth: live ICM CFR
REACH_MIN = 0.02        # hands reaching a node less often than this are shown empty
# A GTOpen line (lines.py) is shown as a chart only when the solver plays it often enough for the
# node to be converged. Judged here, not at export, so the bar can move without a new solve.
# Measured on the 8-handed 60bb export: 2,177 lines happen at least once in 100,000 hands (GTOpen's
# own mark for "not converged" below that), 1,859 of them without a play made under 1% of the time.
LINE_MIN_PROB = 1e-5    # the whole line: at least this share of hands...
LINE_MIN_STEP = 0.01    # ...and its least likely play made at least this often, or no chart
LINE_SURE_PROB = 1e-4   # below either of these the chart is shown with a caution
LINE_SURE_STEP = 0.02
# Said on every chart for a pot with three or more players. GTOpen's own description of its model;
# what it does to the charts was seen on the 60bb export: the BB folds 50% to a UTG open heads-up
# and 1.4% once the HJ has called.
MULTIWAY_NOTE = ("Multiway pot: GTOpen prices flops with 3 or more players at raw equity, with no postflop "
                 "play, so calling ranges come out too wide, the blinds' most of all")
V2_FOURPLUS_NOTE = ("4+ way pot: solver_v2 blueprint plays out up to 3-way postflop; 4+ way flops are "
                    "priced by showdown equity")
EXPLOIT_PREFLOP_NOTE = "Exploit profile: no exploit preflop chart installed for this spot yet, showing GTO"
ICM_EXPLOIT_PREFLOP_NOTE = "ICM stage active: preflop uses ICM equilibrium chart (Exploit preflop is Chip EV)"


def _is_exploit_v2(chart) -> bool:
    if chart is None:
        return False
    m = getattr(chart, "meta", None) or {}
    if str(m.get("profile") or "").lower() in ("exploit", "soft_pool", "limp_station", "station"):
        return True
    p = os.path.basename(getattr(chart, "path", "") or "").lower()
    return any(tok in p for tok in ("exploit", "soft_pool", "limp_station"))


def _v2_max_postflop(chart) -> int:
    """Return max postflop players natively solved by a `solver_v2` preflop chart (5 for `_5w`)."""
    if chart is None:
        return 3
    m = getattr(chart, "meta", None) or {}
    if m.get("max_postflop"):
        return int(m["max_postflop"])
    n_p = int(m.get("n") or 8)
    fn = os.path.basename(getattr(chart, "path", "") or "").lower()
    if "_5w" in fn or "5w_" in fn:
        return min(n_p, 5)
    if n_p <= 4:
        return n_p
    return 3


def _join_notes(*parts):
    out = []
    for p in parts:
        if p and p not in out:
            out.append(p)
    return ". ".join(out) or None

SPOT_LABEL = {"RFI": "first in", "VS_OPEN": "vs open", "VS_SHOVE": "vs all-in", "VS_3BET": "vs 3-bet",
              "LIMPED": "vs limp"}


def _chart_from_node(d, title, method, note=None, source="hud"):
    """d: actions, strategy (A, 169), reach (169,), and ev (A, 169) or None (GTOpen exports none)."""
    acts = d["actions"]
    strat = np.asarray(d["strategy"], float)        # (A, 169)
    reach = np.asarray(d["reach"], float)           # (169,)
    keys = [a for a in ACTION_ORDER if a in acts]
    idx = [acts.index(a) for a in keys]
    freqs = strat[idx].T.copy()                     # (169, A')
    unreached = reach < REACH_MIN
    freqs[freqs < 0.01] = 0
    freqs = freqs / np.maximum(freqs.sum(1, keepdims=True), 1e-9)
    shown = np.where(unreached[:, None], 0, freqs)
    w = W * reach * (~unreached)
    tot = max(w.sum(), 1e-9)
    pct = {a: round(float((freqs[:, i] * w).sum() / tot * 100), 1) for i, a in enumerate(keys)}
    chart = {"title": title, "method": method, "approx": False, "solver": True, "source": source, "note": note,
             "actions": keys, "freqs": np.round(shown, 3).tolist(),
             "freqs_raw": np.round(freqs, 3).tolist(), "ev": None,
             "unreached": unreached.tolist(), "pct": pct}
    if d.get("ev") is not None:
        evs = np.asarray(d["ev"], float)[idx].T     # (169, A')
        chart["ev"] = np.round((evs * freqs).sum(1), 2).tolist()
        chart["ev_actions"] = np.round(evs, 2).tolist()
    return chart


class SolvedCharts:
    def __init__(self, iters=1500, gtopen_dir=None, v2_dir=None, preflop_lib_dir=None):
        from .gtopen import GtopenStore, OUT_DIR
        from .preflop_library import ExactPreflopLibrary
        from .solver_v2 import SolverV2ChartStore
        self.iters = iters
        self.stores = {}                                    # HUD solver cache per mode tag
        self.store = self._store(None)                      # tournament chip EV
        self.gtopen = GtopenStore(gtopen_dir or OUT_DIR)   # precomputed GTOpen charts
        self.v2_charts = SolverV2ChartStore(v2_dir)         # solver_v2 multiway preflop charts
        # Isolate preflop_lib when a caller passes a custom `gtopen_dir` (e.g. unit tests using a tmp dir).
        lib_dir = preflop_lib_dir if preflop_lib_dir is not None else (gtopen_dir if gtopen_dir is not None else None)
        self.preflop_lib = ExactPreflopLibrary(lib_dir)     # M3 exact GPU multi-sizing preflop library

    def _lib_eligible(self, n, eff, dead, game):
        """Return `(ok, rake_pct, rake_cap)` if `ExactPreflopLibrary` covers `(n, eff, dead, game)`."""
        if game.get("icm_stage") is not None:
            return False, 0.0, 0.0
        if float(dead or 0.0) > 0.25:
            return False, 0.0, 0.0
        if eff is None or float(eff) < 20.0:
            return False, 0.0, 0.0
        rp = float(game.get("rake_pct") or 0.0) if game.get("mode") == "cash" else 0.0
        rc = float(game.get("rake_cap") or 0.0) if game.get("mode") == "cash" else 0.0
        if not self.preflop_lib.has_tables(int(n), rp, rc):
            return False, 0.0, 0.0
        sel = self.preflop_lib._select_tables(int(n), float(eff), rp, rc)
        if not sel:
            return False, 0.0, 0.0
        min_st = min(t.stack_bb for t, _ in sel)
        if float(eff) < 0.6 * min_st:
            return False, 0.0, 0.0
        return True, rp, rc

    @staticmethod
    def _spot_to_pre_steps(spot):
        """Convert a HUD `spot` dict into `(pre_steps, high_bet_bb)` for `ExactPreflopLibrary.query`."""
        line = spot["line"] if "line" in spot else L.from_frame(spot)
        if line is None:
            t = spot.get("type")
            hp = spot.get("hero_pos")
            n = int(spot.get("n_players") or 0)
            v = spot.get("villain") or {}
            vp = v.get("pos")
            sb = "BTN" if n == 2 else "SB"
            if t == "RFI":
                line = []
            elif t == "LIMPED" and hp == "BB":
                line = [(sb, "c")]
            elif t == "VS_OPEN" and vp:
                hero_bet = float((spot.get("hero") or {}).get("bet") or 0.0)
                if hp == sb and vp == "BB" and abs(hero_bet - 1.0) < 0.05:
                    line = [(sb, "c"), ("BB", "r")]
                else:
                    line = [(vp, "r")]
            elif t == "VS_3BET" and hp and vp:
                line = [(hp, "r"), (vp, "r")]
            elif t == "VS_SHOVE" and vp:
                line = [(hp, "r"), (vp, "j")] if (spot.get("hero_opened") and hp) else [(vp, "j")]
            else:
                return None, None
        eff = float(spot.get("eff_bb") or 100.0)
        bet_by_pos = {}
        for p in (spot.get("limpers") or []):
            if p.get("pos"):
                bet_by_pos[p["pos"]] = float(p.get("bet") or 1.0)
        for p in (spot.get("raises") or []):
            if p.get("pos") and p.get("bet"):
                bet_by_pos[p["pos"]] = float(p["bet"])
        v = spot.get("villain") or {}
        if v.get("pos") and v.get("bet"):
            bet_by_pos[v["pos"]] = float(v["bet"])
        hero = spot.get("hero") or {}
        if spot.get("hero_pos") and hero.get("bet"):
            bet_by_pos.setdefault(spot["hero_pos"], float(hero["bet"]))

        # Track last index of each position in `line` so observed `bet_by_pos` attaches to their
        # latest bet/raise while earlier raises in a 3-bet/4-bet sequence use realistic defaults.
        last_idx = {}
        for i, (pos, k) in enumerate(line):
            if k in ("r", "j"):
                last_idx[pos] = i

        pre_steps = []
        level = 1.0
        high_bet = None
        for i, (pos, kind) in enumerate(line):
            if kind == "c":
                amt = level
            elif kind == "j":
                amt = bet_by_pos.get(pos, eff) if last_idx.get(pos) == i else eff
                level = max(level, amt)
                high_bet = level
            elif kind == "r":
                if last_idx.get(pos) == i and pos in bet_by_pos and bet_by_pos[pos] > level:
                    amt = bet_by_pos[pos]
                else:
                    amt = 2.5 if level <= 1.01 else round(level * (3.2 if level <= 4.0 else 2.5), 2)
                level = max(level, amt)
                high_bet = level
            else:
                continue
            pre_steps.append((pos, kind, float(amt)))
        return pre_steps, high_bet

    def _lib_chart(self, spot, game, title, multi=False):
        """Query `ExactPreflopLibrary` and return a HUD chart dict, or None if uncovered."""
        n = spot.get("n_players")
        hp = spot.get("hero_pos")
        eff = spot.get("eff_bb")
        dead = spot.get("dead", 0.0)
        if not n or not hp or eff is None:
            return None
        ok, rp, rc = self._lib_eligible(n, eff, dead, game)
        if not ok:
            return None
        pre_steps, high_bet = self._spot_to_pre_steps(spot)
        if pre_steps is None:
            return None
        res = self.preflop_lib.query(
            num_players=int(n),
            eff_stack_bb=float(eff),
            pre_steps=pre_steps,
            hero_pos=hp,
            hand_idx=None,
            rake_pct=rp,
            rake_cap_bb=rc,
            actual_high_bet_bb=high_bet,
        )
        if res is None:
            return None

        # Collapse multi-sizing raise actions cleanly into ACTION_ORDER for the 13x13 HUD grid,
        # while recording the dominant raise sizing(s) in `raise_sizes` and the method caption.
        strat_in = np.asarray(res["strategy"], dtype=float)
        acts_in = list(res["actions"])
        amts_in = list(res["amounts_bb"])
        map_hp = self.preflop_lib.map_pos(hp, int(n))
        reach = np.asarray(res["ranges"].get(map_hp, np.ones(169, dtype=float)), dtype=float)
        hw = W * reach

        by_kind = {}
        raise_sizes = []
        for ai, kind in enumerate(acts_in):
            row = strat_in[ai]
            by_kind[kind] = by_kind.get(kind, np.zeros(169, dtype=float)) + row
            if kind == "raise":
                f_sz = float((row * hw).sum() / max(hw.sum(), 1e-12))
                if f_sz >= 0.03:
                    raise_sizes.append((round(float(amts_in[ai]), 2), round(f_sz * 100.0, 1)))
        raise_sizes.sort(key=lambda x: x[0])

        acts_out = [k for k in ACTION_ORDER if k in by_kind]
        if not acts_out:
            return None
        strat_out = np.stack([by_kind[k] for k in acts_out], axis=0)
        strat_out = strat_out / np.maximum(strat_out.sum(axis=0, keepdims=True), 1e-12)

        d = {"actions": acts_out, "strategy": strat_out, "reach": reach, "ev": None}
        tbl_txt = " + ".join(res.get("tables") or [])
        sz_txt = ""
        if raise_sizes:
            sz_txt = " · sizes " + "/".join(f"{sz:g}bb" for sz, _ in raise_sizes[:4])
        mode_txt = modes.describe(game)
        method = (
            f"Exact Preflop Library · {mode_txt} · {n}-handed · {eff:g}bb ({tbl_txt})"
            f"{sz_txt} · pseudo-harmonic sizings"
        )
        note = MULTIWAY_NOTE if multi else None
        ch = _chart_from_node(d, title, method, note, source="preflop_lib")
        ch["multiway"] = multi
        if raise_sizes:
            ch["raise_sizes"] = [{"to_bb": sz, "pct": p} for sz, p in raise_sizes]
        return ch

    def _store(self, game):
        tag = modes.solver_tag(game)
        if tag not in self.stores:
            self.stores[tag] = SolverStore(iters=self.iters, params=modes.solver_params(game), tag=tag)
        return self.stores[tag]

    # ------------------------------------------------------------------ live
    @staticmethod
    def _live_icm_spec(spot, game, players):
        """Build Malmuth-Harville ICM spec for `players` plus any folded players at the table."""
        stage = game.get("icm_stage")
        if game.get("mode") != "tournament" or not stage:
            return None
        active_pos = {p.get("pos") for p in players if p.get("pos")}
        tbl = spot.get("table_stacks") or {}
        other_stacks = [
            float(v) for pos, v in tbl.items()
            if pos not in active_pos and v is not None and float(v) > 1e-6
        ]
        act_stacks = [float(p.get("total") or 0.0) for p in players]
        if any(s <= 1e-6 for s in act_stacks):
            return None
        all_stacks = act_stacks + other_stacks
        spec = icm.stage_icm_spec(stage, all_stacks, n_seats=spot.get("n_players"))
        if spec is None:
            return None
        spec["other_stacks"] = other_stacks
        return spec

    @staticmethod
    def _spot_is_asymmetric_icm(spot, game, players) -> bool:
        """True when ICM is active and real table stacks differ enough to beat equal-stack charts."""
        if game.get("mode") != "tournament" or not game.get("icm_stage"):
            return False
        if len(players) < 2 or any((p.get("total") or 0.0) <= 1e-6 for p in players):
            return False
        tbl = spot.get("table_stacks") or {}
        vals = [float(v) for v in tbl.values() if v is not None and float(v) > 1e-6]
        if len(vals) < 2:
            vals = [float(p["total"]) for p in players]
        return icm.stacks_are_asymmetric(vals)

    @staticmethod
    def _asymmetric_icm_bf_note(spot, game) -> str | None:
        """Bubble Factor callout when showing an equal-stack ICM chart on an asymmetric table."""
        stage = game.get("icm_stage")
        if game.get("mode") != "tournament" or not stage:
            return None
        tbl = spot.get("table_stacks") or {}
        hp = spot.get("hero_pos")
        if not hp or hp not in tbl or len(tbl) < 2:
            return None
        pos_list = [p for p, v in tbl.items() if v is not None and float(v) > 1e-6]
        stacks = [float(tbl[p]) for p in pos_list]
        if hp not in pos_list or not icm.stacks_are_asymmetric(stacks):
            return None
        spec = icm.stage_icm_spec(stage, stacks, n_seats=spot.get("n_players"))
        if spec is None:
            return None
        h_idx = pos_list.index(hp)
        v = spot.get("villain") or {}
        vp = v.get("pos")
        if vp and vp in pos_list and vp != hp:
            opps = [vp]
        else:
            opps = [p["pos"] for p in (spot.get("behind") or []) if p.get("pos") in pos_list and p["pos"] != hp]
        if not opps:
            return None
        bf_vals = []
        for op in opps:
            oi = pos_list.index(op)
            bf_vals.append((op, icm.pairwise_bubble_factor(
                stacks, spec["payouts"], h_idx, oi,
                field_count=spec["field_count"], field_stack=spec["field_stack"],
            )))
        # Compare against equal-stack BF at the same stage
        eq_stacks = [float(np.mean(stacks))] * len(stacks)
        eq_bf = icm.pairwise_bubble_factor(
            eq_stacks, spec["payouts"], 0, 1,
            field_count=spec["field_count"], field_stack=spec["field_stack"],
        )
        max_op, max_bf = max(bf_vals, key=lambda x: x[1])
        min_op, min_bf = min(bf_vals, key=lambda x: x[1])
        stage_lbl = modes.ICM_STAGES[stage][0]
        if max_bf >= eq_bf + 0.08:
            return (f"Asymmetric stacks ({stage_lbl}): Hero BF {max_bf:.2f}x vs {max_op} "
                    f"(vs {eq_bf:.2f}x equal-stack — play tighter)")
        if min_bf <= eq_bf - 0.08:
            return (f"Asymmetric stacks ({stage_lbl}): chip-leader BF {min_bf:.2f}x vs {min_op} "
                    f"(vs {eq_bf:.2f}x equal-stack — apply more pressure)")
        return None

    def _live_rfi(self, spot, game):
        hero = spot["hero"]
        players = [hero] + list(spot.get("behind") or [])
        if len(players) < 2:
            return None
        stacks = [p["total"] for p in players]
        posted = [p["bet"] for p in players]
        dead = max(0.0, spot["pot"] - sum(posted))
        icm_spec = self._live_icm_spec(spot, game, players)
        t, c = live_jamfold(stacks, posted, dead, params=modes.solver_params(game), icm_spec=icm_spec)
        d = node_export(c, t.dec[0])
        title = f"{spot['hero_pos']} first in · {spot['eff_bb']:g}bb · push/fold"
        if icm_spec is not None:
            stage_lbl = modes.ICM_STAGES[icm_spec["stage"]][0]
            method = f"Solver: live Malmuth-Harville ICM ({stage_lbl}) equilibrium with real stacks"
        else:
            method = "Solver: live jam/fold equilibrium with the real stacks"
        ch = _chart_from_node(d, title, method)
        if icm_spec is not None:
            ch["icm_live"] = True
        return ch

    def _live_vs_jam(self, spot, game):
        v, hero = spot["villain"], spot["hero"]
        players = [v, hero] + list(spot.get("behind") or [])
        if len(players) < 2 or any(p.get("total") is None for p in players):
            return None
        stacks = [p["total"] for p in players]
        posted = [p.get("posted", 0.0) for p in players]
        dead = max(0.0, spot["pot"] - sum(p.get("bet", 0.0) for p in players))
        icm_spec = self._live_icm_spec(spot, game, players)
        t, c = live_jamfold(stacks, posted, dead, params=modes.solver_params(game), icm_spec=icm_spec)
        key = f"VS_JAM:{t.names[1]}:{t.names[0]}"
        i = next(j for j in t.dec if t.nodes[j]["key"] == key)
        d = node_export(c, i)
        title = f"{spot['hero_pos']} vs {v['pos']} all-in · {spot['eff_bb']:g}bb"
        if icm_spec is not None:
            stage_lbl = modes.ICM_STAGES[icm_spec["stage"]][0]
            method = f"Solver: live Malmuth-Harville ICM ({stage_lbl}) equilibrium with real stacks"
        else:
            method = "Solver: live jam/fold equilibrium with the real stacks"
        ch = _chart_from_node(d, title, method)
        if icm_spec is not None:
            ch["icm_live"] = True
        return ch

    # ------------------------------------------------------------------ grid
    @staticmethod
    def _key(spot):
        """Solver node for this spot, or None if the tree doesn't contain it."""
        t = spot.get("type")
        h = spot.get("hero_pos")
        n = spot.get("n_players")
        v = spot.get("villain") or {}
        vp = v.get("pos")
        hero = spot.get("hero") or {}
        hero_bet = hero.get("bet", 0.0)
        raises = spot.get("raises") or []
        limpers = spot.get("limpers") or []
        order = POSITION_NAMES.get(n, [])

        def acts_before(x, y):
            return x in order and y in order and order.index(x) < order.index(y)

        sb_name = "BTN" if n == 2 else "SB"
        if t == "RFI":
            return f"RFI:{h}"
        if t == "LIMPED":
            if h == "BB" and len(limpers) == 1 and limpers[0]["pos"] == sb_name:
                return "BB_VS_LIMP"
            return None
        if limpers or len(raises) != 1:
            return None                         # multiway / squeeze: not in the tree
        hero_limped = h == sb_name and abs(hero_bet - 1.0) < 0.05
        if t == "VS_OPEN":
            if hero_limped and vp == "BB":
                return "SB_VS_ISO"
            if not spot.get("hero_opened") and hero_bet <= 1.0:
                return f"VS_OPEN:{h}:{vp}"
            return None
        if t == "VS_3BET":
            if spot.get("hero_opened") and acts_before(h, vp) or (h == sb_name and vp == "BB"):
                return f"VS_3BET:{h}:{vp}"
            return None
        if t == "VS_SHOVE":
            if hero_limped and vp == "BB":
                return "SB_VS_BBJAM"
            if spot.get("hero_opened"):
                if h == "BB" and vp == sb_name and hero_bet <= 5.0:
                    return "BB_VS_SBJAM_ISO"   # BB iso-raised an SB limp, SB jammed
                if acts_before(h, vp) or (h == sb_name and vp == "BB"):
                    return f"VS_3BETJAM:{h}:{vp}"  # hero opened, a later player jammed
                return f"VS_4BET:{h}:{vp}"         # hero 3-bet, the opener jammed
            if hero_bet <= 1.0:
                return f"VS_JAM:{h}:{vp}"
        return None

    def chart(self, spot, game=None):
        """Returns (chart or None, status message or None). game: modes setting (None = tournament chip EV)."""
        game = modes.normalize(game)
        t = spot.get("type")
        eff = spot.get("eff_bb")
        n = spot.get("n_players")
        if t not in SPOT_LABEL or eff is None or not n:
            return None, None
        raises = spot.get("raises") or []
        first_in_jam = (t == "VS_SHOVE" and len(raises) == 1 and not spot.get("limpers")
                        and not spot.get("hero_opened") and spot.get("hero", {}).get("bet", 0) <= 1.0)
        chip_ev_note = ("ICM: no solve for this spot at this stage, showing chip EV"
                        if game["icm_stage"] else None)
        want_exploit = game.get("profile") == "exploit"
        rfi_players = [spot["hero"]] + list(spot.get("behind") or []) if spot.get("hero") else []
        jam_players = ([spot["villain"], spot["hero"]] + list(spot.get("behind") or [])
                       if (first_in_jam and spot.get("villain") and spot.get("hero")) else [])
        asym_icm_rfi = (t == "RFI" and eff <= LIVE_ICM_RFI_MAX
                        and self._spot_is_asymmetric_icm(spot, game, rfi_players))
        asym_icm_jam = (first_in_jam and eff <= LIVE_ICM_VS_JAM_MAX
                        and self._spot_is_asymmetric_icm(spot, game, jam_players))
        if asym_icm_rfi:
            ch = self._live_rfi(spot, game)
            if ch is not None:
                if want_exploit:
                    ch["note"] = _join_notes(ch.get("note"), ICM_EXPLOIT_PREFLOP_NOTE)
                return ch, None
        if asym_icm_jam:
            ch = self._live_vs_jam(spot, game)
            if ch is not None:
                if want_exploit:
                    ch["note"] = _join_notes(ch.get("note"), ICM_EXPLOIT_PREFLOP_NOTE)
                return ch, None
        live = (t == "RFI" and eff < LIVE_RFI_MAX) or (first_in_jam and eff <= LIVE_VS_JAM_MAX)
        if live and game["icm_stage"]:
            # equal-stack short-stack ICM: precomputed equal-stack ICM export (includes min-raise/limp)
            key = self._key(spot)
            ch = self._grid_chart(spot, game, key, gtopen_only=True)[0] if key else None
            if ch is not None:
                return ch, None
        if live and want_exploit and not game["icm_stage"]:
            key = self._key(spot)
            ch = self._grid_chart(spot, game, key, v2_exploit_only=True)[0] if key else None
            if ch is not None:
                return ch, None
        if t == "RFI" and eff < LIVE_RFI_MAX:
            ch = self._live_rfi(spot, game)
            if ch:
                if not ch.get("icm_live"):
                    ch["note"] = _join_notes(chip_ev_note, EXPLOIT_PREFLOP_NOTE if want_exploit else None)
                elif want_exploit:
                    ch["note"] = _join_notes(ch.get("note"), ICM_EXPLOIT_PREFLOP_NOTE)
            return ch, None
        if first_in_jam and eff <= LIVE_VS_JAM_MAX:
            ch = self._live_vs_jam(spot, game)
            if ch:
                if not ch.get("icm_live"):
                    ch["note"] = _join_notes(chip_ev_note, EXPLOIT_PREFLOP_NOTE if want_exploit else None)
                elif want_exploit:
                    ch["note"] = _join_notes(ch.get("note"), ICM_EXPLOIT_PREFLOP_NOTE)
            return ch, None
        key = self._key(spot)
        if key is None:
            # not one of the HUD's heads-up nodes: the line of play itself, from a GTOpen export
            ch, why = self._line_chart(spot, game)
            if ch is not None:
                bf_note = self._asymmetric_icm_bf_note(spot, game)
                if bf_note:
                    ch["note"] = _join_notes(ch.get("note"), bf_note)
                return ch, None
            return None, why or "spot isn't in the solver tree (multiway / squeeze / limp-raise)"
        ch, msg = self._grid_chart(spot, game, key)
        if ch is not None:
            bf_note = self._asymmetric_icm_bf_note(spot, game)
            if bf_note:
                ch["note"] = _join_notes(ch.get("note"), bf_note)
        return ch, msg

    def _line_chart(self, spot, game):
        """Chart for the line of play so far (lines.py), from a GTOpen export's lines: multiway
        spots, and heads-up ones the HUD's own tree lacks. Returns (chart, None) or (None, why not).

        A line the export has is only shown when it is common enough to be converged (LINE_MIN_PROB,
        LINE_MIN_STEP); anything else is left to the approximate model, and says why."""
        line = spot["line"] if "line" in spot else L.from_frame(spot)
        hp, n = spot.get("hero_pos"), spot.get("n_players")
        if line is None or not hp or not n:
            return None, None
        hero = spot.get("hero") or {}
        shown = list(spot.get("raises") or []) + list(spot.get("limpers") or [])
        totals = {p["pos"]: p.get("total") for p in shown}
        # effective stack against the players in the pot: the biggest of theirs the hero can lose to
        opp = [totals[p] for p in L.opponents(line, hp) if totals.get(p)]
        eff = round(min(hero["total"], max(opp)), 2) if opp and hero.get("total") else spot.get("eff_bb")
        if eff is None:
            return None, None
        txt = L.describe(line, hp) or "first in"
        n_opps = len(L.opponents(line, hp))
        multi = n_opps >= 2
        tag = modes.gtopen_tag(game)
        lkey = L.key(line, hp)
        profile = game.get("profile", "gto")
        want_exploit = (profile == "exploit")

        # Multiway preflop lines (2+ opponents): prefer our solver_v2 blueprint (plays out up to
        # 5-way postflop) first, then ExactPreflopLibrary (0-ante cash/chip-EV), then GTOpen.
        # In Exploit profile, prefer an Exploit solver_v2 blueprint on 2-player lines as well.
        # In GTO 2-player lines not in `_key` (4-bets, 5-bets, limp-isos): prefer ExactPreflopLibrary
        # when eligible, then fall through to solver_v2 (including `limp_5w` GTO charts) before GTOpen!
        title_base = f"{hp} · {txt}" if any(p == hp for p, _ in line) else f"{hp} vs {txt}"
        v2c_exp, v2d_exp = (
            self.v2_charts.get_for_line(
                n, eff, spot.get("dead", 0.0), tag, lkey,
                profile="exploit", min_step=LINE_MIN_STEP, min_prob=LINE_MIN_PROB,
            )
            if want_exploit
            else (None, None)
        )
        if not _is_exploit_v2(v2c_exp):
            v2c_exp, v2d_exp = None, None
        use_v2_exp = v2d_exp is not None

        if use_v2_exp:
            src_chart, d, source, use_v2 = v2c_exp, v2d_exp, "solver_v2", True
        else:
            if not multi:
                lib_ch = self._lib_chart(dict(spot, eff_bb=eff), game, f"{title_base} · {eff:g}bb", multi=False)
                if lib_ch is not None:
                    if want_exploit:
                        lib_ch["note"] = _join_notes(lib_ch.get("note"), EXPLOIT_PREFLOP_NOTE)
                    return lib_ch, None

            v2c, v2d = self.v2_charts.get_for_line(
                n, eff, spot.get("dead", 0.0), tag, lkey,
                profile=profile, min_step=LINE_MIN_STEP, min_prob=LINE_MIN_PROB,
            )
            use_v2 = v2d is not None

            if use_v2:
                src_chart, d, source = v2c, v2d, "solver_v2"
            else:
                if multi:
                    lib_ch = self._lib_chart(dict(spot, eff_bb=eff), game, f"{title_base} · {eff:g}bb", multi=True)
                    if lib_ch is not None:
                        if want_exploit:
                            lib_ch["note"] = _join_notes(lib_ch.get("note"), EXPLOIT_PREFLOP_NOTE)
                        return lib_ch, None
                gt_stack = eff if eff > 100.0 else SolverStore.grid_stack(eff)
                gt = self.gtopen.get(n, gt_stack, spot.get("dead", 0.0), tag)
                gt_err = None
                if gt is None or not gt.has_lines:
                    gt_err = f"{txt}: no GTOpen export with multiway lines for this table size and stack depth"
                    d = None
                else:
                    d = gt.line(lkey)
                    if d is None:
                        gt_err = f"{txt}: the solver takes this line too rarely to have a chart for it"
                    elif d["rare"] < LINE_MIN_STEP:
                        gt_err = (f"{txt}: includes a play the solver makes {d['rare'] * 100:.1f}% of the time, "
                                  "too rare for the chart after it to be reliable")
                        d = None
                    elif d["prob"] < LINE_MIN_PROB:
                        gt_err = f"{txt}: the solver reaches this line too rarely for its chart to be reliable"
                        d = None
                if d is not None:
                    src_chart, source = gt, "gtopen"
                else:
                    # Early/multiway limps aren't in clean GTO or equal-stack ICM charts: fall back
                    # to an installed `solver_v2` `limp_5w` blueprint (with a clear note) instead of
                    # returning no chart on real multi-limp pots!
                    has_early_limp = any(
                        k == "c" and (p != ("BTN" if n == 2 else "SB") or sum(1 for _, kk in line if kk == "c") >= 2)
                        for p, k in line
                    ) and not any(k in ("r", "j") for _, k in line[:1])
                    if has_early_limp:
                        chip_tag = "" if game["mode"] == "tournament" else tag
                        v2c_lf, v2d_lf = self.v2_charts.get_for_line(
                            n, eff, spot.get("dead", 0.0), chip_tag, lkey,
                            profile="exploit", min_step=LINE_MIN_STEP, min_prob=LINE_MIN_PROB,
                        )
                        if v2d_lf is not None:
                            src_chart, d, source, use_v2 = v2c_lf, v2d_lf, "solver_v2", True
                    if not use_v2:
                        return None, gt_err

        top = max((p.get("bet") or 0.0 for p in spot.get("raises") or []), default=0.0)
        # an all-in in the charts is for the whole (equal) stack. A short stack's shove among bigger
        # stacks is a different spot, with a wider range behind it: no chart, not a chart with a note
        faced = min(top, hero["total"]) if hero.get("total") else top
        if any(k == "j" for _, k in line) and d["facing"] > 1.0 and abs(faced - d["facing"]) / d["facing"] > 0.25:
            return None, (f"{txt}: the all-in is {top:g}bb, and the charts only have all-ins for the whole "
                          f"{d['facing']:g}bb stack")
        if use_v2:
            max_pf = _v2_max_postflop(src_chart)
            pot_players = n_opps + 1
            if pot_players > max_pf:
                notes = [
                    V2_FOURPLUS_NOTE if max_pf == 3
                    else f"{max_pf + 1}+ way pot: solver_v2 blueprint plays out up to {max_pf}-way postflop; "
                         f"{max_pf + 1}+ way flops are priced by showdown equity"
                ]
            else:
                notes = []
        else:
            max_pf = 2
            notes = [MULTIWAY_NOTE] if multi else []
        if d["rare"] < LINE_SURE_STEP:
            notes.append(f"Rare line: it includes a play the solver makes {d['rare'] * 100:.1f}% of the time, "
                         "so this chart is less settled than usual")
        elif d["prob"] < LINE_SURE_PROB:
            notes.append(f"Rare line (about 1 hand in {round(1 / d['prob'], -3):,.0f}): this chart is less settled than usual")
        is_exp_chart = use_v2 and _is_exploit_v2(src_chart)
        if want_exploit and not is_exp_chart:
            notes.append(EXPLOIT_PREFLOP_NOTE)
        elif is_exp_chart and game["icm_stage"]:
            notes.append("ICM: early-limp line from chip-EV solver_v2 limp blueprint")
        elif is_exp_chart and not want_exploit:
            notes.append("Early-position limp isn't in clean GTO charts: showing solver_v2 limp blueprint")
        m = src_chart.meta
        antes = f", {m['dead']:g}bb antes" if m["dead"] else ""
        if use_v2:
            iters = int(m.get("iterations") or 0)
            it_tag = f"{iters / 1e9:g}B" if iters >= 1_000_000_000 else f"{iters // 1_000_000}M"
            pot_players = n_opps + 1
            if multi:
                values = (f"{max_pf}-way postflop played out" if pot_players <= max_pf
                          else f"{max_pf}-way postflop played out; {max_pf + 1}+ way showdown")
            else:
                values = "full postflop blueprint"
            method = (f"solver_v2 {it_tag} blueprint · {modes.describe(game)} · {n}-handed, equal {m['stack']}bb stacks{antes}"
                      f"{' · limps' if m.get('limp') else ''} · {values}")
        else:
            values = ("3+ player flops priced by equity" if multi
                      else "balanced flop values" if game["icm_stage"] else "learned flop values")
            method = (f"GTOpen solver · {modes.describe(game)} · {n}-handed, equal {m['stack']}bb stacks{antes}"
                      f"{' · limps' if m.get('limp') else ''} · {values}")
        if d["facing"] > 1.0 and top > 1.0 and abs(faced - d["facing"]) / d["facing"] > 0.25:
            notes.append(f"Solved for a {d['facing']:g}bb bet; this one is {top:g}bb")
        title = f"{hp} · {txt}" if any(p == hp for p, _ in line) else f"{hp} vs {txt}"
        ch = _chart_from_node(d, f"{title} · {eff:g}bb", method, ". ".join(notes) or None, source)
        ch["multiway"] = multi
        ch["profile"] = "exploit" if is_exp_chart else "gto"
        return ch, None

    def node(self, n, eff, dead, game, key):
        """One preflop node's strategy and own reach, for building postflop ranges: the GTOpen
        export of this game type when there is one, else the HUD solver's cache. A key that is a
        line of play (lines.key, "L:...") comes from a GTOpen export's lines; "V2L:..." queries
        our 5B `solver_v2` multiway preflop blueprint directly for consistent 3-way ranges.
        Returns (node dict, source text) or (None, reason)."""
        game = modes.normalize(game)
        tag = modes.gtopen_tag(game)
        profile = game.get("profile", "gto")
        if key.startswith("V2L:"):
            v2c, d = self.v2_charts.get_for_line(n, eff, dead, tag, "L:" + key[4:], profile=profile)
            if v2c is None or d is None:
                if self.v2_charts.get(n, eff, dead, tag, profile=profile) is None:
                    return None, f"no solver_v2 preflop chart for a {n}-handed table at {eff:g}bb"
                return None, "the solver_v2 blueprint doesn't have this line"
            m = v2c.meta
            iters = int(m.get("iterations") or 0)
            it_tag = f"{iters / 1e9:g}B" if iters >= 1_000_000_000 else f"{iters // 1_000_000}M"
            prof_lbl = " Exploit" if _is_exploit_v2(v2c) else ""
            d = dict(d, engine="solver_v2", profile="exploit" if _is_exploit_v2(v2c) else "gto",
                     stack=float(m["stack"]), max_postflop=_v2_max_postflop(v2c))
            return d, f"solver_v2 {it_tag}{prof_lbl} {m['stack']}bb preflop charts"
        if profile == "exploit" and not game["icm_stage"]:
            if key.startswith("L:"):
                v2c, d_exp = self.v2_charts.get_for_line(n, eff, dead, tag, key, profile="exploit")
            else:
                v2c, d_exp = self.v2_charts.get_for_spot(n, eff, dead, tag, key, profile="exploit")
            if _is_exploit_v2(v2c) and d_exp is not None:
                m = v2c.meta
                iters = int(m.get("iterations") or 0)
                it_tag = f"{iters / 1e9:g}B" if iters >= 1_000_000_000 else f"{iters // 1_000_000}M"
                d_exp = dict(d_exp, engine="solver_v2", profile="exploit",
                             stack=float(m["stack"]), max_postflop=_v2_max_postflop(v2c))
                return d_exp, f"solver_v2 {it_tag} Exploit {m['stack']}bb preflop charts"
        gt_stack = eff if eff > 100.0 else SolverStore.grid_stack(eff)
        gt = self.gtopen.get(n, gt_stack, dead, tag)
        if key.startswith("L:"):
            # a line of play (lines.key): GTOpen export first, else solver_v2 GTO (e.g. 200/300bb MTT,
            # intermediate tables, or Cash spots without a GTOpen export).
            d = gt.line(key) if (gt is not None and gt.has_lines) else None
            if not game["icm_stage"]:
                v2c_gto, d_v2l = self.v2_charts.get_for_line(n, eff, dead, tag, key, profile="gto")
                if d_v2l is not None and not _is_exploit_v2(v2c_gto):
                    if d is None or abs(float(v2c_gto.meta["stack"]) - eff) < abs(float(gt.meta["stack"]) - eff):
                        m = v2c_gto.meta
                        iters = int(m.get("iterations") or 0)
                        it_tag = f"{iters / 1e9:g}B" if iters >= 1_000_000_000 else f"{iters // 1_000_000}M"
                        d_v2l = dict(d_v2l, engine="solver_v2", profile="gto",
                                     stack=float(m["stack"]), max_postflop=_v2_max_postflop(v2c_gto))
                        return d_v2l, f"solver_v2 {it_tag} {m['stack']}bb preflop charts"
            if gt is None or not gt.has_lines:
                return None, (f"no GTOpen export with lines of play for a {n}-handed table at "
                              f"{SolverStore.grid_stack(eff):g}bb")
            if d is None:
                return None, "the charts don't have this line (the solver takes it too rarely, or not at all)"
            return d, f"GTOpen {gt.meta['stack']}bb preflop charts (line by line)"
        d = gt.spot(key) if gt else None
        if not game["icm_stage"]:
            v2c_gto, d_v2g = self.v2_charts.get_for_spot(n, eff, dead, tag, key, profile="gto")
            if d_v2g is not None and not _is_exploit_v2(v2c_gto):
                if d is None or abs(float(v2c_gto.meta["stack"]) - eff) < abs(float(gt.meta["stack"]) - eff):
                    m = v2c_gto.meta
                    iters = int(m.get("iterations") or 0)
                    it_tag = f"{iters / 1e9:g}B" if iters >= 1_000_000_000 else f"{iters // 1_000_000}M"
                    d_v2g = dict(d_v2g, engine="solver_v2", profile="gto",
                                 stack=float(m["stack"]), max_postflop=_v2_max_postflop(v2c_gto))
                    return d_v2g, f"solver_v2 {it_tag} {m['stack']}bb preflop charts"
        if d is not None:
            return d, f"GTOpen {gt.meta['stack']}bb preflop charts"
        sol, msg = self._store(game).get(n, eff, dead)
        if sol is None:
            return None, msg
        d = sol.spot(key)
        if d is None:
            return None, f"{key} isn't reachable in the {sol.meta['stack']}bb preflop tree"
        return d, f"HUD solver {sol.meta['stack']}bb preflop charts"

    def _grid_chart(self, spot, game, key, gtopen_only=False, v2_exploit_only=False):
        """Chart from a precomputed grid point: a GTOpen export of this game type when there is one,
        else the HUD solver's cache (solved in the background when missing)."""
        t, eff, n = spot.get("type"), spot.get("eff_bb"), spot.get("n_players")
        dead = spot.get("dead", 0.0)   # antes/dead money measured from the pot
        v = spot.get("villain") or {}
        label = {"RFI": "first in", "VS_OPEN": f"vs {v.get('pos')} open", "VS_3BET": f"vs {v.get('pos')} 3-bet",
                 "VS_SHOVE": f"vs {v.get('pos')} all-in", "LIMPED": "vs SB limp"}[t]
        if key == "SB_VS_ISO":
            label = "vs BB iso-raise"
        title = f"{spot['hero_pos']} {label} · {eff:g}bb"
        want_exploit = game.get("profile") == "exploit"

        if want_exploit and not gtopen_only and not game["icm_stage"]:
            v2c, d_exp = self.v2_charts.get_for_spot(n, eff, dead, modes.gtopen_tag(game), key, profile="exploit")
            if _is_exploit_v2(v2c) and d_exp is not None:
                    m = v2c.meta
                    iters = int(m.get("iterations") or 0)
                    it_tag = f"{iters / 1e9:g}B" if iters >= 1_000_000_000 else f"{iters // 1_000_000}M"
                    antes = f", {m['dead']:g}bb antes" if m["dead"] else ""
                    method = (f"solver_v2 {it_tag} blueprint · {modes.describe(game)} · {n}-handed, equal {m['stack']}bb stacks{antes}"
                              f"{' · limps' if m.get('limp') else ''} · exploit profile")
                    note = None
                    if t == "VS_OPEN" and key.startswith("VS_OPEN"):
                        p = m.get("params") or DEFAULT_PARAMS
                        tbl = p["sb_open_size"] if v.get("pos") == "SB" and n > 2 else p["open_size"]
                        solved = _size(tbl, m["stack"])
                        if v.get("bet") and abs(v["bet"] - solved) / solved > 0.25:
                            note = f"Solved for {solved:g}bb opens; this open is {v['bet']:g}bb"
                    ch = _chart_from_node(d_exp, title, method, note, "solver_v2")
                    ch["profile"] = "exploit"
                    return ch, None
            if v2_exploit_only:
                return None, None

        if not gtopen_only:
            lib_ch = self._lib_chart(spot, game, title, multi=False)
            if lib_ch is not None:
                if want_exploit:
                    lib_ch["note"] = _join_notes(lib_ch.get("note"), EXPLOIT_PREFLOP_NOTE)
                return lib_ch, None

        gt_stack = eff if eff > 100.0 else SolverStore.grid_stack(eff)
        gt = self.gtopen.get(n, gt_stack, dead, modes.gtopen_tag(game))
        d = gt.spot(key) if gt else None
        mode_txt = modes.describe(game)
        note = None
        use_v2_gto = False
        if not gtopen_only and not game["icm_stage"]:
            v2c_gto, d_v2g = self.v2_charts.get_for_spot(n, eff, dead, modes.gtopen_tag(game), key, profile="gto")
            if d_v2g is not None and not _is_exploit_v2(v2c_gto):
                if d is None or abs(float(v2c_gto.meta["stack"]) - eff) < abs(float(gt.meta["stack"]) - eff):
                    sol, d, source, use_v2_gto = v2c_gto, d_v2g, "solver_v2", True
        if use_v2_gto:
            m = sol.meta
            iters = int(m.get("iterations") or 0)
            it_tag = f"{iters / 1e9:g}B" if iters >= 1_000_000_000 else f"{iters // 1_000_000}M"
            antes = f", {m['dead']:g}bb antes" if m["dead"] else ""
            method = (f"solver_v2 {it_tag} blueprint · {mode_txt} · {n}-handed, equal {m['stack']}bb stacks{antes}"
                      f"{' · limps' if m.get('limp') else ''} · full postflop blueprint")
        elif d is not None:
            m = gt.meta
            sol, source = gt, "gtopen"
            antes = f", {m['dead']:g}bb antes" if m["dead"] else ""
            values = "balanced flop values" if game["icm_stage"] else "learned flop values"
            method = (f"GTOpen solver · {mode_txt} · {n}-handed, equal {m['stack']}bb stacks{antes}"
                      f"{' · limps' if m.get('limp') else ''} · {values}")
        elif gtopen_only:
            return None, None
        else:
            sol, msg = self._store(game).get(n, eff, dead)
            if sol is None:
                return None, msg
            d = sol.spot(key)
            if d is None:
                return None, f"{key} isn't reachable in the {sol.meta['stack']}bb tree"
            source = "hud"
            chip = " (chip EV)" if game["icm_stage"] else ""
            method = (f"Solver (CFR) · {mode_txt}{chip} · {n}-handed, equal {sol.meta['stack']}bb stacks"
                      " · postflop modelled")
            if game["icm_stage"]:
                note = "ICM: no solve for this spot at this stage, showing chip EV"
        grid = sol.meta["stack"]
        if t == "VS_OPEN" and key.startswith("VS_OPEN"):
            p = sol.meta.get("params") or DEFAULT_PARAMS
            tbl = p["sb_open_size"] if v.get("pos") == "SB" and n > 2 else p["open_size"]
            solved = _size(tbl, grid)
            if v.get("bet") and abs(v["bet"] - solved) / solved > 0.25:
                size_note = f"Solved for {solved:g}bb opens; this open is {v['bet']:g}bb"
                note = _join_notes(note, size_note)
        if want_exploit:
            exp_note = ICM_EXPLOIT_PREFLOP_NOTE if (game["icm_stage"] and source == "gtopen") else EXPLOIT_PREFLOP_NOTE
            note = _join_notes(note, exp_note)
        ch = _chart_from_node(d, title, method, note, source)
        ch["profile"] = "gto"
        return ch, None
