"""Map a detected spot onto the preflop solver.

* Short-stack jam/fold spots are solved live (CFR, ~0.5 s) with the real stacks.
* Everything else is looked up in the precomputed grid (equal stacks, nearest
  stack depth).  Missing grid points are solved in the background and the
  caller falls back to the approximate model meanwhile.
"""
from __future__ import annotations

import numpy as np

from . import lines as L
from . import modes
from .cards import COMBO_WEIGHTS as W
from .solver import SolverStore, live_jamfold, node_export, DEFAULT_PARAMS, _size
from .spot import POSITION_NAMES

ACTION_ORDER = ["allin", "raise", "call", "check", "fold"]
LIVE_RFI_MAX = 9.5      # below this effective stack: pure jam/fold with real stacks
LIVE_VS_JAM_MAX = 20.0  # first-in jams up to this size: solved live with real stacks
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
        from .solver_v2 import SolverV2ChartStore, DATA_DIR as V2_DATA_DIR
        self.iters = iters
        self.stores = {}                                    # HUD solver cache per mode tag
        self.store = self._store(None)                      # tournament chip EV
        self.gtopen = GtopenStore(gtopen_dir or OUT_DIR)   # precomputed GTOpen charts
        self.v2_charts = SolverV2ChartStore(v2_dir or V2_DATA_DIR)  # solver_v2 multiway preflop charts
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
    def _live_rfi(self, spot, game):
        hero = spot["hero"]
        players = [hero] + list(spot["behind"])
        if len(players) < 2:
            return None
        stacks = [p["total"] for p in players]
        posted = [p["bet"] for p in players]
        dead = max(0.0, spot["pot"] - sum(posted))
        t, c = live_jamfold(stacks, posted, dead, params=modes.solver_params(game))
        d = node_export(c, t.dec[0])
        title = f"{spot['hero_pos']} first in · {spot['eff_bb']:g}bb · push/fold"
        return _chart_from_node(d, title, "Solver: live jam/fold equilibrium with the real stacks")

    def _live_vs_jam(self, spot, game):
        v, hero = spot["villain"], spot["hero"]
        players = [v, hero] + list(spot["behind"])
        stacks = [p["total"] for p in players]
        posted = [p["posted"] for p in players]
        dead = max(0.0, spot["pot"] - sum(p["bet"] for p in players))
        t, c = live_jamfold(stacks, posted, dead, params=modes.solver_params(game))
        key = f"VS_JAM:{t.names[1]}:{t.names[0]}"
        i = next(j for j in t.dec if t.nodes[j]["key"] == key)
        d = node_export(c, i)
        title = f"{spot['hero_pos']} vs {v['pos']} all-in · {spot['eff_bb']:g}bb"
        return _chart_from_node(d, title, "Solver: live jam/fold equilibrium with the real stacks")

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
        live = (t == "RFI" and eff < LIVE_RFI_MAX) or (first_in_jam and eff <= LIVE_VS_JAM_MAX)
        if live and game["icm_stage"]:
            # short-stack jam/fold spots are where ICM matters most: an ICM export beats the
            # chip-EV live solve with the real stacks
            key = self._key(spot)
            ch = self._grid_chart(spot, game, key, gtopen_only=True)[0] if key else None
            if ch is not None:
                return ch, None
        if t == "RFI" and eff < LIVE_RFI_MAX:
            ch = self._live_rfi(spot, game)
            if ch:
                ch["note"] = chip_ev_note
            return ch, None
        if first_in_jam and eff <= LIVE_VS_JAM_MAX:
            ch = self._live_vs_jam(spot, game)
            ch["note"] = chip_ev_note
            return ch, None
        key = self._key(spot)
        if key is None:
            # not one of the HUD's heads-up nodes: the line of play itself, from a GTOpen export
            ch, why = self._line_chart(spot, game)
            if ch is not None:
                return ch, None
            return None, why or "spot isn't in the solver tree (multiway / squeeze / limp-raise)"
        return self._grid_chart(spot, game, key)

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

        # Multiway preflop lines (2+ opponents): prefer our solver_v2 blueprint (plays out 3-way
        # postflop) first, then ExactPreflopLibrary (0-ante cash/chip-EV), then GTOpen.
        # 2-player lines not in `_key` (4-bets, 5-bets, limp-isos): prefer ExactPreflopLibrary first!
        title_base = f"{hp} · {txt}" if any(p == hp for p, _ in line) else f"{hp} vs {txt}"
        if not multi:
            lib_ch = self._lib_chart(dict(spot, eff_bb=eff), game, f"{title_base} · {eff:g}bb", multi=False)
            if lib_ch is not None:
                return lib_ch, None

        v2c = self.v2_charts.get(n, eff, spot.get("dead", 0.0), tag) if multi else None
        v2d = v2c.line(lkey) if (v2c is not None and v2c.has_lines) else None
        use_v2 = (v2d is not None and v2d["rare"] >= LINE_MIN_STEP and v2d["prob"] >= LINE_MIN_PROB)

        if use_v2:
            src_chart, d, source = v2c, v2d, "solver_v2"
        else:
            if multi:
                lib_ch = self._lib_chart(dict(spot, eff_bb=eff), game, f"{title_base} · {eff:g}bb", multi=True)
                if lib_ch is not None:
                    return lib_ch, None
            gt = self.gtopen.get(n, SolverStore.grid_stack(eff), spot.get("dead", 0.0), tag)
            if gt is None or not gt.has_lines:
                return None, f"{txt}: no GTOpen export with multiway lines for this table size and stack depth"
            d = gt.line(lkey)
            if d is None:
                return None, f"{txt}: the solver takes this line too rarely to have a chart for it"
            if d["rare"] < LINE_MIN_STEP:
                return None, (f"{txt}: includes a play the solver makes {d['rare'] * 100:.1f}% of the time, "
                              "too rare for the chart after it to be reliable")
            if d["prob"] < LINE_MIN_PROB:
                return None, f"{txt}: the solver reaches this line too rarely for its chart to be reliable"
            src_chart, source = gt, "gtopen"

        top = max((p.get("bet") or 0.0 for p in spot.get("raises") or []), default=0.0)
        # an all-in in the charts is for the whole (equal) stack. A short stack's shove among bigger
        # stacks is a different spot, with a wider range behind it: no chart, not a chart with a note
        faced = min(top, hero["total"]) if hero.get("total") else top
        if any(k == "j" for _, k in line) and d["facing"] > 1.0 and abs(faced - d["facing"]) / d["facing"] > 0.25:
            return None, (f"{txt}: the all-in is {top:g}bb, and the charts only have all-ins for the whole "
                          f"{d['facing']:g}bb stack")
        if use_v2:
            notes = [V2_FOURPLUS_NOTE] if n_opps >= 3 else []
        else:
            notes = [MULTIWAY_NOTE] if multi else []
        if d["rare"] < LINE_SURE_STEP:
            notes.append(f"Rare line: it includes a play the solver makes {d['rare'] * 100:.1f}% of the time, "
                         "so this chart is less settled than usual")
        elif d["prob"] < LINE_SURE_PROB:
            notes.append(f"Rare line (about 1 hand in {round(1 / d['prob'], -3):,.0f}): this chart is less settled than usual")
        m = src_chart.meta
        antes = f", {m['dead']:g}bb antes" if m["dead"] else ""
        if use_v2:
            iters = int(m.get("iterations") or 0)
            it_tag = f"{iters / 1e9:g}B" if iters >= 1_000_000_000 else f"{iters // 1_000_000}M"
            values = ("3-way postflop played out" if n_opps == 2
                      else "3-way postflop played out; 4+ way showdown")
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
        return ch, None

    def node(self, n, eff, dead, game, key):
        """One preflop node's strategy and own reach, for building postflop ranges: the GTOpen
        export of this game type when there is one, else the HUD solver's cache. A key that is a
        line of play (lines.key, "L:...") comes from a GTOpen export's lines; "V2L:..." queries
        our 5B `solver_v2` multiway preflop blueprint directly for consistent 3-way ranges.
        Returns (node dict, source text) or (None, reason)."""
        game = modes.normalize(game)
        tag = modes.gtopen_tag(game)
        if key.startswith("V2L:"):
            v2c = self.v2_charts.get(n, eff, dead, tag)
            if v2c is None or not v2c.has_lines:
                return None, f"no solver_v2 preflop chart for a {n}-handed table at {eff:g}bb"
            d = v2c.line("L:" + key[4:])
            if d is None:
                return None, "the solver_v2 blueprint doesn't have this line"
            m = v2c.meta
            iters = int(m.get("iterations") or 0)
            it_tag = f"{iters / 1e9:g}B" if iters >= 1_000_000_000 else f"{iters // 1_000_000}M"
            d = dict(d, engine="solver_v2", stack=float(m["stack"]), max_postflop=3)
            return d, f"solver_v2 {it_tag} {m['stack']}bb preflop charts"
        gt = self.gtopen.get(n, SolverStore.grid_stack(eff), dead, tag)
        if key.startswith("L:"):
            # a line of play (lines.key): only GTOpen's exports have these. The node comes with
            # how often the line happens and its least likely play, for the caller to judge
            if gt is None or not gt.has_lines:
                return None, (f"no GTOpen export with lines of play for a {n}-handed table at "
                              f"{SolverStore.grid_stack(eff):g}bb")
            d = gt.line(key)
            if d is None:
                return None, "the charts don't have this line (the solver takes it too rarely, or not at all)"
            return d, f"GTOpen {gt.meta['stack']}bb preflop charts (line by line)"
        d = gt.spot(key) if gt else None
        if d is not None:
            return d, f"GTOpen {gt.meta['stack']}bb preflop charts"
        sol, msg = self._store(game).get(n, eff, dead)
        if sol is None:
            return None, msg
        d = sol.spot(key)
        if d is None:
            return None, f"{key} isn't reachable in the {sol.meta['stack']}bb preflop tree"
        return d, f"HUD solver {sol.meta['stack']}bb preflop charts"

    def _grid_chart(self, spot, game, key, gtopen_only=False):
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

        if not gtopen_only:
            lib_ch = self._lib_chart(spot, game, title, multi=False)
            if lib_ch is not None:
                return lib_ch, None

        gt = self.gtopen.get(n, SolverStore.grid_stack(eff), dead, modes.gtopen_tag(game))
        d = gt.spot(key) if gt else None
        mode_txt = modes.describe(game)
        note = None
        if d is not None:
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
                note = f"{note}. {size_note}" if note else size_note
        return _chart_from_node(d, title, method, note, source), None
