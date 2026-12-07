"""End-to-end tests for solver_v2 (Rust Pluribus-style blueprint + depth-limited k-continuation search)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preflop_hud import confidence
from preflop_hud import postflop as pf
from preflop_hud import solver_v2 as sv2
from preflop_hud.cards import HAND_INDEX
from preflop_hud.evaluator import evaluate7
from preflop_hud.gtopen import GtopenChart


class TestSolverV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe = sv2.find_exe(auto_build=True)

    def test_evaluator_matches_python_exact(self):
        rng = np.random.default_rng(20261203)
        n = 3000
        hands = np.array([rng.choice(52, 7, replace=False) for _ in range(n)], dtype=np.int64)
        py_scores = evaluate7(hands)
        stdin_txt = "\n".join(" ".join(str(int(c)) for c in row) for row in hands) + "\n"
        proc = subprocess.run(
            [self.exe, "eval-check"],
            input=stdin_txt,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        rust_scores = np.array([int(line) for line in proc.stdout.strip().splitlines()], dtype=np.int64)
        self.assertEqual(len(rust_scores), n)
        np.testing.assert_array_equal(rust_scores, py_scores)

    def test_scope2_estimates_and_config_override(self):
        lean = sv2.estimate(preset="lean", players=8, stack=40.0)
        med = sv2.estimate(preset="medium", players=8, stack=40.0)
        self.assertEqual(lean["flop_entries_3way"], 56)
        self.assertEqual(lean["flop_entries_4plus"], 0)
        self.assertLess(lean["training_ram_gb"], 1.0)
        self.assertGreater(med["total_nodes"], lean["total_nodes"])
        self.assertLess(med["training_ram_gb"], 4.0)

        # Custom JSON config supports richer postflop menus (e.g. server runs)
        with tempfile.TemporaryDirectory() as td:
            cfg_path = sv2.write_server_config(
                os.path.join(td, "server.json"), preset="rich", players=8, stack=40.0, buckets=200
            )
            rich = sv2.estimate(config=cfg_path)
            self.assertGreater(rich["flop_entries_3way"], lean["flop_entries_3way"])
            self.assertGreater(rich["total_nodes"], med["total_nodes"])

    def test_end_to_end_8seat_train_export_search_and_match(self):
        with tempfile.TemporaryDirectory() as td:
            bkt_path = os.path.join(td, "buckets.bkt")
            bp_path = os.path.join(td, "bp_8p.bp")
            ckpt_path = os.path.join(td, "bp_8p.ckpt")
            npz_path = os.path.join(td, "v2_8p.npz")

            # 1. Build compact potential-aware k-means abstraction
            binfo = sv2.build_buckets(bkt_path, buckets=32, samples=1200, kmeans_iters=6, threads=4)
            self.assertTrue(os.path.isfile(bkt_path))
            self.assertEqual(binfo["flop"], 32)

            # 2. Train 8-seat 40bb lean blueprint (Scope #2) + checkpoint + resume
            t1 = sv2.train_blueprint(
                out_bp=bp_path,
                preset="lean",
                players=8,
                stack=40.0,
                iters=40_000,
                buckets_file=bkt_path,
                buckets=32,
                batch=20_000,
                discount_every=20_000,
                prune_warmup=15_000,
                ckpt=ckpt_path,
                threads=4,
                quiet=True,
            )
            self.assertEqual(t1["iterations"], 40_000)
            self.assertTrue(os.path.isfile(ckpt_path))

            t2 = sv2.train_blueprint(
                out_bp=bp_path,
                preset="lean",
                players=8,
                stack=40.0,
                iters=40_000,
                buckets_file=bkt_path,
                buckets=32,
                batch=20_000,
                discount_every=20_000,
                prune_warmup=15_000,
                resume=ckpt_path,
                threads=4,
                quiet=True,
            )
            self.assertEqual(t2["iterations"], 80_000)
            self.assertTrue(os.path.isfile(bp_path))

            # 3. Export preflop charts to HUD `.npz` format and load via GtopenChart
            exported = sv2.export_preflop_npz(bp_path, out_npz=npz_path, buckets_file=bkt_path, min_prob=1e-6)
            self.assertEqual(exported, npz_path)
            chart = GtopenChart(npz_path)
            self.assertTrue(chart.has_lines)
            utg = chart.spot("RFI:UTG")
            self.assertIsNotNone(utg)
            acts = utg["actions"]
            strat = np.asarray(utg["strategy"], float)
            fold_i = acts.index("fold")
            # AA must fold much less often than 72o after 80k 8-seat deals
            aa_fold = strat[fold_i, HAND_INDEX["AA"]]
            t72_fold = strat[fold_i, HAND_INDEX["72o"]]
            self.assertLess(aa_fold, 0.25, f"AA folded too often at UTG: {aa_fold}")
            self.assertGreater(t72_fold, 0.70, f"72o folded too rarely at UTG: {t72_fold}")
            # Multiway 3-way line must exist in exported lines
            mw_line = chart.line("L:UTG.r/HJ.c>BB")
            self.assertIsNotNone(mw_line)

            # 4. Persistent live server: 3-way flop search with asymmetric stacks + off-tree bet
            with sv2.SolverV2Server(bp_path, buckets_file=bkt_path) as srv:
                req = {
                    "board": "Ks7d2c",
                    "starting_pot_bb": 7.5,
                    "stacks_bb": [15.0, 35.0, 60.0],  # asymmetric stacks -> side pot capable
                    "ranges": [
                        "KK,77,22,AKs,AQs,KQs,KJs,QJs,JTs,T9s,98s,76s,65s,A5s,A4s,88,99,TT,JJ",
                        "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,KQs,KJs,QJs,AKo,AQo,KQo",
                        "QQ,JJ,TT,99,88,77,66,AQs,AJs,ATs,KQs,KJs,QJs,JTs,T9s,98s,87s,AQo,KQo",
                    ],
                    "preflop_key": "F:UTG.r/HJ.c/BB.c",
                    "actions": [
                        {"kind": "check", "to_bb": 0.0},
                        {"kind": "bet", "to_bb": 1.65},  # off-tree 22% pot bet!
                    ],
                    "time_budget_ms": 400,
                    "k_continuations": 4,
                    "hero_player": 2,
                    "hero_combo": "7h7c",
                    "num_threads": 4,
                }
                res = srv.search(req)
                self.assertGreater(res["iterations"], 100)
                self.assertEqual(res["player"], 2)
                self.assertIsNotNone(res.get("hero_freqs"))
                self.assertIsNotNone(res.get("hero_evs_bb"))
                self.assertAlmostEqual(sum(res["hero_freqs"]), 1.0, places=3)
                # Middle set (77 on Ks7d2c) facing a 22% bet should have strongly positive EV & rarely fold
                act_kinds = [a["kind"] for a in res["actions"]]
                fold_idx = act_kinds.index("fold")
                self.assertLess(res["hero_freqs"][fold_idx], 0.15)
                self.assertGreater(max(res["hero_evs_bb"]), 3.0)

                # Test HUD adapter (`advise_multiway_v2`)
                hand = {
                    "id": 1,
                    "street": "flop",
                    "board": ["Ks", "7d", "2c"],
                    "hero": "7h7c",
                    "in_hand": [0, 3, 5],
                    "positions": {"0": "BTN", "3": "BB", "5": "UTG"},
                    "start": {"flop": {"pot": 7.5, "stacks": {0: 60.0, 3: 15.0, 5: 35.0}}},
                    "actions": [
                        {"street": "preflop", "seat": 5, "pos": "UTG", "action": "raise", "to": 2.2},
                        {"street": "preflop", "seat": 0, "pos": "BTN", "action": "call", "to": 2.2},
                        {"street": "preflop", "seat": 3, "pos": "BB", "action": "call", "to": 2.2},
                        {"street": "flop", "seat": 3, "pos": "BB", "action": "check", "to": 0.0},
                        {"street": "flop", "seat": 5, "pos": "UTG", "action": "bet", "to": 1.65},
                    ],
                }
                w = np.zeros(169)
                for h in ("AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "AKs", "AQs", "KQs", "JTs", "98s"):
                    w[HAND_INDEX[h]] = 1.0
                ranges = {"weights": {"UTG": w, "BTN": w, "BB": w}}
                adv, why = sv2.advise_multiway_v2(srv, hand, ranges, time_budget_ms=300)
                self.assertIsNone(why)
                self.assertIsNotNone(adv)
                self.assertEqual(adv["engine"], "solver_v2")
                self.assertGreater(len(adv["actions"]), 1)

            # 5. Duplicate-deal 8-seat match arena: blueprint vs 7 random agents
            mat = sv2.run_match(
                bp_path,
                buckets_file=bkt_path,
                deals=1000,
                agents="blueprint,random,random,random,random,random,random,random",
                threads=4,
            )
            bp_wr = mat["results"][0]["bb_per_100"]
            self.assertGreater(bp_wr, 20.0, f"expected blueprint to crush random agents, got {bp_wr} bb/100")

    def test_find_best_blueprint_discovery(self):
        bp, bkt = sv2.find_best_blueprint()
        priority = [
            ("bp_n6_s100_cash_server_max_800bkt.bp", "buckets_800"),
            ("bp_n8_s100_cash_server_max_400bkt.bp", "buckets_400"),
            ("bp_n6_s100_cash_local_max_300bkt.bp", "buckets_300"),
            ("bp_n6_s100_cash_r5c3_200bkt.bp", "buckets_200"),
            ("bp_n8_s100_desktop_deep_200bkt.bp", "buckets_200"),
        ]
        for bp_name, bkt_prefix in priority:
            cand = os.path.join(sv2.DATA_DIR, bp_name)
            if os.path.isfile(cand):
                self.assertEqual(bp, os.path.abspath(cand))
                self.assertIsNotNone(bkt)
                self.assertTrue(os.path.basename(bkt).startswith(bkt_prefix))
                break

    def test_solver_v2_confidence_ratings(self):
        def mk_chart(progress, notes=(), method="solver_v2 · 3-way live search · 5B 200-bucket blueprint continuations"):
            return {
                "actions": [],
                "freqs": None,
                "title": "Flop · 3-way · BB vs UTG and HJ",
                "method": method,
                "postflop": {
                    "status": "ready",
                    "message": None,
                    "notes": list(notes),
                    "advice": {"hand": "7h7c", "actions": [{"label": "Check", "kind": "check", "freq": 1.0}]},
                    "refining": False,
                    "equity": None,
                    "progress": progress,
                },
            }

        # 3-way flop with 5B blueprint + >=50k iters -> Solved
        c3 = confidence.rate(mk_chart({
            "engine": "solver_v2", "exact_hu": False, "n_players": 3, "street": "flop",
            "has_blueprint": True, "iteration": 3_800_000, "exploit_pct": None, "secs": 5.0,
        }))
        self.assertEqual(c3["level"], "solved", c3)
        self.assertIn("3-way flop", c3["detail"])
        self.assertIn("5B blueprint", c3["detail"])

        # HU Turn/River exact_hu <= 0.5% -> Solved
        chu = confidence.rate(mk_chart(
            {"engine": "solver_v2", "exact_hu": True, "n_players": 2, "street": "river",
             "has_blueprint": True, "iteration": 150, "exploit_pct": 0.07, "secs": 0.03},
            method="solver_v2 exact CFR+ · heads-up · unabstracted turn/river",
        ))
        self.assertEqual(chu["level"], "solved", chu)
        self.assertIn("exact CFR+", chu["detail"])

        # 3-way river (no rollouts needed) -> Solved even without blueprint
        cr3 = confidence.rate(mk_chart({
            "engine": "solver_v2", "exact_hu": False, "n_players": 3, "street": "river",
            "has_blueprint": False, "iteration": 2_500_000, "exploit_pct": None, "secs": 5.0,
        }))
        self.assertEqual(cr3["level"], "solved", cr3)
        self.assertIn("high confidence", cr3["detail"])

        # 5-way flop -> Caution (honest about 4+ way approximated continuations, NOT Estimate)
        c5 = confidence.rate(mk_chart({
            "engine": "solver_v2", "exact_hu": False, "n_players": 5, "street": "flop",
            "has_blueprint": True, "iteration": 1_200_000, "exploit_pct": None, "secs": 5.0,
        }))
        self.assertEqual(c5["level"], "caution", c5)
        self.assertIn("5-way", c5["detail"])

        # 3-way flop without blueprint -> Caution
        c_nobp = confidence.rate(mk_chart({
            "engine": "solver_v2", "exact_hu": False, "n_players": 3, "street": "flop",
            "has_blueprint": False, "iteration": 1_000_000, "exploit_pct": None, "secs": 5.0,
        }))
        self.assertEqual(c_nobp["level"], "caution", c_nobp)
        self.assertIn("without blueprint", c_nobp["detail"])

    def test_milestone3_v2_preflop_multiway_and_3way_ranges(self):
        v2_npz = os.path.join(sv2.DATA_DIR, "v2_n8_s100_d1p00_desktop_deep_200bkt.npz")
        if not os.path.isfile(v2_npz):
            self.skipTest("5B 200-bucket preflop export not present")

        from preflop_hud.solved import SolvedCharts

        charts = SolvedCharts()
        # 1. Store skips under-trained 20M 40bb lean export and serves 5B 100bb for >=50bb only
        self.assertIsNotNone(charts.v2_charts.get(8, 100.0, 1.0, ""))
        self.assertIsNotNone(charts.v2_charts.get(8, 60.0, 1.0, ""))
        self.assertIsNone(charts.v2_charts.get(8, 40.0, 1.0, ""))   # 20M lean skipped; 40 < 0.5*100
        self.assertIsNone(charts.v2_charts.get(6, 100.0, 1.0, ""))  # non-8max falls back

        # 2. HU preflop STILL uses GTOpen (not solver_v2) even at 100bb
        hu_spot = {"type": "RFI", "eff_bb": 100.0, "n_players": 8, "hero_pos": "CO",
                   "hero": {"bet": 0.0, "total": 100.0}, "raises": [], "limpers": [], "dead": 1.0}
        hu_ch, _ = charts.chart(hu_spot)
        self.assertEqual(hu_ch["source"], "gtopen")

        # 3. Multiway preflop BB vs UTG open + HJ call at 100bb -> solver_v2, realistic folds, green Solved!
        def mw_spot(eff):
            return {
                "type": "VS_OPEN", "eff_bb": eff, "n_players": 8, "hero_pos": "BB",
                "hero": {"pos": "BB", "bet": 1.0, "posted": 1.0, "total": eff},
                "raises": [
                    {"pos": "UTG", "bet": 2.3, "total": eff},
                    {"pos": "HJ", "bet": 2.3, "total": eff},
                ],
                "limpers": [], "dead": 1.0,
                "line": [("UTG", "r"), ("HJ", "c")],
            }

        sp100 = mw_spot(100.0)
        ch100, msg100 = charts.chart(sp100)
        self.assertIsNone(msg100)
        self.assertEqual(ch100["source"], "solver_v2")
        self.assertTrue(ch100["multiway"])
        self.assertIsNone(ch100["note"])
        self.assertGreater(ch100["pct"]["fold"], 50.0)   # realistic BB defense (not GTOpen's 0-1%)
        r100 = confidence.rate(ch100, None, sp100)
        self.assertEqual(r100["level"], "solved", r100)
        self.assertIn("solver_v2", r100["detail"])

        # 4. At 60bb (>=50bb, >15% away from 100bb) -> solver_v2 with honest off-depth Caution (NOT Estimate)
        sp60 = mw_spot(60.0)
        ch60, _ = charts.chart(sp60)
        self.assertEqual(ch60["source"], "solver_v2")
        r60 = confidence.rate(ch60, None, sp60)
        self.assertEqual(r60["level"], "caution", r60)
        self.assertIn("100bb", r60["detail"])

        # 5. At 35bb (<50bb) -> falls back to GTOpen
        sp35 = mw_spot(35.0)
        ch35, _ = charts.chart(sp35)
        self.assertEqual(ch35["source"], "gtopen")

        # 6. Postflop build_ranges for 3-way SRP at 100bb -> solver_v2 line-by-line with ZERO caveats!
        POS8 = {"0": "BB", "1": "UTG", "2": "UTG1", "3": "LJ", "4": "HJ", "5": "CO", "6": "BTN", "7": "SB"}

        def mk_act(street, seat, action, to=None):
            return {"street": street, "seat": seat, "pos": POS8[str(seat)], "action": action, "to": to}

        pre_3w = [
            mk_act("preflop", 1, "raise", 2.3), mk_act("preflop", 2, "fold"),
            mk_act("preflop", 3, "fold"), mk_act("preflop", 4, "call", 2.3),
            mk_act("preflop", 5, "fold"), mk_act("preflop", 6, "fold"),
            mk_act("preflop", 7, "fold"), mk_act("preflop", 0, "call", 2.3),
        ]
        h_3w_100 = {
            "id": 301, "hero": "7h7c", "street": "flop", "board": ["Ks", "7d", "2c"],
            "in_hand": [0, 1, 4], "allin": [], "positions": dict(POS8), "notes": [],
            "start": {
                "preflop": {"pot": None, "dead": 1.0, "stacks": {0: 100.0, 1: 100.0, 4: 100.0}},
                "flop": {"pot": 8.4, "dead": None, "stacks": {0: 97.7, 1: 97.7, 4: 97.7}},
            },
            "actions": pre_3w,
        }
        rng100, why = pf.build_ranges(h_3w_100, charts.node, None, multiway=True)
        self.assertIsNone(why)
        self.assertIn("solver_v2", rng100["source"])
        self.assertEqual(rng100["notes"], [])

        # At 60bb -> solver_v2 ranges with honest off-depth note
        h_3w_60 = dict(h_3w_100, start={
            "preflop": {"pot": None, "dead": 1.0, "stacks": {0: 60.0, 1: 60.0, 4: 60.0}},
            "flop": {"pot": 8.4, "dead": None, "stacks": {0: 57.7, 1: 57.7, 4: 57.7}},
        })
        rng60, why = pf.build_ranges(h_3w_60, charts.node, None, multiway=True)
        self.assertIsNone(why)
        self.assertIn("solver_v2", rng60["source"])
        self.assertTrue(any("100bb blueprint" in n for n in rng60["notes"]), rng60["notes"])

        # 7. Postflop build_ranges for 3-way 3-BET pot (BTN open, SB call, BB squeeze, BTN+SB call)!
        pre_3bet_3w = [
            mk_act("preflop", 1, "fold"), mk_act("preflop", 2, "fold"),
            mk_act("preflop", 3, "fold"), mk_act("preflop", 4, "fold"),
            mk_act("preflop", 5, "fold"),
            mk_act("preflop", 6, "raise", 2.3),
            mk_act("preflop", 7, "call", 2.3),
            mk_act("preflop", 0, "raise", 11.5),
            mk_act("preflop", 6, "call", 11.5),
            mk_act("preflop", 7, "call", 11.5),
        ]
        h_3bet_3w = {
            "id": 302, "hero": "AhKh", "street": "flop", "board": ["Kd", "9c", "4s"],
            "in_hand": [0, 6, 7], "allin": [], "positions": dict(POS8), "notes": [],
            "start": {
                "preflop": {"pot": None, "dead": 1.0, "stacks": {0: 100.0, 6: 100.0, 7: 100.0}},
                "flop": {"pot": 35.5, "dead": None, "stacks": {0: 88.5, 6: 88.5, 7: 88.5}},
            },
            "actions": pre_3bet_3w,
        }
        rng_3b, why_3b = pf.build_ranges(h_3bet_3w, charts.node, None, multiway=True)
        self.assertIsNone(why_3b)
        self.assertIn("solver_v2", rng_3b["source"])
        self.assertEqual(set(rng_3b["weights"].keys()), {"BTN", "SB", "BB"})

    def test_5way_search_exact_hu_and_hybrid_postflop_engine(self):
        POS8 = {"0": "BB", "1": "UTG", "2": "UTG1", "3": "LJ", "4": "HJ", "5": "CO", "6": "BTN", "7": "SB"}

        def mk_act(street, seat, action, to=None):
            return {"street": street, "seat": seat, "pos": POS8[str(seat)], "action": action, "to": to}

        # Compact realistic preflop lookup (14 playable hand classes) so solves are ultra-fast in tests
        play_classes = ("AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "AKs", "AQs", "KQs", "QJs", "JTs", "T9s")

        def fast_lookup(n, eff, dead, game, key):
            acts = ["fold", "call", "raise", "check", "allin"]
            strat = np.zeros((len(acts), 169), dtype=float)
            for cls in play_classes:
                strat[:, HAND_INDEX[cls]] = 1.0
            return {"actions": acts, "strategy": strat, "reach": np.ones(169)}, "GTOpen 100bb preflop charts"

        def wait_ready(engine, hand_obj, timeout=15.0):
            deadline = time.time() + timeout
            while True:
                v0 = engine.version
                ch = engine.advise(hand_obj, None)
                st = ch["postflop"]["status"]
                if st != "solving":
                    return ch
                if time.time() > deadline:
                    self.fail(f"timed out waiting for solve: {ch['postflop']}")
                t_wait = time.time() + 0.5
                while engine.version == v0 and time.time() < t_wait:
                    time.sleep(0.02)

        with sv2.SolverV2Server(blueprint_path=None) as srv:
            # --- 1. Exact HU Turn completed-street carry + HU River solved confidence ---
            res_turn = srv.search({
                "board": "Kh9h4c2s",
                "starting_pot_bb": 16.0,
                "stacks_bb": [84.0, 84.0],
                "ranges": [
                    "KK,99,44,KQs,QJs,JTs,T9s,Ah5h,76s",
                    "AA,KK,QQ,99,AKs,AQs,KQs,AhJh,76s",
                ],
                "menu": {"bet_pcts": [75], "raise_pcts": [], "bet_allin": False, "raise_allin": True, "max_raises": 2},
                "actions": [{"kind": "check"}, {"kind": "bet", "to_bb": 12.0}, {"kind": "call", "to_bb": 12.0}],
                "time_budget_ms": 2000,
                "num_threads": 4,
            })
            self.assertTrue(res_turn["street_ended"])
            self.assertIsNone(res_turn.get("player"))
            self.assertIsNotNone(res_turn.get("exploit_pct"))
            self.assertLess(res_turn["exploit_pct"], 0.5)
            self.assertEqual(len(res_turn["carry_ranges"]), 2)
            self.assertGreater(len(res_turn["carry_ranges"][0]), 0)
            self.assertGreater(len(res_turn["carry_ranges"][1]), 0)

            res_riv = srv.search({
                "board": "Kh9h4c2s7d",
                "starting_pot_bb": 24.0,
                "stacks_bb": [76.0, 76.0],
                "ranges": [
                    "KK,99,44,KQs,QJs,JTs,T9s,Ah5h,76s",
                    "AA,KK,QQ,99,AKs,AQs,KQs,AhJh,76s",
                ],
                "hero_player": 0,
                "hero_combo": "KdQd",
                "time_budget_ms": 2000,
                "num_threads": 4,
            })
            self.assertFalse(res_riv["street_ended"])
            self.assertEqual(res_riv["player"], 0)
            self.assertLess(res_riv["exploit_pct"], 0.25)
            adv_riv = sv2.format_hud_advice(res_riv, {"hero": "KdQd"}, equity=0.61)
            self.assertIsNotNone(adv_riv)
            self.assertAlmostEqual(sum(a["freq"] for a in adv_riv["actions"]), 1.0, places=2)
            self.assertEqual(adv_riv["equity"], 0.61)

            # --- 2. Hybrid PostflopEngine: 3-way BET flop -> 3-way turn (fold) -> HU River (exact_hu!) ---
            eng = pf.PostflopEngine(fast_lookup, v2_server=srv, use_v2=True, v2_time_ms=350)
            try:
                pre_3w = [
                    mk_act("preflop", 1, "raise", 2.5),
                    mk_act("preflop", 2, "fold"),
                    mk_act("preflop", 3, "fold"),
                    mk_act("preflop", 4, "call", 2.5),
                    mk_act("preflop", 5, "fold"),
                    mk_act("preflop", 6, "fold"),
                    mk_act("preflop", 7, "fold"),
                    mk_act("preflop", 0, "call", 2.5),
                ]
                flop_bet = [
                    mk_act("flop", 0, "check", 0.0),
                    mk_act("flop", 1, "bet", 3.0),
                    mk_act("flop", 4, "call", 3.0),
                    mk_act("flop", 0, "call", 3.0),
                ]
                hand_turn = {
                    "id": 42,
                    "hero": "7h7c",
                    "street": "turn",
                    "board": ["Ks", "7d", "2c", "9s"],
                    "in_hand": [0, 1, 4],
                    "allin": [],
                    "positions": dict(POS8),
                    "hero_turn": True,
                    "notes": [],
                    "start": {
                        "preflop": {"pot": None, "dead": 1.0, "stacks": {0: 100.0, 1: 100.0, 4: 100.0}},
                        "flop": {"pot": 9.0, "dead": None, "stacks": {0: 97.5, 1: 97.5, 4: 97.5}},
                        "turn": {"pot": 18.0, "dead": None, "stacks": {0: 94.5, 1: 94.5, 4: 94.5}},
                    },
                    "actions": pre_3w + flop_bet,
                }
                ch_t = wait_ready(eng, hand_turn)
                self.assertEqual(ch_t["postflop"]["status"], "ready", ch_t["postflop"])
                self.assertEqual(ch_t["postflop"]["progress"]["engine"], "solver_v2")
                self.assertIsNotNone(ch_t["postflop"]["advice"])
                self.assertGreater(len(ch_t["postflop"]["advice"]["actions"]), 1)
                self.assertGreaterEqual(len(eng._v2_carry), 1)
                rat_t = confidence.rate(ch_t)
                self.assertEqual(rat_t["level"], "caution")
                self.assertIn("solver_v2", rat_t["detail"])

                # Now HJ folds on turn -> HU river solved automatically via exact_hu!
                turn_acts = [
                    mk_act("turn", 0, "check", 0.0),
                    mk_act("turn", 1, "bet", 9.0),
                    mk_act("turn", 4, "fold", 0.0),
                    mk_act("turn", 0, "call", 9.0),
                ]
                hand_riv = dict(
                    hand_turn,
                    street="river",
                    board=["Ks", "7d", "2c", "9s", "4d"],
                    in_hand=[0, 1],
                    start=dict(
                        hand_turn["start"],
                        river={"pot": 36.0, "dead": None, "stacks": {0: 85.5, 1: 85.5}},
                    ),
                    actions=pre_3w + flop_bet + turn_acts,
                )
                ch_r = wait_ready(eng, hand_riv)
                self.assertEqual(ch_r["postflop"]["status"], "ready", ch_r["postflop"])
                self.assertTrue(ch_r["postflop"]["progress"]["exact_hu"])
                self.assertLess(ch_r["postflop"]["progress"]["exploit_pct"], 0.5)
                self.assertIn("exact CFR+", ch_r["method"])

                # --- 3. 5-way flop live solving inside PostflopEngine ---
                pre_5w = [
                    mk_act("preflop", 1, "raise", 2.5),
                    mk_act("preflop", 2, "fold"),
                    mk_act("preflop", 3, "call", 2.5),
                    mk_act("preflop", 4, "call", 2.5),
                    mk_act("preflop", 5, "call", 2.5),
                    mk_act("preflop", 6, "fold"),
                    mk_act("preflop", 7, "fold"),
                    mk_act("preflop", 0, "call", 2.5),
                ]
                hand_5w = {
                    "id": 99,
                    "hero": "KdQd",
                    "street": "flop",
                    "board": ["Kh", "9h", "4c"],
                    "in_hand": [0, 1, 3, 4, 5],
                    "allin": [],
                    "positions": dict(POS8),
                    "hero_turn": True,
                    "notes": [],
                    "start": {
                        "preflop": {"pot": None, "dead": 1.0, "stacks": {0: 100.0, 1: 100.0, 3: 60.0, 4: 80.0, 5: 90.0}},
                        "flop": {"pot": 14.0, "dead": None, "stacks": {0: 97.5, 1: 97.5, 3: 57.5, 4: 77.5, 5: 87.5}},
                    },
                    "actions": pre_5w,
                }
                ch_5 = wait_ready(eng, hand_5w)
                self.assertEqual(ch_5["postflop"]["status"], "ready", ch_5["postflop"])
                self.assertIn("5-way", ch_5["title"])
                self.assertIsNotNone(ch_5["postflop"]["advice"])
                self.assertEqual(ch_5["postflop"]["progress"]["engine"], "solver_v2")
            finally:
                eng.close()

            # --- 4. HU GTOpen VRAM-error automatic fallback to solver_v2 exact_hu ---
            def failing_gtopen(path, body=None):
                raise RuntimeError("HTTP 400: tree too large (9804 MB > cap 9719 MB)")

            eng_fb = pf.PostflopEngine(fast_lookup, api=failing_gtopen, v2_server=srv, use_v2=True, v2_time_ms=1000)
            try:
                pre_hu = [
                    mk_act("preflop", 1, "raise", 2.5),
                    mk_act("preflop", 2, "fold"),
                    mk_act("preflop", 3, "fold"),
                    mk_act("preflop", 4, "fold"),
                    mk_act("preflop", 5, "fold"),
                    mk_act("preflop", 6, "fold"),
                    mk_act("preflop", 7, "fold"),
                    mk_act("preflop", 0, "call", 2.5),
                ]
                hand_hu_flop = {
                    "id": 77,
                    "hero": "KdQd",
                    "street": "flop",
                    "board": ["Kh", "9h", "4c"],
                    "in_hand": [0, 1],
                    "allin": [],
                    "positions": dict(POS8),
                    "hero_turn": True,
                    "notes": [],
                    "start": {
                        "preflop": {"pot": None, "dead": 1.0, "stacks": {0: 100.0, 1: 100.0}},
                        "flop": {"pot": 6.5, "dead": None, "stacks": {0: 97.5, 1: 97.5}},
                    },
                    "actions": pre_hu,
                }
                ch_fb = wait_ready(eng_fb, hand_hu_flop)
                self.assertEqual(ch_fb["postflop"]["status"], "ready", ch_fb["postflop"])
                self.assertEqual(ch_fb["postflop"]["progress"]["engine"], "solver_v2")
                self.assertTrue(any("GTOpen unavailable" in n for n in ch_fb["postflop"]["notes"]))
                self.assertIsNotNone(ch_fb["postflop"]["advice"])
            finally:
                eng_fb.close()


if __name__ == "__main__":
    unittest.main()
