"""Tests for wiring all .bp blueprints via BlueprintRegistry and GTO/Exploit + MTT/Cash switches."""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
import threading
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from preflop_hud import confidence, gtopen, modes, postflop as pf, server, solver_v2 as sv2  # noqa: E402
from preflop_hud.cards import HAND_INDEX  # noqa: E402
from preflop_hud.solved import EXPLOIT_PREFLOP_NOTE, ICM_EXPLOIT_PREFLOP_NOTE, SolvedCharts  # noqa: E402


def _write_fake_bp(
    path: str,
    *,
    preset: str,
    num_players: int,
    stack_bb: float,
    ante_bb: float = 0.0,
    rake_pct: float = 0.05,
    rake_cap_bb: float = 3.0,
    limp_mode: str = "sb",
    max_postflop_players: int = 3,
    buckets: int = 300,
    iterations: int = 1_000_000_000,
) -> str:
    cfg = {
        "preset": preset,
        "num_players": num_players,
        "stack_bb": stack_bb,
        "ante_bb": ante_bb,
        "rake_pct": rake_pct,
        "rake_cap_bb": rake_cap_bb,
        "limp_mode": limp_mode,
        "max_postflop_players": max_postflop_players,
        "flop_buckets": buckets,
        "turn_buckets": buckets,
        "river_buckets": buckets,
    }
    cfg_bytes = json.dumps(cfg).encode("utf-8")
    with open(path, "wb") as f:
        f.write(b"SV2BPR01")
        f.write(struct.pack("<I", len(cfg_bytes)))
        f.write(cfg_bytes)
        f.write(struct.pack("<QQQ", iterations, 0, 0))
    return path


def _write_v2_npz(path: str, *, n: int, stack: int, dead: float, tag: str, profile: str, raise_hands: list[str]):
    strat = np.zeros((2, 169), np.float32)
    strat[0] = 1.0
    for h in raise_hands:
        strat[:, HAND_INDEX[h]] = [0.0, 1.0]
    reach = np.ones(169, np.float32)
    idx_obj = {
        "keys": ["L:UTG.r/HJ.c>BB"],
        "actions": [["fold", "raise"]],
        "row": [0],
        "prob": [0.05],
        "rare": [0.10],
        "facing": [2.3],
    }
    meta = {
        "export_version": gtopen.EXPORT_VERSION,
        "engine": "solver_v2",
        "profile": profile,
        "n": n,
        "stack": stack,
        "dead": dead,
        "limp": False,
        "tag": tag,
        "iterations": 500_000_000,
        "gap_total": 0.0,
        "params": {},
        "spots": {"RFI:CO": {"actions": ["fold", "raise"], "low_reach": False}},
        "lines": {"count": 1, "min_prob": 1e-5},
    }
    np.savez_compressed(
        path,
        RFI__CO__strategy=strat,
        RFI__CO__reach=reach,
        lines__strategy=np.round(strat * 255.0).astype(np.uint8),
        lines__reach=np.round(reach[None, :] * 255.0).astype(np.uint8),
        lines__index=np.frombuffer(json.dumps(idx_obj).encode(), dtype=np.uint8),
        meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8),
    )


def test_modes_profile_support():
    g = modes.normalize(None)
    assert g["mode"] == "tournament" and g["profile"] == "gto"
    ge = modes.normalize({"mode": "cash", "profile": "exploit"})
    assert ge["mode"] == "cash" and ge["profile"] == "exploit"
    assert "Exploit" in modes.describe(ge)
    assert modes.describe({"mode": "cash", "profile": "gto"}) == "Cash · 5% rake, 3bb cap"
    try:
        modes.normalize({"profile": "hyper_lag"})
        raise AssertionError("accepted invalid profile")
    except ValueError:
        pass
    print("modes profile OK")


def test_real_workspace_blueprints_wired():
    # 1. Explicit repo-local directory still routes local blueprints cleanly
    reg_loc = sv2.BlueprintRegistry(data_dir=sv2._REPO_DATA_DIR)
    names_loc = {os.path.basename(e["path"]) for e in reg_loc.entries}
    if names_loc:
        assert len(names_loc) >= 3, names_loc
        mtt_sel = reg_loc.select(mode="mtt", profile="gto", num_players=8, stack_bb=100.0)
        assert mtt_sel is not None and mtt_sel["mode"] == "mtt"
        assert os.path.basename(mtt_sel["path"]) == "bp_n8_s100_desktop_deep_200bkt.bp"
        assert mtt_sel["buckets_file"] and os.path.isfile(mtt_sel["buckets_file"])
        cash6_sel = reg_loc.select(mode="cash", profile="gto", num_players=6, stack_bb=100.0, rake_pct=0.05)
        assert cash6_sel is not None and cash6_sel["mode"] == "cash"
        assert os.path.basename(cash6_sel["path"]) == "bp_n6_s100_cash_local_max_300bkt.bp"
        assert cash6_sel["buckets_file"] and os.path.isfile(cash6_sel["buckets_file"])
        hu_sel = reg_loc.select(mode="cash", profile="gto", num_players=2, stack_bb=200.0, rake_pct=0.0)
        assert hu_sel is not None and hu_sel["num_players"] == 2
        assert os.path.basename(hu_sel["path"]) == "bp_n2_s200_hu200_multi_400bkt.bp"
        assert hu_sel["buckets_file"] and os.path.isfile(hu_sel["buckets_file"])

    # 2. Default BlueprintRegistry / find_best_turn_net / find_best_blueprint honor config.json automatically
    cfg = server.load_config()
    srv_dir = cfg.get("solver_v2_data_dir")
    if srv_dir and os.path.isdir(srv_dir):
        reg = sv2.BlueprintRegistry()
        assert len(reg.entries) >= 76, len(reg.entries)
        tvn = sv2.find_best_turn_net()
        assert tvn is not None and os.path.basename(tvn) == "turn_valuenet_server_ultra.tvn", tvn
        bp, bkt = sv2.find_best_blueprint()
        assert bp is not None and os.path.basename(bp) == "bp_n6_s100_cash_5w_server_1600bkt.bp", bp
        assert bkt is not None and os.path.basename(bkt) == "buckets_1600_v2.bkt", bkt
    print("real workspace & default config blueprints OK")


def test_registry_auto_refresh():
    with tempfile.TemporaryDirectory() as d:
        _write_fake_bp(os.path.join(d, "bp_n6_s100_cash_300bkt.bp"), preset="6max_cash", num_players=6, stack_bb=100)
        reg = sv2.BlueprintRegistry(data_dir=d)
        st1 = reg.status(mode="cash", profile="exploit", num_players=6, stack_bb=100, rake_pct=0.05)
        assert st1["count"] == 1 and not st1["profile_matched"] and not st1["has_exploit"]

        # Drop an Exploit .bp into the same folder: picked up automatically without recreating registry
        _write_fake_bp(
            os.path.join(d, "bp_n6_s100_cash_exploit_300bkt.bp"),
            preset="6max_cash",
            num_players=6,
            stack_bb=100,
            limp_mode="all",
        )
        st2 = reg.status(mode="cash", profile="exploit", num_players=6, stack_bb=100, rake_pct=0.05)
        assert st2["count"] == 2 and st2["profile_matched"] and st2["has_exploit"]
        assert st2["selected"] == "bp_n6_s100_cash_exploit_300bkt.bp"
    print("registry auto-refresh OK")


def test_postflop_engine_routes_all_four_profiles():
    POS8 = {"0": "BB", "1": "UTG", "2": "UTG1", "3": "LJ", "4": "HJ", "5": "CO", "6": "BTN", "7": "SB"}
    play_classes = ("AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "AKs", "AQs", "KQs")

    def fast_lookup(n, eff, dead, game, key):
        acts = ["fold", "call", "raise", "check", "allin"]
        strat = np.zeros((len(acts), 169), dtype=float)
        for cls in play_classes:
            strat[:, HAND_INDEX[cls]] = 1.0
        d = {"actions": acts, "strategy": strat, "reach": np.ones(169)}
        if key.startswith("V2L:"):
            d.update({"engine": "solver_v2", "stack": 100.0, "max_postflop": 3})
            return d, "solver_v2 5B 100bb preflop charts"
        return d, "GTOpen 100bb preflop charts"

    def wait_ready(eng, hand_obj, game, timeout=5.0):
        deadline = time.time() + timeout
        while True:
            v0 = eng.version
            ch = eng.advise(hand_obj, game)
            if ch["postflop"]["status"] != "solving":
                return ch
            assert time.time() < deadline, f"timed out waiting: {ch['postflop']}"
            t_wait = time.time() + 0.1
            while eng.version == v0 and time.time() < t_wait:
                time.sleep(0.01)

    calls: list[str] = []

    class FakeV2Server:
        def __init__(self, blueprint_path=None, buckets_file=None, turn_net_path=None, **_kw):
            self.blueprint_path = blueprint_path
            self.buckets_file = buckets_file
            self.turn_net_path = turn_net_path
            self.closed = False

        def start(self):
            return {"ready": True, "has_blueprint": bool(self.blueprint_path), "has_turn_net": bool(self.turn_net_path)}

        def search(self, req):
            calls.append(os.path.basename(self.blueprint_path or ""))
            return {
                "iterations": 250_000,
                "player": 0,
                "street_ended": False,
                "actions": [{"kind": "check", "to_bb": 0.0, "label": "Check"},
                            {"kind": "bet", "to_bb": 4.0, "label": "Bet 4 (50%)"}],
                "hero_freqs": [0.7, 0.3],
                "hero_evs_bb": [5.1, 4.9],
                "range_freqs": [0.65, 0.35],
            }

        def cancel(self):
            return True

        def close(self):
            self.closed = True

    with tempfile.TemporaryDirectory() as d:
        _write_fake_bp(os.path.join(d, "bp_n8_s100_mtt_200bkt.bp"), preset="8max_mtt", num_players=8, stack_bb=100, ante_bb=0.125, rake_pct=0.0, rake_cap_bb=0.0, buckets=200, iterations=5_000_000_000)
        _write_fake_bp(os.path.join(d, "bp_n8_s100_mtt_exploit_200bkt.bp"), preset="8max_mtt", num_players=8, stack_bb=100, ante_bb=0.125, rake_pct=0.0, rake_cap_bb=0.0, limp_mode="all", buckets=200, iterations=1_000_000_000)
        _write_fake_bp(os.path.join(d, "bp_n6_s100_cash_300bkt.bp"), preset="6max_cash", num_players=6, stack_bb=100, rake_pct=0.05, rake_cap_bb=3.0, buckets=300, iterations=260_000_000)
        _write_fake_bp(os.path.join(d, "bp_n6_s100_cash_exploit_300bkt.bp"), preset="6max_cash", num_players=6, stack_bb=100, rake_pct=0.05, rake_cap_bb=3.0, limp_mode="all", buckets=300, iterations=500_000_000)

        hand_3w = {
            "id": 700,
            "hero": "7h7c",
            "street": "flop",
            "board": ["Ks", "7d", "2c"],
            "in_hand": [0, 1, 4],
            "allin": [],
            "positions": dict(POS8),
            "hero_turn": True,
            "notes": [],
            "start": {
                "preflop": {"pot": None, "dead": 1.0, "stacks": {0: 100.0, 1: 100.0, 4: 100.0}},
                "flop": {"pot": 9.0, "dead": None, "stacks": {0: 97.5, 1: 97.5, 4: 97.5}},
            },
            "actions": [
                {"street": "preflop", "seat": 1, "pos": "UTG", "action": "raise", "to": 2.5},
                {"street": "preflop", "seat": 4, "pos": "HJ", "action": "call", "to": 2.5},
                {"street": "preflop", "seat": 0, "pos": "BB", "action": "call", "to": 2.5},
            ],
        }

        reg = sv2.BlueprintRegistry(data_dir=d, turn_net_path=None)
        with mock.patch.object(sv2, "SolverV2Server", FakeV2Server):
            eng = pf.PostflopEngine(fast_lookup, use_v2=True, v2_registry=reg, v2_time_ms=500)
            try:
                # 1. MTT GTO -> bp_n8_s100_mtt_200bkt.bp
                ch1 = wait_ready(eng, hand_3w, {"mode": "tournament", "profile": "gto"})
                assert ch1["postflop"]["progress"]["blueprint"] == "bp_n8_s100_mtt_200bkt.bp", ch1
                assert ch1["postflop"]["progress"]["blueprint_profile"] == "gto"
                assert confidence.rate(ch1)["level"] == "solved"

                # 2. Switch same hand to MTT Exploit -> bp_n8_s100_mtt_exploit_200bkt.bp (no stale cache!)
                ch2 = wait_ready(eng, hand_3w, {"mode": "tournament", "profile": "exploit"})
                assert ch2["postflop"]["progress"]["blueprint"] == "bp_n8_s100_mtt_exploit_200bkt.bp", ch2
                assert ch2["postflop"]["progress"]["blueprint_profile"] == "exploit"
                assert not any("no exploit blueprint" in n for n in ch2["postflop"]["notes"])
                assert "Exploit" in confidence.rate(ch2)["detail"]

                # 3. Switch same hand to Cash GTO -> bp_n6_s100_cash_300bkt.bp
                ch3 = wait_ready(eng, hand_3w, {"mode": "cash", "profile": "gto"})
                assert ch3["postflop"]["progress"]["blueprint"] == "bp_n6_s100_cash_300bkt.bp", ch3
                assert ch3["postflop"]["progress"]["blueprint_profile"] == "gto"

                # 4. Switch same hand to Cash Exploit -> bp_n6_s100_cash_exploit_300bkt.bp
                ch4 = wait_ready(eng, hand_3w, {"mode": "cash", "profile": "exploit"})
                assert ch4["postflop"]["progress"]["blueprint"] == "bp_n6_s100_cash_exploit_300bkt.bp", ch4
                assert ch4["postflop"]["progress"]["blueprint_profile"] == "exploit"
                assert len(calls) == 4, calls
            finally:
                eng.close()
                reg.close()

        # 5. Fallback note when Exploit is requested but only GTO .bp exists
        with tempfile.TemporaryDirectory() as d_gto:
            _write_fake_bp(os.path.join(d_gto, "bp_n8_s100_mtt_200bkt.bp"), preset="8max_mtt", num_players=8, stack_bb=100, ante_bb=0.125, rake_pct=0.0, rake_cap_bb=0.0, buckets=200)
            reg2 = sv2.BlueprintRegistry(data_dir=d_gto, turn_net_path=None)
            with mock.patch.object(sv2, "SolverV2Server", FakeV2Server):
                eng2 = pf.PostflopEngine(fast_lookup, use_v2=True, v2_registry=reg2, v2_time_ms=500)
                try:
                    ch_fb = wait_ready(eng2, hand_3w, {"mode": "tournament", "profile": "exploit"})
                    assert ch_fb["postflop"]["progress"]["blueprint"] == "bp_n8_s100_mtt_200bkt.bp"
                    assert any("no exploit blueprint" in n for n in ch_fb["postflop"]["notes"]), ch_fb["postflop"]["notes"]
                finally:
                    eng2.close()
                    reg2.close()
    print("PostflopEngine 4-profile routing & fallback OK")


def test_solved_charts_profile_routing():
    with tempfile.TemporaryDirectory() as tmp:
        gto_dir = os.path.join(tmp, "gtopen")
        v2_dir = os.path.join(tmp, "v2")
        os.makedirs(gto_dir)
        os.makedirs(v2_dir)

        _write_v2_npz(os.path.join(v2_dir, "v2_n8_s100_d1p00_gto.npz"), n=8, stack=100, dead=1.0, tag="", profile="gto", raise_hands=["AA"])
        _write_v2_npz(os.path.join(v2_dir, "v2_n8_s100_d1p00_exploit.npz"), n=8, stack=100, dead=1.0, tag="", profile="exploit", raise_hands=["AA", "KK", "72o"])

        charts = SolvedCharts(gtopen_dir=gto_dir, v2_dir=v2_dir, preflop_lib_dir=gto_dir)

        rfi = {"type": "RFI", "eff_bb": 100.0, "n_players": 8, "hero_pos": "CO",
               "hero": {"bet": 0.0, "total": 100.0}, "raises": [], "limpers": [], "dead": 1.0}
        # Exploit mode uses the Exploit v2 preflop chart directly!
        ch_exp, _ = charts.chart(rfi, {"mode": "tournament", "profile": "exploit"})
        assert ch_exp["source"] == "solver_v2" and ch_exp["profile"] == "exploit"
        assert ch_exp["freqs"][HAND_INDEX["72o"]][ch_exp["actions"].index("raise")] == 1.0
        assert ch_exp["note"] is None

        # Multiway line in GTO mode NEVER leaks Exploit chart
        mw_spot = {
            "type": "VS_OPEN", "eff_bb": 100.0, "n_players": 8, "hero_pos": "BB",
            "hero": {"pos": "BB", "bet": 1.0, "posted": 1.0, "total": 100.0},
            "raises": [{"pos": "UTG", "bet": 2.3, "total": 100.0}, {"pos": "HJ", "bet": 2.3, "total": 100.0}],
            "limpers": [], "dead": 1.0, "line": [("UTG", "r"), ("HJ", "c")],
        }
        ch_mw_gto, _ = charts.chart(mw_spot, {"mode": "tournament", "profile": "gto"})
        assert ch_mw_gto["source"] == "solver_v2" and ch_mw_gto["profile"] == "gto"
        assert ch_mw_gto["freqs"][HAND_INDEX["72o"]][ch_mw_gto["actions"].index("raise")] == 0.0
        ch_mw_exp, _ = charts.chart(mw_spot, {"mode": "tournament", "profile": "exploit"})
        assert ch_mw_exp["source"] == "solver_v2" and ch_mw_exp["profile"] == "exploit"
        assert ch_mw_exp["freqs"][HAND_INDEX["72o"]][ch_mw_exp["actions"].index("raise")] == 1.0

        # When no exploit .npz exists (e.g. cash), Exploit falls back to GTO with honest note
        rfi_cash = dict(rfi, dead=0.0)
        # Put a GTOpen cash export so fallback doesn't wait on HUD CFR
        strat = np.zeros((2, 169), np.float32)
        strat[0] = 1.0
        strat[:, HAND_INDEX["QQ"]] = [0.0, 1.0]
        gto_meta = {"source": "gtopen", "export_version": gtopen.EXPORT_VERSION, "n": 8, "stack": 100, "dead": 0.0,
                    "limp": False, "tag": "_cash_r5c3", "iterations": 1, "gap_total": 0.0, "params": {},
                    "spots": {"RFI:CO": {"actions": ["fold", "raise"], "low_reach": False}}}
        np.savez_compressed(
            os.path.join(gto_dir, gtopen.game_name(8, 100, 0.0, False, {"mode": "cash"}) + ".npz"),
            RFI__CO__strategy=strat,
            RFI__CO__reach=np.ones(169, np.float32),
            meta=np.frombuffer(json.dumps(gto_meta).encode(), dtype=np.uint8),
        )
        ch_fb, _ = charts.chart(rfi_cash, {"mode": "cash", "profile": "exploit"})
        assert ch_fb["source"] == "gtopen" and EXPLOIT_PREFLOP_NOTE in (ch_fb.get("note") or "")
    print("SolvedCharts profile routing OK")


def test_server_api_and_switches_html():
    orig_cfg = server.CONFIG
    try:
        with tempfile.TemporaryDirectory() as td:
            server.CONFIG = os.path.join(td, "config.json")
            app = server.App()
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(app))
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                def post(path, payload):
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req) as resp:
                        return resp.status, json.loads(resp.read().decode())

                code, res = post("/api/game", {"mode": "cash", "profile": "exploit"})
                assert code == 200 and res["ok"] is True
                assert res["game"]["mode"] == "cash" and res["game"]["profile"] == "exploit"
                assert res["blueprints"] is not None

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state") as r:
                    st = json.loads(r.read().decode())
                assert st["game"]["mode"] == "cash"
                assert st["game"]["profile"] == "exploit"
                assert "blueprints" in st["game"]

                # Persisted cleanly in config.json
                with open(server.CONFIG, encoding="utf-8") as f:
                    saved = json.load(f)
                assert saved["game"]["mode"] == "cash" and saved["game"]["profile"] == "exploit"

                # Invalid profile rejected with 400
                try:
                    post("/api/game", {"profile": "bad_profile"})
                    raise AssertionError("expected 400 for invalid profile")
                except urllib.error.HTTPError as e:
                    assert e.code == 400

                # Compact ICM stage round-trip via /api/game
                for stage in ("bubble", "t2", "ft"):
                    code, res = post("/api/game", {"mode": "tournament", "icm_stage": stage})
                    assert code == 200 and res["ok"] is True
                    assert res["game"]["mode"] == "tournament" and res["game"]["icm_stage"] == stage
                code, res = post("/api/game", {"mode": "cash"})
                assert code == 200 and res["game"]["mode"] == "cash" and res["game"]["icm_stage"] is None

                # HTML page has both switches and the compact ICM stage selector (Chip EV | Bubble | T2 | FT)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
                    html = r.read().decode("utf-8")
                assert 'id="swProfile"' in html and 'id="swMode"' in html and 'id="swIcm"' in html
                assert 'id="profGto"' in html and 'id="profExploit"' in html
                assert 'id="modeMtt"' in html and 'id="modeCash"' in html
                assert 'id="icmChip"' in html and 'id="icmBubble"' in html
                assert 'id="icmT2"' in html and 'id="icmFt"' in html
                assert 'id="icmStage"' not in html
            finally:
                httpd.shutdown()
                httpd.server_close()
                if app._bp_registry is not None:
                    app._bp_registry.close()
    finally:
        server.CONFIG = orig_cfg
    print("server API & switches HTML OK")


def test_multi_dir_registry_and_charts():
    with tempfile.TemporaryDirectory() as d_srv, tempfile.TemporaryDirectory() as d_loc:
        # Primary server dir has 6-max 1600bkt Cash GTO + Exploit; local dir has HU 200bb + TurnValueNet
        _write_fake_bp(os.path.join(d_srv, "bp_n6_s100_cash_5w_server_1600bkt.bp"), preset="6max_cash_5w_server", num_players=6, stack_bb=100, rake_pct=0.05, max_postflop_players=5, buckets=1600, iterations=15_000_000_000)
        _write_fake_bp(os.path.join(d_srv, "bp_n6_s100_cash_limp_5w_exploit_600bkt.bp"), preset="6max_cash_limp_5w", num_players=6, stack_bb=100, rake_pct=0.05, limp_mode="all", max_postflop_players=5, buckets=600, iterations=10_000_000_000)
        _write_fake_bp(os.path.join(d_loc, "bp_n2_s200_hu200_multi_400bkt.bp"), preset="hu200_multi", num_players=2, stack_bb=200, rake_pct=0.0, rake_cap_bb=0.0, max_postflop_players=2, buckets=400, iterations=5_000_000_000)
        tvn_loc = os.path.join(d_loc, "turn_valuenet_local_max.tvn")
        with open(tvn_loc, "wb") as f:
            f.write(b"SV2TVN02")

        reg = sv2.BlueprintRegistry(data_dir=[d_srv, d_loc])
        assert len(reg.entries) == 3
        assert reg.turn_net_path == tvn_loc
        s_c6 = reg.select(mode="cash", profile="gto", num_players=6, stack_bb=100, rake_pct=0.05)
        s_exp = reg.select(mode="cash", profile="exploit", num_players=6, stack_bb=100, rake_pct=0.05)
        s_hu = reg.select(mode="cash", profile="gto", num_players=2, stack_bb=200, rake_pct=0.0)
        assert s_c6 and os.path.basename(s_c6["path"]) == "bp_n6_s100_cash_5w_server_1600bkt.bp"
        assert s_exp and os.path.basename(s_exp["path"]) == "bp_n6_s100_cash_limp_5w_exploit_600bkt.bp"
        assert s_hu and os.path.basename(s_hu["path"]) == "bp_n2_s200_hu200_multi_400bkt.bp"

        # Server dir + local dir NPZ charts merge seamlessly
        _write_v2_npz(os.path.join(d_srv, "bp_n8_s100_mtt_limp_5w_exploit_300bkt_preflop.npz"), n=8, stack=100, dead=1.0, tag="", profile="exploit", raise_hands=["AA", "72o"])
        _write_v2_npz(os.path.join(d_loc, "v2_n2_s200_gto.npz"), n=2, stack=200, dead=0.0, tag="_cash_r0c0", profile="gto", raise_hands=["AA"])
        store = sv2.SolverV2ChartStore(directory=[d_srv, d_loc])
        c_exp = store.get(8, 100.0, 1.0, "", profile="exploit")
        c_hu = store.get(2, 200.0, 0.0, "_cash_r0c0", profile="gto")
        assert c_exp is not None and c_exp.meta["profile"] == "exploit"
        assert c_hu is not None and c_hu.meta["n"] == 2
    print("multi-dir registry & charts OK")


def test_configured_server_dir_live():
    cfg = server.load_config()
    srv_dir = cfg.get("solver_v2_data_dir")
    if not srv_dir or not os.path.isdir(srv_dir):
        print("skipping configured server dir live check (dir not mounted)")
        return
    app = server.App()
    try:
        dirs = app._v2_data_dirs()
        assert os.path.normcase(os.path.abspath(srv_dir)) == os.path.normcase(os.path.abspath(dirs[0])), dirs
        reg = app._get_bp_registry()
        assert reg.turn_net_path is not None and os.path.isfile(reg.turn_net_path)
        for mode, prof, n, stack in (
            ("mtt", "gto", 8, 100.0),
            ("mtt", "exploit", 8, 100.0),
            ("cash", "gto", 6, 100.0),
            ("cash", "exploit", 8, 100.0),
        ):
            st = reg.status(mode=mode, profile=prof, num_players=n, stack_bb=stack, rake_pct=0.05 if mode == "cash" else 0.0)
            assert st["selected"] is not None, (mode, prof, st)
            assert st["profile_matched"] is True, (mode, prof, st)
            assert os.path.normcase(os.path.abspath(st["selected_dir"])) == os.path.normcase(os.path.abspath(srv_dir)), st

        # Live preflop Exploit chart served directly from A:\Poker\data\solver_v2 without fallback note!
        app._ensure_solved()
        rfi_mtt = {"type": "RFI", "eff_bb": 100.0, "n_players": 8, "hero_pos": "CO",
                   "hero": {"bet": 0.0, "total": 100.0}, "raises": [], "limpers": [], "dead": 1.0}
        ch_mtt_exp, _ = app.engine.solved.chart(rfi_mtt, {"mode": "tournament", "profile": "exploit"})
        assert ch_mtt_exp["source"] == "solver_v2" and ch_mtt_exp["profile"] == "exploit" and ch_mtt_exp["note"] is None, ch_mtt_exp

        rfi_cash = {"type": "RFI", "eff_bb": 100.0, "n_players": 8, "hero_pos": "CO",
                    "hero": {"bet": 0.0, "total": 100.0}, "raises": [], "limpers": [], "dead": 0.0}
        ch_cash_exp, _ = app.engine.solved.chart(rfi_cash, {"mode": "cash", "profile": "exploit"})
        assert ch_cash_exp["source"] == "solver_v2" and ch_cash_exp["profile"] == "exploit" and ch_cash_exp["note"] is None, ch_cash_exp
        print(f"configured server dir live OK: {st['count']} blueprints ({st['gto_count']} GTO, {st['exploit_count']} Exploit)")
    finally:
        if app._bp_registry is not None:
            app._bp_registry.close()


def test_intermediate_tables_limp_fallback_and_5way_notes():
    cfg = server.load_config()
    srv_dir = cfg.get("solver_v2_data_dir")
    if not srv_dir or not os.path.isdir(srv_dir):
        print("skipping live A: drive gap tests (dir not mounted)")
        return

    charts = SolvedCharts()  # Must pick up A:\Poker\data\solver_v2 via config.json automatically!

    # 1. Intermediate table sizes: 5/6/7-handed MTT -> 8-max MTT (including 7p UTG -> UTG1 remap!)
    for n_mtt, dead, hero_pos in ((7, 0.875, "UTG"), (6, 0.75, "LJ"), (5, 0.625, "HJ")):
        rfi = {
            "type": "RFI", "eff_bb": 50.0, "n_players": n_mtt, "hero_pos": hero_pos,
            "hero": {"bet": 0.0, "total": 50.0}, "raises": [], "limpers": [], "dead": dead,
        }
        ch_exp, _ = charts.chart(rfi, {"mode": "tournament", "profile": "exploit"})
        assert ch_exp is not None and ch_exp["source"] == "solver_v2" and ch_exp["profile"] == "exploit", (n_mtt, ch_exp)

        # Multiway line on 6p/7p MTT
        mw_line = [("UTG", "c"), ("LJ", "c")] if n_mtt == 7 else [("LJ", "c"), ("HJ", "c")]
        mw_spot = {
            "type": "LIMPED", "eff_bb": 50.0, "n_players": n_mtt, "hero_pos": "BTN",
            "hero": {"pos": "BTN", "bet": 0.0, "posted": 0.0, "total": 50.0},
            "raises": [], "limpers": [{"pos": p, "bet": 1.0, "total": 50.0} for p, _ in mw_line],
            "dead": dead, "line": mw_line,
        }
        ch_mw, err = charts.chart(mw_spot, {"mode": "tournament", "profile": "exploit"})
        assert ch_mw is not None and ch_mw["source"] == "solver_v2", (n_mtt, err)
        assert "5-way postflop played out" in ch_mw["method"], ch_mw["method"]
        assert "4+ way" not in (ch_mw.get("note") or ""), ch_mw.get("note")

    # 2. Intermediate Cash table sizes: 3/4/5-handed Cash -> 6-max Cash
    for n_cash, hero_pos in ((5, "HJ"), (4, "CO"), (3, "BTN")):
        rfi_c = {
            "type": "RFI", "eff_bb": 100.0, "n_players": n_cash, "hero_pos": hero_pos,
            "hero": {"bet": 0.0, "total": 100.0}, "raises": [], "limpers": [], "dead": 0.0,
        }
        ch_c, _ = charts.chart(rfi_c, {"mode": "cash", "profile": "exploit"})
        assert ch_c is not None and ch_c["source"] == "solver_v2" and ch_c["profile"] == "exploit", (n_cash, ch_c)

    # 3. Cash GTO early-position limp falls through from 1600bkt -> limp_5w GTO chart!
    v2c_limp, d_limp = charts.v2_charts.get_for_line(
        6, 100.0, 0.0, "_cash_r5c3", "L:BTN.c/SB.c>BB", profile="gto"
    )
    assert v2c_limp is not None and d_limp is not None
    assert "limp" in os.path.basename(v2c_limp.path).lower(), v2c_limp.path

    # 4. 4-way & 5-way pot on a 5w blueprint: max_postflop == 5 and ZERO 4+ way showdown warning!
    spot_4w = {
        "type": "LIMPED", "eff_bb": 50.0, "n_players": 8, "hero_pos": "BB",
        "hero": {"pos": "BB", "bet": 1.0, "posted": 1.0, "total": 50.0},
        "raises": [],
        "limpers": [{"pos": p, "bet": 1.0, "total": 50.0} for p in ("UTG", "UTG1", "LJ")],
        "dead": 1.0,
        "line": [("UTG", "c"), ("UTG1", "c"), ("LJ", "c")],
    }
    ch_4w, err_4w = charts.chart(spot_4w, {"mode": "tournament", "profile": "exploit"})
    assert ch_4w is not None and ch_4w["source"] == "solver_v2", err_4w
    assert "5-way postflop played out" in ch_4w["method"], ch_4w["method"]
    assert "priced by showdown equity" not in (ch_4w.get("note") or ""), ch_4w.get("note")

    node_4w, _ = charts.node(8, 50.0, 1.0, {"mode": "tournament", "profile": "exploit"}, "V2L:UTG.c/UTG1.c/LJ.c>BB")
    assert node_4w is not None and node_4w.get("max_postflop") == 5, node_4w
    print("intermediate tables, GTO limp fallback & 5-way notes OK")


def test_hud_icm_5way_and_postflop_range_routing():
    cfg = server.load_config()
    srv_dir = cfg.get("solver_v2_data_dir")
    if not srv_dir or not os.path.isdir(srv_dir):
        print("skipping live HUD ICM/5-way/postflop range tests (dir not mounted)")
        return

    charts = SolvedCharts()

    # 1. ICM stage takes strict priority over Chip-EV Exploit (both short-stack live & grid)
    for eff in (8.0, 20.0):
        rfi_ft = {
            "type": "RFI", "eff_bb": eff, "n_players": 6, "hero_pos": "LJ",
            "hero": {"bet": 0.0, "total": eff}, "raises": [], "limpers": [], "dead": 0.75,
            "behind": [{"pos": p, "total": eff, "bet": 1.0 if p == "BB" else (0.5 if p == "SB" else 0.0)}
                       for p in ("HJ", "CO", "BTN", "SB", "BB")],
            "pot": 2.25,
        }
        ch_icm_exp, err = charts.chart(rfi_ft, {"mode": "tournament", "profile": "exploit", "icm_stage": "ft"})
        assert ch_icm_exp is not None and ch_icm_exp["source"] == "gtopen", (eff, ch_icm_exp, err)
        assert "ICM" in ch_icm_exp["method"], ch_icm_exp["method"]
        assert ICM_EXPLOIT_PREFLOP_NOTE in (ch_icm_exp.get("note") or ""), ch_icm_exp.get("note")

    # 2. 4-way flop uses exact Ultra 5w solver_v2 ranges (not mw.multiway_plan proxy)
    pos8 = {"0": "BB", "1": "UTG", "2": "UTG1", "3": "LJ", "4": "HJ", "5": "CO", "6": "BTN", "7": "SB"}
    hand_4w = {
        "id": 901, "hero": "AsKd", "street": "flop", "board": ["Ks", "7d", "2c"],
        "in_hand": [0, 1, 2, 3], "allin": [], "positions": pos8, "hero_turn": True, "notes": [],
        "start": {
            "preflop": {"pot": 2.5, "dead": 1.0, "stacks": {0: 50.0, 1: 50.0, 2: 50.0, 3: 50.0}},
            "flop": {"pot": 5.0, "dead": None, "stacks": {0: 49.0, 1: 49.0, 2: 49.0, 3: 49.0}},
        },
        "actions": [
            {"street": "preflop", "seat": 1, "pos": "UTG", "action": "call", "to": 1.0},
            {"street": "preflop", "seat": 2, "pos": "UTG1", "action": "call", "to": 1.0},
            {"street": "preflop", "seat": 3, "pos": "LJ", "action": "call", "to": 1.0},
            {"street": "preflop", "seat": 0, "pos": "BB", "action": "check", "to": 1.0},
        ],
    }
    rng_4w, why_4w = pf.build_ranges(hand_4w, charts.node, {"mode": "tournament", "profile": "exploit"}, multiway=True)
    assert rng_4w is not None, why_4w
    assert "solver_v2" in rng_4w["source"] and len(rng_4w["weights"]) == 4, rng_4w["source"]

    # 3. Cash Exploit HU flop seeds ranges from Ultra Cash Exploit solver_v2 (not GTO preflop_lib)
    pos6 = {"0": "BB", "1": "LJ", "2": "HJ", "3": "CO", "4": "BTN", "5": "SB"}
    hand_cash_hu = {
        "id": 902, "hero": "AsKd", "street": "flop", "board": ["Ks", "7d", "2c"],
        "in_hand": [0, 4], "allin": [], "positions": pos6, "hero_turn": True, "notes": [],
        "start": {
            "preflop": {"pot": 1.5, "dead": 0.0, "stacks": {0: 100.0, 4: 100.0}},
            "flop": {"pot": 5.5, "dead": None, "stacks": {0: 97.5, 4: 97.5}},
        },
        "actions": [
            {"street": "preflop", "seat": 4, "pos": "BTN", "action": "raise", "to": 2.5},
            {"street": "preflop", "seat": 0, "pos": "BB", "action": "call", "to": 2.5},
        ],
    }
    rng_ce, why_ce = pf.build_ranges(hand_cash_hu, charts.node, {"mode": "cash", "profile": "exploit", "rake_pct": 5.0, "rake_cap": 3.0})
    assert rng_ce is not None, why_ce
    assert "solver_v2" in rng_ce["source"] and "Exploit" in rng_ce["source"], rng_ce["source"]
    rng_cg, why_cg = pf.build_ranges(hand_cash_hu, charts.node, {"mode": "cash", "profile": "gto", "rake_pct": 5.0, "rake_cap": 3.0})
    assert rng_cg is not None, why_cg
    assert "Exact Preflop Library" in rng_cg["source"], rng_cg["source"]

    # 4. MTT GTO 200bb & Cash GTO 5p flops seed ranges from Ultra solver_v2 (not 100bb GTOpen/HUD CFR)
    hand_mtt_200 = {
        "id": 903, "hero": "AsKd", "street": "flop", "board": ["Ks", "7d", "2c"],
        "in_hand": [0, 6], "allin": [], "positions": pos8, "hero_turn": True, "notes": [],
        "start": {
            "preflop": {"pot": 2.5, "dead": 1.0, "stacks": {0: 200.0, 6: 200.0}},
            "flop": {"pot": 6.0, "dead": None, "stacks": {0: 197.7, 6: 197.7}},
        },
        "actions": [
            {"street": "preflop", "seat": 6, "pos": "BTN", "action": "raise", "to": 2.3},
            {"street": "preflop", "seat": 0, "pos": "BB", "action": "call", "to": 2.3},
        ],
    }
    rng_m200, why_m200 = pf.build_ranges(hand_mtt_200, charts.node, {"mode": "tournament", "profile": "gto"})
    assert rng_m200 is not None, why_m200
    assert "solver_v2" in rng_m200["source"] and "200bb" in rng_m200["source"], rng_m200["source"]

    pos5 = {"0": "BB", "1": "HJ", "2": "CO", "3": "BTN", "4": "SB"}
    hand_cash_5p = {
        "id": 904, "hero": "AsKd", "street": "flop", "board": ["Ks", "7d", "2c"],
        "in_hand": [0, 3], "allin": [], "positions": pos5, "hero_turn": True, "notes": [],
        "start": {
            "preflop": {"pot": 1.5, "dead": 0.0, "stacks": {0: 100.0, 3: 100.0}},
            "flop": {"pot": 5.5, "dead": None, "stacks": {0: 97.5, 3: 97.5}},
        },
        "actions": [
            {"street": "preflop", "seat": 3, "pos": "BTN", "action": "raise", "to": 2.5},
            {"street": "preflop", "seat": 0, "pos": "BB", "action": "call", "to": 2.5},
        ],
    }
    rng_c5, why_c5 = pf.build_ranges(hand_cash_5p, charts.node, {"mode": "cash", "profile": "gto", "rake_pct": 5.0, "rake_cap": 3.0})
    assert rng_c5 is not None, why_c5
    assert "solver_v2" in rng_c5["source"], rng_c5["source"]
    print("HUD ICM priority, 4/5-way ranges & postflop range routing OK")


def test_prebuilt_windows_exe_fallback():
    if os.name != "nt":
        return
    pre = sv2.prebuilt_exe_path()
    assert pre is not None and os.path.isfile(pre), pre
    orig_isfile = os.path.isfile
    built = os.path.join(sv2.CRATE_DIR, "target", "release", "solver_v2.exe")

    def fake_isfile(p):
        if os.path.normcase(os.path.abspath(p)) == os.path.normcase(os.path.abspath(built)):
            return False
        return orig_isfile(p)

    with mock.patch("os.path.isfile", side_effect=fake_isfile):
        resolved = sv2.exe_path()
        assert os.path.normcase(os.path.abspath(resolved)) == os.path.normcase(os.path.abspath(pre)), resolved
    print("prebuilt Windows solver_v2.exe fallback OK")


def test_late_flop_join_and_aligned_search_actions():
    pos6 = {"0": "BB", "1": "LJ", "2": "HJ", "3": "CO", "4": "BTN", "5": "SB"}
    # 1. `build_search_request` aligns missing check before a later seat's bet on an unbet street
    hand_skip = {
        "id": 950, "hero": "AsKd", "street": "flop", "board": ["Ks", "7d", "2c"],
        "in_hand": [0, 3, 4], "allin": [], "positions": pos6, "hero_turn": True, "notes": [],
        "start": {"flop": {"pot": 7.5, "dead": None, "stacks": {0: 97.5, 3: 97.5, 4: 97.5}}},
        "actions": [
            {"street": "preflop", "seat": 3, "pos": "CO", "action": "raise", "to": 2.5},
            {"street": "preflop", "seat": 4, "pos": "BTN", "action": "call", "to": 2.5},
            {"street": "preflop", "seat": 0, "pos": "BB", "action": "call", "to": 2.5},
            # BB (seat 0) checked, CO (seat 3) checked (omitted!), BTN (seat 4) bet 3.0
            {"street": "flop", "seat": 0, "pos": "BB", "action": "check", "to": None},
            {"street": "flop", "seat": 4, "pos": "BTN", "action": "bet", "to": 3.0},
        ],
    }
    w_all = np.full(169, 0.5, dtype=float)
    rng_stub = {"weights": {"BB": w_all, "CO": w_all, "BTN": w_all}, "line": "CO open, BTN call, BB call",
                "source": "stub", "notes": []}
    req, why = sv2.build_search_request(hand_skip, rng_stub, {"mode": "cash", "profile": "gto"})
    assert why is None and req is not None, why
    assert req["actions"] == [
        {"kind": "check", "to_bb": 0.0},
        {"kind": "check", "to_bb": 0.0},
        {"kind": "bet", "to_bb": 3.0},
    ], req["actions"]

    # 2. Genuine postflop join ("joined on the flop") still solves with Caution-flagged estimated ranges
    hand_late = {
        "id": 951, "hero": "AsKd", "street": "flop", "board": ["Ks", "7d", "2c"],
        "in_hand": [0, 4], "allin": [], "positions": pos6, "hero_turn": True,
        "notes": ["joined on the flop: earlier streets weren't seen"],
        "start": {"flop": {"pot": 5.5, "dead": None, "stacks": {0: 97.5, 4: 97.5}}},
        "actions": [],
    }
    play_classes = ("AA", "KK", "QQ", "JJ", "TT", "AKs", "AQs", "AKo")

    def stub_lookup(n, eff, dead, game, key):
        acts = ["fold", "call", "raise", "check", "allin"]
        strat = np.zeros((len(acts), 169), dtype=float)
        for cls in play_classes:
            strat[:, HAND_INDEX[cls]] = 1.0
        return {"actions": acts, "strategy": strat, "reach": np.ones(169)}, "stub charts"

    est = pf._estimate_late_flop_ranges(hand_late, stub_lookup, {"mode": "cash", "profile": "gto"})
    assert est is not None and set(est["weights"]) == {"BTN", "BB"}, est
    assert "single-raised pot" in est["line"] and any("joined after preflop" in n for n in est["notes"]), est
    print("late-flop range estimation & search action alignment OK")


def test_auto_ram_budgeting_and_mmap_selection():
    # 1. Cross-platform RAM detection & default budgets across 8 / 16 / 32 / 64 GB machines
    ram = sv2.detect_system_ram_gb()
    assert ram is None or ram >= 2.0, ram
    assert sv2.default_max_loaded_gb(8.0) == 3.6
    assert sv2.default_max_loaded_gb(16.0) == 7.2
    assert sv2.default_max_loaded_gb(32.0) == 14.4
    assert sv2.default_max_loaded_gb(64.0) == 24.0
    with mock.patch.object(sv2, "detect_system_ram_gb", return_value=None):
        assert sv2.default_max_loaded_gb() == 8.0

    # 2. mmap dramatically shrinks estimated daemon RAM vs eager mode
    meta_6m = {"file_size_gb": 9.48, "policy_entries": 9_444_856_500, "buckets": 1600}
    meta_8m = {"file_size_gb": 15.21, "policy_entries": 14_203_565_674, "buckets": 400}
    assert sv2.estimate_daemon_ram_gb(meta_6m, use_mmap=True) < 1.0
    assert sv2.estimate_daemon_ram_gb(meta_6m, use_mmap=False) > 10.0
    assert sv2.estimate_daemon_ram_gb(meta_8m, use_mmap=True) < 3.0
    assert sv2.estimate_daemon_ram_gb(meta_8m, use_mmap=False) > 16.0

    # 3. BlueprintRegistry filters oversized blueprints cleanly when RAM budget is tight
    with tempfile.TemporaryDirectory() as d:
        # Big 8-max 400bkt (policy_entries = 14.2B -> ~2.5 GB mmap, ~17 GB eager)
        big_p = os.path.join(d, "bp_n8_s100_cash_5w_server_400bkt.bp")
        small_p = os.path.join(d, "bp_n6_s100_cash_300bkt.bp")
        _write_fake_bp(small_p, preset="6max_cash", num_players=6, stack_bb=100, buckets=300)
        cfg_big = {
            "preset": "8max_cash_5w_server", "num_players": 8, "stack_bb": 100.0,
            "ante_bb": 0.0, "rake_pct": 0.05, "rake_cap_bb": 3.0, "limp_mode": "sb",
            "max_postflop_players": 5, "flop_buckets": 400, "turn_buckets": 400, "river_buckets": 400,
        }
        cb = json.dumps(cfg_big).encode("utf-8")
        with open(big_p, "wb") as f:
            f.write(b"SV2BPR01")
            f.write(struct.pack("<I", len(cb)))
            f.write(cb)
            f.write(struct.pack("<QQQ", 10_000_000_000, 14_203_565_674, 0))

        # Tight 1.5 GB budget skips the ~2.5 GB 8-max blueprint and picks the ~0.3 GB 6-max blueprint
        reg_tight = sv2.BlueprintRegistry(data_dir=d, max_loaded_gb=1.5, use_mmap=True)
        sel_tight = reg_tight.select(mode="cash", profile="gto", num_players=8, stack_bb=100, rake_pct=0.05)
        assert sel_tight is not None and os.path.basename(sel_tight["path"]) == "bp_n6_s100_cash_300bkt.bp", sel_tight

        # 4.0 GB budget with mmap comfortably selects the 15 GB 8-max blueprint (~2.5 GB RAM)
        reg_mid = sv2.BlueprintRegistry(data_dir=d, max_loaded_gb=4.0, use_mmap=True)
        sel_mid = reg_mid.select(mode="cash", profile="gto", num_players=8, stack_bb=100, rake_pct=0.05)
        assert sel_mid is not None and os.path.basename(sel_mid["path"]) == "bp_n8_s100_cash_5w_server_400bkt.bp", sel_mid
        st = reg_mid.status(mode="cash", profile="gto", num_players=8, stack_bb=100, rake_pct=0.05)
        assert st["mmap"] is True and st["max_loaded_gb"] == 4.0 and st["selected_ram_gb"] < 3.0, st
    print("auto-RAM budgeting & mmap selection OK")


def test_multiway_4way_and_6way_limped_pots():
    cfg = server.load_config()
    srv_dir = cfg.get("solver_v2_data_dir")
    if not srv_dir or not os.path.isdir(srv_dir):
        print("skipping multiway limp test (dir not mounted)")
        return
    charts = SolvedCharts()
    hand_4w = {
        "id": 910, "hero": "AhKd", "street": "flop", "board": ["Ts", "7d", "2c"],
        "in_hand": [0, 3, 4, 5], "allin": [], "hero_turn": True, "notes": [],
        "positions": {"0": "BB", "1": "UTG", "2": "UTG1", "3": "LJ", "4": "HJ", "5": "CO", "6": "BTN", "7": "SB"},
        "actions": [
            {"street": "preflop", "seat": 1, "pos": "UTG", "action": "fold", "to": None},
            {"street": "preflop", "seat": 2, "pos": "UTG1", "action": "fold", "to": None},
            {"street": "preflop", "seat": 3, "pos": "LJ", "action": "call", "to": 1.0},
            {"street": "preflop", "seat": 4, "pos": "HJ", "action": "call", "to": 1.0},
            {"street": "preflop", "seat": 5, "pos": "CO", "action": "call", "to": 1.0},
            {"street": "preflop", "seat": 6, "pos": "BTN", "action": "fold", "to": None},
            {"street": "preflop", "seat": 7, "pos": "SB", "action": "fold", "to": None},
            {"street": "preflop", "seat": 0, "pos": "BB", "action": "check", "to": None},
        ],
        "start": {
            "preflop": {"pot": 2.5, "dead": 1.0, "stacks": {0: 50.0, 3: 50.0, 4: 50.0, 5: 50.0}},
            "flop": {"pot": 5.5, "stacks": {0: 49.0, 3: 49.0, 4: 49.0, 5: 49.0}},
        },
    }
    for game in (
        {"mode": "tournament", "profile": "exploit"},
        {"mode": "tournament", "profile": "gto"},
        {"mode": "tournament", "profile": "exploit", "icm_stage": "ft"},
    ):
        rng, why = pf.build_ranges(hand_4w, charts.node, game, multiway=True)
        assert why is None and rng is not None, (game, why)
        assert "limp preflop charts" in rng["source"], (game, rng["source"])
        assert not any("would open-raise" in n for n in rng["notes"]), (game, rng["notes"])
        assert set(rng["weights"]) == {"LJ", "HJ", "CO", "BB"}

    # Preflop BB vs 3 limpers must also serve the solver_v2 limp chart in GTO and ICM modes
    spot_bb = {
        "type": "LIMPED", "eff_bb": 50.0, "n_players": 8, "hero_pos": "BB",
        "hero": {"seat": 0, "pos": "BB", "bet": 1.0, "total": 50.0},
        "limpers": [{"pos": p, "bet": 1.0, "total": 50.0} for p in ("LJ", "HJ", "CO")],
        "raises": [], "behind": [], "dead": 1.0,
        "line": [("LJ", "c"), ("HJ", "c"), ("CO", "c")],
    }
    for game in (
        {"mode": "tournament", "profile": "exploit"},
        {"mode": "tournament", "profile": "gto"},
        {"mode": "tournament", "profile": "exploit", "icm_stage": "ft"},
    ):
        ch, msg = charts.chart(spot_bb, game)
        assert ch is not None and ch["source"] == "solver_v2", (game, msg)

    # 6-way limped pot also succeeds from the limp blueprint
    hand_6w = dict(hand_4w, in_hand=[0, 1, 2, 3, 4, 5], actions=[
        {"street": "preflop", "seat": 1, "pos": "UTG", "action": "call", "to": 1.0},
        {"street": "preflop", "seat": 2, "pos": "UTG1", "action": "call", "to": 1.0},
        {"street": "preflop", "seat": 3, "pos": "LJ", "action": "call", "to": 1.0},
        {"street": "preflop", "seat": 4, "pos": "HJ", "action": "call", "to": 1.0},
        {"street": "preflop", "seat": 5, "pos": "CO", "action": "call", "to": 1.0},
        {"street": "preflop", "seat": 6, "pos": "BTN", "action": "fold", "to": None},
        {"street": "preflop", "seat": 7, "pos": "SB", "action": "fold", "to": None},
        {"street": "preflop", "seat": 0, "pos": "BB", "action": "check", "to": None},
    ], start={
        "preflop": {"pot": 2.5, "dead": 1.0, "stacks": {i: 50.0 for i in (0, 1, 2, 3, 4, 5)}},
        "flop": {"pot": 7.5, "stacks": {i: 49.0 for i in (0, 1, 2, 3, 4, 5)}},
    })
    rng6, why6 = pf.build_ranges(hand_6w, charts.node, {"mode": "tournament", "profile": "exploit"}, multiway=True)
    assert why6 is None and rng6 is not None and len(rng6["weights"]) == 6
    print("4-way & 6-way limped pot blueprint routing OK")


if __name__ == "__main__":
    test_modes_profile_support()
    test_real_workspace_blueprints_wired()
    test_registry_auto_refresh()
    test_multi_dir_registry_and_charts()
    test_configured_server_dir_live()
    test_intermediate_tables_limp_fallback_and_5way_notes()
    test_hud_icm_5way_and_postflop_range_routing()
    test_prebuilt_windows_exe_fallback()
    test_late_flop_join_and_aligned_search_actions()
    test_auto_ram_budgeting_and_mmap_selection()
    test_multiway_4way_and_6way_limped_pots()
    test_postflop_engine_routes_all_four_profiles()
    test_solved_charts_profile_routing()
    test_server_api_and_switches_html()
    print("all blueprint wiring tests passed")
