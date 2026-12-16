"""config.json saves & solver data-folder wiring: python tests/test_config.py"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from preflop_hud import gtopen, server, solver_v2 as sv2  # noqa: E402
from preflop_hud.cards import HAND_INDEX  # noqa: E402


def _write_fake_bp(path: str, *, preset: str, num_players: int, stack_bb: float,
                   ante_bb: float = 0.0, rake_pct: float = 0.05, buckets: int = 800,
                   iterations: int = 1_000_000_000) -> str:
    cfg = {
        "preset": preset, "num_players": num_players, "stack_bb": stack_bb,
        "ante_bb": ante_bb, "rake_pct": rake_pct, "rake_cap_bb": 3.0 if rake_pct else 0.0,
        "limp_mode": "sb", "max_postflop_players": 5,
        "flop_buckets": buckets, "turn_buckets": buckets, "river_buckets": buckets,
    }
    raw = json.dumps(cfg).encode("utf-8")
    with open(path, "wb") as f:
        f.write(b"SV2BPR01")
        f.write(struct.pack("<I", len(raw)))
        f.write(raw)
        f.write(struct.pack("<QQQ", iterations, 0, 0))
    return path


def _write_fake_npz(path: str, *, n: int, stack: int, dead: float, tag: str, profile: str = "gto"):
    strat = np.zeros((2, 169), np.float32)
    strat[0] = 1.0
    strat[:, HAND_INDEX["AA"]] = [0.0, 1.0]
    reach = np.ones(169, np.float32)
    idx_obj = {"keys": ["L:UTG.r>BB"], "actions": [["fold", "raise"]],
               "row": [0], "prob": [0.05], "rare": [0.10], "facing": [2.3]}
    meta = {
        "export_version": gtopen.EXPORT_VERSION, "engine": "solver_v2", "profile": profile,
        "n": n, "stack": stack, "dead": dead, "limp": False, "tag": tag,
        "iterations": 500_000_000, "gap_total": 0.0, "params": {},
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


def test_config_saves_keep_other_keys():
    orig_cfg = server.CONFIG
    try:
        # A HUD that started before "gtopen_dir" was added by hand must not drop it when it
        # saves the region or the game mode (that's how the flop solver lost its GTOpen path).
        with tempfile.TemporaryDirectory() as d:
            server.CONFIG = os.path.join(d, "config.json")
            stale = {"region": {"left": 1}, "game": {"mode": "tournament"}}
            with open(server.CONFIG, "w", encoding="utf-8") as f:
                json.dump(dict(stale, gtopen_dir="C:/gtopen"), f)
            server.save_config({"region": {"left": 2}})
            server.save_config({"game": {"mode": "cash"}})
            with open(server.CONFIG, encoding="utf-8") as f:
                cfg = json.load(f)
            assert cfg == {"region": {"left": 2}, "game": {"mode": "cash"}, "gtopen_dir": "C:/gtopen"}, cfg

            os.remove(server.CONFIG)                      # no file yet: the save creates it
            server.save_config({"region": {"left": 3}})
            assert server.load_config() == {"region": {"left": 3}}

            os.remove(server.CONFIG)
            server.ensure_config_file()
            assert server.load_config() == {"solver_v2_data_dir": ""}
            # ensure_config_file does not clobber existing settings
            server.save_config({"solver_v2_data_dir": "D:/PokerData"})
            server.ensure_config_file()
            assert server.load_config() == {"solver_v2_data_dir": "D:/PokerData"}
    finally:
        server.CONFIG = orig_cfg
    print("config saves keep other keys OK")


def test_config_example_file():
    ex_path = os.path.join(ROOT, "config.example.json")
    assert os.path.isfile(ex_path), "missing config.example.json"
    with open(ex_path, encoding="utf-8") as f:
        ex = json.load(f)
    assert "solver_v2_data_dir" in ex, ex
    print("config.example.json OK")


def test_nested_extracted_zips_and_aliases():
    with tempfile.TemporaryDirectory() as root:
        mtt_dir = os.path.join(root, "solver_v2_ultra_mtt")
        cash_dir = os.path.join(root, "solver_v2_ultra_cash")
        os.makedirs(mtt_dir)
        os.makedirs(cash_dir)

        _write_fake_bp(os.path.join(mtt_dir, "bp_n8_s100_mtt_5w_server_800bkt.bp"),
                       preset="8max_mtt", num_players=8, stack_bb=100, ante_bb=0.125, rake_pct=0.0, buckets=800)
        _write_fake_npz(os.path.join(mtt_dir, "bp_n8_s100_mtt_5w_server_800bkt_preflop.npz"),
                        n=8, stack=100, dead=1.0, tag="")
        open(os.path.join(mtt_dir, "buckets_800_v2.bkt"), "wb").write(b"BKT")
        open(os.path.join(mtt_dir, "turn_valuenet_server_ultra.tvn"), "wb").write(b"SV2TVN02")

        _write_fake_bp(os.path.join(cash_dir, "bp_n6_s100_cash_5w_server_1600bkt.bp"),
                       preset="6max_cash", num_players=6, stack_bb=100, ante_bb=0.0, rake_pct=0.05, buckets=1600)
        _write_fake_npz(os.path.join(cash_dir, "bp_n6_s100_cash_5w_server_1600bkt_preflop.npz"),
                        n=6, stack=100, dead=0.0, tag="_cash_r5c3")
        open(os.path.join(cash_dir, "buckets_1600_v2.bkt"), "wb").write(b"BKT")
        open(os.path.join(cash_dir, "turn_valuenet_server_ultra.tvn"), "wb").write(b"SV2TVN02")

        # Pointing at the parent folder discovers BOTH extracted subfolders seamlessly!
        reg = sv2.BlueprintRegistry(data_dir=root)
        assert len(reg.entries) == 2, reg.entries
        assert reg.turn_net_path and os.path.basename(reg.turn_net_path) == "turn_valuenet_server_ultra.tvn"
        mtt_sel = reg.select(mode="mtt", profile="gto", num_players=8, stack_bb=100)
        cash_sel = reg.select(mode="cash", profile="gto", num_players=6, stack_bb=100, rake_pct=0.05)
        assert mtt_sel and os.path.basename(mtt_sel["path"]) == "bp_n8_s100_mtt_5w_server_800bkt.bp"
        assert mtt_sel["buckets_file"] and os.path.basename(mtt_sel["buckets_file"]) == "buckets_800_v2.bkt"
        assert cash_sel and os.path.basename(cash_sel["path"]) == "bp_n6_s100_cash_5w_server_1600bkt.bp"
        assert cash_sel["buckets_file"] and os.path.basename(cash_sel["buckets_file"]) == "buckets_1600_v2.bkt"

        store = sv2.SolverV2ChartStore(directory=root)
        assert store.get(8, 100.0, 1.0, "") is not None
        assert store.get(6, 100.0, 0.0, "_cash_r5c3") is not None

        bp, bkt = sv2.find_best_blueprint(search_dirs=root)
        assert bp and os.path.basename(bp) == "bp_n6_s100_cash_5w_server_1600bkt.bp"
        assert bkt and os.path.basename(bkt) == "buckets_1600_v2.bkt"

        info = sv2.inspect_data_dir(configured=root, search_dirs=[root], bp_entries=reg.entries, turn_net_path=reg.turn_net_path)
        assert info["blueprints"] == 2 and info["configured_blueprints"] == 2
        assert info["mtt_blueprints"] == 1 and info["cash_blueprints"] == 1
        assert info["preflop_charts"] == 2 and info["buckets"] == 2
        assert info["turn_net"] == "turn_valuenet_server_ultra.tvn"

        # Dropping a third extracted subfolder later auto-refreshes without recreating registry/store
        extra_dir = os.path.join(root, "solver_v2_extra")
        os.makedirs(extra_dir)
        _write_fake_bp(os.path.join(extra_dir, "bp_n8_s100_mtt_exploit_800bkt.bp"),
                       preset="8max_mtt", num_players=8, stack_bb=100, ante_bb=0.125, rake_pct=0.0, buckets=800)
        assert len(reg.entries) == 3

        # Unextracted zip warning
        zip_only = os.path.join(root, "zips_only")
        os.makedirs(zip_only)
        open(os.path.join(zip_only, "solver_v2_ultra_mtt.zip"), "wb").write(b"PK")
        zinfo = sv2.inspect_data_dir(configured=zip_only, search_dirs=[zip_only])
        assert zinfo["configured_blueprints"] == 0 and zinfo["zip_files"] == ["solver_v2_ultra_mtt.zip"]

        # "data_dir" alias and quoted path in config.json
        cfg_file = os.path.join(root, "test_cfg.json")
        with open(cfg_file, "w", encoding="utf-8") as f:
            json.dump({"data_dir": f'"{root}"'}, f)
        resolved = sv2._config_data_dirs(config_path=cfg_file)
        assert os.path.normcase(os.path.abspath(resolved[0])) == os.path.normcase(os.path.abspath(root)), resolved
    print("nested extracted zips & aliases OK")


def test_server_config_api_hot_reload():
    orig_cfg = server.CONFIG
    try:
        with tempfile.TemporaryDirectory() as td:
            server.CONFIG = os.path.join(td, "config.json")
            with open(server.CONFIG, "w", encoding="utf-8") as f:
                json.dump({"gtopen_dir": "C:/gtopen", "solver_v2_data_dir": ""}, f)

            data_root = os.path.join(td, "extracted_data")
            mtt_sub = os.path.join(data_root, "solver_v2_ultra_mtt")
            cash_sub = os.path.join(data_root, "solver_v2_ultra_cash")
            os.makedirs(mtt_sub)
            os.makedirs(cash_sub)
            _write_fake_bp(os.path.join(mtt_sub, "bp_n8_s100_mtt_5w_server_800bkt.bp"),
                           preset="8max_mtt", num_players=8, stack_bb=100, ante_bb=0.125, rake_pct=0.0, buckets=800)
            _write_fake_npz(os.path.join(mtt_sub, "bp_n8_s100_mtt_5w_server_800bkt_preflop.npz"),
                            n=8, stack=100, dead=1.0, tag="")
            open(os.path.join(mtt_sub, "buckets_800_v2.bkt"), "wb").write(b"BKT")
            open(os.path.join(mtt_sub, "turn_valuenet_server_ultra.tvn"), "wb").write(b"SV2TVN02")
            _write_fake_bp(os.path.join(cash_sub, "bp_n6_s100_cash_5w_server_1600bkt.bp"),
                           preset="6max_cash", num_players=6, stack_bb=100, ante_bb=0.0, rake_pct=0.05, buckets=1600)
            _write_fake_npz(os.path.join(cash_sub, "bp_n6_s100_cash_5w_server_1600bkt_preflop.npz"),
                            n=6, stack=100, dead=0.0, tag="_cash_r5c3")
            open(os.path.join(cash_sub, "buckets_1600_v2.bkt"), "wb").write(b"BKT")

            app = server.App()
            app._ensure_solved()
            app._get_bp_registry()
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(app))
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                def get_json(path):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}") as r:
                        return r.status, json.loads(r.read().decode("utf-8"))

                def post_json(path, payload):
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req) as r:
                        return r.status, json.loads(r.read().decode("utf-8"))

                # HTML exposes Data folder button + modal
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
                    html = r.read().decode("utf-8")
                for needle in ('id="btnDataDir"', 'id="dataModal"', 'id="dataDirInput"',
                               'id="btnDataBrowse"', 'id="btnDataSave"'):
                    assert needle in html, needle

                # GET /api/config works
                code, cfg_st = get_json("/api/config")
                assert code == 200 and cfg_st["ok"] is True and cfg_st["solver_v2_data_dir"] == ""

                # Missing folder rejected with 400 and config.json untouched
                try:
                    post_json("/api/config", {"solver_v2_data_dir": os.path.join(td, "does_not_exist")})
                    raise AssertionError("expected 400 for missing directory")
                except urllib.error.HTTPError as e:
                    assert e.code == 400
                assert server.load_config()["solver_v2_data_dir"] == ""

                # POST /api/config with quoted parent folder hot-reloads everything & preserves other keys!
                code, res = post_json("/api/config", {"solver_v2_data_dir": f'"{data_root}"'})
                assert code == 200 and res["ok"] is True
                assert res["solver_v2_data_dir"] == data_root
                assert res["data"]["configured_blueprints"] == 2
                assert res["data"]["turn_net"] == "turn_valuenet_server_ultra.tvn"

                saved = server.load_config()
                assert saved["solver_v2_data_dir"] == data_root
                assert saved["gtopen_dir"] == "C:/gtopen"

                # Both SolvedCharts and BlueprintRegistry updated live without restart
                assert app.engine.solved.v2_charts.get(8, 100.0, 1.0, "") is not None
                assert app.engine.solved.v2_charts.get(6, 100.0, 0.0, "_cash_r5c3") is not None
                sel_c = app._bp_registry.select(mode="cash", profile="gto", num_players=6, stack_bb=100, rake_pct=0.05)
                assert sel_c and os.path.basename(sel_c["path"]) == "bp_n6_s100_cash_5w_server_1600bkt.bp"

                # Published /api/state includes data summary
                _, state = get_json("/api/state")
                assert state["data"]["configured"] == data_root
                assert state["data"]["configured_blueprints"] == 2

                # Reset to default ("") works cleanly
                code, res_reset = post_json("/api/config", {"solver_v2_data_dir": ""})
                assert code == 200 and res_reset["ok"] is True and res_reset["solver_v2_data_dir"] == ""
                assert server.load_config()["solver_v2_data_dir"] == ""
            finally:
                httpd.shutdown()
                httpd.server_close()
                if app._bp_registry is not None:
                    app._bp_registry.close()
    finally:
        server.CONFIG = orig_cfg
        sv2.set_data_dirs()
    print("server /api/config hot-reload OK")


if __name__ == "__main__":
    test_config_saves_keep_other_keys()
    test_config_example_file()
    test_nested_extracted_zips_and_aliases()
    test_server_config_api_hot_reload()
    print("all tests passed")
