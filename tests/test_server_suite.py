"""Unit tests for the 4-profile server training suite, BlueprintRegistry, and preflop_library limp routing."""
from __future__ import annotations

import json
import os
import struct
from unittest import mock

import numpy as np

from preflop_hud import gtopen
from preflop_hud.preflop_library import ExactPreflopLibrary, build_multiway_cash_config, table_filename
from preflop_hud.solver_v2 import BlueprintRegistry, SolverV2ChartStore, read_blueprint_header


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
    max_postflop_players: int = 5,
    buckets: int = 400,
    iterations: int = 2_000_000_000,
    pad_bytes: int = 0,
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
        if pad_bytes > 0:
            f.write(b"\x00" * pad_bytes)
    return path


def _write_fake_preflop_npz(path: str, *, num_players: int, stack_bb: float, rake_pct: float, limp: bool) -> str:
    pos = ["BTN", "BB"] if num_players == 2 else (["LJ", "HJ", "CO", "BTN", "SB", "BB"] if num_players == 6 else ["UTG", "UTG+1", "LJ", "HJ", "CO", "BTN", "SB", "BB"])
    hdr = {
        "version": 1,
        "config": {
            "positions": pos,
            "stack": float(stack_bb),
            "ante": 0.0,
            "rake_pct": float(rake_pct),
            "rake_cap": 3.0 if rake_pct > 0 else 0.0,
            "limp": bool(limp),
        },
        "meta": {"gap_total": 0.005, "iterations": 1000},
        "nodes": [],
    }
    np.savez(
        path,
        header=np.frombuffer(json.dumps(hdr).encode("utf-8"), dtype=np.uint8),
        strategy=np.zeros((1, 169), dtype=np.float16),
        reach=np.ones((1, 169), dtype=np.float16),
    )
    return path


def test_read_blueprint_header_and_registry_4_profiles(tmp_path):
    d = str(tmp_path)
    # Create a mini catalog spanning all 4 profiles (Cash/MTT x GTO/Exploit), r0, 2-8p, and 5-way
    _write_fake_bp(os.path.join(d, "bp_n2_s200_hu200_server_max_1000bkt.bp"), preset="hu200_server_max", num_players=2, stack_bb=200, rake_pct=0.0, rake_cap_bb=0.0, max_postflop_players=2, buckets=1000)
    _write_fake_bp(os.path.join(d, "bp_n2_s200_hu_cash_exploit_600bkt.bp"), preset="hu200_multi", num_players=2, stack_bb=200, rake_pct=0.0, rake_cap_bb=0.0, max_postflop_players=2, buckets=600)
    _write_fake_bp(os.path.join(d, "bp_n6_s100_cash_5w_server_800bkt.bp"), preset="6max_cash_5w_server", num_players=6, stack_bb=100, rake_pct=0.05, limp_mode="sb", max_postflop_players=5, buckets=800)
    _write_fake_bp(os.path.join(d, "bp_n6_s100_cash_limp_5w_r0_400bkt.bp"), preset="6max_cash_limp_5w", num_players=6, stack_bb=100, rake_pct=0.0, rake_cap_bb=0.0, limp_mode="all", max_postflop_players=5, buckets=400)
    _write_fake_bp(os.path.join(d, "bp_n6_s100_cash_limp_5w_r0_exploit_400bkt.bp"), preset="6max_cash_limp_5w", num_players=6, stack_bb=100, rake_pct=0.0, rake_cap_bb=0.0, limp_mode="all", max_postflop_players=5, buckets=400)
    _write_fake_bp(os.path.join(d, "bp_n8_s100_cash_5w_server_400bkt.bp"), preset="8max_cash_5w_server", num_players=8, stack_bb=100, rake_pct=0.05, limp_mode="sb", max_postflop_players=5, buckets=400)
    _write_fake_bp(os.path.join(d, "bp_n8_s300_cash_deep_5w_400bkt.bp"), preset="8max_cash_deep_5w", num_players=8, stack_bb=300, rake_pct=0.05, limp_mode="sb", max_postflop_players=5, buckets=400)
    _write_fake_bp(os.path.join(d, "bp_n8_s100_cash_limp_5w_exploit_300bkt.bp"), preset="8max_cash_limp_5w", num_players=8, stack_bb=100, rake_pct=0.05, limp_mode="all", max_postflop_players=5, buckets=300)
    _write_fake_bp(os.path.join(d, "bp_n8_s50_mtt_5w_server_400bkt.bp"), preset="8max_mtt_5w_server", num_players=8, stack_bb=50, ante_bb=0.125, rake_pct=0.0, rake_cap_bb=0.0, limp_mode="sb", max_postflop_players=5, buckets=400)
    _write_fake_bp(os.path.join(d, "bp_n8_s50_mtt_limp_5w_exploit_300bkt.bp"), preset="8max_mtt_limp_5w", num_players=8, stack_bb=50, ante_bb=0.125, rake_pct=0.0, rake_cap_bb=0.0, limp_mode="all", max_postflop_players=5, buckets=300)
    _write_fake_bp(os.path.join(d, "bp_n4_s50_mtt_server_600bkt.bp"), preset="4max_mtt_server", num_players=4, stack_bb=50, ante_bb=0.125, rake_pct=0.0, rake_cap_bb=0.0, limp_mode="all", max_postflop_players=4, buckets=600)
    _write_fake_bp(os.path.join(d, "bp_n3_s50_mtt_server_exploit_600bkt.bp"), preset="3max_mtt_server", num_players=3, stack_bb=50, ante_bb=0.125, rake_pct=0.0, rake_cap_bb=0.0, limp_mode="all", max_postflop_players=3, buckets=600)

    hdr = read_blueprint_header(os.path.join(d, "bp_n8_s50_mtt_limp_5w_exploit_300bkt.bp"))
    assert hdr is not None
    assert hdr["mode"] == "mtt"
    assert hdr["profile"] == "exploit"
    assert hdr["max_postflop_players"] == 5
    assert hdr["limp_mode"] == "all"

    reg = BlueprintRegistry(data_dir=d, max_loaded_gb=20.0)

    # 1. Cash GTO 6-max raked -> 6max_cash_5w_server (800bkt)
    s1 = reg.select(mode="cash", profile="gto", num_players=6, stack_bb=100, rake_pct=0.05, multiway_players=5)
    assert s1 is not None and "6max_cash_5w_server" in os.path.basename(s1["path"]) or "cash_5w_server_800bkt" in s1["path"]

    # 2. Cash GTO 6-max r0 limped (OpenPoker GTO) -> r0 limp GTO, NEVER exploit!
    s2 = reg.select(mode="cash", profile="gto", num_players=6, stack_bb=100, rake_pct=0.0, has_limp=True, multiway_players=5)
    assert s2 is not None and s2["profile"] == "gto" and "r0_400bkt" in s2["path"]

    # 3. Cash Exploit 6-max r0 (OpenPoker Exploit) -> r0 exploit!
    s3 = reg.select(mode="cash", profile="exploit", num_players=6, stack_bb=100, rake_pct=0.0, has_limp=True, multiway_players=5)
    assert s3 is not None and s3["profile"] == "exploit" and "r0_exploit" in s3["path"]

    # 4. Cash GTO 8-max deep 300bb -> 8max_cash_deep_5w
    s4 = reg.select(mode="cash", profile="gto", num_players=8, stack_bb=280, rake_pct=0.05, multiway_players=5)
    assert s4 is not None and "s300_cash_deep_5w" in s4["path"]

    # 5. Cash Exploit 8-max -> 8max exploit
    s5 = reg.select(mode="cash", profile="exploit", num_players=8, stack_bb=100, rake_pct=0.05, has_limp=True, multiway_players=5)
    assert s5 is not None and s5["profile"] == "exploit" and "n8_s100_cash_limp_5w_exploit" in s5["path"]

    # 6. MTT GTO 7-handed (fold-prefix onto 8max MTT) vs 4-handed FT (native 4max MTT)
    s6 = reg.select(mode="mtt", profile="gto", num_players=7, stack_bb=50, multiway_players=5)
    assert s6 is not None and s6["mode"] == "mtt" and s6["num_players"] == 8 and s6["profile"] == "gto"
    s7 = reg.select(mode="mtt", profile="gto", num_players=4, stack_bb=50)
    assert s7 is not None and s7["num_players"] == 4 and s7["profile"] == "gto"

    # 7. MTT Exploit 8-max and 3-handed FT
    s8 = reg.select(mode="mtt", profile="exploit", num_players=8, stack_bb=50, has_limp=True)
    assert s8 is not None and s8["mode"] == "mtt" and s8["profile"] == "exploit"
    s9 = reg.select(mode="mtt", profile="exploit", num_players=3, stack_bb=45)
    assert s9 is not None and s9["num_players"] == 3 and s9["profile"] == "exploit"

    # 8. Pure GTO never leaks an exploit blueprint even when only exploit exists at n=3!
    s10 = reg.select(mode="mtt", profile="gto", num_players=3, stack_bb=45)
    assert s10 is not None and s10["profile"] == "gto"


def test_blueprint_registry_lru_eviction(tmp_path):
    d = str(tmp_path)
    p1 = _write_fake_bp(os.path.join(d, "bp_n6_s100_cash_5w_server_800bkt.bp"), preset="6max_cash_5w_server", num_players=6, stack_bb=100, pad_bytes=5000)
    p2 = _write_fake_bp(os.path.join(d, "bp_n8_s100_cash_5w_server_400bkt.bp"), preset="8max_cash_5w_server", num_players=8, stack_bb=100, pad_bytes=5000)
    reg = BlueprintRegistry(data_dir=d, max_loaded_gb=0.000008)  # tiny cap forces LRU eviction between 5KB files

    closed: list[str] = []

    class FakeServer:
        def __init__(self, blueprint_path=None, **_kw):
            self.blueprint_path = blueprint_path
        def start(self):
            return {"ready": True}
        def close(self):
            closed.append(str(self.blueprint_path))

    with mock.patch("preflop_hud.solver_v2.SolverV2Server", FakeServer):
        srv1, _ = reg.get_server(mode="cash", profile="gto", num_players=6, stack_bb=100)
        assert srv1.blueprint_path == os.path.abspath(p1)
        srv2, _ = reg.get_server(mode="cash", profile="gto", num_players=8, stack_bb=100)
        assert srv2.blueprint_path == os.path.abspath(p2)
        assert os.path.abspath(p1) in closed
        reg.close()
        assert os.path.abspath(p2) in closed


def test_preflop_library_limp_indexing_and_configs(tmp_path):
    assert table_filename(6, 100, 5.0, 3.0, limp=False) == "cash6_s100_r5c3.npz"
    assert table_filename(6, 100, 5.0, 3.0, limp=True) == "cash6_s100_r5c3_limp.npz"
    assert table_filename(8, 300, 5.0, 3.0, limp=True) == "cash8_s300_r5c3_limp.npz"

    cfg_limp = build_multiway_cash_config(8, 100, rake_pct=5.0, rake_cap_bb=3.0, limp=True)
    assert cfg_limp["limp"] is True
    assert cfg_limp["limper_extra"] >= 1.0
    assert cfg_limp["max_raises"] == 3

    d = str(tmp_path)
    p_std = _write_fake_preflop_npz(os.path.join(d, "cash6_s100_r5c3.npz"), num_players=6, stack_bb=100, rake_pct=5.0, limp=False)
    p_limp = _write_fake_preflop_npz(os.path.join(d, "cash6_s100_r5c3_limp.npz"), num_players=6, stack_bb=100, rake_pct=5.0, limp=True)

    lib = ExactPreflopLibrary(lib_dir=d)
    assert ExactPreflopLibrary._steps_have_limp([("LJ", "c", 1.0)]) is True
    assert ExactPreflopLibrary._steps_have_limp([("LJ", "r", 2.5), ("CO", "c", 2.5)]) is False

    t_std = lib._select_tables(6, 100.0, rake_pct=5.0, rake_cap_bb=3.0, prefer_limp=False)
    t_limp = lib._select_tables(6, 100.0, rake_pct=5.0, rake_cap_bb=3.0, prefer_limp=True)
    assert t_std[0][0].path == p_std
    assert t_limp[0][0].path == p_limp


def test_gtopen_binary_name_cross_platform():
    with mock.patch("os.name", "nt"):
        assert gtopen._gtopen_server_bin() == "gto-server.exe"
    with mock.patch("os.name", "posix"):
        assert gtopen._gtopen_server_bin() == "gto-server"


def test_ultra_tvn_1200bkt_and_station_profile(tmp_path):
    from preflop_hud import solver_v2 as sv2

    d = str(tmp_path)
    # 1. turn_valuenet_server_ultra.tvn prioritized above server_max & local_max
    for fn in ("turn_valuenet_local_max.tvn", "turn_valuenet_server_max.tvn", "turn_valuenet_server_ultra.tvn"):
        with open(os.path.join(d, fn), "wb") as f:
            f.write(b"SV2TVN02")
    with mock.patch.object(sv2, "DATA_DIR", d):
        best_tvn = sv2.find_best_turn_net()
        assert best_tvn is not None and os.path.basename(best_tvn) == "turn_valuenet_server_ultra.tvn"

        # 2. _infer_buckets_for_bp dynamically resolves 1600bkt & 1200bkt
        bkt1600 = os.path.join(d, "buckets_1600_v2.bkt")
        with open(bkt1600, "wb") as f:
            f.write(b"SV2BKT02")
        assert sv2._infer_buckets_for_bp(os.path.join(d, "bp_n6_s100_cash_5w_server_1600bkt.bp")) == bkt1600

    # 3. BlueprintRegistry cleanly distinguishes gto vs soft_pool (exploit) vs limp_station (station)
    _write_fake_bp(os.path.join(d, "bp_n6_s100_cash_5w_server_1600bkt.bp"), preset="6max_cash_5w_server", num_players=6, stack_bb=100, rake_pct=0.05, limp_mode="sb", max_postflop_players=5, buckets=1600)
    _write_fake_bp(os.path.join(d, "bp_n6_s100_cash_limp_5w_exploit_600bkt.bp"), preset="6max_cash_limp_5w", num_players=6, stack_bb=100, rake_pct=0.05, limp_mode="all", max_postflop_players=5, buckets=600)
    _write_fake_bp(os.path.join(d, "bp_n6_s100_cash_limp_5w_station_600bkt.bp"), preset="6max_cash_limp_5w", num_players=6, stack_bb=100, rake_pct=0.05, limp_mode="all", max_postflop_players=5, buckets=600)

    reg = BlueprintRegistry(data_dir=d)
    s_gto = reg.select(mode="cash", profile="gto", num_players=6, stack_bb=100, rake_pct=0.05)
    s_exp = reg.select(mode="cash", profile="exploit", num_players=6, stack_bb=100, rake_pct=0.05, has_limp=True)
    s_sta = reg.select(mode="cash", profile="station", num_players=6, stack_bb=100, rake_pct=0.05, has_limp=True)
    assert s_gto is not None and s_gto["subprofile"] == "gto" and s_gto["buckets"] == 1600
    assert s_exp is not None and s_exp["subprofile"] == "soft_pool"
    assert s_sta is not None and s_sta["subprofile"] == "limp_station"
