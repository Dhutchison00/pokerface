#!/usr/bin/env bash
# Master Turnkey Cloud Server Training Suite for solver_v2 (All 4 Complete Profiles)
#
# Profiles covered (every profile supports 2 -> 8 players & up to 5-way native postflop):
#   1. Cash GTO     (raked 5%/3bb 2m/6m/8m + unraked r0 6m for OpenPoker.ai)
#   2. Cash Exploit (--opp-profile soft_pool --opp-mix 0.50, --limp all, raked + r0 OpenPoker.ai)
#   3. MTT GTO      (0% rake, 0.125bb ante, 8m 10-300bb + native 4m, 3m & 2m Final Table)
#   4. MTT Exploit  (--opp-profile soft_pool --opp-mix 0.50, --limp all, 8m + native 4m/3m/2m FT)
#
# Hardware target:
#   64-128 vCPU AMD EPYC/Xeon, 128 GB RAM (peak train RAM <= 61 GB!), 450-500 GB NVMe SSD.
#   Every produced `.bp` fits cleanly on a 32 GB local desktop (<= 17.3 GB) via BlueprintRegistry.
#
# Usage:
#   ./scripts/run_server_suite.sh phase0        [THREADS]  # TurnValueNet max (240k PBS) + all 4 HU (2m) profiles
#   ./scripts/run_server_suite.sh cash_gto      [THREADS]  # Cash GTO 6m (r5c3 + r0) & 8m (10-300bb, 5-way)
#   ./scripts/run_server_suite.sh cash_exploit  [THREADS]  # Cash Exploit 6m (r5c3 + r0) & 8m (20-300bb, 5-way)
#   ./scripts/run_server_suite.sh mtt_gto       [THREADS]  # MTT GTO 8m (10-300bb) + native 4m & 3m FT
#   ./scripts/run_server_suite.sh mtt_exploit   [THREADS]  # MTT Exploit 8m (10-200bb) + native 4m & 3m FT
#   ./scripts/run_server_suite.sh all           [THREADS]  # Full end-to-end suite (resumable!)
#
# Crash / spot-instance safe:
#   - Completed `.bp` files are skipped automatically (set FORCE=1 to retrain).
#   - Interrupted runs resume seamlessly from `.ckpt`.
#   - Temporary snapshot directories are deleted immediately after streaming merge.
#   - Companion preflop `.npz` charts are auto-exported when `python3` is available.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PHASE="${1:-all}"
THREADS="${2:-$(nproc 2>/dev/null || echo 64)}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data/solver_v2}"
SNAP_ROOT="${SNAP_ROOT:-$DATA_DIR/snaps_suite_tmp}"
FORCE="${FORCE:-0}"
OPP_MIX="${OPP_MIX:-0.50}"
mkdir -p "$DATA_DIR" "$SNAP_ROOT"

BIN="$ROOT_DIR/solver_v2/target/release/solver_v2"

build_native_binary() {
    echo "[suite] Building solver_v2 with target-cpu=native (AVX2/AVX-512)..."
    RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path "$ROOT_DIR/solver_v2/Cargo.toml"
    echo "[suite] Binary ready: $BIN"
}

ensure_buckets_v2() {
    local bkt_count="$1"
    local samples="$2"
    local bkt_path="$DATA_DIR/buckets_${bkt_count}_v2.bkt"
    if [[ -f "$bkt_path" ]]; then
        echo "[suite] Reusing SV2BKT02 buckets: $bkt_path"
    else
        echo "[suite] Building SV2BKT02 buckets (${bkt_count}, ${samples} samples/street, ${THREADS} threads)..."
        "$BIN" build-buckets \
            --buckets "$bkt_count" \
            --samples "$samples" \
            --kmeans-iters 30 \
            --threads "$THREADS" \
            --out "$bkt_path"
    fi
}

check_ram_headroom() {
    local preset="$1"
    local stack="$2"
    local bkt_count="$3"
    shift 3
    local est_json
    est_json="$("$BIN" estimate --preset "$preset" --stack "$stack" --buckets "$bkt_count" "$@")"
    echo "[suite] Estimate ($preset ${stack}bb ${bkt_count}bkt): $est_json"
    if command -v free >/dev/null 2>&1; then
        local avail_gb need_gb
        avail_gb="$(free -g | awk '/^Mem:/ {print $2}')"
        need_gb="$(echo "$est_json" | sed -n 's/.*"training_ram_gb":\([0-9.]*\).*/\1/p' | awk '{printf "%d", $1 + 8}')"
        if [[ -n "$need_gb" && "$avail_gb" -lt "$need_gb" ]]; then
            echo "[suite] ERROR: Target '$preset ${stack}bb' needs ~${need_gb} GB RAM, host has ${avail_gb} GB." >&2
            exit 1
        fi
        echo "[suite] RAM check OK: host=${avail_gb} GB >= required ~${need_gb} GB"
    fi
}

# train_bp PRESET STACK BUCKETS ITERS OUT_NAME OPP_PROFILE EXTRA_ARGS...
train_bp() {
    local preset="$1"
    local stack="$2"
    local bkt_count="$3"
    local iters="$4"
    local out_name="$5"
    local opp_prof="$6"
    shift 6
    local extra_args=("$@")

    local bkt_path="$DATA_DIR/buckets_${bkt_count}_v2.bkt"
    local out_bp="$DATA_DIR/${out_name}.bp"
    local ckpt_path="$DATA_DIR/${out_name}.ckpt"
    local snap_dir="$SNAP_ROOT/${out_name}"

    if [[ -f "$out_bp" && "$FORCE" != "1" ]]; then
        echo "[suite] SKIP already finished blueprint: $out_bp"
        return 0
    fi

    local bkt_samples=200000
    if [[ "$bkt_count" -ge 1000 ]]; then
        bkt_samples=250000
    fi

    echo ""
    echo "========================================================================"
    echo "[suite] TARGET: ${out_name} | preset=${preset} stack=${stack}bb bkt=${bkt_count} iters=${iters} opp=${opp_prof}"
    echo "========================================================================"
    check_ram_headroom "$preset" "$stack" "$bkt_count" "${extra_args[@]}"
    ensure_buckets_v2 "$bkt_count" "$bkt_samples"

    mkdir -p "$snap_dir"
    local resume_args=()
    if [[ -f "$ckpt_path" ]]; then
        echo "[suite] Found checkpoint — RESUMING from $ckpt_path"
        resume_args=(--resume "$ckpt_path")
    fi

    local opp_args=()
    if [[ "$opp_prof" != "gto" ]]; then
        opp_args=(--opp-profile "$opp_prof" --opp-mix "$OPP_MIX")
    fi

    local ckpt_every=$((iters / 10))
    if [[ "$ckpt_every" -lt 100000000 ]]; then
        ckpt_every=100000000
    fi
    if [[ "$ckpt_every" -gt 250000000 ]]; then
        ckpt_every=250000000
    fi

    "$BIN" train \
        --preset "$preset" \
        --stack "$stack" \
        --buckets "$bkt_count" \
        --buckets-file "$bkt_path" \
        --iters "$iters" \
        --threads "$THREADS" \
        --batch 500000 \
        --discount-every 1000000 \
        --prune-warmup 5000000 \
        --ckpt "$ckpt_path" \
        --ckpt-every "$ckpt_every" \
        --snap-dir "$snap_dir" \
        --snaps 8 \
        "${opp_args[@]}" \
        "${extra_args[@]}" \
        "${resume_args[@]}" \
        --out "$out_bp"

    echo "[suite] Cleaning temporary snapshots & checkpoint to preserve NVMe disk..."
    rm -rf "$snap_dir" "$ckpt_path"

    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$out_bp" | tee "${out_bp}.sha256"
    fi

    # Auto-export companion preflop .npz chart if python3 + numpy are available on the host
    if command -v python3 >/dev/null 2>&1 && python3 -c "import numpy" 2>/dev/null; then
        local exp_opp_args=()
        if [[ "$opp_prof" != "gto" ]]; then
            exp_opp_args=(--opp-profile "$opp_prof" --opp-mix "$OPP_MIX")
        fi
        python3 -m preflop_hud.solver_v2 export-charts \
            --blueprint "$out_bp" \
            --buckets-file "$bkt_path" \
            --min-prob 1e-5 \
            "${exp_opp_args[@]}" \
            --out "$DATA_DIR/${out_name}_preflop.npz" || true
    fi

    ls -lh "$out_bp"
    echo "[suite] DONE: $out_bp"
}

run_phase0() {
    echo ">>> PHASE 0: Shared Neural TurnValueNet max (240k PBSs) + All 4 HU (2-Max) Profiles"
    if [[ ! -f "$DATA_DIR/turn_valuenet_server_max.tvn" || "$FORCE" == "1" ]]; then
        "$ROOT_DIR/scripts/train_turn_valuenet_server.sh" max "$THREADS"
    else
        echo "[suite] SKIP already finished TurnValueNet: $DATA_DIR/turn_valuenet_server_max.tvn"
    fi

    # 1. Cash GTO HU (100bb + 200bb, 1000 bkt)
    train_bp "hu200_server_max" 200 1000 5000000000 "bp_n2_s200_hu200_server_max_1000bkt" "gto"
    train_bp "hu200_server_max" 100 1000 3000000000 "bp_n2_s100_hu200_server_max_1000bkt" "gto"

    # 2. Cash Exploit HU (100bb + 200bb, 600 bkt)
    train_bp "hu200_multi" 200 600 2500000000 "bp_n2_s200_hu_cash_exploit_600bkt" "soft_pool"
    train_bp "hu200_multi" 100 600 2000000000 "bp_n2_s100_hu_cash_exploit_600bkt" "soft_pool"

    # 3. MTT GTO HU (20, 40, 100bb, 600 bkt)
    for st in 20 40 100; do
        train_bp "hu_mtt_server" "$st" 600 2000000000 "bp_n2_s${st}_hu_mtt_server_600bkt" "gto"
    done

    # 4. MTT Exploit HU (20, 40, 100bb, 600 bkt)
    for st in 20 40 100; do
        train_bp "hu_mtt_server" "$st" 600 2000000000 "bp_n2_s${st}_hu_mtt_exploit_600bkt" "soft_pool"
    done
}

run_cash_gto() {
    echo ">>> PHASE 1: CASH GTO (6-Max r5c3 + OpenPoker r0, & 8-Max 10-300bb, TRUE 5-Way)"
    # 6-Max Flagship GTO 100bb (800 bkt, 5-way, 19.3 GB train -> 5.1 GB live)
    train_bp "6max_cash_5w_server" 100 800 3000000000 "bp_n6_s100_cash_5w_server_800bkt" "gto"

    # 6-Max Stack Ladder (20, 35, 50, 200, 300bb, 600 bkt, 5-way)
    for st in 20 35 50 200 300; do
        train_bp "6max_cash_clean_5w" "$st" 600 1500000000 "bp_n6_s${st}_cash_clean_5w_600bkt" "gto"
    done

    # 6-Max Limp-All GTO (50, 100, 200, 300bb, 400 bkt, 5-way)
    for st in 50 100 200 300; do
        train_bp "6max_cash_limp_5w" "$st" 400 1500000000 "bp_n6_s${st}_cash_limp_5w_400bkt" "gto"
    done

    # OpenPoker.ai Unraked (r0) 6-Max GTO (100bb flagship + 100/200bb limp-all)
    train_bp "6max_cash_5w_server" 100 800 2500000000 "bp_n6_s100_cash_5w_server_r0_800bkt" "gto" --rake-pct 0 --rake-cap 0
    for st in 100 200; do
        train_bp "6max_cash_limp_5w" "$st" 400 1500000000 "bp_n6_s${st}_cash_limp_5w_r0_400bkt" "gto" --rake-pct 0 --rake-cap 0
    done

    # 8-Max Flagship GTO (10, 20, 35, 50, 100bb, 400 bkt, 5-way; peak 60.85 GB train -> 17.24 GB live)
    train_bp "8max_cash_5w_server" 10  400 1000000000 "bp_n8_s10_cash_5w_server_400bkt"  "gto"
    train_bp "8max_cash_5w_server" 20  400 1000000000 "bp_n8_s20_cash_5w_server_400bkt"  "gto"
    train_bp "8max_cash_5w_server" 35  400 1200000000 "bp_n8_s35_cash_5w_server_400bkt"  "gto"
    train_bp "8max_cash_5w_server" 50  400 2000000000 "bp_n8_s50_cash_5w_server_400bkt"  "gto"
    train_bp "8max_cash_5w_server" 100 400 3000000000 "bp_n8_s100_cash_5w_server_400bkt" "gto"

    # 8-Max Deep GTO (200, 300bb, 400 bkt, 5-way; 16.2 / 20.1 GB train -> 4.5 / 5.6 GB live)
    train_bp "8max_cash_deep_5w" 200 400 2000000000 "bp_n8_s200_cash_deep_5w_400bkt" "gto"
    train_bp "8max_cash_deep_5w" 300 400 2000000000 "bp_n8_s300_cash_deep_5w_400bkt" "gto"

    # 8-Max Limp-All GTO (100bb, 300 bkt, 5-way; 40.1 GB train -> 11.4 GB live)
    train_bp "8max_cash_limp_5w" 100 300 1500000000 "bp_n8_s100_cash_limp_5w_300bkt" "gto"
}

run_cash_exploit() {
    echo ">>> PHASE 2: CASH EXPLOIT (6-Max r5c3 + OpenPoker r0, & 8-Max 20-300bb, --limp all, 5-Way)"
    # 6-Max Raked Cash Exploit (50, 100, 200, 300bb, 400 bkt)
    for st in 50 100 200 300; do
        train_bp "6max_cash_limp_5w" "$st" 400 1500000000 "bp_n6_s${st}_cash_limp_5w_exploit_400bkt" "soft_pool"
    done

    # OpenPoker.ai Unraked (r0) 6-Max Cash Exploit (100, 200, 300bb, 400 bkt)
    for st in 100 200 300; do
        train_bp "6max_cash_limp_5w" "$st" 400 1500000000 "bp_n6_s${st}_cash_limp_5w_r0_exploit_400bkt" "soft_pool" --rake-pct 0 --rake-cap 0
    done

    # 8-Max Raked Cash Exploit (20, 35, 50, 100bb @ 300 bkt; 200, 300bb @ 200 bkt; peak 55.7 GB train)
    for st in 20 35 50 100; do
        train_bp "8max_cash_limp_5w" "$st" 300 1500000000 "bp_n8_s${st}_cash_limp_5w_exploit_300bkt" "soft_pool"
    done
    for st in 200 300; do
        train_bp "8max_cash_limp_5w" "$st" 200 1500000000 "bp_n8_s${st}_cash_limp_5w_exploit_200bkt" "soft_pool"
    done
}

run_mtt_gto() {
    echo ">>> PHASE 3: MTT GTO (8-Max 10-300bb + Native 4-Max & 3-Max Final Table, 5-Way)"
    # 8-Max MTT GTO (covers 8->5 handed via fold-prefix; 100bb uses 300 bkt -> 53.7 GB train / 15.2 GB live)
    train_bp "8max_mtt_5w_server" 10  400 1000000000 "bp_n8_s10_mtt_5w_server_400bkt"  "gto"
    train_bp "8max_mtt_5w_server" 20  400 1200000000 "bp_n8_s20_mtt_5w_server_400bkt"  "gto"
    train_bp "8max_mtt_5w_server" 35  400 1500000000 "bp_n8_s35_mtt_5w_server_400bkt"  "gto"
    train_bp "8max_mtt_5w_server" 50  400 2000000000 "bp_n8_s50_mtt_5w_server_400bkt"  "gto"
    train_bp "8max_mtt_5w_server" 100 300 2500000000 "bp_n8_s100_mtt_5w_server_300bkt" "gto"
    train_bp "8max_mtt_5w_server" 200 400 2000000000 "bp_n8_s200_mtt_5w_server_400bkt" "gto"
    train_bp "8max_mtt_5w_server" 300 400 2000000000 "bp_n8_s300_mtt_5w_server_400bkt" "gto"

    # Native 4-Max & 3-Max Final Table MTT GTO (10, 20, 35, 50bb, 600 bkt, < 1.2 GB RAM each!)
    for st in 10 20 35 50; do
        train_bp "4max_mtt_server" "$st" 600 1500000000 "bp_n4_s${st}_mtt_server_600bkt" "gto"
        train_bp "3max_mtt_server" "$st" 600 1500000000 "bp_n3_s${st}_mtt_server_600bkt" "gto"
    done
}

run_mtt_exploit() {
    echo ">>> PHASE 4: MTT EXPLOIT (8-Max 10-200bb + Native 4-Max & 3-Max FT, --limp all, 5-Way)"
    for st in 10 20 35 50 100; do
        train_bp "8max_mtt_limp_5w" "$st" 300 1500000000 "bp_n8_s${st}_mtt_limp_5w_exploit_300bkt" "soft_pool"
    done
    train_bp "8max_mtt_limp_5w" 200 200 1500000000 "bp_n8_s200_mtt_limp_5w_exploit_200bkt" "soft_pool"

    for st in 10 20 35 50; do
        train_bp "4max_mtt_server" "$st" 600 1500000000 "bp_n4_s${st}_mtt_server_exploit_600bkt" "soft_pool"
        train_bp "3max_mtt_server" "$st" 600 1500000000 "bp_n3_s${st}_mtt_server_exploit_600bkt" "soft_pool"
    done
}

build_native_binary

case "$PHASE" in
    phase0)       run_phase0 ;;
    cash_gto)     run_cash_gto ;;
    cash_exploit) run_cash_exploit ;;
    mtt_gto)      run_mtt_gto ;;
    mtt_exploit)  run_mtt_exploit ;;
    all)
        run_phase0
        run_cash_gto
        run_cash_exploit
        run_mtt_gto
        run_mtt_exploit
        ;;
    *)
        echo "Usage: $0 {phase0|cash_gto|cash_exploit|mtt_gto|mtt_exploit|all} [THREADS]" >&2
        exit 2
        ;;
esac

echo ""
echo "========================================================================"
echo "[suite] PHASE '${PHASE}' COMPLETE!"
echo "[suite] Transfer finished artifacts back to your local desktop:"
echo "  scp user@server:$DATA_DIR/turn_valuenet_server_max.tvn data/solver_v2/"
echo "  scp user@server:$DATA_DIR/buckets_*_v2.bkt data/solver_v2/"
echo "  scp user@server:$DATA_DIR/bp_*.bp data/solver_v2/"
echo "  scp user@server:$DATA_DIR/bp_*_preflop.npz data/solver_v2/"
echo "========================================================================"
