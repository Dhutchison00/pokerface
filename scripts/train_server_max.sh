#!/usr/bin/env bash
# Turnkey "Max" Cloud Server Blueprint Trainer for solver_v2 (Milestone 4)
#
# Designed for high-RAM / high-core Linux servers (e.g. 64-128 vCPU EPYC/Xeon,
# 128-256 GB RAM). Every preset is RAM-engineered so the quantized u8 `.bp`
# output stays <= 16 GB and runs locally on a 32 GB desktop at < 5s live SLA!
#
# Usage:
#   ./scripts/train_server_max.sh 6max_max   [ITERS] [THREADS]
#   ./scripts/train_server_max.sh 8max_max   [ITERS] [THREADS]
#   ./scripts/train_server_max.sh hu200_max  [ITERS] [THREADS]
#   ./scripts/train_server_max.sh all
#
# Safe to interrupt and re-run: automatically resumes from existing `.ckpt` files.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="${1:-6max_max}"
OVERRIDE_ITERS="${2:-}"
THREADS="${3:-$(nproc 2>/dev/null || echo 64)}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data/solver_v2}"
SNAP_ROOT="${SNAP_ROOT:-$DATA_DIR/snaps_server_tmp}"
mkdir -p "$DATA_DIR" "$SNAP_ROOT"

BIN="$ROOT_DIR/solver_v2/target/release/solver_v2"

build_native_binary() {
    echo "[server_max] Building solver_v2 with target-cpu=native (AVX2/AVX-512)..."
    RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path "$ROOT_DIR/solver_v2/Cargo.toml"
    echo "[server_max] Binary ready: $BIN"
}

check_ram_headroom() {
    local preset="$1"
    local est_json
    est_json="$("$BIN" estimate --preset "$preset")"
    echo "[server_max] Estimate ($preset): $est_json"
    if command -v free >/dev/null 2>&1; then
        local avail_gb need_gb
        avail_gb="$(free -g | awk '/^Mem:/ {print $2}')"
        need_gb="$(echo "$est_json" | sed -n 's/.*"training_ram_gb":\([0-9.]*\).*/\1/p' | awk '{printf "%d", $1 + 8}')"
        if [[ -n "$need_gb" && "$avail_gb" -lt "$need_gb" ]]; then
            echo "[server_max] ERROR: Preset '$preset' needs ~${need_gb} GB RAM (incl. headroom), host has ${avail_gb} GB." >&2
            exit 1
        fi
        echo "[server_max] RAM check OK: host=${avail_gb} GB >= required ~${need_gb} GB"
    fi
}

ensure_buckets_v2() {
    local bkt_count="$1"
    local samples="$2"
    local bkt_path="$DATA_DIR/buckets_${bkt_count}_v2.bkt"
    if [[ -f "$bkt_path" ]]; then
        echo "[server_max] Reusing existing SV2BKT02 buckets: $bkt_path"
    else
        echo "[server_max] Building SV2BKT02 texture/draw/blocker buckets (${bkt_count}, ${samples} samples/street, ${THREADS} threads)..."
        "$BIN" build-buckets \
            --buckets "$bkt_count" \
            --samples "$samples" \
            --kmeans-iters 30 \
            --threads "$THREADS" \
            --out "$bkt_path"
    fi
}

train_target() {
    local preset="$1"
    local bkt_count="$2"
    local bkt_samples="$3"
    local default_iters="$4"
    local out_name="$5"
    local ckpt_every="$6"
    local discount_every="$7"
    local prune_warmup="$8"

    local iters="${OVERRIDE_ITERS:-$default_iters}"
    local bkt_path="$DATA_DIR/buckets_${bkt_count}_v2.bkt"
    local out_bp="$DATA_DIR/${out_name}.bp"
    local ckpt_path="$DATA_DIR/${out_name}.ckpt"
    local snap_dir="$SNAP_ROOT/${out_name}"
    mkdir -p "$snap_dir"

    echo ""
    echo "========================================================================"
    echo "[server_max] TARGET: $preset | buckets=${bkt_count} (SV2BKT02) | iters=${iters} | threads=${THREADS}"
    echo "========================================================================"
    check_ram_headroom "$preset"
    ensure_buckets_v2 "$bkt_count" "$bkt_samples"

    local resume_args=()
    if [[ -f "$ckpt_path" ]]; then
        echo "[server_max] Found existing checkpoint — RESUMING from $ckpt_path"
        resume_args=(--resume "$ckpt_path")
    fi

    "$BIN" train \
        --preset "$preset" \
        --buckets-file "$bkt_path" \
        --iters "$iters" \
        --threads "$THREADS" \
        --batch 500000 \
        --discount-every "$discount_every" \
        --prune-warmup "$prune_warmup" \
        --ckpt "$ckpt_path" \
        --ckpt-every "$ckpt_every" \
        --snap-dir "$snap_dir" \
        --snaps 8 \
        "${resume_args[@]}" \
        --out "$out_bp"

    echo "[server_max] Cleaning temporary snapshot directory: $snap_dir"
    rm -rf "$snap_dir"

    echo "[server_max] Verifying output artifact..."
    ls -lh "$out_bp" "$bkt_path"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$out_bp" "$bkt_path" | tee "${out_bp}.sha256"
    fi
    echo "[server_max] DONE: $out_bp"
}

build_native_binary

case "$MODE" in
    6max_max)
        # 50.13 GB train RAM -> 13.20 GB live .bp (fits inside 32 GB local desktop!)
        train_target \
            "6max_cash_server_max" 800 200000 3000000000 \
            "bp_n6_s100_cash_server_max_800bkt" \
            200000000 1000000 5000000
        ;;
    8max_max)
        # 56.29 GB train RAM -> 15.98 GB live .bp (fits inside 32 GB local desktop!)
        train_target \
            "8max_cash_server_max" 400 200000 3000000000 \
            "bp_n8_s100_cash_server_max_400bkt" \
            200000000 1000000 5000000
        ;;
    hu200_max)
        # 1.01 GB train RAM -> 0.26 GB live .bp (ultra-fast convergence!)
        train_target \
            "hu200_server_max" 1000 250000 5000000000 \
            "bp_n2_s200_hu200_server_max_1000bkt" \
            500000000 500000 2000000
        ;;
    all)
        "$0" hu200_max "" "$THREADS"
        "$0" 6max_max "" "$THREADS"
        "$0" 8max_max "" "$THREADS"
        ;;
    *)
        echo "Usage: $0 {6max_max|8max_max|hu200_max|all} [ITERS] [THREADS]" >&2
        exit 2
        ;;
esac

echo ""
echo "[server_max] Transfer artifacts back to your local 32 GB Windows desktop:"
echo "  scp user@server:$DATA_DIR/buckets_*_v2.bkt data/solver_v2/"
echo "  scp user@server:$DATA_DIR/bp_*_server_max_*.bp data/solver_v2/"
