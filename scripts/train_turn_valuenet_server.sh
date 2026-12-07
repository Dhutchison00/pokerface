#!/usr/bin/env bash
# Turnkey "Max" Cloud Server ReBeL TurnValueNet Trainer for solver_v2 (Milestone 5)
#
# Full 2-Stage ReBeL Pipeline (sharded & resumable!):
#   Stage 1: Generate broad synthetic exact Turn PBS shards (`gen-turn-data`)
#   Stage 2: Train bootstrap TurnValueNet (`turn_valuenet_server_boot.tvn`)
#   Stage 3: Generate TRUE ReBeL Flop-equilibrium Turn PBS shards (`gen-rebel-turn-data`)
#            by solving random stratified Flops with `flop_dl` + exact `exact_hu` Turn CFVs
#   Stage 4: Train final wide Pre-Norm Residual MLP (`SV2TVN02`) on ALL combined shards
#
# The finished `.tvn` file is only ~10-24 MB and drops straight onto a local desktop
# for sub-3.5s HU Flop search with zero GPU VRAM overhead!
#
# Usage:
#   ./scripts/train_turn_valuenet_server.sh standard [THREADS]   # 40k synth + 80k ReBeL = 120k PBSs, H=512 L=4 (~10.5 MB)
#   ./scripts/train_turn_valuenet_server.sh max      [THREADS]   # 60k synth + 180k ReBeL = 240k PBSs, H=768 L=4 (~23.5 MB)
#
# Safe to interrupt and re-run: completed shards and boot model are reused automatically!

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="${1:-max}"
THREADS="${2:-$(nproc 2>/dev/null || echo 64)}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data/solver_v2}"
SHARD_DIR="${SHARD_DIR:-$DATA_DIR/turn_pbs_server_shards}"
mkdir -p "$DATA_DIR" "$SHARD_DIR"

BIN="$ROOT_DIR/solver_v2/target/release/solver_v2"

echo "[turn_net_server] Building solver_v2 with target-cpu=native (AVX2/AVX-512)..."
RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path "$ROOT_DIR/solver_v2/Cargo.toml"

case "$MODE" in
    standard)
        SYNTH_SHARDS=2
        REBEL_SHARDS=4
        SAMPLES_PER_SHARD=20000
        EQ_BINS=32      # B = 128 dynamic (32 eq bins x 4 river-potential classes)
        BOOT_H=384
        BOOT_L=3
        HIDDEN=512
        BLOCKS=4
        EPOCHS=100
        BATCH=512
        LR="0.0012"
        WD="0.002"
        OUT_TVN="$DATA_DIR/turn_valuenet_server_max.tvn"
        ;;
    max)
        SYNTH_SHARDS=3
        REBEL_SHARDS=9
        SAMPLES_PER_SHARD=20000
        EQ_BINS=48      # B = 192 dynamic (48 eq bins x 4 river-potential classes)
        BOOT_H=512
        BOOT_L=3
        HIDDEN=768
        BLOCKS=4
        EPOCHS=120
        BATCH=512
        LR="0.0010"
        WD="0.002"
        OUT_TVN="$DATA_DIR/turn_valuenet_server_max.tvn"
        ;;
    *)
        echo "Usage: $0 {standard|max} [THREADS]" >&2
        exit 2
        ;;
esac

TOTAL_SYNTH=$((SYNTH_SHARDS * SAMPLES_PER_SHARD))
TOTAL_REBEL=$((REBEL_SHARDS * SAMPLES_PER_SHARD))
TOTAL_SAMPLES=$((TOTAL_SYNTH + TOTAL_REBEL))
BOOT_TVN="$SHARD_DIR/turn_valuenet_${MODE}_eb${EQ_BINS}_boot.tvn"

echo ""
echo "========================================================================"
echo "[turn_net_server] MODE=$MODE | ${TOTAL_SYNTH} synth + ${TOTAL_REBEL} ReBeL = ${TOTAL_SAMPLES} exact Turn PBSs"
echo "[turn_net_server] EQ_BINS=${EQ_BINS} (B=$((EQ_BINS * 4))) | H=${HIDDEN} L=${BLOCKS} | THREADS=${THREADS}"
echo "========================================================================"

SYNTH_LIST=()
for i in $(seq -w 1 "$SYNTH_SHARDS"); do
    SHARD_PATH="$SHARD_DIR/turn_pbs_${MODE}_eb${EQ_BINS}_synth_${i}.tdt"
    SEED=$((20265000 + 10#$i * 7919))
    if [[ -f "$SHARD_PATH" ]]; then
        echo "[turn_net_server] Reusing synth shard ${i}/${SYNTH_SHARDS}: $SHARD_PATH"
    else
        echo "[turn_net_server] Generating synth shard ${i}/${SYNTH_SHARDS} (${SAMPLES_PER_SHARD} PBSs, seed=${SEED})..."
        "$BIN" gen-turn-data \
            --eq-bins "$EQ_BINS" \
            --samples "$SAMPLES_PER_SHARD" \
            --target-exploit 0.25 \
            --max-iters 200 \
            --threads "$THREADS" \
            --seed "$SEED" \
            --out "$SHARD_PATH"
    fi
    SYNTH_LIST+=("$SHARD_PATH")
done

SYNTH_ARG="$(IFS=,; echo "${SYNTH_LIST[*]}")"
if [[ -f "$BOOT_TVN" ]]; then
    echo "[turn_net_server] Reusing bootstrap TurnValueNet: $BOOT_TVN"
else
    echo ""
    echo "[turn_net_server] Stage 2: Training bootstrap TurnValueNet -> $BOOT_TVN ..."
    "$BIN" train-turn-net \
        --data "$SYNTH_ARG" \
        --hidden "$BOOT_H" \
        --blocks "$BOOT_L" \
        --epochs 60 \
        --batch "$BATCH" \
        --lr "$LR" \
        --weight-decay 0.005 \
        --val-frac 0.03 \
        --threads "$THREADS" \
        --seed 20261206 \
        --out "$BOOT_TVN"
fi

REBEL_LIST=()
for i in $(seq -w 1 "$REBEL_SHARDS"); do
    SHARD_PATH="$SHARD_DIR/turn_pbs_${MODE}_eb${EQ_BINS}_rebel_${i}.tdt"
    SEED=$((20275000 + 10#$i * 104729))
    if [[ -f "$SHARD_PATH" ]]; then
        echo "[turn_net_server] Reusing ReBeL shard ${i}/${REBEL_SHARDS}: $SHARD_PATH"
    else
        echo "[turn_net_server] Generating ReBeL Flop-leaf shard ${i}/${REBEL_SHARDS} (${SAMPLES_PER_SHARD} PBSs, seed=${SEED})..."
        "$BIN" gen-rebel-turn-data \
            --turn-net "$BOOT_TVN" \
            --samples "$SAMPLES_PER_SHARD" \
            --target-exploit 0.25 \
            --max-iters 200 \
            --threads "$THREADS" \
            --seed "$SEED" \
            --out "$SHARD_PATH"
    fi
    REBEL_LIST+=("$SHARD_PATH")
done

ALL_SHARDS=("${SYNTH_LIST[@]}" "${REBEL_LIST[@]}")
DATA_ARG="$(IFS=,; echo "${ALL_SHARDS[*]}")"
echo ""
echo "[turn_net_server] Stage 4: Training final Server-Max TurnValueNet -> $OUT_TVN ..."
"$BIN" train-turn-net \
    --data "$DATA_ARG" \
    --hidden "$HIDDEN" \
    --blocks "$BLOCKS" \
    --epochs "$EPOCHS" \
    --batch "$BATCH" \
    --lr "$LR" \
    --weight-decay "$WD" \
    --val-frac 0.03 \
    --threads "$THREADS" \
    --seed 20261208 \
    --out "$OUT_TVN"

echo ""
ls -lh "$OUT_TVN"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$OUT_TVN" | tee "${OUT_TVN}.sha256"
fi
echo ""
echo "[turn_net_server] Transfer to your local desktop (drop-in auto-detected by find_best_turn_net):"
echo "  scp user@server:$OUT_TVN data/solver_v2/"
