#!/usr/bin/env bash
# Turnkey "Max" & "Ultra" Cloud Server ReBeL TurnValueNet Trainer for solver_v2 (Milestone 5)
#
# Full Multi-Round ReBeL Pipeline (sharded & resumable!):
#   Stage 1: Generate broad synthetic exact Turn PBS shards (`gen-turn-data`)
#   Stage 2: Train bootstrap TurnValueNet (`boot.tvn`)
#   Stage 3: Generate Round-1 ReBeL Flop-equilibrium Turn PBS shards (`gen-rebel-turn-data`)
#   Stage 3a (ultra only): Train Round-1 Mid TurnValueNet (`H=768 L=4`) on synth+R1, then generate
#            Round-2 ReBeL shards from the strong Mid model (`target-exploit 0.10%`)!
#   Stage 3b (ultra only): Train Round-2 Mid TurnValueNet (`H=1024 L=4`) on synth+R1+R2, then generate
#            Round-3 ReBeL shards from the Round-2 model (`1.1M` total exact Turn PBSs)!
#   Stage 4: Train final wide Pre-Norm Residual MLP (`SV2TVN02`) on ALL combined shards
#
# Usage:
#   ./scripts/train_turn_valuenet_server.sh standard [THREADS]   # 120k PBSs, B=128, H=512  L=4 (~10.5 MB)
#   ./scripts/train_turn_valuenet_server.sh max      [THREADS]   # 240k PBSs, B=192, H=768  L=4 (~23.5 MB)
#   ./scripts/train_turn_valuenet_server.sh ultra    [THREADS]   # 1.1M PBSs, 3-round ReBeL, 0.10%, B=256, H=1024 L=6 (~58 MB)
#
# Safe to interrupt and re-run: completed shards and intermediate models are reused automatically!

set -euo pipefail

# Guarantee 256-thread CPU scaling without contending on any stray CUDA context.
export SOLVER_V2_CPU_ONLY=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="${1:-max}"
THREADS="${2:-$(nproc 2>/dev/null || echo 64)}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data/solver_v2}"
SHARD_DIR="${SHARD_DIR:-$DATA_DIR/turn_pbs_server_shards}"
mkdir -p "$DATA_DIR" "$SHARD_DIR"

# `gen-turn-data` & `gen-rebel-turn-data` scale linearly to all 256 threads; `train-turn-net`
# mini-batch GEMM/LayerNorm sync is fastest on <= 64 physical cores (override via TRAIN_THREADS).
if [[ -z "${TRAIN_THREADS:-}" ]]; then
    TRAIN_THREADS="$THREADS"
    if [[ "$TRAIN_THREADS" -gt 64 ]]; then
        TRAIN_THREADS=64
    fi
fi

BIN="$ROOT_DIR/solver_v2/target/release/solver_v2"

echo "[turn_net_server] Building solver_v2 with target-cpu=native (Zen 5 AVX-512F / AVX2+FMA)..."
RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path "$ROOT_DIR/solver_v2/Cargo.toml"

REBEL_R2_SHARDS=0
REBEL_R3_SHARDS=0
TARGET_EXPLOIT="0.25"
MAX_TURN_ITERS=200
MID_H=768
MID_L=4
MID2_H=1024
MID2_L=4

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
    ultra)
        # Flagship 256-thread / 2 TB server TurnValueNet: 3-round ReBeL
        # (80k synth + 220k R1 + 340k R2 + 460k R3 = 1,100,000 exact Turn PBSs)
        # with ultra-tight 0.10% Turn exploitability labels, B=256 dynamic buckets,
        # H=1024 L=6 Pre-Norm ResNet (~58 MB .tvn — fits in 7800X3D L3 cache & RTX GPU!).
        SYNTH_SHARDS=4
        REBEL_SHARDS=11
        REBEL_R2_SHARDS=17
        REBEL_R3_SHARDS=23
        SAMPLES_PER_SHARD=20000
        TARGET_EXPLOIT="0.10"
        MAX_TURN_ITERS=400
        EQ_BINS=64      # B = 256 dynamic (64 eq bins x 4 river-potential classes)
        BOOT_H=512
        BOOT_L=3
        MID_H=768
        MID_L=4
        MID2_H=1024
        MID2_L=4
        HIDDEN=1024
        BLOCKS=6
        EPOCHS=120
        BATCH=1024
        LR="0.0008"
        WD="0.002"
        OUT_TVN="$DATA_DIR/turn_valuenet_server_ultra.tvn"
        ;;
    *)
        echo "Usage: $0 {standard|max|ultra} [THREADS]" >&2
        exit 2
        ;;
esac

TOTAL_SYNTH=$((SYNTH_SHARDS * SAMPLES_PER_SHARD))
TOTAL_REBEL=$((REBEL_SHARDS * SAMPLES_PER_SHARD))
TOTAL_REBEL_R2=$((REBEL_R2_SHARDS * SAMPLES_PER_SHARD))
TOTAL_REBEL_R3=$((REBEL_R3_SHARDS * SAMPLES_PER_SHARD))
TOTAL_SAMPLES=$((TOTAL_SYNTH + TOTAL_REBEL + TOTAL_REBEL_R2 + TOTAL_REBEL_R3))
BOOT_TVN="$SHARD_DIR/turn_valuenet_${MODE}_eb${EQ_BINS}_boot.tvn"
MID_TVN="$SHARD_DIR/turn_valuenet_${MODE}_eb${EQ_BINS}_mid1.tvn"
MID2_TVN="$SHARD_DIR/turn_valuenet_${MODE}_eb${EQ_BINS}_mid2.tvn"

echo ""
echo "========================================================================"
echo "[turn_net_server] MODE=$MODE | ${TOTAL_SYNTH} synth + ${TOTAL_REBEL} R1 + ${TOTAL_REBEL_R2} R2 + ${TOTAL_REBEL_R3} R3 = ${TOTAL_SAMPLES} exact Turn PBSs"
echo "[turn_net_server] EQ_BINS=${EQ_BINS} (B=$((EQ_BINS * 4))) | H=${HIDDEN} L=${BLOCKS} | target_expl=${TARGET_EXPLOIT}% (max_iters=${MAX_TURN_ITERS}) | GEN_THREADS=${THREADS} TRAIN_THREADS=${TRAIN_THREADS}"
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
            --target-exploit "$TARGET_EXPLOIT" \
            --max-iters "$MAX_TURN_ITERS" \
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
        --lr "0.0010" \
        --weight-decay 0.005 \
        --val-frac 0.03 \
        --threads "$TRAIN_THREADS" \
        --seed 20261206 \
        --out "$BOOT_TVN"
fi

REBEL_LIST=()
for i in $(seq -w 1 "$REBEL_SHARDS"); do
    SHARD_PATH="$SHARD_DIR/turn_pbs_${MODE}_eb${EQ_BINS}_rebel_${i}.tdt"
    SEED=$((20275000 + 10#$i * 104729))
    if [[ -f "$SHARD_PATH" ]]; then
        echo "[turn_net_server] Reusing ReBeL R1 shard ${i}/${REBEL_SHARDS}: $SHARD_PATH"
    else
        echo "[turn_net_server] Generating ReBeL R1 Flop-leaf shard ${i}/${REBEL_SHARDS} (${SAMPLES_PER_SHARD} PBSs, seed=${SEED})..."
        "$BIN" gen-rebel-turn-data \
            --turn-net "$BOOT_TVN" \
            --samples "$SAMPLES_PER_SHARD" \
            --target-exploit "$TARGET_EXPLOIT" \
            --max-iters "$MAX_TURN_ITERS" \
            --threads "$THREADS" \
            --seed "$SEED" \
            --out "$SHARD_PATH"
    fi
    REBEL_LIST+=("$SHARD_PATH")
done

REBEL_R2_LIST=()
if [[ "$REBEL_R2_SHARDS" -gt 0 ]]; then
    R1_ALL=("${SYNTH_LIST[@]}" "${REBEL_LIST[@]}")
    R1_DATA_ARG="$(IFS=,; echo "${R1_ALL[*]}")"
    if [[ -f "$MID_TVN" ]]; then
        echo "[turn_net_server] Reusing Round-1 Mid TurnValueNet: $MID_TVN"
    else
        echo ""
        echo "[turn_net_server] Stage 3a (ultra): Training Round-1 Mid TurnValueNet -> $MID_TVN ..."
        "$BIN" train-turn-net \
            --data "$R1_DATA_ARG" \
            --hidden "$MID_H" \
            --blocks "$MID_L" \
            --epochs 85 \
            --batch "$BATCH" \
            --lr "0.0010" \
            --weight-decay "$WD" \
            --val-frac 0.03 \
            --threads "$TRAIN_THREADS" \
            --seed 20261209 \
            --out "$MID_TVN"
    fi

    for i in $(seq -w 1 "$REBEL_R2_SHARDS"); do
        SHARD_PATH="$SHARD_DIR/turn_pbs_${MODE}_eb${EQ_BINS}_rebel2_${i}.tdt"
        SEED=$((20285000 + 10#$i * 1299709))
        if [[ -f "$SHARD_PATH" ]]; then
            echo "[turn_net_server] Reusing ReBeL R2 shard ${i}/${REBEL_R2_SHARDS}: $SHARD_PATH"
        else
            echo "[turn_net_server] Generating ReBeL R2 Flop-leaf shard ${i}/${REBEL_R2_SHARDS} (${SAMPLES_PER_SHARD} PBSs, seed=${SEED})..."
            "$BIN" gen-rebel-turn-data \
                --turn-net "$MID_TVN" \
                --samples "$SAMPLES_PER_SHARD" \
                --target-exploit "$TARGET_EXPLOIT" \
                --max-iters "$MAX_TURN_ITERS" \
                --threads "$THREADS" \
                --seed "$SEED" \
                --out "$SHARD_PATH"
        fi
        REBEL_R2_LIST+=("$SHARD_PATH")
    done
fi

REBEL_R3_LIST=()
if [[ "$REBEL_R3_SHARDS" -gt 0 ]]; then
    R2_ALL=("${SYNTH_LIST[@]}" "${REBEL_LIST[@]}" "${REBEL_R2_LIST[@]}")
    R2_DATA_ARG="$(IFS=,; echo "${R2_ALL[*]}")"
    if [[ -f "$MID2_TVN" ]]; then
        echo "[turn_net_server] Reusing Round-2 Mid TurnValueNet: $MID2_TVN"
    else
        echo ""
        echo "[turn_net_server] Stage 3b (ultra): Training Round-2 Mid TurnValueNet -> $MID2_TVN ..."
        "$BIN" train-turn-net \
            --data "$R2_DATA_ARG" \
            --hidden "$MID2_H" \
            --blocks "$MID2_L" \
            --epochs 100 \
            --batch "$BATCH" \
            --lr "0.0009" \
            --weight-decay "$WD" \
            --val-frac 0.03 \
            --threads "$TRAIN_THREADS" \
            --seed 20261210 \
            --out "$MID2_TVN"
    fi

    for i in $(seq -w 1 "$REBEL_R3_SHARDS"); do
        SHARD_PATH="$SHARD_DIR/turn_pbs_${MODE}_eb${EQ_BINS}_rebel3_${i}.tdt"
        SEED=$((20295000 + 10#$i * 15485863))
        if [[ -f "$SHARD_PATH" ]]; then
            echo "[turn_net_server] Reusing ReBeL R3 shard ${i}/${REBEL_R3_SHARDS}: $SHARD_PATH"
        else
            echo "[turn_net_server] Generating ReBeL R3 Flop-leaf shard ${i}/${REBEL_R3_SHARDS} (${SAMPLES_PER_SHARD} PBSs, seed=${SEED})..."
            "$BIN" gen-rebel-turn-data \
                --turn-net "$MID2_TVN" \
                --samples "$SAMPLES_PER_SHARD" \
                --target-exploit "$TARGET_EXPLOIT" \
                --max-iters "$MAX_TURN_ITERS" \
                --threads "$THREADS" \
                --seed "$SEED" \
                --out "$SHARD_PATH"
        fi
        REBEL_R3_LIST+=("$SHARD_PATH")
    done
fi

ALL_SHARDS=("${SYNTH_LIST[@]}" "${REBEL_LIST[@]}" "${REBEL_R2_LIST[@]}" "${REBEL_R3_LIST[@]}")
DATA_ARG="$(IFS=,; echo "${ALL_SHARDS[*]}")"
echo ""
echo "[turn_net_server] Stage 4: Training final TurnValueNet -> $OUT_TVN ..."
"$BIN" train-turn-net \
    --data "$DATA_ARG" \
    --hidden "$HIDDEN" \
    --blocks "$BLOCKS" \
    --epochs "$EPOCHS" \
    --batch "$BATCH" \
    --lr "$LR" \
    --weight-decay "$WD" \
    --val-frac 0.03 \
    --threads "$TRAIN_THREADS" \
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
