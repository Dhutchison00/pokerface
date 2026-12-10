#!/usr/bin/env bash
# Master Turnkey Cloud Server Training Suite for solver_v2 (All 4+ Complete Profiles)
#
# Profiles covered (every profile supports 2 -> 8 players & up to 5-way native postflop):
#   1. Cash GTO     (raked 5%/3bb 2m/6m/8m + unraked r0 6m for OpenPoker.ai)
#   2. Cash Exploit (--opp-profile soft_pool --opp-mix 0.50, --limp all, raked + r0 OpenPoker.ai)
#   3. MTT GTO      (0% rake, 0.125bb ante, 8m 10-300bb + native 4m, 3m & 2m Final Table)
#   4. MTT Exploit  (--opp-profile soft_pool --opp-mix 0.50, --limp all, 8m + native 4m/3m/2m FT)
#   5. Bonus (opt-in via INCLUDE_STATION=1): Cash Station (--opp-profile limp_station --opp-mix 0.70)
#
# Modes:
#   Standard (64-128 vCPU, 128 GB RAM, sequential, ~160 GB total .bp):
#     ./scripts/run_server_suite.sh phase0        [THREADS]
#     ./scripts/run_server_suite.sh cash_gto      [THREADS]
#     ./scripts/run_server_suite.sh cash_exploit  [THREADS]
#     ./scripts/run_server_suite.sh mtt_gto       [THREADS]
#     ./scripts/run_server_suite.sh mtt_exploit   [THREADS]
#     ./scripts/run_server_suite.sh all           [THREADS]
#
#   Ultra (128 physical OCPUs / 256 threads, 2 TB RAM, NUMA-pinned parallel pool + /dev/shm snaps):
#     ./scripts/run_server_suite.sh all_ultra     [THREADS]  # Runs EVERYTHING end-to-end!
#     ./scripts/run_server_suite.sh ultra_tvn     [THREADS]  # Only 3-round 1.1M-PBS TurnValueNet Ultra
#     ./scripts/run_server_suite.sh ultra_bps     [THREADS]  # Only NUMA-parallel Ultra blueprints
#
# Crash / spot-instance safe:
#   - Completed `.bp` files are skipped automatically (set FORCE=1 to retrain).
#   - Interrupted runs resume seamlessly from persistent NVMe `.ckpt` checkpoints.
#   - Temporary snapshots use `/dev/shm` RAM disk when free space permits and are deleted after merge.
#   - Companion preflop `.npz` charts are auto-exported when `python3` + `numpy` are available.
#   - Every finished `.bp` stays <= 17.3 GB so it loads cleanly on a 32 GB desktop via BlueprintRegistry.

set -euo pipefail

export SOLVER_V2_CPU_ONLY=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PHASE="${1:-all}"
THREADS="${2:-$(nproc 2>/dev/null || echo 64)}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data/solver_v2}"
SNAP_ROOT="${SNAP_ROOT:-$DATA_DIR/snaps_suite_tmp}"
LOG_DIR="${LOG_DIR:-$DATA_DIR/logs_suite}"
FORCE="${FORCE:-0}"
OPP_MIX="${OPP_MIX:-0.50}"
STATION_MIX="${STATION_MIX:-0.70}"
INCLUDE_STATION="${INCLUDE_STATION:-0}"
ULTRA_WORKERS="${ULTRA_WORKERS:-}"
ULTRA_SNAPS="${ULTRA_SNAPS:-16}"
MAX_LIVE_GB="${MAX_LIVE_GB:-18.0}"
mkdir -p "$DATA_DIR" "$SNAP_ROOT" "$LOG_DIR"

BIN="$ROOT_DIR/solver_v2/target/release/solver_v2"

build_native_binary() {
    local cpu_model="unknown"
    local has_avx512="no"
    if [[ -r /proc/cpuinfo ]]; then
        cpu_model="$(awk -F': ' '/model name/ {print $2; exit}' /proc/cpuinfo || echo unknown)"
        if grep -qm1 'avx512f' /proc/cpuinfo; then
            has_avx512="yes"
        fi
    fi
    echo "[suite] Host CPU: ${cpu_model} | AVX-512F=${has_avx512} | threads=${THREADS}"
    echo "[suite] Building solver_v2 with target-cpu=native (Zen 5 AVX-512F / AVX2+FMA)..."
    RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path "$ROOT_DIR/solver_v2/Cargo.toml"
    echo "[suite] Binary ready: $BIN"
}

ensure_buckets_v2() {
    local bkt_count="$1"
    local samples="$2"
    local km_iters="${3:-30}"
    local bkt_threads="${4:-$THREADS}"
    local bkt_path="$DATA_DIR/buckets_${bkt_count}_v2.bkt"
    if [[ -f "$bkt_path" ]]; then
        echo "[suite] Reusing SV2BKT02 buckets: $bkt_path"
    else
        echo "[suite] Building SV2BKT02 buckets (${bkt_count}, ${samples} samples/street, ${km_iters} iters, ${bkt_threads} threads)..."
        "$BIN" build-buckets \
            --buckets "$bkt_count" \
            --samples "$samples" \
            --kmeans-iters "$km_iters" \
            --threads "$bkt_threads" \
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

pick_snap_root() {
    local snaps_count="$1"
    local est_live_gb="$2"
    local workers="${JOB_WORKERS:-1}"
    if [[ "$workers" -lt 1 ]]; then
        workers=1
    fi
    local need_gb
    need_gb="$(awk -v s="$snaps_count" -v g="$est_live_gb" 'BEGIN { printf "%d", (s * g) + 1 }')"
    if [[ -d /dev/shm ]] && command -v df >/dev/null 2>&1; then
        local shm_total_gb shm_free_gb per_worker_cap
        shm_total_gb="$(df -BG --output=size /dev/shm 2>/dev/null | tail -n 1 | tr -dc '0-9' || true)"
        shm_free_gb="$(df -BG --output=avail /dev/shm 2>/dev/null | tail -n 1 | tr -dc '0-9' || true)"
        shm_total_gb="${shm_total_gb:-0}"
        shm_free_gb="${shm_free_gb:-0}"
        per_worker_cap=$(( (shm_total_gb - 64) / workers ))
        if [[ "$per_worker_cap" -gt 0 && "$need_gb" -le "$per_worker_cap" && "$shm_free_gb" -ge $((need_gb + 64)) ]]; then
            echo "/dev/shm/solver_v2_snaps"
            return 0
        fi
    fi
    echo "$SNAP_ROOT"
}

# train_bp PRESET STACK BUCKETS ITERS OUT_NAME OPP_PROFILE [EXTRA_ARGS...]
# Honors optional env overrides for NUMA-parallel workers:
#   JOB_THREADS, JOB_SNAPS, JOB_OPP_MIX, NUMA_PREFIX
train_bp() {
    local preset="$1"
    local stack="$2"
    local bkt_count="$3"
    local iters="$4"
    local out_name="$5"
    local opp_prof="$6"
    shift 6
    local extra_args=("$@")

    local run_threads="${JOB_THREADS:-$THREADS}"
    local run_snaps="${JOB_SNAPS:-8}"
    local run_mix="${JOB_OPP_MIX:-}"
    if [[ -z "$run_mix" ]]; then
        if [[ "$opp_prof" == "limp_station" ]]; then
            run_mix="$STATION_MIX"
        else
            run_mix="$OPP_MIX"
        fi
    fi

    local bkt_path="$DATA_DIR/buckets_${bkt_count}_v2.bkt"
    local out_bp="$DATA_DIR/${out_name}.bp"
    local ckpt_path="$DATA_DIR/${out_name}.ckpt"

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
    echo "[suite] TARGET: ${out_name} | preset=${preset} stack=${stack}bb bkt=${bkt_count} iters=${iters} opp=${opp_prof}@${run_mix} threads=${run_threads} snaps=${run_snaps}"
    echo "========================================================================"
    local est_json
    est_json="$("$BIN" estimate --preset "$preset" --stack "$stack" --buckets "$bkt_count" "${extra_args[@]}")"
    echo "[suite] Estimate: $est_json"
    local est_live_gb
    est_live_gb="$(echo "$est_json" | sed -n 's/.*"inference_ram_gb":\([0-9.]*\).*/\1/p')"
    est_live_gb="${est_live_gb:-16}"
    if awk -v live="$est_live_gb" -v cap="$MAX_LIVE_GB" 'BEGIN { exit !(live > cap) }'; then
        echo "[suite] ERROR: Target '${out_name}' live .bp (${est_live_gb} GB) exceeds local desktop cap MAX_LIVE_GB=${MAX_LIVE_GB} GB!" >&2
        exit 1
    fi
    if command -v free >/dev/null 2>&1; then
        local avail_gb need_gb
        avail_gb="$(free -g | awk '/^Mem:/ {print $2}')"
        need_gb="$(echo "$est_json" | sed -n 's/.*"training_ram_gb":\([0-9.]*\).*/\1/p' | awk '{printf "%d", $1 + 8}')"
        if [[ -n "$need_gb" && "$avail_gb" -lt "$need_gb" ]]; then
            echo "[suite] ERROR: Target '${out_name}' needs ~${need_gb} GB RAM, host has ${avail_gb} GB." >&2
            exit 1
        fi
    fi

    ensure_buckets_v2 "$bkt_count" "$bkt_samples" 30 "$run_threads"

    local snap_base
    snap_base="$(pick_snap_root "$run_snaps" "$est_live_gb")"
    local snap_dir="$snap_base/${out_name}"
    mkdir -p "$snap_dir"
    echo "[suite] Snapshot dir: $snap_dir (snaps=${run_snaps})"

    local resume_args=()
    if [[ -f "$ckpt_path" ]]; then
        echo "[suite] Found checkpoint — RESUMING from $ckpt_path"
        resume_args=(--resume "$ckpt_path")
    fi

    local opp_args=()
    if [[ "$opp_prof" != "gto" ]]; then
        opp_args=(--opp-profile "$opp_prof" --opp-mix "$run_mix")
    fi

    # Adaptive batch, DCFR discount cadence (~250 steps/run), prune warmup, and 20% checkpoints:
    # avoids 15,000x 60 GB RAM discount scans and 37x 60 GB SSD checkpoint writes on 15B-deal jobs!
    local batch_sz=500000
    if [[ "$iters" -gt 6000000000 ]]; then
        batch_sz=5000000
    elif [[ "$iters" -gt 2000000000 ]]; then
        batch_sz=2000000
    fi

    local discount_every=$((iters / 250))
    if [[ "$discount_every" -lt 1000000 ]]; then
        discount_every=1000000
    fi
    # Snap discount_every up to a clean multiple of batch_sz
    discount_every=$(( ((discount_every + batch_sz - 1) / batch_sz) * batch_sz ))

    local prune_warmup=$((iters / 100))
    if [[ "$prune_warmup" -lt 5000000 ]]; then
        prune_warmup=5000000
    elif [[ "$prune_warmup" -gt 50000000 ]]; then
        prune_warmup=50000000
    fi

    local ckpt_every=$((iters / 5))
    if [[ "$ckpt_every" -lt 250000000 ]]; then
        ckpt_every=250000000
    fi

    local numa_cmd=()
    if [[ -n "${NUMA_PREFIX:-}" ]]; then
        # shellcheck disable=SC2206
        numa_cmd=(${NUMA_PREFIX})
    fi

    echo "[suite] Schedule: target_iters=${iters} batch=${batch_sz} discount_every=${discount_every} prune_warmup=${prune_warmup} ckpt_every=${ckpt_every} (no-final-ckpt)"

    "${numa_cmd[@]}" "$BIN" train \
        --preset "$preset" \
        --stack "$stack" \
        --buckets "$bkt_count" \
        --buckets-file "$bkt_path" \
        --target-iters "$iters" \
        --threads "$run_threads" \
        --batch "$batch_sz" \
        --discount-every "$discount_every" \
        --prune-warmup "$prune_warmup" \
        --ckpt "$ckpt_path" \
        --ckpt-every "$ckpt_every" \
        --no-final-ckpt \
        --snap-dir "$snap_dir" \
        --snaps "$run_snaps" \
        "${opp_args[@]}" \
        "${extra_args[@]}" \
        "${resume_args[@]}" \
        --out "$out_bp"

    echo "[suite] Cleaning temporary snapshots & checkpoint..."
    rm -rf "$snap_dir" "$ckpt_path"

    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$out_bp" | tee "${out_bp}.sha256"
    fi

    # Auto-export companion preflop .npz chart if python3 + numpy are available on the host
    if command -v python3 >/dev/null 2>&1 && python3 -c "import numpy" 2>/dev/null; then
        local exp_opp_args=()
        if [[ "$opp_prof" != "gto" ]]; then
            exp_opp_args=(--opp-profile "$opp_prof" --opp-mix "$run_mix")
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

# ==============================================================================
# Standard 128 GB RAM Sequential Phases (`phase0`, `cash_gto`, `cash_exploit`, `mtt_gto`, `mtt_exploit`, `all`)
# ==============================================================================
run_phase0() {
    echo ">>> PHASE 0: Shared Neural TurnValueNet max (240k PBSs) + All 4 HU (2-Max) Profiles"
    if [[ ! -f "$DATA_DIR/turn_valuenet_server_max.tvn" || "$FORCE" == "1" ]]; then
        "$ROOT_DIR/scripts/train_turn_valuenet_server.sh" max "$THREADS"
    else
        echo "[suite] SKIP already finished TurnValueNet: $DATA_DIR/turn_valuenet_server_max.tvn"
    fi

    train_bp "hu200_server_max" 200 1000 5000000000 "bp_n2_s200_hu200_server_max_1000bkt" "gto"
    train_bp "hu200_server_max" 100 1000 3000000000 "bp_n2_s100_hu200_server_max_1000bkt" "gto"
    train_bp "hu200_multi"      200 600  2500000000 "bp_n2_s200_hu_cash_exploit_600bkt"  "soft_pool"
    train_bp "hu200_multi"      100 600  2000000000 "bp_n2_s100_hu_cash_exploit_600bkt"  "soft_pool"
    for st in 20 40 100; do
        train_bp "hu_mtt_server" "$st" 600 2000000000 "bp_n2_s${st}_hu_mtt_server_600bkt"  "gto"
        train_bp "hu_mtt_server" "$st" 600 2000000000 "bp_n2_s${st}_hu_mtt_exploit_600bkt" "soft_pool"
    done
}

run_cash_gto() {
    echo ">>> PHASE 1: CASH GTO (6-Max r5c3 + OpenPoker r0, & 8-Max 10-300bb, TRUE 5-Way)"
    train_bp "6max_cash_5w_server" 100 800 3000000000 "bp_n6_s100_cash_5w_server_800bkt" "gto"
    for st in 20 35 50 200 300; do
        train_bp "6max_cash_clean_5w" "$st" 600 1500000000 "bp_n6_s${st}_cash_clean_5w_600bkt" "gto"
    done
    for st in 50 100 200 300; do
        train_bp "6max_cash_limp_5w" "$st" 400 1500000000 "bp_n6_s${st}_cash_limp_5w_400bkt" "gto"
    done
    train_bp "6max_cash_5w_server" 100 800 2500000000 "bp_n6_s100_cash_5w_server_r0_800bkt" "gto" --rake-pct 0 --rake-cap 0
    for st in 100 200; do
        train_bp "6max_cash_limp_5w" "$st" 400 1500000000 "bp_n6_s${st}_cash_limp_5w_r0_400bkt" "gto" --rake-pct 0 --rake-cap 0
    done
    train_bp "8max_cash_5w_server" 10  400 1000000000 "bp_n8_s10_cash_5w_server_400bkt"  "gto"
    train_bp "8max_cash_5w_server" 20  400 1000000000 "bp_n8_s20_cash_5w_server_400bkt"  "gto"
    train_bp "8max_cash_5w_server" 35  400 1200000000 "bp_n8_s35_cash_5w_server_400bkt"  "gto"
    train_bp "8max_cash_5w_server" 50  400 2000000000 "bp_n8_s50_cash_5w_server_400bkt"  "gto"
    train_bp "8max_cash_5w_server" 100 400 3000000000 "bp_n8_s100_cash_5w_server_400bkt" "gto"
    train_bp "8max_cash_deep_5w"   200 400 2000000000 "bp_n8_s200_cash_deep_5w_400bkt"   "gto"
    train_bp "8max_cash_deep_5w"   300 400 2000000000 "bp_n8_s300_cash_deep_5w_400bkt"   "gto"
    train_bp "8max_cash_limp_5w"   100 300 1500000000 "bp_n8_s100_cash_limp_5w_300bkt"   "gto"
}

run_cash_exploit() {
    echo ">>> PHASE 2: CASH EXPLOIT (6-Max r5c3 + OpenPoker r0, & 8-Max 20-300bb, --limp all, 5-Way)"
    for st in 50 100 200 300; do
        train_bp "6max_cash_limp_5w" "$st" 400 1500000000 "bp_n6_s${st}_cash_limp_5w_exploit_400bkt" "soft_pool"
    done
    for st in 100 200 300; do
        train_bp "6max_cash_limp_5w" "$st" 400 1500000000 "bp_n6_s${st}_cash_limp_5w_r0_exploit_400bkt" "soft_pool" --rake-pct 0 --rake-cap 0
    done
    for st in 20 35 50 100; do
        train_bp "8max_cash_limp_5w" "$st" 300 1500000000 "bp_n8_s${st}_cash_limp_5w_exploit_300bkt" "soft_pool"
    done
    for st in 200 300; do
        train_bp "8max_cash_limp_5w" "$st" 200 1500000000 "bp_n8_s${st}_cash_limp_5w_exploit_200bkt" "soft_pool"
    done
}

run_mtt_gto() {
    echo ">>> PHASE 3: MTT GTO (8-Max 10-300bb + Native 4-Max & 3-Max Final Table, 5-Way)"
    train_bp "8max_mtt_5w_server" 10  400 1000000000 "bp_n8_s10_mtt_5w_server_400bkt"  "gto"
    train_bp "8max_mtt_5w_server" 20  400 1200000000 "bp_n8_s20_mtt_5w_server_400bkt"  "gto"
    train_bp "8max_mtt_5w_server" 35  400 1500000000 "bp_n8_s35_mtt_5w_server_400bkt"  "gto"
    train_bp "8max_mtt_5w_server" 50  400 2000000000 "bp_n8_s50_mtt_5w_server_400bkt"  "gto"
    train_bp "8max_mtt_5w_server" 100 300 2500000000 "bp_n8_s100_mtt_5w_server_300bkt" "gto"
    train_bp "8max_mtt_5w_server" 200 400 2000000000 "bp_n8_s200_mtt_5w_server_400bkt" "gto"
    train_bp "8max_mtt_5w_server" 300 400 2000000000 "bp_n8_s300_mtt_5w_server_400bkt" "gto"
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

# ==============================================================================
# ULTRA 256-Thread / 2 TB RAM NUMA-Parallel Suite (`all_ultra`, `ultra_tvn`, `ultra_bps`)
# ==============================================================================
run_ultra_tvn() {
    echo ""
    echo "========================================================================"
    echo ">>> ULTRA STAGE 0: 3-Round ReBeL TurnValueNet ULTRA (1.1M PBSs, 0.10%, B=256, H=1024 L=6)"
    echo "========================================================================"
    if [[ ! -f "$DATA_DIR/turn_valuenet_server_ultra.tvn" || "$FORCE" == "1" ]]; then
        "$ROOT_DIR/scripts/train_turn_valuenet_server.sh" ultra "$THREADS"
    else
        echo "[suite] SKIP already finished TurnValueNet Ultra: $DATA_DIR/turn_valuenet_server_ultra.tvn"
    fi
}

detect_numa_nodes() {
    if command -v numactl >/dev/null 2>&1; then
        local n
        n="$(numactl --hardware 2>/dev/null | awk '/^available:/ {print $2}' || echo 1)"
        echo "${n:-1}"
    else
        echo 1
    fi
}

numa_prefix_for_slot() {
    local slot="$1"
    local workers="$2"
    local numa_nodes="$3"
    if [[ "$numa_nodes" -le 1 ]] || ! command -v numactl >/dev/null 2>&1; then
        echo ""
        return 0
    fi
    if [[ "$numa_nodes" -ge "$workers" ]]; then
        # Group contiguous NUMA domains per worker (e.g. 8 NUMA / 4 workers -> 0,1 | 2,3 | 4,5 | 6,7)
        local per=$((numa_nodes / workers))
        local start=$((slot * per))
        local end=$((start + per - 1))
        if [[ "$per" -eq 1 ]]; then
            echo "numactl --cpunodebind=${start} --membind=${start}"
        else
            echo "numactl --cpunodebind=${start}-${end} --membind=${start}-${end}"
        fi
    else
        local node=$((slot % numa_nodes))
        echo "numactl --cpunodebind=${node} --membind=${node}"
    fi
}

run_ultra_blueprints() {
    local numa_nodes
    numa_nodes="$(detect_numa_nodes)"

    # Default: 4 parallel NUMA-pinned workers (64 threads each on a 256-thread box).
    # Keeps peak RAM well under ~400 GB / 2,048 GB and eliminates cross-socket atomic contention!
    local workers="${ULTRA_WORKERS}"
    if [[ -z "$workers" ]]; then
        if [[ "$THREADS" -ge 192 ]]; then
            workers=4
        elif [[ "$THREADS" -ge 96 ]]; then
            workers=3
        elif [[ "$THREADS" -ge 48 ]]; then
            workers=2
        else
            workers=1
        fi
    fi
    local job_threads=$((THREADS / workers))
    if [[ "$job_threads" -lt 8 ]]; then
        job_threads=8
    fi

    echo ""
    echo "========================================================================"
    echo ">>> ULTRA BLUEPRINTS: ${workers} parallel workers x ${job_threads} threads | NUMA nodes=${numa_nodes} | snaps=${ULTRA_SNAPS}"
    echo ">>> Pre-building high-precision SV2BKT02 bucket abstractions (500k samples, 50 iters) using all ${THREADS} threads..."
    echo "========================================================================"
    for bkt in 200 300 400 600 800 1000 1600; do
        ensure_buckets_v2 "$bkt" 500000 50 "$THREADS"
    done

    # Ordered largest/highest-priority first so heavy jobs overlap cleanly with zero tail stragglers!
    # Every target is strictly <= 17.24 GB live .bp (enforced by MAX_LIVE_GB=18.0 for 32 GB desktop!).
    # Format per entry: "PRESET|STACK|BUCKETS|ITERS|OUT_NAME|OPP_PROFILE|EXTRA_ARGS"
    local JOBS=(
        # --- Flagship Heavy 8-Max & 1,600-Bucket 6-Max (12B-15B deals, 16 snaps!) ---
        "8max_cash_5w_server|100|400|15000000000|bp_n8_s100_cash_5w_server_400bkt|gto|"
        "6max_cash_5w_server|100|1600|15000000000|bp_n6_s100_cash_5w_server_1600bkt|gto|"
        "8max_mtt_5w_server|100|300|12000000000|bp_n8_s100_mtt_5w_server_300bkt|gto|"
        "6max_cash_5w_server|100|1600|12000000000|bp_n6_s100_cash_5w_server_r0_1600bkt|gto|--rake-pct 0 --rake-cap 0"

        # --- 8-Max Deep GTO (200-300bb @ 800 bkt) & 8-Max Limp-All (100-300bb, 8B-10B deals) ---
        "8max_cash_deep_5w|300|800|10000000000|bp_n8_s300_cash_deep_5w_800bkt|gto|"
        "8max_cash_deep_5w|200|800|10000000000|bp_n8_s200_cash_deep_5w_800bkt|gto|"
        "8max_cash_limp_5w|300|200|8000000000|bp_n8_s300_cash_limp_5w_exploit_200bkt|soft_pool|"
        "8max_cash_limp_5w|200|200|8000000000|bp_n8_s200_cash_limp_5w_exploit_200bkt|soft_pool|"
        "8max_cash_limp_5w|100|300|10000000000|bp_n8_s100_cash_limp_5w_exploit_300bkt|soft_pool|"
        "8max_mtt_limp_5w|200|200|8000000000|bp_n8_s200_mtt_limp_5w_exploit_200bkt|soft_pool|"
        "8max_mtt_limp_5w|100|300|10000000000|bp_n8_s100_mtt_limp_5w_exploit_300bkt|soft_pool|"
        "8max_cash_limp_5w|200|200|8000000000|bp_n8_s200_cash_limp_5w_200bkt|gto|"
        "8max_cash_limp_5w|100|300|10000000000|bp_n8_s100_cash_limp_5w_300bkt|gto|"

        # --- 6-Max Cash Limp-All (GTO + Exploit, Raked + OpenPoker r0, 8B-10B deals) ---
        "6max_cash_limp_5w|300|400|8000000000|bp_n6_s300_cash_limp_5w_400bkt|gto|"
        "6max_cash_limp_5w|200|600|8000000000|bp_n6_s200_cash_limp_5w_600bkt|gto|"
        "6max_cash_limp_5w|100|600|10000000000|bp_n6_s100_cash_limp_5w_600bkt|gto|"
        "6max_cash_limp_5w|50|600|8000000000|bp_n6_s50_cash_limp_5w_600bkt|gto|"
        "6max_cash_limp_5w|200|600|8000000000|bp_n6_s200_cash_limp_5w_r0_600bkt|gto|--rake-pct 0 --rake-cap 0"
        "6max_cash_limp_5w|100|600|10000000000|bp_n6_s100_cash_limp_5w_r0_600bkt|gto|--rake-pct 0 --rake-cap 0"
        "6max_cash_limp_5w|300|400|8000000000|bp_n6_s300_cash_limp_5w_exploit_400bkt|soft_pool|"
        "6max_cash_limp_5w|200|600|8000000000|bp_n6_s200_cash_limp_5w_exploit_600bkt|soft_pool|"
        "6max_cash_limp_5w|100|600|10000000000|bp_n6_s100_cash_limp_5w_exploit_600bkt|soft_pool|"
        "6max_cash_limp_5w|50|600|8000000000|bp_n6_s50_cash_limp_5w_exploit_600bkt|soft_pool|"
        "6max_cash_limp_5w|300|400|8000000000|bp_n6_s300_cash_limp_5w_r0_exploit_400bkt|soft_pool|--rake-pct 0 --rake-cap 0"
        "6max_cash_limp_5w|200|600|8000000000|bp_n6_s200_cash_limp_5w_r0_exploit_600bkt|soft_pool|--rake-pct 0 --rake-cap 0"
        "6max_cash_limp_5w|100|600|10000000000|bp_n6_s100_cash_limp_5w_r0_exploit_600bkt|soft_pool|--rake-pct 0 --rake-cap 0"
        "6max_cash_limp_5w|50|600|8000000000|bp_n6_s50_cash_limp_5w_r0_exploit_600bkt|soft_pool|--rake-pct 0 --rake-cap 0"

        # --- 8-Max MTT GTO (10-50, 200-300bb @ 800 bkt) & 8-Max Cash GTO (10-50bb @ 600 bkt) ---
        "8max_mtt_5w_server|300|800|10000000000|bp_n8_s300_mtt_5w_server_800bkt|gto|"
        "8max_mtt_5w_server|200|800|10000000000|bp_n8_s200_mtt_5w_server_800bkt|gto|"
        "8max_mtt_5w_server|50|800|10000000000|bp_n8_s50_mtt_5w_server_800bkt|gto|"
        "8max_mtt_5w_server|35|800|8000000000|bp_n8_s35_mtt_5w_server_800bkt|gto|"
        "8max_mtt_5w_server|20|800|6000000000|bp_n8_s20_mtt_5w_server_800bkt|gto|"
        "8max_mtt_5w_server|10|800|5000000000|bp_n8_s10_mtt_5w_server_800bkt|gto|"
        "8max_cash_5w_server|50|600|10000000000|bp_n8_s50_cash_5w_server_600bkt|gto|"
        "8max_cash_5w_server|35|600|8000000000|bp_n8_s35_cash_5w_server_600bkt|gto|"
        "8max_cash_5w_server|20|600|6000000000|bp_n8_s20_cash_5w_server_600bkt|gto|"
        "8max_cash_5w_server|10|600|5000000000|bp_n8_s10_cash_5w_server_600bkt|gto|"

        # --- 8-Max Cash & MTT Limp Exploit Mid/Short Stacks (10-50bb, 5B-8B deals) ---
        "8max_cash_limp_5w|50|300|8000000000|bp_n8_s50_cash_limp_5w_exploit_300bkt|soft_pool|"
        "8max_cash_limp_5w|35|300|6000000000|bp_n8_s35_cash_limp_5w_exploit_300bkt|soft_pool|"
        "8max_cash_limp_5w|20|300|5000000000|bp_n8_s20_cash_limp_5w_exploit_300bkt|soft_pool|"
        "8max_cash_limp_5w|50|300|8000000000|bp_n8_s50_cash_limp_5w_300bkt|gto|"
        "8max_mtt_limp_5w|50|300|8000000000|bp_n8_s50_mtt_limp_5w_exploit_300bkt|soft_pool|"
        "8max_mtt_limp_5w|35|300|6000000000|bp_n8_s35_mtt_limp_5w_exploit_300bkt|soft_pool|"
        "8max_mtt_limp_5w|20|300|5000000000|bp_n8_s20_mtt_limp_5w_exploit_300bkt|soft_pool|"
        "8max_mtt_limp_5w|10|300|5000000000|bp_n8_s10_mtt_limp_5w_exploit_300bkt|soft_pool|"

        # --- 6-Max Clean GTO Stack Ladder (20-300bb @ 1000 bkt, 6B-8B deals) ---
        "6max_cash_clean_5w|300|1000|8000000000|bp_n6_s300_cash_clean_5w_1000bkt|gto|"
        "6max_cash_clean_5w|200|1000|8000000000|bp_n6_s200_cash_clean_5w_1000bkt|gto|"
        "6max_cash_clean_5w|50|1000|8000000000|bp_n6_s50_cash_clean_5w_1000bkt|gto|"
        "6max_cash_clean_5w|35|1000|6000000000|bp_n6_s35_cash_clean_5w_1000bkt|gto|"
        "6max_cash_clean_5w|20|1000|6000000000|bp_n6_s20_cash_clean_5w_1000bkt|gto|"

        # --- Native 4-Max & 3-Max Final Table MTT (GTO + Exploit, 1000 bkt, 6B-8B deals, < 0.7 GB each!) ---
        "4max_mtt_server|50|1000|8000000000|bp_n4_s50_mtt_server_1000bkt|gto|"
        "4max_mtt_server|35|1000|8000000000|bp_n4_s35_mtt_server_1000bkt|gto|"
        "4max_mtt_server|20|1000|6000000000|bp_n4_s20_mtt_server_1000bkt|gto|"
        "4max_mtt_server|10|1000|5000000000|bp_n4_s10_mtt_server_1000bkt|gto|"
        "4max_mtt_server|50|1000|8000000000|bp_n4_s50_mtt_server_exploit_1000bkt|soft_pool|"
        "4max_mtt_server|35|1000|8000000000|bp_n4_s35_mtt_server_exploit_1000bkt|soft_pool|"
        "4max_mtt_server|20|1000|6000000000|bp_n4_s20_mtt_server_exploit_1000bkt|soft_pool|"
        "4max_mtt_server|10|1000|5000000000|bp_n4_s10_mtt_server_exploit_1000bkt|soft_pool|"
        "3max_mtt_server|50|1000|8000000000|bp_n3_s50_mtt_server_1000bkt|gto|"
        "3max_mtt_server|35|1000|8000000000|bp_n3_s35_mtt_server_1000bkt|gto|"
        "3max_mtt_server|20|1000|6000000000|bp_n3_s20_mtt_server_1000bkt|gto|"
        "3max_mtt_server|10|1000|5000000000|bp_n3_s10_mtt_server_1000bkt|gto|"
        "3max_mtt_server|50|1000|8000000000|bp_n3_s50_mtt_server_exploit_1000bkt|soft_pool|"
        "3max_mtt_server|35|1000|8000000000|bp_n3_s35_mtt_server_exploit_1000bkt|soft_pool|"
        "3max_mtt_server|20|1000|6000000000|bp_n3_s20_mtt_server_exploit_1000bkt|soft_pool|"
        "3max_mtt_server|10|1000|5000000000|bp_n3_s10_mtt_server_exploit_1000bkt|soft_pool|"

        # --- All 4 HU (2-Max) Profiles (15B/10B/8B/6B deals, < 0.4 GB each!) ---
        "hu200_server_max|200|1000|15000000000|bp_n2_s200_hu200_server_max_1000bkt|gto|"
        "hu200_server_max|100|1000|10000000000|bp_n2_s100_hu200_server_max_1000bkt|gto|"
        "hu200_multi|200|800|8000000000|bp_n2_s200_hu_cash_exploit_800bkt|soft_pool|"
        "hu200_multi|100|800|6000000000|bp_n2_s100_hu_cash_exploit_800bkt|soft_pool|"
        "hu_mtt_server|100|800|8000000000|bp_n2_s100_hu_mtt_server_800bkt|gto|"
        "hu_mtt_server|40|800|6000000000|bp_n2_s40_hu_mtt_server_800bkt|gto|"
        "hu_mtt_server|20|800|6000000000|bp_n2_s20_hu_mtt_server_800bkt|gto|"
        "hu_mtt_server|100|800|8000000000|bp_n2_s100_hu_mtt_exploit_800bkt|soft_pool|"
        "hu_mtt_server|40|800|6000000000|bp_n2_s40_hu_mtt_exploit_800bkt|soft_pool|"
        "hu_mtt_server|20|800|6000000000|bp_n2_s20_hu_mtt_exploit_800bkt|soft_pool|"
    )

    if [[ "$INCLUDE_STATION" == "1" ]]; then
        JOBS+=(
            # --- Bonus Heavy-Fish Station Profile (`limp_station @ 0.70`) ---
            "6max_cash_limp_5w|100|600|3500000000|bp_n6_s100_cash_limp_5w_station_600bkt|limp_station|"
            "6max_cash_limp_5w|200|600|3500000000|bp_n6_s200_cash_limp_5w_station_600bkt|limp_station|"
            "6max_cash_limp_5w|100|600|3500000000|bp_n6_s100_cash_limp_5w_r0_station_600bkt|limp_station|--rake-pct 0 --rake-cap 0"
            "6max_cash_limp_5w|200|600|3500000000|bp_n6_s200_cash_limp_5w_r0_station_600bkt|limp_station|--rake-pct 0 --rake-cap 0"
            "8max_cash_limp_5w|100|300|3500000000|bp_n8_s100_cash_limp_5w_station_300bkt|limp_station|"
        )
    fi

    local total_jobs="${#JOBS[@]}"
    local -a SLOT_PIDS=()
    local -a SLOT_NAMES=()
    local -a SLOT_START=()
    local s
    for ((s = 0; s < workers; s++)); do
        SLOT_PIDS[s]=""
        SLOT_NAMES[s]=""
        SLOT_START[s]=0
    done

    local failed=0
    local completed=0
    local skipped=0

    reap_finished_slots() {
        local i pid rc dt
        for ((i = 0; i < workers; i++)); do
            pid="${SLOT_PIDS[i]}"
            if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
                set +e
                wait "$pid"
                rc=$?
                set -e
                dt=$(( $(date +%s) - SLOT_START[i] ))
                if [[ "$rc" -eq 0 ]]; then
                    completed=$((completed + 1))
                    echo "[ultra][slot ${i}] DONE  ${SLOT_NAMES[i]} (${dt}s) | progress=$((completed + skipped))/${total_jobs}"
                else
                    failed=$((failed + 1))
                    echo "[ultra][slot ${i}] FAIL  ${SLOT_NAMES[i]} (rc=${rc}, ${dt}s) — check $LOG_DIR/${SLOT_NAMES[i]}.log" >&2
                fi
                SLOT_PIDS[i]=""
                SLOT_NAMES[i]=""
            fi
        done
    }

    local FREE_SLOT=-1
    find_free_slot() {
        local i
        while true; do
            reap_finished_slots
            for ((i = 0; i < workers; i++)); do
                if [[ -z "${SLOT_PIDS[i]}" ]]; then
                    FREE_SLOT="$i"
                    return 0
                fi
            done
            sleep 3
        done
    }

    local job_spec preset stack bkt iters out_name opp_prof extra_str
    for job_spec in "${JOBS[@]}"; do
        IFS='|' read -r preset stack bkt iters out_name opp_prof extra_str <<< "$job_spec"
        if [[ -f "$DATA_DIR/${out_name}.bp" && "$FORCE" != "1" ]]; then
            skipped=$((skipped + 1))
            echo "[ultra] SKIP  ${out_name} (already exists) | progress=$((completed + skipped))/${total_jobs}"
            continue
        fi

        find_free_slot
        local slot="$FREE_SLOT"
        local numa_pfx
        numa_pfx="$(numa_prefix_for_slot "$slot" "$workers" "$numa_nodes")"
        local log_file="$LOG_DIR/${out_name}.log"

        echo "[ultra][slot ${slot}] START ${out_name} (${preset} ${stack}bb ${bkt}bkt ${iters} iters, ${opp_prof}) | numa='${numa_pfx:-none}' | log=${log_file}"
        (
            export JOB_THREADS="$job_threads"
            export JOB_WORKERS="$workers"
            export JOB_SNAPS="$ULTRA_SNAPS"
            export NUMA_PREFIX="$numa_pfx"
            local extra_arr=()
            if [[ -n "$extra_str" ]]; then
                # shellcheck disable=SC2206
                extra_arr=($extra_str)
            fi
            train_bp "$preset" "$stack" "$bkt" "$iters" "$out_name" "$opp_prof" "${extra_arr[@]}"
        ) >"$log_file" 2>&1 &
        SLOT_PIDS[slot]=$!
        SLOT_NAMES[slot]="$out_name"
        SLOT_START[slot]="$(date +%s)"
    done

    # Wait for all remaining active worker slots to finish
    while true; do
        reap_finished_slots
        local any_alive=0
        for ((s = 0; s < workers; s++)); do
            if [[ -n "${SLOT_PIDS[s]}" ]]; then
                any_alive=1
            fi
        done
        if [[ "$any_alive" -eq 0 ]]; then
            break
        fi
        sleep 3
    done

    echo ""
    echo "[ultra] Blueprint pool summary: completed=${completed}, skipped=${skipped}, failed=${failed} (total=${total_jobs})"
    if [[ "$failed" -gt 0 ]]; then
        echo "[ultra] ERROR: ${failed} target(s) failed — inspect logs in $LOG_DIR and re-run to resume!" >&2
        exit 1
    fi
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
    ultra_tvn)
        run_ultra_tvn
        ;;
    ultra_bps)
        run_ultra_blueprints
        ;;
    all_ultra)
        run_ultra_tvn
        run_ultra_blueprints
        ;;
    *)
        echo "Usage: $0 {phase0|cash_gto|cash_exploit|mtt_gto|mtt_exploit|all|ultra_tvn|ultra_bps|all_ultra} [THREADS]" >&2
        exit 2
        ;;
esac

echo ""
echo "========================================================================"
echo "[suite] PHASE '${PHASE}' COMPLETE!"
echo "[suite] Transfer finished artifacts back to your local desktop:"
echo "  scp user@server:$DATA_DIR/turn_valuenet_server_*.tvn data/solver_v2/"
echo "  scp user@server:$DATA_DIR/buckets_*_v2.bkt data/solver_v2/"
echo "  scp user@server:$DATA_DIR/bp_*.bp data/solver_v2/"
echo "  scp user@server:$DATA_DIR/bp_*_preflop.npz data/solver_v2/"
echo "========================================================================"
