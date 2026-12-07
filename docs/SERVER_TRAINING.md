# Cloud Server "Max" Blueprint Training Guide (`solver_v2`)

Every **Server-Max** preset in `solver_v2` is engineered around a single strict production invariant:

> **Train on a high-RAM, high-core cloud box (`64–128` cores, `128–256 GB` RAM), while keeping the `u8`-quantized inference artifact (`.bp`) strictly `<= 16 GB` so it loads and runs live in `< 5s` on a local `32 GB RAM` desktop.**

Because `TrainingBlueprint` holds `i32` regrets (`4 bytes/entry`) while `InferenceBlueprint` streams `u8` quantized strategies (`1 byte/entry`, merged across 8 second-half snapshots using `< 4 MB` streaming RAM), a `~50–56 GB` server training run compresses cleanly to a **`13–16 GB`** local inference file.

---

## Verified Preset Matrix (Exact `solver_v2 estimate` Numbers)

| Preset | Seats / Stack | Postflop Depth & Menus | `SV2BKT02` Buckets | Total Nodes | Flop Entries (HU / 3w / 4w) | Train RAM | Live `.bp` RAM (Local 32 GB OK?) |
|---|---|---|---:|---:|---:|---:|---:|
| `6max_cash_local_max` *(local desktop)* | 6-max / 100bb (5%/3bb rake) | High visit-density: 20 3-way SRPs + 144 HU pots; `[33,75]` F/T, `[33,75,125]` R | 300 / 300 / 300 | 1,276,656 | 144 / 20 / 0 | **1.61 GB** | **0.46 GB** (Yes — local max) |
| **`6max_cash_server_max`** *(flagship 6-max)* | 6-max / 100bb (5%/3bb rake) | **Cold-call 3-bets + TRUE 4-way postflop**; 3-size `[33,75,125]` + `max_raises=3` on HU & MW | **800 / 800 / 800** | 15,416,074 | 1,270 / 1,330 / **15** | **50.13 GB** | **13.20 GB** (Yes — 18.8 GB free) |
| **`8max_cash_server_max`** *(flagship 8-max)* | 8-max / 100bb (5%/3bb rake) | **All 8 seats + cold-call 3-bets**; 3-size `[33,75,125]` + `max_raises=3` on HU & MW | **400 / 400 / 400** | 33,608,241 | 11,272 / 16,919 / 0 | **56.29 GB** | **15.98 GB** (Yes — 16.0 GB free) |
| **`hu200_server_max`** *(flagship HU 200bb)* | HU / 200bb (0 rake) | 4 opens `[2, 2.25, 2.75, 3]`, 3 OOP 3-bets `[3.5, 4.5, 5.5]`, **non-allin 5-bet**, 4-size `[33,66,100,150]` T/R + 3 raises | **1,000 / 1,000 / 1,000** | 250,345 | 41 / 0 / 0 | **1.01 GB** | **0.26 GB** (Yes — tiny!) |

> **Optional Ultra-Max Override:** If you rent a `128+ GB` RAM server and want `1,000` buckets on `6max_cash_server_max` (instead of `800`), pass `--buckets 1000`: Train RAM rises to `~62.6 GB` and live `.bp` stays `~16.4 GB` (still fits on a 32 GB desktop!).

---

## Recommended Cloud Hardware & Cost Estimates

`solver_v2` is **pure CPU** (lock-free parallel External-Sampling DCFR with `AtomicI32` regrets + lock-free `AtomicU64` bucket caches). You do **not** need a GPU server for blueprint training — rent a high-core AMD EPYC / Intel Xeon CPU node with fast DDR5 memory bandwidth:

| Recommended Machine | Specs | Throughput (`6max_cash_server_max`) | Target Deals | Est. Wall Time | Est. Spot / On-Demand Cost |
|---|---|---:|---:|---:|---:|
| **Best Value (Hetzner / Vultr / AWS `c7a.16xlarge`)** | 64 vCPU EPYC, 128 GB RAM, 200 GB NVMe | ~2.0M – 2.8M deals/s | 3.0B deals (`18B` traversals) | ~18 – 25 min *(hu200)* / **~5 – 9 hrs** *(6max_max)* | **~\$8 – \$22** |
| **Fastest (AWS `c7a.32xlarge` / GCP `c3d-highcpu-180` / bare-metal EPYC 9654)** | 128 vCPU EPYC, 256 GB RAM, 400 GB NVMe | ~4.0M – 5.5M deals/s | 3.0B – 5.0B deals | **~3 – 6 hrs** | **~\$15 – \$35** |

Disk space needed on the server:
- `6max_cash_server_max`: `50 GB` checkpoint + `13.2 GB` final `.bp` + `8 × 13.2 GB` temporary snapshots (`~170 GB` peak, auto-deleted after streaming merge!) → provision **>= 250 GB NVMe SSD**.
- `8max_cash_server_max`: `56 GB` checkpoint + `16.0 GB` final `.bp` + `8 × 16.0 GB` temp snapshots (`~200 GB` peak) → provision **>= 300 GB NVMe SSD**.

---

## Turnkey Launch Instructions

1. **Install Rust & clone/copy `solver_v2` + `scripts/train_server_max.sh` onto the Linux box:**
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
   source "$HOME/.cargo/env"
   chmod +x scripts/train_server_max.sh
   ```

2. **Run inside `tmux` or `screen` (automatically builds with `-C target-cpu=native`, checks RAM, builds `SV2BKT02` buckets, trains with DCFR + periodic checkpoints + 8 averaged snapshots, and verifies SHA-256):**
   ```bash
   # Flagship 6-max Cash (3B DCFR deals, 800 v2 buckets, 4-way postflop):
   tmux new -s train './scripts/train_server_max.sh 6max_max'

   # Flagship 200bb HU Cash (5B DCFR deals, 1,000 v2 buckets, 5-bet tree):
   ./scripts/train_server_max.sh hu200_max

   # Flagship 8-max Cash (3B DCFR deals, 400 v2 buckets, all 8 seats):
   ./scripts/train_server_max.sh 8max_max

   # Or train all three sequentially:
   ./scripts/train_server_max.sh all
   ```
   > **Crash / Preemption Safety:** If a spot instance is interrupted, simply re-run the exact same command. `train_server_max.sh` detects `data/solver_v2/bp_*_server_max_*.ckpt` and resumes seamlessly with `--resume`.

3. **Transfer the finished `.bp` and `.bkt` back to your local 32 GB Windows desktop:**
   ```bash
   scp user@server:~/Poker/data/solver_v2/buckets_*_v2.bkt data/solver_v2/
   scp user@server:~/Poker/data/solver_v2/bp_*_server_max_*.bp data/solver_v2/
   ```

4. **Drop-In Local Desktop Integration (Zero Code Changes!):**
   - `preflop_hud/solver_v2.py` (`find_best_blueprint`) and `benchmarks/offline_arena.py` (`MultiwayLiveAgent`) automatically prioritize `bp_n6_s100_cash_server_max_800bkt.bp` + `buckets_800_v2.bkt` over `local_max` when present in `data/solver_v2/`.
   - `benchmarks/hu_bot.py` can load `bp_n2_s200_hu200_server_max_1000bkt.bp` + `buckets_1000_v2.bkt` via `--bp` / `--buckets`.
   - Re-run the frozen 150-spot suite (`python -m benchmarks.spot_suite --grade data/benchmarks/m1_frozen_150_spots.json`) and 6-max raked arena (`python -m benchmarks.offline_arena --mode 6max ...`) immediately after copying to verify the upgrade!

---

## Milestone 5 — Server-Max Neural Turn Value Network (`TurnValueNet`, `SV2TVN02`)

In Milestone 5, HU Flop solving runs via pure-CPU 1-street unabstracted DCFR+ (`solver_v2/src/flop_dl.rs`) backed by a self-contained **Neural Turn Value Network (`SV2TVN02`)** using dynamic `(live_eq_cd_bin × 4-class river-potential)` bucketing and an exact analytical Zero-Sum / Rake conservation layer.

Because both `gen-turn-data` (broad synthetic warmup) and `gen-rebel-turn-data` (true ReBeL Flop-equilibrium Turn leaf generation via 1-thread `flop_dl` + exact `exact_hu` Turn solves) run embarrassingly in parallel with zero lock contention, throughput scales **linearly** with CPU core count:

| Tier | Script / Mode | Exact Turn PBSs (Synth + ReBeL) | Dynamic Buckets (`eq_bins × 4`) | Backbone (`H / L`) | `.tvn` File Size | Est. Time (`64` / `128` vCPU EPYC) | Est. Cloud Cost |
|---|---|---:|---:|---|---:|---:|---:|
| **Local Max** *(desktop)* | `gen-turn-data` + `gen-rebel-turn-data` + `train-turn-net` | `8,200` (`3.2k` + `5k` ReBeL) | `128` (`32 × 4`) | `256 / 2` (`0.53M` params) | **2.1 MB** | *~78 min local 8-core* | **\$0** |
| **Server Standard** | `./scripts/train_turn_valuenet_server.sh standard` | `120,000` (`40k` + `80k` ReBeL) | `128` (`32 × 4`) | `512 / 4` (`2.6M` params) | **~10.5 MB** | ~2.5 hrs / **~1.3 hrs** | **~\$4 – \$6** |
| **Server Max** *(flagship)* | `./scripts/train_turn_valuenet_server.sh max` | `240,000` (`60k` + `180k` ReBeL) | `192` (`48 × 4`) | `768 / 4` (`5.9M` params) | **~23.5 MB** | ~5.0 hrs / **~2.5 hrs** | **~\$7 – \$13** |

### Launch & Drop-In Usage
```bash
chmod +x scripts/train_turn_valuenet_server.sh
tmux new -s tvn './scripts/train_turn_valuenet_server.sh max'

# When finished, copy the single ~23 MB file back to your local desktop:
scp user@server:~/Poker/data/solver_v2/turn_valuenet_server_max.tvn data/solver_v2/
```
`preflop_hud/solver_v2.py::find_best_turn_net()` automatically prioritizes `turn_valuenet_server_max.tvn` over `turn_valuenet_local_v1.tvn` with zero code changes, while keeping live HU Flop inference well inside the 5s SLA (L3-resident on the Ryzen 7800X3D's 96 MB L3 cache).
