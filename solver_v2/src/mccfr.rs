//! Parallel External-Sampling Linear MCCFR trainer with Pluribus negative-regret pruning,
//! periodic linear discounting, and unbiased preflop average strategy updates.

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::Instant;

use crate::blueprint::TrainingBlueprint;
use crate::cards::preflop_class_169;
use crate::config::CHIPS_PER_BB;
use crate::eval::{evaluate7, init_tables, settle_showdown};
use crate::rng::Rng;
use crate::tree::NodeKind;

#[derive(Clone, Debug)]
pub struct TrainParams {
    /// Total MCCFR deals (each deal traverses all N players).
    pub iterations: u64,
    pub num_threads: usize,
    pub seed: u64,
    /// Number of iterations per synchronized batch (discounting / logging / checkpointing).
    pub batch_size: u64,
    /// Apply Linear CFR discounting (`d / (d + 1)`) every this many iterations.
    pub discount_interval: u64,
    /// Warmup iterations before enabling 95% negative-regret pruning.
    pub prune_warmup: u64,
    /// Negative regret threshold (in chips, 1000 chips = 1 BB) below which actions are pruned 95% of the time.
    pub prune_threshold: i32,
    /// Update unbiased preflop average strategy every `strategy_interval` iterations.
    pub strategy_interval: u64,
    /// Optional checkpoint path saved every `checkpoint_interval` iterations.
    pub checkpoint_path: Option<PathBuf>,
    pub checkpoint_interval: u64,
    /// Optional snapshot prefix; if set, writes `.bp` snapshots in the second half of training.
    pub snapshot_dir: Option<PathBuf>,
    pub snapshot_count: usize,
}

impl Default for TrainParams {
    fn default() -> Self {
        Self {
            iterations: 500_000,
            num_threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8),
            seed: 20261203,
            batch_size: 25_000,
            discount_interval: 50_000,
            prune_warmup: 50_000,
            prune_threshold: -300_000, // -300 BB (Pluribus-style negative-regret pruning on streets 0..=2)
            strategy_interval: 20,
            checkpoint_path: None,
            checkpoint_interval: 250_000,
            snapshot_dir: None,
            snapshot_count: 0,
        }
    }
}

struct DealContext {
    num_players: usize,
    holes: [[u8; 2]; 8],
    board: [u8; 5],
    /// Lazily computed bucket IDs (`u16::MAX` = uncomputed).
    buckets: [[u16; 4]; 8],
    /// Lazily computed 7-card river scores (`0` = uncomputed).
    ranks: [u32; 8],
}

impl DealContext {
    #[inline]
    fn deal(num_players: usize, rng: &mut Rng) -> Self {
        let mut cards = [0u8; 21];
        let total = 2 * num_players + 5;
        rng.deal_cards(&mut cards[..total]);
        let mut holes = [[0u8; 2]; 8];
        let mut buckets = [[u16::MAX; 4]; 8];
        for p in 0..num_players {
            holes[p] = [cards[2 * p], cards[2 * p + 1]];
            buckets[p][0] = preflop_class_169(holes[p][0], holes[p][1]) as u16;
        }
        let b_off = 2 * num_players;
        let board = [
            cards[b_off],
            cards[b_off + 1],
            cards[b_off + 2],
            cards[b_off + 3],
            cards[b_off + 4],
        ];
        Self {
            num_players,
            holes,
            board,
            buckets,
            ranks: [0u32; 8],
        }
    }

    #[inline]
    fn bucket(&mut self, bp: &TrainingBlueprint, player: usize, street: usize) -> usize {
        let b = self.buckets[player][street];
        if b != u16::MAX {
            return b as usize;
        }
        let blen = if street == 0 { 0 } else { street + 2 };
        let computed = bp.abstraction.bucket(street, self.holes[player], &self.board[..blen]);
        self.buckets[player][street] = computed;
        computed as usize
    }

    #[inline]
    fn ensure_ranks(&mut self, active_mask: u8) {
        for p in 0..self.num_players {
            if (active_mask >> p) & 1 != 0 && self.ranks[p] == 0 {
                let h = self.holes[p];
                let b = self.board;
                self.ranks[p] = evaluate7([h[0], h[1], b[0], b[1], b[2], b[3], b[4]]).max(1);
            }
        }
    }
}

/// External-sampling MCCFR traversal for `traverser`, returning chip payoff for `traverser`.
fn traverse(
    bp: &TrainingBlueprint,
    node_id: u32,
    traverser: usize,
    prune: bool,
    prune_threshold: i32,
    ctx: &mut DealContext,
    rng: &mut Rng,
) -> f64 {
    match bp.tree.nodes[node_id as usize] {
        NodeKind::TerminalFold {
            winner,
            investments,
            saw_flop,
        } => {
            let mut pot = 0.0f64;
            for p in 0..ctx.num_players {
                pot += investments[p] as f64;
            }
            let rake = if saw_flop && bp.tree.config.rake_pct > 0.0 {
                (pot * bp.tree.config.rake_pct)
                    .min(bp.tree.config.rake_cap_bb * CHIPS_PER_BB as f64)
            } else {
                0.0
            };
            let inv = investments[traverser] as f64;
            if winner as usize == traverser {
                pot - rake - inv
            } else {
                -inv
            }
        }
        NodeKind::TerminalShowdown {
            active_mask,
            investments,
            saw_flop,
        } => {
            ctx.ensure_ranks(active_mask);
            let mut inv_f = [0.0f64; 8];
            for p in 0..ctx.num_players {
                inv_f[p] = investments[p] as f64;
            }
            let net = settle_showdown(
                ctx.num_players,
                &inv_f,
                0.0,
                active_mask,
                &ctx.ranks,
                bp.tree.config.rake_pct,
                bp.tree.config.rake_cap_bb * CHIPS_PER_BB as f64,
                saw_flop,
            );
            net[traverser]
        }
        NodeKind::Decision {
            player,
            street,
            num_actions,
            data_offset,
            ..
        } => {
            let p = player as usize;
            let na = num_actions as usize;
            let bucket = ctx.bucket(bp, p, street as usize);
            let offset = data_offset as usize + bucket * na;
            let kids = bp.tree.node_children(node_id);

            let mut strat = [0.0f32; 16];
            bp.regret_matching(offset, na, &mut strat);

            if p != traverser {
                let a = rng.sample_probs(&strat[..na]);
                return traverse(bp, kids[a], traverser, prune, prune_threshold, ctx, rng);
            }

            let mut vals = [0.0f64; 16];
            let mut explored = [false; 16];
            let mut node_ev = 0.0f64;

            // Pluribus negative-regret pruning on streets 0..=2 (never prune river or the best action).
            let mut best_a = 0usize;
            let mut best_r = i32::MIN;
            let mut regs = [0i32; 16];
            for a in 0..na {
                let r = bp.regrets[offset + a].load(Ordering::Relaxed);
                regs[a] = r;
                if r > best_r {
                    best_r = r;
                    best_a = a;
                }
            }

            for a in 0..na {
                if prune && street < 3 && a != best_a && regs[a] < prune_threshold {
                    continue;
                }
                explored[a] = true;
                let v = traverse(bp, kids[a], traverser, prune, prune_threshold, ctx, rng);
                vals[a] = v;
                node_ev += (strat[a] as f64) * v;
            }

            bp.update_infoset_regrets(offset, na, &vals, &explored, node_ev);
            node_ev
        }
    }
}

/// Exact deterministic preflop average-strategy accumulation across all 169 hand classes.
///
/// Since preflop depends only on each player's 169 starting hand class (independent of board cards),
/// walking the preflop tree once per synchronized batch carrying exact `own_reach[p][169]`
/// accumulates exact Linear-CFR weighted $\pi_p^{\sigma^t}(I) \sigma^t(I, a)$ with zero Monte Carlo
/// variance and negligible (<0.1%) overhead.
fn accumulate_exact_preflop_avg(bp: &TrainingBlueprint, weight: f64) {
    fn walk(
        bp: &TrainingBlueprint,
        node_id: u32,
        own_reach: &[[f64; 169]; 8],
        weight: f64,
    ) {
        let NodeKind::Decision {
            player,
            street,
            num_actions,
            data_offset,
            preflop_avg_offset,
            ..
        } = bp.tree.nodes[node_id as usize]
        else {
            return;
        };
        if street != 0 {
            return;
        }
        let p = player as usize;
        let na = num_actions as usize;
        let kids = bp.tree.node_children(node_id);

        let mut strats = [[0.0f32; 16]; 169];
        for h in 0..169 {
            let offset = data_offset as usize + h * na;
            bp.regret_matching(offset, na, &mut strats[h]);
            if preflop_avg_offset != u64::MAX {
                let r = own_reach[p][h];
                if r > 1e-12 {
                    let avg_off = preflop_avg_offset as usize + h * na;
                    for a in 0..na {
                        let inc = (weight * r * (strats[h][a] as f64)).round() as i64;
                        if inc > 0 {
                            bp.preflop_avg[avg_off + a].fetch_add(inc, Ordering::Relaxed);
                        }
                    }
                }
            }
        }

        for a in 0..na {
            let mut next_reach = *own_reach;
            let mut any_pos = false;
            for h in 0..169 {
                let nr = own_reach[p][h] * (strats[h][a] as f64);
                next_reach[p][h] = nr;
                if nr > 1e-12 {
                    any_pos = true;
                }
            }
            // Still traverse even on low-reach lines early so every preflop node stays well-defined
            // when later iterations visit it; skip only strictly zero branches if deep.
            if any_pos {
                walk(bp, kids[a], &next_reach, weight);
            }
        }
    }

    let mut init = [[0.0f64; 169]; 8];
    for p in 0..bp.tree.config.num_players {
        init[p] = [1.0; 169];
    }
    walk(bp, 0, &init, weight);
}

pub struct TrainReport {
    pub total_iterations: u64,
    pub elapsed_secs: f64,
    pub iters_per_sec: f64,
    pub snapshots_saved: Vec<PathBuf>,
}

/// Run parallel Linear External-Sampling MCCFR training on `bp`.
pub fn train(bp: &TrainingBlueprint, params: &TrainParams, verbose: bool) -> TrainReport {
    init_tables();
    let t0 = Instant::now();
    let start_iter = bp.iterations.load(Ordering::Relaxed);
    let target_iter = start_iter + params.iterations;
    let nt = params.num_threads.max(1);
    let n_players = bp.tree.config.num_players;

    let mut next_discount = start_iter + params.discount_interval.max(1);
    let mut next_ckpt = start_iter + params.checkpoint_interval.max(1);

    // Schedule snapshot iterations evenly in the second half of training.
    let mut snap_iters = Vec::new();
    if params.snapshot_dir.is_some() && params.snapshot_count > 0 {
        let half = start_iter + params.iterations / 2;
        let span = (target_iter - half).max(1);
        for k in 1..=params.snapshot_count {
            snap_iters.push(half + (span * k as u64) / (params.snapshot_count as u64));
        }
    }
    let mut snap_idx = 0usize;
    let mut snapshots_saved = Vec::new();

    if verbose {
        eprintln!(
            "[solver_v2] training {}p {}bb ({}) | nodes={} (pre={}, flop={}, turn={}, river={}) | \
             RAM={:.2} GB train / {:.2} GB live | threads={} | iters={}..{}",
            n_players,
            bp.tree.config.stack_bb,
            bp.tree.config.preset,
            bp.tree.stats.total_nodes,
            bp.tree.stats.decision_nodes[0],
            bp.tree.stats.decision_nodes[1],
            bp.tree.stats.decision_nodes[2],
            bp.tree.stats.decision_nodes[3],
            bp.tree.stats.training_ram_bytes as f64 / 1e9,
            bp.tree.stats.inference_ram_bytes as f64 / 1e9,
            nt,
            start_iter,
            target_iter
        );
    }

    let mut done = start_iter;
    let mut batch_num = 0u64;
    while done < target_iter {
        let rem = target_iter - done;
        let this_batch = rem.min(params.batch_size.max(1));
        let per_thread = (this_batch + nt as u64 - 1) / nt as u64;
        let batch_base = done;
        let bseed = params.seed ^ (batch_num.wrapping_mul(0x9e3779b97f4a7c15));

        std::thread::scope(|s| {
            for tid in 0..nt {
                let count = per_thread.min(this_batch.saturating_sub(tid as u64 * per_thread));
                if count == 0 {
                    continue;
                }
                let t_start = batch_base + tid as u64 * per_thread;
                let seed = bseed ^ ((tid as u64 + 1).wrapping_mul(0xbf58476d1ce4e5b9));
                s.spawn(move || {
                    let mut rng = Rng::seed_from_u64(seed);
                    for k in 0..count {
                        let iter_no = t_start + k + 1;
                        let mut ctx = DealContext::deal(n_players, &mut rng);
                        let do_prune = iter_no > params.prune_warmup && rng.next_f32() < 0.95;

                        for traverser in 0..n_players {
                            traverse(
                                bp,
                                0,
                                traverser,
                                do_prune,
                                params.prune_threshold,
                                &mut ctx,
                                &mut rng,
                            );
                        }
                    }
                });
            }
        });

        done += this_batch;
        batch_num += 1;
        bp.iterations.store(done, Ordering::Relaxed);

        // Accumulate exact preflop average strategy weighted by batch size (linearly discounted below).
        accumulate_exact_preflop_avg(bp, 10_000.0);

        if done >= next_discount {
            bp.apply_linear_discount(nt);
            next_discount += params.discount_interval.max(1);
        }

        if let Some(ref ckpt) = params.checkpoint_path {
            if done >= next_ckpt {
                if let Err(e) = bp.save_checkpoint(ckpt) {
                    eprintln!("[solver_v2] checkpoint save warning: {}", e);
                }
                next_ckpt += params.checkpoint_interval.max(1);
            }
        }

        if let Some(ref sdir) = params.snapshot_dir {
            while snap_idx < snap_iters.len() && done >= snap_iters[snap_idx] {
                let _ = std::fs::create_dir_all(sdir);
                let spath = sdir.join(format!("snap_{:03}.bp", snap_idx));
                if bp.save_inference_streaming(&spath).is_ok() {
                    snapshots_saved.push(spath);
                }
                snap_idx += 1;
            }
        }

        if verbose {
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            let ips = (done - start_iter) as f64 / dt;
            // Print quick sanity check: UTG/BTN open freq for AA vs 72o at root node 0.
            let mut aa = [0.0f32; 16];
            let mut t72 = [0.0f32; 16];
            let NodeKind::Decision { num_actions, data_offset, .. } = bp.tree.nodes[0] else {
                continue;
            };
            let na = num_actions as usize;
            bp.regret_matching(data_offset as usize + 0 * na, na, &mut aa); // AA = 0
            bp.regret_matching(data_offset as usize + 162 * na, na, &mut t72); // 72o
            eprintln!(
                "  iter {:>9}/{} ({:5.1}%) | {:>7.0} deals/s | {:.1}s | root fold: AA={:.2} 72o={:.2}",
                done,
                target_iter,
                100.0 * (done - start_iter) as f64 / params.iterations.max(1) as f64,
                ips,
                dt,
                aa[0],
                t72[0]
            );
        }
    }

    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
    TrainReport {
        total_iterations: done,
        elapsed_secs: elapsed,
        iters_per_sec: (done - start_iter) as f64 / elapsed,
        snapshots_saved,
    }
}
