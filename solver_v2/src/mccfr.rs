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
use crate::tree::{Action, ActionKind, NodeKind};
use crate::turn_net::preflop_class_strength;

/// Behavioral opponent population prior for Restricted Nash Response (`--profile exploit`) training.
///
/// When `profile != Gto` and `opp_mix > 0`, non-traversing seats sample from
/// `(1 - opp_mix) * sigma_nash + opp_mix * q_profile`, so the traversing Hero converges via exact
/// Linear DCFR to a regularized best-response that crushes capped limpers, loose callers, and
/// under-bluffing rivers while staying robust against tough regulars.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpponentProfile {
    /// Pure Nash self-play (default).
    Gto,
    /// Loose-passive soft pool (20-30% capped open/over-limps, wider cold-calls, sticky F/T, under-bluffed river).
    SoftPool,
    /// Heavy recreational / calling-station pool (stronger limping, station calls, minimal river bluffing).
    LimpStation,
}

impl OpponentProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            OpponentProfile::Gto => "gto",
            OpponentProfile::SoftPool => "soft_pool",
            OpponentProfile::LimpStation => "limp_station",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "gto" | "nash" | "none" => Ok(OpponentProfile::Gto),
            "soft_pool" | "soft" | "exploit" => Ok(OpponentProfile::SoftPool),
            "limp_station" | "station" | "fish" => Ok(OpponentProfile::LimpStation),
            _ => Err(format!(
                "unknown opp_profile '{}' (expected: gto, soft_pool, limp_station)",
                s
            )),
        }
    }
}

/// Precomputed 169-class preflop strength scores `[0, 1]` shared across threads.
pub fn preflop_strength_table() -> [f32; 169] {
    let mut t = [0.0f32; 169];
    for c in 0..169 {
        t[c] = preflop_class_strength(c);
    }
    t
}

/// Apply the soft-pool / calling-station behavioral distortion to an opponent's strategy `strat[..na]`.
/// Writes normalized probabilities into `out[..na]`.
#[inline]
pub fn distort_opponent_strat(
    profile: OpponentProfile,
    street: u8,
    to_call: i32,
    bucket: usize,
    street_buckets: usize,
    acts: &[Action],
    strat: &[f32],
    preflop_str: &[f32; 169],
    out: &mut [f32; 16],
) {
    let na = acts.len();
    for a in 0..na {
        out[a] = strat[a];
    }
    if profile == OpponentProfile::Gto || na <= 1 {
        return;
    }
    let heavy = profile == OpponentProfile::LimpStation;

    let mut fold_i: Option<usize> = None;
    let mut check_i: Option<usize> = None;
    let mut call_i: Option<usize> = None;
    for (i, a) in acts.iter().enumerate() {
        match a.kind {
            ActionKind::Fold => fold_i = Some(i),
            ActionKind::Check => check_i = Some(i),
            ActionKind::Call => call_i = Some(i),
            _ => {}
        }
    }

    if street == 0 {
        let s = preflop_str[bucket.min(168)];
        // Preflop Call with amount <= 1 BB is strictly an open-limp, over-limp, or SB complete.
        let is_limp = call_i.map_or(false, |ci| acts[ci].amount <= CHIPS_PER_BB);
        if is_limp {
            let ci = call_i.unwrap();
            // Capped speculative range (22-77, suited connectors/gappers, weak Ax/Kx/broadways; never AA-JJ/AK).
            if (0.28..=0.74).contains(&s) {
                let core = if (0.36..=0.70).contains(&s) {
                    if heavy { 0.65f32 } else { 0.45f32 }
                } else {
                    if heavy { 0.30f32 } else { 0.20f32 }
                };
                for a in 0..na {
                    out[a] *= 1.0 - core;
                }
                out[ci] += core;
            }
        } else if let Some(ci) = call_i {
            // Facing a preflop open/iso (<= 6 BB): wide dominated/speculative cold-calls & fewer 3-bets.
            if acts[ci].amount <= 6 * CHIPS_PER_BB && (0.34..=0.82).contains(&s) {
                let call_mult = if heavy { 3.0f32 } else { 2.2f32 };
                let call_floor = if s >= 0.44 {
                    if heavy { 0.32f32 } else { 0.22f32 }
                } else {
                    0.0
                };
                out[ci] = out[ci] * call_mult + call_floor;
                if let Some(fi) = fold_i {
                    out[fi] *= if heavy { 0.45 } else { 0.65 };
                }
                if s < 0.78 {
                    for (i, a) in acts.iter().enumerate() {
                        if matches!(a.kind, ActionKind::Raise | ActionKind::AllIn) {
                            out[i] *= if heavy { 0.50 } else { 0.65 };
                        }
                    }
                }
            }
        }
    } else if street == 1 || street == 2 {
        // CardAbstraction centroids are sorted ascending by equity -> norm_b in [0, 1] is strength percentile.
        let norm_b = (bucket as f32 + 0.5) / (street_buckets.max(1) as f32);
        if to_call > 0 {
            // Flop/Turn calling-station tilt on made pairs & draws (`norm_b >= 0.25`).
            if norm_b >= 0.25 {
                if let Some(fi) = fold_i {
                    out[fi] *= if heavy { 0.45 } else { 0.65 };
                }
                if let Some(ci) = call_i {
                    let boost = if heavy { 1.80 } else { 1.45 };
                    let floor = if norm_b >= 0.35 {
                        if heavy { 0.20 } else { 0.12 }
                    } else {
                        0.0
                    };
                    out[ci] = out[ci] * boost + floor;
                }
            }
        } else if norm_b < 0.22 {
            // Mildly under-bluff bottom air on Flop/Turn when checked to.
            if let Some(ki) = check_i {
                let mut shifted = 0.0f32;
                for (i, a) in acts.iter().enumerate() {
                    if matches!(a.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn) {
                        let cut = out[i] * if heavy { 0.45 } else { 0.30 };
                        out[i] -= cut;
                        shifted += cut;
                    }
                }
                out[ki] += shifted;
            }
        }
    } else {
        // River: severe under-bluffing of bottom air + sticky bluff-catching calls.
        let norm_b = (bucket as f32 + 0.5) / (street_buckets.max(1) as f32);
        if norm_b < 0.32 {
            let sink = if to_call == 0 { check_i } else { fold_i };
            if let Some(si) = sink {
                let keep = if heavy { 0.20 } else { 0.35 };
                let mut shifted = 0.0f32;
                for (i, a) in acts.iter().enumerate() {
                    if matches!(a.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn) {
                        let new_v = out[i] * keep;
                        shifted += out[i] - new_v;
                        out[i] = new_v;
                    }
                }
                out[si] += shifted;
            }
        } else if to_call > 0 && (0.38..=0.78).contains(&norm_b) {
            if let Some(fi) = fold_i {
                out[fi] *= if heavy { 0.50 } else { 0.70 };
            }
            if let Some(ci) = call_i {
                out[ci] *= if heavy { 1.65 } else { 1.35 };
            }
        }
    }

    let mut sum = 0.0f32;
    for a in 0..na {
        if out[a] < 0.0 {
            out[a] = 0.0;
        }
        sum += out[a];
    }
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for a in 0..na {
            out[a] *= inv;
        }
    } else {
        for a in 0..na {
            out[a] = strat[a];
        }
    }
}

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
    /// Optional total target iteration count (`--target-iters`). When set, `--resume` finishes
    /// cleanly at `target_total_iters` instead of adding `iterations` on top of `bp.iterations`,
    /// and preserves already-saved `snap_NNN.bp` files from the second half of `0..target_total_iters`.
    pub target_total_iters: Option<u64>,
    /// Skip writing a final checkpoint right before exporting `--out` (saves a redundant 60 GB write).
    pub skip_final_ckpt: bool,
    /// Optional opponent population profile for Restricted Nash Response (`--profile exploit`).
    pub opp_profile: OpponentProfile,
    /// Probability `[0, 1]` that a non-traversing opponent acts according to `opp_profile` instead of Nash.
    pub opp_mix: f32,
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
            target_total_iters: None,
            skip_final_ckpt: false,
            opp_profile: OpponentProfile::Gto,
            opp_mix: 0.0,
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
#[allow(clippy::too_many_arguments)]
fn traverse(
    bp: &TrainingBlueprint,
    node_id: u32,
    traverser: usize,
    prune: bool,
    prune_threshold: i32,
    opp_profile: OpponentProfile,
    opp_mix: f32,
    preflop_str: &[f32; 169],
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
            to_call,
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
                let a = if opp_profile != OpponentProfile::Gto
                    && opp_mix > 0.0
                    && rng.next_f32() < opp_mix
                {
                    let sb = match street {
                        0 => 169,
                        1 => bp.tree.config.flop_buckets,
                        2 => bp.tree.config.turn_buckets,
                        _ => bp.tree.config.river_buckets,
                    };
                    let mut dist = [0.0f32; 16];
                    distort_opponent_strat(
                        opp_profile,
                        street,
                        to_call,
                        bucket,
                        sb,
                        bp.tree.node_actions(node_id),
                        &strat,
                        preflop_str,
                        &mut dist,
                    );
                    rng.sample_probs(&dist[..na])
                } else {
                    rng.sample_probs(&strat[..na])
                };
                return traverse(
                    bp,
                    kids[a],
                    traverser,
                    prune,
                    prune_threshold,
                    opp_profile,
                    opp_mix,
                    preflop_str,
                    ctx,
                    rng,
                );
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
                let v = traverse(
                    bp,
                    kids[a],
                    traverser,
                    prune,
                    prune_threshold,
                    opp_profile,
                    opp_mix,
                    preflop_str,
                    ctx,
                    rng,
                );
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
fn accumulate_exact_preflop_avg(
    bp: &TrainingBlueprint,
    weight: f64,
    visit_off_eq_children: bool,
) {
    fn walk(
        bp: &TrainingBlueprint,
        node_id: u32,
        own_reach: &[[f64; 169]; 8],
        weight: f64,
        visit_off_eq_children: bool,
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
            // In exploit/pop-prior training, Hero may never open-limp UTG (`any_pos == false`), yet
            // downstream seats (`HJ..BB`, whose `own_reach` is still 1.0!) MUST accumulate their
            // exact iso-raising / over-limping response to soft-pool opponent limps!
            if any_pos || visit_off_eq_children {
                walk(bp, kids[a], &next_reach, weight, visit_off_eq_children);
            }
        }
    }

    let mut init = [[0.0f64; 169]; 8];
    for p in 0..bp.tree.config.num_players {
        init[p] = [1.0; 169];
    }
    walk(bp, 0, &init, weight, visit_off_eq_children);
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
    let target_iter = match params.target_total_iters {
        Some(tot) => tot.max(start_iter),
        None => start_iter + params.iterations,
    };
    let nt = params.num_threads.max(1);
    let n_players = bp.tree.config.num_players;

    let disc_int = params.discount_interval.max(1);
    let ckpt_int = params.checkpoint_interval.max(1);
    let mut next_discount = if params.target_total_iters.is_some() {
        ((start_iter / disc_int) + 1) * disc_int
    } else {
        start_iter + disc_int
    };
    let mut next_ckpt = if params.target_total_iters.is_some() {
        ((start_iter / ckpt_int) + 1) * ckpt_int
    } else {
        start_iter + ckpt_int
    };

    // Schedule snapshot iterations evenly in the second half of training.
    // When `target_total_iters` is set (resume-safe mode), anchor the schedule to `0..target_iter`
    // and reuse any already-written `snap_NNN.bp` files present in `snapshot_dir`.
    let mut snap_iters = Vec::new();
    let mut snapshots_saved = Vec::new();
    let mut snap_idx = 0usize;
    if let Some(ref sdir) = params.snapshot_dir {
        if params.snapshot_count > 0 {
            let (half, span) = if params.target_total_iters.is_some() {
                let h = target_iter / 2;
                (h, (target_iter - h).max(1))
            } else {
                let h = start_iter + params.iterations / 2;
                (h, (target_iter - h).max(1))
            };
            for k in 1..=params.snapshot_count {
                snap_iters.push(half + (span * k as u64) / (params.snapshot_count as u64));
            }
            if params.target_total_iters.is_some() && start_iter > 0 {
                while snap_idx < snap_iters.len() && snap_iters[snap_idx] <= start_iter {
                    let existing = sdir.join(format!("snap_{:03}.bp", snap_idx));
                    if existing.is_file() {
                        snapshots_saved.push(existing);
                    }
                    snap_idx += 1;
                }
            }
        }
    }
    let preflop_str = preflop_strength_table();
    let opp_profile = params.opp_profile;
    let opp_mix = params.opp_mix.clamp(0.0, 1.0);
    let visit_off_eq = opp_profile != OpponentProfile::Gto && opp_mix > 0.0;

    if verbose {
        eprintln!(
            "[solver_v2] training {}p {}bb ({}, opp={}@{:.2}) | nodes={} (pre={}, flop={}, turn={}, river={}) | \
             RAM={:.2} GB train / {:.2} GB live | threads={} | iters={}..{}",
            n_players,
            bp.tree.config.stack_bb,
            bp.tree.config.preset,
            opp_profile.as_str(),
            opp_mix,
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
        // Mix `done` into the batch seed so resumed runs never replay earlier RNG sequences!
        let bseed = params.seed
            ^ done.wrapping_mul(0x9e3779b97f4a7c15)
            ^ batch_num.wrapping_mul(0xbf58476d1ce4e5b9);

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
                                opp_profile,
                                opp_mix,
                                &preflop_str,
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
        accumulate_exact_preflop_avg(bp, 10_000.0, visit_off_eq);

        if done >= next_discount {
            bp.apply_linear_discount(nt);
            next_discount += params.discount_interval.max(1);
        }

        if let Some(ref ckpt) = params.checkpoint_path {
            if done >= next_ckpt {
                if !params.skip_final_ckpt || done < target_iter {
                    if let Err(e) = bp.save_checkpoint(ckpt) {
                        eprintln!("[solver_v2] checkpoint save warning: {}", e);
                    }
                }
                while next_ckpt <= done {
                    next_ckpt += ckpt_int;
                }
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
            let pct = if params.target_total_iters.is_some() {
                100.0 * done as f64 / target_iter.max(1) as f64
            } else {
                100.0 * (done - start_iter) as f64 / params.iterations.max(1) as f64
            };
            eprintln!(
                "  iter {:>9}/{} ({:5.1}%) | {:>7.0} deals/s | {:.1}s | root fold: AA={:.2} 72o={:.2}",
                done,
                target_iter,
                pct,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{LimpMode, SolverConfig};

    #[test]
    fn test_distort_opponent_strat_capped_limp_and_river_underbluff() {
        let pstr = preflop_strength_table();
        let acts_pf = [
            Action { kind: ActionKind::Fold, amount: 0, pot_pct: 0.0 },
            Action { kind: ActionKind::Call, amount: CHIPS_PER_BB, pot_pct: 0.0 }, // limp
            Action { kind: ActionKind::Raise, amount: (2.5 * CHIPS_PER_BB as f64) as i32, pot_pct: 0.0 },
        ];
        let base_aa = [0.0f32, 0.0, 1.0];
        let mut out = [0.0f32; 16];
        // AA (cls 0) must stay pure raise (never limp-trapped by soft_pool)
        distort_opponent_strat(OpponentProfile::SoftPool, 0, CHIPS_PER_BB, 0, 169, &acts_pf, &base_aa, &pstr, &mut out);
        assert!(out[1] < 1e-6 && (out[2] - 1.0).abs() < 1e-5, "AA should not limp: {:?}", &out[..3]);

        // 72o (cls 162, weak trash) must stay fold
        let base_72 = [1.0f32, 0.0, 0.0];
        distort_opponent_strat(OpponentProfile::SoftPool, 0, CHIPS_PER_BB, 162, 169, &acts_pf, &base_72, &pstr, &mut out);
        assert!(out[0] > 0.99, "72o should stay fold: {:?}", &out[..3]);

        // Suited connector (e.g. 76s: r=7, c=8 -> cls=7*13+8=99, mid-strength) must boost limp cleanly
        let base_sc = [0.6f32, 0.0, 0.4];
        distort_opponent_strat(OpponentProfile::SoftPool, 0, CHIPS_PER_BB, 99, 169, &acts_pf, &base_sc, &pstr, &mut out);
        assert!(out[1] >= 0.40, "76s should gain capped limp mass: {:?}", &out[..3]);
        assert!((out[0] + out[1] + out[2] - 1.0).abs() < 1e-5);

        // River air (bucket 5 / 200) must suppress river bets into checks
        let acts_rv = [
            Action { kind: ActionKind::Check, amount: 0, pot_pct: 0.0 },
            Action { kind: ActionKind::Bet, amount: 5000, pot_pct: 75.0 },
        ];
        let base_rv = [0.5f32, 0.5];
        distort_opponent_strat(OpponentProfile::SoftPool, 3, 0, 5, 200, &acts_rv, &base_rv, &pstr, &mut out);
        assert!(out[1] < 0.25 && out[0] > 0.75, "river air should under-bluff: {:?}", &out[..2]);
        assert!((out[0] + out[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_new_5w_and_mtt_presets_json_roundtrip() {
        for (name, st) in [
            ("hu_mtt_server", 40.0),
            ("6max_cash_5w_server", 100.0),
            ("6max_cash_clean_5w", 200.0),
            ("6max_cash_limp_5w", 100.0),
            ("8max_cash_5w_server", 100.0),
            ("8max_cash_deep_5w", 300.0),
            ("8max_cash_limp_5w", 200.0),
            ("8max_mtt_5w_server", 100.0),
            ("8max_mtt_limp_5w", 50.0),
            ("4max_mtt_server", 50.0),
            ("3max_mtt_server", 50.0),
        ] {
            let n = if name.starts_with("hu") {
                2
            } else if name.starts_with("3max") {
                3
            } else if name.starts_with("4max") {
                4
            } else if name.starts_with("6max") {
                6
            } else {
                8
            };
            let cfg = SolverConfig::preset(name, n, st).expect(name);
            let j = cfg.to_json();
            let rt = SolverConfig::from_json(&j).expect(name);
            assert_eq!(cfg, rt, "JSON roundtrip mismatch for preset {}", name);
            if name.contains("limp") {
                assert_eq!(cfg.limp_mode, LimpMode::All);
                assert!(cfg.max_overlimps > 0 && cfg.max_limp_iso_raises > 0);
            }
            if name.contains("_5w") {
                assert_eq!(cfg.max_postflop_players, 5);
                assert!(cfg.mw45_postflop.is_some());
            }
        }
        let mtt100 = SolverConfig::preset("8max_mtt_5w_server", 8, 100.0).unwrap();
        assert_eq!(mtt100.flop_buckets, 300);
    }

    #[test]
    fn test_resume_target_iters_and_atomic_snapshots() {
        use crate::abstraction::CardAbstraction;
        use crate::blueprint::InferenceBlueprint;

        let dir = std::env::temp_dir().join(format!("sv2_resume_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ckpt = dir.join("run.ckpt");
        let sdir = dir.join("snaps");
        let out_bp = dir.join("final.bp");

        let mut cfg = SolverConfig::preset("hu200_multi", 2, 40.0).unwrap();
        cfg.flop_buckets = 10;
        cfg.turn_buckets = 10;
        cfg.river_buckets = 10;
        let abs = CardAbstraction::fast_default(10, 10, 10);

        // Phase 1: run 0 -> 150 out of target 200 (saves checkpoint + 2nd-half snapshots at 125 & 150).
        let bp1 = TrainingBlueprint::new(cfg.clone(), abs);
        let p1 = TrainParams {
            iterations: 150,
            target_total_iters: Some(150),
            num_threads: 2,
            batch_size: 25,
            discount_interval: 50,
            prune_warmup: 1000,
            checkpoint_path: Some(ckpt.clone()),
            checkpoint_interval: 75,
            snapshot_dir: Some(sdir.clone()),
            snapshot_count: 4,
            skip_final_ckpt: false,
            ..TrainParams::default()
        };
        let r1 = train(&bp1, &p1, false);
        assert_eq!(r1.total_iterations, 150);
        bp1.save_checkpoint(&ckpt).unwrap();

        // Phase 2: resume toward total target 200 (must run ONLY 50 more deals, NOT 200 more!).
        let abs2 = CardAbstraction::fast_default(10, 10, 10);
        let bp2 = TrainingBlueprint::load_checkpoint(&ckpt, abs2).unwrap();
        let p2 = TrainParams {
            iterations: 200,
            target_total_iters: Some(200),
            num_threads: 2,
            batch_size: 25,
            discount_interval: 50,
            prune_warmup: 1000,
            checkpoint_path: Some(ckpt.clone()),
            checkpoint_interval: 100,
            snapshot_dir: Some(sdir.clone()),
            snapshot_count: 4,
            skip_final_ckpt: true,
            ..TrainParams::default()
        };
        let r2 = train(&bp2, &p2, false);
        assert_eq!(r2.total_iterations, 200, "resumed run must stop at exact target_total_iters=200");
        assert!(r2.snapshots_saved.len() >= 2, "resumed run must preserve/produce snapshots");

        InferenceBlueprint::average_snapshots_streaming(&r2.snapshots_saved, out_bp.clone()).unwrap();
        let loaded = InferenceBlueprint::load(&out_bp, CardAbstraction::fast_default(10, 10, 10)).unwrap();
        assert_eq!(loaded.iterations, 200);

        // Verify zero leftover `.tmp.*` files remain after atomic writes.
        for entry in std::fs::read_dir(&dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(!name.contains(".tmp."), "unexpected leftover temp file: {}", name);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
