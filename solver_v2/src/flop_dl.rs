//! Exact 1-Street Unabstracted HU Flop DCFR+ Solver backed by `TurnValueNet` (`SV2TVN01`).
//!
//! Replaces 8–20s full 3-street GPU Flop solves with sub-2.5s pure-CPU depth-limited search:
//!   - Full unabstracted Flop betting tree (all live hole-card combos, configurable polarized
//!     bet/raise menus, `allow_oop_donk`, off-tree bet injection, exact cash rake, node-level SPR
//!     gating).
//!   - Precomputes all `C(49, 2) = 1,176` exact `(turn, river)` `RiverTable`s ONCE per Flop
//!     (`~10-20 ms` on 8 cores, ~20 MB — 100% L3-resident) so every Turn Chance leaf has exact
//!     48-river card-removal checkdown equity `eq_cd(p, i)` and exact Flop all-in showdown EVs.
//!   - Exact lossless Flop suit-isomorphism deduplication of the 49 Turn cards (automatically
//!     verifies that both ranges are invariant under each board-isomorphic suit swap; 49 -> 36
//!     unique Turns on two-tone/paired flops and 49 -> 23 on monotone flops with ZERO error).
//!   - Persistent zero-allocation worker pool runs L1/L2-cache-optimal 48-river checkdown sweeps
//!     and batched AVX2+FMA `TurnValueNet` inference across all Turn Chance leaves simultaneously.
//!   - Supports solved-tree caching (`SearchCache`) and Reach-Safe / Maxmargin subgame re-solving
//!     on off-tree or low-reach Flop opponent actions.

use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::cards::{card_rank, card_suit, combo_cards, combo_index, format_combo, make_card, NUM_COMBOS};
use crate::config::{StreetMenu, CHIPS_PER_BB};
use crate::cuda_gpu::{cuda_available, GpuFlopCheckdown};
use crate::eval::{evaluate7, init_tables};
use crate::exact_hu::{eval_fold_side, valid_opp_denom};
use crate::search::{soft_carry_update, ObservedAction, SearchRequest, SearchResult};
use crate::tree::{Action, ActionKind};
use crate::turn_net::{
    board4_texture_scalars, extract_turn_features, live_turn_bucket, turn_hand_class_4,
    TurnNetWorkspace, TurnValueNet,
};

const TARGET_FLOP_EXPLOIT_PCT: f64 = 0.15;

/// Cache-friendly inline entry for a `(turn, river)` rank-sorted table (12 bytes; eliminates
/// random `cards[oi]` / `same_opp[mi]` lookups inside the hot 48-river checkdown sweep).
#[derive(Clone, Copy)]
struct PairEntry {
    score: u32,
    idx: u16,
    same: u16,
    c1: u8,
    c2: u8,
}

#[derive(Clone)]
struct PairTable {
    order: [Vec<PairEntry>; 2],
}

impl PairTable {
    fn build(
        board5: [u8; 5],
        c_turn: u8,
        c_river: u8,
        cards: &[Vec<(u8, u8)>; 2],
        same_opp: &[Vec<u16>; 2],
    ) -> Self {
        let mut order: [Vec<PairEntry>; 2] = [Vec::new(), Vec::new()];
        for p in 0..2 {
            let mut v = Vec::with_capacity(cards[p].len());
            let same = &same_opp[p];
            for (i, &(c1, c2)) in cards[p].iter().enumerate() {
                if c1 == c_turn || c2 == c_turn || c1 == c_river || c2 == c_river {
                    continue;
                }
                let score = evaluate7([c1, c2, board5[0], board5[1], board5[2], board5[3], board5[4]]);
                v.push(PairEntry {
                    score,
                    idx: i as u16,
                    same: same[i],
                    c1,
                    c2,
                });
            }
            v.sort_unstable_by_key(|e| e.score);
            order[p] = v;
        }
        Self { order }
    }
}

/// Single-pass two-pointer merged O(N) exact showdown equity accumulator for BOTH OOP and IP
/// simultaneously (`win = 1.0, tie = 0.5, lose = 0.0`).
#[inline]
fn eval_pair_equity_both(
    tbl: &PairTable,
    r0: &[f32],
    r1: &[f32],
    acc0: &mut [f64],
    acc1: &mut [f64],
) {
    let o0 = &tbl.order[0];
    let o1 = &tbl.order[1];
    let n0 = o0.len();
    let n1 = o1.len();
    if n0 == 0 || n1 == 0 {
        return;
    }

    let mut win0_sum = 0.0f64;
    let mut win1_sum = 0.0f64;
    let mut win0_card = [0.0f64; 52];
    let mut win1_card = [0.0f64; 52];
    let mut tie0_card = [0.0f64; 52];
    let mut tie1_card = [0.0f64; 52];

    let mut i0 = 0usize;
    let mut i1 = 0usize;

    while i0 < n0 || i1 < n1 {
        let s0 = if i0 < n0 { o0[i0].score } else { u32::MAX };
        let s1 = if i1 < n1 { o1[i1].score } else { u32::MAX };
        let rk = s0.min(s1);

        let mut e0 = i0;
        while e0 < n0 && o0[e0].score == rk {
            e0 += 1;
        }
        let mut e1 = i1;
        while e1 < n1 && o1[e1].score == rk {
            e1 += 1;
        }

        if e1 == i1 {
            // Fast path: strictly OOP combos at rank `rk` (no ties with IP!).
            for e in &o0[i0..e0] {
                let c1 = e.c1 as usize;
                let c2 = e.c2 as usize;
                let mi = e.idx as usize;
                acc0[mi] += win1_sum - win1_card[c1] - win1_card[c2];
                let r = r0[mi] as f64;
                if r != 0.0 {
                    win0_sum += r;
                    win0_card[c1] += r;
                    win0_card[c2] += r;
                }
            }
        } else if e0 == i0 {
            // Fast path: strictly IP combos at rank `rk` (no ties with OOP!).
            for e in &o1[i1..e1] {
                let c1 = e.c1 as usize;
                let c2 = e.c2 as usize;
                let mi = e.idx as usize;
                acc1[mi] += win0_sum - win0_card[c1] - win0_card[c2];
                let r = r1[mi] as f64;
                if r != 0.0 {
                    win1_sum += r;
                    win1_card[c1] += r;
                    win1_card[c2] += r;
                }
            }
        } else {
            // Tie group: both OOP and IP have combos at rank `rk`.
            let mut tie0_sum = 0.0f64;
            for e in &o0[i0..e0] {
                let r = r0[e.idx as usize] as f64;
                if r != 0.0 {
                    tie0_sum += r;
                    tie0_card[e.c1 as usize] += r;
                    tie0_card[e.c2 as usize] += r;
                }
            }
            let mut tie1_sum = 0.0f64;
            for e in &o1[i1..e1] {
                let r = r1[e.idx as usize] as f64;
                if r != 0.0 {
                    tie1_sum += r;
                    tie1_card[e.c1 as usize] += r;
                    tie1_card[e.c2 as usize] += r;
                }
            }

            for e in &o0[i0..e0] {
                let c1 = e.c1 as usize;
                let c2 = e.c2 as usize;
                let same_r = if e.same != u16::MAX { r1[e.same as usize] as f64 } else { 0.0 };
                let beaten = win1_sum - win1_card[c1] - win1_card[c2];
                let tied = tie1_sum - tie1_card[c1] - tie1_card[c2] + same_r;
                acc0[e.idx as usize] += beaten + 0.5 * tied;
            }
            for e in &o1[i1..e1] {
                let c1 = e.c1 as usize;
                let c2 = e.c2 as usize;
                let same_r = if e.same != u16::MAX { r0[e.same as usize] as f64 } else { 0.0 };
                let beaten = win0_sum - win0_card[c1] - win0_card[c2];
                let tied = tie0_sum - tie0_card[c1] - tie0_card[c2] + same_r;
                acc1[e.idx as usize] += beaten + 0.5 * tied;
            }

            for e in &o0[i0..e0] {
                let r = r0[e.idx as usize] as f64;
                if r != 0.0 {
                    let c1 = e.c1 as usize;
                    let c2 = e.c2 as usize;
                    win0_sum += r;
                    win0_card[c1] += r;
                    win0_card[c2] += r;
                    tie0_card[c1] = 0.0;
                    tie0_card[c2] = 0.0;
                }
            }
            for e in &o1[i1..e1] {
                let r = r1[e.idx as usize] as f64;
                if r != 0.0 {
                    let c1 = e.c1 as usize;
                    let c2 = e.c2 as usize;
                    win1_sum += r;
                    win1_card[c1] += r;
                    win1_card[c2] += r;
                    tie1_card[c1] = 0.0;
                    tie1_card[c2] = 0.0;
                }
            }
        }

        i0 = e0;
        i1 = e1;
    }
}

#[derive(Clone, Debug)]
enum FlopNode {
    Decision {
        player: u8,
        num_actions: u8,
        edges_offset: u32,
        slot_offset: usize,
        pot: i32,
    },
    TerminalFold {
        winner: u8,
        inv: [i32; 2],
    },
    TerminalShowdown {
        sd_idx: usize,
        inv: [i32; 2],
    },
    /// End of Flop betting with remaining stack behind (`inv[0] == inv[1]`, `eff_rem > 0`).
    TurnLeaf {
        leaf_idx: usize,
        inv: [i32; 2],
        pot: i32,
        eff_rem: i32,
    },
}

#[derive(Clone)]
pub(crate) struct FlopBuildState {
    inv: [i32; 2],
    street_bet: [i32; 2],
    high_bet: i32,
    last_raise_inc: i32,
    num_raises: u8,
    acted_mask: u8,
    to_act: u8,
}

#[derive(Clone)]
struct TurnLeafMeta {
    inv: [i32; 2],
    pot: i32,
    eff_rem: i32,
    /// True when Flop betting included a raise/check-raise/3-bet (`num_raises >= 2`).
    was_raised: bool,
}

/// One canonical Turn card (plus exact combo permutations for any suit-isomorphic twin Turn cards).
struct TurnGroup {
    turn_card: u8,
    /// Indices into `FlopDlGame::pair_tables` for the 48 remaining river cards.
    river_table_indices: [u16; 48],
    /// Precomputed 4-class Turn river-potential & blocker class for every combo of OOP (`0`) and IP (`1`).
    hand_class: [Vec<u8>; 2],
    /// Precomputed 8 board-texture scalars for `[b3[0], b3[1], b3[2], turn_card]`.
    board_tex: [f32; 8],
    /// Suit-isomorphic twin combo-index permutations `(perm_oop, perm_ip)` (empty when multiplicity == 1).
    /// Adding `cfv[perm[i]]` for each twin produces exact bitwise equivalence to evaluating all 49 Turns.
    twin_perms: Vec<[Vec<u16>; 2]>,
}

/// Reusable per-thread scratch memory for zero-allocation Flop DCFR+ Turn-leaf evaluation.
struct FlopWorkerScratch {
    ws: TurnNetWorkspace,
    x_batch: Vec<f32>,
    pred_batch: Vec<f32>,
    rake_batch: Vec<f32>,
    r0_t: Vec<Vec<f32>>,
    r1_t: Vec<Vec<f32>>,
    den0: Vec<Vec<f64>>,
    den1: Vec<Vec<f64>>,
    acc0: Vec<Vec<f64>>,
    acc1: Vec<Vec<f64>>,
    eq0: Vec<Vec<f64>>,
    eq1: Vec<Vec<f64>>,
    bkt0: Vec<Vec<u16>>,
    bkt1: Vec<Vec<u16>>,
    cfv0_tmp: Vec<f64>,
    cfv1_tmp: Vec<f64>,
    leaf_cfv0: Vec<Vec<f64>>,
    leaf_cfv1: Vec<Vec<f64>>,
    // GPU mega-batch Stage 2 -> Stage 4 per-worker cached buffers (zero per-iter realloc).
    gpu_den0: Vec<f64>,
    gpu_den1: Vec<f64>,
    gpu_eq0: Vec<f64>,
    gpu_eq1: Vec<f64>,
    gpu_bkt0: Vec<u16>,
    gpu_bkt1: Vec<u16>,
    gpu_x: Vec<f32>,
    gpu_rows: Vec<(usize, usize, usize)>,
    gpu_row_offset: usize,
}

impl FlopWorkerScratch {
    fn new(n_leaves: usize, n0: usize, n1: usize, num_buckets: usize, feat_dim: usize) -> Self {
        let nl = n_leaves.max(1);
        Self {
            ws: TurnNetWorkspace::new(),
            x_batch: vec![0.0; nl * feat_dim],
            pred_batch: vec![0.0; nl * 2 * num_buckets],
            rake_batch: vec![0.0; nl],
            r0_t: (0..nl).map(|_| vec![0.0; n0]).collect(),
            r1_t: (0..nl).map(|_| vec![0.0; n1]).collect(),
            den0: (0..nl).map(|_| vec![0.0; n0]).collect(),
            den1: (0..nl).map(|_| vec![0.0; n1]).collect(),
            acc0: (0..nl).map(|_| vec![0.0; n0]).collect(),
            acc1: (0..nl).map(|_| vec![0.0; n1]).collect(),
            eq0: (0..nl).map(|_| vec![0.0; n0]).collect(),
            eq1: (0..nl).map(|_| vec![0.0; n1]).collect(),
            bkt0: (0..nl).map(|_| vec![0u16; n0]).collect(),
            bkt1: (0..nl).map(|_| vec![0u16; n1]).collect(),
            cfv0_tmp: vec![0.0; n0],
            cfv1_tmp: vec![0.0; n1],
            leaf_cfv0: (0..nl).map(|_| vec![0.0; n0]).collect(),
            leaf_cfv1: (0..nl).map(|_| vec![0.0; n1]).collect(),
            gpu_den0: Vec::new(),
            gpu_den1: Vec::new(),
            gpu_eq0: Vec::new(),
            gpu_eq1: Vec::new(),
            gpu_bkt0: Vec::new(),
            gpu_bkt1: Vec::new(),
            gpu_x: Vec::new(),
            gpu_rows: Vec::new(),
            gpu_row_offset: 0,
        }
    }
}

/// Reusable host-side staging buffers for GPU mega-batch Turn-leaf evaluation (lives on `FlopPool`).
struct FlopGpuScratch {
    acc0_all: Vec<u64>,
    acc1_all: Vec<u64>,
    x_all: Vec<f32>,
    pred_all: Vec<f32>,
    rake_all: Vec<f32>,
    cpu_ws: TurnNetWorkspace,
}

impl FlopGpuScratch {
    fn new() -> Self {
        Self {
            acc0_all: Vec::new(),
            acc1_all: Vec::new(),
            x_all: Vec::new(),
            pred_all: Vec::new(),
            rake_all: Vec::new(),
            cpu_ws: TurnNetWorkspace::new(),
        }
    }
}

struct FlopPoolJob {
    func: *const (dyn Fn(usize, &mut FlopWorkerScratch) + Sync),
}
unsafe impl Send for FlopPoolJob {}
unsafe impl Sync for FlopPoolJob {}

struct FlopPoolShared {
    epoch: u64,
    remaining: usize,
    shutdown: bool,
    job: Option<FlopPoolJob>,
}

/// Persistent worker pool reusing `FlopWorkerScratch` across all Flop DCFR+ iterations.
pub(crate) struct FlopPool {
    nt: usize,
    shared: Arc<(Mutex<FlopPoolShared>, Condvar, Condvar)>,
    handles: Vec<std::thread::JoinHandle<()>>,
    inline_scratch: Mutex<FlopWorkerScratch>,
    gpu_scratch: Mutex<FlopGpuScratch>,
}

impl FlopPool {
    fn new(nt: usize, n_leaves: usize, n0: usize, n1: usize, num_buckets: usize, feat_dim: usize) -> Self {
        let nt = nt.max(1);
        let shared = Arc::new((
            Mutex::new(FlopPoolShared {
                epoch: 0,
                remaining: 0,
                shutdown: false,
                job: None,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(if nt > 1 { nt } else { 0 });
        if nt > 1 {
            for tid in 0..nt {
                let sh = Arc::clone(&shared);
                handles.push(std::thread::spawn(move || {
                    let mut scratch = FlopWorkerScratch::new(n_leaves, n0, n1, num_buckets, feat_dim);
                    let mut last_epoch = 0u64;
                    loop {
                        let func_ptr = {
                            let (lock, cv_start, _) = &*sh;
                            let mut st = lock.lock().unwrap();
                            while st.epoch == last_epoch && !st.shutdown {
                                st = cv_start.wait(st).unwrap();
                            }
                            if st.shutdown {
                                break;
                            }
                            last_epoch = st.epoch;
                            st.job.as_ref().unwrap().func
                        };
                        unsafe { (&*func_ptr)(tid, &mut scratch) };
                        let (lock, _, cv_done) = &*sh;
                        let mut st = lock.lock().unwrap();
                        st.remaining -= 1;
                        if st.remaining == 0 {
                            cv_done.notify_one();
                        }
                    }
                }));
            }
        }
        let inline_scratch = Mutex::new(FlopWorkerScratch::new(
            n_leaves, n0, n1, num_buckets, feat_dim,
        ));
        Self {
            nt,
            shared,
            handles,
            inline_scratch,
            gpu_scratch: Mutex::new(FlopGpuScratch::new()),
        }
    }

    fn execute<F>(&self, f: F)
    where
        F: Fn(usize, &mut FlopWorkerScratch) + Sync,
    {
        if self.nt <= 1 {
            let mut sc = self.inline_scratch.lock().unwrap();
            f(0, &mut sc);
            return;
        }
        let trait_obj: &(dyn Fn(usize, &mut FlopWorkerScratch) + Sync) = &f;
        let ptr: *const (dyn Fn(usize, &mut FlopWorkerScratch) + Sync) =
            unsafe { std::mem::transmute(trait_obj) };
        let (lock, cv_start, cv_done) = &*self.shared;
        {
            let mut st = lock.lock().unwrap();
            st.job = Some(FlopPoolJob { func: ptr });
            st.remaining = self.nt;
            st.epoch += 1;
            cv_start.notify_all();
        }
        let mut st = lock.lock().unwrap();
        while st.remaining > 0 {
            st = cv_done.wait(st).unwrap();
        }
        st.job = None;
    }
}

impl Drop for FlopPool {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            let (lock, cv_start, _) = &*self.shared;
            {
                let mut st = lock.lock().unwrap();
                st.shutdown = true;
                cv_start.notify_all();
            }
            for h in self.handles.drain(..) {
                let _ = h.join();
            }
        }
    }
}

#[inline(always)]
fn pair_table_idx(a: usize, b: usize) -> usize {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    lo * (97 - lo) / 2 + (hi - lo - 1)
}

#[inline(always)]
fn swap_card_suits(c: u8, s1: u8, s2: u8) -> u8 {
    let s = card_suit(c);
    let ns = if s == s1 { s2 } else if s == s2 { s1 } else { s };
    make_card(card_rank(c), ns)
}

/// Solved 1-street unabstracted HU Flop depth-limited game (cached inside `SearchCache` for
/// instant `<5 ms` reuse across consecutive Flop actions and Flop -> Turn carry extraction).
pub(crate) struct FlopDlGame {
    board3: [u8; 3],
    starting_pot: i32,
    eff_stack: i32,
    rake_pct: f64,
    rake_cap: i32,
    bubble_factors: [f64; 2],
    combos: [Vec<(u16, f32)>; 2],
    cards: [Vec<(u8, u8)>; 2],
    init_weights: [Vec<f32>; 2],
    same_opp: [Vec<u16>; 2],
    nodes: Vec<FlopNode>,
    actions: Vec<Action>,
    children: Vec<u32>,
    leaves: Vec<TurnLeafMeta>,
    showdowns: Vec<[i32; 2]>,
    target_node: u32,
    regrets: Vec<f32>,
    avg_strat: Vec<f32>,
    pair_tables: Arc<Vec<PairTable>>,
    gpu_cd: Option<Arc<GpuFlopCheckdown>>,
    turn_groups: Vec<TurnGroup>,
    pub(crate) iterations: u64,
    pub(crate) last_exploit: Option<f64>,
    pub(crate) converged: bool,
    pub(crate) safe_opp_reach: Option<Vec<f32>>,
    pub(crate) root_obs_len: usize,
    pub(crate) is_safe_resolved: bool,
}

impl FlopDlGame {
    fn legal_actions(
        st: &FlopBuildState,
        eff: i32,
        starting_pot: i32,
        menu: &StreetMenu,
        allin_frac: f64,
        allow_oop_donk: bool,
        forced_obs: Option<&ObservedAction>,
    ) -> Vec<Action> {
        let p = st.to_act as usize;
        let rem = (eff - st.inv[p]).max(0);
        let max_to = st.street_bet[p] + rem;
        let facing = (st.high_bet - st.street_bet[p]).max(0);
        let pot_now = starting_pot + st.inv[0] + st.inv[1];
        let opp_allin = st.inv[1 - p] >= eff;

        let mut out = Vec::with_capacity(8);
        if facing > 0 {
            out.push(Action { kind: ActionKind::Fold, amount: 0, pot_pct: 0.0 });
            let call_to = st.high_bet.min(max_to);
            let kind = if call_to >= max_to { ActionKind::AllIn } else { ActionKind::Call };
            out.push(Action { kind, amount: call_to, pot_pct: 0.0 });
        } else {
            out.push(Action { kind: ActionKind::Check, amount: 0, pot_pct: 0.0 });
        }

        let suppress_root_donk =
            !allow_oop_donk && p == 0 && facing == 0 && st.acted_mask == 0;
        let can_raise =
            !suppress_root_donk && max_to > st.high_bet && !opp_allin && st.num_raises < menu.max_raises;
        let mut added_allin = false;
        if can_raise {
            let snap_to = (st.street_bet[p] as f64 + rem as f64 * allin_frac).round() as i32;
            let min_legal = if facing > 0 {
                st.high_bet + st.last_raise_inc.max(CHIPS_PER_BB)
            } else {
                CHIPS_PER_BB
            };
            let mut prev = 0i32;

            if facing == 0 {
                // OOP root leads (3-bet/iso pots) cap at the first 2 bet sizes (e.g. 33%/75%; OOP
                // rarely donk-overbets 125% on Flop), keeping 3-bet pot trees compact & fast.
                let is_oop_root_lead = p == 0 && st.acted_mask == 0 && menu.bet_pcts.len() > 2;
                let b_slice = if is_oop_root_lead {
                    &menu.bet_pcts[..2]
                } else {
                    &menu.bet_pcts[..]
                };
                for &pct in b_slice {
                    let raw = ((pot_now as f64) * (pct as f64) / 100.0).round() as i32;
                    let target = raw.max(min_legal);
                    if target >= snap_to || target >= max_to {
                        if !added_allin {
                            out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                            added_allin = true;
                        }
                    } else if target > prev {
                        out.push(Action { kind: ActionKind::Bet, amount: target, pot_pct: pct as f32 });
                        prev = target;
                    }
                }
                if menu.bet_allin
                    && !added_allin
                    && (rem as f64) <= (pot_now.max(1) as f64) * 4.0
                {
                    out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                }
            } else {
                let base = pot_now + facing;
                // Offer full multi-sizing raises (e.g. 45% + 85%) on 1st raise / check-raise
                // (`num_raises == 1`), and compact single-sizing on 3-bet+ (`num_raises >= 2`)
                // so Flop trees stay compact while preserving rich check-raise sizing geometry.
                let r_slice = if st.num_raises >= 2 && menu.raise_pcts.len() > 1 {
                    &menu.raise_pcts[..1]
                } else {
                    &menu.raise_pcts[..]
                };
                for &pct in r_slice {
                    let add = ((base as f64) * (pct as f64) / 100.0).round() as i32;
                    let target = (st.high_bet + add).max(min_legal);
                    if target >= snap_to || target >= max_to {
                        if !added_allin {
                            out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                            added_allin = true;
                        }
                    } else if target > prev {
                        out.push(Action { kind: ActionKind::Raise, amount: target, pot_pct: pct as f32 });
                        prev = target;
                    }
                }
                if menu.raise_allin
                    && !added_allin
                    && (menu.raise_pcts.is_empty()
                        || ((rem - facing).max(0) as f64) <= (base.max(1) as f64) * 3.5)
                {
                    out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                }
            }
        }

        // Inject off-tree observed bet/raise/donk size so live action matches exact node.
        // When the observed size is close (within 38%) to an existing non-allin menu bet/raise,
        // replace that nearest menu size in-place rather than appending a duplicate size next to it
        // (prevents tree bloat and range-splitting across near-duplicate sizes like 25% vs 33%).
        if let Some(obs) = forced_obs {
            if matches!(obs.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn)
                && max_to > st.high_bet
            {
                let target = if obs.kind == ActionKind::AllIn || obs.to_chips >= max_to {
                    max_to
                } else {
                    obs.to_chips.max(st.high_bet + 1).min(max_to)
                };
                let exists = out.iter().any(|a| {
                    matches!(a.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn)
                        && (a.amount - target).abs() <= (target / 20).max(50)
                });
                if !exists {
                    let is_allin = target >= max_to;
                    let kind = if is_allin {
                        ActionKind::AllIn
                    } else if facing == 0 {
                        ActionKind::Bet
                    } else {
                        ActionKind::Raise
                    };
                    let pct = if is_allin {
                        0.0
                    } else if facing == 0 {
                        (target as f32 / pot_now.max(1) as f32) * 100.0
                    } else {
                        ((target - st.high_bet) as f32 / (pot_now + facing).max(1) as f32) * 100.0
                    };
                    let new_act = Action { kind, amount: target, pot_pct: pct };
                    let replaced = if !is_allin {
                        let nearest = out
                            .iter()
                            .enumerate()
                            .filter(|(_, a)| matches!(a.kind, ActionKind::Bet | ActionKind::Raise))
                            .min_by_key(|(_, a)| (a.amount - target).abs());
                        if let Some((bi, ba)) = nearest {
                            let replace_tol = ((target as f64) * 0.38).round() as i32;
                            if (ba.amount - target).abs() <= replace_tol {
                                out[bi] = new_act;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !replaced {
                        out.push(new_act);
                    }
                }
            }
        }

        out
    }

    fn match_obs(acts: &[Action], obs: &ObservedAction) -> Option<usize> {
        match obs.kind {
            ActionKind::Fold => acts.iter().position(|a| a.kind == ActionKind::Fold),
            ActionKind::Check => acts.iter().position(|a| a.kind == ActionKind::Check),
            ActionKind::Call => acts
                .iter()
                .position(|a| a.kind == ActionKind::Call || a.kind == ActionKind::AllIn),
            ActionKind::AllIn => acts.iter().position(|a| a.kind == ActionKind::AllIn),
            ActionKind::Bet | ActionKind::Raise => acts
                .iter()
                .enumerate()
                .filter(|(_, a)| matches!(a.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn))
                .min_by_key(|(_, a)| (a.amount - obs.to_chips).abs())
                .map(|(i, _)| i),
        }
    }

    fn apply(st: &FlopBuildState, eff: i32, act: Action) -> FlopBuildState {
        let mut nxt = st.clone();
        let p = st.to_act as usize;
        nxt.acted_mask |= 1u8 << p;
        match act.kind {
            ActionKind::Fold | ActionKind::Check => {}
            ActionKind::Call => {
                let delta = (act.amount - st.street_bet[p]).max(0).min(eff - st.inv[p]);
                nxt.street_bet[p] += delta;
                nxt.inv[p] += delta;
            }
            ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn => {
                let prev_high = st.high_bet;
                let delta = (act.amount - st.street_bet[p]).max(0).min(eff - st.inv[p]);
                nxt.street_bet[p] += delta;
                nxt.inv[p] += delta;
                if nxt.street_bet[p] > prev_high {
                    let inc = nxt.street_bet[p] - prev_high;
                    if inc > nxt.last_raise_inc {
                        nxt.last_raise_inc = inc;
                    }
                    nxt.high_bet = nxt.street_bet[p];
                    nxt.num_raises += 1;
                }
            }
        }
        nxt
    }

    fn street_continues(nxt: &FlopBuildState, eff: i32) -> Option<u8> {
        let opp = 1 - nxt.to_act;
        if nxt.inv[opp as usize] >= eff {
            return None;
        }
        let opp_acted = (nxt.acted_mask >> opp) & 1 != 0;
        if !opp_acted || nxt.street_bet[opp as usize] < nxt.high_bet {
            Some(opp)
        } else {
            None
        }
    }

    /// Build exact suit-isomorphism Turn groups (collapsing isomorphic Turn suits ONLY when both
    /// board and both players' ranges are invariant under swapping those suits).
    fn build_turn_groups(
        board3: [u8; 3],
        live_cards: &[u8; 49],
        combos: &[Vec<(u16, f32)>; 2],
        cards: &[Vec<(u8, u8)>; 2],
        idx_map: &[[u16; NUM_COMBOS]; 2],
        use_iso: bool,
        num_threads: usize,
    ) -> Vec<TurnGroup> {
        // 1. Determine equivalence classes of suits on `board3` whose ranges are also invariant.
        let mut b_suit_ranks = [0u16; 4];
        for &c in &board3 {
            b_suit_ranks[card_suit(c) as usize] |= 1u16 << card_rank(c);
        }

        let range_invariant = |s1: u8, s2: u8| -> bool {
            for p in 0..2 {
                for (li, &(c1, c2)) in cards[p].iter().enumerate() {
                    let w = combos[p][li].1;
                    let sc1 = swap_card_suits(c1, s1, s2);
                    let sc2 = swap_card_suits(c2, s1, s2);
                    let sidx = combo_index(sc1, sc2);
                    let sl = idx_map[p][sidx];
                    if sl == u16::MAX {
                        return false;
                    }
                    if (combos[p][sl as usize].1 - w).abs() > 1e-6 {
                        return false;
                    }
                }
            }
            true
        };

        let mut suit_rep = [0u8, 1, 2, 3];
        let mut class_members: [Vec<u8>; 4] = [vec![0], vec![1], vec![2], vec![3]];
        if use_iso {
            for s in 1..4u8 {
                for r in 0..s {
                    if suit_rep[r as usize] == r
                        && b_suit_ranks[r as usize] == b_suit_ranks[s as usize]
                        && range_invariant(r, s)
                    {
                        suit_rep[s as usize] = r;
                        class_members[r as usize].push(s);
                        class_members[s as usize].clear();
                        break;
                    }
                }
            }
        }

        // Precompute combo permutations for each `(s_rep, s_twin)` pair.
        let make_perm = |s1: u8, s2: u8| -> [Vec<u16>; 2] {
            let mut perms = [
                vec![0u16; cards[0].len()],
                vec![0u16; cards[1].len()],
            ];
            for p in 0..2 {
                for (li, &(c1, c2)) in cards[p].iter().enumerate() {
                    let sc1 = swap_card_suits(c1, s1, s2);
                    let sc2 = swap_card_suits(c2, s1, s2);
                    perms[p][li] = idx_map[p][combo_index(sc1, sc2)];
                }
            }
            perms
        };

        let mut twin_perm_by_suit: [Vec<[Vec<u16>; 2]>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for rep in 0..4u8 {
            if class_members[rep as usize].len() > 1 {
                for &tw in &class_members[rep as usize][1..] {
                    twin_perm_by_suit[rep as usize].push(make_perm(rep, tw));
                }
            }
        }

        // Select canonical live Turn cards (those whose suit == suit_rep[suit]).
        let mut selected: Vec<(usize, u8)> = Vec::with_capacity(49);
        for (ti, &tc) in live_cards.iter().enumerate() {
            let s = card_suit(tc) as usize;
            if suit_rep[s] as usize == s {
                selected.push((ti, tc));
            }
        }

        // Precompute `SV2BKT02` Turn buckets in parallel across `num_threads` workers.
        let nt = num_threads.max(1).min(selected.len().max(1));
        let chunk = (selected.len() + nt - 1) / nt;
        let parts: Vec<Vec<TurnGroup>> = std::thread::scope(|sc| {
            let mut hs = Vec::with_capacity(nt);
            for ch in selected.chunks(chunk.max(1)) {
                let twin_perm_by_suit = &twin_perm_by_suit;
                hs.push(sc.spawn(move || {
                    let mut out = Vec::with_capacity(ch.len());
                    for &(ti, tc) in ch {
                        let board4 = [board3[0], board3[1], board3[2], tc];
                        let board_tex = board4_texture_scalars(board4);
                        let mut river_table_indices = [0u16; 48];
                        let mut k = 0usize;
                        for ri in 0..49usize {
                            if ri != ti {
                                river_table_indices[k] = pair_table_idx(ti, ri) as u16;
                                k += 1;
                            }
                        }
                        let mut hand_class = [
                            vec![0u8; cards[0].len()],
                            vec![0u8; cards[1].len()],
                        ];
                        for p in 0..2 {
                            for (li, &(c1, c2)) in cards[p].iter().enumerate() {
                                if c1 == tc || c2 == tc {
                                    continue;
                                }
                                hand_class[p][li] = turn_hand_class_4([c1, c2], board4);
                            }
                        }
                        let twin_perms = twin_perm_by_suit[card_suit(tc) as usize].clone();
                        out.push(TurnGroup {
                            turn_card: tc,
                            river_table_indices,
                            hand_class,
                            board_tex,
                            twin_perms,
                        });
                    }
                    out
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut groups = Vec::with_capacity(selected.len());
        for part in parts {
            groups.extend(part);
        }
        groups
    }

    fn build_gpu_checkdown(
        pair_tables: &[PairTable],
        live_cards: &[u8; 49],
        turn_groups: &[TurnGroup],
        n0: usize,
        n1: usize,
    ) -> Option<Arc<GpuFlopCheckdown>> {
        if !cuda_available() || turn_groups.is_empty() || n0 == 0 || n1 == 0 {
            return None;
        }
        let mut group_of_card = [-1i32; 52];
        for (gi, g) in turn_groups.iter().enumerate() {
            group_of_card[g.turn_card as usize] = gi as i32;
        }
        let mut off0: Vec<u32> = Vec::with_capacity(1177);
        let mut off1: Vec<u32> = Vec::with_capacity(1177);
        let mut pair_ga: Vec<i32> = Vec::with_capacity(1176);
        let mut pair_gb: Vec<i32> = Vec::with_capacity(1176);
        let mut entries0: Vec<u32> = Vec::with_capacity(1176 * n0.min(1100) * 3 / 2);
        let mut entries1: Vec<u32> = Vec::with_capacity(1176 * n1.min(1100) * 3 / 2);
        off0.push(0);
        off1.push(0);
        for a in 0..49usize {
            let ga = group_of_card[live_cards[a] as usize];
            for b in (a + 1)..49usize {
                let gb = group_of_card[live_cards[b] as usize];
                if ga < 0 && gb < 0 {
                    continue;
                }
                let tbl = &pair_tables[pair_table_idx(a, b)];
                for e in &tbl.order[0] {
                    entries0.push(e.score);
                    entries0.push((e.idx as u32) | ((e.same as u32) << 16));
                    entries0.push((e.c1 as u32) | ((e.c2 as u32) << 8));
                }
                for e in &tbl.order[1] {
                    entries1.push(e.score);
                    entries1.push((e.idx as u32) | ((e.same as u32) << 16));
                    entries1.push((e.c1 as u32) | ((e.c2 as u32) << 8));
                }
                off0.push((entries0.len() / 3) as u32);
                off1.push((entries1.len() / 3) as u32);
                pair_ga.push(ga);
                pair_gb.push(gb);
            }
        }
        GpuFlopCheckdown::try_new(
            &entries0,
            &entries1,
            &off0,
            &off1,
            &pair_ga,
            &pair_gb,
            turn_groups.len(),
            n0,
            n1,
        )
        .map(Arc::new)
    }

    fn build_with_options(
        req: &SearchRequest,
        use_iso: bool,
        custom_init: Option<FlopBuildState>,
    ) -> Option<Self> {
        if req.stacks_chips.len() != 2 || req.board.len() != 3 {
            return None;
        }
        let eff_stack = req.stacks_chips[0].min(req.stacks_chips[1]).max(0);
        if eff_stack <= 0 {
            return None;
        }
        let board3 = [req.board[0], req.board[1], req.board[2]];
        let combos = [req.ranges[0].clone(), req.ranges[1].clone()];
        if combos[0].is_empty() || combos[1].is_empty() {
            return None;
        }

        let mut cards = [
            Vec::with_capacity(combos[0].len()),
            Vec::with_capacity(combos[1].len()),
        ];
        let mut init_weights = [
            Vec::with_capacity(combos[0].len()),
            Vec::with_capacity(combos[1].len()),
        ];
        let mut idx_map = [[u16::MAX; NUM_COMBOS]; 2];
        for p in 0..2 {
            for (li, &(cidx, w)) in combos[p].iter().enumerate() {
                idx_map[p][cidx as usize] = li as u16;
                cards[p].push(combo_cards(cidx as usize));
                init_weights[p].push(w);
            }
        }
        let mut same_opp = [
            vec![u16::MAX; combos[0].len()],
            vec![u16::MAX; combos[1].len()],
        ];
        for p in 0..2 {
            let opp = 1 - p;
            for (li, &(cidx, _)) in combos[p].iter().enumerate() {
                same_opp[p][li] = idx_map[opp][cidx as usize];
            }
        }

        // Precompute all C(49, 2) = 1,176 exact (turn, river) RiverTables in parallel.
        let bmask: u64 = (1u64 << board3[0]) | (1u64 << board3[1]) | (1u64 << board3[2]);
        let mut live_cards = [0u8; 49];
        let mut nl = 0usize;
        for c in 0..52u8 {
            if (bmask >> c) & 1 == 0 {
                live_cards[nl] = c;
                nl += 1;
            }
        }
        debug_assert_eq!(nl, 49);

        let mut pairs = Vec::with_capacity(1176);
        for a in 0..49usize {
            for b in (a + 1)..49usize {
                pairs.push((live_cards[a], live_cards[b]));
            }
        }
        let nt = req.num_threads.max(1);
        let chunk = (pairs.len() + nt - 1) / nt;
        let pair_parts: Vec<Vec<PairTable>> = std::thread::scope(|sc| {
            let mut hs = Vec::with_capacity(nt);
            for ch in pairs.chunks(chunk.max(1)) {
                let cards_ref = &cards;
                let same_ref = &same_opp;
                hs.push(sc.spawn(move || {
                    let mut v = Vec::with_capacity(ch.len());
                    for &(c1, c2) in ch {
                        let b5 = [board3[0], board3[1], board3[2], c1, c2];
                        v.push(PairTable::build(b5, c1, c2, cards_ref, same_ref));
                    }
                    v
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut pair_tables = Vec::with_capacity(1176);
        for part in pair_parts {
            pair_tables.extend(part);
        }

        let turn_groups = Self::build_turn_groups(
            board3,
            &live_cards,
            &combos,
            &cards,
            &idx_map,
            use_iso,
            nt,
        );

        // Build exact 1-street Flop betting tree.
        // - When solving from root (`obs.is_empty()`) or a rooted Reach-Safe subgame (`custom_init.is_some()`),
        //   preserve the full `req.menu` (capping off-path raises at `min(max_raises, 2)`) for rich cache reuse.
        // - On a cold mid-street solve (`!obs.is_empty()`), keep full `req.menu` on the observed path AND
        //   inside the entire target decision subtree, while compacting already-bypassed sibling branches
        //   (e.g. OOP donk subtrees after OOP already checked) to `[33%, 100%]` / `max_raises: 1` (~2.2x faster!).
        let mut off_path_menu = req.menu.clone();
        if !req.actions_so_far.is_empty() && custom_init.is_none() && req.allow_oop_donk {
            // On 3-bet/iso pots (`allow_oop_donk == true`) when OOP already acted, compact bypassed
            // sibling branches to 2 bet sizes (`[small, large]`) while keeping `max_raises >= 2`.
            off_path_menu.bet_pcts = if req.menu.bet_pcts.len() >= 2 {
                vec![req.menu.bet_pcts[0], *req.menu.bet_pcts.last().unwrap()]
            } else {
                req.menu.bet_pcts.clone()
            };
            off_path_menu.raise_pcts = if req.menu.raise_pcts.is_empty() {
                Vec::new()
            } else {
                vec![req.menu.raise_pcts[0]]
            };
            off_path_menu.max_raises = off_path_menu.max_raises.min(2);
        } else {
            off_path_menu.max_raises = off_path_menu.max_raises.min(2);
        }
        struct FBuilder<'a> {
            req: &'a SearchRequest,
            off_path_menu: &'a StreetMenu,
            eff: i32,
            combo_counts: [usize; 2],
            nodes: Vec<FlopNode>,
            actions: Vec<Action>,
            children: Vec<u32>,
            leaves: Vec<TurnLeafMeta>,
            showdowns: Vec<[i32; 2]>,
            total_slots: usize,
            target_node: u32,
        }
        impl<'a> FBuilder<'a> {
            fn rec(&mut self, st: FlopBuildState, obs_idx: Option<usize>, in_target_sub: bool) -> u32 {
                let is_target = obs_idx == Some(self.req.actions_so_far.len());
                let forced = obs_idx.and_then(|k| self.req.actions_so_far.get(k));
                let menu_here = if obs_idx.is_some() || in_target_sub {
                    &self.req.menu
                } else {
                    self.off_path_menu
                };
                let acts = FlopDlGame::legal_actions(
                    &st,
                    self.eff,
                    self.req.starting_pot_chips,
                    menu_here,
                    self.req.allin_frac,
                    self.req.allow_oop_donk,
                    forced,
                );
                let na = acts.len() as u8;
                let nid = self.nodes.len() as u32;
                let p = st.to_act as usize;
                let slot_off = self.total_slots;
                self.total_slots += self.combo_counts[p] * (na as usize);
                let edges_off = self.actions.len() as u32;
                self.actions.extend_from_slice(&acts);
                self.children.resize(self.children.len() + acts.len(), 0);
                self.nodes.push(FlopNode::Decision {
                    player: st.to_act,
                    num_actions: na,
                    edges_offset: edges_off,
                    slot_offset: slot_off,
                    pot: self.req.starting_pot_chips + st.inv[0] + st.inv[1],
                });

                if is_target {
                    self.target_node = nid;
                }
                let matched_ai = forced.and_then(|o| FlopDlGame::match_obs(&acts, o));
                let child_in_target = in_target_sub || is_target;

                for (ai, &act) in acts.iter().enumerate() {
                    let child_obs = match (obs_idx, matched_ai) {
                        (Some(k), Some(mai)) if mai == ai => Some(k + 1),
                        _ => None,
                    };
                    let cid = if act.kind == ActionKind::Fold {
                        let id = self.nodes.len() as u32;
                        self.nodes.push(FlopNode::TerminalFold {
                            winner: 1 - st.to_act,
                            inv: st.inv,
                        });
                        if child_obs == Some(self.req.actions_so_far.len()) {
                            self.target_node = id;
                        }
                        id
                    } else {
                        let mut nxt = FlopDlGame::apply(&st, self.eff, act);
                        if let Some(np) = FlopDlGame::street_continues(&nxt, self.eff) {
                            nxt.to_act = np;
                            self.rec(nxt, child_obs, child_in_target)
                        } else if nxt.inv[0] >= self.eff || nxt.inv[1] >= self.eff {
                            let sd_idx = self.showdowns.len();
                            self.showdowns.push(nxt.inv);
                            let id = self.nodes.len() as u32;
                            self.nodes.push(FlopNode::TerminalShowdown { sd_idx, inv: nxt.inv });
                            if child_obs == Some(self.req.actions_so_far.len()) {
                                self.target_node = id;
                            }
                            id
                        } else {
                            let leaf_idx = self.leaves.len();
                            let pot = self.req.starting_pot_chips + nxt.inv[0] + nxt.inv[1];
                            let eff_rem = (self.eff - nxt.inv[0].max(nxt.inv[1])).max(0);
                            self.leaves.push(TurnLeafMeta {
                                inv: nxt.inv,
                                pot,
                                eff_rem,
                                was_raised: nxt.num_raises >= 2,
                            });
                            let id = self.nodes.len() as u32;
                            self.nodes.push(FlopNode::TurnLeaf {
                                leaf_idx,
                                inv: nxt.inv,
                                pot,
                                eff_rem,
                            });
                            if child_obs == Some(self.req.actions_so_far.len()) {
                                self.target_node = id;
                            }
                            id
                        }
                    };
                    self.children[edges_off as usize + ai] = cid;
                }
                nid
            }
        }

        let is_custom = custom_init.is_some();
        let init_st = custom_init.unwrap_or(FlopBuildState {
            inv: [0, 0],
            street_bet: [0, 0],
            high_bet: 0,
            last_raise_inc: CHIPS_PER_BB,
            num_raises: 0,
            acted_mask: 0,
            to_act: 0,
        });
        let mut fb = FBuilder {
            req,
            off_path_menu: &off_path_menu,
            eff: eff_stack,
            combo_counts: [cards[0].len(), cards[1].len()],
            nodes: Vec::with_capacity(64),
            actions: Vec::with_capacity(192),
            children: Vec::with_capacity(192),
            leaves: Vec::with_capacity(16),
            showdowns: Vec::with_capacity(8),
            total_slots: 0,
            target_node: 0,
        };
        let init_obs = if is_custom { None } else { Some(0) };
        fb.rec(init_st, init_obs, is_custom);

        let gpu_cd = Self::build_gpu_checkdown(
            &pair_tables,
            &live_cards,
            &turn_groups,
            cards[0].len(),
            cards[1].len(),
        );

        Some(Self {
            board3,
            starting_pot: req.starting_pot_chips,
            eff_stack,
            rake_pct: req.rake_pct,
            rake_cap: req.rake_cap_chips,
            bubble_factors: [req.bubble_factor(0), req.bubble_factor(1)],
            combos,
            cards,
            init_weights,
            same_opp,
            nodes: fb.nodes,
            actions: fb.actions,
            children: fb.children,
            leaves: fb.leaves,
            showdowns: fb.showdowns,
            target_node: fb.target_node,
            regrets: vec![0.0; fb.total_slots],
            avg_strat: vec![0.0; fb.total_slots],
            pair_tables: Arc::new(pair_tables),
            gpu_cd,
            turn_groups,
            iterations: 0,
            last_exploit: None,
            converged: false,
            safe_opp_reach: None,
            root_obs_len: if is_custom { req.actions_so_far.len() } else { 0 },
            is_safe_resolved: is_custom,
        })
    }

    #[inline]
    fn rake_for_pot(&self, pot: f64) -> f64 {
        if self.rake_pct > 0.0 {
            (pot * self.rake_pct).min(self.rake_cap as f64)
        } else {
            0.0
        }
    }

    #[inline]
    fn regret_match_strat(reg: &[f32], na: usize, np: usize, out: &mut [f32]) {
        let inv_na = 1.0f32 / na as f32;
        for i in 0..np {
            let base = i * na;
            let mut sum = 0.0f32;
            for a in 0..na {
                let v = reg[base + a];
                let pos = if v > 0.0 { v } else { 0.0 };
                out[base + a] = pos;
                sum += pos;
            }
            if sum > 0.0 {
                let inv = 1.0 / sum;
                for a in 0..na {
                    out[base + a] *= inv;
                }
            } else {
                for a in 0..na {
                    out[base + a] = inv_na;
                }
            }
        }
    }

    #[inline]
    fn avg_or_regret_strat(av: &[f32], reg: &[f32], na: usize, np: usize, out: &mut [f32]) {
        let inv_na = 1.0f32 / na as f32;
        for i in 0..np {
            let base = i * na;
            let mut sum = 0.0f32;
            for a in 0..na {
                let v = av[base + a];
                let pos = if v > 0.0 { v } else { 0.0 };
                out[base + a] = pos;
                sum += pos;
            }
            if sum > 0.0 {
                let inv = 1.0 / sum;
                for a in 0..na {
                    out[base + a] *= inv;
                }
            } else {
                let mut rsum = 0.0f32;
                for a in 0..na {
                    let v = reg[base + a];
                    let pos = if v > 0.0 { v } else { 0.0 };
                    out[base + a] = pos;
                    rsum += pos;
                }
                if rsum > 0.0 {
                    let inv = 1.0 / rsum;
                    for a in 0..na {
                        out[base + a] *= inv;
                    }
                } else {
                    for a in 0..na {
                        out[base + a] = inv_na;
                    }
                }
            }
        }
    }

    /// Collect Turn-leaf & Showdown reach pairs and per-node strategies by walking
    /// the 1-street Flop tree top-down.
    fn push_reaches(
        &self,
        nid: u32,
        r0: &[f32],
        r1: &[f32],
        use_avg: bool,
        node_strats: &mut [Vec<f32>],
        leaf_r0: &mut [Vec<f32>],
        leaf_r1: &mut [Vec<f32>],
        sd_r0: &mut [Vec<f32>],
        sd_r1: &mut [Vec<f32>],
    ) {
        match self.nodes[nid as usize] {
            FlopNode::TerminalFold { .. } => {}
            FlopNode::TerminalShowdown { sd_idx, .. } => {
                sd_r0[sd_idx].copy_from_slice(r0);
                sd_r1[sd_idx].copy_from_slice(r1);
            }
            FlopNode::TurnLeaf { leaf_idx, .. } => {
                leaf_r0[leaf_idx].copy_from_slice(r0);
                leaf_r1[leaf_idx].copy_from_slice(r1);
            }
            FlopNode::Decision {
                player,
                num_actions,
                edges_offset,
                slot_offset,
                ..
            } => {
                let p = player as usize;
                let na = num_actions as usize;
                let np = self.cards[p].len();
                let mut strat = vec![0.0f32; np * na];
                if use_avg {
                    Self::avg_or_regret_strat(
                        &self.avg_strat[slot_offset..slot_offset + np * na],
                        &self.regrets[slot_offset..slot_offset + np * na],
                        na,
                        np,
                        &mut strat,
                    );
                } else {
                    Self::regret_match_strat(
                        &self.regrets[slot_offset..slot_offset + np * na],
                        na,
                        np,
                        &mut strat,
                    );
                }
                let kids = &self.children[edges_offset as usize..edges_offset as usize + na];
                let my_r = if p == 0 { r0 } else { r1 };
                let mut next_r = vec![0.0f32; np];
                for a in 0..na {
                    for i in 0..np {
                        next_r[i] = my_r[i] * strat[i * na + a];
                    }
                    if p == 0 {
                        self.push_reaches(
                            kids[a], &next_r, r1, use_avg, node_strats, leaf_r0, leaf_r1, sd_r0, sd_r1,
                        );
                    } else {
                        self.push_reaches(
                            kids[a], r0, &next_r, use_avg, node_strats, leaf_r0, leaf_r1, sd_r0, sd_r1,
                        );
                    }
                }
                node_strats[nid as usize] = strat;
            }
        }
    }

    /// GPU-accelerated mega-batch path for `eval_turn_leaves_simultaneous`:
    ///   1. Single GPU `flop_checkdown_kernel` sweep across all active PairTables & leaves.
    ///   2. Parallel CPU feature extraction into one contiguous mega-batch `x_all`.
    ///   3. Single GPU `TurnValueNet` forward pass across all `ng * n_act` Turn PBSs.
    ///   4. Parallel CPU CFV reconstruction + exact suit-isomorphism symmetrization.
    fn eval_turn_leaves_gpu(
        &self,
        gpu_cd: &GpuFlopCheckdown,
        active_leaves: &[(usize, bool, bool)],
        leaf_r0: &[Vec<f32>],
        leaf_r1: &[Vec<f32>],
        net: &TurnValueNet,
        pool: &FlopPool,
    ) -> Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let nl = self.leaves.len();
        let n_act = active_leaves.len();
        let n0 = self.cards[0].len();
        let n1 = self.cards[1].len();
        let ng = self.turn_groups.len();
        let b = net.num_buckets();
        let d_in = net.feat_dim();

        let mut gs = pool.gpu_scratch.lock().unwrap();
        let FlopGpuScratch {
            acc0_all,
            acc1_all,
            x_all,
            pred_all,
            rake_all,
            cpu_ws,
        } = &mut *gs;

        let acc0_len = ng * n0 * n_act;
        let acc1_len = ng * n1 * n_act;
        if acc0_all.len() < acc0_len {
            acc0_all.resize(acc0_len, 0);
        }
        if acc1_all.len() < acc1_len {
            acc1_all.resize(acc1_len, 0);
        }

        // Stage 1: Exact 48-river checkdown sweep on GPU across all active PairTables & leaves.
        let mut r0_slices: Vec<&[f32]> = Vec::with_capacity(n_act);
        let mut r1_slices: Vec<&[f32]> = Vec::with_capacity(n_act);
        for &(l, has0, has1) in active_leaves {
            r0_slices.push(if has0 { &leaf_r0[l] } else { &self.init_weights[0] });
            r1_slices.push(if has1 { &leaf_r1[l] } else { &self.init_weights[1] });
        }
        if !gpu_cd.eval_leaves(
            &r0_slices,
            &r1_slices,
            &mut acc0_all[..acc0_len],
            &mut acc1_all[..acc1_len],
        ) {
            return None;
        }

        // Stage 2: Parallel CPU feature extraction across Turn groups into one mega-batch `x_all`.
        let nt = pool.nt.min(ng.max(1));
        let chunk = (ng + nt - 1) / nt;
        let groups = &self.turn_groups;
        let num_eq_bins = net.num_eq_bins();

        x_all.clear();
        let max_rows = ng * n_act;
        if x_all.capacity() < max_rows * d_in {
            x_all.reserve(max_rows * d_in);
        }
        let acc0_slice: &[u64] = &acc0_all[..acc0_len];
        let acc1_slice: &[u64] = &acc1_all[..acc1_len];
        let inv44_fixed = 1.0 / (44.0 * 17592186044416.0); // 44 * 2 * 2^43
        let x_mu = Mutex::new(&mut *x_all);

        pool.execute(|tid, sc| {
            sc.gpu_rows.clear();
            let start = tid * chunk;
            if start >= ng {
                return;
            }
            let end = (start + chunk).min(ng);
            let n_loc = end - start;
            let need0 = n_loc * n_act * n0;
            let need1 = n_loc * n_act * n1;
            let need_x = n_loc * n_act * d_in;
            if sc.gpu_den0.len() < need0 {
                sc.gpu_den0.resize(need0, 0.0);
                sc.gpu_eq0.resize(need0, 0.0);
                sc.gpu_bkt0.resize(need0, 0);
            }
            if sc.gpu_den1.len() < need1 {
                sc.gpu_den1.resize(need1, 0.0);
                sc.gpu_eq1.resize(need1, 0.0);
                sc.gpu_bkt1.resize(need1, 0);
            }
            if sc.gpu_x.len() < need_x {
                sc.gpu_x.resize(need_x, 0.0);
            }

            let mut local_row = 0usize;
            for lg in 0..n_loc {
                let g_idx = start + lg;
                let g = &groups[g_idx];
                let tc = g.turn_card;
                let g_acc0_base = g_idx * n0 * n_act;
                let g_acc1_base = g_idx * n1 * n_act;

                for (ai, &(l, has0, has1)) in active_leaves.iter().enumerate() {
                    let src0: &[f32] = if has0 { &leaf_r0[l] } else { &self.init_weights[0] };
                    let src1: &[f32] = if has1 { &leaf_r1[l] } else { &self.init_weights[1] };
                    let r0 = &mut sc.r0_t[ai];
                    let r1 = &mut sc.r1_t[ai];
                    r0.copy_from_slice(src0);
                    r1.copy_from_slice(src1);
                    for (i, &(c1, c2)) in self.cards[0].iter().enumerate() {
                        if c1 == tc || c2 == tc {
                            r0[i] = 0.0;
                        }
                    }
                    for (j, &(c1, c2)) in self.cards[1].iter().enumerate() {
                        if c1 == tc || c2 == tc {
                            r1[j] = 0.0;
                        }
                    }

                    let off0 = (lg * n_act + ai) * n0;
                    let off1 = (lg * n_act + ai) * n1;
                    let den0_v = valid_opp_denom(0, r1, &self.cards, &self.same_opp);
                    let den1_v = valid_opp_denom(1, r0, &self.cards, &self.same_opp);
                    sc.gpu_den0[off0..off0 + n0].copy_from_slice(&den0_v);
                    sc.gpu_den1[off1..off1 + n1].copy_from_slice(&den1_v);

                    let eq0 = &mut sc.gpu_eq0[off0..off0 + n0];
                    let bkt0 = &mut sc.gpu_bkt0[off0..off0 + n0];
                    for i in 0..n0 {
                        let d = den0_v[i];
                        let eq = if d > 1e-12 {
                            ((acc0_slice[g_acc0_base + i * n_act + ai] as f64) * inv44_fixed / d)
                                .clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        eq0[i] = eq;
                        bkt0[i] = live_turn_bucket(eq, g.hand_class[0][i], num_eq_bins);
                    }

                    let eq1 = &mut sc.gpu_eq1[off1..off1 + n1];
                    let bkt1 = &mut sc.gpu_bkt1[off1..off1 + n1];
                    for j in 0..n1 {
                        let d = den1_v[j];
                        let eq = if d > 1e-12 {
                            ((acc1_slice[g_acc1_base + j * n_act + ai] as f64) * inv44_fixed / d)
                                .clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        eq1[j] = eq;
                        bkt1[j] = live_turn_bucket(eq, g.hand_class[1][j], num_eq_bins);
                    }

                    let meta = &self.leaves[l];
                    let ok = extract_turn_features(
                        b,
                        &g.board_tex,
                        meta.pot as f64,
                        meta.eff_rem as f64,
                        self.rake_pct,
                        self.rake_cap as f64,
                        &[&sc.gpu_bkt0[off0..off0 + n0], &sc.gpu_bkt1[off1..off1 + n1]],
                        &[&sc.r0_t[ai], &sc.r1_t[ai]],
                        &[&sc.gpu_den0[off0..off0 + n0], &sc.gpu_den1[off1..off1 + n1]],
                        &[&sc.gpu_eq0[off0..off0 + n0], &sc.gpu_eq1[off1..off1 + n1]],
                        &mut sc.gpu_x[local_row * d_in..(local_row + 1) * d_in],
                    );
                    if ok {
                        sc.gpu_rows.push((lg, ai, l));
                        local_row += 1;
                    }
                }
            }

            if local_row > 0 {
                let mut guard = x_mu.lock().unwrap();
                sc.gpu_row_offset = guard.len() / d_in;
                guard.extend_from_slice(&sc.gpu_x[..local_row * d_in]);
            } else {
                sc.gpu_row_offset = 0;
            }
        });

        let total_valid = x_all.len() / d_in;
        let mut out0 = (0..nl).map(|_| vec![0.0f32; n0]).collect::<Vec<_>>();
        let mut out1 = (0..nl).map(|_| vec![0.0f32; n1]).collect::<Vec<_>>();
        if total_valid == 0 {
            return Some((out0, out1));
        }

        // Stage 3: Single GPU mega-batch TurnValueNet forward pass across all Turn PBSs.
        let need_pred = total_valid * 2 * b;
        if pred_all.len() < need_pred {
            pred_all.resize(need_pred, 0.0);
        }
        if rake_all.len() < total_valid {
            rake_all.resize(total_valid, 0.0);
        }
        if !net.forward_batch_gpu(
            &x_all[..total_valid * d_in],
            total_valid,
            &mut pred_all[..need_pred],
            &mut rake_all[..total_valid],
        ) {
            net.forward_batch_cpu(
                &x_all[..total_valid * d_in],
                total_valid,
                &mut pred_all[..need_pred],
                &mut rake_all[..total_valid],
                cpu_ws,
            );
        }

        // Stage 4: Parallel CPU CFV reconstruction + suit-isomorphism symmetrization.
        let pred_slice: &[f32] = &pred_all[..need_pred];
        let sum_mu = Mutex::new((
            (0..nl).map(|_| vec![0.0f64; n0]).collect::<Vec<_>>(),
            (0..nl).map(|_| vec![0.0f64; n1]).collect::<Vec<_>>(),
        ));

        pool.execute(|tid, sc| {
            let start = tid * chunk;
            if start >= ng || sc.gpu_rows.is_empty() {
                return;
            }
            for &(l, _, _) in active_leaves {
                sc.leaf_cfv0[l].fill(0.0);
                sc.leaf_cfv1[l].fill(0.0);
            }

            let base_row = sc.gpu_row_offset;
            for (local_row, &(lg, ai, l)) in sc.gpu_rows.iter().enumerate() {
                let g = &groups[start + lg];
                let tc = g.turn_card;
                let meta = &self.leaves[l];
                let (_, has0, has1) = active_leaves[ai];
                let pot_f = meta.pot as f64;
                let pot_net = pot_f - self.rake_for_pot(pot_f);
                let inv0_f = meta.inv[0] as f64;
                let inv1_f = meta.inv[1] as f64;
                let bf0 = self.bubble_factors[0];
                let bf1 = self.bubble_factors[1];
                let pred_row = &pred_slice[(base_row + local_row) * 2 * b..(base_row + local_row + 1) * 2 * b];

                if has1 {
                    let off0 = (lg * n_act + ai) * n0;
                    let den0 = &sc.gpu_den0[off0..off0 + n0];
                    let eq0 = &sc.gpu_eq0[off0..off0 + n0];
                    let bkt0 = &sc.gpu_bkt0[off0..off0 + n0];
                    let inv_pot = 1.0 / pot_net.max(1.0);
                    for i in 0..n0 {
                        let (c1, c2) = self.cards[0][i];
                        let d = den0[i];
                        if c1 == tc || c2 == tc || d <= 1e-12 {
                            sc.cfv0_tmp[i] = 0.0;
                        } else {
                            let dv = pred_row[bkt0[i] as usize] as f64;
                            let u_turn = eq0[i] * pot_net + pot_f * dv;
                            let net = if bf0 > 1.0 + 1e-9 {
                                let p_win = (u_turn * inv_pot).clamp(0.0, 1.0);
                                u_turn - inv0_f - (1.0 - p_win) * inv0_f * (bf0 - 1.0)
                            } else {
                                u_turn - inv0_f
                            };
                            sc.cfv0_tmp[i] = net * d;
                        }
                    }
                    let dst0 = &mut sc.leaf_cfv0[l];
                    for i in 0..n0 {
                        dst0[i] += sc.cfv0_tmp[i];
                    }
                    for twin in &g.twin_perms {
                        let perm = &twin[0];
                        for i in 0..n0 {
                            dst0[i] += sc.cfv0_tmp[perm[i] as usize];
                        }
                    }
                }

                if has0 {
                    let off1 = (lg * n_act + ai) * n1;
                    let den1 = &sc.gpu_den1[off1..off1 + n1];
                    let eq1 = &sc.gpu_eq1[off1..off1 + n1];
                    let bkt1 = &sc.gpu_bkt1[off1..off1 + n1];
                    let inv_pot = 1.0 / pot_net.max(1.0);
                    for j in 0..n1 {
                        let (c1, c2) = self.cards[1][j];
                        let d = den1[j];
                        if c1 == tc || c2 == tc || d <= 1e-12 {
                            sc.cfv1_tmp[j] = 0.0;
                        } else {
                            let dv = pred_row[b + bkt1[j] as usize] as f64;
                            let u_turn = eq1[j] * pot_net + pot_f * dv;
                            let net = if bf1 > 1.0 + 1e-9 {
                                let p_win = (u_turn * inv_pot).clamp(0.0, 1.0);
                                u_turn - inv1_f - (1.0 - p_win) * inv1_f * (bf1 - 1.0)
                            } else {
                                u_turn - inv1_f
                            };
                            sc.cfv1_tmp[j] = net * d;
                        }
                    }
                    let dst1 = &mut sc.leaf_cfv1[l];
                    for j in 0..n1 {
                        dst1[j] += sc.cfv1_tmp[j];
                    }
                    for twin in &g.twin_perms {
                        let perm = &twin[1];
                        for j in 0..n1 {
                            dst1[j] += sc.cfv1_tmp[perm[j] as usize];
                        }
                    }
                }
            }

            let mut guard = sum_mu.lock().unwrap();
            for &(l, _, _) in active_leaves {
                for i in 0..n0 {
                    guard.0[l][i] += sc.leaf_cfv0[l][i];
                }
                for j in 0..n1 {
                    guard.1[l][j] += sc.leaf_cfv1[l][j];
                }
            }
        });

        let (tot0, tot1) = sum_mu.into_inner().unwrap();
        let inv45 = 1.0 / 45.0;
        for l in 0..nl {
            for i in 0..n0 {
                out0[l][i] = (tot0[l][i] * inv45) as f32;
            }
            for j in 0..n1 {
                out1[l][j] = (tot1[l][j] * inv45) as f32;
            }
        }
        Some((out0, out1))
    }

    /// Evaluate ALL active `TurnLeaf` nodes simultaneously across all canonical `TurnGroup`s in
    /// parallel via exact 48-river checkdown + batched `TurnValueNet` inference.
    ///
    /// Returns `(leaf_cfv0, leaf_cfv1)` in exact Flop-root chip CFV units (already multiplied by
    /// `1 / 45` and symmetrized across any suit-isomorphic twin Turn cards).
    fn eval_turn_leaves_simultaneous(
        &self,
        leaf_r0: &[Vec<f32>],
        leaf_r1: &[Vec<f32>],
        net: &TurnValueNet,
        pool: &FlopPool,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let nl = self.leaves.len();
        let n0 = self.cards[0].len();
        let n1 = self.cards[1].len();
        let mut out0 = (0..nl).map(|_| vec![0.0f32; n0]).collect::<Vec<_>>();
        let mut out1 = (0..nl).map(|_| vec![0.0f32; n1]).collect::<Vec<_>>();
        if nl == 0 {
            return (out0, out1);
        }

        // Identify leaves with positive reach on at least one side (substitute init_weights on
        // the empty side so counterfactual EVs never freeze on unvisited Flop branches!).
        let mut active_leaves: Vec<(usize, bool, bool)> = Vec::with_capacity(nl);
        for l in 0..nl {
            let has0 = leaf_r0[l].iter().any(|&v| v > 1e-12);
            let has1 = leaf_r1[l].iter().any(|&v| v > 1e-12);
            if has0 || has1 {
                active_leaves.push((l, has0, has1));
            }
        }
        if active_leaves.is_empty() {
            return (out0, out1);
        }

        if let Some(gpu_cd) = self.gpu_cd.as_ref() {
            if let Some(res) = self.eval_turn_leaves_gpu(
                gpu_cd,
                &active_leaves,
                leaf_r0,
                leaf_r1,
                net,
                pool,
            ) {
                return res;
            }
        }

        let ng = self.turn_groups.len();
        let nt = pool.nt.min(ng.max(1));
        let chunk = (ng + nt - 1) / nt;
        let groups = &self.turn_groups;
        let b = net.num_buckets();
        let d_in = net.feat_dim();

        let sum_mu = Mutex::new((
            (0..nl).map(|_| vec![0.0f64; n0]).collect::<Vec<_>>(),
            (0..nl).map(|_| vec![0.0f64; n1]).collect::<Vec<_>>(),
        ));

        pool.execute(|tid, sc| {
            let start = tid * chunk;
            if start >= ng {
                return;
            }
            let end = (start + chunk).min(ng);
            let n_act = active_leaves.len();

            for &(l, _, _) in &active_leaves {
                sc.leaf_cfv0[l].fill(0.0);
                sc.leaf_cfv1[l].fill(0.0);
            }

            let mut valid_batch_idx = Vec::with_capacity(n_act);

            for g in &groups[start..end] {
                let tc = g.turn_card;

                // 1. Prepare Turn-card-filtered reaches and exact valid opponent denominators.
                for (ai, &(l, has0, has1)) in active_leaves.iter().enumerate() {
                    let src0: &[f32] = if has0 { &leaf_r0[l] } else { &self.init_weights[0] };
                    let src1: &[f32] = if has1 { &leaf_r1[l] } else { &self.init_weights[1] };
                    let r0 = &mut sc.r0_t[ai];
                    let r1 = &mut sc.r1_t[ai];
                    r0.copy_from_slice(src0);
                    r1.copy_from_slice(src1);
                    for (i, &(c1, c2)) in self.cards[0].iter().enumerate() {
                        if c1 == tc || c2 == tc {
                            r0[i] = 0.0;
                        }
                    }
                    for (j, &(c1, c2)) in self.cards[1].iter().enumerate() {
                        if c1 == tc || c2 == tc {
                            r1[j] = 0.0;
                        }
                    }
                    sc.den0[ai] = valid_opp_denom(0, r1, &self.cards, &self.same_opp);
                    sc.den1[ai] = valid_opp_denom(1, r0, &self.cards, &self.same_opp);
                    sc.acc0[ai].fill(0.0);
                    sc.acc1[ai].fill(0.0);
                }

                // 2. L1/L2-optimal 48-river checkdown sweep: single-pass merged OOP+IP sweep per table!
                for &rt_idx in &g.river_table_indices {
                    let tbl = &self.pair_tables[rt_idx as usize];
                    for ai in 0..n_act {
                        eval_pair_equity_both(
                            tbl,
                            &sc.r0_t[ai],
                            &sc.r1_t[ai],
                            &mut sc.acc0[ai],
                            &mut sc.acc1[ai],
                        );
                    }
                }

                // 3. Extract canonical Turn PBS features with dynamic live-equity x 4-class buckets.
                valid_batch_idx.clear();
                let inv44 = 1.0 / 44.0;
                let num_eq_bins = net.num_eq_bins();
                for (ai, &(l, _, _)) in active_leaves.iter().enumerate() {
                    let meta = &self.leaves[l];
                    for i in 0..n0 {
                        let d = sc.den0[ai][i];
                        let eq = if d > 1e-12 {
                            (sc.acc0[ai][i] * inv44 / d).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        sc.eq0[ai][i] = eq;
                        sc.bkt0[ai][i] = live_turn_bucket(eq, g.hand_class[0][i], num_eq_bins);
                    }
                    for j in 0..n1 {
                        let d = sc.den1[ai][j];
                        let eq = if d > 1e-12 {
                            (sc.acc1[ai][j] * inv44 / d).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        sc.eq1[ai][j] = eq;
                        sc.bkt1[ai][j] = live_turn_bucket(eq, g.hand_class[1][j], num_eq_bins);
                    }
                    let row = valid_batch_idx.len();
                    let ok = extract_turn_features(
                        b,
                        &g.board_tex,
                        meta.pot as f64,
                        meta.eff_rem as f64,
                        self.rake_pct,
                        self.rake_cap as f64,
                        &[&sc.bkt0[ai], &sc.bkt1[ai]],
                        &[&sc.r0_t[ai], &sc.r1_t[ai]],
                        &[&sc.den0[ai], &sc.den1[ai]],
                        &[&sc.eq0[ai], &sc.eq1[ai]],
                        &mut sc.x_batch[row * d_in..(row + 1) * d_in],
                    );
                    if ok {
                        valid_batch_idx.push((ai, l));
                    }
                }

                // 4. Batched AVX2+FMA TurnValueNet forward pass for all valid leaves on Turn `g`.
                let nb = valid_batch_idx.len();
                if nb == 0 {
                    continue;
                }
                net.forward_batch_with_ws(
                    &sc.x_batch[..nb * d_in],
                    nb,
                    &mut sc.pred_batch[..nb * 2 * b],
                    &mut sc.rake_batch[..nb],
                    &mut sc.ws,
                );

                // 5. Reconstruct exact per-combo Flop-root CFVs + symmetrize suit-isomorphic twins.
                for (row, &(ai, l)) in valid_batch_idx.iter().enumerate() {
                    let meta = &self.leaves[l];
                    let (_, has0, has1) = active_leaves[ai];
                    let pot_f = meta.pot as f64;
                    let pot_net = pot_f - self.rake_for_pot(pot_f);
                    let inv0_f = meta.inv[0] as f64;
                    let inv1_f = meta.inv[1] as f64;
                    let bf0 = self.bubble_factors[0];
                    let bf1 = self.bubble_factors[1];
                    let inv_pot = 1.0 / pot_net.max(1.0);
                    let pred_row = &sc.pred_batch[row * 2 * b..(row + 1) * 2 * b];

                    // OOP CFV against actual IP reach (`has1`; if IP had 0 reach, OOP CFV is 0!).
                    if has1 {
                        for i in 0..n0 {
                            let (c1, c2) = self.cards[0][i];
                            let d = sc.den0[ai][i];
                            if c1 == tc || c2 == tc || d <= 1e-12 {
                                sc.cfv0_tmp[i] = 0.0;
                            } else {
                                let dv = pred_row[sc.bkt0[ai][i] as usize] as f64;
                                let u_turn = sc.eq0[ai][i] * pot_net + pot_f * dv;
                                let net = if bf0 > 1.0 + 1e-9 {
                                    let p_win = (u_turn * inv_pot).clamp(0.0, 1.0);
                                    u_turn - inv0_f - (1.0 - p_win) * inv0_f * (bf0 - 1.0)
                                } else {
                                    u_turn - inv0_f
                                };
                                sc.cfv0_tmp[i] = net * d;
                            }
                        }
                        let dst0 = &mut sc.leaf_cfv0[l];
                        for i in 0..n0 {
                            dst0[i] += sc.cfv0_tmp[i];
                        }
                        for twin in &g.twin_perms {
                            let perm = &twin[0];
                            for i in 0..n0 {
                                dst0[i] += sc.cfv0_tmp[perm[i] as usize];
                            }
                        }
                    }

                    // IP CFV against actual OOP reach (`has0`).
                    if has0 {
                        for j in 0..n1 {
                            let (c1, c2) = self.cards[1][j];
                            let d = sc.den1[ai][j];
                            if c1 == tc || c2 == tc || d <= 1e-12 {
                                sc.cfv1_tmp[j] = 0.0;
                            } else {
                                let dv = pred_row[b + sc.bkt1[ai][j] as usize] as f64;
                                let u_turn = sc.eq1[ai][j] * pot_net + pot_f * dv;
                                let net = if bf1 > 1.0 + 1e-9 {
                                    let p_win = (u_turn * inv_pot).clamp(0.0, 1.0);
                                    u_turn - inv1_f - (1.0 - p_win) * inv1_f * (bf1 - 1.0)
                                } else {
                                    u_turn - inv1_f
                                };
                                sc.cfv1_tmp[j] = net * d;
                            }
                        }
                        let dst1 = &mut sc.leaf_cfv1[l];
                        for j in 0..n1 {
                            dst1[j] += sc.cfv1_tmp[j];
                        }
                        for twin in &g.twin_perms {
                            let perm = &twin[1];
                            for j in 0..n1 {
                                dst1[j] += sc.cfv1_tmp[perm[j] as usize];
                            }
                        }
                    }
                }
            }

            let mut guard = sum_mu.lock().unwrap();
            for &(l, _, _) in &active_leaves {
                for i in 0..n0 {
                    guard.0[l][i] += sc.leaf_cfv0[l][i];
                }
                for j in 0..n1 {
                    guard.1[l][j] += sc.leaf_cfv1[l][j];
                }
            }
        });

        let (tot0, tot1) = sum_mu.into_inner().unwrap();
        let inv45 = 1.0 / 45.0;
        for l in 0..nl {
            for i in 0..n0 {
                out0[l][i] = (tot0[l][i] * inv45) as f32;
            }
            for j in 0..n1 {
                out1[l][j] = (tot1[l][j] * inv45) as f32;
            }
        }
        (out0, out1)
    }

    /// Batched exact Flop all-in showdown CFV over all `C(49, 2) = 1,176` runouts (`1 / 990` exact
    /// card-removal denominator) for ALL active `TerminalShowdown` nodes simultaneously.
    fn eval_showdowns_simultaneous(
        &self,
        sd_r0: &[Vec<f32>],
        sd_r1: &[Vec<f32>],
        pool: &FlopPool,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let ns = self.showdowns.len();
        let n0 = self.cards[0].len();
        let n1 = self.cards[1].len();
        let mut out0 = (0..ns).map(|_| vec![0.0f32; n0]).collect::<Vec<_>>();
        let mut out1 = (0..ns).map(|_| vec![0.0f32; n1]).collect::<Vec<_>>();
        if ns == 0 {
            return (out0, out1);
        }
        let mut active: Vec<(usize, bool, bool)> = Vec::with_capacity(ns);
        for s in 0..ns {
            let h0 = sd_r0[s].iter().any(|&v| v > 1e-12);
            let h1 = sd_r1[s].iter().any(|&v| v > 1e-12);
            if h0 || h1 {
                active.push((s, h0, h1));
            }
        }
        if active.is_empty() {
            return (out0, out1);
        }
        let n_act = active.len();
        let n_tbl = self.pair_tables.len();
        let nt = pool.nt.min(n_tbl);
        let chunk = (n_tbl + nt - 1) / nt;
        let acc_mu = Mutex::new((
            (0..n_act).map(|_| vec![0.0f64; n0]).collect::<Vec<_>>(),
            (0..n_act).map(|_| vec![0.0f64; n1]).collect::<Vec<_>>(),
        ));
        pool.execute(|tid, _| {
            let start = tid * chunk;
            if start >= n_tbl {
                return;
            }
            let end = (start + chunk).min(n_tbl);
            let mut loc0 = (0..n_act).map(|_| vec![0.0f64; n0]).collect::<Vec<_>>();
            let mut loc1 = (0..n_act).map(|_| vec![0.0f64; n1]).collect::<Vec<_>>();
            for tbl in &self.pair_tables[start..end] {
                for (ai, &(s, _, _)) in active.iter().enumerate() {
                    eval_pair_equity_both(tbl, &sd_r0[s], &sd_r1[s], &mut loc0[ai], &mut loc1[ai]);
                }
            }
            let mut g = acc_mu.lock().unwrap();
            for ai in 0..n_act {
                for i in 0..n0 {
                    g.0[ai][i] += loc0[ai][i];
                }
                for j in 0..n1 {
                    g.1[ai][j] += loc1[ai][j];
                }
            }
        });
        let (tot0, tot1) = acc_mu.into_inner().unwrap();
        let inv990 = 1.0 / 990.0;
        for (ai, &(s, h0, h1)) in active.iter().enumerate() {
            let inv = self.showdowns[s];
            let pot = (self.starting_pot + inv[0] + inv[1]) as f64;
            let pot_net = pot - self.rake_for_pot(pot);
            if h1 {
                let den0 = valid_opp_denom(0, &sd_r1[s], &self.cards, &self.same_opp);
                let inv0 = inv[0] as f64;
                let bf0 = self.bubble_factors[0];
                for i in 0..n0 {
                    let eq_w = tot0[ai][i] * inv990;
                    out0[s][i] = (eq_w * (pot_net - inv0) - (den0[i] - eq_w) * inv0 * bf0) as f32;
                }
            }
            if h0 {
                let den1 = valid_opp_denom(1, &sd_r0[s], &self.cards, &self.same_opp);
                let inv1 = inv[1] as f64;
                let bf1 = self.bubble_factors[1];
                for j in 0..n1 {
                    let eq_w = tot1[ai][j] * inv990;
                    out1[s][j] = (eq_w * (pot_net - inv1) - (den1[j] - eq_w) * inv1 * bf1) as f32;
                }
            }
        }
        (out0, out1)
    }

    /// Bottom-up Flop CFR pass updating regrets and average strategies for `traverser` using
    /// already-evaluated simultaneous `leaf_cfv` and `sd_cfv` values.
    fn backward_cfr(
        &mut self,
        nid: u32,
        traverser: usize,
        r0: &[f32],
        r1: &[f32],
        node_strats: &[Vec<f32>],
        leaf_cfv: &[Vec<f32>],
        sd_cfv: &[Vec<f32>],
        avg_weight: f32,
        pos_d: f32,
        neg_d: f32,
    ) -> Vec<f32> {
        let n_trav = self.cards[traverser].len();
        match self.nodes[nid as usize] {
            FlopNode::TerminalFold { winner, inv } => {
                let pot = (self.starting_pot + inv[0] + inv[1]) as f64;
                let pot_net = pot - self.rake_for_pot(pot);
                let my_inv = inv[traverser] as f64;
                let pay = if winner as usize == traverser {
                    pot_net - my_inv
                } else {
                    -my_inv * self.bubble_factors[traverser]
                };
                let opp_r = if traverser == 0 { r1 } else { r0 };
                let mut ev = vec![0.0f32; n_trav];
                eval_fold_side(None, traverser, opp_r, &self.cards, &self.same_opp, pay, &mut ev);
                ev
            }
            FlopNode::TerminalShowdown { sd_idx, .. } => sd_cfv[sd_idx].clone(),
            FlopNode::TurnLeaf { leaf_idx, .. } => leaf_cfv[leaf_idx].clone(),
            FlopNode::Decision {
                player,
                num_actions,
                edges_offset,
                slot_offset,
                ..
            } => {
                let p = player as usize;
                let na = num_actions as usize;
                let np = self.cards[p].len();
                let strat = &node_strats[nid as usize];
                let kids: Vec<u32> =
                    self.children[edges_offset as usize..edges_offset as usize + na].to_vec();

                if p == traverser {
                    let my_r = if p == 0 { r0 } else { r1 };
                    if avg_weight > 0.0 {
                        let av = &mut self.avg_strat[slot_offset..slot_offset + np * na];
                        for i in 0..np {
                            let w = my_r[i] * avg_weight;
                            if w > 0.0 {
                                let base = i * na;
                                for a in 0..na {
                                    av[base + a] += w * strat[base + a];
                                }
                            }
                        }
                    }
                    let mut child_evs = Vec::with_capacity(na);
                    let mut next_r = vec![0.0f32; np];
                    for a in 0..na {
                        for i in 0..np {
                            next_r[i] = my_r[i] * strat[i * na + a];
                        }
                        let cev = if p == 0 {
                            self.backward_cfr(
                                kids[a], traverser, &next_r, r1, node_strats, leaf_cfv, sd_cfv,
                                avg_weight, pos_d, neg_d,
                            )
                        } else {
                            self.backward_cfr(
                                kids[a], traverser, r0, &next_r, node_strats, leaf_cfv, sd_cfv,
                                avg_weight, pos_d, neg_d,
                            )
                        };
                        child_evs.push(cev);
                    }
                    let mut node_ev = vec![0.0f32; np];
                    for a in 0..na {
                        let cev = &child_evs[a];
                        for i in 0..np {
                            node_ev[i] += strat[i * na + a] * cev[i];
                        }
                    }
                    let reg = &mut self.regrets[slot_offset..slot_offset + np * na];
                    for a in 0..na {
                        let cev = &child_evs[a];
                        for i in 0..np {
                            let idx = i * na + a;
                            let r = reg[idx];
                            let d = if r > 0.0 { r * pos_d } else { r * neg_d };
                            let v = d + (cev[i] - node_ev[i]);
                            reg[idx] = if neg_d == 0.0 && v < 0.0 { 0.0 } else { v };
                        }
                    }
                    node_ev
                } else {
                    let opp_r = if p == 0 { r0 } else { r1 };
                    let mut node_ev = vec![0.0f32; n_trav];
                    let mut next_r = vec![0.0f32; np];
                    for a in 0..na {
                        let mut any_pos = false;
                        for i in 0..np {
                            let nr = opp_r[i] * strat[i * na + a];
                            next_r[i] = nr;
                            if nr > 0.0 {
                                any_pos = true;
                            }
                        }
                        if !any_pos {
                            continue;
                        }
                        let cev = if p == 0 {
                            self.backward_cfr(
                                kids[a], traverser, &next_r, r1, node_strats, leaf_cfv, sd_cfv,
                                avg_weight, pos_d, neg_d,
                            )
                        } else {
                            self.backward_cfr(
                                kids[a], traverser, r0, &next_r, node_strats, leaf_cfv, sd_cfv,
                                avg_weight, pos_d, neg_d,
                            )
                        };
                        for i in 0..n_trav {
                            node_ev[i] += cev[i];
                        }
                    }
                    node_ev
                }
            }
        }
    }

    /// Evaluate exact equilibrium or best-response EV for `traverser` against opponent's average
    /// strategy using pre-evaluated average-strategy Turn-leaf & Showdown CFVs.
    fn eval_avg_tree(
        &self,
        nid: u32,
        traverser: usize,
        my_r: &[f32],
        opp_r: &[f32],
        node_strats: &[Vec<f32>],
        leaf_cfv: &[Vec<f32>],
        sd_cfv: &[Vec<f32>],
        best_response: bool,
        capture_target: Option<&mut (Vec<f32>, Vec<f32>, Vec<Vec<f32>>)>,
    ) -> Vec<f32> {
        let n_trav = self.cards[traverser].len();
        match self.nodes[nid as usize] {
            FlopNode::TerminalFold { winner, inv } => {
                let pot = (self.starting_pot + inv[0] + inv[1]) as f64;
                let pot_net = pot - self.rake_for_pot(pot);
                let my_inv = inv[traverser] as f64;
                let pay = if winner as usize == traverser {
                    pot_net - my_inv
                } else {
                    -my_inv * self.bubble_factors[traverser]
                };
                let mut ev = vec![0.0f32; n_trav];
                eval_fold_side(None, traverser, opp_r, &self.cards, &self.same_opp, pay, &mut ev);
                ev
            }
            FlopNode::TerminalShowdown { sd_idx, .. } => sd_cfv[sd_idx].clone(),
            FlopNode::TurnLeaf { leaf_idx, .. } => leaf_cfv[leaf_idx].clone(),
            FlopNode::Decision {
                player,
                num_actions,
                edges_offset,
                ..
            } => {
                let p = player as usize;
                let na = num_actions as usize;
                let np = self.cards[p].len();
                let strat = &node_strats[nid as usize];
                let kids = &self.children[edges_offset as usize..edges_offset as usize + na];

                if p == traverser {
                    let mut cap = capture_target;
                    let mut child_evs = Vec::with_capacity(na);
                    let mut next_my = vec![0.0f32; np];
                    for a in 0..na {
                        for i in 0..np {
                            next_my[i] = my_r[i] * strat[i * na + a];
                        }
                        let cev = self.eval_avg_tree(
                            kids[a],
                            traverser,
                            &next_my,
                            opp_r,
                            node_strats,
                            leaf_cfv,
                            sd_cfv,
                            best_response,
                            if nid == self.target_node { None } else { cap.as_deref_mut() },
                        );
                        child_evs.push(cev);
                    }
                    if nid == self.target_node {
                        if let Some(slot) = cap {
                            *slot = (my_r.to_vec(), opp_r.to_vec(), child_evs.clone());
                        }
                    }
                    let mut node_ev = vec![0.0f32; np];
                    if best_response {
                        for i in 0..np {
                            let mut best = f32::NEG_INFINITY;
                            for a in 0..na {
                                let v = child_evs[a][i];
                                if v > best {
                                    best = v;
                                }
                            }
                            node_ev[i] = best;
                        }
                    } else {
                        for a in 0..na {
                            let cev = &child_evs[a];
                            for i in 0..np {
                                node_ev[i] += strat[i * na + a] * cev[i];
                            }
                        }
                    }
                    node_ev
                } else {
                    let mut cap = capture_target;
                    let mut node_ev = vec![0.0f32; n_trav];
                    let mut next_r = vec![0.0f32; np];
                    for a in 0..na {
                        let mut any_pos = false;
                        for i in 0..np {
                            let nr = opp_r[i] * strat[i * na + a];
                            next_r[i] = nr;
                            if nr > 0.0 {
                                any_pos = true;
                            }
                        }
                        if !any_pos {
                            continue;
                        }
                        let cev = self.eval_avg_tree(
                            kids[a],
                            traverser,
                            my_r,
                            &next_r,
                            node_strats,
                            leaf_cfv,
                            sd_cfv,
                            best_response,
                            cap.as_deref_mut(),
                        );
                        for i in 0..n_trav {
                            node_ev[i] += cev[i];
                        }
                    }
                    node_ev
                }
            }
        }
    }

    /// Compute 1-street Flop Nash exploitability (% of starting pot) at the current average strategy.
    fn exploitability_pct(&self, r0: &[f32], r1: &[f32], net: &TurnValueNet, pool: &FlopPool) -> f64 {
        let den0 = valid_opp_denom(0, r1, &self.cards, &self.same_opp);
        let mut tot_pairs = 0.0f64;
        for (i, &w) in r0.iter().enumerate() {
            tot_pairs += (w as f64) * den0[i];
        }
        if tot_pairs <= 1e-12 || self.starting_pot <= 0 {
            return 0.0;
        }
        let mut node_strats = vec![Vec::new(); self.nodes.len()];
        let mut leaf_r0 = (0..self.leaves.len()).map(|_| vec![0.0f32; self.cards[0].len()]).collect::<Vec<_>>();
        let mut leaf_r1 = (0..self.leaves.len()).map(|_| vec![0.0f32; self.cards[1].len()]).collect::<Vec<_>>();
        let mut sd_r0 = (0..self.showdowns.len()).map(|_| vec![0.0f32; self.cards[0].len()]).collect::<Vec<_>>();
        let mut sd_r1 = (0..self.showdowns.len()).map(|_| vec![0.0f32; self.cards[1].len()]).collect::<Vec<_>>();
        self.push_reaches(
            0, r0, r1, true, &mut node_strats, &mut leaf_r0, &mut leaf_r1, &mut sd_r0, &mut sd_r1,
        );
        let (lcfv0, lcfv1) = self.eval_turn_leaves_simultaneous(&leaf_r0, &leaf_r1, net, pool);
        let (scfv0, scfv1) = self.eval_showdowns_simultaneous(&sd_r0, &sd_r1, pool);

        let br0 = self.eval_avg_tree(0, 0, r0, r1, &node_strats, &lcfv0, &scfv0, true, None);
        let br1 = self.eval_avg_tree(0, 1, r1, r0, &node_strats, &lcfv1, &scfv1, true, None);
        let eq0 = self.eval_avg_tree(0, 0, r0, r1, &node_strats, &lcfv0, &scfv0, false, None);
        let eq1 = self.eval_avg_tree(0, 1, r1, r0, &node_strats, &lcfv1, &scfv1, false, None);

        let mut s_br = 0.0f64;
        let mut s_eq = 0.0f64;
        for i in 0..r0.len() {
            let w = r0[i] as f64;
            s_br += w * (br0[i] as f64);
            s_eq += w * (eq0[i] as f64);
        }
        for j in 0..r1.len() {
            let w = r1[j] as f64;
            s_br += w * (br1[j] as f64);
            s_eq += w * (eq1[j] as f64);
        }
        let expl_chips = 0.5 * (s_br - s_eq).max(0.0) / tot_pairs;
        (expl_chips / (self.starting_pot as f64)) * 100.0
    }

    /// Match an observed action sequence against this solved tree without needing off-tree injection.
    pub(crate) fn try_match_path(&self, obs: &[ObservedAction]) -> Option<u32> {
        let mut nid = 0u32;
        for o in obs {
            let FlopNode::Decision {
                num_actions,
                edges_offset,
                ..
            } = self.nodes[nid as usize]
            else {
                return None;
            };
            let na = num_actions as usize;
            let acts = &self.actions[edges_offset as usize..edges_offset as usize + na];
            let kids = &self.children[edges_offset as usize..edges_offset as usize + na];
            let ai = match o.kind {
                ActionKind::Fold => acts.iter().position(|a| a.kind == ActionKind::Fold)?,
                ActionKind::Check => acts.iter().position(|a| a.kind == ActionKind::Check)?,
                ActionKind::Call => acts
                    .iter()
                    .position(|a| a.kind == ActionKind::Call || a.kind == ActionKind::AllIn)?,
                ActionKind::AllIn => acts.iter().position(|a| a.kind == ActionKind::AllIn)?,
                ActionKind::Bet | ActionKind::Raise => {
                    let (bi, best_act) = acts
                        .iter()
                        .enumerate()
                        .filter(|(_, a)| {
                            matches!(a.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn)
                        })
                        .min_by_key(|(_, a)| (a.amount - o.to_chips).abs())?;
                    let tol = (o.to_chips / 20).max(50);
                    if (best_act.amount - o.to_chips).abs() > tol {
                        return None;
                    }
                    bi
                }
            };
            nid = kids[ai];
        }
        Some(nid)
    }

    /// Replay `obs` from Flop root to obtain the exact open `FlopBuildState` if the street is
    /// still active (a decision node with remaining stacks); returns `None` on terminal/invalid.
    pub(crate) fn replay_obs_state(eff: i32, obs: &[ObservedAction]) -> Option<FlopBuildState> {
        if eff <= 0 {
            return None;
        }
        let mut st = FlopBuildState {
            inv: [0, 0],
            street_bet: [0, 0],
            high_bet: 0,
            last_raise_inc: CHIPS_PER_BB,
            num_raises: 0,
            acted_mask: 0,
            to_act: 0,
        };
        for o in obs {
            if o.kind == ActionKind::Fold {
                return None;
            }
            let p = st.to_act as usize;
            let rem = (eff - st.inv[p]).max(0);
            let max_to = st.street_bet[p] + rem;
            let act = match o.kind {
                ActionKind::Check => Action { kind: ActionKind::Check, amount: 0, pot_pct: 0.0 },
                ActionKind::Call => {
                    let call_to = st.high_bet.min(max_to);
                    let kind = if call_to >= max_to { ActionKind::AllIn } else { ActionKind::Call };
                    Action { kind, amount: call_to, pot_pct: 0.0 }
                }
                ActionKind::AllIn => Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 },
                ActionKind::Bet | ActionKind::Raise => {
                    let amt = o.to_chips.clamp(st.high_bet + 1, max_to);
                    let kind = if amt >= max_to {
                        ActionKind::AllIn
                    } else if st.high_bet == 0 {
                        ActionKind::Bet
                    } else {
                        ActionKind::Raise
                    };
                    Action { kind, amount: amt, pot_pct: 0.0 }
                }
                ActionKind::Fold => return None,
            };
            let mut nxt = Self::apply(&st, eff, act);
            let np = Self::street_continues(&nxt, eff)?;
            nxt.to_act = np;
            st = nxt;
        }
        Some(st)
    }

    /// Return true if the final observed action in `req.actions_so_far` already lies on the default
    /// menu at `parent_obs` (within 5% / 0.5bb tolerance) without needing off-tree injection.
    pub(crate) fn is_last_obs_on_menu(req: &SearchRequest) -> bool {
        let k = req.actions_so_far.len();
        if k == 0 {
            return true;
        }
        let eff = req.stacks_chips[0].min(req.stacks_chips[1]).max(0);
        let Some(parent_st) = Self::replay_obs_state(eff, &req.actions_so_far[..k - 1]) else {
            return true;
        };
        let last = &req.actions_so_far[k - 1];
        let acts = Self::legal_actions(
            &parent_st,
            eff,
            req.starting_pot_chips,
            &req.menu,
            req.allin_frac,
            req.allow_oop_donk,
            None,
        );
        match last.kind {
            ActionKind::Fold => acts.iter().any(|a| a.kind == ActionKind::Fold),
            ActionKind::Check => acts.iter().any(|a| a.kind == ActionKind::Check),
            ActionKind::Call => acts
                .iter()
                .any(|a| a.kind == ActionKind::Call || a.kind == ActionKind::AllIn),
            ActionKind::AllIn => acts.iter().any(|a| a.kind == ActionKind::AllIn),
            ActionKind::Bet | ActionKind::Raise => acts
                .iter()
                .filter(|a| matches!(a.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn))
                .any(|a| (a.amount - last.to_chips).abs() <= (last.to_chips / 20).max(50)),
        }
    }

    /// Fraction of the acting player's range taking the final observed edge in `obs`.
    pub(crate) fn last_edge_reach_frac(&self, obs: &[ObservedAction]) -> Option<f64> {
        let k = obs.len();
        if k == 0 {
            return None;
        }
        let mut reaches = [
            self.init_weights[0].iter().map(|&w| w as f64).collect::<Vec<f64>>(),
            self.init_weights[1].iter().map(|&w| w as f64).collect::<Vec<f64>>(),
        ];
        let mut nid = 0u32;
        for (step, o) in obs.iter().enumerate() {
            let FlopNode::Decision {
                player,
                num_actions,
                edges_offset,
                slot_offset,
                ..
            } = self.nodes[nid as usize]
            else {
                return None;
            };
            let p = player as usize;
            let na = num_actions as usize;
            let np = self.cards[p].len();
            let acts = &self.actions[edges_offset as usize..edges_offset as usize + na];
            let kids = &self.children[edges_offset as usize..edges_offset as usize + na];
            let ai = Self::match_obs(acts, o)?;
            let mut strat = vec![0.0f32; np * na];
            Self::avg_or_regret_strat(
                &self.avg_strat[slot_offset..slot_offset + np * na],
                &self.regrets[slot_offset..slot_offset + np * na],
                na,
                np,
                &mut strat,
            );
            let before_sum: f64 = reaches[p].iter().sum();
            let mut after_sum = 0.0f64;
            for li in 0..np {
                let v = reaches[p][li] * (strat[li * na + ai] as f64);
                reaches[p][li] = v;
                after_sum += v;
            }
            if step + 1 == k {
                return Some(if before_sum > 1e-12 { after_sum / before_sum } else { 0.0 });
            }
            nid = kids[ai];
        }
        None
    }

    /// Build a rooted Flop subgame starting at `init_st` reusing `base.pair_tables` with zero copy.
    fn build_rooted_from_base(
        base: &FlopDlGame,
        req: &SearchRequest,
        init_st: FlopBuildState,
        init_weights: [Vec<f32>; 2],
        obs_root_len: usize,
    ) -> Option<Self> {
        let mut combos = [
            Vec::with_capacity(base.combos[0].len()),
            Vec::with_capacity(base.combos[1].len()),
        ];
        let mut idx_map = [[u16::MAX; NUM_COMBOS]; 2];
        for p in 0..2 {
            for (li, &(cidx, _)) in base.combos[p].iter().enumerate() {
                idx_map[p][cidx as usize] = li as u16;
                combos[p].push((cidx, init_weights[p][li]));
            }
        }
        let bmask: u64 =
            (1u64 << base.board3[0]) | (1u64 << base.board3[1]) | (1u64 << base.board3[2]);
        let mut live_cards = [0u8; 49];
        let mut nl = 0usize;
        for c in 0..52u8 {
            if (bmask >> c) & 1 == 0 {
                live_cards[nl] = c;
                nl += 1;
            }
        }
        let turn_groups = Self::build_turn_groups(
            base.board3,
            &live_cards,
            &combos,
            &base.cards,
            &idx_map,
            true,
            req.num_threads.max(1),
        );

        struct RootBuilder<'a> {
            req: &'a SearchRequest,
            eff: i32,
            combo_counts: [usize; 2],
            nodes: Vec<FlopNode>,
            actions: Vec<Action>,
            children: Vec<u32>,
            leaves: Vec<TurnLeafMeta>,
            showdowns: Vec<[i32; 2]>,
            total_slots: usize,
        }
        impl<'a> RootBuilder<'a> {
            fn rec(&mut self, st: FlopBuildState) -> u32 {
                let acts = FlopDlGame::legal_actions(
                    &st,
                    self.eff,
                    self.req.starting_pot_chips,
                    &self.req.menu,
                    self.req.allin_frac,
                    self.req.allow_oop_donk,
                    None,
                );
                let na = acts.len() as u8;
                let nid = self.nodes.len() as u32;
                let p = st.to_act as usize;
                let slot_off = self.total_slots;
                self.total_slots += self.combo_counts[p] * (na as usize);
                let edges_off = self.actions.len() as u32;
                self.actions.extend_from_slice(&acts);
                self.children.resize(self.children.len() + acts.len(), 0);
                self.nodes.push(FlopNode::Decision {
                    player: st.to_act,
                    num_actions: na,
                    edges_offset: edges_off,
                    slot_offset: slot_off,
                    pot: self.req.starting_pot_chips + st.inv[0] + st.inv[1],
                });
                for (ai, &act) in acts.iter().enumerate() {
                    let cid = if act.kind == ActionKind::Fold {
                        let id = self.nodes.len() as u32;
                        self.nodes.push(FlopNode::TerminalFold {
                            winner: 1 - st.to_act,
                            inv: st.inv,
                        });
                        id
                    } else {
                        let mut nxt = FlopDlGame::apply(&st, self.eff, act);
                        if let Some(np) = FlopDlGame::street_continues(&nxt, self.eff) {
                            nxt.to_act = np;
                            self.rec(nxt)
                        } else if nxt.inv[0] >= self.eff || nxt.inv[1] >= self.eff {
                            let sd_idx = self.showdowns.len();
                            self.showdowns.push(nxt.inv);
                            let id = self.nodes.len() as u32;
                            self.nodes.push(FlopNode::TerminalShowdown { sd_idx, inv: nxt.inv });
                            id
                        } else {
                            let leaf_idx = self.leaves.len();
                            let pot = self.req.starting_pot_chips + nxt.inv[0] + nxt.inv[1];
                            let eff_rem = (self.eff - nxt.inv[0].max(nxt.inv[1])).max(0);
                            self.leaves.push(TurnLeafMeta {
                                inv: nxt.inv,
                                pot,
                                eff_rem,
                                was_raised: nxt.num_raises >= 2,
                            });
                            let id = self.nodes.len() as u32;
                            self.nodes.push(FlopNode::TurnLeaf {
                                leaf_idx,
                                inv: nxt.inv,
                                pot,
                                eff_rem,
                            });
                            id
                        }
                    };
                    self.children[edges_off as usize + ai] = cid;
                }
                nid
            }
        }

        let mut rb = RootBuilder {
            req,
            eff: base.eff_stack,
            combo_counts: [base.cards[0].len(), base.cards[1].len()],
            nodes: Vec::with_capacity(32),
            actions: Vec::with_capacity(96),
            children: Vec::with_capacity(96),
            leaves: Vec::with_capacity(8),
            showdowns: Vec::with_capacity(4),
            total_slots: 0,
        };
        rb.rec(init_st);

        let gpu_cd = if base.gpu_cd.is_some()
            && turn_groups.len() == base.turn_groups.len()
            && turn_groups
                .iter()
                .zip(base.turn_groups.iter())
                .all(|(a, b)| a.turn_card == b.turn_card)
        {
            base.gpu_cd.as_ref().map(Arc::clone)
        } else {
            Self::build_gpu_checkdown(
                &base.pair_tables,
                &live_cards,
                &turn_groups,
                base.cards[0].len(),
                base.cards[1].len(),
            )
        };

        Some(Self {
            board3: base.board3,
            starting_pot: base.starting_pot,
            eff_stack: base.eff_stack,
            rake_pct: base.rake_pct,
            rake_cap: base.rake_cap,
            bubble_factors: base.bubble_factors,
            combos,
            cards: base.cards.clone(),
            init_weights,
            same_opp: base.same_opp.clone(),
            nodes: rb.nodes,
            actions: rb.actions,
            children: rb.children,
            leaves: rb.leaves,
            showdowns: rb.showdowns,
            target_node: 0,
            regrets: vec![0.0; rb.total_slots],
            avg_strat: vec![0.0; rb.total_slots],
            pair_tables: Arc::clone(&base.pair_tables),
            gpu_cd,
            turn_groups,
            iterations: 0,
            last_exploit: None,
            converged: false,
            safe_opp_reach: None,
            root_obs_len: obs_root_len,
            is_safe_resolved: true,
        })
    }

    /// Extract exact Reach-Safe context `(hero_reach, opp_prior, v_alt_cfv)` right BEFORE
    /// `acting_opp` took the final observed action (at the end of `parent_obs`).
    fn extract_safe_context(
        &self,
        parent_obs: &[ObservedAction],
        acting_opp: usize,
        net: &TurnValueNet,
        num_threads: usize,
    ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let hero = 1 - acting_opp;
        let mut reaches = [
            self.init_weights[0].iter().map(|&w| w as f64).collect::<Vec<f64>>(),
            self.init_weights[1].iter().map(|&w| w as f64).collect::<Vec<f64>>(),
        ];
        let mut opp_acted_before = false;
        let mut nid = 0u32;

        for o in parent_obs {
            let FlopNode::Decision {
                player,
                num_actions,
                edges_offset,
                slot_offset,
                ..
            } = self.nodes[nid as usize]
            else {
                return None;
            };
            let p = player as usize;
            if p == acting_opp {
                opp_acted_before = true;
            }
            let na = num_actions as usize;
            let np = self.cards[p].len();
            let acts = &self.actions[edges_offset as usize..edges_offset as usize + na];
            let kids = &self.children[edges_offset as usize..edges_offset as usize + na];
            let ai = Self::match_obs(acts, o)?;
            let mut strat = vec![0.0f32; np * na];
            Self::avg_or_regret_strat(
                &self.avg_strat[slot_offset..slot_offset + np * na],
                &self.regrets[slot_offset..slot_offset + np * na],
                na,
                np,
                &mut strat,
            );
            let before_sum: f64 = reaches[p].iter().sum();
            let mut next_r = vec![0.0f64; np];
            let mut after_sum = 0.0f64;
            for li in 0..np {
                let v = reaches[p][li] * (strat[li * na + ai] as f64);
                next_r[li] = v;
                after_sum += v;
            }
            if p == hero {
                if before_sum > 1e-12 && after_sum / before_sum >= 1e-4 {
                    reaches[p] = next_r;
                } else {
                    soft_carry_update(&mut reaches[p], &next_r, before_sum, after_sum);
                }
            } else {
                soft_carry_update(&mut reaches[p], &next_r, before_sum, after_sum);
            }
            nid = kids[ai];
        }

        match self.nodes[nid as usize] {
            FlopNode::Decision { player, .. } if player as usize == acting_opp => {}
            _ => return None,
        }

        let norm_vec = |src: &[f64], fallback: &[f32]| -> Vec<f32> {
            let mx = src.iter().copied().fold(0.0f64, f64::max);
            if mx > 1e-12 {
                src.iter().map(|&v| (v / mx) as f32).collect()
            } else {
                let fmx = fallback.iter().copied().fold(0.0f32, f32::max).max(1e-12);
                fallback.iter().map(|&v| v / fmx).collect()
            }
        };
        let hero_reach = norm_vec(&reaches[hero], &self.init_weights[hero]);
        let mut opp_prior = norm_vec(&reaches[acting_opp], &self.init_weights[acting_opp]);
        if !opp_acted_before {
            let fmx = self.init_weights[acting_opp].iter().copied().fold(0.0f32, f32::max).max(1e-12);
            opp_prior = self.init_weights[acting_opp].iter().map(|&v| v / fmx).collect();
        }

        let (r0_p, r1_p): (&[f32], &[f32]) = if acting_opp == 0 {
            (&opp_prior, &hero_reach)
        } else {
            (&hero_reach, &opp_prior)
        };
        let mut node_strats = vec![Vec::new(); self.nodes.len()];
        let mut leaf_r0 = (0..self.leaves.len()).map(|_| vec![0.0f32; self.cards[0].len()]).collect::<Vec<_>>();
        let mut leaf_r1 = (0..self.leaves.len()).map(|_| vec![0.0f32; self.cards[1].len()]).collect::<Vec<_>>();
        let mut sd_r0 = (0..self.showdowns.len()).map(|_| vec![0.0f32; self.cards[0].len()]).collect::<Vec<_>>();
        let mut sd_r1 = (0..self.showdowns.len()).map(|_| vec![0.0f32; self.cards[1].len()]).collect::<Vec<_>>();
        self.push_reaches(
            nid, r0_p, r1_p, true, &mut node_strats, &mut leaf_r0, &mut leaf_r1, &mut sd_r0, &mut sd_r1,
        );
        let pool = FlopPool::new(
            num_threads.max(1),
            self.leaves.len(),
            self.cards[0].len(),
            self.cards[1].len(),
            net.num_buckets(),
            net.feat_dim(),
        );
        let (l0, l1) = self.eval_turn_leaves_simultaneous(&leaf_r0, &leaf_r1, net, &pool);
        let (s0, s1) = self.eval_showdowns_simultaneous(&sd_r0, &sd_r1, &pool);
        let lcfv = if acting_opp == 0 { &l0 } else { &l1 };
        let scfv = if acting_opp == 0 { &s0 } else { &s1 };
        let v_alt_cfv = self.eval_avg_tree(
            nid, acting_opp, &opp_prior, &hero_reach, &node_strats, lcfv, scfv, true, None,
        );
        Some((hero_reach, opp_prior, v_alt_cfv))
    }

    /// Solve a HU Flop subgame rooted directly at `obs_root = &req.actions_so_far[..obs_root_len]`
    /// using **Reach-Safe / Maxmargin Subgame Re-solving** (Brown & Sandholm 2017) backed by `TurnValueNet`.
    /// Dramatically faster (2-4 Turn leaves vs 12-19) and provably safe vs off-tree Villain Flop XRs & 3-bets!
    pub(crate) fn solve_reach_safe_subgame(
        base: &FlopDlGame,
        req: &SearchRequest,
        net: &TurnValueNet,
        obs_root_len: usize,
        budget_secs: f64,
    ) -> Option<(FlopDlGame, SearchResult)> {
        if obs_root_len == 0 || obs_root_len > req.actions_so_far.len() {
            return None;
        }
        let t0 = Instant::now();
        let obs_root = &req.actions_so_far[..obs_root_len];
        let init_st = Self::replay_obs_state(base.eff_stack, obs_root)?;
        let hero = init_st.to_act as usize;
        let opp = 1 - hero;
        let pot_norm = (base.starting_pot + 2 * init_st.inv[0].min(init_st.inv[1]))
            .max(base.starting_pot)
            .max(1) as f64;

        let (hero_reach, opp_prior, v_alt_cfv) =
            base.extract_safe_context(&obs_root[..obs_root_len - 1], opp, net, req.num_threads)?;

        let init_weights = if hero == 0 {
            [hero_reach.clone(), opp_prior.clone()]
        } else {
            [opp_prior.clone(), hero_reach.clone()]
        };
        let mut game = Self::build_rooted_from_base(base, req, init_st, init_weights, obs_root_len)?;

        let n_opp = game.cards[opp].len();
        let hero_denom = valid_opp_denom(opp, &hero_reach, &game.cards, &game.same_opp);
        let opp_prior_sum: f64 = opp_prior.iter().map(|&w| w as f64).sum();
        if opp_prior_sum <= 1e-12 {
            return None;
        }

        let pool = FlopPool::new(
            req.num_threads.max(1),
            game.leaves.len(),
            game.cards[0].len(),
            game.cards[1].len(),
            net.num_buckets(),
            net.feat_dim(),
        );
        let max_iters: u64 = if req.max_iterations > 0 { req.max_iterations } else { 360 };
        let target_pct = req.target_exploit_pct.unwrap_or(TARGET_FLOP_EXPLOIT_PCT).max(1e-4);
        let check_every: u64 = 30;
        let warmup_iters: u64 = 5;

        let mut node_strats = vec![Vec::new(); game.nodes.len()];
        let mut leaf_r0 = (0..game.leaves.len()).map(|_| vec![0.0f32; game.cards[0].len()]).collect::<Vec<_>>();
        let mut leaf_r1 = (0..game.leaves.len()).map(|_| vec![0.0f32; game.cards[1].len()]).collect::<Vec<_>>();
        let mut sd_r0 = (0..game.showdowns.len()).map(|_| vec![0.0f32; game.cards[0].len()]).collect::<Vec<_>>();
        let mut sd_r1 = (0..game.showdowns.len()).map(|_| vec![0.0f32; game.cards[1].len()]).collect::<Vec<_>>();

        let mut gadget_reg = vec![[0.0f32; 2]; n_opp];
        let mut gadget_avg = vec![[0.0f32; 2]; n_opp];
        let mut p_enter = vec![0.5f32; n_opp];
        let mut r_opp_enter = vec![0.0f32; n_opp];
        let mut v_alt_shift: f64 = 0.0;
        let mut shift_locked = false;
        let mut avg_start_iter: u64 = warmup_iters;

        let mut iters_done = 0u64;
        let mut last_exploit: Option<f64> = None;
        let mut converged = false;

        for it in 1..=max_iters {
            if crate::search::is_search_cancelled() {
                return None;
            }
            let tf = it as f64;
            let ta = tf.powf(1.5);
            let pos_d = (ta / (ta + 1.0)) as f32;
            let neg_d = 0.5f32;
            let w = if it > avg_start_iter {
                ((it - avg_start_iter) as f32).powi(3)
            } else {
                0.0
            };

            let mut enter_sum = 0.0f64;
            for o in 0..n_opp {
                let r_out = gadget_reg[o][0].max(0.0);
                let r_in = gadget_reg[o][1].max(0.0);
                let pe = if r_out + r_in > 0.0 { r_in / (r_out + r_in) } else { 0.5 };
                p_enter[o] = pe;
                let re = opp_prior[o] * pe;
                r_opp_enter[o] = re;
                enter_sum += re as f64;
            }
            if enter_sum <= 1e-8 * opp_prior_sum {
                for o in 0..n_opp {
                    p_enter[o] = 0.5;
                    r_opp_enter[o] = opp_prior[o] * 0.5;
                }
            }

            let (r0_cur, r1_cur): (&[f32], &[f32]) = if hero == 0 {
                (&hero_reach, &r_opp_enter)
            } else {
                (&r_opp_enter, &hero_reach)
            };
            // Alternating DCFR+ (matching ExactHuGame::solve_reach_safe_subgame):
            // 1) Hero traverses & updates regrets against Opponent's current entering range.
            game.push_reaches(
                0, r0_cur, r1_cur, false, &mut node_strats, &mut leaf_r0, &mut leaf_r1, &mut sd_r0, &mut sd_r1,
            );
            let (lcfv0_h, lcfv1_h) = game.eval_turn_leaves_simultaneous(&leaf_r0, &leaf_r1, net, &pool);
            let (scfv0_h, scfv1_h) = game.eval_showdowns_simultaneous(&sd_r0, &sd_r1, &pool);
            if hero == 0 {
                game.backward_cfr(0, 0, r0_cur, r1_cur, &node_strats, &lcfv0_h, &scfv0_h, w, pos_d, neg_d);
            } else {
                game.backward_cfr(0, 1, r0_cur, r1_cur, &node_strats, &lcfv1_h, &scfv1_h, w, pos_d, neg_d);
            }
            // 2) Re-push reaches with Hero's UPDATED strategy so Opponent + Gadget see Hero's new response!
            game.push_reaches(
                0, r0_cur, r1_cur, false, &mut node_strats, &mut leaf_r0, &mut leaf_r1, &mut sd_r0, &mut sd_r1,
            );
            let (lcfv0_o, lcfv1_o) = game.eval_turn_leaves_simultaneous(&leaf_r0, &leaf_r1, net, &pool);
            let (scfv0_o, scfv1_o) = game.eval_showdowns_simultaneous(&sd_r0, &sd_r1, &pool);
            let ev_enter = if opp == 0 {
                game.backward_cfr(0, 0, r0_cur, r1_cur, &node_strats, &lcfv0_o, &scfv0_o, w, pos_d, neg_d)
            } else {
                game.backward_cfr(0, 1, r0_cur, r1_cur, &node_strats, &lcfv1_o, &scfv1_o, w, pos_d, neg_d)
            };

            let mut max_gap = f64::NEG_INFINITY;
            for o in 0..n_opp {
                if opp_prior[o] > 1e-7 && hero_denom[o] > 1e-12 {
                    let g = (ev_enter[o] as f64 - v_alt_cfv[o] as f64) / hero_denom[o];
                    if g > max_gap {
                        max_gap = g;
                    }
                }
            }
            if !shift_locked && it <= 50 && max_gap.is_finite() {
                if v_alt_shift < 0.0 && max_gap > 0.002 * pot_norm {
                    v_alt_shift = 0.0;
                    shift_locked = true;
                    avg_start_iter = it;
                    game.avg_strat.fill(0.0);
                    for g in &mut gadget_avg { *g = [0.0, 0.0]; }
                    for g in &mut gadget_reg { *g = [0.0, 0.0]; }
                } else if v_alt_shift == 0.0
                    && it >= 12
                    && it <= 24
                    && enter_sum < 0.02 * opp_prior_sum
                    && max_gap < -0.002 * pot_norm
                {
                    v_alt_shift = (max_gap - 0.005 * pot_norm).min(0.0);
                    avg_start_iter = it;
                    game.avg_strat.fill(0.0);
                    for g in &mut gadget_avg { *g = [0.0, 0.0]; }
                    for g in &mut gadget_reg { *g = [0.0, 0.0]; }
                }
            }

            for o in 0..n_opp {
                let pe = p_enter[o];
                let po = 1.0 - pe;
                let v_out = v_alt_cfv[o] + (v_alt_shift * hero_denom[o]) as f32;
                let v_in = ev_enter[o];
                let v_node = po * v_out + pe * v_in;
                let r0 = gadget_reg[o][0];
                gadget_reg[o][0] = (if r0 > 0.0 { r0 * pos_d } else { r0 * neg_d }) + (v_out - v_node);
                let r1 = gadget_reg[o][1];
                gadget_reg[o][1] = (if r1 > 0.0 { r1 * pos_d } else { r1 * neg_d }) + (v_in - v_node);
                if w > 0.0 && opp_prior[o] > 0.0 {
                    let ww = opp_prior[o] * w;
                    gadget_avg[o][0] += ww * po;
                    gadget_avg[o][1] += ww * pe;
                }
            }
            iters_done = it;

            if it >= check_every && (it % check_every == 0) {
                let mut r_opp_cur = vec![0.0f32; n_opp];
                for o in 0..n_opp {
                    let s0 = gadget_avg[o][0].max(0.0);
                    let s1 = gadget_avg[o][1].max(0.0);
                    let pe_avg = if s0 + s1 > 0.0 { s1 / (s0 + s1) } else { p_enter[o] };
                    r_opp_cur[o] = opp_prior[o] * pe_avg;
                }
                let (a0, a1): (&[f32], &[f32]) = if hero == 0 {
                    (&hero_reach, &r_opp_cur)
                } else {
                    (&r_opp_cur, &hero_reach)
                };
                game.push_reaches(
                    0, a0, a1, true, &mut node_strats, &mut leaf_r0, &mut leaf_r1, &mut sd_r0, &mut sd_r1,
                );
                let (la0, la1) = game.eval_turn_leaves_simultaneous(&leaf_r0, &leaf_r1, net, &pool);
                let (sa0, sa1) = game.eval_showdowns_simultaneous(&sd_r0, &sd_r1, &pool);
                let (l_hero, l_opp) = if hero == 0 { (&la0, &la1) } else { (&la1, &la0) };
                let (s_hero, s_opp) = if hero == 0 { (&sa0, &sa1) } else { (&sa1, &sa0) };

                let br_opp = game.eval_avg_tree(0, opp, &opp_prior, &hero_reach, &node_strats, l_opp, s_opp, true, None);
                let eq_opp = game.eval_avg_tree(0, opp, &opp_prior, &hero_reach, &node_strats, l_opp, s_opp, false, None);
                let br_hero = game.eval_avg_tree(0, hero, &hero_reach, &r_opp_cur, &node_strats, l_hero, s_hero, true, None);
                let eq_hero = game.eval_avg_tree(0, hero, &hero_reach, &r_opp_cur, &node_strats, l_hero, s_hero, false, None);

                let mut opp_gap_sum = 0.0f64;
                let mut opp_excess_sum = 0.0f64;
                let mut tot_pairs = 0.0f64;
                let mut enter_pairs = 0.0f64;
                for o in 0..n_opp {
                    let w_o = opp_prior[o] as f64;
                    if w_o <= 0.0 || hero_denom[o] <= 1e-12 {
                        continue;
                    }
                    tot_pairs += w_o * hero_denom[o];
                    enter_pairs += (r_opp_cur[o] as f64) * hero_denom[o];
                    let v_out = (v_alt_cfv[o] as f64) + v_alt_shift * hero_denom[o];
                    let pe_avg = if opp_prior[o] > 0.0 { (r_opp_cur[o] / opp_prior[o]) as f64 } else { 0.0 };
                    let br_g = v_out.max(br_opp[o] as f64);
                    let eq_g = (1.0 - pe_avg) * v_out + pe_avg * (eq_opp[o] as f64);
                    opp_gap_sum += w_o * (br_g - eq_g).max(0.0);
                    let excess = (br_opp[o] as f64) - (v_alt_cfv[o] as f64);
                    if excess > 0.0 {
                        opp_excess_sum += w_o * excess;
                    }
                }
                let mut hero_gap_sum = 0.0f64;
                for h in 0..hero_reach.len() {
                    let w_h = hero_reach[h] as f64;
                    if w_h > 0.0 {
                        hero_gap_sum += w_h * ((br_hero[h] as f64) - (eq_hero[h] as f64)).max(0.0);
                    }
                }
                let opp_expl = if tot_pairs > 1e-12 { (opp_gap_sum / tot_pairs) / pot_norm * 100.0 } else { 0.0 };
                let hero_expl = if enter_pairs > 1e-9 * tot_pairs.max(1e-12) {
                    (hero_gap_sum / enter_pairs) / pot_norm * 100.0
                } else {
                    100.0
                };
                let gadget_expl = 0.5 * (opp_expl + hero_expl);
                let _ = opp_excess_sum;
                last_exploit = Some(gadget_expl);
                let min_iters = (avg_start_iter + 60).min(max_iters);
                if gadget_expl <= target_pct && it >= min_iters {
                    converged = true;
                    break;
                }
            }

            if req.max_iterations == 0 && t0.elapsed().as_secs_f64() >= budget_secs * 0.90 {
                break;
            }
        }

        let mut r_opp_avg = vec![0.0f32; n_opp];
        let mut r_avg_sum = 0.0f64;
        for o in 0..n_opp {
            let s0 = gadget_avg[o][0].max(0.0);
            let s1 = gadget_avg[o][1].max(0.0);
            let pe_avg = if s0 + s1 > 0.0 { s1 / (s0 + s1) } else { p_enter[o] };
            let v = opp_prior[o] * pe_avg;
            r_opp_avg[o] = v;
            r_avg_sum += v as f64;
        }
        if r_avg_sum <= 1e-8 * opp_prior_sum {
            r_opp_avg = opp_prior.clone();
        } else {
            let mx = r_opp_avg.iter().copied().fold(0.0f32, f32::max).max(1e-12);
            for v in &mut r_opp_avg {
                *v /= mx;
            }
        }

        game.iterations = iters_done;
        game.last_exploit = last_exploit;
        game.converged = converged;
        game.safe_opp_reach = Some(r_opp_avg);

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let res = game.extract_result(req, net, 0, elapsed_ms, false, Some(&pool));
        Some((game, res))
    }

    fn compute_carry_ranges(&self, obs: &[ObservedAction]) -> (bool, Vec<Vec<(String, f32)>>) {
        let mut carry: [Vec<f64>; 2] = [
            self.init_weights[0].iter().map(|&w| w as f64).collect(),
            self.init_weights[1].iter().map(|&w| w as f64).collect(),
        ];
        if self.is_safe_resolved {
            if let Some(ref sr) = self.safe_opp_reach {
                let root_p = match self.nodes.first() {
                    Some(FlopNode::Decision { player, .. }) => *player as usize,
                    _ => 0,
                };
                let opp = 1 - root_p;
                if sr.len() == carry[opp].len() {
                    for i in 0..sr.len() {
                        carry[opp][i] = sr[i] as f64;
                    }
                }
            }
        }
        let mut nid = 0u32;
        let walk_obs = if self.root_obs_len <= obs.len() {
            &obs[self.root_obs_len..]
        } else {
            &[]
        };
        for o in walk_obs {
            if let FlopNode::Decision {
                player,
                num_actions,
                edges_offset,
                slot_offset,
                ..
            } = self.nodes[nid as usize]
            {
                let p = player as usize;
                let na = num_actions as usize;
                let np = self.cards[p].len();
                let acts = &self.actions[edges_offset as usize..edges_offset as usize + na];
                let kids = &self.children[edges_offset as usize..edges_offset as usize + na];
                let Some(ai) = Self::match_obs(acts, o) else {
                    break;
                };
                let mut strat = vec![0.0f32; np * na];
                Self::avg_or_regret_strat(
                    &self.avg_strat[slot_offset..slot_offset + np * na],
                    &self.regrets[slot_offset..slot_offset + np * na],
                    na,
                    np,
                    &mut strat,
                );
                let mut before = 0.0f64;
                let mut after = 0.0f64;
                let mut next_r = vec![0.0f64; np];
                for i in 0..np {
                    before += carry[p][i];
                    let v = carry[p][i] * (strat[i * na + ai] as f64);
                    next_r[i] = v;
                    after += v;
                }
                soft_carry_update(&mut carry[p], &next_r, before, after);
                nid = kids[ai];
            } else {
                break;
            }
        }
        let street_ended = !matches!(self.nodes[nid as usize], FlopNode::Decision { .. });
        let mut out = Vec::with_capacity(2);
        for p in 0..2 {
            let max_w = carry[p].iter().copied().fold(0.0f64, f64::max).max(1e-12);
            let mut v = Vec::new();
            for (li, &(c1, c2)) in self.cards[p].iter().enumerate() {
                let norm = (carry[p][li] / max_w) as f32;
                if norm > 1e-4 {
                    v.push((format_combo(c1, c2), norm));
                }
            }
            out.push(v);
        }
        (street_ended, out)
    }

    pub(crate) fn extract_carry_only(&self, obs: &[ObservedAction], elapsed_ms: f64) -> SearchResult {
        let (street_ended, carry_ranges) = self.compute_carry_ranges(obs);
        SearchResult {
            iterations: self.iterations,
            elapsed_ms,
            num_nodes: self.nodes.len(),
            num_leaves: self.leaves.len(),
            target_player: None,
            street_ended,
            exploit_pct: self.last_exploit,
            cache_hit: true,
            actions: Vec::new(),
            range_freqs: Vec::new(),
            hero_freqs: None,
            hero_evs_bb: None,
            combos: Vec::new(),
            carry_ranges,
        }
    }

    pub(crate) fn extract_result(
        &mut self,
        req: &SearchRequest,
        net: &TurnValueNet,
        matched_nid: u32,
        elapsed_ms: f64,
        cache_hit: bool,
        pool_opt: Option<&FlopPool>,
    ) -> SearchResult {
        self.target_node = matched_nid;
        let mut target_player = None;
        let mut actions = Vec::new();
        let mut range_freqs = Vec::new();
        let mut hero_freqs = None;
        let mut hero_evs_bb = None;
        let mut combos_out = Vec::new();

        if let FlopNode::Decision {
            player,
            num_actions,
            edges_offset,
            slot_offset,
            pot,
        } = self.nodes[matched_nid as usize]
        {
            let p = player as usize;
            let na = num_actions as usize;
            let np = self.cards[p].len();
            target_player = Some(p);
            actions = self.actions[edges_offset as usize..edges_offset as usize + na].to_vec();

            let mut strat = vec![0.0f32; np * na];
            Self::avg_or_regret_strat(
                &self.avg_strat[slot_offset..slot_offset + np * na],
                &self.regrets[slot_offset..slot_offset + np * na],
                na,
                np,
                &mut strat,
            );

            let root_p = match self.nodes.first() {
                Some(FlopNode::Decision { player, .. }) => *player as usize,
                _ => 0,
            };
            let opp_of_root = 1 - root_p;
            let r0_init: &[f32] = if self.is_safe_resolved && 0 == opp_of_root {
                self.safe_opp_reach.as_deref().unwrap_or(&self.init_weights[0])
            } else {
                &self.init_weights[0]
            };
            let r1_init: &[f32] = if self.is_safe_resolved && 1 == opp_of_root {
                self.safe_opp_reach.as_deref().unwrap_or(&self.init_weights[1])
            } else {
                &self.init_weights[1]
            };

            let mut node_strats = vec![Vec::new(); self.nodes.len()];
            let mut leaf_r0 = (0..self.leaves.len()).map(|_| vec![0.0f32; self.cards[0].len()]).collect::<Vec<_>>();
            let mut leaf_r1 = (0..self.leaves.len()).map(|_| vec![0.0f32; self.cards[1].len()]).collect::<Vec<_>>();
            let mut sd_r0 = (0..self.showdowns.len()).map(|_| vec![0.0f32; self.cards[0].len()]).collect::<Vec<_>>();
            let mut sd_r1 = (0..self.showdowns.len()).map(|_| vec![0.0f32; self.cards[1].len()]).collect::<Vec<_>>();
            self.push_reaches(
                0, r0_init, r1_init, true, &mut node_strats, &mut leaf_r0, &mut leaf_r1, &mut sd_r0, &mut sd_r1,
            );

            let mut captured = (Vec::new(), Vec::new(), Vec::new());
            let my_init = if p == 0 { r0_init } else { r1_init };
            let opp_init = if p == 0 { r1_init } else { r0_init };
            if let Some(pool) = pool_opt {
                let (l0, l1) = self.eval_turn_leaves_simultaneous(&leaf_r0, &leaf_r1, net, pool);
                let (s0, s1) = self.eval_showdowns_simultaneous(&sd_r0, &sd_r1, pool);
                let lcfv = if p == 0 { &l0 } else { &l1 };
                let scfv = if p == 0 { &s0 } else { &s1 };
                self.eval_avg_tree(
                    0, p, my_init, opp_init, &node_strats, lcfv, scfv, false, Some(&mut captured),
                );
            } else {
                let tmp_pool = FlopPool::new(
                    req.num_threads.max(1),
                    self.leaves.len(),
                    self.cards[0].len(),
                    self.cards[1].len(),
                    net.num_buckets(),
                    net.feat_dim(),
                );
                let (l0, l1) = self.eval_turn_leaves_simultaneous(&leaf_r0, &leaf_r1, net, &tmp_pool);
                let (s0, s1) = self.eval_showdowns_simultaneous(&sd_r0, &sd_r1, &tmp_pool);
                let lcfv = if p == 0 { &l0 } else { &l1 };
                let scfv = if p == 0 { &s0 } else { &s1 };
                self.eval_avg_tree(
                    0, p, my_init, opp_init, &node_strats, lcfv, scfv, false, Some(&mut captured),
                );
            }

            let (my_reach, opp_reach, child_cfvs) = captured;
            let denom = if opp_reach.len() == self.cards[1 - p].len() {
                valid_opp_denom(p, &opp_reach, &self.cards, &self.same_opp)
            } else {
                vec![0.0; np]
            };

            let node_pot_bb = (pot.max(self.starting_pot) as f64) / (CHIPS_PER_BB as f64);
            let well_converged = self.last_exploit.unwrap_or(99.0) <= 1.5;
            let opp_init_sum: f64 = opp_init.iter().map(|&v| v as f64).sum::<f64>().max(1e-12);
            let opp_cur_sum: f64 = opp_reach.iter().map(|&v| v as f64).sum::<f64>();
            let opp_rel_reach = (opp_cur_sum / opp_init_sum).clamp(0.0, 1.0);

            range_freqs = vec![0.0f64; na];
            let mut tot_w = 0.0f64;

            for (li, &(cidx, init_w)) in self.combos[p].iter().enumerate() {
                let mut evs = vec![0.0f64; na];
                let d = denom[li];
                let has_evs = d > 1e-12 && child_cfvs.len() == na;
                if has_evs {
                    for a in 0..na {
                        evs[a] = (child_cfvs[a][li] as f64 / d) / (CHIPS_PER_BB as f64);
                    }
                }
                let rw = if li < my_reach.len() { my_reach[li] as f64 } else { init_w as f64 };
                let rel_reach = if init_w > 1e-6 { rw / (init_w as f64) } else { 0.0 };
                let min_rel_reach = rel_reach.min(opp_rel_reach);

                let mut probs: Vec<f64> = if min_rel_reach < 0.015 {
                    let base = slot_offset + li * na;
                    let rslice = &self.regrets[base..base + na];
                    let rsum: f64 = rslice.iter().map(|&v| if v > 0.0 { v as f64 } else { 0.0 }).sum();
                    if rsum > 0.0 {
                        rslice
                            .iter()
                            .map(|&v| if v > 0.0 { (v as f64) / rsum } else { 0.0 })
                            .collect()
                    } else {
                        (0..na).map(|a| strat[li * na + a] as f64).collect()
                    }
                } else {
                    (0..na).map(|a| strat[li * na + a] as f64).collect()
                };

                if has_evs && na > 1 {
                    let best_ev = evs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut keep_sum = 0.0f64;
                    let mut pruned = false;
                    if !self.is_safe_resolved && (well_converged || opp_rel_reach < 0.04) {
                        let ev_tol = if min_rel_reach < 0.05 {
                            (0.02 * node_pot_bb).max(0.25)
                        } else {
                            (0.08 * node_pot_bb).max(1.0)
                        };
                        for a in 0..na {
                            if best_ev - evs[a] > ev_tol {
                                if probs[a] > 0.0 {
                                    probs[a] = 0.0;
                                    pruned = true;
                                }
                            } else {
                                keep_sum += probs[a];
                            }
                        }
                    } else if self.is_safe_resolved {
                        // On Reach-Safe Flop nodes, preserve MDF Fold/Call defense while pruning
                        // grossly dominated aggressive Raise/AllIn blunders.
                        let agg_tol = (0.12 * node_pot_bb).max(2.0);
                        for a in 0..na {
                            let is_agg = matches!(actions[a].kind, ActionKind::Raise | ActionKind::AllIn);
                            if is_agg && best_ev - evs[a] > agg_tol {
                                if probs[a] > 0.0 {
                                    probs[a] = 0.0;
                                    pruned = true;
                                }
                            } else {
                                keep_sum += probs[a];
                            }
                        }
                    }
                    if pruned {
                        if keep_sum > 1e-12 {
                            for p_a in &mut probs {
                                *p_a /= keep_sum;
                            }
                        } else {
                            let best_a = (0..na)
                                .max_by(|&a, &b| evs[a].partial_cmp(&evs[b]).unwrap_or(std::cmp::Ordering::Equal))
                                .unwrap_or(0);
                            probs.fill(0.0);
                            probs[best_a] = 1.0;
                        }
                    }
                }

                for a in 0..na {
                    range_freqs[a] += rw * probs[a];
                }
                tot_w += rw;

                let (c1, c2) = combo_cards(cidx as usize);
                if req.hero_combo == Some(cidx) && req.hero_player.map_or(true, |hp| hp == p) {
                    hero_freqs = Some(probs.clone());
                    hero_evs_bb = Some(evs.clone());
                }
                combos_out.push((format_combo(c1, c2), init_w, probs, evs));
            }
            if tot_w > 0.0 {
                for f in &mut range_freqs {
                    *f /= tot_w;
                }
            }
        }

        let (street_ended, carry_ranges) = self.compute_carry_ranges(&req.actions_so_far);
        SearchResult {
            iterations: self.iterations,
            elapsed_ms,
            num_nodes: self.nodes.len(),
            num_leaves: self.leaves.len(),
            target_player,
            street_ended,
            exploit_pct: self.last_exploit,
            cache_hit,
            actions,
            range_freqs,
            hero_freqs,
            hero_evs_bb,
            combos: combos_out,
            carry_ranges,
        }
    }

    /// Warm-continue DCFR+ directly on this solved tree's existing `regrets` and `avg_strat`
    /// without rebuilding `pair_tables` or `turn_groups` (used on cache hits whose initial root
    /// solve had not yet converged below `0.5%` exploitability).
    pub(crate) fn continue_solve(
        &mut self,
        req: &SearchRequest,
        net: &TurnValueNet,
        budget_secs: f64,
    ) {
        if self.converged || self.is_safe_resolved {
            return;
        }
        let t0 = Instant::now();
        let nt = req.num_threads.max(1);
        let target_exploit_pct = req.target_exploit_pct.unwrap_or(TARGET_FLOP_EXPLOIT_PCT).max(1e-4);
        let max_total: u64 = 240;
        let check_every: u64 = 30;
        let warmup_iters: u64 = 5;

        let pool = FlopPool::new(
            nt,
            self.leaves.len(),
            self.cards[0].len(),
            self.cards[1].len(),
            net.num_buckets(),
            net.feat_dim(),
        );
        let r0 = self.init_weights[0].clone();
        let r1 = self.init_weights[1].clone();
        let mut node_strats = vec![Vec::new(); self.nodes.len()];
        let mut leaf_r0 = (0..self.leaves.len()).map(|_| vec![0.0f32; self.cards[0].len()]).collect::<Vec<_>>();
        let mut leaf_r1 = (0..self.leaves.len()).map(|_| vec![0.0f32; self.cards[1].len()]).collect::<Vec<_>>();
        let mut sd_r0 = (0..self.showdowns.len()).map(|_| vec![0.0f32; self.cards[0].len()]).collect::<Vec<_>>();
        let mut sd_r1 = (0..self.showdowns.len()).map(|_| vec![0.0f32; self.cards[1].len()]).collect::<Vec<_>>();

        let start_it = self.iterations + 1;
        for it in start_it..=max_total {
            if crate::search::is_search_cancelled() {
                break;
            }
            let tf = it as f64;
            let ta = tf.powf(1.5);
            let pos_d = (ta / (ta + 1.0)) as f32;
            let neg_d = 0.5f32;
            let w = if it > warmup_iters {
                ((it - warmup_iters) as f32).powi(3)
            } else {
                0.0
            };
            self.push_reaches(
                0, &r0, &r1, false, &mut node_strats, &mut leaf_r0, &mut leaf_r1, &mut sd_r0, &mut sd_r1,
            );
            let (lcfv0, lcfv1) = self.eval_turn_leaves_simultaneous(&leaf_r0, &leaf_r1, net, &pool);
            let (scfv0, scfv1) = self.eval_showdowns_simultaneous(&sd_r0, &sd_r1, &pool);
            self.backward_cfr(0, 0, &r0, &r1, &node_strats, &lcfv0, &scfv0, w, pos_d, neg_d);
            self.backward_cfr(0, 1, &r0, &r1, &node_strats, &lcfv1, &scfv1, w, pos_d, neg_d);
            self.iterations = it;

            if it % check_every == 0 {
                let exp = self.exploitability_pct(&r0, &r1, net, &pool);
                self.last_exploit = Some(exp);
                if exp <= target_exploit_pct && it >= 80 {
                    self.converged = true;
                    break;
                }
            }
            if t0.elapsed().as_secs_f64() >= budget_secs * 0.90 {
                break;
            }
        }
        if !self.converged && !crate::search::is_search_cancelled() {
            let exp = self.exploitability_pct(&r0, &r1, net, &pool);
            self.last_exploit = Some(exp);
            if exp <= target_exploit_pct {
                self.converged = true;
            }
        }
    }
}

/// Solve an HU Flop (`2` players, `3` board cards) via exact 1-street unabstracted DCFR+ backed
/// by `TurnValueNet`. Returns `(FlopDlGame, SearchResult)` for solved-tree caching.
pub(crate) fn solve_flop_dl_game(
    req: &SearchRequest,
    net: &TurnValueNet,
) -> Option<(FlopDlGame, SearchResult)> {
    solve_flop_dl_game_opts(req, net, true)
}

pub(crate) fn solve_flop_dl_game_opts(
    req: &SearchRequest,
    net: &TurnValueNet,
    use_iso: bool,
) -> Option<(FlopDlGame, SearchResult)> {
    init_tables();
    let t0 = Instant::now();
    let mut game = FlopDlGame::build_with_options(req, use_iso, None)?;
    let nt = req.num_threads.max(1);
    let budget_secs = (req.time_budget_ms as f64 / 1000.0).max(0.25);
    let max_iters: u64 = if req.max_iterations > 0 {
        req.max_iterations
    } else {
        240
    };
    let target_exploit_pct = req.target_exploit_pct.unwrap_or(TARGET_FLOP_EXPLOIT_PCT).max(1e-4);
    let check_every: u64 = 40;
    let warmup_iters: u64 = 5;

    let pool = FlopPool::new(
        nt,
        game.leaves.len(),
        game.cards[0].len(),
        game.cards[1].len(),
        net.num_buckets(),
        net.feat_dim(),
    );

    let r0 = game.init_weights[0].clone();
    let r1 = game.init_weights[1].clone();
    let mut node_strats = vec![Vec::new(); game.nodes.len()];
    let mut leaf_r0 = (0..game.leaves.len()).map(|_| vec![0.0f32; game.cards[0].len()]).collect::<Vec<_>>();
    let mut leaf_r1 = (0..game.leaves.len()).map(|_| vec![0.0f32; game.cards[1].len()]).collect::<Vec<_>>();
    let mut sd_r0 = (0..game.showdowns.len()).map(|_| vec![0.0f32; game.cards[0].len()]).collect::<Vec<_>>();
    let mut sd_r1 = (0..game.showdowns.len()).map(|_| vec![0.0f32; game.cards[1].len()]).collect::<Vec<_>>();

    let mut iters_done = 0u64;
    let mut last_exploit = None;
    let mut converged = false;

    for it in 1..=max_iters {
        if crate::search::is_search_cancelled() {
            break;
        }
        let tf = it as f64;
        let ta = tf.powf(1.5);
        let pos_d = (ta / (ta + 1.0)) as f32;
        let neg_d = 0.5f32;
        let w = if it > warmup_iters {
            ((it - warmup_iters) as f32).powi(3)
        } else {
            0.0
        };

        // 1. Push both players' current reaches down the Flop tree to all Turn & Showdown leaves.
        game.push_reaches(
            0, &r0, &r1, false, &mut node_strats, &mut leaf_r0, &mut leaf_r1, &mut sd_r0, &mut sd_r1,
        );

        // 2. Evaluate all Turn leaves & All-in Showdowns simultaneously in parallel.
        let (lcfv0, lcfv1) = game.eval_turn_leaves_simultaneous(&leaf_r0, &leaf_r1, net, &pool);
        let (scfv0, scfv1) = game.eval_showdowns_simultaneous(&sd_r0, &sd_r1, &pool);

        // 3. Bottom-up Flop DCFR+ updates for OOP and IP.
        game.backward_cfr(0, 0, &r0, &r1, &node_strats, &lcfv0, &scfv0, w, pos_d, neg_d);
        game.backward_cfr(0, 1, &r0, &r1, &node_strats, &lcfv1, &scfv1, w, pos_d, neg_d);
        iters_done = it;

        if it >= check_every && (it % check_every == 0) {
            let exp = game.exploitability_pct(&r0, &r1, net, &pool);
            last_exploit = Some(exp);
            if exp <= target_exploit_pct && it >= 80 {
                converged = true;
                break;
            }
        }
        if req.max_iterations == 0 && t0.elapsed().as_secs_f64() >= budget_secs * 0.90 {
            break;
        }
    }
    if crate::search::is_search_cancelled() {
        return None;
    }
    if last_exploit.is_none() {
        let exp = game.exploitability_pct(&r0, &r1, net, &pool);
        last_exploit = Some(exp);
        if exp <= target_exploit_pct {
            converged = true;
        }
    }

    game.iterations = iters_done;
    game.last_exploit = last_exploit;
    game.converged = converged;

    let target = game.target_node;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let res = game.extract_result(req, net, target, elapsed_ms, false, Some(&pool));
    Some((game, res))
}

/// Extracted Flop->Turn equilibrium PBS leaf for ReBeL self-play data generation.
pub(crate) struct RebelTurnLeaf {
    pub pot_chips: i32,
    pub eff_chips: i32,
    pub ranges: [Vec<(u16, f32)>; 2],
    pub is_aggressive: bool,
    pub was_raised: bool,
    pub pair_mass_frac: f64,
}

/// Run a fast 1-thread `flop_dl` DCFR+ solve using `net` and extract all active Turn PBS leaves
/// (`x-x`, `x-b-c`, `x-b-r-c`, `b-c`, `b-r-c`, etc.) for ReBeL self-play Turn training!
pub(crate) fn extract_rebel_turn_leaves(
    req: &SearchRequest,
    net: &TurnValueNet,
    iters: u64,
    use_avg: bool,
) -> Vec<RebelTurnLeaf> {
    init_tables();
    let Some(mut game) = FlopDlGame::build_with_options(req, true, None) else {
        return Vec::new();
    };
    let pool = FlopPool::new(
        1,
        game.leaves.len(),
        game.cards[0].len(),
        game.cards[1].len(),
        net.num_buckets(),
        net.feat_dim(),
    );
    let r0 = game.init_weights[0].clone();
    let r1 = game.init_weights[1].clone();
    let mut node_strats = vec![Vec::new(); game.nodes.len()];
    let mut leaf_r0 = (0..game.leaves.len())
        .map(|_| vec![0.0f32; game.cards[0].len()])
        .collect::<Vec<_>>();
    let mut leaf_r1 = (0..game.leaves.len())
        .map(|_| vec![0.0f32; game.cards[1].len()])
        .collect::<Vec<_>>();
    let mut sd_r0 = (0..game.showdowns.len())
        .map(|_| vec![0.0f32; game.cards[0].len()])
        .collect::<Vec<_>>();
    let mut sd_r1 = (0..game.showdowns.len())
        .map(|_| vec![0.0f32; game.cards[1].len()])
        .collect::<Vec<_>>();

    let warmup_iters = 5u64;
    for it in 1..=iters.max(1) {
        let tf = it as f64;
        let ta = tf.powf(1.5);
        let pos_d = (ta / (ta + 1.0)) as f32;
        let neg_d = 0.5f32;
        let w = if it > warmup_iters {
            ((it - warmup_iters) as f32).powi(3)
        } else {
            0.0
        };
        game.push_reaches(
            0, &r0, &r1, false, &mut node_strats, &mut leaf_r0, &mut leaf_r1, &mut sd_r0, &mut sd_r1,
        );
        let (lcfv0, lcfv1) = game.eval_turn_leaves_simultaneous(&leaf_r0, &leaf_r1, net, &pool);
        let (scfv0, scfv1) = game.eval_showdowns_simultaneous(&sd_r0, &sd_r1, &pool);
        game.backward_cfr(0, 0, &r0, &r1, &node_strats, &lcfv0, &scfv0, w, pos_d, neg_d);
        game.backward_cfr(0, 1, &r0, &r1, &node_strats, &lcfv1, &scfv1, w, pos_d, neg_d);
    }

    game.push_reaches(
        0, &r0, &r1, use_avg, &mut node_strats, &mut leaf_r0, &mut leaf_r1, &mut sd_r0, &mut sd_r1,
    );

    let init0_sum: f64 = r0.iter().map(|&v| v as f64).sum::<f64>().max(1e-12);
    let init1_sum: f64 = r1.iter().map(|&v| v as f64).sum::<f64>().max(1e-12);
    let mut out = Vec::with_capacity(game.leaves.len());
    for (li, meta) in game.leaves.iter().enumerate() {
        if meta.eff_rem <= 0 || meta.pot <= 0 {
            continue;
        }
        let s0: f64 = leaf_r0[li].iter().map(|&v| v as f64).sum();
        let s1: f64 = leaf_r1[li].iter().map(|&v| v as f64).sum();
        let f0 = s0 / init0_sum;
        let f1 = s1 / init1_sum;
        let min_mass = if meta.was_raised { 0.002 } else { 0.004 };
        if f0 < min_mass || f1 < min_mass {
            continue;
        }
        // Normalize max weight to 1.0 and keep combos down to 5e-4 relative so counterfactual
        // low-reach hands stay inside the exact Turn subgame!
        let max0 = leaf_r0[li].iter().copied().fold(0.0f32, f32::max);
        let max1 = leaf_r1[li].iter().copied().fold(0.0f32, f32::max);
        if max0 <= 1e-9 || max1 <= 1e-9 {
            continue;
        }
        let mut rng0 = Vec::new();
        for (i, &(cidx, _)) in game.combos[0].iter().enumerate() {
            let nw = leaf_r0[li][i] / max0;
            if nw > 5e-4 {
                rng0.push((cidx, nw));
            }
        }
        let mut rng1 = Vec::new();
        for (j, &(cidx, _)) in game.combos[1].iter().enumerate() {
            let nw = leaf_r1[li][j] / max1;
            if nw > 5e-4 {
                rng1.push((cidx, nw));
            }
        }
        if rng0.len() < 8 || rng1.len() < 8 {
            continue;
        }
        out.push(RebelTurnLeaf {
            pot_chips: meta.pot,
            eff_chips: meta.eff_rem,
            ranges: [rng0, rng1],
            is_aggressive: meta.was_raised || meta.pot >= game.starting_pot * 2,
            was_raised: meta.was_raised,
            pair_mass_frac: f0 * f1,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Json;

    fn make_dummy_turn_net(num_eq_bins: usize) -> TurnValueNet {
        TurnValueNet::new_random(num_eq_bins, 32, 2, 20261206)
    }

    #[test]
    fn test_flop_dl_suit_iso_matches_exact_49_turns() {
        let net = make_dummy_turn_net(16);
        // Two-tone flop Kh9h4c (d & s are isomorphic) and monotone flop Jh8h3h (c, d, s isomorphic)!
        for board in ["Kh9h4c", "Jh8h3h", "KsKd5h"] {
            let j_str = format!(
                r#"{{
                    "board": "{}",
                    "starting_pot_bb": 10.0,
                    "stacks_bb": [95.0, 95.0],
                    "ranges": ["AA,KK,QQ,JJ,TT,AKs,AQs,KQs,QJs,JTs,T9s", "AA,KK,QQ,JJ,AKs,AQs,AJs,KQs,QJs,98s,87s"],
                    "allow_oop_donk": false,
                    "max_iterations": 25,
                    "num_threads": 2
                }}"#,
                board
            );
            let req = SearchRequest::from_json(&Json::parse(&j_str).unwrap()).unwrap();
            let (g_iso, r_iso) = solve_flop_dl_game_opts(&req, &net, true).unwrap();
            let (g_full, r_full) = solve_flop_dl_game_opts(&req, &net, false).unwrap();
            assert!(
                g_iso.turn_groups.len() < 49,
                "expected < 49 unique turn groups on {}, got {}",
                board,
                g_iso.turn_groups.len()
            );
            assert_eq!(g_full.turn_groups.len(), 49);
            assert_eq!(r_iso.range_freqs.len(), r_full.range_freqs.len());
            for (a, (&f1, &f2)) in r_iso.range_freqs.iter().zip(r_full.range_freqs.iter()).enumerate() {
                assert!(
                    (f1 - f2).abs() < 1e-4,
                    "board {} action {} freq mismatch: iso={} full={}",
                    board, a, f1, f2
                );
            }
            for (c1, c2) in r_iso.combos.iter().zip(r_full.combos.iter()) {
                assert_eq!(c1.0, c2.0);
                for (e1, e2) in c1.3.iter().zip(c2.3.iter()) {
                    assert!(
                        (e1 - e2).abs() < 1e-2,
                        "board {} combo {} EV mismatch: iso={} full={}",
                        board, c1.0, e1, e2
                    );
                }
            }
        }
    }

    #[test]
    fn test_flop_dl_converges_and_carry_ranges_valid() {
        let net = make_dummy_turn_net(24);
        let j = Json::parse(
            r#"{
                "board": "AhQh2c",
                "starting_pot_bb": 5.5,
                "stacks_bb": [197.25, 197.25],
                "ranges": [
                    "QQ,JJ,TT,99,88,77,AQs,AJs,ATs,KQs,QJs,JTs,T9s,98s,87s",
                    "AA,KK,QQ,JJ,TT,AKs,AQs,AJs,KQs,KJs,QJs,JTs,T9s,AKo,AQo"
                ],
                "allow_oop_donk": false,
                "actions": [{"kind": "check"}],
                "hero_player": 1,
                "hero_combo": "AsKs",
                "max_iterations": 120,
                "num_threads": 4
            }"#,
        )
        .unwrap();
        let req = SearchRequest::from_json(&j).unwrap();
        let (mut game, res) = solve_flop_dl_game(&req, &net).unwrap();
        assert_eq!(res.target_player, Some(1));
        assert!(!res.street_ended);
        assert!(res.hero_freqs.is_some());
        assert!(res.hero_evs_bb.is_some());
        let expl = res.exploit_pct.unwrap_or(99.0);
        assert!(expl < 0.5, "Flop DL exploitability too high: {:.3}%", expl);
        assert_eq!(res.carry_ranges.len(), 2);
        assert!(!res.carry_ranges[0].is_empty() && !res.carry_ranges[1].is_empty());

        // Verify cache path match for follow-up action on the same Flop!
        let mut req2 = req.clone();
        req2.actions_so_far.push(ObservedAction {
            kind: ActionKind::Check,
            to_chips: 0,
        });
        let nid2 = game.try_match_path(&req2.actions_so_far).unwrap();
        let res2 = game.extract_result(&req2, &net, nid2, 0.5, true, None);
        assert!(res2.street_ended);
        assert_eq!(res2.carry_ranges.len(), 2);
    }

    #[test]
    fn test_flop_dl_reach_safe_vs_offtree_xr_and_parent_cache() {
        // Use exact zero-sum checkdown TurnValueNet so the test verifies strict mathematical
        // Reach-Safe / Maxmargin convergence (<0.5%) without random untrained-net non-zero-sum bias.
        let net = TurnValueNet::new_zero(24, 32, 2);
        let mut cache = crate::search::SearchCache::new(4);
        // Step 1: Hero IP solves Flop facing OOP check (root tree cached with max_raises=2).
        let j1 = Json::parse(
            r#"{
                "board": "Kd6cTd",
                "starting_pot_bb": 4.5,
                "stacks_bb": [197.75, 197.75],
                "ranges": [
                    "KK,TT,66,KQs,KJs,KTs,K9s,QJs,JTs,T9s,98s,AdQd,AdJd,8d7d,7d5d",
                    "AA,KK,QQ,JJ,TT,66,AKs,AQs,KQs,KJs,Kc6d,QJs,JTs,T9s,AdQd,AdJd,72o"
                ],
                "allow_oop_donk": false,
                "actions": [{"kind": "check"}],
                "hero_player": 1,
                "hero_combo": "Kc6d",
                "safe_resolve": true,
                "max_iterations": 240,
                "num_threads": 4
            }"#,
        )
        .unwrap();
        let req1 = SearchRequest::from_json(&j1).unwrap();
        let res1 = crate::search::run_search_cached_with_net(&req1, None, Some(&net), &mut cache);
        assert_eq!(res1.target_player, Some(1));
        assert!(res1.hero_freqs.is_some());

        // Step 2: Hero bets 1.13bb (25%, on-menu!) and OOP makes a massive off-tree 40bb check-raise
        // (max_raises dynamically becomes 3!). Must reuse cached parent Flop tree via
        // `matches_parent`, run Reach-Safe subgame cleanly (<0.8% exploit), and defend near MDF!
        let j2 = Json::parse(
            r#"{
                "board": "Kd6cTd",
                "starting_pot_bb": 4.5,
                "stacks_bb": [197.75, 197.75],
                "ranges": [
                    "KK,TT,66,KQs,KJs,KTs,K9s,QJs,JTs,T9s,98s,AdQd,AdJd,8d7d,7d5d",
                    "AA,KK,QQ,JJ,TT,66,AKs,AQs,KQs,KJs,Kc6d,QJs,JTs,T9s,AdQd,AdJd,72o"
                ],
                "allow_oop_donk": false,
                "actions": [
                    {"kind": "check"},
                    {"kind": "bet", "to_bb": 1.13},
                    {"kind": "raise", "to_bb": 40.0}
                ],
                "hero_player": 1,
                "hero_combo": "Kc6d",
                "safe_resolve": true,
                "max_iterations": 240,
                "num_threads": 4
            }"#,
        )
        .unwrap();
        let req2 = SearchRequest::from_json(&j2).unwrap();
        assert_eq!(req2.menu.max_raises, 3);
        let res2 = crate::search::run_search_cached_with_net(&req2, None, Some(&net), &mut cache);
        assert_eq!(res2.target_player, Some(1));
        assert!(res2.hero_freqs.is_some());
        assert!(res2.actions.iter().any(|a| a.kind == ActionKind::Call));
        assert!(res2.actions.iter().any(|a| a.kind == ActionKind::Raise));
        let expl2 = res2.exploit_pct.unwrap_or(99.0);
        assert!(expl2 < 0.5, "Reach-Safe Flop XR gadget exploitability too high: {:.3}%", expl2);
        let fold_idx = res2.actions.iter().position(|a| a.kind == ActionKind::Fold).expect("fold");
        let defend_freq = 1.0 - res2.range_freqs[fold_idx];
        let mdf = 6.76 / (6.76 + 40.0);
        assert!(
            defend_freq >= mdf * 0.90,
            "Reach-Safe Flop XR must defend near/above MDF ({:.3}); got {:.4}",
            mdf, defend_freq
        );
        // Carry extraction after Hero calls 40.0bb should hit safe_flop_entries in <20ms!
        let mut req3 = req2.clone();
        req3.actions_so_far.push(ObservedAction { kind: ActionKind::Call, to_chips: 4000 });
        req3.carry_only = true;
        let res3 = crate::search::run_search_cached_with_net(&req3, None, Some(&net), &mut cache);
        assert!(res3.cache_hit);
        assert!(res3.street_ended);
        assert_eq!(res3.carry_ranges.len(), 2);
    }

    #[test]
    fn test_flop_dl_gpu_matches_cpu_exact() {
        if !crate::cuda_gpu::cuda_available() {
            return;
        }
        use crate::json::Json;
        let mut net_gpu = TurnValueNet::new_random(10, 128, 2, 20261207);
        assert!(net_gpu.enable_gpu());
        let net_cpu = TurnValueNet::new_random(10, 128, 2, 20261207);

        let j = Json::parse(
            r#"{
                "board": "Kd6cTd",
                "starting_pot_bb": 6.0,
                "stacks_bb": [100.0, 100.0],
                "ranges": [
                    "KK,TT,66,AKs,AQs,KQs,KJs,KTs,QJs,JTs,T9s,98s,AdQd,AdJd,8d7d",
                    "AA,KK,QQ,JJ,TT,66,AKs,AQs,KQs,KJs,QJs,JTs,T9s,AdQd,AdJd,72o"
                ],
                "allow_oop_donk": true,
                "max_iterations": 20,
                "num_threads": 4
            }"#,
        )
        .unwrap();
        let req = SearchRequest::from_json(&j).unwrap();
        let mut g_gpu = FlopDlGame::build_with_options(&req, true, None).expect("gpu game");
        assert!(g_gpu.gpu_cd.is_some());
        let mut g_cpu = FlopDlGame::build_with_options(&req, true, None).expect("cpu game");
        g_cpu.gpu_cd = None;

        // Compare single-iteration leaf CFVs directly between GPU and CPU paths!
        let nl = g_gpu.leaves.len();
        let leaf_r0 = vec![g_gpu.init_weights[0].clone(); nl];
        let leaf_r1 = vec![g_gpu.init_weights[1].clone(); nl];
        let pool_gpu = FlopPool::new(4, nl, g_gpu.cards[0].len(), g_gpu.cards[1].len(), net_gpu.num_buckets(), net_gpu.feat_dim());
        let pool_cpu = FlopPool::new(4, nl, g_cpu.cards[0].len(), g_cpu.cards[1].len(), net_cpu.num_buckets(), net_cpu.feat_dim());
        let (gpu0, gpu1) = g_gpu.eval_turn_leaves_simultaneous(&leaf_r0, &leaf_r1, &net_gpu, &pool_gpu);
        let (cpu0, cpu1) = g_cpu.eval_turn_leaves_simultaneous(&leaf_r0, &leaf_r1, &net_cpu, &pool_cpu);
        let mut max_rel = 0.0f32;
        for l in 0..nl {
            for (a, b) in gpu0[l].iter().zip(cpu0[l].iter()) {
                let denom = a.abs().max(b.abs()).max(10.0);
                max_rel = max_rel.max((a - b).abs() / denom);
            }
            for (a, b) in gpu1[l].iter().zip(cpu1[l].iter()) {
                let denom = a.abs().max(b.abs()).max(10.0);
                max_rel = max_rel.max((a - b).abs() / denom);
            }
        }
        assert!(
            max_rel < 5e-4,
            "GPU vs CPU Flop leaf CFV mismatch: max_rel={}",
            max_rel
        );

        // Also compare solved 20-iter strategy frequencies!
        let mut r0_g = g_gpu.init_weights[0].clone();
        let mut r1_g = g_gpu.init_weights[1].clone();
        let mut ns_g = vec![Vec::new(); g_gpu.nodes.len()];
        let mut lr0_g = vec![vec![0.0f32; g_gpu.cards[0].len()]; nl];
        let mut lr1_g = vec![vec![0.0f32; g_gpu.cards[1].len()]; nl];
        let mut sr0_g = vec![vec![0.0f32; g_gpu.cards[0].len()]; g_gpu.showdowns.len()];
        let mut sr1_g = vec![vec![0.0f32; g_gpu.cards[1].len()]; g_gpu.showdowns.len()];
        let mut ns_c = vec![Vec::new(); g_cpu.nodes.len()];
        let mut lr0_c = vec![vec![0.0f32; g_cpu.cards[0].len()]; nl];
        let mut lr1_c = vec![vec![0.0f32; g_cpu.cards[1].len()]; nl];
        let mut sr0_c = vec![vec![0.0f32; g_cpu.cards[0].len()]; g_cpu.showdowns.len()];
        let mut sr1_c = vec![vec![0.0f32; g_cpu.cards[1].len()]; g_cpu.showdowns.len()];
        for it in 1..=20u64 {
            let ta = (it as f64).powf(1.5);
            let pos_d = (ta / (ta + 1.0)) as f32;
            let w = if it > 5 { ((it - 5) as f32).powi(3) } else { 0.0 };
            g_gpu.push_reaches(0, &r0_g, &r1_g, false, &mut ns_g, &mut lr0_g, &mut lr1_g, &mut sr0_g, &mut sr1_g);
            let (lg0, lg1) = g_gpu.eval_turn_leaves_simultaneous(&lr0_g, &lr1_g, &net_gpu, &pool_gpu);
            let (sg0, sg1) = g_gpu.eval_showdowns_simultaneous(&sr0_g, &sr1_g, &pool_gpu);
            g_gpu.backward_cfr(0, 0, &r0_g, &r1_g, &ns_g, &lg0, &sg0, w, pos_d, 0.5);
            g_gpu.backward_cfr(0, 1, &r0_g, &r1_g, &ns_g, &lg1, &sg1, w, pos_d, 0.5);
            g_gpu.iterations = it;

            g_cpu.push_reaches(0, &r0_g, &r1_g, false, &mut ns_c, &mut lr0_c, &mut lr1_c, &mut sr0_c, &mut sr1_c);
            let (lc0, lc1) = g_cpu.eval_turn_leaves_simultaneous(&lr0_c, &lr1_c, &net_cpu, &pool_cpu);
            let (sc0, sc1) = g_cpu.eval_showdowns_simultaneous(&sr0_c, &sr1_c, &pool_cpu);
            g_cpu.backward_cfr(0, 0, &r0_g, &r1_g, &ns_c, &lc0, &sc0, w, pos_d, 0.5);
            g_cpu.backward_cfr(0, 1, &r0_g, &r1_g, &ns_c, &lc1, &sc1, w, pos_d, 0.5);
            g_cpu.iterations = it;
        }
        let _ = (&mut r0_g, &mut r1_g);
        let r_gpu = g_gpu.extract_result(&req, &net_gpu, 0, 0.0, false, Some(&pool_gpu));
        let r_cpu = g_cpu.extract_result(&req, &net_cpu, 0, 0.0, false, Some(&pool_cpu));
        assert_eq!(r_gpu.range_freqs.len(), r_cpu.range_freqs.len());
        for (a, b) in r_gpu.range_freqs.iter().zip(r_cpu.range_freqs.iter()) {
            assert!(
                (a - b).abs() < 2e-3,
                "GPU vs CPU 20-iter root freq mismatch: gpu={} cpu={}",
                a, b
            );
        }
    }
}
