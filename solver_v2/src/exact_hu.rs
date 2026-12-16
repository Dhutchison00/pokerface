//! Exact O(N) vectorized CFR+ / DCFR solver for Heads-Up Turn (exact Turn + all 48 Rivers)
//! and Heads-Up River subgames.
//!
//! Eliminates Monte Carlo variance and river bucket abstraction completely on HU Turn & River,
//! achieving exact GTOpen-level equilibrium accuracy (<0.15% pot exploitability) on CPU in
//! milliseconds (River) to ~1-3 seconds (Turn).

use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::cards::{combo_cards, format_combo, NUM_COMBOS};
use crate::config::{StreetMenu, CHIPS_PER_BB};
use crate::eval::{evaluate7, init_tables};
use crate::search::{soft_carry_update, ObservedAction, SearchRequest, SearchResult};
use crate::tree::{Action, ActionKind};

const RICH_INNER_MAX_BYTES: usize = 16 * 1024 * 1024; // L3-friendly cap for rich inner river trees
const LEAN_INNER_MAX_BYTES: usize = 40 * 1024 * 1024; // Keep wide Turn inner rivers well inside L3 cache
const MAX_EXACT_BYTES: usize = 256 * 1024 * 1024;     // Hard memory cap for exact turn+river memory
const TARGET_EXPLOIT_PCT: f64 = 0.12;

/// Precomputed rank-sorted combo order for a fixed 5-card river board, enabling O(N) exact
/// showdown and fold counterfactual value evaluation with exact card-removal inclusion-exclusion.
#[derive(Clone)]
pub(crate) struct RiverTable {
    /// Optional extra river card (`u8::MAX` if fixed river board).
    pub(crate) river_card: u8,
    /// Live combos sorted ascending by 7-card hand score: `(local_combo_idx, score)`.
    pub(crate) order: [Vec<(u16, u32)>; 2],
}

impl RiverTable {
    pub(crate) fn build(
        board5: [u8; 5],
        river_card: u8,
        cards: &[Vec<(u8, u8)>; 2],
    ) -> Self {
        let mut order: [Vec<(u16, u32)>; 2] = [Vec::new(), Vec::new()];
        for p in 0..2 {
            let mut v = Vec::with_capacity(cards[p].len());
            for (i, &(c1, c2)) in cards[p].iter().enumerate() {
                if river_card != u8::MAX && (c1 == river_card || c2 == river_card) {
                    continue;
                }
                let rk = evaluate7([c1, c2, board5[0], board5[1], board5[2], board5[3], board5[4]]);
                v.push((i as u16, rk));
            }
            v.sort_unstable_by_key(|&(_, rk)| rk);
            order[p] = v;
        }
        Self { river_card, order }
    }

    /// Build a rank-sorted river table for a Flop `(turn_card, river_card)` runout, excluding
    /// combos colliding with either `turn_card` or `river_card`.
    pub(crate) fn build_pair(
        board5: [u8; 5],
        turn_card: u8,
        river_card: u8,
        cards: &[Vec<(u8, u8)>; 2],
    ) -> Self {
        let mut order: [Vec<(u16, u32)>; 2] = [Vec::new(), Vec::new()];
        for p in 0..2 {
            let mut v = Vec::with_capacity(cards[p].len());
            for (i, &(c1, c2)) in cards[p].iter().enumerate() {
                if c1 == turn_card || c2 == turn_card || c1 == river_card || c2 == river_card {
                    continue;
                }
                let rk = evaluate7([c1, c2, board5[0], board5[1], board5[2], board5[3], board5[4]]);
                v.push((i as u16, rk));
            }
            v.sort_unstable_by_key(|&(_, rk)| rk);
            order[p] = v;
        }
        Self { river_card, order }
    }
}

/// Fast O(N) exact showdown equity accumulator (`win = 1.0, tie = 0.5, lose = 0.0`) onto `acc_eq`.
/// Skips `tot_sum`/`tot_card` because `lose_pay == 0.0`, ~40% faster than full `eval_showdown_side`.
#[inline]
pub(crate) fn eval_showdown_equity_add(
    tbl: &RiverTable,
    traverser: usize,
    opp_reach: &[f32],
    cards: &[Vec<(u8, u8)>; 2],
    same_opp: &[Vec<u16>; 2],
    acc_eq: &mut [f64],
) {
    let opp = 1 - traverser;
    let my_order = &tbl.order[traverser];
    let opp_order = &tbl.order[opp];
    if my_order.is_empty() || opp_order.is_empty() {
        return;
    }
    let my_cards = &cards[traverser];
    let opp_cards = &cards[opp];
    let same = &same_opp[traverser];

    let mut win_sum = 0.0f64;
    let mut win_card = [0.0f64; 52];
    let mut tie_card = [0.0f64; 52];
    let mut j = 0usize;
    let n_opp = opp_order.len();
    let n_my = my_order.len();
    let mut gi = 0usize;

    while gi < n_my {
        let rk = my_order[gi].1;
        let mut g_end = gi + 1;
        while g_end < n_my && my_order[g_end].1 == rk {
            g_end += 1;
        }

        while j < n_opp && opp_order[j].1 < rk {
            let oi = opp_order[j].0 as usize;
            let r = opp_reach[oi] as f64;
            if r != 0.0 {
                let (oc1, oc2) = opp_cards[oi];
                win_sum += r;
                win_card[oc1 as usize] += r;
                win_card[oc2 as usize] += r;
            }
            j += 1;
        }

        let j_tie_start = j;
        let mut tie_sum = 0.0f64;
        while j < n_opp && opp_order[j].1 == rk {
            let oi = opp_order[j].0 as usize;
            let r = opp_reach[oi] as f64;
            if r != 0.0 {
                let (oc1, oc2) = opp_cards[oi];
                tie_sum += r;
                tie_card[oc1 as usize] += r;
                tie_card[oc2 as usize] += r;
            }
            j += 1;
        }

        for &(mi_u16, _) in &my_order[gi..g_end] {
            let mi = mi_u16 as usize;
            let (c1, c2) = my_cards[mi];
            let s_idx = same[mi];
            let same_r = if s_idx != u16::MAX {
                opp_reach[s_idx as usize] as f64
            } else {
                0.0
            };
            let beaten = win_sum - win_card[c1 as usize] - win_card[c2 as usize];
            let tied = tie_sum - tie_card[c1 as usize] - tie_card[c2 as usize] + same_r;
            acc_eq[mi] += beaten + 0.5 * tied;
        }

        for &(oi_u16, _) in &opp_order[j_tie_start..j] {
            let oi = oi_u16 as usize;
            let r = opp_reach[oi] as f64;
            if r != 0.0 {
                let (oc1, oc2) = opp_cards[oi];
                win_sum += r;
                win_card[oc1 as usize] += r;
                win_card[oc2 as usize] += r;
                tie_card[oc1 as usize] = 0.0;
                tie_card[oc2 as usize] = 0.0;
            }
        }

        gi = g_end;
    }
}

/// Exact O(N) showdown CFV for `traverser` against `opp_reach` on `tbl`.
/// Output `out_ev[i]` is the exact opponent-reach-weighted chip payoff for traverser combo `i`
/// (zero for combos colliding with `tbl.river_card`).
#[inline]
pub(crate) fn eval_showdown_side(
    tbl: &RiverTable,
    traverser: usize,
    opp_reach: &[f32],
    cards: &[Vec<(u8, u8)>; 2],
    same_opp: &[Vec<u16>; 2],
    win_pay: f64,
    tie_pay: f64,
    lose_pay: f64,
    out_ev: &mut [f32],
) {
    let opp = 1 - traverser;
    let my_order = &tbl.order[traverser];
    let opp_order = &tbl.order[opp];
    let my_cards = &cards[traverser];
    let opp_cards = &cards[opp];
    let same = &same_opp[traverser];

    out_ev.fill(0.0);
    if my_order.is_empty() || opp_order.is_empty() {
        return;
    }

    let mut tot_sum = 0.0f64;
    let mut tot_card = [0.0f64; 52];
    for &(oi, _) in opp_order {
        let r = opp_reach[oi as usize] as f64;
        if r == 0.0 {
            continue;
        }
        let (oc1, oc2) = opp_cards[oi as usize];
        tot_sum += r;
        tot_card[oc1 as usize] += r;
        tot_card[oc2 as usize] += r;
    }
    if tot_sum <= 0.0 {
        return;
    }

    let mut win_sum = 0.0f64;
    let mut win_card = [0.0f64; 52];
    let mut tie_card = [0.0f64; 52];
    let mut j = 0usize;
    let n_opp = opp_order.len();
    let n_my = my_order.len();
    let mut gi = 0usize;

    while gi < n_my {
        let rk = my_order[gi].1;
        let mut g_end = gi + 1;
        while g_end < n_my && my_order[g_end].1 == rk {
            g_end += 1;
        }

        // Advance opponent combos strictly beaten by `rk`.
        while j < n_opp && opp_order[j].1 < rk {
            let oi = opp_order[j].0 as usize;
            let r = opp_reach[oi] as f64;
            if r != 0.0 {
                let (oc1, oc2) = opp_cards[oi];
                win_sum += r;
                win_card[oc1 as usize] += r;
                win_card[oc2 as usize] += r;
            }
            j += 1;
        }

        // Accumulate opponent combos tied with `rk`.
        let j_tie_start = j;
        let mut tie_sum = 0.0f64;
        while j < n_opp && opp_order[j].1 == rk {
            let oi = opp_order[j].0 as usize;
            let r = opp_reach[oi] as f64;
            if r != 0.0 {
                let (oc1, oc2) = opp_cards[oi];
                tie_sum += r;
                tie_card[oc1 as usize] += r;
                tie_card[oc2 as usize] += r;
            }
            j += 1;
        }

        for &(mi_u16, _) in &my_order[gi..g_end] {
            let mi = mi_u16 as usize;
            let (c1, c2) = my_cards[mi];
            let s_idx = same[mi];
            let same_r = if s_idx != u16::MAX {
                opp_reach[s_idx as usize] as f64
            } else {
                0.0
            };
            // Identical hole cards always share exact rank `rk`, so `same_r` sits in `tie` & `tot`, never `win`.
            let beaten = win_sum - win_card[c1 as usize] - win_card[c2 as usize];
            let tied = tie_sum - tie_card[c1 as usize] - tie_card[c2 as usize] + same_r;
            let tot = tot_sum - tot_card[c1 as usize] - tot_card[c2 as usize] + same_r;
            let lost = tot - beaten - tied;
            out_ev[mi] = (beaten * win_pay + tied * tie_pay + lost * lose_pay) as f32;
        }

        // Move tied opponent combos into `win` for strictly stronger hero ranks and clear `tie_card`.
        for &(oi_u16, _) in &opp_order[j_tie_start..j] {
            let oi = oi_u16 as usize;
            let r = opp_reach[oi] as f64;
            if r != 0.0 {
                let (oc1, oc2) = opp_cards[oi];
                win_sum += r;
                win_card[oc1 as usize] += r;
                win_card[oc2 as usize] += r;
                tie_card[oc1 as usize] = 0.0;
                tie_card[oc2 as usize] = 0.0;
            }
        }

        gi = g_end;
    }
}

/// Exact O(N) fold CFV for `traverser` against `opp_reach` (if `tbl` is `Some`, filters by `tbl.river_card`).
#[inline]
pub(crate) fn eval_fold_side(
    tbl: Option<&RiverTable>,
    traverser: usize,
    opp_reach: &[f32],
    cards: &[Vec<(u8, u8)>; 2],
    same_opp: &[Vec<u16>; 2],
    pay: f64,
    out_ev: &mut [f32],
) {
    let opp = 1 - traverser;
    let my_cards = &cards[traverser];
    let opp_cards = &cards[opp];
    let same = &same_opp[traverser];
    out_ev.fill(0.0);

    let mut tot_sum = 0.0f64;
    let mut tot_card = [0.0f64; 52];

    if let Some(t) = tbl {
        for &(oi, _) in &t.order[opp] {
            let r = opp_reach[oi as usize] as f64;
            if r == 0.0 {
                continue;
            }
            let (oc1, oc2) = opp_cards[oi as usize];
            tot_sum += r;
            tot_card[oc1 as usize] += r;
            tot_card[oc2 as usize] += r;
        }
        if tot_sum <= 0.0 {
            return;
        }
        for &(mi_u16, _) in &t.order[traverser] {
            let mi = mi_u16 as usize;
            let (c1, c2) = my_cards[mi];
            let s_idx = same[mi];
            let same_r = if s_idx != u16::MAX {
                opp_reach[s_idx as usize] as f64
            } else {
                0.0
            };
            let tot = tot_sum - tot_card[c1 as usize] - tot_card[c2 as usize] + same_r;
            out_ev[mi] = (tot * pay) as f32;
        }
    } else {
        for (oi, &r_f32) in opp_reach.iter().enumerate() {
            let r = r_f32 as f64;
            if r == 0.0 {
                continue;
            }
            let (oc1, oc2) = opp_cards[oi];
            tot_sum += r;
            tot_card[oc1 as usize] += r;
            tot_card[oc2 as usize] += r;
        }
        if tot_sum <= 0.0 {
            return;
        }
        for (mi, &(c1, c2)) in my_cards.iter().enumerate() {
            let s_idx = same[mi];
            let same_r = if s_idx != u16::MAX {
                opp_reach[s_idx as usize] as f64
            } else {
                0.0
            };
            let tot = tot_sum - tot_card[c1 as usize] - tot_card[c2 as usize] + same_r;
            out_ev[mi] = (tot * pay) as f32;
        }
    }
}

/// Valid opponent reach denominator for each combo of `traverser` (exact card removal).
pub(crate) fn valid_opp_denom(
    traverser: usize,
    opp_reach: &[f32],
    cards: &[Vec<(u8, u8)>; 2],
    same_opp: &[Vec<u16>; 2],
) -> Vec<f64> {
    let opp = 1 - traverser;
    let mut tot_sum = 0.0f64;
    let mut tot_card = [0.0f64; 52];
    for (oi, &r_f32) in opp_reach.iter().enumerate() {
        let r = r_f32 as f64;
        if r == 0.0 {
            continue;
        }
        let (oc1, oc2) = cards[opp][oi];
        tot_sum += r;
        tot_card[oc1 as usize] += r;
        tot_card[oc2 as usize] += r;
    }
    let mut out = vec![0.0f64; cards[traverser].len()];
    for (mi, &(c1, c2)) in cards[traverser].iter().enumerate() {
        let s_idx = same_opp[traverser][mi];
        let same_r = if s_idx != u16::MAX {
            opp_reach[s_idx as usize] as f64
        } else {
            0.0
        };
        out[mi] = (tot_sum - tot_card[c1 as usize] - tot_card[c2 as usize] + same_r).max(0.0);
    }
    out
}

#[derive(Clone, Debug)]
enum ExactNode {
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
        inv: [i32; 2],
    },
    /// Turn-end chance node dealing one of the 48 remaining river cards.
    Chance {
        chance_idx: usize,
    },
}

#[derive(Clone)]
pub(crate) struct HuBuildState {
    street: u8, // 2 = turn, 3 = river
    inv: [i32; 2],
    street_bet: [i32; 2],
    high_bet: i32,
    last_raise_inc: i32,
    num_raises: u8,
    acted_mask: u8,
    to_act: u8,
}

/// Shared river betting topology for one Turn `Chance` node (reused across all 48 river cards).
struct RiverTopo {
    nodes: Vec<ExactNode>,
    actions: Vec<Action>,
    children: Vec<u32>,
    total_slots: usize,
    max_depth: usize,
    max_na: usize,
}

/// Reusable per-depth scratch buffers for lock-free zero-allocation river CFR/eval traversal.
struct RiverLevelScratch {
    strat: Vec<f32>,
    next_r: Vec<f32>,
    child_evs: Vec<Vec<f32>>,
}

impl RiverLevelScratch {
    fn new(max_n: usize, max_na: usize) -> Self {
        let na = max_na.max(1);
        Self {
            strat: vec![0.0f32; max_n * na],
            next_r: vec![0.0f32; max_n],
            child_evs: (0..na).map(|_| vec![0.0f32; max_n]).collect(),
        }
    }
}

/// Per-worker scratch buffers allocated ONCE per Turn solve and reused across all iterations.
struct RiverWorkerScratch {
    rr0: Vec<f32>,
    rr1: Vec<f32>,
    bev: Vec<f32>,
    acc: Vec<f64>,
    levels: Vec<RiverLevelScratch>,
}

impl RiverWorkerScratch {
    fn new(n0: usize, n1: usize, max_depth: usize, max_na: usize) -> Self {
        let max_n = n0.max(n1);
        Self {
            rr0: vec![0.0f32; n0],
            rr1: vec![0.0f32; n1],
            bev: vec![0.0f32; max_n],
            acc: vec![0.0f64; max_n],
            levels: (0..max_depth.max(1))
                .map(|_| RiverLevelScratch::new(max_n, max_na))
                .collect(),
        }
    }
}

fn noop_job(_tid: usize, _ctx: usize, _scratch: &mut RiverWorkerScratch) {}

struct PoolJob {
    epoch: u64,
    shutdown: bool,
    func: fn(usize, usize, &mut RiverWorkerScratch),
    ctx: usize,
}

/// Persistent scoped thread pool for Turn exact_hu: spawns `nt - 1` workers ONCE per solve
/// (eliminating thousands of per-Chance OS thread spawns and per-visit scratch allocations).
pub(crate) struct RiverPool {
    nt: usize,
    state: Arc<(Mutex<PoolJob>, Condvar, Mutex<usize>, Condvar)>,
    main_scratch: Mutex<RiverWorkerScratch>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl RiverPool {
    fn new(nt: usize, n0: usize, n1: usize, max_depth: usize, max_na: usize) -> Self {
        let nt = nt.max(1);
        let state = Arc::new((
            Mutex::new(PoolJob {
                epoch: 0,
                shutdown: false,
                func: noop_job,
                ctx: 0,
            }),
            Condvar::new(),
            Mutex::new(0usize),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(nt.saturating_sub(1));
        for tid in 1..nt {
            let st = Arc::clone(&state);
            handles.push(std::thread::spawn(move || {
                let mut scratch = RiverWorkerScratch::new(n0, n1, max_depth, max_na);
                let mut my_epoch = 0u64;
                loop {
                    let (func, ctx) = {
                        let mut g = st.0.lock().unwrap();
                        while !g.shutdown && g.epoch == my_epoch {
                            g = st.1.wait(g).unwrap();
                        }
                        if g.shutdown {
                            break;
                        }
                        my_epoch = g.epoch;
                        (g.func, g.ctx)
                    };
                    func(tid, ctx, &mut scratch);
                    let mut rem = st.2.lock().unwrap();
                    *rem -= 1;
                    if *rem == 0 {
                        st.3.notify_one();
                    }
                }
            }));
        }
        Self {
            nt,
            state,
            main_scratch: Mutex::new(RiverWorkerScratch::new(n0, n1, max_depth, max_na)),
            handles,
        }
    }

    fn execute<F: Fn(usize, &mut RiverWorkerScratch) + Sync>(&self, f: F) {
        fn trampoline<F: Fn(usize, &mut RiverWorkerScratch) + Sync>(
            tid: usize,
            ctx: usize,
            scratch: &mut RiverWorkerScratch,
        ) {
            let f = unsafe { &*(ctx as *const F) };
            f(tid, scratch);
        }

        if self.nt <= 1 {
            let mut ms = self.main_scratch.lock().unwrap();
            f(0, &mut ms);
            return;
        }
        {
            let mut rem = self.state.2.lock().unwrap();
            *rem = self.nt - 1;
        }
        {
            let mut job = self.state.0.lock().unwrap();
            job.func = trampoline::<F>;
            job.ctx = (&f as *const F) as usize;
            job.epoch += 1;
            self.state.1.notify_all();
        }
        {
            let mut ms = self.main_scratch.lock().unwrap();
            f(0, &mut ms);
        }
        let mut rem = self.state.2.lock().unwrap();
        while *rem > 0 {
            rem = self.state.3.wait(rem).unwrap();
        }
    }
}

impl Drop for RiverPool {
    fn drop(&mut self) {
        {
            let mut job = self.state.0.lock().unwrap();
            job.shutdown = true;
            self.state.1.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Per-river-card DCFR arrays (disjoint in memory so all 48 river cards run lock-free in parallel).
struct RiverBranch {
    table_idx: usize,
    regrets: Vec<f32>,
    avg_strat: Vec<f32>,
}

struct ChanceGroup {
    topo: RiverTopo,
    branches: Vec<RiverBranch>,
}

pub(crate) struct ExactHuGame {
    is_turn: bool,
    starting_pot: i32,
    eff_stack: i32,
    rake_pct: f64,
    rake_cap: i32,
    bubble_factors: [f64; 2],
    combos: [Vec<(u16, f32)>; 2],
    cards: [Vec<(u8, u8)>; 2],
    init_weights: [Vec<f32>; 2],
    same_opp: [Vec<u16>; 2],
    /// Root street nodes (Turn if `is_turn`, else River).
    nodes: Vec<ExactNode>,
    actions: Vec<Action>,
    children: Vec<u32>,
    target_node: u32,
    regrets: Vec<f32>,
    avg_strat: Vec<f32>,
    /// Precomputed river rank tables (len 1 for River, len 48 for Turn).
    tables: Vec<RiverTable>,
    /// Turn-only chance groups (empty for River).
    chances: Vec<ChanceGroup>,
    total_nodes_count: usize,
    pub(crate) iterations: u64,
    pub(crate) last_exploit: Option<f64>,
    pub(crate) converged: bool,
    /// When solved via Reach-Safe / Maxmargin subgame re-solving rooted directly at an observed
    /// opponent action (`obs.len() == root_obs_len`), stores Opponent's equilibrium entering reach
    /// vector (`opp_prior * p_enter_avg`) and the prefix length of `actions_so_far` absorbed at root.
    pub(crate) safe_opp_reach: Option<Vec<f32>>,
    pub(crate) root_obs_len: usize,
    pub(crate) is_safe_resolved: bool,
}

impl ExactHuGame {
    fn legal_actions(
        st: &HuBuildState,
        eff: i32,
        starting_pot: i32,
        menu: &StreetMenu,
        allin_frac: f64,
        forced_obs: Option<&ObservedAction>,
        is_rooted_safe: bool,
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

        let can_raise = max_to > st.high_bet && !opp_allin && st.num_raises < menu.max_raises;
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
                for &pct in &menu.bet_pcts {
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
                // Node-level SPR gate: suppress absurd >4x-pot open shoves while automatically
                // allowing all-ins once betting grows the pot (observed jams use `forced_obs`).
                if menu.bet_allin
                    && !added_allin
                    && (rem as f64) <= (pot_now.max(1) as f64) * 4.0
                {
                    out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                }
            } else {
                let base = pot_now + facing;
                for &pct in &menu.raise_pcts {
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
                // Node-level SPR gate: allow all-in raises when additional jam <= 3.5x pot-after-call
                // (or when `raise_pcts` is empty and caller requested all-in-only raises).
                // Inside Reach-Safe rooted subgames on ultra-deep River 3-bets (`street == 3 &&
                // num_raises >= 2`) with explicit non-allin raises (60%/125%), also suppress absurd
                // >10x starting-pot jams when local raise SPR still exceeds 2.2x (fixes Slumbot
                // id=91 13.8x-pot jam while leaving root River trees untouched).
                let add_jam = (rem - facing).max(0) as f64;
                let river_3b_overshove = is_rooted_safe
                    && st.street == 3
                    && st.num_raises >= 2
                    && !menu.raise_pcts.is_empty()
                    && add_jam > (base.max(1) as f64) * 2.2
                    && add_jam > (starting_pot.max(1) as f64) * 10.0;
                if menu.raise_allin
                    && !added_allin
                    && !river_3b_overshove
                    && (menu.raise_pcts.is_empty()
                        || add_jam <= (base.max(1) as f64) * 3.5)
                {
                    out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                }
            }
        }

        // Inject off-tree observed bet/raise size so live action matches exact node.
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
                    out.push(Action { kind, amount: target, pot_pct: pct });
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

    fn apply(st: &HuBuildState, eff: i32, act: Action) -> HuBuildState {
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

    fn street_continues(nxt: &HuBuildState, eff: i32) -> Option<u8> {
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

    fn build_river_topo(
        init_inv: [i32; 2],
        eff: i32,
        starting_pot: i32,
        river_menu: &StreetMenu,
        allin_frac: f64,
        combo_counts: [usize; 2],
    ) -> RiverTopo {
        struct RBuilder<'a> {
            eff: i32,
            starting_pot: i32,
            menu: &'a StreetMenu,
            allin_frac: f64,
            combo_counts: [usize; 2],
            nodes: Vec<ExactNode>,
            actions: Vec<Action>,
            children: Vec<u32>,
            total_slots: usize,
            max_depth: usize,
            max_na: usize,
        }
        impl<'a> RBuilder<'a> {
            fn rec(&mut self, st: HuBuildState, depth: usize) -> u32 {
                let acts = ExactHuGame::legal_actions(
                    &st,
                    self.eff,
                    self.starting_pot,
                    self.menu,
                    self.allin_frac,
                    None,
                    false,
                );
                let na = acts.len() as u8;
                self.max_depth = self.max_depth.max(depth + 1);
                self.max_na = self.max_na.max(acts.len());
                let nid = self.nodes.len() as u32;
                let p = st.to_act as usize;
                let slot_off = self.total_slots;
                self.total_slots += self.combo_counts[p] * (na as usize);
                let edges_off = self.actions.len() as u32;
                self.actions.extend_from_slice(&acts);
                self.children.resize(self.children.len() + acts.len(), 0);
                self.nodes.push(ExactNode::Decision {
                    player: st.to_act,
                    num_actions: na,
                    edges_offset: edges_off,
                    slot_offset: slot_off,
                    pot: self.starting_pot + st.inv[0] + st.inv[1],
                });
                for (ai, &act) in acts.iter().enumerate() {
                    let cid = if act.kind == ActionKind::Fold {
                        let id = self.nodes.len() as u32;
                        self.nodes.push(ExactNode::TerminalFold {
                            winner: 1 - st.to_act,
                            inv: st.inv,
                        });
                        id
                    } else {
                        let mut nxt = ExactHuGame::apply(&st, self.eff, act);
                        if let Some(np) = ExactHuGame::street_continues(&nxt, self.eff) {
                            nxt.to_act = np;
                            self.rec(nxt, depth + 1)
                        } else {
                            let id = self.nodes.len() as u32;
                            self.nodes.push(ExactNode::TerminalShowdown { inv: nxt.inv });
                            id
                        }
                    };
                    self.children[edges_off as usize + ai] = cid;
                }
                nid
            }
        }
        let mut rb = RBuilder {
            eff,
            starting_pot,
            menu: river_menu,
            allin_frac,
            combo_counts,
            nodes: Vec::with_capacity(64),
            actions: Vec::with_capacity(192),
            children: Vec::with_capacity(192),
            total_slots: 0,
            max_depth: 1,
            max_na: 1,
        };
        let st = HuBuildState {
            street: 3,
            inv: init_inv,
            street_bet: [0, 0],
            high_bet: 0,
            last_raise_inc: CHIPS_PER_BB,
            num_raises: 0,
            acted_mask: 0,
            to_act: 0,
        };
        rb.rec(st, 0);
        RiverTopo {
            nodes: rb.nodes,
            actions: rb.actions,
            children: rb.children,
            total_slots: rb.total_slots,
            max_depth: rb.max_depth,
            max_na: rb.max_na,
        }
    }

    fn build(req: &SearchRequest) -> Option<Self> {
        Self::build_with_options(req, None, false)
    }

    fn build_with_init_state(
        req: &SearchRequest,
        custom_init: Option<HuBuildState>,
    ) -> Option<Self> {
        Self::build_with_options(req, custom_init, false)
    }

    fn build_with_options(
        req: &SearchRequest,
        custom_init: Option<HuBuildState>,
        lean_inner_river: bool,
    ) -> Option<Self> {
        if req.stacks_chips.len() != 2 || !(req.board.len() == 4 || req.board.len() == 5) {
            return None;
        }
        let is_turn = req.board.len() == 4;
        let eff_stack = req.stacks_chips[0].min(req.stacks_chips[1]).max(0);
        if eff_stack <= 0 {
            return None;
        }

        let combos = [req.ranges[0].clone(), req.ranges[1].clone()];
        if combos[0].is_empty() || combos[1].is_empty() {
            return None;
        }
        let mut cards = [Vec::with_capacity(combos[0].len()), Vec::with_capacity(combos[1].len())];
        let mut init_weights = [Vec::with_capacity(combos[0].len()), Vec::with_capacity(combos[1].len())];
        let mut idx_map = [[u16::MAX; NUM_COMBOS]; 2];
        for p in 0..2 {
            for (li, &(cidx, w)) in combos[p].iter().enumerate() {
                idx_map[p][cidx as usize] = li as u16;
                cards[p].push(combo_cards(cidx as usize));
                init_weights[p].push(w);
            }
        }
        let mut same_opp = [vec![u16::MAX; combos[0].len()], vec![u16::MAX; combos[1].len()]];
        for p in 0..2 {
            let opp = 1 - p;
            for (li, &(cidx, _)) in combos[p].iter().enumerate() {
                same_opp[p][li] = idx_map[opp][cidx as usize];
            }
        }
        let combo_counts = [combos[0].len(), combos[1].len()];

        // Build precomputed river rank tables (1 table on river, 48 tables on turn).
        let tables = if is_turn {
            let mut bmask = 0u64;
            for &c in &req.board {
                bmask |= 1u64 << c;
            }
            let mut live_cards = Vec::with_capacity(48);
            for c in 0..52u8 {
                if (bmask >> c) & 1 == 0 {
                    live_cards.push(c);
                }
            }
            live_cards
                .into_iter()
                .map(|rc| {
                    let b5 = [req.board[0], req.board[1], req.board[2], req.board[3], rc];
                    RiverTable::build(b5, rc, &cards)
                })
                .collect()
        } else {
            let b5 = [req.board[0], req.board[1], req.board[2], req.board[3], req.board[4]];
            vec![RiverTable::build(b5, u8::MAX, &cards)]
        };

        // Pick inner river menus per Chance node using BOTH L3-aware memory tiers AND per-node
        // river SPR (suppressing absurd 10-24x pot river jams when river_spr > 4.0, which explode
        // CFR+ regret magnitudes without changing realistic play). Actual River decisions are
        // always re-solved fresh with the full rich River menu.
        let rich_shallow = StreetMenu {
            bet_pcts: vec![33.0, 75.0],
            raise_pcts: vec![60.0],
            bet_allin: true,
            raise_allin: true,
            max_raises: req.menu.max_raises.min(2),
        };
        let rich_deep = StreetMenu {
            bet_pcts: vec![33.0, 75.0, 150.0],
            raise_pcts: vec![75.0],
            bet_allin: false,
            raise_allin: false,
            max_raises: req.menu.max_raises.min(2),
        };
        let lean_shallow = StreetMenu {
            bet_pcts: vec![75.0],
            raise_pcts: vec![],
            bet_allin: true,
            raise_allin: true,
            max_raises: 2,
        };
        let lean_deep = StreetMenu {
            bet_pcts: vec![75.0],
            raise_pcts: vec![75.0],
            bet_allin: false,
            raise_allin: false,
            max_raises: 2,
        };
        let compact_shallow = StreetMenu {
            bet_pcts: vec![75.0],
            raise_pcts: vec![],
            bet_allin: true,
            raise_allin: false,
            max_raises: 1,
        };
        let compact_deep = StreetMenu {
            bet_pcts: vec![75.0],
            raise_pcts: vec![],
            bet_allin: false,
            raise_allin: false,
            max_raises: 1,
        };

        struct RootBuilder<'a> {
            req: &'a SearchRequest,
            is_turn: bool,
            eff: i32,
            combo_counts: [usize; 2],
            nodes: Vec<ExactNode>,
            actions: Vec<Action>,
            children: Vec<u32>,
            total_slots: usize,
            chance_invs: Vec<[i32; 2]>,
        }
        impl<'a> RootBuilder<'a> {
            fn rec(
                &mut self,
                st: HuBuildState,
                obs_slice: &[ObservedAction],
                on_obs_path: bool,
                target_out: &mut u32,
            ) -> u32 {
                let forced = if on_obs_path { obs_slice.first() } else { None };
                let acts = ExactHuGame::legal_actions(
                    &st,
                    self.eff,
                    self.req.starting_pot_chips,
                    &self.req.menu,
                    self.req.allin_frac,
                    forced,
                    false,
                );
                let na = acts.len() as u8;
                let nid = self.nodes.len() as u32;
                let p = st.to_act as usize;
                let slot_off = self.total_slots;
                self.total_slots += self.combo_counts[p] * (na as usize);
                let edges_off = self.actions.len() as u32;
                self.actions.extend_from_slice(&acts);
                self.children.resize(self.children.len() + acts.len(), 0);
                self.nodes.push(ExactNode::Decision {
                    player: st.to_act,
                    num_actions: na,
                    edges_offset: edges_off,
                    slot_offset: slot_off,
                    pot: self.req.starting_pot_chips + st.inv[0] + st.inv[1],
                });

                let matched_ai = forced.and_then(|o| ExactHuGame::match_obs(&acts, o));
                if on_obs_path && (obs_slice.is_empty() || matched_ai.is_none()) {
                    *target_out = nid;
                }

                for (ai, &act) in acts.iter().enumerate() {
                    let child_on_path = on_obs_path && matched_ai == Some(ai);
                    let next_obs = if child_on_path { &obs_slice[1..] } else { &[][..] };
                    let cid = if act.kind == ActionKind::Fold {
                        let id = self.nodes.len() as u32;
                        self.nodes.push(ExactNode::TerminalFold {
                            winner: 1 - st.to_act,
                            inv: st.inv,
                        });
                        if child_on_path {
                            *target_out = id;
                        }
                        id
                    } else {
                        let mut nxt = ExactHuGame::apply(&st, self.eff, act);
                        if let Some(np) = ExactHuGame::street_continues(&nxt, self.eff) {
                            nxt.to_act = np;
                            self.rec(nxt, next_obs, child_on_path, target_out)
                        } else if !self.is_turn || nxt.inv[0] >= self.eff || nxt.inv[1] >= self.eff {
                            let id = self.nodes.len() as u32;
                            self.nodes.push(ExactNode::TerminalShowdown { inv: nxt.inv });
                            if child_on_path {
                                *target_out = id;
                            }
                            id
                        } else {
                            let cidx = self.chance_invs.len();
                            self.chance_invs.push(nxt.inv);
                            let id = self.nodes.len() as u32;
                            self.nodes.push(ExactNode::Chance { chance_idx: cidx });
                            if child_on_path {
                                *target_out = id;
                            }
                            id
                        }
                    };
                    self.children[edges_off as usize + ai] = cid;
                }
                nid
            }
        }

        let mut eff_menu = req.menu.clone();
        let (init_st, obs_for_build, root_obs_len) = if let Some(mut st) = custom_init {
            st.street = if is_turn { 2 } else { 3 };
            st.inv[0] = st.inv[0].min(eff_stack);
            st.inv[1] = st.inv[1].min(eff_stack);
            st.street_bet = st.inv;
            st.high_bet = st.high_bet.min(eff_stack).max(st.inv[0].max(st.inv[1]));
            st.last_raise_inc = st.last_raise_inc.max(CHIPS_PER_BB);
            if st.num_raises >= eff_menu.max_raises {
                eff_menu.max_raises = st.num_raises.saturating_add(1).min(4);
            }
            (st, &[][..], req.actions_so_far.len())
        } else {
            (
                HuBuildState {
                    street: if is_turn { 2 } else { 3 },
                    inv: [0, 0],
                    street_bet: [0, 0],
                    high_bet: 0,
                    last_raise_inc: CHIPS_PER_BB,
                    num_raises: 0,
                    acted_mask: 0,
                    to_act: 0,
                },
                &req.actions_so_far[..],
                0usize,
            )
        };

        let mut req_for_build = req.clone();
        req_for_build.menu = eff_menu;
        let mut rb = RootBuilder {
            req: &req_for_build,
            is_turn,
            eff: eff_stack,
            combo_counts,
            nodes: Vec::with_capacity(128),
            actions: Vec::with_capacity(384),
            children: Vec::with_capacity(384),
            total_slots: 0,
            chance_invs: Vec::new(),
        };
        let mut target_node = u32::MAX;
        rb.rec(init_st, obs_for_build, true, &mut target_node);
        if target_node == u32::MAX {
            target_node = 0;
        }

        // Build per-chance river topologies & branches.
        let mut chances = Vec::with_capacity(rb.chance_invs.len());
        let mut total_nodes_count = rb.nodes.len();
        if is_turn && !rb.chance_invs.is_empty() {
            let build_topos = |shallow_menu: &StreetMenu, deep_menu: &StreetMenu| -> (Vec<RiverTopo>, usize) {
                let topos: Vec<RiverTopo> = rb
                    .chance_invs
                    .iter()
                    .map(|&inv| {
                        let rpot = (req.starting_pot_chips + inv[0] + inv[1]).max(1) as f64;
                        let rrem = (eff_stack - inv[0].max(inv[1])).max(0) as f64;
                        let menu = if rrem / rpot <= 4.0 { shallow_menu } else { deep_menu };
                        Self::build_river_topo(
                            inv,
                            eff_stack,
                            req.starting_pot_chips,
                            menu,
                            req.allin_frac,
                            combo_counts,
                        )
                    })
                    .collect();
                let bytes: usize = topos
                    .iter()
                    .map(|t| t.total_slots * tables.len() * 8) // regrets + avg_strat (2 * f32)
                    .sum();
                (topos, bytes)
            };

            let topos = if lean_inner_river {
                let (lean_topos, est_lean) = build_topos(&lean_shallow, &lean_deep);
                if est_lean <= LEAN_INNER_MAX_BYTES {
                    lean_topos
                } else {
                    let (compact_topos, est_compact) = build_topos(&compact_shallow, &compact_deep);
                    if est_compact > MAX_EXACT_BYTES {
                        return None;
                    }
                    compact_topos
                }
            } else {
                let (mut t, est_rich) = build_topos(&rich_shallow, &rich_deep);
                if est_rich > RICH_INNER_MAX_BYTES {
                    let (lean_topos, est_lean) = build_topos(&lean_shallow, &lean_deep);
                    if est_lean <= LEAN_INNER_MAX_BYTES {
                        t = lean_topos;
                    } else {
                        let (compact_topos, est_compact) = build_topos(&compact_shallow, &compact_deep);
                        if est_compact > MAX_EXACT_BYTES {
                            return None;
                        }
                        t = compact_topos;
                    }
                }
                t
            };
            for topo in topos {
                total_nodes_count += topo.nodes.len() * tables.len();
                let slots = topo.total_slots;
                let branches: Vec<RiverBranch> = (0..tables.len())
                    .map(|ti| RiverBranch {
                        table_idx: ti,
                        regrets: vec![0.0f32; slots],
                        avg_strat: vec![0.0f32; slots],
                    })
                    .collect();
                chances.push(ChanceGroup { topo, branches });
            }
        }

        let regrets = vec![0.0f32; rb.total_slots];
        let avg_strat = vec![0.0f32; rb.total_slots];

        Some(Self {
            is_turn,
            starting_pot: req.starting_pot_chips,
            eff_stack,
            rake_pct: req.rake_pct,
            rake_cap: req.rake_cap_chips,
            bubble_factors: [req.bubble_factor(0), req.bubble_factor(1)],
            combos,
            cards,
            init_weights,
            same_opp,
            nodes: rb.nodes,
            actions: rb.actions,
            children: rb.children,
            target_node,
            regrets,
            avg_strat,
            tables,
            chances,
            total_nodes_count,
            iterations: 0,
            last_exploit: None,
            converged: false,
            safe_opp_reach: None,
            root_obs_len,
            is_safe_resolved: false,
        })
    }

    /// Deterministically replay `obs` from street start on effective stack `eff`.
    /// Returns `Some(state)` if the street is still open at a decision node, or `None` if folded/ended.
    pub(crate) fn replay_obs_state(
        eff: i32,
        is_turn: bool,
        obs: &[ObservedAction],
    ) -> Option<HuBuildState> {
        let mut st = HuBuildState {
            street: if is_turn { 2 } else { 3 },
            inv: [0, 0],
            street_bet: [0, 0],
            high_bet: 0,
            last_raise_inc: CHIPS_PER_BB,
            num_raises: 0,
            acted_mask: 0,
            to_act: 0,
        };
        for o in obs {
            let max_to = eff;
            match o.kind {
                ActionKind::Fold => return None,
                ActionKind::Check => {
                    st = Self::apply(&st, eff, Action { kind: ActionKind::Check, amount: 0, pot_pct: 0.0 });
                }
                ActionKind::Call => {
                    let call_to = st.high_bet.min(max_to);
                    st = Self::apply(&st, eff, Action { kind: ActionKind::Call, amount: call_to, pot_pct: 0.0 });
                }
                ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn => {
                    let target = if o.kind == ActionKind::AllIn || o.to_chips >= max_to {
                        max_to
                    } else {
                        o.to_chips.max(st.high_bet + 1).min(max_to)
                    };
                    let kind = if target >= max_to {
                        ActionKind::AllIn
                    } else if st.high_bet == 0 {
                        ActionKind::Bet
                    } else {
                        ActionKind::Raise
                    };
                    st = Self::apply(&st, eff, Action { kind, amount: target, pot_pct: 0.0 });
                }
            }
            if let Some(np) = Self::street_continues(&st, eff) {
                st.to_act = np;
            } else {
                return None;
            }
        }
        Some(st)
    }

    /// Fast pre-check: would the last observed action `obs[k-1]` already exist in `req.menu`
    /// without off-tree bet injection?
    pub(crate) fn is_last_obs_on_menu(req: &SearchRequest) -> bool {
        let k = req.actions_so_far.len();
        if k == 0 || req.stacks_chips.len() != 2 || !(req.board.len() == 4 || req.board.len() == 5) {
            return true;
        }
        let eff = req.stacks_chips[0].min(req.stacks_chips[1]).max(0);
        let is_turn = req.board.len() == 4;
        let Some(st_parent) = Self::replay_obs_state(eff, is_turn, &req.actions_so_far[..k - 1]) else {
            return true;
        };
        let acts = Self::legal_actions(
            &st_parent,
            eff,
            req.starting_pot_chips,
            &req.menu,
            req.allin_frac,
            None,
            false,
        );
        let last = &req.actions_so_far[k - 1];
        match last.kind {
            ActionKind::Fold => acts.iter().any(|a| a.kind == ActionKind::Fold),
            ActionKind::Check => acts.iter().any(|a| a.kind == ActionKind::Check),
            ActionKind::Call => acts.iter().any(|a| matches!(a.kind, ActionKind::Call | ActionKind::AllIn)),
            ActionKind::AllIn => acts.iter().any(|a| a.kind == ActionKind::AllIn),
            ActionKind::Bet | ActionKind::Raise => {
                let target = last.to_chips.min(eff);
                let tol = (target / 20).max(50);
                acts.iter().any(|a| {
                    matches!(a.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn)
                        && (a.amount - target).abs() <= tol
                })
            }
        }
    }

    /// Build an `ExactHuGame` rooted directly at mid-street state `init_st` (for Reach-Safe /
    /// Maxmargin re-solving), reusing precomputed `tables`, `combos`, `cards`, and `same_opp`
    /// from `base` in <0.1ms.
    fn build_rooted_from_base(
        base: &ExactHuGame,
        req: &SearchRequest,
        init_st: HuBuildState,
        init_weights: [Vec<f32>; 2],
        root_obs_len: usize,
    ) -> Option<Self> {
        let is_turn = base.is_turn;
        let eff_stack = base.eff_stack;
        let combo_counts = [base.combos[0].len(), base.combos[1].len()];

        // Build rooted betting tree starting directly at `init_st` (node 0 = Hero's decision!).
        // Allow at least 1 more raise layer inside the rooted subgame if Hero is facing a bet
        // and stack remains, while preserving node-level SPR all-in gating.
        let mut sub_menu = req.menu.clone();
        if init_st.num_raises >= sub_menu.max_raises {
            sub_menu.max_raises = init_st.num_raises.saturating_add(1).min(4);
        }

        struct SubRootBuilder<'a> {
            menu: &'a StreetMenu,
            starting_pot: i32,
            allin_frac: f64,
            is_turn: bool,
            eff: i32,
            combo_counts: [usize; 2],
            nodes: Vec<ExactNode>,
            actions: Vec<Action>,
            children: Vec<u32>,
            total_slots: usize,
            chance_invs: Vec<[i32; 2]>,
        }
        impl<'a> SubRootBuilder<'a> {
            fn rec(&mut self, st: HuBuildState) -> u32 {
                let acts = ExactHuGame::legal_actions(
                    &st,
                    self.eff,
                    self.starting_pot,
                    self.menu,
                    self.allin_frac,
                    None,
                    true,
                );
                let na = acts.len() as u8;
                let nid = self.nodes.len() as u32;
                let p = st.to_act as usize;
                let slot_off = self.total_slots;
                self.total_slots += self.combo_counts[p] * (na as usize);
                let edges_off = self.actions.len() as u32;
                self.actions.extend_from_slice(&acts);
                self.children.resize(self.children.len() + acts.len(), 0);
                self.nodes.push(ExactNode::Decision {
                    player: st.to_act,
                    num_actions: na,
                    edges_offset: edges_off,
                    slot_offset: slot_off,
                    pot: self.starting_pot + st.inv[0] + st.inv[1],
                });
                for (ai, &act) in acts.iter().enumerate() {
                    let cid = if act.kind == ActionKind::Fold {
                        let id = self.nodes.len() as u32;
                        self.nodes.push(ExactNode::TerminalFold {
                            winner: 1 - st.to_act,
                            inv: st.inv,
                        });
                        id
                    } else {
                        let mut nxt = ExactHuGame::apply(&st, self.eff, act);
                        if let Some(np) = ExactHuGame::street_continues(&nxt, self.eff) {
                            nxt.to_act = np;
                            self.rec(nxt)
                        } else if !self.is_turn || nxt.inv[0] >= self.eff || nxt.inv[1] >= self.eff {
                            let id = self.nodes.len() as u32;
                            self.nodes.push(ExactNode::TerminalShowdown { inv: nxt.inv });
                            id
                        } else {
                            let cidx = self.chance_invs.len();
                            self.chance_invs.push(nxt.inv);
                            let id = self.nodes.len() as u32;
                            self.nodes.push(ExactNode::Chance { chance_idx: cidx });
                            id
                        }
                    };
                    self.children[edges_off as usize + ai] = cid;
                }
                nid
            }
        }

        let mut rb = SubRootBuilder {
            menu: &sub_menu,
            starting_pot: base.starting_pot,
            allin_frac: req.allin_frac,
            is_turn,
            eff: eff_stack,
            combo_counts,
            nodes: Vec::with_capacity(64),
            actions: Vec::with_capacity(192),
            children: Vec::with_capacity(192),
            total_slots: 0,
            chance_invs: Vec::new(),
        };
        rb.rec(init_st);

        let tables = base.tables.clone();
        let mut chances = Vec::with_capacity(rb.chance_invs.len());
        let mut total_nodes_count = rb.nodes.len();
        if is_turn && !rb.chance_invs.is_empty() {
            let rich_shallow = StreetMenu {
                bet_pcts: vec![33.0, 75.0],
                raise_pcts: vec![60.0],
                bet_allin: true,
                raise_allin: true,
                max_raises: sub_menu.max_raises.min(2),
            };
            let rich_deep = StreetMenu {
                bet_pcts: vec![33.0, 75.0, 150.0],
                raise_pcts: vec![75.0],
                bet_allin: false,
                raise_allin: false,
                max_raises: sub_menu.max_raises.min(2),
            };
            let lean_shallow = StreetMenu {
                bet_pcts: vec![75.0],
                raise_pcts: vec![],
                bet_allin: true,
                raise_allin: true,
                max_raises: 2,
            };
            let lean_deep = StreetMenu {
                bet_pcts: vec![75.0],
                raise_pcts: vec![75.0],
                bet_allin: false,
                raise_allin: false,
                max_raises: 2,
            };
            let compact_shallow = StreetMenu {
                bet_pcts: vec![75.0],
                raise_pcts: vec![],
                bet_allin: true,
                raise_allin: false,
                max_raises: 1,
            };
            let compact_deep = StreetMenu {
                bet_pcts: vec![75.0],
                raise_pcts: vec![],
                bet_allin: false,
                raise_allin: false,
                max_raises: 1,
            };
            let build_topos = |sm: &StreetMenu, dm: &StreetMenu| -> (Vec<RiverTopo>, usize) {
                let topos: Vec<RiverTopo> = rb
                    .chance_invs
                    .iter()
                    .map(|&inv| {
                        let rpot = (base.starting_pot + inv[0] + inv[1]).max(1) as f64;
                        let rrem = (eff_stack - inv[0].max(inv[1])).max(0) as f64;
                        let m = if rrem / rpot <= 4.0 { sm } else { dm };
                        Self::build_river_topo(inv, eff_stack, base.starting_pot, m, req.allin_frac, combo_counts)
                    })
                    .collect();
                let slots_sum: usize = topos.iter().map(|t| t.total_slots).sum();
                let bytes = (rb.total_slots + slots_sum * tables.len()) * 8;
                (topos, bytes)
            };
            let (mut topos, est_rich) = build_topos(&rich_shallow, &rich_deep);
            if est_rich > RICH_INNER_MAX_BYTES {
                let (lean_topos, est_lean) = build_topos(&lean_shallow, &lean_deep);
                if est_lean <= LEAN_INNER_MAX_BYTES {
                    topos = lean_topos;
                } else {
                    let (compact_topos, est_compact) = build_topos(&compact_shallow, &compact_deep);
                    if est_compact > MAX_EXACT_BYTES {
                        return None;
                    }
                    topos = compact_topos;
                }
            }
            for topo in topos {
                total_nodes_count += topo.nodes.len() * tables.len();
                let slots = topo.total_slots;
                let branches: Vec<RiverBranch> = (0..tables.len())
                    .map(|ti| RiverBranch {
                        table_idx: ti,
                        regrets: vec![0.0f32; slots],
                        avg_strat: vec![0.0f32; slots],
                    })
                    .collect();
                chances.push(ChanceGroup { topo, branches });
            }
        }

        let regrets = vec![0.0f32; rb.total_slots];
        let avg_strat = vec![0.0f32; rb.total_slots];

        // Sync `combos[p]` weights with the rooted subgame's `init_weights[p]` so `hands` JSON
        // and `rel_reach` reflect true arrival weights at the rooted decision node.
        let mut combos = base.combos.clone();
        for p in 0..2 {
            for (li, entry) in combos[p].iter_mut().enumerate() {
                entry.1 = init_weights[p][li];
            }
        }

        Some(Self {
            is_turn,
            starting_pot: base.starting_pot,
            eff_stack,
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
            target_node: 0,
            regrets,
            avg_strat,
            tables,
            chances,
            total_nodes_count,
            iterations: 0,
            last_exploit: None,
            converged: false,
            safe_opp_reach: None,
            root_obs_len,
            is_safe_resolved: true,
        })
    }

    #[inline]
    fn payoffs_raw(
        starting_pot: i32,
        rake_pct: f64,
        rake_cap: i32,
        bf: f64,
        inv: [i32; 2],
        traverser: usize,
    ) -> (f64, f64, f64) {
        let pot = (starting_pot + inv[0] + inv[1]) as f64;
        let rake = if rake_pct > 0.0 {
            (pot * rake_pct).min(rake_cap as f64)
        } else {
            0.0
        };
        let my_inv = inv[traverser] as f64;
        let win_p = pot - rake - my_inv;
        let tie_p = crate::search::apply_bubble_factor(0.5 * (pot - rake) - my_inv, bf);
        let lose_p = -my_inv * bf;
        (win_p, tie_p, lose_p)
    }

    #[inline]
    fn payoffs(&self, inv: [i32; 2], traverser: usize) -> (f64, f64, f64) {
        Self::payoffs_raw(
            self.starting_pot,
            self.rake_pct,
            self.rake_cap,
            self.bubble_factors[traverser],
            inv,
            traverser,
        )
    }

    #[inline]
    fn strat_from_slice(slice: &[f32], na: usize, n_combos: usize, out: &mut [f32]) {
        let inv_na = 1.0f32 / (na as f32);
        for i in 0..n_combos {
            let base = i * na;
            let mut sum = 0.0f32;
            for a in 0..na {
                let v = slice[base + a];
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

    /// Recursive fused DCFR pass inside one `RiverBranch` (lock-free, zero heap allocations per node).
    /// `pos_d` discounts positive regrets (`t^alpha/(t^alpha+1)`), `neg_d` discounts negative regrets
    /// (`0.5` for beta=0, `0.0` for DCFR+), fused directly into the regret update cache line.
    fn river_cfr(
        topo: &RiverTopo,
        regrets: &mut [f32],
        avg_strat: &mut [f32],
        tbl: &RiverTable,
        starting_pot: i32,
        rake_pct: f64,
        rake_cap: i32,
        bf: f64,
        cards: &[Vec<(u8, u8)>; 2],
        same_opp: &[Vec<u16>; 2],
        nid: u32,
        traverser: usize,
        r0: &[f32],
        r1: &[f32],
        avg_weight: f32,
        pos_d: f32,
        neg_d: f32,
        scratch: &mut [RiverLevelScratch],
        out_ev: &mut [f32],
    ) {
        let n_trav = cards[traverser].len();
        match topo.nodes[nid as usize] {
            ExactNode::TerminalFold { winner, inv } => {
                let (win_p, _, lose_p) = Self::payoffs_raw(starting_pot, rake_pct, rake_cap, bf, inv, traverser);
                let pay = if winner as usize == traverser { win_p } else { lose_p };
                let opp_r = if traverser == 0 { r1 } else { r0 };
                eval_fold_side(Some(tbl), traverser, opp_r, cards, same_opp, pay, &mut out_ev[..n_trav]);
            }
            ExactNode::TerminalShowdown { inv } => {
                let (win_p, tie_p, lose_p) = Self::payoffs_raw(starting_pot, rake_pct, rake_cap, bf, inv, traverser);
                let opp_r = if traverser == 0 { r1 } else { r0 };
                eval_showdown_side(
                    tbl,
                    traverser,
                    opp_r,
                    cards,
                    same_opp,
                    win_p,
                    tie_p,
                    lose_p,
                    &mut out_ev[..n_trav],
                );
            }
            ExactNode::Chance { .. } => unreachable!(),
            ExactNode::Decision {
                player,
                num_actions,
                edges_offset,
                slot_offset,
                ..
            } => {
                let p = player as usize;
                let na = num_actions as usize;
                let np = cards[p].len();
                let (cur, rest) = scratch.split_first_mut().expect("river scratch depth");
                let strat = &mut cur.strat[..np * na];
                Self::strat_from_slice(&regrets[slot_offset..slot_offset + np * na], na, np, strat);

                let kids = &topo.children[edges_offset as usize..edges_offset as usize + na];
                if p == traverser {
                    let my_r = if p == 0 { r0 } else { r1 };
                    if avg_weight > 0.0 {
                        let av = &mut avg_strat[slot_offset..slot_offset + np * na];
                        for i in 0..np {
                            let wr = my_r[i] * avg_weight;
                            if wr > 0.0 {
                                let base = i * na;
                                for a in 0..na {
                                    av[base + a] += wr * strat[base + a];
                                }
                            }
                        }
                    }
                    let next_r = &mut cur.next_r[..np];
                    for a in 0..na {
                        for i in 0..np {
                            next_r[i] = my_r[i] * strat[i * na + a];
                        }
                        let cev = &mut cur.child_evs[a][..np];
                        if p == 0 {
                            Self::river_cfr(
                                topo, regrets, avg_strat, tbl, starting_pot, rake_pct, rake_cap, bf,
                                cards, same_opp, kids[a], traverser, next_r, r1, avg_weight,
                                pos_d, neg_d, rest, cev,
                            );
                        } else {
                            Self::river_cfr(
                                topo, regrets, avg_strat, tbl, starting_pot, rake_pct, rake_cap, bf,
                                cards, same_opp, kids[a], traverser, r0, next_r, avg_weight,
                                pos_d, neg_d, rest, cev,
                            );
                        }
                    }
                    let node_ev = &mut out_ev[..np];
                    node_ev.fill(0.0);
                    for a in 0..na {
                        let cev = &cur.child_evs[a][..np];
                        for i in 0..np {
                            node_ev[i] += strat[i * na + a] * cev[i];
                        }
                    }
                    // Fused DCFR regret update: discount existing regret and add instantaneous regret
                    let reg = &mut regrets[slot_offset..slot_offset + np * na];
                    for a in 0..na {
                        let cev = &cur.child_evs[a][..np];
                        for i in 0..np {
                            let idx = i * na + a;
                            let r = reg[idx];
                            let d = if r > 0.0 { r * pos_d } else { r * neg_d };
                            let v = d + (cev[i] - node_ev[i]);
                            reg[idx] = if neg_d == 0.0 && v < 0.0 { 0.0 } else { v };
                        }
                    }
                } else {
                    let opp_r = if p == 0 { r0 } else { r1 };
                    let node_ev = &mut out_ev[..n_trav];
                    node_ev.fill(0.0);
                    let next_r = &mut cur.next_r[..np];
                    let tmp_ev = &mut cur.child_evs[0][..n_trav];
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
                        if p == 0 {
                            Self::river_cfr(
                                topo, regrets, avg_strat, tbl, starting_pot, rake_pct, rake_cap, bf,
                                cards, same_opp, kids[a], traverser, next_r, r1, avg_weight,
                                pos_d, neg_d, rest, tmp_ev,
                            );
                        } else {
                            Self::river_cfr(
                                topo, regrets, avg_strat, tbl, starting_pot, rake_pct, rake_cap, bf,
                                cards, same_opp, kids[a], traverser, r0, next_r, avg_weight,
                                pos_d, neg_d, rest, tmp_ev,
                            );
                        }
                        for i in 0..n_trav {
                            node_ev[i] += tmp_ev[i];
                        }
                    }
                }
            }
        }
    }

    /// Root-street fused DCFR pass (parallelizing across the 48 river branches via persistent `RiverPool`).
    fn root_cfr(
        &mut self,
        nid: u32,
        traverser: usize,
        r0: &[f32],
        r1: &[f32],
        avg_weight: f32,
        pos_d: f32,
        neg_d: f32,
        pool: &RiverPool,
    ) -> Vec<f32> {
        let n_trav = self.cards[traverser].len();
        match self.nodes[nid as usize] {
            ExactNode::TerminalFold { winner, inv } => {
                let (win_p, _, lose_p) = self.payoffs(inv, traverser);
                let pay = if winner as usize == traverser { win_p } else { lose_p };
                let opp_r = if traverser == 0 { r1 } else { r0 };
                let tbl = if self.is_turn { None } else { Some(&self.tables[0]) };
                let mut ev = vec![0.0f32; n_trav];
                eval_fold_side(tbl, traverser, opp_r, &self.cards, &self.same_opp, pay, &mut ev);
                ev
            }
            ExactNode::TerminalShowdown { inv } => {
                let (win_p, tie_p, lose_p) = self.payoffs(inv, traverser);
                let opp_r = if traverser == 0 { r1 } else { r0 };
                if !self.is_turn {
                    let mut ev = vec![0.0f32; n_trav];
                    eval_showdown_side(
                        &self.tables[0], traverser, opp_r, &self.cards, &self.same_opp,
                        win_p, tie_p, lose_p, &mut ev,
                    );
                    ev
                } else {
                    // All-in on Turn: exact average over all 48 river cards (divided by 44 valid cards/pair).
                    let mut sum_ev = vec![0.0f64; n_trav];
                    let mut tmp = vec![0.0f32; n_trav];
                    for tbl in &self.tables {
                        eval_showdown_side(
                            tbl, traverser, opp_r, &self.cards, &self.same_opp,
                            win_p, tie_p, lose_p, &mut tmp,
                        );
                        for i in 0..n_trav {
                            sum_ev[i] += tmp[i] as f64;
                        }
                    }
                    let inv44 = 1.0 / 44.0;
                    sum_ev.into_iter().map(|v| (v * inv44) as f32).collect()
                }
            }
            ExactNode::Chance { chance_idx } => {
                let starting_pot = self.starting_pot;
                let rake_pct = self.rake_pct;
                let rake_cap = self.rake_cap;
                let bf = self.bubble_factors[traverser];
                let tables = &self.tables;
                let cards = &self.cards;
                let same_opp = &self.same_opp;
                let cg = &mut self.chances[chance_idx];
                let topo = &cg.topo;
                let nb = cg.branches.len();
                let nt = pool.nt;
                let chunk = (nb + nt - 1) / nt.max(1);

                let slots: Vec<Mutex<Option<&mut [RiverBranch]>>> = cg
                    .branches
                    .chunks_mut(chunk.max(1))
                    .map(|c| Mutex::new(Some(c)))
                    .collect();
                let total_mu = Mutex::new(vec![0.0f64; n_trav]);

                pool.execute(|tid, scratch| {
                    if tid >= slots.len() {
                        return;
                    }
                    let Some(bchunk) = slots[tid].lock().unwrap().take() else {
                        return;
                    };
                    let acc = &mut scratch.acc[..n_trav];
                    acc.fill(0.0);
                    for br in bchunk.iter_mut() {
                        let tbl = &tables[br.table_idx];
                        let rc = tbl.river_card;
                        scratch.rr0.copy_from_slice(r0);
                        scratch.rr1.copy_from_slice(r1);
                        for (i, &(c1, c2)) in cards[0].iter().enumerate() {
                            if c1 == rc || c2 == rc {
                                scratch.rr0[i] = 0.0;
                            }
                        }
                        for (i, &(c1, c2)) in cards[1].iter().enumerate() {
                            if c1 == rc || c2 == rc {
                                scratch.rr1[i] = 0.0;
                            }
                        }
                        Self::river_cfr(
                            topo,
                            &mut br.regrets,
                            &mut br.avg_strat,
                            tbl,
                            starting_pot,
                            rake_pct,
                            rake_cap,
                            bf,
                            cards,
                            same_opp,
                            0,
                            traverser,
                            &scratch.rr0,
                            &scratch.rr1,
                            avg_weight,
                            pos_d,
                            neg_d,
                            &mut scratch.levels,
                            &mut scratch.bev[..n_trav],
                        );
                        for i in 0..n_trav {
                            acc[i] += scratch.bev[i] as f64;
                        }
                    }
                    let mut tot = total_mu.lock().unwrap();
                    for i in 0..n_trav {
                        tot[i] += acc[i];
                    }
                });

                let total = total_mu.into_inner().unwrap();
                let inv44 = 1.0 / 44.0;
                total.into_iter().map(|v| (v * inv44) as f32).collect()
            }
            ExactNode::Decision {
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
                Self::strat_from_slice(&self.regrets[slot_offset..slot_offset + np * na], na, np, &mut strat);

                let kids: Vec<u32> = self.children[edges_offset as usize..edges_offset as usize + na].to_vec();

                if p == traverser {
                    let my_r = if p == 0 { r0 } else { r1 };
                    if avg_weight > 0.0 {
                        let av = &mut self.avg_strat[slot_offset..slot_offset + np * na];
                        for i in 0..np {
                            let wr = my_r[i] * avg_weight;
                            if wr > 0.0 {
                                let base = i * na;
                                for a in 0..na {
                                    av[base + a] += wr * strat[base + a];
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
                            self.root_cfr(kids[a], traverser, &next_r, r1, avg_weight, pos_d, neg_d, pool)
                        } else {
                            self.root_cfr(kids[a], traverser, r0, &next_r, avg_weight, pos_d, neg_d, pool)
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
                            self.root_cfr(kids[a], traverser, &next_r, r1, avg_weight, pos_d, neg_d, pool)
                        } else {
                            self.root_cfr(kids[a], traverser, r0, &next_r, avg_weight, pos_d, neg_d, pool)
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

    /// Evaluate either best-response (`best_response = true`) or exact equilibrium EV (`false`)
    /// for `traverser` against opponent's average strategy (zero heap allocations per node).
    fn eval_river_avg(
        topo: &RiverTopo,
        avg_strat: &[f32],
        regrets: &[f32],
        tbl: &RiverTable,
        starting_pot: i32,
        rake_pct: f64,
        rake_cap: i32,
        bf: f64,
        cards: &[Vec<(u8, u8)>; 2],
        same_opp: &[Vec<u16>; 2],
        nid: u32,
        traverser: usize,
        opp_r: &[f32],
        best_response: bool,
        scratch: &mut [RiverLevelScratch],
        out_ev: &mut [f32],
    ) {
        let n_trav = cards[traverser].len();
        match topo.nodes[nid as usize] {
            ExactNode::TerminalFold { winner, inv } => {
                let (win_p, _, lose_p) = Self::payoffs_raw(starting_pot, rake_pct, rake_cap, bf, inv, traverser);
                let pay = if winner as usize == traverser { win_p } else { lose_p };
                eval_fold_side(Some(tbl), traverser, opp_r, cards, same_opp, pay, &mut out_ev[..n_trav]);
            }
            ExactNode::TerminalShowdown { inv } => {
                let (win_p, tie_p, lose_p) = Self::payoffs_raw(starting_pot, rake_pct, rake_cap, bf, inv, traverser);
                eval_showdown_side(
                    tbl, traverser, opp_r, cards, same_opp,
                    win_p, tie_p, lose_p, &mut out_ev[..n_trav],
                );
            }
            ExactNode::Chance { .. } => unreachable!(),
            ExactNode::Decision {
                player,
                num_actions,
                edges_offset,
                slot_offset,
                ..
            } => {
                let p = player as usize;
                let na = num_actions as usize;
                let np = cards[p].len();
                let (cur, rest) = scratch.split_first_mut().expect("eval river scratch depth");
                let strat = &mut cur.strat[..np * na];
                Self::avg_or_regret_strat(
                    &avg_strat[slot_offset..slot_offset + np * na],
                    &regrets[slot_offset..slot_offset + np * na],
                    na,
                    np,
                    strat,
                );
                let kids = &topo.children[edges_offset as usize..edges_offset as usize + na];

                if p == traverser {
                    for a in 0..na {
                        let cev = &mut cur.child_evs[a][..np];
                        Self::eval_river_avg(
                            topo, avg_strat, regrets, tbl, starting_pot, rake_pct, rake_cap, bf,
                            cards, same_opp, kids[a], traverser, opp_r, best_response,
                            rest, cev,
                        );
                    }
                    let node_ev = &mut out_ev[..np];
                    if best_response {
                        for i in 0..np {
                            let mut best = f32::NEG_INFINITY;
                            for a in 0..na {
                                let v = cur.child_evs[a][i];
                                if v > best {
                                    best = v;
                                }
                            }
                            node_ev[i] = best;
                        }
                    } else {
                        node_ev.fill(0.0);
                        for a in 0..na {
                            let cev = &cur.child_evs[a][..np];
                            for i in 0..np {
                                node_ev[i] += strat[i * na + a] * cev[i];
                            }
                        }
                    }
                } else {
                    let node_ev = &mut out_ev[..n_trav];
                    node_ev.fill(0.0);
                    let next_r = &mut cur.next_r[..np];
                    let tmp_ev = &mut cur.child_evs[0][..n_trav];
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
                        Self::eval_river_avg(
                            topo, avg_strat, regrets, tbl, starting_pot, rake_pct, rake_cap, bf,
                            cards, same_opp, kids[a], traverser, next_r, best_response,
                            rest, tmp_ev,
                        );
                        for i in 0..n_trav {
                            node_ev[i] += tmp_ev[i];
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn avg_or_regret_strat(av: &[f32], reg: &[f32], na: usize, np: usize, out: &mut [f32]) {
        let inv_na = 1.0f32 / (na as f32);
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

    fn eval_root_avg(
        &self,
        nid: u32,
        traverser: usize,
        my_r: &[f32],
        opp_r: &[f32],
        best_response: bool,
        pool: &RiverPool,
        capture_target: Option<&mut (Vec<f32>, Vec<f32>, Vec<Vec<f32>>)>,
    ) -> Vec<f32> {
        let n_trav = self.cards[traverser].len();
        match self.nodes[nid as usize] {
            ExactNode::TerminalFold { winner, inv } => {
                let (win_p, _, lose_p) = self.payoffs(inv, traverser);
                let pay = if winner as usize == traverser { win_p } else { lose_p };
                let tbl = if self.is_turn { None } else { Some(&self.tables[0]) };
                let mut ev = vec![0.0f32; n_trav];
                eval_fold_side(tbl, traverser, opp_r, &self.cards, &self.same_opp, pay, &mut ev);
                ev
            }
            ExactNode::TerminalShowdown { inv } => {
                let (win_p, tie_p, lose_p) = self.payoffs(inv, traverser);
                if !self.is_turn {
                    let mut ev = vec![0.0f32; n_trav];
                    eval_showdown_side(
                        &self.tables[0], traverser, opp_r, &self.cards, &self.same_opp,
                        win_p, tie_p, lose_p, &mut ev,
                    );
                    ev
                } else {
                    let mut sum_ev = vec![0.0f64; n_trav];
                    let mut tmp = vec![0.0f32; n_trav];
                    for tbl in &self.tables {
                        eval_showdown_side(
                            tbl, traverser, opp_r, &self.cards, &self.same_opp,
                            win_p, tie_p, lose_p, &mut tmp,
                        );
                        for i in 0..n_trav {
                            sum_ev[i] += tmp[i] as f64;
                        }
                    }
                    let inv44 = 1.0 / 44.0;
                    sum_ev.into_iter().map(|v| (v * inv44) as f32).collect()
                }
            }
            ExactNode::Chance { chance_idx } => {
                let cg = &self.chances[chance_idx];
                let topo = &cg.topo;
                let nb = cg.branches.len();
                let nt = pool.nt;
                let chunk = (nb + nt - 1) / nt.max(1);
                let opp = 1 - traverser;
                let chunks: Vec<&[RiverBranch]> = cg.branches.chunks(chunk.max(1)).collect();
                let total_mu = Mutex::new(vec![0.0f64; n_trav]);
                pool.execute(|tid, scratch| {
                    if tid >= chunks.len() {
                        return;
                    }
                    let acc = &mut scratch.acc[..n_trav];
                    acc.fill(0.0);
                    let ro = if opp == 0 { &mut scratch.rr0 } else { &mut scratch.rr1 };
                    for br in chunks[tid] {
                        let tbl = &self.tables[br.table_idx];
                        let rc = tbl.river_card;
                        ro.copy_from_slice(opp_r);
                        for (i, &(c1, c2)) in self.cards[opp].iter().enumerate() {
                            if c1 == rc || c2 == rc {
                                ro[i] = 0.0;
                            }
                        }
                        Self::eval_river_avg(
                            topo,
                            &br.avg_strat,
                            &br.regrets,
                            tbl,
                            self.starting_pot,
                            self.rake_pct,
                            self.rake_cap,
                            self.bubble_factors[traverser],
                            &self.cards,
                            &self.same_opp,
                            0,
                            traverser,
                            ro,
                            best_response,
                            &mut scratch.levels,
                            &mut scratch.bev[..n_trav],
                        );
                        for i in 0..n_trav {
                            acc[i] += scratch.bev[i] as f64;
                        }
                    }
                    let mut tot = total_mu.lock().unwrap();
                    for i in 0..n_trav {
                        tot[i] += acc[i];
                    }
                });
                let total = total_mu.into_inner().unwrap();
                let inv44 = 1.0 / 44.0;
                total.into_iter().map(|v| (v * inv44) as f32).collect()
            }
            ExactNode::Decision {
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
                Self::avg_or_regret_strat(
                    &self.avg_strat[slot_offset..slot_offset + np * na],
                    &self.regrets[slot_offset..slot_offset + np * na],
                    na,
                    np,
                    &mut strat,
                );
                let kids = &self.children[edges_offset as usize..edges_offset as usize + na];

                if p == traverser {
                    let mut cap = capture_target;
                    let mut child_evs = Vec::with_capacity(na);
                    let mut next_my = vec![0.0f32; np];
                    for a in 0..na {
                        for i in 0..np {
                            next_my[i] = my_r[i] * strat[i * na + a];
                        }
                        let cev = self.eval_root_avg(
                            kids[a],
                            traverser,
                            &next_my,
                            opp_r,
                            best_response,
                            pool,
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
                        let cev = self.eval_root_avg(
                            kids[a],
                            traverser,
                            my_r,
                            &next_r,
                            best_response,
                            pool,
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

    /// Exact exploitability as % of starting pot (`0.5 * (BR0 + BR1 - EQ0 - EQ1) / starting_pot * 100`).
    fn exploitability_pct(&self, pool: &RiverPool) -> f64 {
        let den0 = valid_opp_denom(0, &self.init_weights[1], &self.cards, &self.same_opp);
        let mut tot_pairs = 0.0f64;
        for (i, &w) in self.init_weights[0].iter().enumerate() {
            tot_pairs += (w as f64) * den0[i];
        }
        if tot_pairs <= 1e-12 || self.starting_pot <= 0 {
            return 0.0;
        }
        let br0 = self.eval_root_avg(0, 0, &self.init_weights[0], &self.init_weights[1], true, pool, None);
        let br1 = self.eval_root_avg(0, 1, &self.init_weights[1], &self.init_weights[0], true, pool, None);
        let eq0 = self.eval_root_avg(0, 0, &self.init_weights[0], &self.init_weights[1], false, pool, None);
        let eq1 = self.eval_root_avg(0, 1, &self.init_weights[1], &self.init_weights[0], false, pool, None);

        let mut s_br = 0.0f64;
        let mut s_eq = 0.0f64;
        for i in 0..self.init_weights[0].len() {
            let w = self.init_weights[0][i] as f64;
            s_br += w * (br0[i] as f64);
            s_eq += w * (eq0[i] as f64);
        }
        for i in 0..self.init_weights[1].len() {
            let w = self.init_weights[1][i] as f64;
            s_br += w * (br1[i] as f64);
            s_eq += w * (eq1[i] as f64);
        }
        let expl_chips = 0.5 * (s_br - s_eq) / tot_pairs;
        (expl_chips / self.starting_pot as f64) * 100.0
    }

    fn compute_carry_ranges(&self, obs: &[ObservedAction]) -> (bool, Vec<Vec<(String, f32)>>) {
        let root_p = match self.nodes.first() {
            Some(ExactNode::Decision { player, .. }) => *player as usize,
            _ => 0,
        };
        let opp_of_root = 1 - root_p;
        let w0 = if self.is_safe_resolved && opp_of_root == 0 {
            self.safe_opp_reach.as_deref().unwrap_or(&self.init_weights[0])
        } else {
            &self.init_weights[0]
        };
        let w1 = if self.is_safe_resolved && opp_of_root == 1 {
            self.safe_opp_reach.as_deref().unwrap_or(&self.init_weights[1])
        } else {
            &self.init_weights[1]
        };
        let mut reaches = [
            w0.iter().map(|&w| w as f64).collect::<Vec<f64>>(),
            w1.iter().map(|&w| w as f64).collect::<Vec<f64>>(),
        ];
        let eff_obs = if obs.len() >= self.root_obs_len {
            &obs[self.root_obs_len..]
        } else {
            &[]
        };
        let mut nid = 0u32;
        for o in eff_obs {
            let ExactNode::Decision {
                player,
                num_actions,
                edges_offset,
                slot_offset,
                ..
            } = self.nodes[nid as usize]
            else {
                break;
            };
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
            let before_sum: f64 = reaches[p].iter().sum();
            let mut next_r = vec![0.0f64; np];
            let mut after_sum = 0.0f64;
            for li in 0..np {
                let v = reaches[p][li] * (strat[li * na + ai] as f64);
                next_r[li] = v;
                after_sum += v;
            }
            soft_carry_update(&mut reaches[p], &next_r, before_sum, after_sum);
            nid = kids[ai];
        }
        let street_ended = !matches!(self.nodes[nid as usize], ExactNode::Decision { .. });
        let mut out = Vec::with_capacity(2);
        for p in 0..2 {
            let max_r = reaches[p].iter().copied().fold(0.0f64, f64::max);
            let scale = if max_r > 0.0 { 1.0 / max_r } else { 1.0 };
            let mut list = Vec::new();
            for (li, &(cidx, _)) in self.combos[p].iter().enumerate() {
                let w = (reaches[p][li] * scale) as f32;
                if w > 1e-4 {
                    let (c1, c2) = combo_cards(cidx as usize);
                    list.push((format_combo(c1, c2), w));
                }
            }
            out.push(list);
        }
        (street_ended, out)
    }

    pub(crate) fn extract_carry_only(&self, obs: &[ObservedAction], elapsed_ms: f64) -> SearchResult {
        let (street_ended, carry_ranges) = self.compute_carry_ranges(obs);
        SearchResult {
            iterations: self.iterations,
            elapsed_ms,
            num_nodes: self.nodes.len(),
            num_leaves: self.chances.len(),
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

    /// Compute the relative reach fraction (`after_sum / before_sum`) of the final observed action
    /// `obs[k-1]` in this solved base tree. Low values (`< 0.08`) indicate a rare/off-equilibrium
    /// branch where street-root solving may have drifted and Reach-Safe re-solving should trigger.
    pub(crate) fn last_edge_reach_frac(&self, obs: &[ObservedAction]) -> Option<f64> {
        let k = obs.len();
        if k == 0 {
            return Some(1.0);
        }
        let mut reaches = [
            self.init_weights[0].iter().map(|&w| w as f64).collect::<Vec<f64>>(),
            self.init_weights[1].iter().map(|&w| w as f64).collect::<Vec<f64>>(),
        ];
        let mut nid = 0u32;
        for (step, o) in obs.iter().enumerate() {
            let ExactNode::Decision {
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

    /// Extract exact Reach-Safe context `(hero_reach, opp_prior, v_alt_cfv)` right BEFORE
    /// `acting_opp` took the final observed action (at the end of `parent_obs`).
    ///
    /// `v_alt_cfv[o]` is `acting_opp`'s exact counterfactual best-response value against Hero's
    /// trunk strategy in `self` at `nid_parent`, weighted by the normalized `hero_reach` vector
    /// (Brown & Sandholm 2017 Theorem 1: guarantees subgame solving never increases exploitability).
    fn extract_safe_context(
        &self,
        parent_obs: &[ObservedAction],
        acting_opp: usize,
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
            let ExactNode::Decision {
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
                // Keep exact Hero reach whenever non-degenerate; soft-blend only on collapse
                if before_sum > 1e-12 && after_sum / before_sum >= 1e-4 {
                    reaches[p] = next_r;
                } else {
                    soft_carry_update(&mut reaches[p], &next_r, before_sum, after_sum);
                }
            } else {
                // Always retain 4% trembling-hand trap mass on Opponent's earlier same-street actions
                soft_carry_update(&mut reaches[p], &next_r, before_sum, after_sum);
            }
            nid = kids[ai];
        }

        // Verify `nid` is indeed `acting_opp`'s decision node right before the off-tree / rare action.
        match self.nodes[nid as usize] {
            ExactNode::Decision { player, .. } if player as usize == acting_opp => {}
            _ => return None,
        }

        // Rescale both vectors cleanly to max = 1.0 BEFORE computing `v_alt_cfv` so `v_alt_cfv`
        // and `ev_enter` inside the subgame share the EXACT same `hero_reach` scale with zero underflow.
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
            // Opponent has not acted on this street yet: exact street-entry weights
            let fmx = self.init_weights[acting_opp].iter().copied().fold(0.0f32, f32::max).max(1e-12);
            opp_prior = self.init_weights[acting_opp].iter().map(|&v| v / fmx).collect();
        }

        let pool_nt = if self.is_turn && !self.chances.is_empty() {
            num_threads.max(1)
        } else {
            1
        };
        let max_depth = self.chances.iter().map(|c| c.topo.max_depth).max().unwrap_or(1);
        let max_na = self.chances.iter().map(|c| c.topo.max_na).max().unwrap_or(1);
        let pool = RiverPool::new(pool_nt, self.cards[0].len(), self.cards[1].len(), max_depth, max_na);

        let v_alt_cfv = self.eval_root_avg(
            nid,
            acting_opp,
            &opp_prior,
            &hero_reach,
            true, // Exact Brown & Sandholm Theorem 1 best-response counterfactual bound!
            &pool,
            None,
        );
        Some((hero_reach, opp_prior, v_alt_cfv))
    }

    /// Solve a HU Turn or River subgame rooted directly at `obs_root = &req.actions_so_far[..obs_root_len]`
    /// using **Reach-Safe / Maxmargin Subgame Re-solving** (Moravčík et al. 2016; Brown & Sandholm 2017):
    ///
    /// - Above the rooted subgame `S`, Opponent has a 2-action gadget `{OPT_OUT -> v_alt_cfv[o], ENTER -> S}`.
    /// - Any opponent combo `o` (including pure air bluffs like `72o`!) whose `ENTER` EV exceeds its
    ///   trunk best-response value `v_alt_cfv[o]` immediately enters `S`, forcing Hero to defend at/above
    ///   MDF with optimal blockers until `max_o [EV_opp(ENTER, o) - v_alt(o)] <= 0`.
    /// - When Hero beats `v_alt` for every opponent combo (`sum(r_opp_enter) -> 0`), a smooth Maxmargin
    ///   shift lowers the gadget baseline to `max_gap` so Hero maximizes its safety margin instead of
    ///   stalling on zero reach.
    pub(crate) fn solve_reach_safe_subgame(
        base: &ExactHuGame,
        req: &SearchRequest,
        obs_root_len: usize,
        budget_secs: f64,
    ) -> Option<(ExactHuGame, SearchResult)> {
        if obs_root_len == 0 || obs_root_len > req.actions_so_far.len() {
            return None;
        }
        let t0 = Instant::now();
        let obs_root = &req.actions_so_far[..obs_root_len];
        let init_st = Self::replay_obs_state(base.eff_stack, base.is_turn, obs_root)?;
        let hero = init_st.to_act as usize;
        let opp = 1 - hero;
        // Normalize convergence/safety margins by the CONTESTED pot BEFORE Opponent's uncalled bet
        // (never by an uncalled 20-40x shove, which would loosen the target by 20-40x!).
        let pot_norm = (base.starting_pot + 2 * init_st.inv[0].min(init_st.inv[1])).max(base.starting_pot).max(1) as f64;

        let (hero_reach, opp_prior, v_alt_cfv) =
            base.extract_safe_context(&obs_root[..obs_root_len - 1], opp, req.num_threads)?;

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

        let nt = req.num_threads.max(1);
        let pool_nt = if game.is_turn && !game.chances.is_empty() { nt } else { 1 };
        let max_depth = game.chances.iter().map(|c| c.topo.max_depth).max().unwrap_or(1);
        let max_na = game.chances.iter().map(|c| c.topo.max_na).max().unwrap_or(1);
        let pool = RiverPool::new(pool_nt, game.cards[0].len(), game.cards[1].len(), max_depth, max_na);

        let max_iters: u64 = if req.max_iterations > 0 {
            req.max_iterations
        } else if game.is_turn && !game.chances.is_empty() {
            600
        } else {
            // River or Turn all-in (0 chance nodes!): allow up to 2400 iters (still capped by
            // `budget_secs * 0.94`) so deep-SPR River 3-bet Reach-Safe subgames converge cleanly.
            2400
        };
        let target_pct = req.target_exploit_pct.unwrap_or(TARGET_EXPLOIT_PCT).max(1e-4);
        let check_every: u64 = if game.is_turn && !game.chances.is_empty() { 30 } else { 25 };
        let warmup_iters: u64 = 5;

        let mut gadget_reg = vec![[0.0f32; 2]; n_opp];
        let mut gadget_avg = vec![[0.0f32; 2]; n_opp];
        let mut p_enter = vec![0.5f32; n_opp];
        let mut r_opp_enter = vec![0.0f32; n_opp];
        let mut v_alt_shift: f64 = 0.0; // 0.0 = exact Reach-Safe; <0 if Maxmargin engages
        let mut shift_locked: bool = false;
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

            // 1. Compute Opponent's current gadget strategy `p_enter[o]` via regret matching.
            let mut enter_sum = 0.0f64;
            for o in 0..n_opp {
                let r_out = gadget_reg[o][0].max(0.0);
                let r_in = gadget_reg[o][1].max(0.0);
                let pe = if r_out + r_in > 0.0 {
                    r_in / (r_out + r_in)
                } else {
                    0.5
                };
                p_enter[o] = pe;
                let re = opp_prior[o] * pe;
                r_opp_enter[o] = re;
                enter_sum += re as f64;
            }
            // Safeguard: if all opponent combos chose OPT_OUT on this iter, keep a gentle prior
            // entering so Hero's strategy never freezes on zero reach.
            if enter_sum <= 1e-8 * opp_prior_sum {
                for o in 0..n_opp {
                    p_enter[o] = 0.5;
                    r_opp_enter[o] = opp_prior[o] * 0.5;
                }
            }

            // 2. Hero DCFR traversal inside `S` against Opponent's entering distribution `r_opp_enter`.
            if hero == 0 {
                game.root_cfr(0, 0, &hero_reach, &r_opp_enter, w, pos_d, neg_d, &pool);
            } else {
                game.root_cfr(0, 1, &r_opp_enter, &hero_reach, w, pos_d, neg_d, &pool);
            }

            // 3. Opponent DCFR traversal inside `S` + Reach-Safe / Maxmargin gadget regret update.
            let ev_enter = if opp == 0 {
                game.root_cfr(0, 0, &r_opp_enter, &hero_reach, w, pos_d, neg_d, &pool)
            } else {
                game.root_cfr(0, 1, &hero_reach, &r_opp_enter, w, pos_d, neg_d, &pool)
            };

            // Track Opponent's worst-case excess `max_gap` over true `v_alt_cfv`.
            let mut max_gap = f64::NEG_INFINITY;
            for o in 0..n_opp {
                if opp_prior[o] > 1e-7 && hero_denom[o] > 1e-12 {
                    let g = (ev_enter[o] as f64 - v_alt_cfv[o] as f64) / hero_denom[o];
                    if g > max_gap {
                        max_gap = g;
                    }
                }
            }
            // Monotonic, oscillation-free Maxmargin shift (Moravcik et al. 2016):
            // - At iter 15..=25, if every opponent combo strictly loses vs true `v_alt_cfv` and
            //   entering mass is low, engage Maxmargin ONCE to `max_gap - 0.005 * pot_norm` and
            //   reset `avg_strat` cleanly.
            // - If Hero ever leaks > 0 vs true `v_alt_cfv` afterward, snap `v_alt_shift` back to
            //   `0.0` and lock it permanently so Reach-Safe safety always dominates with zero
            //   ping-pong oscillation.
            if !shift_locked && it <= 60 && max_gap.is_finite() {
                if v_alt_shift < 0.0 && max_gap > 0.002 * pot_norm {
                    v_alt_shift = 0.0;
                    shift_locked = true;
                    avg_start_iter = it;
                    game.avg_strat.fill(0.0);
                    for cg in &mut game.chances {
                        for br in &mut cg.branches {
                            br.avg_strat.fill(0.0);
                        }
                    }
                    for g in &mut gadget_avg {
                        *g = [0.0, 0.0];
                    }
                    for g in &mut gadget_reg {
                        *g = [0.0, 0.0];
                    }
                } else if v_alt_shift == 0.0
                    && it >= 15
                    && it <= 25
                    && enter_sum < 0.02 * opp_prior_sum
                    && max_gap < -0.002 * pot_norm
                {
                    v_alt_shift = (max_gap - 0.005 * pot_norm).min(0.0);
                    avg_start_iter = it;
                    game.avg_strat.fill(0.0);
                    for cg in &mut game.chances {
                        for br in &mut cg.branches {
                            br.avg_strat.fill(0.0);
                        }
                    }
                    for g in &mut gadget_avg {
                        *g = [0.0, 0.0];
                    }
                    for g in &mut gadget_reg {
                        *g = [0.0, 0.0];
                    }
                }
            }

            for o in 0..n_opp {
                let pe = p_enter[o];
                let po = 1.0 - pe;
                let v_out = v_alt_cfv[o] + (v_alt_shift * hero_denom[o]) as f32;
                let v_in = ev_enter[o];
                let v_node = po * v_out + pe * v_in;

                let r0 = gadget_reg[o][0];
                let d0 = if r0 > 0.0 { r0 * pos_d } else { r0 * neg_d };
                gadget_reg[o][0] = d0 + (v_out - v_node);

                let r1 = gadget_reg[o][1];
                let d1 = if r1 > 0.0 { r1 * pos_d } else { r1 * neg_d };
                gadget_reg[o][1] = d1 + (v_in - v_node);

                if w > 0.0 && opp_prior[o] > 0.0 {
                    let ww = opp_prior[o] * w;
                    gadget_avg[o][0] += ww * po;
                    gadget_avg[o][1] += ww * pe;
                }
            }
            iters_done = it;

            // 4. Periodic safety & Nash convergence check on the exact Reach-Safe Gadget game:
            //    verifies BOTH Opponent safety (no combo profitably exploits `v_alt_cfv`) AND
            //    Hero conditional optimality inside `S` (normalized by `enter_pairs`, NEVER `tot_pairs`).
            if it >= check_every && (it % check_every == 0) {
                let mut r_opp_cur = vec![0.0f32; n_opp];
                for o in 0..n_opp {
                    let s0 = gadget_avg[o][0].max(0.0);
                    let s1 = gadget_avg[o][1].max(0.0);
                    let pe_avg = if s0 + s1 > 0.0 { s1 / (s0 + s1) } else { p_enter[o] };
                    r_opp_cur[o] = opp_prior[o] * pe_avg;
                }
                let br_opp = game.eval_root_avg(0, opp, &opp_prior, &hero_reach, true, &pool, None);
                let eq_opp = game.eval_root_avg(0, opp, &opp_prior, &hero_reach, false, &pool, None);
                let br_hero = game.eval_root_avg(0, hero, &hero_reach, &r_opp_cur, true, &pool, None);
                let eq_hero = game.eval_root_avg(0, hero, &hero_reach, &r_opp_cur, false, &pool, None);

                let mut opp_gap_sum = 0.0f64;
                let mut opp_excess_sum = 0.0f64;
                let mut max_combo_excess = 0.0f64;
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
                        let ex_per_combo = excess / hero_denom[o];
                        if ex_per_combo > max_combo_excess {
                            max_combo_excess = ex_per_combo;
                        }
                    }
                }
                let mut hero_gap_sum = 0.0f64;
                for h in 0..hero_reach.len() {
                    let w_h = hero_reach[h] as f64;
                    if w_h > 0.0 {
                        hero_gap_sum += w_h * ((br_hero[h] as f64) - (eq_hero[h] as f64)).max(0.0);
                    }
                }
                let opp_expl_pct = if tot_pairs > 1e-12 {
                    (opp_gap_sum / tot_pairs) / pot_norm * 100.0
                } else {
                    0.0
                };
                let hero_expl_pct = if enter_pairs > 1e-9 * tot_pairs.max(1e-12) {
                    (hero_gap_sum / enter_pairs) / pot_norm * 100.0
                } else {
                    100.0
                };
                let gadget_expl_pct = 0.5 * (opp_expl_pct + hero_expl_pct);
                let opp_excess_pct = if tot_pairs > 1e-12 {
                    (opp_excess_sum / tot_pairs) / pot_norm * 100.0
                } else {
                    0.0
                };
                let max_combo_excess_pct = (max_combo_excess / pot_norm) * 100.0;
                let metric = gadget_expl_pct.max(opp_excess_pct);
                last_exploit = Some(metric);
                let min_iters: u64 = (avg_start_iter + if game.chances.is_empty() { 180 } else { 60 }).min(max_iters);
                if metric <= target_pct
                    && max_combo_excess_pct <= (target_pct * 4.0).max(0.5)
                    && it >= min_iters
                {
                    converged = true;
                    break;
                }
            }

            if req.max_iterations == 0 && t0.elapsed().as_secs_f64() >= budget_secs * 0.94 {
                break;
            }
        }

        // Compute Opponent's average equilibrium entering reach `r_opp_avg` for EVs & carry ranges.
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
            // Normalize max to 1.0 cleanly
            let mx = r_opp_avg.iter().copied().fold(0.0f32, f32::max).max(1e-12);
            for v in &mut r_opp_avg {
                *v /= mx;
            }
        }

        if last_exploit.is_none() {
            let br_opp = game.eval_root_avg(0, opp, &opp_prior, &hero_reach, true, &pool, None);
            let mut sum_pos_gain = 0.0f64;
            let mut tot_pairs = 0.0f64;
            for o in 0..n_opp {
                let w_o = opp_prior[o] as f64;
                if w_o <= 0.0 || hero_denom[o] <= 1e-12 {
                    continue;
                }
                tot_pairs += w_o * hero_denom[o];
                let gain = (br_opp[o] as f64) - (v_alt_cfv[o] as f64);
                if gain > 0.0 {
                    sum_pos_gain += w_o * gain;
                }
            }
            let opp_excess_pct = if tot_pairs > 1e-12 {
                (sum_pos_gain / tot_pairs) / pot_norm * 100.0
            } else {
                0.0
            };
            last_exploit = Some(opp_excess_pct);
            converged = opp_excess_pct <= target_pct;
        }

        game.iterations = iters_done;
        game.last_exploit = last_exploit;
        game.converged = converged;
        game.safe_opp_reach = Some(r_opp_avg);

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let res = game.extract_result(req, 0, elapsed_ms, false, Some(&pool));
        Some((game, res))
    }

    /// Check whether every action in `obs` matches an existing edge in this solved tree without
    /// needing off-tree bet injection. Returns the matched node ID on a clean match, else `None`.
    pub(crate) fn try_match_path(&self, obs: &[ObservedAction]) -> Option<u32> {
        let mut nid = 0u32;
        for o in obs {
            let ExactNode::Decision {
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

    /// Extract exact strategy, EVs (with low-reach EV guard), and soft-smoothed carry ranges at
    /// `matched_nid` from this solved `ExactHuGame`.
    pub(crate) fn extract_result(
        &mut self,
        req: &SearchRequest,
        matched_nid: u32,
        elapsed_ms: f64,
        cache_hit: bool,
        pool_opt: Option<&RiverPool>,
    ) -> SearchResult {
        self.target_node = matched_nid;
        let mut target_player = None;
        let mut actions = Vec::new();
        let mut range_freqs = Vec::new();
        let mut hero_freqs = None;
        let mut hero_evs_bb = None;
        let mut combos_out = Vec::new();

        if let ExactNode::Decision {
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

            // Extract exact average strategy at target_node.
            let mut strat = vec![0.0f32; np * na];
            Self::avg_or_regret_strat(
                &self.avg_strat[slot_offset..slot_offset + np * na],
                &self.regrets[slot_offset..slot_offset + np * na],
                na,
                np,
                &mut strat,
            );

            // Capture exact reaches and per-action CFVs at target_node.
            let mut captured = (Vec::new(), Vec::new(), Vec::new());
            let root_p = match self.nodes.first() {
                Some(ExactNode::Decision { player, .. }) => *player as usize,
                _ => 0,
            };
            let opp_of_root = 1 - root_p;
            let my_init: &[f32] = if self.is_safe_resolved && p == opp_of_root {
                self.safe_opp_reach.as_deref().unwrap_or(&self.init_weights[p])
            } else {
                &self.init_weights[p]
            };
            let opp_init: &[f32] = if self.is_safe_resolved && (1 - p) == opp_of_root {
                self.safe_opp_reach.as_deref().unwrap_or(&self.init_weights[1 - p])
            } else {
                &self.init_weights[1 - p]
            };
            if let Some(pool) = pool_opt {
                self.eval_root_avg(0, p, my_init, opp_init, false, pool, Some(&mut captured));
            } else {
                let pool_nt = if self.is_turn && !self.chances.is_empty() {
                    req.num_threads.max(1)
                } else {
                    1
                };
                let max_depth = self.chances.iter().map(|c| c.topo.max_depth).max().unwrap_or(1);
                let max_na = self.chances.iter().map(|c| c.topo.max_na).max().unwrap_or(1);
                let tmp_pool =
                    RiverPool::new(pool_nt, self.cards[0].len(), self.cards[1].len(), max_depth, max_na);
                self.eval_root_avg(0, p, my_init, opp_init, false, &tmp_pool, Some(&mut captured));
            }
            let (my_reach, opp_reach, child_cfvs) = captured;
            let denom = if opp_reach.len() == self.cards[1 - p].len() {
                valid_opp_denom(p, &opp_reach, &self.cards, &self.same_opp)
            } else {
                vec![0.0; np]
            };

            let node_pot_bb = (pot.max(self.starting_pot) as f64) / (CHIPS_PER_BB as f64);
            let well_converged = self.last_exploit.unwrap_or(99.0) <= 1.5;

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

                // Low-reach EV guard:
                // 1) When a combo's reach at `target_node` dropped below 1% of its initial weight,
                //    `avg_strat` can be frozen at stale early-iteration noise while `regrets`
                //    (which update without `my_r`) continued converging. Prefer current regrets.
                let mut probs: Vec<f64> = if rel_reach < 0.01 {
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

                // 2) Prune strictly dominated EV-losing actions:
                //    - At converged street-root nodes: prune any action worse than `best_ev` by `ev_tol`.
                //    - At Reach-Safe / Maxmargin nodes: NEVER prune `Fold` or `Call` (which preserves
                //      MDF bluff-catcher defense against off-tree overbets!), but DO prune grossly
                //      dominated aggressive `Raise`/`AllIn` actions (e.g. unconverged 12x-pot bluffs
                //      losing >12% pot and >2bb vs calling/folding).
                if has_evs && na > 1 {
                    let best_ev = evs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut keep_sum = 0.0f64;
                    let mut pruned = false;
                    if !self.is_safe_resolved && well_converged {
                        let ev_tol = if rel_reach < 0.05 {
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
            num_nodes: self.total_nodes_count,
            num_leaves: 0,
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
}

/// Solve an exact HU Turn/River game and return both the solved tree (for reuse) and its result.
pub(crate) fn solve_exact_hu_game(req: &SearchRequest) -> Option<(ExactHuGame, SearchResult)> {
    solve_exact_hu_game_with_init(req, None)
}

/// Solve an exact HU Turn/River subgame rooted directly at an arbitrary mid-street state
/// (used by Multiway Exact HU Fold-Down Takeover whenever a 3..=8 player pot folds down to
/// exactly 2 surviving players along `actions_so_far`).
pub(crate) fn solve_exact_hu_folddown(
    req: &SearchRequest,
    init_inv: [i32; 2],
    high_bet: i32,
    last_raise_inc: i32,
    num_raises: u8,
    acted_mask: u8,
    to_act: u8,
) -> Option<SearchResult> {
    let init_st = HuBuildState {
        street: if req.board.len() == 4 { 2 } else { 3 },
        inv: init_inv,
        street_bet: init_inv,
        high_bet,
        last_raise_inc,
        num_raises,
        acted_mask,
        to_act,
    };
    solve_exact_hu_game_with_init(req, Some(init_st)).map(|(_, res)| res)
}

fn solve_exact_hu_game_with_init(
    req: &SearchRequest,
    custom_init: Option<HuBuildState>,
) -> Option<(ExactHuGame, SearchResult)> {
    init_tables();
    let t0 = Instant::now();
    let mut game = ExactHuGame::build_with_init_state(req, custom_init)?;
    let nt = req.num_threads.max(1);
    let budget_secs = req.time_budget_ms as f64 / 1000.0;
    let max_iters: u64 = if req.max_iterations > 0 {
        req.max_iterations
    } else if req.target_exploit_pct.is_some() {
        if game.is_turn { 2000 } else { 5000 }
    } else if game.is_turn {
        800
    } else {
        3000
    };
    let target_exploit_pct = req.target_exploit_pct.unwrap_or(TARGET_EXPLOIT_PCT).max(1e-4);
    let check_every: u64 = if game.is_turn { 40 } else { 25 };
    let warmup_iters: u64 = 5;

    let pool_nt = if game.is_turn && !game.chances.is_empty() { nt } else { 1 };
    let max_depth = game.chances.iter().map(|c| c.topo.max_depth).max().unwrap_or(1);
    let max_na = game.chances.iter().map(|c| c.topo.max_na).max().unwrap_or(1);
    let pool = RiverPool::new(pool_nt, game.cards[0].len(), game.cards[1].len(), max_depth, max_na);

    let mut iters_done = 0u64;
    let mut last_exploit: Option<f64> = None;
    let mut converged = false;
    let r0 = game.init_weights[0].clone();
    let r1 = game.init_weights[1].clone();

    for it in 1..=max_iters {
        if crate::search::is_search_cancelled() {
            return None;
        }
        // Alternating fused DCFR (Brown & Sandholm 2019: alpha=1.5, beta=0 -> neg_d=0.5, gamma=3.0).
        // Short warmup prevents iter-1 uniform noise from freezing in 0-reach subtrees; cubic
        // weighting `(it - warmup)^3` mirrors `(t/(t+1))^3` discounting at zero memory cost.
        let tf = it as f64;
        let ta = tf.powf(1.5);
        let pos_d = (ta / (ta + 1.0)) as f32;
        let neg_d = 0.5f32;
        let w = if it > warmup_iters {
            ((it - warmup_iters) as f32).powi(3)
        } else {
            0.0
        };
        game.root_cfr(0, 0, &r0, &r1, w, pos_d, neg_d, &pool);
        game.root_cfr(0, 1, &r0, &r1, w, pos_d, neg_d, &pool);
        iters_done = it;

        if it >= check_every && (it % check_every == 0) {
            let exp = game.exploitability_pct(&pool);
            last_exploit = Some(exp);
            if exp <= target_exploit_pct {
                converged = true;
                break;
            }
        }
        if req.max_iterations == 0 && t0.elapsed().as_secs_f64() >= budget_secs * 0.94 {
            break;
        }
    }
    if last_exploit.is_none() {
        let exp = game.exploitability_pct(&pool);
        last_exploit = Some(exp);
        if exp <= target_exploit_pct {
            converged = true;
        }
    }

    game.iterations = iters_done;
    game.last_exploit = last_exploit;
    game.converged = converged;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let target = game.target_node;
    let res = game.extract_result(req, target, elapsed_ms, false, Some(&pool));
    Some((game, res))
}

/// Exact solved Turn PBS summary used by `TurnValueNet` training data generation (`gen-turn-data`).
pub(crate) struct TurnExactCfvSample {
    pub cards: [Vec<(u8, u8)>; 2],
    pub init_weights: [Vec<f32>; 2],
    pub denom: [Vec<f64>; 2],
    /// Exact river checkdown equity `in [0, 1]` for each combo against the live opposing range.
    pub eq_checkdown: [Vec<f64>; 2],
    /// Exact Turn equilibrium expected value (chips per valid opponent pair, starting from `inv=[0,0]`).
    pub ev_eq_chips: [Vec<f64>; 2],
    pub exploit_pct: f64,
    pub iterations: u64,
}

/// Solve a single HU Turn PBS on `req.num_threads` (typically `1` when called inside an outer
/// parallel data-generation pool) and return exact equilibrium EVs and checkdown equities for all
/// live combos of both players.
pub(crate) fn solve_exact_hu_turn_cfvs(req: &SearchRequest) -> Option<TurnExactCfvSample> {
    if req.stacks_chips.len() != 2 || req.board.len() != 4 {
        return None;
    }
    init_tables();
    let mut game = ExactHuGame::build_with_options(req, None, true)?;
    let nt = req.num_threads.max(1);
    let max_iters: u64 = if req.max_iterations > 0 { req.max_iterations } else { 180 };
    let target_exploit_pct = req.target_exploit_pct.unwrap_or(0.35).max(1e-4);
    let check_every: u64 = 20;
    let warmup_iters: u64 = 5;

    let pool_nt = if !game.chances.is_empty() { nt } else { 1 };
    let max_depth = game.chances.iter().map(|c| c.topo.max_depth).max().unwrap_or(1);
    let max_na = game.chances.iter().map(|c| c.topo.max_na).max().unwrap_or(1);
    let pool = RiverPool::new(pool_nt, game.cards[0].len(), game.cards[1].len(), max_depth, max_na);

    let r0 = game.init_weights[0].clone();
    let r1 = game.init_weights[1].clone();
    let mut iters_done = 0u64;
    let mut last_exploit = 99.0;

    for it in 1..=max_iters {
        let tf = it as f64;
        let ta = tf.powf(1.5);
        let pos_d = (ta / (ta + 1.0)) as f32;
        let neg_d = 0.5f32;
        let w = if it > warmup_iters {
            ((it - warmup_iters) as f32).powi(3)
        } else {
            0.0
        };
        game.root_cfr(0, 0, &r0, &r1, w, pos_d, neg_d, &pool);
        game.root_cfr(0, 1, &r0, &r1, w, pos_d, neg_d, &pool);
        iters_done = it;
        if it >= 40 && (it % check_every == 0) {
            let exp = game.exploitability_pct(&pool);
            last_exploit = exp;
            if exp <= target_exploit_pct {
                break;
            }
        }
    }
    if last_exploit > 90.0 {
        last_exploit = game.exploitability_pct(&pool);
    }

    let cfv0 = game.eval_root_avg(0, 0, &r0, &r1, false, &pool, None);
    let cfv1 = game.eval_root_avg(0, 1, &r1, &r0, false, &pool, None);
    let den0 = valid_opp_denom(0, &r1, &game.cards, &game.same_opp);
    let den1 = valid_opp_denom(1, &r0, &game.cards, &game.same_opp);

    // Exact 48-river card-removal checkdown equity for every combo of both players.
    let mut acc0 = vec![0.0f64; game.cards[0].len()];
    let mut acc1 = vec![0.0f64; game.cards[1].len()];
    for tbl in &game.tables {
        eval_showdown_equity_add(tbl, 0, &r1, &game.cards, &game.same_opp, &mut acc0);
        eval_showdown_equity_add(tbl, 1, &r0, &game.cards, &game.same_opp, &mut acc1);
    }
    let inv44 = 1.0 / 44.0;
    let mut eq_cd0 = vec![0.0f64; game.cards[0].len()];
    let mut ev_eq0 = vec![0.0f64; game.cards[0].len()];
    for i in 0..game.cards[0].len() {
        if den0[i] > 1e-12 {
            eq_cd0[i] = (acc0[i] * inv44 / den0[i]).clamp(0.0, 1.0);
            ev_eq0[i] = (cfv0[i] as f64) / den0[i];
        }
    }
    let mut eq_cd1 = vec![0.0f64; game.cards[1].len()];
    let mut ev_eq1 = vec![0.0f64; game.cards[1].len()];
    for i in 0..game.cards[1].len() {
        if den1[i] > 1e-12 {
            eq_cd1[i] = (acc1[i] * inv44 / den1[i]).clamp(0.0, 1.0);
            ev_eq1[i] = (cfv1[i] as f64) / den1[i];
        }
    }

    Some(TurnExactCfvSample {
        cards: game.cards,
        init_weights: game.init_weights,
        denom: [den0, den1],
        eq_checkdown: [eq_cd0, eq_cd1],
        ev_eq_chips: [ev_eq0, ev_eq1],
        exploit_pct: last_exploit,
        iterations: iters_done,
    })
}

/// Run exact O(N) vectorized CFR+ search for HU Turn or HU River.
/// Returns `None` if the request is not a supported HU Turn/River spot (caller falls back to MCCFR).
pub fn run_exact_hu_search(req: &SearchRequest) -> Option<SearchResult> {
    solve_exact_hu_game(req).map(|(_, res)| res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{combo_index, parse_cards};
    use crate::json::Json;

    #[test]
    fn test_on_showdown_matches_bruteforce() {
        init_tables();
        let board_v = parse_cards("Kh9h4c2s7d").unwrap();
        let b5 = [board_v[0], board_v[1], board_v[2], board_v[3], board_v[4]];
        let mut bmask = 0u64;
        for &c in &b5 {
            bmask |= 1u64 << c;
        }
        // Build two realistic overlapping combo lists (~120 combos each)
        let mut combos = [Vec::new(), Vec::new()];
        let mut cards = [Vec::new(), Vec::new()];
        let mut idx_map = [[u16::MAX; NUM_COMBOS]; 2];
        let mut r_vec = [Vec::new(), Vec::new()];
        let mut idx = 0u16;
        for c1 in 0..52u8 {
            if (bmask >> c1) & 1 != 0 { continue; }
            for c2 in (c1 + 1)..52u8 {
                if (bmask >> c2) & 1 != 0 { continue; }
                let cidx = combo_index(c1, c2) as u16;
                if (idx % 7) == 0 || (idx % 11) == 0 {
                    let li = combos[0].len() as u16;
                    idx_map[0][cidx as usize] = li;
                    combos[0].push((cidx, 1.0f32));
                    cards[0].push((c1, c2));
                    r_vec[0].push(((idx % 5 + 1) as f32) * 0.2);
                }
                if (idx % 5) == 0 || (idx % 11) == 0 {
                    let li = combos[1].len() as u16;
                    idx_map[1][cidx as usize] = li;
                    combos[1].push((cidx, 1.0f32));
                    cards[1].push((c1, c2));
                    r_vec[1].push(((idx % 4 + 1) as f32) * 0.25);
                }
                idx += 1;
            }
        }
        let mut same_opp = [vec![u16::MAX; combos[0].len()], vec![u16::MAX; combos[1].len()]];
        for p in 0..2 {
            for (li, &(cidx, _)) in combos[p].iter().enumerate() {
                same_opp[p][li] = idx_map[1 - p][cidx as usize];
            }
        }

        let tbl = RiverTable::build(b5, u8::MAX, &cards);
        let win_p = 24_000.0;
        let tie_p = 6_000.0;
        let lose_p = -12_000.0;

        let mut fast = vec![0.0f32; cards[0].len()];
        eval_showdown_side(&tbl, 0, &r_vec[1], &cards, &same_opp, win_p, tie_p, lose_p, &mut fast);

        // Brute-force O(N^2) ground truth
        let mut brute = vec![0.0f64; cards[0].len()];
        for (i, &(c1, c2)) in cards[0].iter().enumerate() {
            let rk0 = evaluate7([c1, c2, b5[0], b5[1], b5[2], b5[3], b5[4]]);
            for (j, &(o1, o2)) in cards[1].iter().enumerate() {
                if c1 == o1 || c1 == o2 || c2 == o1 || c2 == o2 {
                    continue;
                }
                let rk1 = evaluate7([o1, o2, b5[0], b5[1], b5[2], b5[3], b5[4]]);
                let pay = if rk0 > rk1 { win_p } else if rk0 == rk1 { tie_p } else { lose_p };
                brute[i] += (r_vec[1][j] as f64) * pay;
            }
        }
        for i in 0..fast.len() {
            let err = (fast[i] as f64 - brute[i]).abs();
            assert!(err < 1e-1, "O(N) mismatch at {}: fast={} brute={}", i, fast[i], brute[i]);
        }
    }

    #[test]
    fn test_exact_hu_river_and_turn_converge() {
        let j_riv = Json::parse(r#"{
            "board": "Kh9h4c2s7d",
            "starting_pot_bb": 24,
            "stacks_bb": [76, 76],
            "ranges": ["KK,99,44,AKs,KQs,QJs,JTs,T9s,AhQh,Ah5h,76s,65s", "AA,KK,QQ,JJ,TT,99,AKs,AQs,KQs,QJs,AhJh,Ah5h,76s"],
            "time_budget_ms": 2000,
            "num_threads": 4
        }"#).unwrap();
        let req_riv = SearchRequest::from_json(&j_riv).unwrap();
        let mut g_riv = ExactHuGame::build(&req_riv).unwrap();
        let r0 = g_riv.init_weights[0].clone();
        let r1 = g_riv.init_weights[1].clone();
        let pool_r = RiverPool::new(1, g_riv.cards[0].len(), g_riv.cards[1].len(), 1, 1);
        for it in 1..=250 {
            let tf = it as f64;
            let ta = tf.powf(1.5);
            let pos_d = (ta / (ta + 1.0)) as f32;
            let w = (it as f32).powi(3);
            g_riv.root_cfr(0, 0, &r0, &r1, w, pos_d, 0.5, &pool_r);
            g_riv.root_cfr(0, 1, &r0, &r1, w, pos_d, 0.5, &pool_r);
        }
        let exp_riv = g_riv.exploitability_pct(&pool_r);
        assert!(exp_riv < 0.20, "HU river exploitability too high: {:.3}%", exp_riv);

        let j_trn = Json::parse(r#"{
            "board": "Kh9h4c2s",
            "starting_pot_bb": 16,
            "stacks_bb": [84, 84],
            "ranges": ["KK,99,44,KQs,QJs,JTs,T9s,Ah5h,76s", "AA,KK,QQ,99,AKs,AQs,KQs,AhJh,76s"],
            "menu": {"bet_pcts": [75], "raise_pcts": [], "bet_allin": false, "raise_allin": true, "max_raises": 2},
            "time_budget_ms": 3000,
            "num_threads": 4
        }"#).unwrap();
        let req_trn = SearchRequest::from_json(&j_trn).unwrap();
        let mut g_trn = ExactHuGame::build(&req_trn).unwrap();
        let r0t = g_trn.init_weights[0].clone();
        let r1t = g_trn.init_weights[1].clone();
        let max_d = g_trn.chances.iter().map(|c| c.topo.max_depth).max().unwrap_or(1);
        let max_a = g_trn.chances.iter().map(|c| c.topo.max_na).max().unwrap_or(1);
        let pool_t = RiverPool::new(4, g_trn.cards[0].len(), g_trn.cards[1].len(), max_d, max_a);
        for it in 1..=220 {
            let tf = it as f64;
            let ta = tf.powf(1.5);
            let pos_d = (ta / (ta + 1.0)) as f32;
            let w = (it as f32).powi(3);
            g_trn.root_cfr(0, 0, &r0t, &r1t, w, pos_d, 0.5, &pool_t);
            g_trn.root_cfr(0, 1, &r0t, &r1t, w, pos_d, 0.5, &pool_t);
        }
        let exp_trn = g_trn.exploitability_pct(&pool_t);
        assert!(exp_trn < 0.25, "HU turn exploitability too high: {:.3}%", exp_trn);
    }

    #[test]
    fn test_low_reach_ev_guard_prunes_frozen_dominated_action() {
        // River spot on `AhKd8c5s2h` where IP value-bets `AA` (top set) + `7d6d` and OOP holds
        // `3d6d` (loses to IP's entire betting range -> call is strictly dominated).
        // Corrupt OOP's `avg_strat` at `target_node` (simulating frozen early-iter noise) and
        // verify `extract_result`'s EV guard prunes the dominated call/raise to 0% -> fold 100%.
        let j = Json::parse(r#"{
            "board": "AhKd8c5s2h",
            "starting_pot_bb": 20,
            "stacks_bb": [80, 80],
            "ranges": ["KK,88,3d6d", "AA,7d6d"],
            "actions": [{"kind": "check"}, {"kind": "bet", "to_bb": 15.0}],
            "hero_player": 0,
            "hero_combo": "3d6d",
            "time_budget_ms": 1000,
            "num_threads": 2
        }"#).unwrap();
        let req = SearchRequest::from_json(&j).unwrap();
        let (mut game, _) = solve_exact_hu_game(&req).unwrap();
        let nid = game.target_node;
        if let ExactNode::Decision {
            num_actions,
            slot_offset,
            ..
        } = game.nodes[nid as usize]
        {
            let na = num_actions as usize;
            // Inject noisy uniform avg_strat on every combo at target_node
            for li in 0..game.cards[0].len() {
                for a in 0..na {
                    game.avg_strat[slot_offset + li * na + a] = 1.0;
                }
            }
        }
        let res = game.extract_result(&req, nid, 1.0, true, None);
        let hf = res.hero_freqs.expect("hero_freqs present");
        let fold_idx = res
            .actions
            .iter()
            .position(|a| a.kind == ActionKind::Fold)
            .expect("fold action present");
        assert!(
            hf[fold_idx] > 0.99,
            "EV guard should prune strictly dominated call/raise for 3d6d; iters={} exploit={:?} got {:?} evs={:?}",
            game.iterations,
            game.last_exploit,
            hf,
            res.hero_evs_bb
        );
    }

    #[test]
    fn test_node_level_spr_allin_gating_and_forced_obs() {
        // 1. Deep HU River (pot=5.5bb, stack=197.25bb, SPR=35.9): root suppresses >4x all-in and
        //    includes bet_200; facing an 8.25bb bet suppresses >3.5x raise-allin and offers raise_125.
        let j_root = Json::parse(r#"{
            "board": "3c6c4c2c9d",
            "starting_pot_bb": 5.5,
            "stacks_bb": [197.25, 197.25],
            "ranges": ["Ac6s,AA,KK,QQ", "Kd5c,AA,KK,QQ"],
            "actions": [],
            "max_iterations": 20,
            "num_threads": 2
        }"#).unwrap();
        let res_root = run_exact_hu_search(&SearchRequest::from_json(&j_root).unwrap()).unwrap();
        assert!(
            !res_root.actions.iter().any(|a| a.kind == ActionKind::AllIn),
            "SPR=36 root should not include AllIn; got {:?}",
            res_root.actions
        );
        assert!(
            res_root.actions.iter().any(|a| a.kind == ActionKind::Bet && (a.pot_pct - 200.0).abs() < 1.0),
            "deep HU river should include 200% overbet; got {:?}",
            res_root.actions
        );

        let j_face = Json::parse(r#"{
            "board": "3c6c4c2c9d",
            "starting_pot_bb": 5.5,
            "stacks_bb": [197.25, 197.25],
            "ranges": ["Ac6s,AA,KK,QQ", "Kd5c,AA,KK,QQ"],
            "actions": [{"kind": "check"}, {"kind": "bet", "to_bb": 8.25}],
            "max_iterations": 20,
            "num_threads": 2
        }"#).unwrap();
        let res_face = run_exact_hu_search(&SearchRequest::from_json(&j_face).unwrap()).unwrap();
        assert!(
            !res_face.actions.iter().any(|a| a.kind == ActionKind::AllIn),
            "SPR=8.6 raise should not include AllIn; got {:?}",
            res_face.actions
        );
        assert!(
            res_face.actions.iter().any(|a| a.kind == ActionKind::Raise && (a.pot_pct - 125.0).abs() < 1.0),
            "deep HU river should include 125% raise; got {:?}",
            res_face.actions
        );

        // 2. Once betting grows the pot (e.g. 200% bet -> 125% raise -> local raise SPR ~1.78 <= 3.5),
        //    AllIn automatically turns ON at the 3-bet node!
        let j_3b = Json::parse(r#"{
            "board": "3c6c4c2c9d",
            "starting_pot_bb": 5.5,
            "stacks_bb": [197.25, 197.25],
            "ranges": ["Ac6s,AA,KK,QQ", "Kd5c,AA,KK,QQ"],
            "actions": [
                {"kind": "bet", "to_bb": 11.0},
                {"kind": "raise", "to_bb": 45.38}
            ],
            "max_iterations": 20,
            "num_threads": 2
        }"#).unwrap();
        let res_3b = run_exact_hu_search(&SearchRequest::from_json(&j_3b).unwrap()).unwrap();
        assert!(
            res_3b.actions.iter().any(|a| a.kind == ActionKind::AllIn),
            "3-bet node with local raise SPR<=3.5 should automatically allow AllIn; got {:?}",
            res_3b.actions
        );

        // 3. Observed off-tree Villain 36x jam is still injected cleanly via `forced_obs`.
        let j_obs = Json::parse(r#"{
            "board": "3c6c4c2c9d",
            "starting_pot_bb": 5.5,
            "stacks_bb": [197.25, 197.25],
            "ranges": ["Ac6s,AA,KK,QQ", "Kd5c,AA,KK,QQ"],
            "actions": [{"kind": "allin", "to_bb": 197.25}],
            "max_iterations": 20,
            "num_threads": 2
        }"#).unwrap();
        let res_obs = run_exact_hu_search(&SearchRequest::from_json(&j_obs).unwrap()).unwrap();
        assert_eq!(res_obs.target_player, Some(1));
        assert!(res_obs.actions.iter().any(|a| a.kind == ActionKind::Fold));
        assert!(res_obs.actions.iter().any(|a| a.kind == ActionKind::AllIn));
    }

    #[test]
    fn test_dynamic_turn_max_raises_3_on_raised_turn() {
        // HU Turn facing a check-raise (like 10291500 Quads As5d vs 99 on 5h9h5s5c):
        // default Turn menu dynamically upgrades to max_raises=3 and enables Turn 3-bet + AllIn
        // (local raise SPR = 168 / 64 = 2.625 <= 3.5).
        let j = Json::parse(r#"{
            "board": "5h9h5s5c",
            "starting_pot_bb": 19.28,
            "stacks_bb": [190.36, 190.36],
            "ranges": ["99,AA,KK,QQ,A9s,KhQh", "As5d,AA,KK,QQ,JJ,TT,AhKh"],
            "actions": [
                {"kind": "check"},
                {"kind": "bet", "to_bb": 9.64},
                {"kind": "raise", "to_bb": 22.36}
            ],
            "hero_player": 1,
            "hero_combo": "As5d",
            "max_iterations": 40,
            "num_threads": 2
        }"#).unwrap();
        let req = SearchRequest::from_json(&j).unwrap();
        assert_eq!(req.menu.max_raises, 3, "raised HU turn should unlock max_raises=3");
        let res = run_exact_hu_search(&req).unwrap();
        assert!(
            res.actions.iter().any(|a| a.kind == ActionKind::Raise),
            "raised HU turn should offer Turn 3-bet Raise; got {:?}",
            res.actions
        );
        assert!(
            res.actions.iter().any(|a| a.kind == ActionKind::AllIn),
            "raised HU turn at local SPR 2.63 should offer Turn 3-bet AllIn; got {:?}",
            res.actions
        );
    }

    #[test]
    fn test_reach_safe_defends_mdf_vs_offtree_turn_and_river_allin_shoves() {
        // Reproduce the exact Milestone 1 LBR killer leak:
        // 1) Deep HU River (pot=10bb, stacks=195bb) facing off-tree 195bb all-in shove!
        //    Exact MDF against a 0%-equity bluff shove is 10 / (10 + 195) = 4.88%.
        //    Reach-Safe / Maxmargin MUST defend at or above MDF so air bluff-shoves lose EV.
        let r_wide = "AA,KK,QQ,JJ,TT,99,88,77,66,55,44,33,22,AKs,AQs,AJs,ATs,A9s,A5s,KQs,KJs,QJs,JTs,T9s,98s,87s,76s,65s,AKo,AQo,AJo,KQo,72o,83o,94o";
        let j_riv_safe = Json::parse(&format!(
            r#"{{
                "board": "Kh9h4c2s7d",
                "starting_pot_bb": 10.0,
                "stacks_bb": [195.0, 195.0],
                "ranges": ["{r}", "{r}"],
                "actions": [{{"kind": "allin", "to_bb": 195.0}}],
                "safe_resolve": true,
                "time_budget_ms": 2000,
                "num_threads": 4
            }}"#,
            r = r_wide
        ))
        .unwrap();
        let req_riv = SearchRequest::from_json(&j_riv_safe).unwrap();
        let res_riv = crate::search::run_search(&req_riv, None);
        let fold_idx = res_riv
            .actions
            .iter()
            .position(|a| a.kind == ActionKind::Fold)
            .expect("fold action");
        let call_freq = 1.0 - res_riv.range_freqs[fold_idx];
        let mdf = 10.0 / (10.0 + 195.0);
        // Pure-air 0% equity shove EV = (1 - call_freq)*10 - call_freq*195
        let air_shove_ev = (1.0 - call_freq) * 10.0 - call_freq * 195.0;
        assert!(
            call_freq >= mdf * 0.90 && air_shove_ev <= 0.6,
            "Reach-Safe River must defend near/above MDF ({:.3}) vs 19.5x shove; got call_freq={:.4}, air_shove_ev={:+.2}bb",
            mdf,
            call_freq,
            air_shove_ev
        );

        // 2) Deep HU Turn (pot=20bb, stacks=190bb): Hero bets 20bb, Opponent shoves 190bb all-in!
        //    Exact MDF against a pure air bluff shove is (20 + 20) / (40 + 190) = 17.39%.
        let j_trn_safe = Json::parse(&format!(
            r#"{{
                "board": "Kh9h4c2s",
                "starting_pot_bb": 20.0,
                "stacks_bb": [190.0, 190.0],
                "ranges": ["{r}", "{r}"],
                "actions": [{{"kind": "bet", "to_bb": 20.0}}, {{"kind": "allin", "to_bb": 190.0}}],
                "safe_resolve": true,
                "time_budget_ms": 2500,
                "num_threads": 4
            }}"#,
            r = r_wide
        ))
        .unwrap();
        let req_trn = SearchRequest::from_json(&j_trn_safe).unwrap();
        let res_trn = crate::search::run_search(&req_trn, None);
        let f_idx_t = res_trn
            .actions
            .iter()
            .position(|a| a.kind == ActionKind::Fold)
            .expect("fold action");
        let call_freq_t = 1.0 - res_trn.range_freqs[f_idx_t];
        let mdf_t = 40.0 / (40.0 + 190.0);
        assert!(
            call_freq_t >= mdf_t * 0.85,
            "Reach-Safe Turn must defend near/above MDF ({:.3}) vs 190bb shove after 20bb bet; got call_freq={:.4}",
            mdf_t,
            call_freq_t
        );
    }

    #[test]
    fn test_deep_river_3bet_no_dominated_overshove() {
        // Reproduces Slumbot id=91: deep HU River (pot=14bb, stacks=193bb) on Qh7d5c4dJh
        // after Hero bets 10.5bb and Opponent min-raises to 23bb.
        // Local remaining stack after call is 170bb vs 60bb pot-after-call (2.83x > 2.2x):
        // River 3-bet menu must offer non-allin 3-bets (60%/125%) without an absurd 193bb
        // 13.8x-starting-pot jam, and one-pair Qd9h must not play a dominated 3-bet.
        let r = "AA,KK,QQ,JJ,77,55,44,AQo,KQo,QJo,QTo,Q9o,J7s,75s,Q7s,T9s,98s,86s,AJo,KJo,72o,83o";
        let j = Json::parse(&format!(
            r#"{{
                "board": "Qh7d5c4dJh",
                "starting_pot_bb": 14.0,
                "stacks_bb": [193.0, 193.0],
                "ranges": ["{r}", "{r}"],
                "actions": [{{"kind": "bet", "to_bb": 10.5}}, {{"kind": "raise", "to_bb": 23.0}}],
                "hero_player": 0,
                "hero_combo": "Qd9h",
                "safe_resolve": true,
                "time_budget_ms": 1500,
                "num_threads": 4
            }}"#,
            r = r
        ))
        .unwrap();
        let req = SearchRequest::from_json(&j).unwrap();
        let res = crate::search::run_search(&req, None);
        assert!(
            res.actions.iter().any(|a| a.kind == ActionKind::Raise),
            "deep River 3-bet should offer non-allin Raise sizings; got {:?}",
            res.actions
        );
        assert!(
            !res.actions.iter().any(|a| a.kind == ActionKind::AllIn),
            "deep River 3-bet at local SPR 2.83x (>2.2x) should suppress 193bb over-shove; got {:?}",
            res.actions
        );
        let hf = res.hero_freqs.as_ref().expect("hero_freqs");
        let he = res.hero_evs_bb.as_ref().expect("hero_evs_bb");
        let best_ev = he.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (i, a) in res.actions.iter().enumerate() {
            if matches!(a.kind, ActionKind::Raise | ActionKind::AllIn) && best_ev - he[i] > 2.0 {
                assert!(
                    hf[i] < 1e-6,
                    "dominated River 3-bet {:?} (EV {:.2} vs best {:.2}) must have 0 freq, got {:.4}",
                    a, he[i], best_ev, hf[i]
                );
            }
        }
    }

    #[test]
    fn test_bubble_factor_tightens_calls_and_widens_pressure() {
        // Exact analytical Clairvoyance River spot on Ks9d4c2h7s (pot=10bb, stacks=15bb):
        //   OOP (P0): AA (6 value) + 65o,53o (24 pure air, zero pairs/straights/flushes) = 30 combos.
        //   IP  (P1): KQo,KJo,KTo (36 identical bluff-catchers, zero blockers with OOP).
        // Analytical Nash equilibrium for a 100% pot bet (10bb into 10bb):
        //   * Chip EV [1.0, 1.0]: IP needs 33.3% eq -> OOP bets (6+3)/30 = 30.0%; IP calls 50.0%.
        //   * ICM     [1.5, 2.0]: IP needs 50.0% eq -> OOP bets (6+6)/30 = 40.0% (+10%);
        //                         OOP bluff risks 15 to win 10 -> IP calls 40.0% (-10%).
        let make_req = |oop_r: &str, bfs: &str, actions: &str| {
            let j = Json::parse(&format!(
                r#"{{
                    "board": "Ks9d4c2h7s",
                    "starting_pot_bb": 10.0,
                    "stacks_bb": [15.0, 15.0],
                    "ranges": ["{oop_r}", "KQo,KJo,KTo"],
                    "bubble_factors": {bfs},
                    "menu": {{"bet_pcts": [100.0], "raise_pcts": [], "bet_allin": false, "raise_allin": false, "max_raises": 1}},
                    "actions": {actions},
                    "safe_resolve": false,
                    "max_iterations": 600,
                    "num_threads": 2
                }}"#
            ))
            .unwrap();
            SearchRequest::from_json(&j).unwrap()
        };

        let oop_wide = "AA,65o,53o";
        let cev_oop = crate::search::run_search(&make_req(oop_wide, "[1.0, 1.0]", "[]"), None);
        let icm_oop = crate::search::run_search(&make_req(oop_wide, "[1.5, 2.0]", "[]"), None);
        let bet_c = cev_oop.range_freqs[cev_oop.actions.iter().position(|a| a.kind == ActionKind::Bet).unwrap()];
        let bet_i = icm_oop.range_freqs[icm_oop.actions.iter().position(|a| a.kind == ActionKind::Bet).unwrap()];
        assert!(
            (bet_c - 0.30).abs() < 0.03 && (bet_i - 0.40).abs() < 0.03,
            "OOP bet% must shift from ~30% (ChipEV) to ~40% (BF=[1.5,2.0]): cev={:.3} icm={:.3}",
            bet_c,
            bet_i
        );

        let cev_ip = crate::search::run_search(&make_req(oop_wide, "[1.0, 1.0]", r#"[{"kind":"bet","to_bb":10.0}]"#), None);
        let icm_ip = crate::search::run_search(&make_req(oop_wide, "[1.5, 2.0]", r#"[{"kind":"bet","to_bb":10.0}]"#), None);
        let call_c = cev_ip.range_freqs[cev_ip.actions.iter().position(|a| a.kind == ActionKind::Call).unwrap()];
        let call_i = icm_ip.range_freqs[icm_ip.actions.iter().position(|a| a.kind == ActionKind::Call).unwrap()];
        assert!(
            (call_c - 0.50).abs() < 0.03 && (call_i - 0.40).abs() < 0.03,
            "IP call% must tighten from ~50% (ChipEV) to ~40% (BF=[1.5,2.0]): cev={:.3} icm={:.3}",
            call_c,
            call_i
        );

        // Pure chip-leader bully spot [1.0, 2.0]: AA (6) + 65s (4) = 40% air (between 33.3% and 50%).
        // Chip EV: IP calls ~50%. ICM [1.0, 2.0]: IP cannot meet 50% threshold -> folds ~100%!
        let oop_bully = "AA,65s";
        let bully_c = crate::search::run_search(&make_req(oop_bully, "[1.0, 1.0]", r#"[{"kind":"bet","to_bb":10.0}]"#), None);
        let bully_i = crate::search::run_search(&make_req(oop_bully, "[1.0, 2.0]", r#"[{"kind":"bet","to_bb":10.0}]"#), None);
        let bc = bully_c.range_freqs[bully_c.actions.iter().position(|a| a.kind == ActionKind::Call).unwrap()];
        let bi = bully_i.range_freqs[bully_i.actions.iter().position(|a| a.kind == ActionKind::Call).unwrap()];
        assert!(
            bc > 0.40 && bi < 0.05,
            "chip-leader [1.0,2.0] bully spot must collapse IP call% from ~50% to ~0%: cev={:.3} icm={:.3}",
            bc,
            bi
        );
    }
}
