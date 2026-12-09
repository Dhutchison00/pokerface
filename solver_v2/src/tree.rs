//! Flat arena betting tree builder for 2..=8 player NLHE (Scope #2: 8-seat preflop,
//! configurable postflop cap and lean/medium/rich postflop menus).
//!
//! No card-chance branching exists in the blueprint tree: all runouts share the same
//! betting nodes, indexed at lookup time by `(node.regret_offset + bucket * num_actions)`.

use std::collections::HashMap;

use crate::cards::NUM_PREFLOP_CLASSES;
use crate::config::{
    position_names, postflop_order_rank, LimpMode, OverflowMode, SolverConfig, StreetMenu,
    CHIPS_PER_BB,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionKind {
    Fold,
    Check,
    Call,
    Bet,
    Raise,
    AllIn,
}

impl ActionKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ActionKind::Fold => "fold",
            ActionKind::Check => "check",
            ActionKind::Call => "call",
            ActionKind::Bet => "bet",
            ActionKind::Raise => "raise",
            ActionKind::AllIn => "allin",
        }
    }

    /// Bias category used by Pluribus k-continuations:
    /// 0 = fold, 1 = check/call, 2 = bet/raise/allin.
    #[inline(always)]
    pub fn continuation_group(&self) -> u8 {
        match self {
            ActionKind::Fold => 0,
            ActionKind::Check | ActionKind::Call => 1,
            ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Action {
    pub kind: ActionKind,
    /// Raise-to / bet-to amount on the current street in chips (0 for fold/check).
    pub amount: i32,
    /// Pot percentage for postflop bet/raise translation (0.0 for fold/check/call/preflop/allin).
    pub pot_pct: f32,
}

impl Action {
    pub fn label(&self) -> String {
        match self.kind {
            ActionKind::Fold => "fold".into(),
            ActionKind::Check => "check".into(),
            ActionKind::Call => "call".into(),
            ActionKind::AllIn => "allin".into(),
            ActionKind::Bet => {
                if self.pot_pct > 0.0 {
                    format!("bet_{:.0}", self.pot_pct)
                } else {
                    format!("bet_{:.1}bb", self.amount as f64 / CHIPS_PER_BB as f64)
                }
            }
            ActionKind::Raise => {
                if self.pot_pct > 0.0 {
                    format!("raise_{:.0}", self.pot_pct)
                } else {
                    format!("raise_{:.1}bb", self.amount as f64 / CHIPS_PER_BB as f64)
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub enum NodeKind {
    Decision {
        player: u8,
        street: u8,
        num_actions: u8,
        /// Start index in `tree.actions` and `tree.children`.
        edges_offset: u32,
        /// Start index in flat blueprint regret/strategy array (in action-entries, i.e. slots of 1 action).
        /// For bucket `b` and action `a`, index is `data_offset + b * num_actions + a`.
        data_offset: u64,
        /// Start index in preflop average-strategy array (`u64::MAX` for postflop nodes).
        preflop_avg_offset: u64,
        pot: i32,
        to_call: i32,
    },
    TerminalFold {
        winner: u8,
        investments: [i32; 8],
        saw_flop: bool,
    },
    TerminalShowdown {
        active_mask: u8,
        investments: [i32; 8],
        saw_flop: bool,
    },
}

/// Metadata for a flop root reached from preflop, used by live search to locate
/// the matching blueprint subtree for k-continuation turn/river rollouts.
#[derive(Clone, Debug)]
pub struct FlopEntry {
    pub node_id: u32,
    pub preflop_key: String,
    pub num_active: u8,
    pub active_mask: u8,
    pub pot: i32,
    pub stack_behind: i32,
    pub spr: f32,
    pub is_3bet_plus: bool,
}

/// Metadata for a turn root inside a flop subtree, used by live flop search to map
/// any flop-ending state to the nearest turn continuation node in the blueprint.
#[derive(Clone, Debug)]
pub struct TurnEntry {
    pub node_id: u32,
    pub flop_entry_idx: u32,
    pub num_active: u8,
    pub active_mask: u8,
    pub pot: i32,
    pub stack_behind: i32,
    pub spr: f32,
    pub flop_checked_through: bool,
    pub flop_raises: u8,
    /// Postflop order rank (`0..num_active-1`) of the last flop aggressor, or `u8::MAX` if checked through.
    pub flop_aggressor_rank: u8,
}

/// Metadata for a river root inside a flop subtree, used by live turn search.
#[derive(Clone, Debug)]
pub struct RiverEntry {
    pub node_id: u32,
    pub flop_entry_idx: u32,
    pub num_active: u8,
    pub active_mask: u8,
    pub pot: i32,
    pub stack_behind: i32,
    pub spr: f32,
    pub turn_checked_through: bool,
    pub turn_raises: u8,
    /// Postflop order rank (`0..num_active-1`) of the last turn aggressor, or `u8::MAX` if checked through.
    pub turn_aggressor_rank: u8,
}

#[derive(Clone, Debug)]
pub struct PreflopNodeMeta {
    pub node_id: u32,
    /// `lines.py`-compatible key: e.g. `"L:>CO"`, `"L:UTG.r/HJ.c>BB"`.
    pub line_key: String,
    pub actor: u8,
    pub facing_bb: f32,
    pub num_raises: u8,
    pub others_in: u8,
}

#[derive(Clone, Debug)]
pub struct TreeStats {
    pub total_nodes: usize,
    pub decision_nodes: [usize; 4],
    pub terminal_folds: usize,
    pub terminal_showdowns: usize,
    pub overflow_showdowns: usize,
    pub flop_entries_hu: usize,
    pub flop_entries_3way: usize,
    pub flop_entries_4plus: usize,
    pub total_regret_entries: u64,
    pub preflop_avg_entries: u64,
    pub training_ram_bytes: u64,
    pub inference_ram_bytes: u64,
}

pub struct GameTree {
    pub config: SolverConfig,
    pub nodes: Vec<NodeKind>,
    pub actions: Vec<Action>,
    pub children: Vec<u32>,
    pub preflop_meta: Vec<PreflopNodeMeta>,
    pub preflop_by_key: HashMap<String, u32>,
    pub flop_entries: Vec<FlopEntry>,
    pub turn_entries: Vec<TurnEntry>,
    pub river_entries: Vec<RiverEntry>,
    pub stats: TreeStats,
}

/// Canonical preflop action token used in `L:`/`F:` keys and JSON exports.
/// Single-raise nodes keep the legacy `"r"` token for 100% backward compatibility;
/// multi-sizing nodes distinguish raises via `"r{bb_cents}"` (e.g. `"r225"`, `"r275"`, `"r900"`).
pub fn preflop_action_token(acts: &[Action], idx: usize, high_bet_chips: i32) -> String {
    let act = acts[idx];
    match act.kind {
        ActionKind::Fold => "f".to_string(),
        ActionKind::Check => "k".to_string(),
        ActionKind::Call => "c".to_string(),
        ActionKind::AllIn => {
            if act.amount <= high_bet_chips {
                "c".to_string()
            } else {
                "j".to_string()
            }
        }
        ActionKind::Bet | ActionKind::Raise => {
            let multi = acts.iter().filter(|a| a.kind == ActionKind::Raise).count() > 1;
            if multi {
                let bb_cents = ((act.amount as f64 / CHIPS_PER_BB as f64) * 100.0).round() as i32;
                format!("r{}", bb_cents)
            } else {
                "r".to_string()
            }
        }
    }
}

#[derive(Clone)]
struct BuildState {
    street: u8,
    active_mask: u8,
    allin_mask: u8,
    acted_mask: u8,
    /// Total chips invested across the entire hand (including ante & blinds).
    total_inv: [i32; 8],
    /// Chips put in on the current street (excludes ante; includes SB/BB preflop).
    street_bet: [i32; 8],
    high_bet: i32,
    last_raise_inc: i32,
    num_raises: u8,
    /// Seat currently to act (0..n-1).
    to_act: u8,
    /// Preflop action history for `lines.py` key generation: (seat, action_token).
    preflop_line: Vec<(u8, String)>,
    /// Index of current `FlopEntry` once on postflop (`u32::MAX` preflop).
    flop_entry_idx: u32,
    flop_raises: u8,
    flop_checked_through: bool,
    turn_raises: u8,
    turn_checked_through: bool,
    street_aggressor: u8,
    preflop_raises: u8,
    limp_count: u8,
    flop_players: u8,
}

impl GameTree {
    pub fn build(config: SolverConfig) -> Self {
        let mut b = TreeBuilder {
            cfg: config.clone(),
            pos_names: position_names(config.num_players),
            stack_chips: (config.stack_bb * CHIPS_PER_BB as f64).round() as i32,
            ante_chips: (config.ante_bb * CHIPS_PER_BB as f64).round() as i32,
            sb_seat: if config.num_players == 2 { 0 } else { config.num_players - 2 },
            bb_seat: config.num_players - 1,
            nodes: Vec::with_capacity(65536),
            actions: Vec::with_capacity(200_000),
            children: Vec::with_capacity(200_000),
            preflop_meta: Vec::new(),
            flop_entries: Vec::new(),
            turn_entries: Vec::new(),
            river_entries: Vec::new(),
            decision_nodes: [0; 4],
            terminal_folds: 0,
            terminal_showdowns: 0,
            overflow_showdowns: 0,
            total_regret_entries: 0,
            preflop_avg_entries: 0,
        };

        let n = config.num_players;
        let mut total_inv = [0i32; 8];
        let mut street_bet = [0i32; 8];
        let mut active_mask: u8 = 0;
        let mut allin_mask: u8 = 0;
        for p in 0..n {
            active_mask |= 1u8 << p;
            let ante = b.ante_chips.min(b.stack_chips);
            total_inv[p] = ante;
            if total_inv[p] >= b.stack_chips {
                allin_mask |= 1u8 << p;
            }
        }
        let sb_post = (CHIPS_PER_BB / 2).min(b.stack_chips - total_inv[b.sb_seat]);
        total_inv[b.sb_seat] += sb_post;
        street_bet[b.sb_seat] = sb_post;
        if total_inv[b.sb_seat] >= b.stack_chips {
            allin_mask |= 1u8 << b.sb_seat;
        }
        let bb_post = CHIPS_PER_BB.min(b.stack_chips - total_inv[b.bb_seat]);
        total_inv[b.bb_seat] += bb_post;
        street_bet[b.bb_seat] = bb_post;
        if total_inv[b.bb_seat] >= b.stack_chips {
            allin_mask |= 1u8 << b.bb_seat;
        }

        let init = BuildState {
            street: 0,
            active_mask,
            allin_mask,
            acted_mask: 0,
            total_inv,
            street_bet,
            high_bet: bb_post.max(sb_post),
            last_raise_inc: CHIPS_PER_BB,
            num_raises: 0,
            to_act: 0,
            preflop_line: Vec::new(),
            flop_entry_idx: u32::MAX,
            flop_raises: 0,
            flop_checked_through: true,
            turn_raises: 0,
            turn_checked_through: true,
            street_aggressor: u8::MAX,
            preflop_raises: 0,
            limp_count: 0,
            flop_players: 0,
        };

        let root_id = b.build_node(init);
        debug_assert_eq!(root_id, 0);

        let mut preflop_by_key = HashMap::with_capacity(b.preflop_meta.len());
        for m in &b.preflop_meta {
            preflop_by_key.entry(m.line_key.clone()).or_insert(m.node_id);
        }

        let flop_entries_hu = b.flop_entries.iter().filter(|e| e.num_active == 2).count();
        let flop_entries_3way = b.flop_entries.iter().filter(|e| e.num_active == 3).count();
        let flop_entries_4plus = b.flop_entries.iter().filter(|e| e.num_active >= 4).count();

        // Memory estimates:
        // - Training: int32 regrets (4 bytes) + preflop avg (8 bytes f64/i64) + tree structs (~40 bytes/node)
        // - Inference: uint8 compressed policy (1 byte/entry) + tree structs
        let tree_bytes = (b.nodes.len() * std::mem::size_of::<NodeKind>()
            + b.actions.len() * std::mem::size_of::<Action>()
            + b.children.len() * std::mem::size_of::<u32>()) as u64;
        let training_ram_bytes =
            b.total_regret_entries * 4 + b.preflop_avg_entries * 8 + tree_bytes;
        let inference_ram_bytes = b.total_regret_entries + b.preflop_avg_entries * 4 + tree_bytes;

        let stats = TreeStats {
            total_nodes: b.nodes.len(),
            decision_nodes: b.decision_nodes,
            terminal_folds: b.terminal_folds,
            terminal_showdowns: b.terminal_showdowns,
            overflow_showdowns: b.overflow_showdowns,
            flop_entries_hu,
            flop_entries_3way,
            flop_entries_4plus,
            total_regret_entries: b.total_regret_entries,
            preflop_avg_entries: b.preflop_avg_entries,
            training_ram_bytes,
            inference_ram_bytes,
        };

        GameTree {
            config,
            nodes: b.nodes,
            actions: b.actions,
            children: b.children,
            preflop_meta: b.preflop_meta,
            preflop_by_key,
            flop_entries: b.flop_entries,
            turn_entries: b.turn_entries,
            river_entries: b.river_entries,
            stats,
        }
    }

    #[inline]
    pub fn node_actions(&self, node_id: u32) -> &[Action] {
        match self.nodes[node_id as usize] {
            NodeKind::Decision {
                edges_offset,
                num_actions,
                ..
            } => &self.actions[edges_offset as usize..(edges_offset as usize + num_actions as usize)],
            _ => &[],
        }
    }

    #[inline]
    pub fn node_children(&self, node_id: u32) -> &[u32] {
        match self.nodes[node_id as usize] {
            NodeKind::Decision {
                edges_offset,
                num_actions,
                ..
            } => &self.children[edges_offset as usize..(edges_offset as usize + num_actions as usize)],
            _ => &[],
        }
    }

    /// Find the closest flop entry matching a preflop key (exact match first, then closest
    /// player count + SPR).
    pub fn find_flop_entry(&self, preflop_key: Option<&str>, num_active: usize, spr: f32) -> Option<usize> {
        if let Some(k) = preflop_key {
            if let Some(idx) = self.flop_entries.iter().position(|e| e.preflop_key == k) {
                return Some(idx);
            }
        }
        let mut best: Option<(usize, f32)> = None;
        for (i, e) in self.flop_entries.iter().enumerate() {
            let p_pen = if e.num_active as usize == num_active { 0.0 } else { 100.0 };
            let d = p_pen + (e.spr.ln() - spr.max(0.05).ln()).abs();
            if best.map_or(true, |(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        best.map(|(i, _)| i)
    }

    /// Find the nearest turn continuation root node inside `flop_entry_idx` (or globally if none
    /// match `num_active` inside that subtree) for Pluribus k-continuation rollouts.
    pub fn find_turn_continuation(
        &self,
        flop_entry_idx: Option<usize>,
        num_active: usize,
        spr: f32,
        checked_through: bool,
        aggressor_rank: u8,
        street_raises: u8,
    ) -> Option<u32> {
        let score = |e: &TurnEntry| -> f32 {
            let sub_pen = match flop_entry_idx {
                Some(fi) if e.flop_entry_idx as usize == fi => 0.0,
                Some(_) => 2.0,
                None => 0.0,
            };
            let p_pen = if e.num_active as usize == num_active { 0.0 } else { 100.0 };
            let chk_pen = if e.flop_checked_through == checked_through { 0.0 } else { 0.40 };
            let agg_pen = if e.flop_aggressor_rank == aggressor_rank { 0.0 } else { 0.15 };
            let r_pen = if e.flop_raises == street_raises { 0.0 } else { 0.10 };
            sub_pen + p_pen + chk_pen + agg_pen + r_pen + (e.spr.max(0.05).ln() - spr.max(0.05).ln()).abs()
        };
        self.turn_entries
            .iter()
            .filter(|e| e.num_active as usize == num_active)
            .min_by(|a, b| score(a).partial_cmp(&score(b)).unwrap_or(std::cmp::Ordering::Equal))
            .map(|e| e.node_id)
    }

    /// Find the nearest river continuation root node for live turn search.
    pub fn find_river_continuation(
        &self,
        flop_entry_idx: Option<usize>,
        num_active: usize,
        spr: f32,
        checked_through: bool,
        aggressor_rank: u8,
        street_raises: u8,
    ) -> Option<u32> {
        let score = |e: &RiverEntry| -> f32 {
            let sub_pen = match flop_entry_idx {
                Some(fi) if e.flop_entry_idx as usize == fi => 0.0,
                Some(_) => 2.0,
                None => 0.0,
            };
            let p_pen = if e.num_active as usize == num_active { 0.0 } else { 100.0 };
            let chk_pen = if e.turn_checked_through == checked_through { 0.0 } else { 0.6 };
            let agg_pen = if e.turn_aggressor_rank == aggressor_rank { 0.0 } else { 1.2 };
            let r_pen = if e.turn_raises == street_raises { 0.0 } else { 0.25 };
            sub_pen + p_pen + chk_pen + agg_pen + r_pen + (e.spr.max(0.05).ln() - spr.max(0.05).ln()).abs()
        };
        self.river_entries
            .iter()
            .filter(|e| e.num_active as usize == num_active)
            .min_by(|a, b| score(a).partial_cmp(&score(b)).unwrap_or(std::cmp::Ordering::Equal))
            .map(|e| e.node_id)
    }
}

struct TreeBuilder {
    cfg: SolverConfig,
    pos_names: Vec<&'static str>,
    stack_chips: i32,
    ante_chips: i32,
    sb_seat: usize,
    bb_seat: usize,
    nodes: Vec<NodeKind>,
    actions: Vec<Action>,
    children: Vec<u32>,
    preflop_meta: Vec<PreflopNodeMeta>,
    flop_entries: Vec<FlopEntry>,
    turn_entries: Vec<TurnEntry>,
    river_entries: Vec<RiverEntry>,
    decision_nodes: [usize; 4],
    terminal_folds: usize,
    terminal_showdowns: usize,
    overflow_showdowns: usize,
    total_regret_entries: u64,
    preflop_avg_entries: u64,
}

impl TreeBuilder {
    fn street_buckets(&self, street: u8) -> usize {
        match street {
            0 => NUM_PREFLOP_CLASSES,
            1 => self.cfg.flop_buckets,
            2 => self.cfg.turn_buckets,
            3 => self.cfg.river_buckets,
            _ => unreachable!(),
        }
    }

    fn pot(&self, st: &BuildState) -> i32 {
        st.total_inv[..self.cfg.num_players].iter().sum()
    }

    fn format_line_key(&self, line: &[(u8, String)], actor: u8) -> String {
        let mut s = String::from("L:");
        for (i, (seat, tok)) in line.iter().enumerate() {
            if i > 0 {
                s.push('/');
            }
            s.push_str(self.pos_names[*seat as usize]);
            s.push('.');
            s.push_str(tok);
        }
        s.push('>');
        s.push_str(self.pos_names[actor as usize]);
        s
    }

    fn format_flop_key(&self, line: &[(u8, String)]) -> String {
        let mut s = String::from("F:");
        for (i, (seat, tok)) in line.iter().enumerate() {
            if i > 0 {
                s.push('/');
            }
            s.push_str(self.pos_names[*seat as usize]);
            s.push('.');
            s.push_str(tok);
        }
        s
    }

    /// Find next active non-all-in player after `cur` on `street`, or `None` if street is closed.
    fn next_actor(&self, st: &BuildState, after: u8) -> Option<u8> {
        let n = self.cfg.num_players;
        let can_act = st.active_mask & !st.allin_mask;
        if can_act == 0 {
            return None;
        }
        // Build ordered seat sequence for this street.
        let mut order = [0u8; 8];
        if st.street == 0 {
            for i in 0..n {
                order[i] = i as u8;
            }
        } else {
            for seat in 0..n {
                order[postflop_order_rank(seat, n)] = seat as u8;
            }
        }
        let pos = order[..n].iter().position(|&s| s == after).unwrap();
        for step in 1..=n {
            let cand = order[(pos + step) % n];
            if (can_act >> cand) & 1 == 0 {
                continue;
            }
            let has_acted = (st.acted_mask >> cand) & 1 != 0;
            if !has_acted || st.street_bet[cand as usize] < st.high_bet {
                // If everyone else is all-in and this player already matches high_bet, no action needed.
                if st.street_bet[cand as usize] >= st.high_bet && can_act.count_ones() <= 1 {
                    return None;
                }
                return Some(cand);
            }
        }
        None
    }

    fn first_postflop_actor(&self, active_mask: u8, allin_mask: u8) -> Option<u8> {
        let n = self.cfg.num_players;
        let can_act = active_mask & !allin_mask;
        if can_act.count_ones() < 2 {
            return None;
        }
        let mut best: Option<(usize, u8)> = None;
        for seat in 0..n {
            if (can_act >> seat) & 1 != 0 {
                let rk = postflop_order_rank(seat, n);
                if best.map_or(true, |(brk, _)| rk < brk) {
                    best = Some((rk, seat as u8));
                }
            }
        }
        best.map(|(_, s)| s)
    }

    fn preflop_actions(&self, st: &BuildState) -> Vec<Action> {
        let p = st.to_act as usize;
        let rem = self.stack_chips - st.total_inv[p];
        let max_to = st.street_bet[p] + rem;
        let facing = st.high_bet - st.street_bet[p];
        let mut out = Vec::with_capacity(5);

        // Count active players who have already matched the current bet (voluntarily acted).
        let mut committed_active = 0usize;
        for q in 0..self.cfg.num_players {
            if (st.active_mask >> q) & 1 != 0
                && (st.acted_mask >> q) & 1 != 0
                && (st.street_bet[q] >= st.high_bet || (st.allin_mask >> q) & 1 != 0)
            {
                committed_active += 1;
            }
        }

        if facing > 0 {
            out.push(Action { kind: ActionKind::Fold, amount: 0, pot_pct: 0.0 });
        } else {
            out.push(Action { kind: ActionKind::Check, amount: 0, pot_pct: 0.0 });
        }

        let is_unopened = st.num_raises == 0;
        let has_limper = is_unopened && committed_active > 0;

        // Call / Limp logic
        if facing > 0 {
            let allow_call = if is_unopened {
                // Limping
                match self.cfg.limp_mode {
                    LimpMode::None => false,
                    LimpMode::SbOnly => p == self.sb_seat && !has_limper,
                    LimpMode::All => {
                        let overlimp_ok = self.cfg.max_overlimps == 0
                            || committed_active < self.cfg.max_overlimps as usize;
                        overlimp_ok
                            && (committed_active + 1 < self.cfg.max_postflop_players
                                || self.cfg.overflow_mode == OverflowMode::Showdown)
                    }
                }
            } else if st.num_raises == 1 {
                // Calling an open-raise
                committed_active < self.cfg.max_postflop_players
                    || self.cfg.overflow_mode == OverflowMode::Showdown
            } else {
                // Calling a 3-bet or 4-bet
                let already_in = (st.acted_mask >> p) & 1 != 0;
                let cold_ok = already_in || self.cfg.allow_cold_call_3bet;
                let cap_ok = committed_active < self.cfg.max_postflop_3bet_players
                    || self.cfg.overflow_mode == OverflowMode::Showdown;
                cold_ok && cap_ok
            };

            // Always allow calling an all-in if it closes or continues heads-up/capped showdown.
            let call_to = st.high_bet.min(max_to);
            if allow_call || (st.allin_mask != 0 && committed_active < self.cfg.max_postflop_players) {
                let kind = if call_to >= max_to { ActionKind::AllIn } else { ActionKind::Call };
                out.push(Action { kind, amount: call_to, pot_pct: 0.0 });
            }
        }

        // Raise / Open / 3-bet / 4-bet / All-In logic
        let any_other_has_chips = (st.active_mask & !st.allin_mask & !(1u8 << p)) != 0;
        let eff_max_raises = if st.limp_count > 0 && self.cfg.max_limp_iso_raises > 0 {
            if st.limp_count >= 2 {
                // Multiple limpers: allow 1 iso-raise (plus multiway calls up to max_postflop_players),
                // pruning ultra-rare multi-limp -> iso -> 3-bet chains that bloat 6m/8m trees by 10x.
                1u8.min(self.cfg.max_preflop_raises)
            } else {
                // Single limper: allow limp -> iso -> limp-3bet (or BB 3-bet) up to max_limp_iso_raises,
                // while disallowing cold 3-bets from uninvolved seats behind an iso-raise.
                let already_in_or_bb = ((st.acted_mask >> p) & 1 != 0) || p == self.bb_seat;
                if st.num_raises >= 1 && !already_in_or_bb {
                    1u8
                } else {
                    self.cfg.max_preflop_raises.min(self.cfg.max_limp_iso_raises)
                }
            }
        } else {
            self.cfg.max_preflop_raises
        };
        if max_to > st.high_bet && any_other_has_chips && st.num_raises < eff_max_raises {
            let mut added_allin = false;
            let mut raise_targets: Vec<i32> = Vec::with_capacity(4);
            if is_unopened {
                if has_limper {
                    let limpers = committed_active as f64;
                    let base = if p == self.bb_seat {
                        self.cfg.bb_iso_size_bb
                    } else {
                        self.cfg.open_size_bb + 1.0
                    };
                    raise_targets.push(((base + (limpers - 1.0).max(0.0)) * CHIPS_PER_BB as f64).round() as i32);
                } else if p == self.sb_seat && self.cfg.num_players >= 3 {
                    raise_targets.push((self.cfg.sb_open_size_bb * CHIPS_PER_BB as f64).round() as i32);
                } else if !self.cfg.open_sizes_bb.is_empty() {
                    for &sz in &self.cfg.open_sizes_bb {
                        raise_targets.push((sz * CHIPS_PER_BB as f64).round() as i32);
                    }
                } else {
                    raise_targets.push((self.cfg.open_size_bb * CHIPS_PER_BB as f64).round() as i32);
                }
            } else if st.num_raises == 1 {
                // 3-bet or squeeze: 3x IP / 4x (or multi-sizing OOP) + 1x open per caller.
                let callers = committed_active.saturating_sub(1) as f64;
                let opener = st
                    .preflop_line
                    .iter()
                    .rev()
                    .find(|(_, k)| k.starts_with('r') || k == "j")
                    .map(|(s, _)| *s as usize);
                let is_ip = opener.map_or(false, |o| {
                    postflop_order_rank(p, self.cfg.num_players) > postflop_order_rank(o, self.cfg.num_players)
                });
                if !is_ip && !self.cfg.threebet_oop_mults.is_empty() {
                    for &m in &self.cfg.threebet_oop_mults {
                        raise_targets.push(((st.high_bet as f64) * (m + callers)).round() as i32);
                    }
                } else {
                    let mult = (if is_ip { self.cfg.threebet_ip } else { self.cfg.threebet_oop }) + callers;
                    raise_targets.push(((st.high_bet as f64) * mult).round() as i32);
                }
            } else {
                // 4-bet (or snap to jam if last allowed raise)
                if st.num_raises + 1 >= self.cfg.max_preflop_raises {
                    raise_targets.push(max_to);
                } else {
                    raise_targets.push(((st.high_bet as f64) * self.cfg.fourbet_mult).round() as i32);
                }
            }

            let min_legal = st.high_bet + st.last_raise_inc.max(CHIPS_PER_BB);
            let commit_lim = (self.stack_chips as f64 * self.cfg.preflop_commit_frac).round() as i32;
            raise_targets.sort_unstable();
            let mut max_eff_to = 0i32;
            let mut prev_to = 0i32;
            for rt in raise_targets {
                let eff_to = rt.max(min_legal);
                if eff_to >= max_to || (st.num_raises >= 1 && eff_to > commit_lim) {
                    if !added_allin {
                        out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                        added_allin = true;
                        max_eff_to = max_to;
                    }
                } else if eff_to > prev_to {
                    out.push(Action { kind: ActionKind::Raise, amount: eff_to, pot_pct: 0.0 });
                    prev_to = eff_to;
                    max_eff_to = max_eff_to.max(eff_to);
                }
            }

            // Optional direct jam option (first-in at <= open_jam_max_bb, or vs open when <= 40bb).
            if !added_allin {
                let allow_jam = (is_unopened && !has_limper && self.cfg.stack_bb <= self.cfg.open_jam_max_bb)
                    || (st.num_raises == 1 && self.cfg.stack_bb <= 35.0)
                    || (st.num_raises >= 2 && self.cfg.stack_bb <= 60.0);
                if allow_jam && max_to > max_eff_to + CHIPS_PER_BB / 2 {
                    out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                }
            }
        }

        out
    }

    fn postflop_actions(&self, st: &BuildState) -> Vec<Action> {
        let p = st.to_act as usize;
        let rem = self.stack_chips - st.total_inv[p];
        let max_to = st.street_bet[p] + rem;
        let facing = st.high_bet - st.street_bet[p];
        let live_n = st.active_mask.count_ones() as usize;
        let si = (st.street - 1) as usize;
        let menu: &StreetMenu = if st.flop_players >= 4 || live_n >= 4 {
            self.cfg
                .mw45_postflop
                .as_ref()
                .map_or(&self.cfg.mw_postflop[si], |m| &m[si])
        } else if live_n <= 2 {
            &self.cfg.hu_postflop[si]
        } else {
            &self.cfg.mw_postflop[si]
        };

        let mut out = Vec::with_capacity(6);
        let pot_now = self.pot(st);

        if facing > 0 {
            out.push(Action { kind: ActionKind::Fold, amount: 0, pot_pct: 0.0 });
            let call_to = st.high_bet.min(max_to);
            let kind = if call_to >= max_to { ActionKind::AllIn } else { ActionKind::Call };
            out.push(Action { kind, amount: call_to, pot_pct: 0.0 });
        } else {
            out.push(Action { kind: ActionKind::Check, amount: 0, pot_pct: 0.0 });
        }

        let any_other_has_chips = (st.active_mask & !st.allin_mask & !(1u8 << p)) != 0;
        if max_to <= st.high_bet || !any_other_has_chips || st.num_raises >= menu.max_raises {
            return out;
        }

        let snap_to = (st.street_bet[p] as f64 + rem as f64 * self.cfg.postflop_allin_frac).round() as i32;
        let min_legal = if facing > 0 {
            st.high_bet + st.last_raise_inc.max(CHIPS_PER_BB)
        } else {
            CHIPS_PER_BB
        };
        let mut added_allin = false;
        let mut prev_amt = 0i32;

        if facing == 0 {
            for &pct in &menu.bet_pcts {
                let raw = ((pot_now as f64) * (pct / 100.0)).round() as i32;
                let amt = raw.max(min_legal);
                if amt >= snap_to || amt >= max_to {
                    if !added_allin {
                        out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                        added_allin = true;
                    }
                } else if prev_amt == 0 || (amt - prev_amt).abs() as f64 > 0.08 * amt as f64 {
                    out.push(Action { kind: ActionKind::Bet, amount: amt, pot_pct: pct as f32 });
                    prev_amt = amt;
                }
            }
            if menu.bet_allin && !added_allin {
                out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
            }
        } else {
            let pot_after_call = pot_now + facing;
            for &pct in &menu.raise_pcts {
                let add = ((pot_after_call as f64) * (pct / 100.0)).round() as i32;
                let amt = (st.high_bet + add).max(min_legal);
                if amt >= snap_to || amt >= max_to {
                    if !added_allin {
                        out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                        added_allin = true;
                    }
                } else if prev_amt == 0 || (amt - prev_amt).abs() as f64 > 0.08 * amt as f64 {
                    out.push(Action { kind: ActionKind::Raise, amount: amt, pot_pct: pct as f32 });
                    prev_amt = amt;
                }
            }
            if menu.raise_allin && !added_allin {
                out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
            }
        }

        out
    }

    fn apply_action(&self, st: &BuildState, act: Action, pf_token: Option<String>) -> BuildState {
        let mut next = st.clone();
        let p = st.to_act as usize;
        next.acted_mask |= 1u8 << p;

        match act.kind {
            ActionKind::Fold => {
                next.active_mask &= !(1u8 << p);
            }
            ActionKind::Check => {}
            ActionKind::Call => {
                let delta = (act.amount - st.street_bet[p]).max(0);
                next.street_bet[p] += delta;
                next.total_inv[p] += delta;
                if next.total_inv[p] >= self.stack_chips {
                    next.allin_mask |= 1u8 << p;
                }
                if st.street == 0 {
                    if st.num_raises == 0 {
                        next.limp_count = next.limp_count.saturating_add(1);
                    }
                    next.preflop_line.push((st.to_act, "c".to_string()));
                }
            }
            ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn => {
                let delta = (act.amount - st.street_bet[p]).max(0);
                let prev_high = st.high_bet;
                next.street_bet[p] += delta;
                next.total_inv[p] += delta;
                if next.total_inv[p] >= self.stack_chips {
                    next.allin_mask |= 1u8 << p;
                }
                let is_raise = next.street_bet[p] > prev_high;
                if is_raise {
                    let inc = next.street_bet[p] - prev_high;
                    if inc > next.last_raise_inc {
                        next.last_raise_inc = inc;
                    }
                    next.high_bet = next.street_bet[p];
                    next.num_raises += 1;
                    next.street_aggressor = st.to_act;
                    if st.street == 1 {
                        next.flop_raises += 1;
                        next.flop_checked_through = false;
                    } else if st.street == 2 {
                        next.turn_raises += 1;
                        next.turn_checked_through = false;
                    }
                }
                if st.street == 0 {
                    let tok = if let Some(t) = pf_token {
                        t
                    } else if is_raise {
                        if act.kind == ActionKind::AllIn { "j".to_string() } else { "r".to_string() }
                    } else {
                        "c".to_string()
                    };
                    next.preflop_line.push((st.to_act, tok));
                }
            }
        }
        next
    }

    fn build_node(&mut self, mut st: BuildState) -> u32 {
        // 1. Fold win check
        if st.active_mask.count_ones() == 1 {
            self.terminal_folds += 1;
            let winner = st.active_mask.trailing_zeros() as u8;
            let id = self.nodes.len() as u32;
            self.nodes.push(NodeKind::TerminalFold {
                winner,
                investments: st.total_inv,
                saw_flop: st.street >= 1,
            });
            return id;
        }

        // 2. Build legal actions for `st.to_act`
        let acts = if st.street == 0 {
            self.preflop_actions(&st)
        } else {
            self.postflop_actions(&st)
        };
        let num_actions = acts.len() as u8;
        debug_assert!(num_actions >= 1);

        let node_id = self.nodes.len() as u32;
        let street = st.street;
        let buckets = self.street_buckets(street) as u64;
        let data_offset = self.total_regret_entries;
        self.total_regret_entries += buckets * (num_actions as u64);

        let preflop_avg_offset = if street == 0 {
            let off = self.preflop_avg_entries;
            self.preflop_avg_entries += buckets * (num_actions as u64);
            off
        } else {
            u64::MAX
        };

        let pot = self.pot(&st);
        let to_call = (st.high_bet - st.street_bet[st.to_act as usize]).max(0);
        let edges_offset = self.actions.len() as u32;
        self.actions.extend_from_slice(&acts);
        // Reserve children slots so edges_offset stays contiguous.
        self.children.resize(self.children.len() + acts.len(), 0);

        self.decision_nodes[street as usize] += 1;
        self.nodes.push(NodeKind::Decision {
            player: st.to_act,
            street,
            num_actions,
            edges_offset,
            data_offset,
            preflop_avg_offset,
            pot,
            to_call,
        });

        if street == 0 {
            let line_key = self.format_line_key(&st.preflop_line, st.to_act);
            let mut others = 0u8;
            for q in 0..self.cfg.num_players {
                if q != st.to_act as usize
                    && (st.active_mask >> q) & 1 != 0
                    && (st.acted_mask >> q) & 1 != 0
                {
                    others += 1;
                }
            }
            self.preflop_meta.push(PreflopNodeMeta {
                node_id,
                line_key,
                actor: st.to_act,
                facing_bb: st.high_bet as f32 / CHIPS_PER_BB as f32,
                num_raises: st.num_raises,
                others_in: others,
            });
        }

        // 3. Recurse on children
        for (ai, &act) in acts.iter().enumerate() {
            let pf_tok = if street == 0 {
                Some(preflop_action_token(&acts, ai, st.high_bet))
            } else {
                None
            };
            let mut nxt = self.apply_action(&st, act, pf_tok);
            let child_id = if nxt.active_mask.count_ones() == 1 {
                self.build_node(nxt)
            } else if let Some(next_p) = self.next_actor(&nxt, st.to_act) {
                nxt.to_act = next_p;
                self.build_node(nxt)
            } else {
                // Street closed -> advance street or showdown
                self.advance_street(nxt)
            };
            self.children[edges_offset as usize + ai] = child_id;
        }

        let _ = &mut st;
        node_id
    }

    fn advance_street(&mut self, mut st: BuildState) -> u32 {
        let live_n = st.active_mask.count_ones() as usize;
        let can_act = st.active_mask & !st.allin_mask;

        // River ended OR <= 1 player has chips behind -> exact showdown.
        if st.street >= 3 || can_act.count_ones() < 2 {
            self.terminal_showdowns += 1;
            let id = self.nodes.len() as u32;
            self.nodes.push(NodeKind::TerminalShowdown {
                active_mask: st.active_mask,
                investments: st.total_inv,
                saw_flop: true,
            });
            return id;
        }

        // Preflop -> Flop cap check (overflow resolves at showdown).
        if st.street == 0 {
            st.preflop_raises = st.num_raises;
            st.flop_players = live_n as u8;
            let cap = if st.preflop_raises >= 2 {
                self.cfg.max_postflop_3bet_players
            } else {
                self.cfg.max_postflop_players
            };
            if live_n > cap {
                self.overflow_showdowns += 1;
                self.terminal_showdowns += 1;
                let id = self.nodes.len() as u32;
                self.nodes.push(NodeKind::TerminalShowdown {
                    active_mask: st.active_mask,
                    investments: st.total_inv,
                    saw_flop: true,
                });
                return id;
            }
        }

        let prev_aggressor = st.street_aggressor;
        let agg_rank = if prev_aggressor == u8::MAX || ((st.active_mask >> prev_aggressor) & 1 == 0) {
            u8::MAX
        } else {
            let target_rk = postflop_order_rank(prev_aggressor as usize, self.cfg.num_players);
            let mut r = 0u8;
            for seat in 0..self.cfg.num_players {
                if (st.active_mask >> seat) & 1 != 0
                    && postflop_order_rank(seat, self.cfg.num_players) < target_rk
                {
                    r += 1;
                }
            }
            r
        };

        let next_street = st.street + 1;
        let first_p = self.first_postflop_actor(st.active_mask, st.allin_mask).unwrap();
        st.street = next_street;
        st.street_bet = [0; 8];
        st.high_bet = 0;
        st.last_raise_inc = CHIPS_PER_BB;
        st.num_raises = 0;
        st.acted_mask = 0;
        st.street_aggressor = u8::MAX;
        st.to_act = first_p;

        let pot = self.pot(&st);
        let min_behind = (0..self.cfg.num_players)
            .filter(|&p| (st.active_mask >> p) & 1 != 0)
            .map(|p| self.stack_chips - st.total_inv[p])
            .min()
            .unwrap_or(0);
        let spr = min_behind as f32 / (pot.max(1) as f32);

        let next_node_id = self.nodes.len() as u32;
        if next_street == 1 {
            let fi = self.flop_entries.len() as u32;
            st.flop_entry_idx = fi;
            st.flop_raises = 0;
            st.flop_checked_through = true;
            st.turn_raises = 0;
            st.turn_checked_through = true;
            let key = self.format_flop_key(&st.preflop_line);
            self.flop_entries.push(FlopEntry {
                node_id: next_node_id,
                preflop_key: key,
                num_active: live_n as u8,
                active_mask: st.active_mask,
                pot,
                stack_behind: min_behind,
                spr,
                is_3bet_plus: st.preflop_raises >= 2,
            });
        } else if next_street == 2 {
            st.turn_raises = 0;
            st.turn_checked_through = true;
            self.turn_entries.push(TurnEntry {
                node_id: next_node_id,
                flop_entry_idx: st.flop_entry_idx,
                num_active: live_n as u8,
                active_mask: st.active_mask,
                pot,
                stack_behind: min_behind,
                spr,
                flop_checked_through: st.flop_checked_through,
                flop_raises: st.flop_raises,
                flop_aggressor_rank: agg_rank,
            });
        } else if next_street == 3 {
            self.river_entries.push(RiverEntry {
                node_id: next_node_id,
                flop_entry_idx: st.flop_entry_idx,
                num_active: live_n as u8,
                active_mask: st.active_mask,
                pot,
                stack_behind: min_behind,
                spr,
                turn_checked_through: st.turn_checked_through,
                turn_raises: st.turn_raises,
                turn_aggressor_rank: agg_rank,
            });
        }

        let built_id = self.build_node(st);
        debug_assert_eq!(built_id, next_node_id);
        built_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_3max_and_8max_lean() {
        let cfg3 = SolverConfig::preset("lean", 3, 25.0).unwrap();
        let t3 = GameTree::build(cfg3);
        assert!(t3.stats.decision_nodes[0] > 5);
        assert!(t3.stats.flop_entries_3way >= 1);
        assert!(t3.stats.training_ram_bytes < 500 * 1024 * 1024);

        let cfg8 = SolverConfig::preset("lean", 8, 40.0).unwrap();
        let t8 = GameTree::build(cfg8);
        assert!(t8.stats.flop_entries_3way >= 20);
        // Scope #2 lean 8-seat must fit comfortably under 32 GB (well under 16 GB!).
        assert!(
            t8.stats.training_ram_bytes < 16u64 * 1024 * 1024 * 1024,
            "8-seat lean RAM too high: {} bytes",
            t8.stats.training_ram_bytes
        );
    }

    #[test]
    fn test_build_hu200_multi_sizing_preflop_keys() {
        let cfg = SolverConfig::preset("hu200_multi", 2, 200.0).unwrap();
        let t = GameTree::build(cfg.clone());
        // Distinct multi-sizing open and OOP 3-bet keys must exist without collision.
        assert!(t.preflop_by_key.contains_key("L:>BTN"));
        assert!(t.preflop_by_key.contains_key("L:BTN.r225>BB"));
        assert!(t.preflop_by_key.contains_key("L:BTN.r275>BB"));
        assert!(t.preflop_by_key.contains_key("L:BTN.r225/BB.r900>BTN"));
        assert!(t.preflop_by_key.contains_key("L:BTN.r225/BB.r1125>BTN"));
        assert!(t.preflop_by_key.contains_key("L:BTN.r275/BB.r1100>BTN"));
        assert!(t.preflop_by_key.contains_key("L:BTN.r275/BB.r1375>BTN"));
        // JSON roundtrip preserves multi-sizing fields cleanly.
        let cfg2 = SolverConfig::from_json(&cfg.to_json()).unwrap();
        assert_eq!(cfg, cfg2);
        // Fits comfortably under 1 GB training RAM.
        assert!(
            t.stats.training_ram_bytes < 1024 * 1024 * 1024,
            "hu200_multi RAM too high: {} bytes",
            t.stats.training_ram_bytes
        );
    }

    #[test]
    fn test_build_6max_cash_and_dcfr_discount() {
        let cfg = SolverConfig::preset("6max_cash", 6, 100.0).unwrap();
        assert_eq!(cfg.num_players, 6);
        assert_eq!(cfg.ante_bb, 0.0);
        assert!((cfg.rake_pct - 0.05).abs() < 1e-9);
        assert!((cfg.rake_cap_bb - 3.0).abs() < 1e-9);
        assert_eq!(cfg.limp_mode, LimpMode::None);
        let t = GameTree::build(cfg);
        assert!(t.preflop_by_key.contains_key("L:>LJ"));
        assert!(t.preflop_by_key.contains_key("L:>SB"));
        assert!(t.stats.flop_entries_3way >= 100);
        assert!(t.stats.training_ram_bytes < 4u64 * 1024 * 1024 * 1024);

        // Verify DCFR asymmetric discounting decays negative regrets faster than positive regrets
        // and discounts preflop average sums quadratically.
        let mut tiny = SolverConfig::preset("lean", 2, 20.0).unwrap();
        tiny.flop_buckets = 4;
        tiny.turn_buckets = 4;
        tiny.river_buckets = 4;
        let abs = crate::abstraction::CardAbstraction::fast_default(4, 4, 4);
        let bp = crate::blueprint::TrainingBlueprint::new(tiny, abs);
        bp.regrets[0].store(1000, std::sync::atomic::Ordering::Relaxed);
        bp.regrets[1].store(-1000, std::sync::atomic::Ordering::Relaxed);
        bp.preflop_avg[0].store(1000, std::sync::atomic::Ordering::Relaxed);
        bp.apply_linear_discount(2);
        bp.apply_linear_discount(2); // step d=2: pos=2^1.5/(2^1.5+1)=0.7388, neg=sqrt(2)/(sqrt(2)+1)=0.5858
        let r_pos = bp.regrets[0].load(std::sync::atomic::Ordering::Relaxed);
        let r_neg = bp.regrets[1].load(std::sync::atomic::Ordering::Relaxed);
        let avg0 = bp.preflop_avg[0].load(std::sync::atomic::Ordering::Relaxed);
        assert!(r_pos > r_neg.abs(), "DCFR must retain positive regrets more than negative: pos={} neg={}", r_pos, r_neg);
        assert!(avg0 < 250 && avg0 > 50, "quadratic preflop avg discount unexpected: {}", avg0);
    }

    #[test]
    fn test_local_max_and_server_max_presets() {
        // Local-max 6-max Cash (high visit-density 20 3-way SRPs + 144 HU pots + 300 SV2BKT02 buckets)
        // must fit hot in desktop RAM (<4 GB train / <1 GB live).
        let c_loc = SolverConfig::preset("6max_cash_local_max", 6, 100.0).unwrap();
        assert_eq!(c_loc.max_postflop_players, 3);
        assert_eq!(c_loc.flop_buckets, 300);
        assert_eq!(c_loc, SolverConfig::from_json(&c_loc.to_json()).unwrap());
        let t_loc = GameTree::build(c_loc);
        assert_eq!(t_loc.stats.flop_entries_3way, 20);
        assert!(
            t_loc.stats.training_ram_bytes < 4u64 * 1024 * 1024 * 1024,
            "6max_cash_local_max must stay compact for high local visit density: {} bytes",
            t_loc.stats.training_ram_bytes
        );
        assert!(t_loc.stats.inference_ram_bytes < 1024 * 1024 * 1024);

        // HU 200bb Server-Max (4 opens, 3 OOP 3-bets, non-allin 5-bet, 1000 buckets).
        let c_hu = SolverConfig::preset("hu200_server_max", 2, 200.0).unwrap();
        assert_eq!(c_hu.open_sizes_bb.len(), 4);
        assert_eq!(c_hu.threebet_oop_mults.len(), 3);
        assert_eq!(c_hu.max_preflop_raises, 5);
        assert_eq!(c_hu.flop_buckets, 1000);
        assert_eq!(c_hu, SolverConfig::from_json(&c_hu.to_json()).unwrap());
        let t_hu = GameTree::build(c_hu);
        assert!(t_hu.preflop_by_key.contains_key("L:BTN.r200>BB"));
        assert!(t_hu.preflop_by_key.contains_key("L:BTN.r300>BB"));
        assert!(t_hu.stats.inference_ram_bytes < 4u64 * 1024 * 1024 * 1024);

        // Server-Max 6-max & 8-max config JSON round-trips (tree RAM verified via release `estimate`).
        for name in ["6max_cash_server_max", "8max_cash_server_max"] {
            let cs = SolverConfig::preset(name, 6, 100.0).unwrap();
            assert!(cs.allow_cold_call_3bet);
            assert_eq!(cs, SolverConfig::from_json(&cs.to_json()).unwrap());
        }
    }
}
