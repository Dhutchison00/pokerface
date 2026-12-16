//! Real-time depth-limited subgame search with Pluribus k-continuations (exact unabstracted
//! current street, arbitrary unequal stacks & side pots, off-tree bet injection, parallel
//! Linear External-Sampling MCCFR).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU64, Ordering};
use std::time::Instant;

static CANCEL_SEARCH: AtomicBool = AtomicBool::new(false);

pub fn set_search_cancelled(v: bool) {
    CANCEL_SEARCH.store(v, Ordering::Relaxed);
}

#[inline]
pub fn is_search_cancelled() -> bool {
    CANCEL_SEARCH.load(Ordering::Relaxed)
}

use crate::blueprint::InferenceBlueprint;
use crate::cards::{
    combo_cards, combo_index, format_combo, parse_cards, parse_combo, preflop_class_combos,
    preflop_class_name, NUM_COMBOS,
};
use crate::config::{StreetMenu, CHIPS_PER_BB};
use crate::eval::{evaluate7, init_tables, settle_showdown};
use crate::json::Json;
use crate::rng::Rng;
use crate::tree::{Action, ActionKind, NodeKind};

const MAX_SUB_REGRET: i64 = 1_500_000_000;
const EV_FIXED_SCALE: f64 = 10.0; // Fixed-point precision for linear-weighted atomic EV accumulation
const MAX_SEARCH_PLAYERS: usize = 8;

/// Apply ICM Bubble Factor (`bf >= 1.0`) to a player's postflop net chip payoff (`net`).
/// Losses (`net < 0.0`) are scaled by `bf` (`d$EV_lose / d$EV_win`), capturing tournament ICM
/// risk-aversion while remaining an exact identity (`net`) when `bf == 1.0`.
#[inline(always)]
pub(crate) fn apply_bubble_factor(net: f64, bf: f64) -> f64 {
    if net < 0.0 {
        net * bf
    } else {
        net
    }
}

/// Continuous Soft Bayesian carry-range update with per-combo trembling-hand prior retention:
///   - Every action blends at least `BASE_PRIOR_MIX` (4%) marginal-prior shrinkage:
///       `p_eff(a | c) = (1 - prior_mix) * p(a | c) + prior_mix * p_avg(a)`
///     which equals `post_mix * (next_r[i] / after_sum) + prior_mix * (prior[i] / before_sum)`.
///     This preserves exact probability normalization, never hallucinates combos absent from
///     `prior` (`prior[i] == 0` stays `0`), keeps ~96% exact Bayes weight on normal combos,
///     and prevents upstream abstraction mismatch from hard-zeroing trapped monsters (`p = 0`)
///     entering downstream subgames.
///   - `frac >= 0.05`: baseline `prior_mix = 0.04` (trembling-hand trap retention).
///   - `0.002 <= frac < 0.05`: polarized line (e.g. Turn raise / overbet) — smooth quadratic
///     ramp `0.04 -> 0.15` so polarized lines stay >90% polarized without zeroing tail combos.
///   - `frac < 0.002`: smooth linear ramp `0.15 -> 1.0` prior as `frac -> 0`.
pub(crate) fn soft_carry_update(
    prior: &mut [f64],
    next_r: &[f64],
    before_sum: f64,
    after_sum: f64,
) {
    const BASE_PRIOR_MIX: f64 = 0.04;
    if before_sum <= 1e-12 || after_sum <= 1e-12 {
        return;
    }
    let frac = after_sum / before_sum;
    let prior_mix = if frac >= 0.05 {
        BASE_PRIOR_MIX
    } else if frac >= 0.002 {
        let t = (0.05 - frac) / (0.05 - 0.002);
        BASE_PRIOR_MIX + (0.15 - BASE_PRIOR_MIX) * t * t
    } else {
        1.0 - 0.85 * (frac / 0.002)
    };
    let post_mix = 1.0 - prior_mix;
    let inv_after = 1.0 / after_sum;
    let inv_before = 1.0 / before_sum;
    for i in 0..prior.len() {
        prior[i] = post_mix * (next_r[i] * inv_after) + prior_mix * (prior[i] * inv_before);
    }
}

/// Exact same-street Bayesian range update for Stage-1 -> Stage-2 multiway subgame re-solving.
///
/// Unlike street-to-street carry (`soft_carry_update`, which mixes 4-15% prior to guard against
/// upstream Flop abstraction mismatch), Stage 1 and Stage 2 share the EXACT same board and street
/// (with `forced_obs` already injected into Stage 1).
/// - On River (`min_prior_mix == 0.0`): Stage 1 runs ~10M+ fast showdown deals with zero leaf
///   rollouts, so pure exact Bayes (`prior_mix = 0.0`) avoids injecting phantom air into polarized
///   River overbets/all-ins.
/// - On Flop/Turn (`min_prior_mix == 0.02`): Stage 1 has fewer visits/combo due to `DepthLeaf`
///   rollouts, so a tiny 2% prior floor stabilizes deep multi-action Turn lines without diluting
///   polarized betting ranges.
fn exact_same_street_update(
    prior: &mut [f64],
    next_r: &[f64],
    before_sum: f64,
    after_sum: f64,
    base_prior_mix: f64,
) {
    if before_sum <= 1e-12 || after_sum <= 1e-12 {
        return;
    }
    let frac = after_sum / before_sum;
    let prior_mix = if frac >= 0.03 {
        base_prior_mix
    } else if frac >= 0.002 {
        let t = (0.03 - frac) / (0.03 - 0.002);
        base_prior_mix + (0.10 - base_prior_mix) * t * t
    } else {
        0.10 + 0.50 * ((0.002 - frac) / 0.002)
    };
    let post_mix = 1.0 - prior_mix;
    let inv_after = 1.0 / after_sum;
    let inv_before = 1.0 / before_sum;
    for i in 0..prior.len() {
        prior[i] = post_mix * (next_r[i] * inv_after) + prior_mix * (prior[i] * inv_before);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObservedAction {
    pub kind: ActionKind,
    /// Street total bet/raise-to in chips (used for Bet/Raise/AllIn).
    pub to_chips: i32,
}

#[derive(Clone, Debug)]
pub struct SearchRequest {
    pub board: Vec<u8>,
    pub starting_pot_chips: i32,
    /// Remaining stack behind at start of street for each active player in postflop order (2..=8).
    pub stacks_chips: Vec<i32>,
    /// Per-player weighted combos `(combo_idx, weight)` (filtered to live board cards).
    pub ranges: Vec<Vec<(u16, f32)>>,
    pub preflop_key: Option<String>,
    pub menu: StreetMenu,
    pub actions_so_far: Vec<ObservedAction>,
    pub rake_pct: f64,
    pub rake_cap_chips: i32,
    /// Per-player ICM Bubble Factors (`>= 1.0`, default `1.0` = Chip EV). Losses are weighted by
    /// `bubble_factors[p]`, enabling chip-leader pressure and ICM-tight defending postflop.
    pub bubble_factors: Vec<f64>,
    pub allin_frac: f64,
    pub time_budget_ms: u64,
    pub max_iterations: u64,
    /// Optional convergence target (% of pot exploitability) for `exact_hu`.
    /// When `None`, defaults to `exact_hu`'s standard real-time target (`0.12%`).
    pub target_exploit_pct: Option<f64>,
    /// Enable Reach-Safe / Maxmargin subgame re-solving on HU Turn & River off-tree or low-reach
    /// opponent actions (default `true`; set `false` only for unsafe ablation testing).
    pub safe_resolve: bool,
    pub num_threads: usize,
    pub seed: u64,
    /// Number of continuation strategies at depth-limit leaves (Pluribus default: 4).
    pub k_continuations: usize,
    /// Whether OOP (player 0) may open-bet on the flop when acting first with no observed donk.
    /// Set `false` in HU SRPs / limped / 4-bet pots where OOP is not the preflop aggressor
    /// (observed villain donks are still injected automatically via `forced_obs`).
    pub allow_oop_donk: bool,
    pub carry_only: bool,
    pub hero_player: Option<usize>,
    pub hero_combo: Option<u16>,
}

/// Parse a GTOpen/solver range string (`"AhKh:0.5,QsQd:1.0"` OR 169-class `"AA,KK:0.5"`)
/// into live `(combo_idx, weight)` entries excluding `board`.
pub fn parse_range_str(text: &str, board: &[u8]) -> Result<Vec<(u16, f32)>, String> {
    let mut board_mask: u64 = 0;
    for &c in board {
        board_mask |= 1u64 << c;
    }
    let mut weights = [0.0f32; NUM_COMBOS];
    let mut class_map: Option<BTreeMap<String, usize>> = None;

    for raw in text.split(|c: char| c == ',' || c.is_whitespace()) {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        let (hand_part, w) = if let Some((h, f)) = tok.split_once(':') {
            let wf: f32 = f.parse().map_err(|_| format!("bad range weight '{}'", tok))?;
            (h.trim(), wf)
        } else {
            (tok, 1.0f32)
        };
        if w <= 0.0 {
            continue;
        }
        if hand_part.len() == 4 {
            if let Some((c1, c2)) = parse_combo(hand_part) {
                if ((board_mask >> c1) & 1 == 0) && ((board_mask >> c2) & 1 == 0) {
                    weights[combo_index(c1, c2)] = w;
                }
                continue;
            }
        }
        // Fallback: 169 hand class name ("AA", "AKs", "AKo")
        let cmap = class_map.get_or_insert_with(|| {
            let mut m = BTreeMap::new();
            for cls in 0..169 {
                m.insert(preflop_class_name(cls), cls);
            }
            m
        });
        if let Some(&cls) = cmap.get(hand_part) {
            for (c1, c2) in preflop_class_combos(cls) {
                if ((board_mask >> c1) & 1 == 0) && ((board_mask >> c2) & 1 == 0) {
                    weights[combo_index(c1, c2)] = w;
                }
            }
        } else {
            return Err(format!("unrecognized range token '{}'", tok));
        }
    }

    let mut out = Vec::new();
    for idx in 0..NUM_COMBOS {
        if weights[idx] > 1e-6 {
            out.push((idx as u16, weights[idx]));
        }
    }
    if out.is_empty() {
        return Err("range has no live combos on this board".into());
    }
    Ok(out)
}

impl SearchRequest {
    #[inline]
    pub fn bubble_factor(&self, p: usize) -> f64 {
        self.bubble_factors.get(p).copied().unwrap_or(1.0).clamp(1.0, 3.0)
    }

    pub fn from_json(j: &Json) -> Result<Self, String> {
        let board_str = j
            .get("board")
            .and_then(|v| v.as_str())
            .ok_or("missing 'board'")?;
        let board = parse_cards(board_str).ok_or("invalid 'board' cards")?;
        if !(3..=5).contains(&board.len()) {
            return Err(format!("board must have 3..=5 cards, got {}", board.len()));
        }

        let pot_bb = j
            .get("starting_pot_bb")
            .or_else(|| j.get("pot_bb"))
            .and_then(|v| v.as_f64())
            .ok_or("missing 'starting_pot_bb'")?;
        let starting_pot_chips = (pot_bb * CHIPS_PER_BB as f64).round() as i32;

        let stacks_arr = j
            .get("stacks_bb")
            .and_then(|v| v.as_arr())
            .ok_or("missing 'stacks_bb'")?;
        let n = stacks_arr.len();
        if !(2..=MAX_SEARCH_PLAYERS).contains(&n) {
            return Err(format!("search supports 2..={} active players, got {}", MAX_SEARCH_PLAYERS, n));
        }
        let mut stacks_chips = Vec::with_capacity(n);
        for v in stacks_arr {
            let s = v.as_f64().ok_or("non-numeric stack")?;
            stacks_chips.push((s.max(0.0) * CHIPS_PER_BB as f64).round() as i32);
        }

        let ranges_arr = j
            .get("ranges")
            .and_then(|v| v.as_arr())
            .ok_or("missing 'ranges'")?;
        if ranges_arr.len() != n {
            return Err("ranges length must match stacks_bb length".into());
        }
        let mut ranges = Vec::with_capacity(n);
        for r in ranges_arr {
            if let Some(s) = r.as_str() {
                ranges.push(parse_range_str(s, &board)?);
            } else if let Some(arr) = r.as_arr() {
                let mut vec = Vec::with_capacity(arr.len());
                let mut bmask = 0u64;
                for &c in &board {
                    bmask |= 1u64 << c;
                }
                for item in arr {
                    let pair = item.as_arr().ok_or("range entry must be [combo, weight]")?;
                    let cstr = pair[0].as_str().ok_or("combo must be string")?;
                    let w = pair[1].as_f64().ok_or("weight must be number")? as f32;
                    let (c1, c2) = parse_combo(cstr).ok_or("bad combo")?;
                    if w > 1e-6 && ((bmask >> c1) & 1 == 0) && ((bmask >> c2) & 1 == 0) {
                        vec.push((combo_index(c1, c2) as u16, w));
                    }
                }
                if vec.is_empty() {
                    return Err("empty range after board filtering".into());
                }
                ranges.push(vec);
            } else {
                return Err("each range must be string or [[combo, weight], ...]".into());
            }
        }

        let mut actions_so_far = Vec::new();
        if let Some(arr) = j.get("actions").and_then(|v| v.as_arr()) {
            for a in arr {
                let kstr = a.get("kind").and_then(|v| v.as_str()).unwrap_or("");
                let kind = match kstr.to_ascii_lowercase().as_str() {
                    "fold" => ActionKind::Fold,
                    "check" => ActionKind::Check,
                    "call" => ActionKind::Call,
                    "bet" => ActionKind::Bet,
                    "raise" => ActionKind::Raise,
                    "allin" | "all-in" | "jam" => ActionKind::AllIn,
                    other => return Err(format!("unknown observed action '{}'", other)),
                };
                let to_bb = a.get("to_bb").and_then(|v| v.as_f64()).unwrap_or(0.0);
                actions_so_far.push(ObservedAction {
                    kind,
                    to_chips: (to_bb * CHIPS_PER_BB as f64).round() as i32,
                });
            }
        }

        let default_menu = if n >= 4 {
            // Compact multiway menu for 4-8 players so trees remain visit-dense in 5s.
            StreetMenu {
                bet_pcts: vec![33.0, 75.0],
                raise_pcts: vec![],
                bet_allin: board.len() == 5,
                raise_allin: true,
                max_raises: 2,
            }
        } else if board.len() == 5 {
            let min_stk = stacks_chips.iter().copied().filter(|&s| s > 0).min().unwrap_or(0);
            let spr = min_stk as f64 / (starting_pot_chips.max(1) as f64);
            if n == 2 && spr > 4.0 {
                // Deep HU River (e.g. 200bb SRP/limp): include realistic polarized overbet (200%),
                // big raise (125%), and 3-bet depth (`max_raises: 3`). Node-level SPR gating in
                // `exact_hu` suppresses absurd 15-44x pot shoves while automatically enabling
                // all-in once betting grows the pot (local SPR <= 4.0 bet / <= 3.5 raise).
                StreetMenu {
                    bet_pcts: vec![33.0, 75.0, 125.0, 200.0],
                    raise_pcts: vec![60.0, 125.0],
                    bet_allin: true,
                    raise_allin: true,
                    max_raises: 3,
                }
            } else {
                StreetMenu {
                    bet_pcts: vec![33.0, 75.0, 125.0],
                    raise_pcts: vec![60.0],
                    bet_allin: true,
                    raise_allin: true,
                    max_raises: 2,
                }
            }
        } else if board.len() == 4 {
            let range_pairs = if n == 2 {
                ranges[0].len().saturating_mul(ranges[1].len())
            } else {
                0
            };
            let min_stk = stacks_chips.iter().copied().filter(|&s| s > 0).min().unwrap_or(0);
            let spr = min_stk as f64 / (starting_pot_chips.max(1) as f64);
            let turn_agg_seen = actions_so_far
                .iter()
                .filter(|a| matches!(a.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn))
                .count();
            // Unlock Turn 3-bets (`max_raises: 3`) when already facing a Turn raise (`turn_agg_seen >= 2`)
            // or on narrow HU Turn ranges (`range_pairs <= 120_000`, e.g. 3-bet/4-bet/raised-flop pots).
            // Node-level SPR gating in `exact_hu` (`<= 3.5x` pot-after-call) keeps 1st raises safe while
            // automatically allowing 3-bet all-ins once the Turn pot grows.
            let allow_turn_3bet = n == 2 && (turn_agg_seen >= 2 || range_pairs <= 120_000);
            if n == 2 && range_pairs > 250_000 && spr > 3.5 {
                // Ultra-wide, deep HU Turn (e.g. 200bb k-k SRP with 500-1000 combos/side): crisp
                // polarized 2-bet menu (`50% / 125% + 60% raise`); dynamically opens 3-bet depth
                // only if a Turn raise occurs.
                StreetMenu {
                    bet_pcts: vec![50.0, 125.0],
                    raise_pcts: vec![60.0],
                    bet_allin: false,
                    raise_allin: allow_turn_3bet || spr <= 4.0,
                    max_raises: if allow_turn_3bet { 3 } else { 2 },
                }
            } else {
                // Medium/narrow HU Turn (and shallow deep Turns): full 3-size polarized menu
                // (`33%` block / `75%` geometric / `150%` overbet) matching GTO Wizard polarity.
                StreetMenu {
                    bet_pcts: vec![33.0, 75.0, 150.0],
                    raise_pcts: vec![60.0],
                    bet_allin: false,
                    raise_allin: n != 2 || allow_turn_3bet || spr <= 5.0,
                    max_raises: if allow_turn_3bet { 3 } else { 2 },
                }
            }
        } else if n == 2 && board.len() == 3 {
            let flop_agg_seen = actions_so_far
                .iter()
                .filter(|a| matches!(a.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn))
                .count();
            // Rich polarized HU Flop menu (`25%` range c-bet / `67%` geometric / `125%` overbet +
            // crisp `50%` ~3.5x raise) matching GTOpen/GTO Wizard geometry while keeping `flop_dl`
            // leaf count compact (7 leaves SRP / 11 leaves 3bp); unlocks 3-bet depth when already
            // facing a Flop raise. Node-level SPR gating prevents absurd >4x pot jams.
            StreetMenu {
                bet_pcts: vec![25.0, 67.0, 125.0],
                raise_pcts: vec![50.0],
                bet_allin: true,
                raise_allin: true,
                max_raises: if flop_agg_seen >= 2 { 3 } else { 2 },
            }
        } else {
            StreetMenu {
                bet_pcts: vec![33.0, 75.0],
                raise_pcts: vec![60.0],
                bet_allin: false,
                raise_allin: true,
                max_raises: 2,
            }
        };
        let menu = if let Some(mj) = j.get("menu") {
            StreetMenu::from_json(mj)?
        } else {
            default_menu
        };

        let hero_player = j.get("hero_player").and_then(|v| v.as_usize());
        let hero_combo = match j.get("hero_combo").and_then(|v| v.as_str()) {
            Some(s) => {
                let (c1, c2) = parse_combo(s).ok_or("invalid hero_combo")?;
                Some(combo_index(c1, c2) as u16)
            }
            None => None,
        };

        let mut bubble_factors = vec![1.0f64; n];
        if let Some(arr) = j.get("bubble_factors").and_then(|v| v.as_arr()) {
            for (i, v) in arr.iter().take(n).enumerate() {
                if let Some(bf) = v.as_f64() {
                    if bf.is_finite() {
                        bubble_factors[i] = bf.clamp(1.0, 3.0);
                    }
                }
            }
        }

        Ok(Self {
            board,
            starting_pot_chips,
            stacks_chips,
            ranges,
            preflop_key: j.get("preflop_key").and_then(|v| v.as_str()).map(|s| s.to_string()),
            menu,
            actions_so_far,
            rake_pct: j.get("rake_pct").and_then(|v| v.as_f64()).unwrap_or(0.0),
            rake_cap_chips: (j.get("rake_cap_bb").and_then(|v| v.as_f64()).unwrap_or(0.0)
                * CHIPS_PER_BB as f64)
                .round() as i32,
            bubble_factors,
            allin_frac: j.get("allin_frac").and_then(|v| v.as_f64()).unwrap_or(0.85),
            time_budget_ms: j.get("time_budget_ms").and_then(|v| v.as_usize()).unwrap_or(5000) as u64,
            max_iterations: j.get("max_iterations").and_then(|v| v.as_usize()).unwrap_or(0) as u64,
            target_exploit_pct: j.get("target_exploit_pct").and_then(|v| v.as_f64()),
            safe_resolve: j.get("safe_resolve").and_then(|v| v.as_bool()).unwrap_or(true),
            num_threads: j
                .get("num_threads")
                .and_then(|v| v.as_usize())
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|p| p.get())
                        .unwrap_or(8)
                }),
            seed: j.get("seed").and_then(|v| v.as_usize()).unwrap_or(20261203) as u64,
            k_continuations: j
                .get("k_continuations")
                .and_then(|v| v.as_usize())
                .unwrap_or(4)
                .clamp(1, 4),
            allow_oop_donk: j
                .get("allow_oop_donk")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            carry_only: j
                .get("carry_only")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            hero_player,
            hero_combo,
        })
    }
}

#[derive(Clone, Debug)]
enum SubNode {
    Decision {
        player: u8,
        num_actions: u8,
        edges_offset: u32,
        regret_offset: usize,
        avg_offset: usize,
        pot: i32,
        to_call: i32,
    },
    TerminalFold {
        winner: u8,
        investments: [i32; MAX_SEARCH_PLAYERS],
    },
    TerminalShowdown {
        active_mask: u8,
        investments: [i32; MAX_SEARCH_PLAYERS],
    },
    DepthLeaf {
        leaf_idx: u32,
        active_mask: u8,
        investments: [i32; MAX_SEARCH_PLAYERS],
        bp_cont_node: Option<u32>,
    },
}

#[derive(Clone)]
struct SubState {
    active_mask: u8,
    allin_mask: u8,
    acted_mask: u8,
    street_bet: [i32; MAX_SEARCH_PLAYERS],
    high_bet: i32,
    last_raise_inc: i32,
    num_raises: u8,
    to_act: u8,
    checked_through: bool,
    last_aggressor: u8,
}

struct Subgame {
    num_players: usize,
    street: usize, // 1=flop, 2=turn, 3=river
    starting_pot: i32,
    stacks: [i32; MAX_SEARCH_PLAYERS],
    rake_pct: f64,
    rake_cap: i32,
    k_cont: usize,
    bubble_factors: [f64; MAX_SEARCH_PLAYERS],
    /// Active combos per player: `combos[p][local_idx] = (combo_idx, weight)`
    combos: Vec<Vec<(u16, f32)>>,
    /// Map global combo_idx -> local index (u16::MAX if absent)
    combo_to_local: Vec<[u16; NUM_COMBOS]>,
    /// Sampling CDF per player
    cdfs: Vec<Vec<f32>>,
    nodes: Vec<SubNode>,
    actions: Vec<Action>,
    children: Vec<u32>,
    /// Target node reached after walking `actions_so_far`.
    target_node: u32,
    /// Exact betting state at `target_node` (used by Stage-2 observed-node rooted multiway solving).
    target_state: Option<SubState>,
    /// Active player mask at root of this subgame (skips traversing already-folded seats).
    root_active_mask: u8,
    /// Number of observed street actions already absorbed into this subgame's root state.
    root_obs_len: usize,
    /// Per-node exact-combo regrets (`i32`) and linear-weighted avg strategy (`i64`).
    regrets: Vec<AtomicI32>,
    avg_strat: Vec<AtomicI64>,
    /// Depth-limit leaf k-continuation regrets: `leaf_regrets[leaf_idx][player]` offset.
    /// Indexed by `leaf_regret_offsets[leaf_idx * MAX_SEARCH_PLAYERS + p] + local_combo * k_cont + k`.
    leaf_regret_offsets: Vec<usize>,
    leaf_regrets: Vec<AtomicI32>,
    /// Per-action EV accumulators for `target_node` ONLY (`local_combo * na + a`).
    target_ev_sum: Vec<AtomicI64>,
    target_ev_cnt: Vec<AtomicU64>,
    iterations: u64,
}

impl Subgame {
    fn build(req: &SearchRequest, bp: Option<&InferenceBlueprint>) -> Self {
        let n = req.stacks_chips.len();
        let mut allin_mask = 0u8;
        let mut active_mask = 0u8;
        for p in 0..n {
            active_mask |= 1u8 << p;
            if req.stacks_chips[p] <= 0 {
                allin_mask |= 1u8 << p;
            }
        }
        let first_p = (0..n)
            .find(|&p| (allin_mask >> p) & 1 == 0)
            .unwrap_or(0) as u8;
        let init_state = SubState {
            active_mask,
            allin_mask,
            acted_mask: 0,
            street_bet: [0; MAX_SEARCH_PLAYERS],
            high_bet: 0,
            last_raise_inc: CHIPS_PER_BB,
            num_raises: 0,
            to_act: first_p,
            checked_through: true,
            last_aggressor: u8::MAX,
        };
        Self::build_with_state(req, bp, init_state, None, 0)
    }

    fn build_with_state(
        req: &SearchRequest,
        bp: Option<&InferenceBlueprint>,
        init_state: SubState,
        override_ranges: Option<Vec<Vec<(u16, f32)>>>,
        root_obs_len: usize,
    ) -> Self {
        let n = req.stacks_chips.len();
        let street = req.board.len() - 2; // 3->1 (flop), 4->2 (turn), 5->3 (river)
        let mut stacks = [0i32; MAX_SEARCH_PLAYERS];
        for p in 0..n {
            stacks[p] = req.stacks_chips[p];
        }

        let src_ranges = override_ranges.as_ref().unwrap_or(&req.ranges);
        let mut combos = Vec::with_capacity(n);
        let mut combo_to_local = vec![[u16::MAX; NUM_COMBOS]; n];
        let mut cdfs = Vec::with_capacity(n);
        for p in 0..n {
            let list = src_ranges[p].clone();
            let tot: f32 = list.iter().map(|(_, w)| *w).sum();
            let mut cdf = Vec::with_capacity(list.len());
            let mut acc = 0.0f32;
            for (li, &(cidx, w)) in list.iter().enumerate() {
                combo_to_local[p][cidx as usize] = li as u16;
                acc += w / tot.max(1e-12);
                cdf.push(acc);
            }
            if let Some(last) = cdf.last_mut() {
                *last = 1.0;
            }
            combos.push(list);
            cdfs.push(cdf);
        }

        let min_stack = stacks[..n].iter().copied().filter(|&s| s > 0).min().unwrap_or(0);
        let root_spr = min_stack as f32 / (req.starting_pot_chips.max(1) as f32);
        let flop_entry_idx = bp.and_then(|b| {
            b.tree
                .find_flop_entry(req.preflop_key.as_deref(), n, root_spr)
        });

        struct Builder<'a> {
            req: &'a SearchRequest,
            bp: Option<&'a InferenceBlueprint>,
            flop_entry_idx: Option<usize>,
            n: usize,
            street: usize,
            stacks: [i32; MAX_SEARCH_PLAYERS],
            combo_counts: [usize; MAX_SEARCH_PLAYERS],
            nodes: Vec<SubNode>,
            actions: Vec<Action>,
            children: Vec<u32>,
            total_regrets: usize,
            leaf_regret_offsets: Vec<usize>,
            total_leaf_regrets: usize,
            num_leaves: u32,
        }

        impl<'a> Builder<'a> {
            fn next_actor(&self, st: &SubState, after: u8) -> Option<u8> {
                let can_act = st.active_mask & !st.allin_mask;
                if can_act == 0 {
                    return None;
                }
                for step in 1..=self.n {
                    let cand = ((after as usize + step) % self.n) as u8;
                    if (can_act >> cand) & 1 == 0 {
                        continue;
                    }
                    let has_acted = (st.acted_mask >> cand) & 1 != 0;
                    if !has_acted || st.street_bet[cand as usize] < st.high_bet {
                        if st.street_bet[cand as usize] >= st.high_bet && can_act.count_ones() <= 1
                        {
                            return None;
                        }
                        return Some(cand);
                    }
                }
                None
            }

            fn legal_actions(&self, st: &SubState, forced_obs: Option<&ObservedAction>) -> Vec<Action> {
                let p = st.to_act as usize;
                let max_to = self.stacks[p];
                let rem = (max_to - st.street_bet[p]).max(0);
                let facing = (st.high_bet - st.street_bet[p]).max(0);
                let pot_now = self.req.starting_pot_chips
                    + st.street_bet[..self.n].iter().sum::<i32>();

                let mut out = Vec::with_capacity(8);
                if facing > 0 {
                    out.push(Action { kind: ActionKind::Fold, amount: 0, pot_pct: 0.0 });
                    let call_to = st.high_bet.min(max_to);
                    let kind = if call_to >= max_to { ActionKind::AllIn } else { ActionKind::Call };
                    out.push(Action { kind, amount: call_to, pot_pct: 0.0 });
                } else {
                    out.push(Action { kind: ActionKind::Check, amount: 0, pot_pct: 0.0 });
                }

                let any_other = (st.active_mask & !st.allin_mask & !(1u8 << p)) != 0;
                let suppress_oop_donk = self.street == 1
                    && !self.req.allow_oop_donk
                    && st.acted_mask == 0
                    && st.high_bet == 0
                    && st.to_act == 0;
                let can_raise = max_to > st.high_bet
                    && any_other
                    && st.num_raises < self.req.menu.max_raises
                    && !suppress_oop_donk;

                let mut added_allin = false;
                if can_raise {
                    let snap_to = (st.street_bet[p] as f64 + rem as f64 * self.req.allin_frac).round() as i32;
                    let min_legal = if facing > 0 {
                        st.high_bet + st.last_raise_inc.max(CHIPS_PER_BB)
                    } else {
                        CHIPS_PER_BB
                    };
                    let mut prev = 0i32;

                    if facing == 0 {
                        for &pct in &self.req.menu.bet_pcts {
                            let amt = (((pot_now as f64) * pct / 100.0).round() as i32).max(min_legal);
                            if amt >= snap_to || amt >= max_to {
                                if !added_allin {
                                    out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                                    added_allin = true;
                                }
                            } else if prev == 0 || (amt - prev).abs() as f64 > 0.08 * amt as f64 {
                                out.push(Action { kind: ActionKind::Bet, amount: amt, pot_pct: pct as f32 });
                                prev = amt;
                            }
                        }
                        if self.req.menu.bet_allin
                            && !added_allin
                            && (rem as f64) <= (pot_now.max(1) as f64) * 4.0
                        {
                            out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                        }
                    } else {
                        let base = pot_now + facing;
                        for &pct in &self.req.menu.raise_pcts {
                            let add = ((base as f64) * pct / 100.0).round() as i32;
                            let amt = (st.high_bet + add).max(min_legal);
                            if amt >= snap_to || amt >= max_to {
                                if !added_allin {
                                    out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                                    added_allin = true;
                                }
                            } else if prev == 0 || (amt - prev).abs() as f64 > 0.08 * amt as f64 {
                                out.push(Action { kind: ActionKind::Raise, amount: amt, pot_pct: pct as f32 });
                                prev = amt;
                            }
                        }
                        if self.req.menu.raise_allin
                            && !added_allin
                            && (self.req.menu.raise_pcts.is_empty()
                                || ((rem - facing).max(0) as f64) <= (base.max(1) as f64) * 3.5)
                        {
                            out.push(Action { kind: ActionKind::AllIn, amount: max_to, pot_pct: 0.0 });
                        }
                    }
                }

                // Off-tree observed bet/raise injection (Pluribus real-time tree reconstruction).
                if let Some(obs) = forced_obs {
                    if matches!(obs.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn)
                        && max_to > st.high_bet
                    {
                        let target = obs.to_chips.min(max_to).max(st.high_bet + 1);
                        let is_allin = obs.kind == ActionKind::AllIn || target >= max_to;
                        let already_close = out.iter().any(|a| {
                            matches!(a.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn)
                                && ((is_allin && a.kind == ActionKind::AllIn)
                                    || ((a.amount - target).abs() as f64 <= 0.12 * target.max(1) as f64))
                        });
                        if !already_close {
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
                                ((target - st.high_bet) as f32 / (pot_now + facing).max(1) as f32)
                                    * 100.0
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
                        .filter(|(_, a)| {
                            matches!(a.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn)
                        })
                        .min_by_key(|(_, a)| (a.amount - obs.to_chips).abs())
                        .map(|(i, _)| i),
                }
            }

            fn apply(&self, st: &SubState, act: Action) -> SubState {
                let mut nxt = st.clone();
                let p = st.to_act as usize;
                nxt.acted_mask |= 1u8 << p;
                match act.kind {
                    ActionKind::Fold => {
                        nxt.active_mask &= !(1u8 << p);
                    }
                    ActionKind::Check => {}
                    ActionKind::Call => {
                        nxt.street_bet[p] = act.amount.min(self.stacks[p]);
                        if nxt.street_bet[p] >= self.stacks[p] {
                            nxt.allin_mask |= 1u8 << p;
                        }
                    }
                    ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn => {
                        let prev_high = st.high_bet;
                        nxt.street_bet[p] = act.amount.min(self.stacks[p]);
                        if nxt.street_bet[p] >= self.stacks[p] {
                            nxt.allin_mask |= 1u8 << p;
                        }
                        if nxt.street_bet[p] > prev_high {
                            let inc = nxt.street_bet[p] - prev_high;
                            if inc > nxt.last_raise_inc {
                                nxt.last_raise_inc = inc;
                            }
                            nxt.high_bet = nxt.street_bet[p];
                            nxt.num_raises += 1;
                            nxt.checked_through = false;
                            nxt.last_aggressor = st.to_act;
                        }
                    }
                }
                nxt
            }

            fn build_rec(
                &mut self,
                st: SubState,
                obs_slice: &[ObservedAction],
                on_obs_path: bool,
                target_out: &mut u32,
                target_state_out: &mut Option<SubState>,
            ) -> u32 {
                if st.active_mask.count_ones() == 1 {
                    let id = self.nodes.len() as u32;
                    let winner = st.active_mask.trailing_zeros() as u8;
                    self.nodes.push(SubNode::TerminalFold {
                        winner,
                        investments: st.street_bet,
                    });
                    if on_obs_path && obs_slice.is_empty() {
                        *target_out = id;
                    }
                    return id;
                }

                let forced = if on_obs_path { obs_slice.first() } else { None };
                let acts = self.legal_actions(&st, forced);
                let na = acts.len() as u8;
                let node_id = self.nodes.len() as u32;
                let p = st.to_act as usize;
                let nc = self.combo_counts[p];
                let reg_off = self.total_regrets;
                self.total_regrets += nc * (na as usize);

                let pot = self.req.starting_pot_chips + st.street_bet[..self.n].iter().sum::<i32>();
                let to_call = (st.high_bet - st.street_bet[p]).max(0);
                let edges_offset = self.actions.len() as u32;
                self.actions.extend_from_slice(&acts);
                self.children.resize(self.children.len() + acts.len(), 0);

                self.nodes.push(SubNode::Decision {
                    player: st.to_act,
                    num_actions: na,
                    edges_offset,
                    regret_offset: reg_off,
                    avg_offset: reg_off,
                    pot,
                    to_call,
                });

                let matched_ai = forced.and_then(|o| Self::match_obs(&acts, o));
                if on_obs_path && (obs_slice.is_empty() || matched_ai.is_none()) {
                    *target_out = node_id;
                    *target_state_out = Some(st.clone());
                }

                for (ai, &act) in acts.iter().enumerate() {
                    let child_on_path = on_obs_path && matched_ai == Some(ai);
                    let next_obs = if child_on_path {
                        &obs_slice[1..]
                    } else {
                        &[][..]
                    };
                    let mut nxt = self.apply(&st, act);
                    let child_id = if nxt.active_mask.count_ones() == 1 {
                        self.build_rec(nxt, next_obs, child_on_path, target_out, target_state_out)
                    } else if let Some(np) = self.next_actor(&nxt, st.to_act) {
                        nxt.to_act = np;
                        self.build_rec(nxt, next_obs, child_on_path, target_out, target_state_out)
                    } else {
                        self.make_street_end(nxt, child_on_path && next_obs.is_empty(), target_out)
                    };
                    self.children[edges_offset as usize + ai] = child_id;
                }
                node_id
            }

            fn make_street_end(&mut self, st: SubState, is_target: bool, target_out: &mut u32) -> u32 {
                let id = self.nodes.len() as u32;
                let can_act = st.active_mask & !st.allin_mask;
                if self.street >= 3 || can_act.count_ones() < 2 || self.bp.is_none() {
                    self.nodes.push(SubNode::TerminalShowdown {
                        active_mask: st.active_mask,
                        investments: st.street_bet,
                    });
                } else {
                    let leaf_idx = self.num_leaves;
                    self.num_leaves += 1;
                    let pot = self.req.starting_pot_chips + st.street_bet[..self.n].iter().sum::<i32>();
                    let min_rem = (0..self.n)
                        .filter(|&p| (can_act >> p) & 1 != 0)
                        .map(|p| (self.stacks[p] - st.street_bet[p]).max(0))
                        .min()
                        .unwrap_or(0);
                    let spr = min_rem as f32 / (pot.max(1) as f32);
                    let live_n = st.active_mask.count_ones() as usize;
                    let agg_rank = if st.last_aggressor == u8::MAX
                        || ((st.active_mask >> st.last_aggressor) & 1 == 0)
                    {
                        u8::MAX
                    } else {
                        let mut rk = 0u8;
                        for q in 0..(st.last_aggressor as usize) {
                            if (st.active_mask >> q) & 1 != 0 {
                                rk += 1;
                            }
                        }
                        rk
                    };
                    let bp_cont_node = self.bp.and_then(|b| {
                        if self.street == 1 {
                            b.tree.find_turn_continuation(
                                self.flop_entry_idx,
                                live_n,
                                spr,
                                st.checked_through,
                                agg_rank,
                                st.num_raises,
                            )
                        } else {
                            b.tree.find_river_continuation(
                                self.flop_entry_idx,
                                live_n,
                                spr,
                                st.checked_through,
                                agg_rank,
                                st.num_raises,
                            )
                        }
                    });
                    for p in 0..MAX_SEARCH_PLAYERS {
                        if p < self.n && (st.active_mask >> p) & 1 != 0 {
                            self.leaf_regret_offsets.push(self.total_leaf_regrets);
                            self.total_leaf_regrets += self.combo_counts[p] * self.req.k_continuations;
                        } else {
                            self.leaf_regret_offsets.push(0);
                        }
                    }
                    self.nodes.push(SubNode::DepthLeaf {
                        leaf_idx,
                        active_mask: st.active_mask,
                        investments: st.street_bet,
                        bp_cont_node,
                    });
                }
                if is_target && *target_out == u32::MAX {
                    *target_out = id;
                }
                id
            }
        }

        let mut combo_counts = [0usize; MAX_SEARCH_PLAYERS];
        for p in 0..n {
            combo_counts[p] = combos[p].len();
        }
        let root_active_mask = init_state.active_mask;

        let mut builder = Builder {
            req,
            bp,
            flop_entry_idx,
            n,
            street,
            stacks,
            combo_counts,
            nodes: Vec::with_capacity(256),
            actions: Vec::with_capacity(1024),
            children: Vec::with_capacity(1024),
            total_regrets: 0,
            leaf_regret_offsets: Vec::new(),
            total_leaf_regrets: 0,
            num_leaves: 0,
        };

        let obs_for_build = if root_obs_len == 0 {
            &req.actions_so_far[..]
        } else {
            &[][..]
        };
        let mut target_node = u32::MAX;
        let mut target_state: Option<SubState> = None;
        builder.build_rec(init_state, obs_for_build, true, &mut target_node, &mut target_state);
        if target_node == u32::MAX {
            target_node = 0;
        }

        let mut regrets = Vec::with_capacity(builder.total_regrets);
        regrets.resize_with(builder.total_regrets, || AtomicI32::new(0));
        let mut avg_strat = Vec::with_capacity(builder.total_regrets);
        avg_strat.resize_with(builder.total_regrets, || AtomicI64::new(0));
        let mut leaf_regrets = Vec::with_capacity(builder.total_leaf_regrets);
        leaf_regrets.resize_with(builder.total_leaf_regrets, || AtomicI32::new(0));

        let target_ev_len = match builder.nodes[target_node as usize] {
            SubNode::Decision {
                player,
                num_actions,
                ..
            } => combo_counts[player as usize] * (num_actions as usize),
            _ => 0,
        };
        let mut target_ev_sum = Vec::with_capacity(target_ev_len);
        target_ev_sum.resize_with(target_ev_len, || AtomicI64::new(0));
        let mut target_ev_cnt = Vec::with_capacity(target_ev_len);
        target_ev_cnt.resize_with(target_ev_len, || AtomicU64::new(0));

        let mut bubble_factors = [1.0f64; MAX_SEARCH_PLAYERS];
        for p in 0..n {
            bubble_factors[p] = req.bubble_factor(p);
        }

        Subgame {
            num_players: n,
            street,
            starting_pot: req.starting_pot_chips,
            stacks,
            rake_pct: req.rake_pct,
            rake_cap: req.rake_cap_chips,
            k_cont: req.k_continuations,
            bubble_factors,
            combos,
            combo_to_local,
            cdfs,
            nodes: builder.nodes,
            actions: builder.actions,
            children: builder.children,
            target_node,
            target_state,
            root_active_mask,
            root_obs_len,
            regrets,
            avg_strat,
            leaf_regret_offsets: builder.leaf_regret_offsets,
            leaf_regrets,
            target_ev_sum,
            target_ev_cnt,
            iterations: 0,
        }
    }

    #[inline(always)]
    fn regret_matching_slice(arr: &[AtomicI32], off: usize, na: usize, out: &mut [f32; 16]) {
        let mut sum = 0.0f32;
        for a in 0..na {
            let r = arr[off + a].load(Ordering::Relaxed);
            let pos = if r > 0 { r as f32 } else { 0.0 };
            out[a] = pos;
            sum += pos;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for a in 0..na {
                out[a] *= inv;
            }
        } else {
            let u = 1.0 / (na as f32);
            for a in 0..na {
                out[a] = u;
            }
        }
    }

    #[inline(always)]
    fn add_regret(arr: &[AtomicI32], idx: usize, delta: i32) {
        if delta == 0 {
            return;
        }
        let cur = arr[idx].load(Ordering::Relaxed) as i64;
        let next = (cur + delta as i64).clamp(-MAX_SUB_REGRET, MAX_SUB_REGRET) as i32;
        arr[idx].store(next, Ordering::Relaxed);
    }

    /// Sample a collision-free deal: one hand per active player from their input ranges +
    /// remaining board cards to complete 5-card runout.
    fn sample_deal(
        &self,
        fixed_board: &[u8],
        rng: &mut Rng,
    ) -> Option<([usize; MAX_SEARCH_PLAYERS], [[u8; 2]; MAX_SEARCH_PLAYERS], [u8; 5])> {
        let mut base_mask: u64 = 0;
        let mut board5 = [0u8; 5];
        for (i, &c) in fixed_board.iter().enumerate() {
            board5[i] = c;
            base_mask |= 1u64 << c;
        }

        let mut locals = [0usize; MAX_SEARCH_PLAYERS];
        let mut holes = [[0u8; 2]; MAX_SEARCH_PLAYERS];

        // Fast rejection sampling over CDFs (scales cleanly up to 8 active players).
        let mut found = false;
        for _ in 0..128 {
            let mut mask = base_mask;
            let mut ok = true;
            for p in 0..self.num_players {
                let u = rng.next_f32();
                let cdf = &self.cdfs[p];
                let li = cdf
                    .partition_point(|&x| x < u)
                    .min(cdf.len() - 1);
                let (cidx, _) = self.combos[p][li];
                let (c1, c2) = combo_cards(cidx as usize);
                if ((mask >> c1) & 1 != 0) || ((mask >> c2) & 1 != 0) {
                    ok = false;
                    break;
                }
                mask |= (1u64 << c1) | (1u64 << c2);
                locals[p] = li;
                holes[p] = [c1, c2];
            }
            if ok {
                found = true;
                // Sample remaining board cards (turn/river) without collision.
                let mut avail = [0u8; 52];
                let mut na = 0usize;
                for c in 0..52u8 {
                    if (mask >> c) & 1 == 0 {
                        avail[na] = c;
                        na += 1;
                    }
                }
                for bi in fixed_board.len()..5 {
                    let pick = rng.gen_range_usize(na);
                    board5[bi] = avail[pick];
                    na -= 1;
                    avail[pick] = avail[na];
                }
                break;
            }
        }
        if found {
            Some((locals, holes, board5))
        } else {
            None
        }
    }

    /// Roll out the remaining streets (turn/river) from a `DepthLeaf` through the compressed
    /// blueprint using each surviving player's chosen continuation bias `k_vec[p]`, then settle
    /// exact multi-way side pots on the REAL stacks/pot.
    fn rollout_blueprint(
        &self,
        bp: &InferenceBlueprint,
        bp_start_node: u32,
        start_active: u8,
        start_inv: [i32; MAX_SEARCH_PLAYERS],
        k_vec: &[usize; MAX_SEARCH_PLAYERS],
        holes: &[[u8; 2]; MAX_SEARCH_PLAYERS],
        board5: &[u8; 5],
        ranks: &[u32; MAX_SEARCH_PLAYERS],
        rng: &mut Rng,
    ) -> [f64; 8] {
        let mut real_inv = start_inv;
        let mut real_active = start_active;
        let mut real_allin = 0u8;
        for p in 0..self.num_players {
            if real_inv[p] >= self.stacks[p] {
                real_allin |= 1u8 << p;
            }
        }

        // Map blueprint's active postflop rank order (0, 1, 2) -> our live subgame player index.
        let mut live_list = [0usize; MAX_SEARCH_PLAYERS];
        let mut n_live = 0usize;
        for p in 0..self.num_players {
            if (start_active >> p) & 1 != 0 {
                live_list[n_live] = p;
                n_live += 1;
            }
        }

        // Identify the distinct blueprint seat IDs in order of first appearance in blueprint subtree
        // by mapping their postflop order rank among surviving blueprint seats.
        let mut bp_node = bp_start_node;
        let mut cur_street = match bp.tree.nodes[bp_node as usize] {
            NodeKind::Decision { street, .. } => street as usize,
            _ => 3,
        };
        let mut street_bet = [0i32; MAX_SEARCH_PLAYERS];
        let mut high_bet = 0i32;
        let mut bp_seat_to_local = [u8::MAX; 8];
        // Pre-populate mapping from active_mask of matching turn/river entry if possible.
        let mut next_unmapped = 0usize;

        let mut steps = 0usize;
        while steps < 64 {
            steps += 1;
            let can_act = real_active & !real_allin;
            if real_active.count_ones() <= 1 || can_act.count_ones() < 2 {
                break;
            }
            match bp.tree.nodes[bp_node as usize] {
                NodeKind::TerminalFold { .. } | NodeKind::TerminalShowdown { .. } => break,
                NodeKind::Decision {
                    player,
                    street,
                    ..
                } => {
                    let st = street as usize;
                    if st != cur_street {
                        cur_street = st;
                        street_bet = [0; MAX_SEARCH_PLAYERS];
                        high_bet = 0;
                    }
                    // Map blueprint seat -> subgame player in postflop order.
                    let bp_p = player as usize;
                    if bp_seat_to_local[bp_p] == u8::MAX {
                        // Assign based on relative postflop order rank inside blueprint.
                        let idx = next_unmapped.min(n_live - 1);
                        bp_seat_to_local[bp_p] = live_list[idx] as u8;
                        next_unmapped += 1;
                    }
                    let p = bp_seat_to_local[bp_p] as usize;
                    let acts = bp.tree.node_actions(bp_node);
                    let kids = bp.tree.node_children(bp_node);

                    // If mapped player is folded/all-in in real game, take passive continuation edge.
                    if ((real_active >> p) & 1 == 0) || ((real_allin >> p) & 1 != 0) {
                        let passive = acts
                            .iter()
                            .position(|a| matches!(a.kind, ActionKind::Check | ActionKind::Call | ActionKind::Fold))
                            .unwrap_or(0);
                        bp_node = kids[passive];
                        continue;
                    }

                    let blen = (cur_street + 2).min(5);
                    let bucket = bp.abstraction.bucket(cur_street, holes[p], &board5[..blen]) as usize;
                    let mut probs = [0.0f32; 16];
                    let na = bp.biased_strategy(bp_node, bucket, k_vec[p], &mut probs);
                    let ai = rng.sample_probs(&probs[..na]);
                    let act = acts[ai];

                    let rem = (self.stacks[p] - real_inv[p]).max(0);
                    let facing = (high_bet - street_bet[p]).max(0);
                    let pot_now = self.starting_pot + real_inv[..self.num_players].iter().sum::<i32>();

                    match act.kind {
                        ActionKind::Fold => {
                            if facing > 0 {
                                real_active &= !(1u8 << p);
                            }
                        }
                        ActionKind::Check => {}
                        ActionKind::Call => {
                            let add = facing.min(rem);
                            street_bet[p] += add;
                            real_inv[p] += add;
                            if real_inv[p] >= self.stacks[p] {
                                real_allin |= 1u8 << p;
                            }
                        }
                        ActionKind::Bet => {
                            let pct = if act.pot_pct > 0.0 { act.pot_pct as f64 } else { 75.0 };
                            let raw = ((pot_now as f64) * pct / 100.0).round() as i32;
                            let add = if raw as f64 >= rem as f64 * 0.85 { rem } else { raw.max(CHIPS_PER_BB).min(rem) };
                            street_bet[p] += add;
                            real_inv[p] += add;
                            if street_bet[p] > high_bet {
                                high_bet = street_bet[p];
                            }
                            if real_inv[p] >= self.stacks[p] {
                                real_allin |= 1u8 << p;
                            }
                        }
                        ActionKind::Raise => {
                            let pct = if act.pot_pct > 0.0 { act.pot_pct as f64 } else { 60.0 };
                            let base = pot_now + facing;
                            let add_over = ((base as f64) * pct / 100.0).round() as i32;
                            let total_add = facing + add_over.max(CHIPS_PER_BB);
                            let add = if total_add as f64 >= rem as f64 * 0.85 { rem } else { total_add.min(rem) };
                            street_bet[p] += add;
                            real_inv[p] += add;
                            if street_bet[p] > high_bet {
                                high_bet = street_bet[p];
                            }
                            if real_inv[p] >= self.stacks[p] {
                                real_allin |= 1u8 << p;
                            }
                        }
                        ActionKind::AllIn => {
                            street_bet[p] += rem;
                            real_inv[p] += rem;
                            if street_bet[p] > high_bet {
                                high_bet = street_bet[p];
                            }
                            real_allin |= 1u8 << p;
                        }
                    }

                    bp_node = kids[ai];
                }
            }
        }

        let mut inv_f = [0.0f64; 8];
        for p in 0..self.num_players {
            inv_f[p] = real_inv[p] as f64;
        }
        settle_showdown(
            self.num_players,
            &inv_f,
            self.starting_pot as f64,
            real_active,
            ranks,
            self.rake_pct,
            self.rake_cap as f64,
            true,
        )
    }

    /// Strength-calibrated, k-continuation-biased multiway rollout for `DepthLeaf` states with
    /// 4+ surviving players (beyond the 3-way blueprint cap) using the blueprint's trained
    /// hand-strength buckets + exact multiway side-pot settlement.
    fn rollout_multiway_k(
        &self,
        bp: Option<&InferenceBlueprint>,
        start_active: u8,
        start_inv: [i32; MAX_SEARCH_PLAYERS],
        k_vec: &[usize; MAX_SEARCH_PLAYERS],
        holes: &[[u8; 2]; MAX_SEARCH_PLAYERS],
        board5: &[u8; 5],
        ranks: &[u32; MAX_SEARCH_PLAYERS],
        rng: &mut Rng,
    ) -> [f64; 8] {
        let mut real_inv = start_inv;
        let mut real_active = start_active;
        let mut real_allin = 0u8;
        for p in 0..self.num_players {
            if real_inv[p] >= self.stacks[p] {
                real_allin |= 1u8 << p;
            }
        }

        for st in (self.street + 1)..=3 {
            let can_act = real_active & !real_allin;
            if real_active.count_ones() <= 1 || can_act.count_ones() < 2 {
                break;
            }
            let blen = (st + 2).min(5);
            let mut street_bet = [0i32; MAX_SEARCH_PLAYERS];
            let mut high_bet = 0i32;
            let mut num_raises = 0u8;
            let mut acted_mask = 0u8;
            let mut cur_p = (0..self.num_players)
                .find(|&p| ((can_act >> p) & 1) != 0)
                .unwrap_or(0);

            for _ in 0..32 {
                let can_now = real_active & !real_allin;
                if real_active.count_ones() <= 1 || can_now.count_ones() < 2 {
                    break;
                }
                if ((can_now >> cur_p) & 1) == 0 {
                    cur_p = (cur_p + 1) % self.num_players;
                    continue;
                }
                let has_acted = ((acted_mask >> cur_p) & 1) != 0;
                if has_acted && street_bet[cur_p] >= high_bet {
                    break;
                }
                acted_mask |= 1u8 << cur_p;

                let s = if let Some(bpr) = bp {
                    let b = bpr.abstraction.bucket(st, holes[cur_p], &board5[..blen]) as f32;
                    let nb = bpr.abstraction.num_buckets(st).max(1) as f32;
                    (b + 0.5) / nb
                } else {
                    0.5
                };
                let live_cnt = real_active.count_ones().max(2) as f32;
                // Multiway threshold tightening: stronger hand needed vs more opponents.
                let mw_shift = (live_cnt - 2.0) * 0.04;
                let rem = (self.stacks[cur_p] - real_inv[cur_p]).max(0);
                let facing = (high_bet - street_bet[cur_p]).max(0);
                let pot_now = self.starting_pot + real_inv[..self.num_players].iter().sum::<i32>();
                let k = k_vec[cur_p];

                if facing == 0 {
                    // Check vs Bet 50-75% pot
                    let mut p_bet = if s >= (0.82 + mw_shift).min(0.95) {
                        0.72f32
                    } else if s >= (0.62 + mw_shift).min(0.88) {
                        0.22
                    } else if s < 0.25 {
                        0.08
                    } else {
                        0.05
                    };
                    match k {
                        1 => p_bet = (p_bet * 2.2).min(0.95),
                        2 | 3 => p_bet *= 0.35,
                        _ => {}
                    }
                    if rng.next_f32() < p_bet && rem > 0 {
                        let raw = ((pot_now as f64) * 0.66).round() as i32;
                        let add = if raw as f64 >= rem as f64 * 0.85 {
                            rem
                        } else {
                            raw.max(CHIPS_PER_BB).min(rem)
                        };
                        street_bet[cur_p] += add;
                        real_inv[cur_p] += add;
                        if street_bet[cur_p] > high_bet {
                            high_bet = street_bet[cur_p];
                            num_raises += 1;
                        }
                        if real_inv[cur_p] >= self.stacks[cur_p] {
                            real_allin |= 1u8 << cur_p;
                        }
                    }
                } else {
                    // Fold vs Call vs Raise
                    let pot_odds = (facing as f32) / ((pot_now + facing).max(1) as f32);
                    let call_th = (pot_odds * 1.15 + 0.15 + mw_shift).clamp(0.30, 0.85);
                    let raise_th = (0.88 + mw_shift * 0.5).min(0.96);
                    let mut w_fold = if s < call_th { 0.88f32 } else if s < raise_th { 0.18 } else { 0.02 };
                    let mut w_call = if s < call_th { 0.10f32 } else if s < raise_th { 0.78 } else { 0.58 };
                    let mut w_raise = if num_raises < 2 && rem > facing {
                        if s >= raise_th { 0.40f32 } else if s < 0.20 { 0.03 } else { 0.04 }
                    } else {
                        0.0
                    };
                    match k {
                        1 => w_raise *= 3.0,
                        2 => w_call *= 3.0,
                        3 => w_fold *= 3.0,
                        _ => {}
                    }
                    let tot = (w_fold + w_call + w_raise).max(1e-6);
                    let u = rng.next_f32() * tot;
                    if u < w_fold {
                        real_active &= !(1u8 << cur_p);
                    } else if u < w_fold + w_call || num_raises >= 2 || rem <= facing {
                        let add = facing.min(rem);
                        street_bet[cur_p] += add;
                        real_inv[cur_p] += add;
                        if real_inv[cur_p] >= self.stacks[cur_p] {
                            real_allin |= 1u8 << cur_p;
                        }
                    } else {
                        let base = pot_now + facing;
                        let total_add = facing + ((base as f64) * 0.60).round() as i32;
                        let add = if total_add as f64 >= rem as f64 * 0.85 {
                            rem
                        } else {
                            total_add.max(facing + CHIPS_PER_BB).min(rem)
                        };
                        street_bet[cur_p] += add;
                        real_inv[cur_p] += add;
                        if street_bet[cur_p] > high_bet {
                            high_bet = street_bet[cur_p];
                            num_raises += 1;
                        }
                        if real_inv[cur_p] >= self.stacks[cur_p] {
                            real_allin |= 1u8 << cur_p;
                        }
                    }
                }

                // Advance to next active non-all-in player who still needs to act.
                let mut found_next = None;
                for step in 1..=self.num_players {
                    let cand = (cur_p + step) % self.num_players;
                    if ((real_active & !real_allin) >> cand) & 1 == 0 {
                        continue;
                    }
                    let c_acted = ((acted_mask >> cand) & 1) != 0;
                    if !c_acted || street_bet[cand] < high_bet {
                        found_next = Some(cand);
                        break;
                    }
                }
                match found_next {
                    Some(np) => cur_p = np,
                    None => break,
                }
            }
        }

        let mut inv_f = [0.0f64; 8];
        for p in 0..self.num_players {
            inv_f[p] = real_inv[p] as f64;
        }
        settle_showdown(
            self.num_players,
            &inv_f,
            self.starting_pot as f64,
            real_active,
            ranks,
            self.rake_pct,
            self.rake_cap as f64,
            true,
        )
    }

    fn traverse(
        &self,
        bp: Option<&InferenceBlueprint>,
        node_id: u32,
        traverser: usize,
        own_reach: f64,
        iter_weight: i64,
        locals: &[usize; MAX_SEARCH_PLAYERS],
        holes: &[[u8; 2]; MAX_SEARCH_PLAYERS],
        board5: &[u8; 5],
        ranks: &[u32; MAX_SEARCH_PLAYERS],
        rng: &mut Rng,
    ) -> f64 {
        match self.nodes[node_id as usize] {
            SubNode::TerminalFold { winner, investments } => {
                let mut pot = self.starting_pot as f64;
                for p in 0..self.num_players {
                    pot += investments[p] as f64;
                }
                let rake = if self.rake_pct > 0.0 {
                    (pot * self.rake_pct).min(self.rake_cap as f64)
                } else {
                    0.0
                };
                let inv = investments[traverser] as f64;
                let net = if winner as usize == traverser {
                    pot - rake - inv
                } else {
                    -inv
                };
                apply_bubble_factor(net, self.bubble_factors[traverser])
            }
            SubNode::TerminalShowdown {
                active_mask,
                investments,
            } => {
                let mut inv_f = [0.0f64; 8];
                for p in 0..self.num_players {
                    inv_f[p] = investments[p] as f64;
                }
                let net = settle_showdown(
                    self.num_players,
                    &inv_f,
                    self.starting_pot as f64,
                    active_mask,
                    ranks,
                    self.rake_pct,
                    self.rake_cap as f64,
                    true,
                );
                apply_bubble_factor(net[traverser], self.bubble_factors[traverser])
            }
            SubNode::DepthLeaf {
                leaf_idx,
                active_mask,
                investments,
                bp_cont_node,
            } => {
                // Simultaneous Pluribus k-continuation selection at the depth limit:
                // Uses trained blueprint rollout for 2-3 surviving players (when `bp_cont_node` is
                // available), or strength-calibrated k-biased rollout for 4+ surviving players.
                let mut k_vec = [0usize; MAX_SEARCH_PLAYERS];
                let mut probs = [0.0f32; 16];
                for q in 0..self.num_players {
                    if q != traverser && (active_mask >> q) & 1 != 0 && self.k_cont > 1 {
                        let off = self.leaf_regret_offsets[leaf_idx as usize * MAX_SEARCH_PLAYERS + q]
                            + locals[q] * self.k_cont;
                        Self::regret_matching_slice(&self.leaf_regrets, off, self.k_cont, &mut probs);
                        k_vec[q] = rng.sample_probs(&probs[..self.k_cont]);
                    }
                }

                let do_rollout = |kv: &[usize; MAX_SEARCH_PLAYERS], r: &mut Rng| -> [f64; 8] {
                    if let (Some(bp_ref), Some(bp_node)) = (bp, bp_cont_node) {
                        self.rollout_blueprint(
                            bp_ref,
                            bp_node,
                            active_mask,
                            investments,
                            kv,
                            holes,
                            board5,
                            ranks,
                            r,
                        )
                    } else {
                        self.rollout_multiway_k(
                            bp,
                            active_mask,
                            investments,
                            kv,
                            holes,
                            board5,
                            ranks,
                            r,
                        )
                    }
                };

                let bf = self.bubble_factors[traverser];
                if (active_mask >> traverser) & 1 == 0 || self.k_cont <= 1 {
                    return apply_bubble_factor(do_rollout(&k_vec, rng)[traverser], bf);
                }

                let t_off = self.leaf_regret_offsets[leaf_idx as usize * MAX_SEARCH_PLAYERS + traverser]
                    + locals[traverser] * self.k_cont;
                let mut t_strat = [0.0f32; 16];
                Self::regret_matching_slice(&self.leaf_regrets, t_off, self.k_cont, &mut t_strat);

                let crn_seed = rng.next_u64();
                let mut k_vals = [0.0f64; 4];
                let mut ev = 0.0f64;
                for k in 0..self.k_cont {
                    k_vec[traverser] = k;
                    let mut roll_rng = Rng::seed_from_u64(crn_seed);
                    let net = do_rollout(&k_vec, &mut roll_rng);
                    k_vals[k] = apply_bubble_factor(net[traverser], bf);
                    ev += (t_strat[k] as f64) * k_vals[k];
                }
                for k in 0..self.k_cont {
                    let diff = (k_vals[k] - ev).round() as i32;
                    Self::add_regret(&self.leaf_regrets, t_off + k, diff);
                }
                ev
            }
            SubNode::Decision {
                player,
                num_actions,
                edges_offset,
                regret_offset,
                avg_offset,
                ..
            } => {
                let p = player as usize;
                let na = num_actions as usize;
                let li = locals[p];
                let off = regret_offset + li * na;
                let kids = &self.children[edges_offset as usize..edges_offset as usize + na];

                let mut strat = [0.0f32; 16];
                Self::regret_matching_slice(&self.regrets, off, na, &mut strat);

                if p != traverser {
                    let a = rng.sample_probs(&strat[..na]);
                    return self.traverse(
                        bp,
                        kids[a],
                        traverser,
                        own_reach,
                        iter_weight,
                        locals,
                        holes,
                        board5,
                        ranks,
                        rng,
                    );
                }

                // Traverser node: accumulate reach-weighted Linear-CFR average strategy + explore all actions.
                if iter_weight > 0 && own_reach > 1e-9 {
                    let aoff = avg_offset + li * na;
                    for a in 0..na {
                        let inc = (own_reach * (strat[a] as f64) * (iter_weight as f64)).round() as i64;
                        if inc > 0 {
                            self.avg_strat[aoff + a].fetch_add(inc, Ordering::Relaxed);
                        }
                    }
                }

                let mut vals = [0.0f64; 16];
                let mut ev = 0.0f64;
                for a in 0..na {
                    let v = self.traverse(
                        bp,
                        kids[a],
                        traverser,
                        own_reach * (strat[a] as f64),
                        iter_weight,
                        locals,
                        holes,
                        board5,
                        ranks,
                        rng,
                    );
                    vals[a] = v;
                    ev += (strat[a] as f64) * v;
                }
                for a in 0..na {
                    let diff = (vals[a] - ev).round() as i32;
                    Self::add_regret(&self.regrets, off + a, diff);
                }

                if node_id == self.target_node && iter_weight > 0 {
                    let eoff = li * na;
                    let ev_w = ((iter_weight / 10).max(1)) as u64;
                    let ev_wf = ev_w as f64;
                    for a in 0..na {
                        let scaled = (vals[a] * EV_FIXED_SCALE * ev_wf).round() as i64;
                        self.target_ev_sum[eoff + a].fetch_add(scaled, Ordering::Relaxed);
                        self.target_ev_cnt[eoff + a].fetch_add(ev_w, Ordering::Relaxed);
                    }
                }
                ev
            }
        }
    }

    fn avg_probs(&self, node_id: u32, local_idx: usize) -> Vec<f64> {
        let SubNode::Decision {
            num_actions,
            regret_offset,
            avg_offset,
            ..
        } = self.nodes[node_id as usize]
        else {
            return Vec::new();
        };
        let na = num_actions as usize;
        let aoff = avg_offset + local_idx * na;
        let mut sums = vec![0.0f64; na];
        let mut tot = 0.0f64;
        for a in 0..na {
            let v = self.avg_strat[aoff + a].load(Ordering::Relaxed).max(0) as f64;
            sums[a] = v;
            tot += v;
        }
        if tot > 0.0 {
            for v in &mut sums {
                *v /= tot;
            }
            sums
        } else {
            let mut rm = [0.0f32; 16];
            Self::regret_matching_slice(&self.regrets, regret_offset + local_idx * na, na, &mut rm);
            rm[..na].iter().map(|&x| x as f64).collect()
        }
    }
    fn compute_narrowed_reaches(&self, obs: &[ObservedAction], same_street: bool) -> (bool, Vec<Vec<f64>>) {
        let mut reaches: Vec<Vec<f64>> = self
            .combos
            .iter()
            .map(|c| c.iter().map(|&(_, w)| w as f64).collect())
            .collect();

        let eff_obs = if obs.len() >= self.root_obs_len {
            &obs[self.root_obs_len..]
        } else {
            &[]
        };
        let mut nid = 0u32;
        for o in eff_obs {
            let SubNode::Decision {
                player,
                num_actions,
                edges_offset,
                ..
            } = self.nodes[nid as usize]
            else {
                break;
            };
            let p = player as usize;
            let na = num_actions as usize;
            let acts = &self.actions[edges_offset as usize..edges_offset as usize + na];
            let kids = &self.children[edges_offset as usize..edges_offset as usize + na];
            let matched = match o.kind {
                ActionKind::Fold => acts.iter().position(|a| a.kind == ActionKind::Fold),
                ActionKind::Check => acts.iter().position(|a| a.kind == ActionKind::Check),
                ActionKind::Call => acts
                    .iter()
                    .position(|a| a.kind == ActionKind::Call || a.kind == ActionKind::AllIn),
                ActionKind::AllIn => acts.iter().position(|a| a.kind == ActionKind::AllIn),
                ActionKind::Bet | ActionKind::Raise => acts
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| {
                        matches!(a.kind, ActionKind::Bet | ActionKind::Raise | ActionKind::AllIn)
                    })
                    .min_by_key(|(_, a)| (a.amount - o.to_chips).abs())
                    .map(|(i, _)| i),
            };
            let Some(ai) = matched else {
                break;
            };
            let before_sum: f64 = reaches[p].iter().sum();
            let mut next_r = vec![0.0f64; reaches[p].len()];
            let mut after_sum = 0.0f64;
            for li in 0..reaches[p].len() {
                let probs = self.avg_probs(nid, li);
                let v = reaches[p][li] * probs[ai];
                next_r[li] = v;
                after_sum += v;
            }
            if same_street {
                let min_mix = if self.street >= 3 { 0.015 } else { 0.02 };
                exact_same_street_update(&mut reaches[p], &next_r, before_sum, after_sum, min_mix);
            } else {
                soft_carry_update(&mut reaches[p], &next_r, before_sum, after_sum);
            }
            nid = kids[ai];
        }
        let street_ended = !matches!(self.nodes[nid as usize], SubNode::Decision { .. });
        (street_ended, reaches)
    }

    /// Extract narrowed combo-weight ranges `(combo_idx, weight)` entering `obs` for Stage-2
    /// observed-node rooted multiway search (exact same-street Stage-1 Bayes for opponents with
    /// zero phantom-air dilution, while retaining ALL combos for the acting target player with a
    /// tiny floor so trapped monsters or off-line hero holdings are never dropped).
    fn compute_target_ranges(
        &self,
        obs: &[ObservedAction],
        target_player: usize,
        hero_player: Option<usize>,
        hero_combo: Option<u16>,
    ) -> Vec<Vec<(u16, f32)>> {
        let (_, reaches) = self.compute_narrowed_reaches(obs, true);
        let mut out = Vec::with_capacity(self.num_players);
        for p in 0..self.num_players {
            let max_r = reaches[p].iter().copied().fold(0.0f64, f64::max);
            let scale = if max_r > 0.0 { 1.0 / max_r } else { 1.0 };
            let mut list = Vec::with_capacity(self.combos[p].len());
            let is_actor = p == target_player;
            for (li, &(cidx, _)) in self.combos[p].iter().enumerate() {
                let mut w = (reaches[p][li] * scale) as f32;
                if is_actor && w < 0.005 {
                    // Never drop any prior combo of the acting seat (preserves trapped combos
                    // without distorting opponent ranges).
                    w = 0.005;
                }
                if hero_player == Some(p) && hero_combo == Some(cidx) && w < 0.02 {
                    w = 0.02;
                }
                if w > 1e-5 {
                    list.push((cidx, w));
                }
            }
            if list.is_empty() {
                list = self.combos[p].clone();
            }
            out.push(list);
        }
        out
    }

    /// Walk `obs` from root using the solved average strategies to compute each player's narrowed
    /// combo reach vector at the end of `obs` (for street-to-street range carry-over).
    fn compute_carry_ranges(&self, obs: &[ObservedAction]) -> (bool, Vec<Vec<(String, f32)>>) {
        let (street_ended, reaches) = self.compute_narrowed_reaches(obs, false);
        let mut out = Vec::with_capacity(self.num_players);
        for p in 0..self.num_players {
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

    /// Check whether every action in `obs` matches an existing edge in this solved tree without
    /// needing off-tree bet injection. Returns the matched node ID on a clean match, else `None`.
    fn try_match_path(&self, obs: &[ObservedAction]) -> Option<u32> {
        let mut nid = 0u32;
        for o in obs {
            let SubNode::Decision {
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
                    if (best_act.amount - o.to_chips).abs() as f64 > 0.12 * o.to_chips.max(1) as f64
                    {
                        return None;
                    }
                    bi
                }
            };
            nid = kids[ai];
        }
        Some(nid)
    }

    fn reset_target_node(&mut self, new_target: u32) {
        self.target_node = new_target;
        let target_ev_len = match self.nodes[new_target as usize] {
            SubNode::Decision {
                player,
                num_actions,
                ..
            } => self.combos[player as usize].len() * (num_actions as usize),
            _ => 0,
        };
        self.target_ev_sum = Vec::with_capacity(target_ev_len);
        self.target_ev_sum
            .resize_with(target_ev_len, || AtomicI64::new(0));
        self.target_ev_cnt = Vec::with_capacity(target_ev_len);
        self.target_ev_cnt
            .resize_with(target_ev_len, || AtomicU64::new(0));
    }

    fn run_mccfr_rounds(
        &mut self,
        req: &SearchRequest,
        bp: Option<&InferenceBlueprint>,
        budget_secs: f64,
        max_iters: u64,
        warm_continue: bool,
    ) {
        let t0 = Instant::now();
        let nt = req.num_threads.max(1);
        let total_iters = AtomicU64::new(0);
        let base_iters = self.iterations;
        let warmup_secs = if warm_continue { 0.0 } else { budget_secs * 0.15 };
        let warmup_iters = if warm_continue { 0 } else { max_iters / 6 };
        let num_rounds: u64 = if warm_continue {
            2
        } else if budget_secs >= 0.8 || max_iters >= 10_000 {
            10
        } else {
            4
        };

        for round in 1..=num_rounds {
            if is_search_cancelled() {
                break;
            }
            let round_end_secs = budget_secs * (round as f64 / num_rounds as f64);
            let round_end_iters = if max_iters > 0 {
                (max_iters * round + num_rounds - 1) / num_rounds
            } else {
                0
            };
            let rseed = req.seed
                ^ (base_iters.wrapping_mul(0x517cc1b727220a95))
                ^ (round.wrapping_mul(0xbf58476d1ce4e5b9));

            std::thread::scope(|s| {
                for tid in 0..nt {
                    let sub_ref = &*self;
                    let board_ref = &req.board;
                    let iters_ref = &total_iters;
                    let seed = rseed ^ ((tid as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
                    s.spawn(move || {
                        let mut rng = Rng::seed_from_u64(seed);
                        let mut local_it = 0u64;
                        loop {
                            if (local_it & 63) == 0 {
                                if is_search_cancelled() {
                                    break;
                                }
                                if max_iters > 0
                                    && iters_ref.load(Ordering::Relaxed) >= round_end_iters
                                {
                                    break;
                                }
                                if max_iters == 0 && t0.elapsed().as_secs_f64() >= round_end_secs {
                                    break;
                                }
                            }
                            let Some((locals, holes, board5)) =
                                sub_ref.sample_deal(board_ref, &mut rng)
                            else {
                                break;
                            };
                            let mut ranks = [0u32; MAX_SEARCH_PLAYERS];
                            for p in 0..sub_ref.num_players {
                                let h = holes[p];
                                ranks[p] = evaluate7([
                                    h[0], h[1], board5[0], board5[1], board5[2], board5[3],
                                    board5[4],
                                ]);
                            }
                            let elapsed = t0.elapsed().as_secs_f64();
                            let cur_local = iters_ref.fetch_add(1, Ordering::Relaxed) + 1;
                            let past_warmup = if max_iters > 0 {
                                cur_local > warmup_iters
                            } else {
                                elapsed >= warmup_secs
                            };
                            let cur_total = base_iters + cur_local;
                            let w = if past_warmup {
                                if sub_ref.street >= 3 {
                                    100i64
                                } else {
                                    ((cur_total / 100).max(1) as i64).min(100_000)
                                }
                            } else {
                                0i64
                            };

                            for traverser in 0..sub_ref.num_players {
                                if (sub_ref.root_active_mask >> traverser) & 1 == 0 {
                                    continue;
                                }
                                sub_ref.traverse(
                                    bp,
                                    0,
                                    traverser,
                                    1.0,
                                    w,
                                    &locals,
                                    &holes,
                                    &board5,
                                    &ranks,
                                    &mut rng,
                                );
                            }
                            local_it += 1;
                        }
                    });
                }
            });

            if !warm_continue && round < num_rounds {
                // DCFR regret discounting (alpha=1.5, beta=0.5): fast negative-regret decay escapes
                // early exploration traps. On fast showdown Rivers (street>=3, ~20M deals), apply
                // quadratic avg decay `(t/(t+1))^2`; on slower DepthLeaf Flop/Turn rollouts, retain
                // Linear-CFR weighted averages to avoid discarding precious Monte Carlo samples.
                let t = round as f64;
                let ta = t.powf(1.5);
                let pos_d = ta / (ta + 1.0);
                let tb = t.sqrt();
                let neg_d = tb / (tb + 1.0);
                let lin = t / (t + 1.0);
                let avg_d = lin * lin;
                for arr in [&self.regrets, &self.leaf_regrets] {
                    for cell in arr {
                        let v = cell.load(Ordering::Relaxed);
                        if v > 0 {
                            cell.store(((v as f64) * pos_d).round() as i32, Ordering::Relaxed);
                        } else if v < 0 {
                            cell.store(((v as f64) * neg_d).round() as i32, Ordering::Relaxed);
                        }
                    }
                }
                if self.street >= 3 {
                    for cell in &self.avg_strat {
                        let v = cell.load(Ordering::Relaxed);
                        if v != 0 {
                            cell.store(((v as f64) * avg_d).round() as i64, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
        self.iterations += total_iters.load(Ordering::Relaxed);
    }

    fn extract_result(&self, req: &SearchRequest, elapsed_ms: f64, cache_hit: bool) -> SearchResult {
        let num_leaves = self
            .nodes
            .iter()
            .filter(|n| matches!(n, SubNode::DepthLeaf { .. }))
            .count();

        let mut target_player = None;
        let mut actions = Vec::new();
        let mut range_freqs = Vec::new();
        let mut hero_freqs = None;
        let mut hero_evs_bb = None;
        let mut combos_out = Vec::new();

        if let SubNode::Decision {
            player,
            num_actions,
            edges_offset,
            ..
        } = self.nodes[self.target_node as usize]
        {
            let p = player as usize;
            let na = num_actions as usize;
            target_player = Some(p);
            actions = self.actions[edges_offset as usize..edges_offset as usize + na].to_vec();
            range_freqs = vec![0.0f64; na];
            let mut tot_w = 0.0f64;

            for (li, &(cidx, w)) in self.combos[p].iter().enumerate() {
                let probs = self.avg_probs(self.target_node, li);
                let mut evs = vec![0.0f64; na];
                let eoff = li * na;
                for a in 0..na {
                    let cnt = self.target_ev_cnt[eoff + a].load(Ordering::Relaxed);
                    if cnt > 0 {
                        let sum = self.target_ev_sum[eoff + a].load(Ordering::Relaxed) as f64;
                        evs[a] = (sum / EV_FIXED_SCALE) / (cnt as f64) / (CHIPS_PER_BB as f64);
                    }
                    range_freqs[a] += (w as f64) * probs[a];
                }
                tot_w += w as f64;

                let (c1, c2) = combo_cards(cidx as usize);
                if req.hero_combo == Some(cidx)
                    && req.hero_player.map_or(true, |hp| hp == p)
                {
                    hero_freqs = Some(probs.clone());
                    hero_evs_bb = Some(evs.clone());
                }
                combos_out.push((format_combo(c1, c2), w, probs, evs));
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
            num_leaves,
            target_player,
            street_ended,
            exploit_pct: None,
            cache_hit,
            actions,
            range_freqs,
            hero_freqs,
            hero_evs_bb,
            combos: combos_out,
            carry_ranges,
        }
    }

    fn extract_carry_only(&self, obs: &[ObservedAction], elapsed_ms: f64) -> SearchResult {
        let (street_ended, carry_ranges) = self.compute_carry_ranges(obs);
        SearchResult {
            iterations: self.iterations,
            elapsed_ms,
            num_nodes: self.nodes.len(),
            num_leaves: 0,
            target_player: None,
            street_ended,
            exploit_pct: None,
            cache_hit: true,
            actions: Vec::new(),
            range_freqs: Vec::new(),
            hero_freqs: None,
            hero_evs_bb: None,
            combos: Vec::new(),
            carry_ranges,
        }
    }
}

pub struct SearchResult {
    pub iterations: u64,
    pub elapsed_ms: f64,
    pub num_nodes: usize,
    pub num_leaves: usize,
    pub target_player: Option<usize>,
    pub street_ended: bool,
    pub exploit_pct: Option<f64>,
    pub cache_hit: bool,
    pub actions: Vec<Action>,
    pub range_freqs: Vec<f64>,
    pub hero_freqs: Option<Vec<f64>>,
    pub hero_evs_bb: Option<Vec<f64>>,
    /// All active combos at target node: `(combo_text, weight, probs, evs_bb)`.
    pub combos: Vec<(String, f32, Vec<f64>, Vec<f64>)>,
    /// Narrowed combo weights per player after walking `actions_so_far` (for next-street carry).
    pub carry_ranges: Vec<Vec<(String, f32)>>,
}

impl SearchResult {
    pub fn cancelled(elapsed_ms: f64) -> Self {
        Self {
            iterations: 0,
            elapsed_ms,
            num_nodes: 0,
            num_leaves: 0,
            target_player: None,
            street_ended: false,
            exploit_pct: None,
            cache_hit: false,
            actions: Vec::new(),
            range_freqs: Vec::new(),
            hero_freqs: None,
            hero_evs_bb: None,
            combos: Vec::new(),
            carry_ranges: Vec::new(),
        }
    }

    pub fn to_json(&self) -> Json {
        let mut m = BTreeMap::new();
        m.insert("iterations".into(), Json::Num(self.iterations as f64));
        m.insert("elapsed_ms".into(), Json::Num((self.elapsed_ms * 10.0).round() / 10.0));
        m.insert("nodes".into(), Json::Num(self.num_nodes as f64));
        m.insert("leaves".into(), Json::Num(self.num_leaves as f64));
        m.insert("street_ended".into(), Json::Bool(self.street_ended));
        m.insert("cache_hit".into(), Json::Bool(self.cache_hit));
        if let Some(ep) = self.exploit_pct {
            m.insert("exploit_pct".into(), Json::Num((ep * 1000.0).round() / 1000.0));
        }
        if let Some(p) = self.target_player {
            m.insert("player".into(), Json::Num(p as f64));
        }
        m.insert(
            "actions".into(),
            Json::Arr(
                self.actions
                    .iter()
                    .enumerate()
                    .map(|(i, a)| {
                        let mut am = BTreeMap::new();
                        am.insert("kind".into(), Json::Str(a.kind.as_str().into()));
                        am.insert("label".into(), Json::Str(a.label()));
                        am.insert(
                            "to_bb".into(),
                            Json::Num((a.amount as f64 / CHIPS_PER_BB as f64 * 100.0).round() / 100.0),
                        );
                        am.insert(
                            "freq".into(),
                            Json::Num((self.range_freqs.get(i).copied().unwrap_or(0.0) * 1e4).round() / 1e4),
                        );
                        Json::Obj(am)
                    })
                    .collect(),
            ),
        );
        if let Some(ref hf) = self.hero_freqs {
            m.insert(
                "hero_freqs".into(),
                Json::Arr(hf.iter().map(|&x| Json::Num((x * 1e4).round() / 1e4)).collect()),
            );
        }
        if let Some(ref he) = self.hero_evs_bb {
            m.insert(
                "hero_evs_bb".into(),
                Json::Arr(he.iter().map(|&x| Json::Num((x * 1e3).round() / 1e3)).collect()),
            );
        }
        m.insert(
            "hands".into(),
            Json::Arr(
                self.combos
                    .iter()
                    .map(|(c, w, probs, evs)| {
                        let mut hm = BTreeMap::new();
                        hm.insert("combo".into(), Json::Str(c.clone()));
                        hm.insert("weight".into(), Json::Num((*w as f64 * 1e4).round() / 1e4));
                        hm.insert(
                            "strategy".into(),
                            Json::Arr(probs.iter().map(|&x| Json::Num((x * 1e4).round() / 1e4)).collect()),
                        );
                        hm.insert(
                            "evs_bb".into(),
                            Json::Arr(evs.iter().map(|&x| Json::Num((x * 1e3).round() / 1e3)).collect()),
                        );
                        Json::Obj(hm)
                    })
                    .collect(),
            ),
        );
        m.insert(
            "carry_ranges".into(),
            Json::Arr(
                self.carry_ranges
                    .iter()
                    .map(|plist| {
                        Json::Arr(
                            plist
                                .iter()
                                .map(|(c, w)| {
                                    Json::Arr(vec![
                                        Json::Str(c.clone()),
                                        Json::Num((*w as f64 * 1e4).round() / 1e4),
                                    ])
                                })
                                .collect(),
                        )
                    })
                    .collect(),
            ),
        );
        Json::Obj(m)
    }
}

#[derive(Clone, PartialEq)]
struct SearchRootKey {
    board: Vec<u8>,
    starting_pot_chips: i32,
    stacks_chips: Vec<i32>,
    ranges: Vec<Vec<(u16, f32)>>,
    preflop_key: Option<String>,
    menu: StreetMenu,
    rake_pct_bits: u64,
    rake_cap_chips: i32,
    bubble_factors_bits: Vec<u64>,
    allin_frac_bits: u64,
    k_continuations: usize,
    allow_oop_donk: bool,
    target_exploit_bits: u64,
    safe_resolve: bool,
}

impl SearchRootKey {
    fn from_req(req: &SearchRequest) -> Self {
        Self {
            board: req.board.clone(),
            starting_pot_chips: req.starting_pot_chips,
            stacks_chips: req.stacks_chips.clone(),
            ranges: req.ranges.clone(),
            preflop_key: req.preflop_key.clone(),
            menu: req.menu.clone(),
            rake_pct_bits: req.rake_pct.to_bits(),
            rake_cap_chips: req.rake_cap_chips,
            bubble_factors_bits: (0..req.stacks_chips.len())
                .map(|p| req.bubble_factor(p).to_bits())
                .collect(),
            allin_frac_bits: req.allin_frac.to_bits(),
            k_continuations: req.k_continuations,
            allow_oop_donk: req.allow_oop_donk,
            target_exploit_bits: req.target_exploit_pct.unwrap_or(-1.0).to_bits(),
            safe_resolve: req.safe_resolve,
        }
    }
    fn matches_parent(&self, child: &Self) -> bool {
        self.board == child.board
            && self.starting_pot_chips == child.starting_pot_chips
            && self.stacks_chips == child.stacks_chips
            && self.ranges == child.ranges
            && self.preflop_key == child.preflop_key
            && self.menu.bet_pcts == child.menu.bet_pcts
            && self.menu.raise_pcts == child.menu.raise_pcts
            && self.menu.bet_allin == child.menu.bet_allin
            && self.menu.max_raises <= child.menu.max_raises
            && self.rake_pct_bits == child.rake_pct_bits
            && self.rake_cap_chips == child.rake_cap_chips
            && self.bubble_factors_bits == child.bubble_factors_bits
            && self.allin_frac_bits == child.allin_frac_bits
            && self.k_continuations == child.k_continuations
            && self.allow_oop_donk == child.allow_oop_donk
            && self.target_exploit_bits == child.target_exploit_bits
            && self.safe_resolve == child.safe_resolve
    }
}

enum CachedTree {
    Exact(crate::exact_hu::ExactHuGame),
    FlopDl(crate::flop_dl::FlopDlGame),
    Mccfr(Subgame),
}

struct CachedEntry {
    key: SearchRootKey,
    time_budget_ms: u64,
    max_iterations: u64,
    converged: bool,
    tree: CachedTree,
}

struct SafeExactEntry {
    key: SearchRootKey,
    root_obs: Vec<ObservedAction>,
    max_iterations: u64,
    game: crate::exact_hu::ExactHuGame,
}

struct SafeFlopEntry {
    key: SearchRootKey,
    root_obs: Vec<ObservedAction>,
    max_iterations: u64,
    game: crate::flop_dl::FlopDlGame,
}

/// Relative opponent edge reach below which an on-tree HU Turn/River branch is treated as
/// degenerate zero-reach (`<0.5%`) and re-solved via Reach-Safe / Maxmargin. Healthy on-tree
/// branches (`>=0.5%`) keep `G_base`'s converged joint multi-sizing equilibrium, while 100%
/// of off-tree opponent actions always invoke Reach-Safe / Maxmargin re-solving.
// Off-tree opponent actions ALWAYS trigger Reach-Safe / Maxmargin (`!on_menu`).
// For on-tree actions in deterministic exact_hu DCFR, only genuinely dead / zero-reach
// branches (`< 0.1%` reach) need single-branch gadget re-solving; branches with `>= 0.1%`
// reach already converge cleanly inside the full street-root Nash tree.
const LOW_REACH_SAFE_THRESH: f64 = 0.001;

/// Small LRU cache of solved street trees held by `solver_v2 serve` so consecutive actions on
/// the same street and next-street carry-range queries reuse the already-solved tree in <20ms,
/// plus dedicated Reach-Safe / Maxmargin subgame caches for off-tree & low-reach lines.
pub struct SearchCache {
    entries: Vec<CachedEntry>,
    safe_entries: Vec<SafeExactEntry>,
    safe_flop_entries: Vec<SafeFlopEntry>,
    capacity: usize,
}

impl SearchCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity.max(1)),
            safe_entries: Vec::with_capacity(4),
            safe_flop_entries: Vec::with_capacity(4),
            capacity: capacity.max(1),
        }
    }

    fn insert(&mut self, entry: CachedEntry) {
        if let Some(pos) = self.entries.iter().position(|e| e.key == entry.key) {
            self.entries.remove(pos);
        }
        if self.entries.len() >= self.capacity {
            self.entries.remove(0);
        }
        self.entries.push(entry);
    }

    fn insert_safe(&mut self, entry: SafeExactEntry) {
        if let Some(pos) = self
            .safe_entries
            .iter()
            .position(|e| e.key == entry.key && e.root_obs == entry.root_obs)
        {
            self.safe_entries.remove(pos);
        }
        if self.safe_entries.len() >= 4 {
            self.safe_entries.remove(0);
        }
        self.safe_entries.push(entry);
    }

    fn insert_safe_flop(&mut self, entry: SafeFlopEntry) {
        if let Some(pos) = self
            .safe_flop_entries
            .iter()
            .position(|e| e.key == entry.key && e.root_obs == entry.root_obs)
        {
            self.safe_flop_entries.remove(pos);
        }
        if self.safe_flop_entries.len() >= 4 {
            self.safe_flop_entries.remove(0);
        }
        self.safe_flop_entries.push(entry);
    }
}

/// Execute parallel real-time depth-limited k-continuation subgame search with solved-tree reuse
/// and Reach-Safe / Maxmargin subgame re-solving on HU Turn & River off-tree / low-reach lines.
pub fn run_search_cached(
    req: &SearchRequest,
    bp: Option<&InferenceBlueprint>,
    cache: &mut SearchCache,
) -> SearchResult {
    run_search_cached_with_net(req, bp, None, cache)
}

/// Execute real-time search with optional `TurnValueNet` for sub-5s depth-limited HU Flop search.
pub fn run_search_cached_with_net(
    req: &SearchRequest,
    bp: Option<&InferenceBlueprint>,
    turn_net: Option<&crate::turn_net::TurnValueNet>,
    cache: &mut SearchCache,
) -> SearchResult {
    init_tables();
    let t0 = Instant::now();
    let key = SearchRootKey::from_req(req);
    let is_hu_tr = req.stacks_chips.len() == 2 && (req.board.len() == 4 || req.board.len() == 5);
    let is_hu_flop = req.stacks_chips.len() == 2 && req.board.len() == 3;

    // 0. Check Reach-Safe subgame caches first for HU Turn/River & HU Flop off-tree / rare lines.
    if is_hu_tr && req.safe_resolve && !req.actions_so_far.is_empty() {
        let mut safe_hit: Option<(usize, u32)> = None;
        for (idx, se) in cache.safe_entries.iter().enumerate().rev() {
            if se.key != key || se.max_iterations != req.max_iterations {
                continue;
            }
            if req.actions_so_far.len() >= se.root_obs.len()
                && req.actions_so_far[..se.root_obs.len()] == se.root_obs[..]
            {
                let tail = &req.actions_so_far[se.root_obs.len()..];
                if let Some(nid) = se.game.try_match_path(tail) {
                    safe_hit = Some((idx, nid));
                    break;
                }
            }
        }
        if let Some((idx, matched_nid)) = safe_hit {
            let mut se = cache.safe_entries.remove(idx);
            let mut r = se
                .game
                .extract_result(req, matched_nid, t0.elapsed().as_secs_f64() * 1000.0, true, None);
            r.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            cache.safe_entries.push(se);
            return r;
        }
    }
    if is_hu_flop && turn_net.is_some() && req.safe_resolve && !req.actions_so_far.is_empty() {
        let mut safe_hit: Option<(usize, u32)> = None;
        for (idx, se) in cache.safe_flop_entries.iter().enumerate().rev() {
            if !se.key.matches_parent(&key) || se.max_iterations != req.max_iterations {
                continue;
            }
            if req.actions_so_far.len() >= se.root_obs.len()
                && req.actions_so_far[..se.root_obs.len()] == se.root_obs[..]
            {
                let tail = &req.actions_so_far[se.root_obs.len()..];
                if let Some(nid) = se.game.try_match_path(tail) {
                    safe_hit = Some((idx, nid));
                    break;
                }
            }
        }
        if let Some((idx, matched_nid)) = safe_hit {
            let net = turn_net.unwrap();
            let mut se = cache.safe_flop_entries.remove(idx);
            let mut r = se.game.extract_result(
                req,
                net,
                matched_nid,
                t0.elapsed().as_secs_f64() * 1000.0,
                true,
                None,
            );
            r.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            cache.safe_flop_entries.push(se);
            return r;
        }
    }

    // 0b. Fast carry-only extraction for completed prior streets: reuse any already-solved tree
    //     matching `key` (snapping off-tree actions to nearest solved edge in <2 ms instead of
    //     burning 2.7-5.0s re-solving a finished street just for next-street ranges).
    if req.carry_only {
        if is_hu_tr && !req.actions_so_far.is_empty() {
            for (idx, se) in cache.safe_entries.iter().enumerate().rev() {
                if !se.key.matches_parent(&key) || se.max_iterations != req.max_iterations {
                    continue;
                }
                if req.actions_so_far.len() >= se.root_obs.len()
                    && req.actions_so_far[..se.root_obs.len()] == se.root_obs[..]
                {
                    let se = cache.safe_entries.remove(idx);
                    let r = se.game.extract_carry_only(
                        &req.actions_so_far,
                        t0.elapsed().as_secs_f64() * 1000.0,
                    );
                    cache.safe_entries.push(se);
                    return r;
                }
            }
        }
        if is_hu_flop && !req.actions_so_far.is_empty() {
            for (idx, se) in cache.safe_flop_entries.iter().enumerate().rev() {
                if !se.key.matches_parent(&key) || se.max_iterations != req.max_iterations {
                    continue;
                }
                if req.actions_so_far.len() >= se.root_obs.len()
                    && req.actions_so_far[..se.root_obs.len()] == se.root_obs[..]
                {
                    let se = cache.safe_flop_entries.remove(idx);
                    let r = se.game.extract_carry_only(
                        &req.actions_so_far,
                        t0.elapsed().as_secs_f64() * 1000.0,
                    );
                    cache.safe_flop_entries.push(se);
                    return r;
                }
            }
        }
        if let Some(idx) = cache
            .entries
            .iter()
            .enumerate()
            .rev()
            .find(|(_, e)| e.key.matches_parent(&key) && e.max_iterations == req.max_iterations)
            .map(|(i, _)| i)
        {
            let entry = cache.entries.remove(idx);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let r = match &entry.tree {
                CachedTree::Exact(g) => g.extract_carry_only(&req.actions_so_far, elapsed_ms),
                CachedTree::FlopDl(g) => g.extract_carry_only(&req.actions_so_far, elapsed_ms),
                CachedTree::Mccfr(s) => s.extract_carry_only(&req.actions_so_far, elapsed_ms),
            };
            cache.entries.push(entry);
            return r;
        }
    }

    // 1. Scan base street-tree cache from most-recent to oldest.
    let mut hit_idx_and_node: Option<(usize, u32)> = None;
    for (idx, entry) in cache.entries.iter().enumerate().rev() {
        if entry.key != key || entry.max_iterations != req.max_iterations {
            continue;
        }
        if !(entry.converged || entry.time_budget_ms >= req.time_budget_ms) {
            continue;
        }
        let matched = match &entry.tree {
            CachedTree::Exact(g) => g.try_match_path(&req.actions_so_far),
            CachedTree::FlopDl(g) => {
                if turn_net.is_some() {
                    g.try_match_path(&req.actions_so_far)
                } else {
                    None
                }
            }
            CachedTree::Mccfr(s) => s.try_match_path(&req.actions_so_far),
        };
        if let Some(nid) = matched {
            hit_idx_and_node = Some((idx, nid));
            break;
        }
    }

    if let Some((idx, matched_nid)) = hit_idx_and_node {
        let mut entry = cache.entries.remove(idx);
        // For HU Turn/River or HU Flop decision nodes on a low-reach (<0.1%) on-tree opponent branch,
        // upgrade via Reach-Safe / Maxmargin re-solving using the already-cached base tree.
        if is_hu_tr && req.safe_resolve && !req.actions_so_far.is_empty() {
            let eff = req.stacks_chips[0].min(req.stacks_chips[1]).max(0);
            let is_turn = req.board.len() == 4;
            let open_decision = crate::exact_hu::ExactHuGame::replay_obs_state(
                eff,
                is_turn,
                &req.actions_so_far,
            )
            .is_some();
            if open_decision {
                if let CachedTree::Exact(ref g) = entry.tree {
                    let frac = g.last_edge_reach_frac(&req.actions_so_far).unwrap_or(1.0);
                    if frac < LOW_REACH_SAFE_THRESH {
                        let k = req.actions_so_far.len();
                        let safe_budget = (req.time_budget_ms as f64 / 1000.0).max(0.5);
                        if let Some((safe_game, mut safe_res)) =
                            crate::exact_hu::ExactHuGame::solve_reach_safe_subgame(
                                g,
                                req,
                                k,
                                safe_budget,
                            )
                        {
                            cache.entries.push(entry);
                            cache.insert_safe(SafeExactEntry {
                                key,
                                root_obs: req.actions_so_far.clone(),
                                max_iterations: req.max_iterations,
                                game: safe_game,
                            });
                            safe_res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            return safe_res;
                        }
                    }
                }
            }
        }
        if is_hu_flop && turn_net.is_some() && req.safe_resolve && !req.actions_so_far.is_empty() {
            let eff = req.stacks_chips[0].min(req.stacks_chips[1]).max(0);
            let open_decision =
                crate::flop_dl::FlopDlGame::replay_obs_state(eff, &req.actions_so_far).is_some();
            if open_decision {
                if let CachedTree::FlopDl(ref g) = entry.tree {
                    let frac = g.last_edge_reach_frac(&req.actions_so_far).unwrap_or(1.0);
                    if frac < LOW_REACH_SAFE_THRESH {
                        let net = turn_net.unwrap();
                        let k = req.actions_so_far.len();
                        let safe_budget = (req.time_budget_ms as f64 / 1000.0).max(0.5);
                        if let Some((safe_game, mut safe_res)) =
                            crate::flop_dl::FlopDlGame::solve_reach_safe_subgame(
                                g,
                                req,
                                net,
                                k,
                                safe_budget,
                            )
                        {
                            cache.entries.push(entry);
                            cache.insert_safe_flop(SafeFlopEntry {
                                key,
                                root_obs: req.actions_so_far.clone(),
                                max_iterations: req.max_iterations,
                                game: safe_game,
                            });
                            safe_res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            return safe_res;
                        }
                    }
                }
            }
        }
        let res = match &mut entry.tree {
            CachedTree::Exact(g) => {
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut r = g.extract_result(req, matched_nid, elapsed_ms, true, None);
                r.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                r
            }
            CachedTree::FlopDl(g) => {
                let net = turn_net.expect("FlopDl cache hit requires TurnValueNet");
                // If the cached Flop tree timed out before converging (e.g. rainbow 3-bet pot with
                // `allow_oop_donk=true`), warm-continue DCFR+ directly on its existing regrets so
                // subsequent actions and Flop->Turn carry ranges converge cleanly below 0.3%!
                if !g.converged
                    && !req.carry_only
                    && req.max_iterations == 0
                    && g.last_exploit.unwrap_or(99.0) > 0.50
                {
                    let warm_secs = (req.time_budget_ms as f64 / 1000.0).min(1.8).max(0.3);
                    g.continue_solve(req, net, warm_secs);
                    entry.converged = g.converged;
                }
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut r = g.extract_result(req, net, matched_nid, elapsed_ms, true, None);
                r.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                r
            }
            CachedTree::Mccfr(sub) => {
                let node_player = match sub.nodes[matched_nid as usize] {
                    SubNode::Decision { player, .. } => Some(player as usize),
                    _ => None,
                };
                let is_decision = node_player.is_some();
                let is_hero_turn = node_player.map_or(false, |np| {
                    req.hero_player.map_or(true, |hp| hp == np)
                });
                if is_hero_turn
                    && !req.carry_only
                    && req.stacks_chips.len() >= 3
                    && req.safe_resolve
                    && matched_nid != 0
                    && !req.actions_so_far.is_empty()
                {
                    // Reuse already-solved Stage-1 street-root tree for instant narrowed ranges,
                    // then dedicate full Stage-2 budget directly rooted at `obs` (`target_node = 0`).
                    let probe_sub = Subgame::build(req, bp);
                    if let Some(target_st) = probe_sub.target_state {
                        let narrowed = sub.compute_target_ranges(
                            &req.actions_so_far,
                            target_st.to_act as usize,
                            req.hero_player,
                            req.hero_combo,
                        );
                        let stage2_secs = (req.time_budget_ms as f64 / 1000.0).max(0.25);
                        if let Some(mut hu_res) = try_exact_hu_folddown(
                            req,
                            &target_st,
                            &narrowed,
                            stage2_secs,
                            t0,
                        ) {
                            hu_res.cache_hit = true;
                            cache.entries.push(entry);
                            return hu_res;
                        }
                        if is_search_cancelled() {
                            cache.entries.push(entry);
                            return SearchResult::cancelled(t0.elapsed().as_secs_f64() * 1000.0);
                        }
                        let mut focused = Subgame::build_with_state(
                            req,
                            bp,
                            target_st,
                            Some(narrowed),
                            req.actions_so_far.len(),
                        );
                        focused.run_mccfr_rounds(req, bp, stage2_secs, req.max_iterations, false);
                        cache.entries.push(entry);
                        if is_search_cancelled() {
                            return SearchResult::cancelled(t0.elapsed().as_secs_f64() * 1000.0);
                        }
                        return focused.extract_result(req, t0.elapsed().as_secs_f64() * 1000.0, true);
                    }
                }
                if !is_decision || !is_hero_turn || req.carry_only || matched_nid == sub.target_node {
                    sub.target_node = matched_nid;
                    sub.extract_result(req, t0.elapsed().as_secs_f64() * 1000.0, true)
                } else {
                    // New decision node on the same solved street (e.g. facing a check-raise):
                    // warm-continue briefly on the converged regrets to populate exact node EVs.
                    sub.reset_target_node(matched_nid);
                    let warm_secs = (req.time_budget_ms as f64 / 1000.0).min(0.35);
                    let warm_iters = if req.max_iterations > 0 {
                        req.max_iterations.min(2000)
                    } else {
                        0
                    };
                    sub.run_mccfr_rounds(req, bp, warm_secs, warm_iters, true);
                    if is_search_cancelled() {
                        cache.entries.push(entry);
                        return SearchResult::cancelled(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    sub.extract_result(req, t0.elapsed().as_secs_f64() * 1000.0, true)
                }
            }
        };
        cache.entries.push(entry);
        return res;
    }

    // 2. Cache miss on HU Turn/River: solve with Reach-Safe / Maxmargin for off-tree or low-reach lines.
    if is_hu_tr {
        let k = req.actions_so_far.len();
        let eff = req.stacks_chips[0].min(req.stacks_chips[1]).max(0);
        let is_turn = req.board.len() == 4;
        let can_safe = req.safe_resolve
            && k > 0
            && crate::exact_hu::ExactHuGame::replay_obs_state(eff, is_turn, &req.actions_so_far)
                .is_some();

        if can_safe {
            let parent_obs = &req.actions_so_far[..k - 1];
            let on_menu = crate::exact_hu::ExactHuGame::is_last_obs_on_menu(req);

            // Reuse cached base tree covering `parent_obs` if already solved on this street!
            let mut parent_idx: Option<usize> = None;
            for (idx, entry) in cache.entries.iter().enumerate().rev() {
                if !entry.key.matches_parent(&key) || entry.max_iterations != req.max_iterations {
                    continue;
                }
                if let CachedTree::Exact(ref g) = entry.tree {
                    if g.try_match_path(parent_obs).is_some() {
                        parent_idx = Some(idx);
                        break;
                    }
                }
            }

            if let Some(pidx) = parent_idx {
                let entry = cache.entries.remove(pidx);
                if let CachedTree::Exact(ref g_base) = entry.tree {
                    let safe_budget = (req.time_budget_ms as f64 / 1000.0).max(0.5);
                    if let Some((safe_game, mut safe_res)) =
                        crate::exact_hu::ExactHuGame::solve_reach_safe_subgame(
                            g_base,
                            req,
                            k,
                            safe_budget,
                        )
                    {
                        cache.entries.push(entry);
                        cache.insert_safe(SafeExactEntry {
                            key,
                            root_obs: req.actions_so_far.clone(),
                            max_iterations: req.max_iterations,
                            game: safe_game,
                        });
                        safe_res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        return safe_res;
                    }
                }
                cache.entries.push(entry);
            } else if !on_menu {
                // Off-tree opponent action (e.g. 20-40x all-in shove, 10% donk, 250% overbet):
                // solve base street tree WITHOUT forcing `obs[k-1]` (45% budget), cache it for
                // instant future hits, then run Reach-Safe / Maxmargin subgame rooted at `obs`.
                let mut base_req = req.clone();
                base_req.actions_so_far = parent_obs.to_vec();
                if req.max_iterations == 0 {
                    base_req.time_budget_ms = ((req.time_budget_ms as f64 * 0.45).round() as u64)
                        .clamp(400, 1800)
                        .min(req.time_budget_ms.max(400));
                }
                if let Some((g_base, _)) = crate::exact_hu::solve_exact_hu_game(&base_req) {
                    let total_secs = req.time_budget_ms as f64 / 1000.0;
                    let rem_secs = (total_secs - t0.elapsed().as_secs_f64()).max(0.5);
                    let safe_out = crate::exact_hu::ExactHuGame::solve_reach_safe_subgame(
                        &g_base,
                        req,
                        k,
                        rem_secs,
                    );
                    let base_conv = g_base.converged;
                    cache.insert(CachedEntry {
                        key: key.clone(),
                        time_budget_ms: base_req.time_budget_ms,
                        max_iterations: base_req.max_iterations,
                        converged: base_conv,
                        tree: CachedTree::Exact(g_base),
                    });
                    if let Some((safe_game, mut safe_res)) = safe_out {
                        cache.insert_safe(SafeExactEntry {
                            key,
                            root_obs: req.actions_so_far.clone(),
                            max_iterations: req.max_iterations,
                            game: safe_game,
                        });
                        safe_res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        return safe_res;
                    }
                }
            }
        }

        if is_search_cancelled() {
            return SearchResult::cancelled(t0.elapsed().as_secs_f64() * 1000.0);
        }
        // Standard exact_hu street-root solve (root decisions, on-menu actions, or `safe_resolve=false`).
        if let Some((game, res)) = crate::exact_hu::solve_exact_hu_game(req) {
            if is_search_cancelled() {
                return SearchResult::cancelled(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let safe_upgrade = if can_safe {
                let frac = game.last_edge_reach_frac(&req.actions_so_far).unwrap_or(1.0);
                if frac < LOW_REACH_SAFE_THRESH {
                    let total_secs = req.time_budget_ms as f64 / 1000.0;
                    let rem_secs = (total_secs - t0.elapsed().as_secs_f64()).max(0.45);
                    crate::exact_hu::ExactHuGame::solve_reach_safe_subgame(
                        &game,
                        req,
                        k,
                        rem_secs,
                    )
                } else {
                    None
                }
            } else {
                None
            };
            let converged = game.converged;
            cache.insert(CachedEntry {
                key: key.clone(),
                time_budget_ms: req.time_budget_ms,
                max_iterations: req.max_iterations,
                converged,
                tree: CachedTree::Exact(game),
            });
            if is_search_cancelled() {
                return SearchResult::cancelled(t0.elapsed().as_secs_f64() * 1000.0);
            }
            if let Some((safe_game, mut safe_res)) = safe_upgrade {
                cache.insert_safe(SafeExactEntry {
                    key,
                    root_obs: req.actions_so_far.clone(),
                    max_iterations: req.max_iterations,
                    game: safe_game,
                });
                safe_res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                return safe_res;
            }
            return res;
        }
        if is_search_cancelled() {
            return SearchResult::cancelled(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }

    // 2b. Cache miss on HU Flop with loaded `TurnValueNet`: exact 1-street unabstracted DCFR+
    //     with Reach-Safe / Maxmargin subgame re-solving for off-tree Villain bets/XRs/3-bets!
    if is_hu_flop {
        if let Some(net) = turn_net {
            let k = req.actions_so_far.len();
            let eff = req.stacks_chips[0].min(req.stacks_chips[1]).max(0);
            let can_safe = req.safe_resolve
                && !req.carry_only
                && k > 0
                && crate::flop_dl::FlopDlGame::replay_obs_state(eff, &req.actions_so_far).is_some();

            if can_safe {
                let parent_obs = &req.actions_so_far[..k - 1];
                let on_menu = crate::flop_dl::FlopDlGame::is_last_obs_on_menu(req);

                // Reuse cached base Flop tree covering `parent_obs` (e.g. Hero c-bet -> Villain XR!)
                let mut parent_idx: Option<usize> = None;
                for (idx, entry) in cache.entries.iter().enumerate().rev() {
                    if !entry.key.matches_parent(&key) || entry.max_iterations != req.max_iterations {
                        continue;
                    }
                    if let CachedTree::FlopDl(ref g) = entry.tree {
                        if g.try_match_path(parent_obs).is_some() {
                            parent_idx = Some(idx);
                            break;
                        }
                    }
                }

                if let Some(pidx) = parent_idx {
                    let entry = cache.entries.remove(pidx);
                    let base_ok = match &entry.tree {
                        CachedTree::FlopDl(g) => g.last_exploit.unwrap_or(99.0) <= 0.80,
                        _ => false,
                    };
                    if base_ok {
                        if let CachedTree::FlopDl(ref g_base) = entry.tree {
                            let safe_budget = (req.time_budget_ms as f64 / 1000.0).max(0.5);
                            if let Some((safe_game, mut safe_res)) =
                                crate::flop_dl::FlopDlGame::solve_reach_safe_subgame(
                                    g_base,
                                    req,
                                    net,
                                    k,
                                    safe_budget,
                                )
                            {
                                cache.entries.push(entry);
                                cache.insert_safe_flop(SafeFlopEntry {
                                    key,
                                    root_obs: req.actions_so_far.clone(),
                                    max_iterations: req.max_iterations,
                                    game: safe_game,
                                });
                                safe_res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                return safe_res;
                            }
                        }
                    }
                    cache.entries.push(entry);
                } else if !on_menu && req.time_budget_ms >= 2000 {
                    // On a cold Flop cache miss (no cached parent tree), only split the budget into
                    // base + Reach-Safe for extreme off-tree shoves (>1.8x starting pot or AllIn)
                    // where MDF defense is critical; normal off-menu bets/raises (e.g. 33% vs 25%)
                    // converge much tighter with full budget via in-place `forced_obs` injection.
                    let last_obs = &req.actions_so_far[k - 1];
                    let is_extreme_shove = last_obs.kind == ActionKind::AllIn
                        || (matches!(last_obs.kind, ActionKind::Bet | ActionKind::Raise)
                            && (last_obs.to_chips as f64)
                                > (req.starting_pot_chips.max(1) as f64) * 1.8);
                    if is_extreme_shove {
                        let mut base_req = req.clone();
                        base_req.actions_so_far = parent_obs.to_vec();
                        if req.max_iterations == 0 {
                            base_req.time_budget_ms = ((req.time_budget_ms as f64 * 0.45).round() as u64)
                                .clamp(600, 1800)
                                .min(req.time_budget_ms.max(600));
                        }
                        if let Some((g_base, _)) = crate::flop_dl::solve_flop_dl_game(&base_req, net) {
                            let total_secs = req.time_budget_ms as f64 / 1000.0;
                            let rem_secs = (total_secs - t0.elapsed().as_secs_f64()).max(0.5);
                            let safe_out = crate::flop_dl::FlopDlGame::solve_reach_safe_subgame(
                                &g_base, req, net, k, rem_secs,
                            );
                            let base_conv = g_base.converged;
                            cache.insert(CachedEntry {
                                key: SearchRootKey::from_req(&base_req),
                                time_budget_ms: base_req.time_budget_ms,
                                max_iterations: base_req.max_iterations,
                                converged: base_conv,
                                tree: CachedTree::FlopDl(g_base),
                            });
                            if let Some((safe_game, mut safe_res)) = safe_out {
                                cache.insert_safe_flop(SafeFlopEntry {
                                    key,
                                    root_obs: req.actions_so_far.clone(),
                                    max_iterations: req.max_iterations,
                                    game: safe_game,
                                });
                                safe_res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                return safe_res;
                            }
                        }
                    }
                }
            }

            if is_search_cancelled() {
                return SearchResult::cancelled(t0.elapsed().as_secs_f64() * 1000.0);
            }
            if let Some((game, res)) = crate::flop_dl::solve_flop_dl_game(req, net) {
                let safe_upgrade = if can_safe {
                    let frac = game.last_edge_reach_frac(&req.actions_so_far).unwrap_or(1.0);
                    if frac < LOW_REACH_SAFE_THRESH {
                        let total_secs = req.time_budget_ms as f64 / 1000.0;
                        let rem_secs = (total_secs - t0.elapsed().as_secs_f64()).max(0.45);
                        crate::flop_dl::FlopDlGame::solve_reach_safe_subgame(
                            &game, req, net, k, rem_secs,
                        )
                    } else {
                        None
                    }
                } else {
                    None
                };
                let converged = game.converged;
                cache.insert(CachedEntry {
                    key: key.clone(),
                    time_budget_ms: req.time_budget_ms,
                    max_iterations: req.max_iterations,
                    converged,
                    tree: CachedTree::FlopDl(game),
                });
                if let Some((safe_game, mut safe_res)) = safe_upgrade {
                    cache.insert_safe_flop(SafeFlopEntry {
                        key,
                        root_obs: req.actions_so_far.clone(),
                        max_iterations: req.max_iterations,
                        game: safe_game,
                    });
                    safe_res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    return safe_res;
                }
                return res;
            }
            if is_search_cancelled() {
                return SearchResult::cancelled(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }

    // 3. Multiway (3..=8 players) & Flop MCCFR search:
    //    For 3..=8 player spots with non-empty observed actions (`target_node != 0`), use
    //    2-Stage Observed-Node Rooted Solving:
    //      Stage 1 (~30% budget): street-root MCCFR for soft-Bayesian narrowed ranges entering `obs`.
    //      Stage 2 (~70% budget): new `Subgame` rooted DIRECTLY AT `target_state` (`target_node = 0`)
    //                             so 100% of iterations sample Hero's actual decision node cleanly!
    let mut sub = Subgame::build(req, bp);
    let budget_secs = req.time_budget_ms as f64 / 1000.0;
    let target_is_hero = match sub.nodes[sub.target_node as usize] {
        SubNode::Decision { player, .. } => req.hero_player.map_or(true, |hp| hp == player as usize),
        _ => false,
    };
    let use_two_stage_mw = req.stacks_chips.len() >= 3
        && req.safe_resolve
        && !req.carry_only
        && target_is_hero
        && !req.actions_so_far.is_empty()
        && sub.target_node != 0
        && sub.target_state.is_some();

    if use_two_stage_mw {
        let target_st = sub.target_state.clone().unwrap();
        let can_hu_folddown = req.board.len() >= 4
            && target_st.active_mask.count_ones() == 2
            && (target_st.active_mask & !target_st.allin_mask).count_ones() >= 1;
        let s1_frac = if can_hu_folddown {
            0.40
        } else if req.board.len() >= 5 {
            0.50
        } else {
            0.30
        };
        let stage1_secs = (budget_secs * s1_frac).max(0.15);
        let stage1_iters = if req.max_iterations > 0 {
            ((req.max_iterations as f64 * s1_frac).round() as u64).max(200)
        } else {
            0
        };
        sub.run_mccfr_rounds(req, bp, stage1_secs, stage1_iters, false);
        if is_search_cancelled() {
            return SearchResult::cancelled(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let narrowed = sub.compute_target_ranges(
            &req.actions_so_far,
            target_st.to_act as usize,
            req.hero_player,
            req.hero_combo,
        );
        // Cache Stage-1 street-root tree so later actions / carry queries on this street can reuse it.
        cache.insert(CachedEntry {
            key,
            time_budget_ms: req.time_budget_ms,
            max_iterations: req.max_iterations,
            converged: false,
            tree: CachedTree::Mccfr(sub),
        });

        // Exact HU Fold-Down Takeover: when a 3..=8 player Turn or River pot folds down to
        // exactly 2 surviving players at `target_st`, dispatch directly to O(N) vectorized DCFR+
        // (`exact_hu`) rooted at `target_st` with Stage-1's exact-Bayes narrowed ranges!
        let rem_secs = (budget_secs - t0.elapsed().as_secs_f64()).max(0.25);
        if let Some(hu_res) = try_exact_hu_folddown(req, &target_st, &narrowed, rem_secs, t0) {
            return hu_res;
        }
        if is_search_cancelled() {
            return SearchResult::cancelled(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let mut focused = Subgame::build_with_state(
            req,
            bp,
            target_st,
            Some(narrowed),
            req.actions_so_far.len(),
        );
        let stage2_secs = (budget_secs - t0.elapsed().as_secs_f64()).max(0.25);
        let stage2_iters = if req.max_iterations > 0 {
            req.max_iterations.saturating_sub(stage1_iters).max(200)
        } else {
            0
        };
        focused.run_mccfr_rounds(req, bp, stage2_secs, stage2_iters, false);
        if is_search_cancelled() {
            return SearchResult::cancelled(t0.elapsed().as_secs_f64() * 1000.0);
        }
        return focused.extract_result(req, t0.elapsed().as_secs_f64() * 1000.0, false);
    }

    sub.run_mccfr_rounds(req, bp, budget_secs, req.max_iterations, false);
    if is_search_cancelled() {
        return SearchResult::cancelled(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let res = sub.extract_result(req, t0.elapsed().as_secs_f64() * 1000.0, false);
    cache.insert(CachedEntry {
        key,
        time_budget_ms: req.time_budget_ms,
        max_iterations: req.max_iterations,
        converged: false,
        tree: CachedTree::Mccfr(sub),
    });
    res
}

/// Exact HU Fold-Down Takeover helper: if a 3..=8 player Turn/River pot has folded down to
/// exactly 2 surviving players at `target_st`, solve the remaining 2-player game exactly via
/// `exact_hu::solve_exact_hu_folddown` and map results back to the full `n`-player table.
fn try_exact_hu_folddown(
    req: &SearchRequest,
    target_st: &SubState,
    narrowed: &[Vec<(u16, f32)>],
    rem_secs: f64,
    t0: Instant,
) -> Option<SearchResult> {
    if req.board.len() < 4
        || target_st.active_mask.count_ones() != 2
        || (target_st.active_mask & !target_st.allin_mask).count_ones() < 1
    {
        return None;
    }
    let n = req.stacks_chips.len();
    let mut survivors = [0usize; 2];
    let mut k_s = 0usize;
    let mut dead_folded = 0i32;
    for p in 0..n {
        if (target_st.active_mask >> p) & 1 != 0 {
            survivors[k_s] = p;
            k_s += 1;
        } else {
            dead_folded += target_st.street_bet[p];
        }
    }
    let (s0, s1) = (survivors[0], survivors[1]);
    if req.stacks_chips[s0] <= 0 || req.stacks_chips[s1] <= 0 {
        return None;
    }
    let hu_to_act = if target_st.to_act as usize == s0 { 0u8 } else { 1u8 };
    let mut hu_acted = 0u8;
    if (target_st.acted_mask >> s0) & 1 != 0 {
        hu_acted |= 1u8 << 0;
    }
    if (target_st.acted_mask >> s1) & 1 != 0 {
        hu_acted |= 1u8 << 1;
    }
    let rem_ms = (rem_secs.max(0.25) * 1000.0).round() as u64;
    let hu_req = SearchRequest {
        board: req.board.clone(),
        starting_pot_chips: req.starting_pot_chips + dead_folded,
        stacks_chips: vec![req.stacks_chips[s0], req.stacks_chips[s1]],
        ranges: vec![narrowed[s0].clone(), narrowed[s1].clone()],
        preflop_key: req.preflop_key.clone(),
        menu: req.menu.clone(),
        actions_so_far: req.actions_so_far.clone(),
        rake_pct: req.rake_pct,
        rake_cap_chips: req.rake_cap_chips,
        bubble_factors: vec![req.bubble_factor(s0), req.bubble_factor(s1)],
        allin_frac: req.allin_frac,
        time_budget_ms: rem_ms,
        max_iterations: if req.max_iterations > 0 {
            req.max_iterations.min(400)
        } else {
            0
        },
        target_exploit_pct: req.target_exploit_pct,
        safe_resolve: false,
        num_threads: req.num_threads,
        seed: req.seed,
        k_continuations: req.k_continuations,
        allow_oop_donk: true,
        carry_only: false,
        hero_player: req.hero_player.and_then(|hp| {
            if hp == s0 {
                Some(0)
            } else if hp == s1 {
                Some(1)
            } else {
                None
            }
        }),
        hero_combo: req.hero_combo,
    };
    let mut hu_res = crate::exact_hu::solve_exact_hu_folddown(
        &hu_req,
        [target_st.street_bet[s0], target_st.street_bet[s1]],
        target_st.high_bet,
        target_st.last_raise_inc,
        target_st.num_raises,
        hu_acted,
        hu_to_act,
    )?;
    hu_res.target_player = hu_res.target_player.map(|hp| if hp == 0 { s0 } else { s1 });
    let mut full_carry: Vec<Vec<(String, f32)>> = vec![Vec::new(); n];
    for p in 0..n {
        if p == s0 {
            full_carry[p] = hu_res.carry_ranges.get(0).cloned().unwrap_or_default();
        } else if p == s1 {
            full_carry[p] = hu_res.carry_ranges.get(1).cloned().unwrap_or_default();
        } else {
            full_carry[p] = narrowed[p]
                .iter()
                .filter(|(_, w)| *w > 1e-4)
                .map(|&(cidx, w)| {
                    let (c1, c2) = combo_cards(cidx as usize);
                    (format_combo(c1, c2), w)
                })
                .collect();
        }
    }
    hu_res.carry_ranges = full_carry;
    hu_res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Some(hu_res)
}

/// Execute parallel real-time depth-limited k-continuation subgame search.
///
/// For Heads-Up Turn and River (`2` players, `4` or `5` board cards), dispatches directly to
/// the exact O(N) vectorized DCFR solver (`exact_hu`) with Reach-Safe / Maxmargin re-solving on
/// off-tree & low-reach lines.
pub fn run_search(req: &SearchRequest, bp: Option<&InferenceBlueprint>) -> SearchResult {
    let mut tmp_cache = SearchCache::new(2);
    run_search_cached(req, bp, &mut tmp_cache)
}

pub fn run_search_with_net(
    req: &SearchRequest,
    bp: Option<&InferenceBlueprint>,
    turn_net: Option<&crate::turn_net::TurnValueNet>,
) -> SearchResult {
    let mut tmp_cache = SearchCache::new(2);
    run_search_cached_with_net(req, bp, turn_net, &mut tmp_cache)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Json;

    #[test]
    fn test_5way_and_8way_flop_search_and_carry() {
        // 5-way flop with asymmetric stacks + observed check + bet -> verify advice & carry_ranges
        let j5 = Json::parse(r#"{
            "board": "Kh9h4c",
            "starting_pot_bb": 15,
            "stacks_bb": [85, 40, 100, 60, 95],
            "ranges": [
                "KK,99,44,AKs,KQs,KJs,QJs,JTs,Ah5h,76s",
                "AA,KK,QQ,JJ,99,AKs,AQs,KQs,T9s,87s",
                "QQ,JJ,TT,99,AQs,AJs,KQs,KJs,QJs,JTs",
                "TT,99,88,77,KQs,QJs,JTs,T9s,98s,87s",
                "AA,KK,QQ,99,44,AKs,KQs,QJs,AhJh,65s"
            ],
            "actions": [{"kind": "check"}, {"kind": "bet", "to_bb": 5.0}],
            "hero_player": 2,
            "hero_combo": "KdQd",
            "max_iterations": 1500,
            "num_threads": 2
        }"#).unwrap();
        let req5 = SearchRequest::from_json(&j5).unwrap();
        let res5 = run_search(&req5, None);
        assert_eq!(res5.target_player, Some(2));
        assert!(!res5.street_ended);
        assert!(res5.actions.len() >= 2);
        assert!(res5.hero_freqs.is_some());
        assert_eq!(res5.carry_ranges.len(), 5);
        for r in &res5.carry_ranges {
            assert!(!r.is_empty(), "carry range should be non-empty");
        }
        // Check completed street (`street_ended == true`)
        let j5_done = Json::parse(r#"{
            "board": "Kh9h4c",
            "starting_pot_bb": 15,
            "stacks_bb": [85, 40, 100, 60, 95],
            "ranges": [
                "KK,99,44,AKs,KQs,KJs,QJs,JTs,Ah5h,76s",
                "AA,KK,QQ,JJ,99,AKs,AQs,KQs,T9s,87s",
                "QQ,JJ,TT,99,AQs,AJs,KQs,KJs,QJs,JTs",
                "TT,99,88,77,KQs,QJs,JTs,T9s,98s,87s",
                "AA,KK,QQ,99,44,AKs,KQs,QJs,AhJh,65s"
            ],
            "actions": [
                {"kind": "check"}, {"kind": "check"}, {"kind": "check"},
                {"kind": "check"}, {"kind": "check"}
            ],
            "max_iterations": 1000,
            "num_threads": 2
        }"#).unwrap();
        let req5d = SearchRequest::from_json(&j5_done).unwrap();
        let res5d = run_search(&req5d, None);
        assert!(res5d.street_ended);
        assert_eq!(res5d.target_player, None);
        assert_eq!(res5d.carry_ranges.len(), 5);

        // 8-way limped flop sanity test (verifies bitmask safety for p = 0..7)
        let j8 = Json::parse(r#"{
            "board": "As7d2c",
            "starting_pot_bb": 8,
            "stacks_bb": [99, 99, 99, 99, 99, 99, 99, 99],
            "ranges": [
                "AA,77,22,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,87s,76s,65s,54s",
                "AA,77,22,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,87s,76s,65s,54s",
                "AA,77,22,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,87s,76s,65s,54s",
                "AA,77,22,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,87s,76s,65s,54s",
                "AA,77,22,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,87s,76s,65s,54s",
                "AA,77,22,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,87s,76s,65s,54s",
                "AA,77,22,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,87s,76s,65s,54s",
                "AA,77,22,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,87s,76s,65s,54s"
            ],
            "max_iterations": 500,
            "num_threads": 2
        }"#).unwrap();
        let req8 = SearchRequest::from_json(&j8).unwrap();
        let res8 = run_search(&req8, None);
        assert_eq!(res8.target_player, Some(0));
        assert!(!res8.street_ended);
        assert_eq!(res8.carry_ranges.len(), 8);
    }

    #[test]
    fn test_allow_oop_donk_false_and_forced_donk_injection() {
        // 1. Unopened flop with allow_oop_donk=false: OOP only checks (100%).
        let j_root = Json::parse(r#"{
            "board": "AhQh2c",
            "starting_pot_bb": 5.5,
            "stacks_bb": [197.25, 197.25],
            "ranges": ["AA,KK,QQ,AKs,AQs,KQs,QJs,Qc6h", "AA,KK,QQ,AKs,AQs,KQs,Kd2s"],
            "allow_oop_donk": false,
            "hero_player": 0,
            "hero_combo": "Qc6h",
            "max_iterations": 400,
            "num_threads": 2
        }"#).unwrap();
        let req_root = SearchRequest::from_json(&j_root).unwrap();
        assert!(!req_root.allow_oop_donk);
        let res_root = run_search(&req_root, None);
        assert_eq!(res_root.target_player, Some(0));
        assert_eq!(res_root.actions.len(), 1);
        assert_eq!(res_root.actions[0].kind, ActionKind::Check);
        assert_eq!(res_root.hero_freqs.as_ref().unwrap()[0], 1.0);

        // 2. After OOP checks, IP gets full bet menu (check + bet_33 + bet_75).
        let j_ip = Json::parse(r#"{
            "board": "AhQh2c",
            "starting_pot_bb": 5.5,
            "stacks_bb": [197.25, 197.25],
            "ranges": ["AA,KK,QQ,AKs,AQs,KQs,QJs,Qc6h", "AA,KK,QQ,AKs,AQs,KQs,Kd2s"],
            "actions": [{"kind": "check"}],
            "allow_oop_donk": false,
            "hero_player": 1,
            "hero_combo": "Kd2s",
            "max_iterations": 400,
            "num_threads": 2
        }"#).unwrap();
        let res_ip = run_search(&SearchRequest::from_json(&j_ip).unwrap(), None);
        assert_eq!(res_ip.target_player, Some(1));
        assert!(res_ip.actions.iter().any(|a| a.kind == ActionKind::Check));
        assert!(res_ip.actions.iter().filter(|a| a.kind == ActionKind::Bet).count() >= 2);

        // 3. When villain OOP actually donks, forced_obs still injects the donk and solves IP's response.
        let j_donk = Json::parse(r#"{
            "board": "AhQh2c",
            "starting_pot_bb": 5.5,
            "stacks_bb": [197.25, 197.25],
            "ranges": ["AA,KK,QQ,AKs,AQs,KQs,QJs,Qc6h", "AA,KK,QQ,AKs,AQs,KQs,Kd2s"],
            "actions": [{"kind": "bet", "to_bb": 2.0}],
            "allow_oop_donk": false,
            "hero_player": 1,
            "hero_combo": "Kd2s",
            "max_iterations": 400,
            "num_threads": 2
        }"#).unwrap();
        let res_donk = run_search(&SearchRequest::from_json(&j_donk).unwrap(), None);
        assert_eq!(res_donk.target_player, Some(1));
        assert!(res_donk.actions.iter().any(|a| a.kind == ActionKind::Fold));
        assert!(res_donk.actions.iter().any(|a| a.kind == ActionKind::Call));
        assert!(res_donk.actions.iter().any(|a| a.kind == ActionKind::Raise));
    }

    #[test]
    fn test_soft_carry_update_continuity_and_polarization() {
        // 100 equal-weight prior combos; polarized 1.5% action taken only by combos 0..=1 (0.75 each).
        let mut r_pol = vec![1.0f64; 100];
        let mut next_pol = vec![0.0f64; 100];
        next_pol[0] = 0.75;
        next_pol[1] = 0.75;
        soft_carry_update(&mut r_pol, &next_pol, 100.0, 1.5);
        let pol_mass: f64 = r_pol[0] + r_pol[1];
        let tot_mass: f64 = r_pol.iter().sum();
        assert!(
            pol_mass / tot_mass > 0.90,
            "1.5% polarized line should keep >90% weight on polarized combos, got {:.3}",
            pol_mass / tot_mass
        );
        assert!(r_pol[50] > 0.0, "soft prior floor should keep non-zero tail weight");

        // Normal 20% action keeps >96% mass on Bayes-selected combos, retains a small trembling-hand
        // trap weight on in-prior combos with p=0, and never hallucinates out-of-prior (0.0) combos.
        let mut r_norm = vec![1.0f64; 100];
        r_norm[99] = 0.0; // absent from prior -> must stay strictly 0
        let mut next_norm = vec![0.0f64; 100];
        for i in 0..20 {
            next_norm[i] = 1.0;
        }
        soft_carry_update(&mut r_norm, &next_norm, 99.0, 20.0);
        let sel_mass: f64 = r_norm[0..20].iter().sum();
        let tot_norm: f64 = r_norm.iter().sum();
        assert!(sel_mass / tot_norm > 0.96, "normal action should keep >96% Bayes mass, got {:.4}", sel_mass / tot_norm);
        assert!(r_norm[50] > 0.0 && r_norm[50] < r_norm[0] * 0.02, "in-prior p=0 combo should keep small trap weight");
        assert_eq!(r_norm[99], 0.0, "absent prior combo must stay strictly 0");

        // Zero-reach action retains prior without collapsing.
        let mut r_zero = vec![1.0f64; 10];
        let next_zero = vec![0.0f64; 10];
        soft_carry_update(&mut r_zero, &next_zero, 10.0, 0.0);
        assert!((r_zero.iter().sum::<f64>() - 10.0).abs() < 1e-9);
    }

    #[test]
    fn test_search_cache_reuse_and_offtree_miss() {
        let mut cache = SearchCache::new(3);

        // 1. Flop MCCFR Action 1 -> miss; Flop carry query -> instant cache hit; off-tree bet -> miss.
        let j_f1 = Json::parse(r#"{
            "board": "Kh9h4c",
            "starting_pot_bb": 10,
            "stacks_bb": [95, 95],
            "ranges": ["KK,99,44,AKs,KQs,QJs,JTs", "AA,KK,QQ,AKs,AQs,KQs,Ah5h"],
            "actions": [{"kind": "check"}],
            "allow_oop_donk": false,
            "hero_player": 1,
            "hero_combo": "AsKs",
            "max_iterations": 1000,
            "num_threads": 2
        }"#).unwrap();
        let r_f1 = run_search_cached(&SearchRequest::from_json(&j_f1).unwrap(), None, &mut cache);
        assert!(!r_f1.cache_hit);

        let j_f_carry = Json::parse(r#"{
            "board": "Kh9h4c",
            "starting_pot_bb": 10,
            "stacks_bb": [95, 95],
            "ranges": ["KK,99,44,AKs,KQs,QJs,JTs", "AA,KK,QQ,AKs,AQs,KQs,Ah5h"],
            "actions": [{"kind": "check"}, {"kind": "bet", "to_bb": 2.5}, {"kind": "call", "to_bb": 2.5}],
            "allow_oop_donk": false,
            "max_iterations": 1000,
            "num_threads": 2
        }"#).unwrap();
        let r_fc = run_search_cached(&SearchRequest::from_json(&j_f_carry).unwrap(), None, &mut cache);
        assert!(r_fc.cache_hit, "on-tree flop carry should hit cache");
        assert!(r_fc.street_ended);

        let j_f_off = Json::parse(r#"{
            "board": "Kh9h4c",
            "starting_pot_bb": 10,
            "stacks_bb": [95, 95],
            "ranges": ["KK,99,44,AKs,KQs,QJs,JTs", "AA,KK,QQ,AKs,AQs,KQs,Ah5h"],
            "actions": [{"kind": "check"}, {"kind": "bet", "to_bb": 18.0}],
            "allow_oop_donk": false,
            "hero_player": 0,
            "hero_combo": "KdQs",
            "max_iterations": 1000,
            "num_threads": 2
        }"#).unwrap();
        let r_foff = run_search_cached(&SearchRequest::from_json(&j_f_off).unwrap(), None, &mut cache);
        assert!(!r_foff.cache_hit, "off-tree 180% flop bet must miss cache and inject");

        // 2. River exact_hu Action 1 -> miss; Action 2 (facing on-tree bet) -> cache hit; carry -> cache hit.
        let j_r1 = Json::parse(r#"{
            "board": "Kh9h4c2s7d",
            "starting_pot_bb": 20,
            "stacks_bb": [80, 80],
            "ranges": ["KK,99,44,KQs,QJs,Ah5h", "AA,KK,QQ,AKs,KQs,AhJh"],
            "actions": [],
            "hero_player": 0,
            "hero_combo": "KdQd",
            "time_budget_ms": 1000,
            "num_threads": 2
        }"#).unwrap();
        let r_r1 = run_search_cached(&SearchRequest::from_json(&j_r1).unwrap(), None, &mut cache);
        assert!(!r_r1.cache_hit);

        let j_r2 = Json::parse(r#"{
            "board": "Kh9h4c2s7d",
            "starting_pot_bb": 20,
            "stacks_bb": [80, 80],
            "ranges": ["KK,99,44,KQs,QJs,Ah5h", "AA,KK,QQ,AKs,KQs,AhJh"],
            "actions": [{"kind": "check"}, {"kind": "bet", "to_bb": 15.0}],
            "hero_player": 0,
            "hero_combo": "KdQd",
            "time_budget_ms": 1000,
            "num_threads": 2
        }"#).unwrap();
        let r_r2 = run_search_cached(&SearchRequest::from_json(&j_r2).unwrap(), None, &mut cache);
        assert!(r_r2.cache_hit, "on-tree 75% river bet should reuse solved exact_hu tree");
        assert!(r_r2.hero_freqs.is_some());
        assert!(r_r2.hero_evs_bb.is_some());
    }

    #[test]
    fn test_safe_cache_reuse_and_3way_deep_node_rooted_mccfr() {
        // 1. SafeExactEntry cache reuse on off-tree River shove + follow-up carry query
        let mut cache = SearchCache::new(3);
        let j_off = Json::parse(r#"{
            "board": "Kh9h4c2s7d",
            "starting_pot_bb": 10.0,
            "stacks_bb": [195.0, 195.0],
            "ranges": ["AA,KK,QQ,JJ,TT,99,AKs,KQs,72o", "AA,KK,QQ,JJ,TT,99,AKs,KQs,72o"],
            "actions": [{"kind": "check"}, {"kind": "allin", "to_bb": 195.0}],
            "hero_player": 0,
            "hero_combo": "AsAd",
            "time_budget_ms": 1500,
            "num_threads": 4
        }"#).unwrap();
        let r1 = run_search_cached(&SearchRequest::from_json(&j_off).unwrap(), None, &mut cache);
        assert!(!r1.cache_hit);
        let r2 = run_search_cached(&SearchRequest::from_json(&j_off).unwrap(), None, &mut cache);
        assert!(r2.cache_hit, "repeated off-tree safe query must hit SafeExactEntry cache");

        // 2. 3-way deep observed River (As7d2cKh4s, bet 15 -> raise 42, hero=2):
        //    Verify Stage-2 observed-node rooted solving delivers massive direct visits at the
        //    deep bet->raise node so top set `AcAh` (the nuts!) calls 100% with huge positive EV.
        let j_mw = Json::parse(r#"{
            "board": "As7d2cKh4s",
            "starting_pot_bb": 22.0,
            "stacks_bb": [40.0, 90.0, 65.0],
            "ranges": [
                "AA,KK,77,22,44,AKs,AQs,AJs,ATs,KQs,QJs,JTs,T9s,98s,87s,76s,65s,A7s,A4s,A2s,K7s",
                "AA,KK,77,22,44,AKs,AQs,AJs,ATs,KQs,QJs,JTs,T9s,98s,87s,76s,65s,A7s,A4s,A2s,K7s",
                "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,ATs,KQs,KJs,QJs,JTs,T9s,98s,87s,AcAh"
            ],
            "actions": [{"kind": "bet", "to_bb": 15.0}, {"kind": "raise", "to_bb": 42.0}],
            "rake_pct": 0.05,
            "rake_cap_bb": 3.0,
            "hero_player": 2,
            "hero_combo": "AcAh",
            "max_iterations": 40000,
            "num_threads": 4
        }"#).unwrap();
        let res_mw = run_search(&SearchRequest::from_json(&j_mw).unwrap(), None);
        assert_eq!(res_mw.target_player, Some(2));
        let hf = res_mw.hero_freqs.expect("hero freqs for AcAh");
        let he = res_mw.hero_evs_bb.expect("hero evs for AcAh");
        let call_idx = res_mw
            .actions
            .iter()
            .position(|a| a.kind == ActionKind::Call)
            .expect("call action");
        assert!(
            hf[call_idx] >= 0.95 && he[call_idx] > 20.0,
            "rooted 3-way river must call 100% with top set AcAh; actions={:?}, freqs={:?}, evs={:?}",
            res_mw.actions,
            hf,
            he
        );
    }

    #[test]
    fn test_multiway_exact_hu_folddown_takeover() {
        // 1. 3-way River where Seat 0 bets 12bb, Seat 1 folds -> Seat 2 faces HU vs Seat 0!
        //    Exact HU Fold-Down Takeover must dispatch to `exact_hu` (exploit_pct Some and < 0.5%),
        //    preserve 3-player `target_player == Some(2)` & 3-player `carry_ranges`, and never fold nuts.
        let j_rv = Json::parse(r#"{
            "board": "As7d2cKh4s",
            "starting_pot_bb": 20.0,
            "stacks_bb": [80.0, 60.0, 90.0],
            "ranges": [
                "AA,KK,77,22,44,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,87s",
                "AA,KK,QQ,JJ,TT,99,88,AKs,AQs,KQs,QJs,JTs",
                "AA,KK,77,22,44,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,87s,AcAh"
            ],
            "actions": [{"kind": "bet", "to_bb": 12.0}, {"kind": "fold"}],
            "rake_pct": 0.05,
            "rake_cap_bb": 3.0,
            "hero_player": 2,
            "hero_combo": "AcAh",
            "time_budget_ms": 1200,
            "num_threads": 4
        }"#).unwrap();
        let res_rv = run_search(&SearchRequest::from_json(&j_rv).unwrap(), None);
        assert_eq!(res_rv.target_player, Some(2));
        assert_eq!(res_rv.carry_ranges.len(), 3);
        let ep_rv = res_rv.exploit_pct.expect("3-way river fold-down must dispatch to exact_hu");
        assert!(ep_rv < 0.5, "fold-down exact HU river exploitability should be <0.5%, got {:.3}%", ep_rv);
        let hf_rv = res_rv.hero_freqs.expect("hero freqs for AcAh");
        let fold_idx = res_rv.actions.iter().position(|a| a.kind == ActionKind::Fold).unwrap();
        assert!(hf_rv[fold_idx] < 0.01, "AcAh top set must never fold on river fold-down: {:?}", hf_rv);

        // 2. 3-way Turn where Seat 0 checks, Seat 1 bets 10bb, Seat 2 raises 30bb, Seat 0 folds ->
        //    Seat 1 faces HU vs Seat 2! Must dispatch to exact_hu with dead money + exact coordinates.
        let j_tn = Json::parse(r#"{
            "board": "Kh9h4c2s",
            "starting_pot_bb": 18.0,
            "stacks_bb": [85.0, 85.0, 85.0],
            "ranges": [
                "KK,99,44,AKs,KQs,KJs,QJs,JTs,Ah5h",
                "KK,99,44,AKs,KQs,KJs,QJs,JTs,KdKs",
                "KK,99,44,AKs,KQs,KJs,QJs,JTs,AhQh,8h7h"
            ],
            "actions": [
                {"kind": "check"},
                {"kind": "bet", "to_bb": 10.0},
                {"kind": "raise", "to_bb": 40.0},
                {"kind": "fold"}
            ],
            "rake_pct": 0.05,
            "rake_cap_bb": 3.0,
            "hero_player": 1,
            "hero_combo": "KdKs",
            "time_budget_ms": 1800,
            "num_threads": 4
        }"#).unwrap();
        let res_tn = run_search(&SearchRequest::from_json(&j_tn).unwrap(), None);
        assert_eq!(res_tn.target_player, Some(1));
        assert_eq!(res_tn.carry_ranges.len(), 3);
        assert!(res_tn.exploit_pct.is_some(), "3-way turn fold-down must dispatch to exact_hu");
        let hf_tn = res_tn.hero_freqs.expect("hero freqs for KdKs");
        let fold_tn = res_tn.actions.iter().position(|a| a.kind == ActionKind::Fold).unwrap();
        assert!(hf_tn[fold_tn] < 0.01, "KdKs top set must never fold on turn fold-down: {:?}", hf_tn);
        let call_tn = res_tn.actions.iter().find(|a| a.kind == ActionKind::Call).unwrap();
        assert!(
            (call_tn.amount - 40_000).abs() <= 500,
            "call amount must remain in exact original street coordinates (40bb), got {}",
            call_tn.amount
        );
    }

    #[test]
    fn test_preflop_allin_side_pot_3way_search_and_bf_cache() {
        // 1. 3-way River where Seat 0 went all-in preflop (`stacks_bb[0] == 0.0`, contesting 30bb main pot)
        //    and Seats 1 & 2 play a 40bb side pot on `AsKd7c4h2s`.
        //    Seat 0 must be skipped in action order -> target_player == Some(1), and Seat 1 holding `AcAh`
        //    (top set) must have positive EV and bet for value into the side pot!
        let j_sp = Json::parse(r#"{
            "board": "AsKd7c4h2s",
            "starting_pot_bb": 30.0,
            "stacks_bb": [0.0, 40.0, 40.0],
            "ranges": [
                "AA,KK,QQ,JJ,TT,99,AKs,AQs,AJs,ATs,KQs,AKo",
                "AA,KK,77,AKs,AQs,KQs,QJs,JTs,T9s,98s,AcAh",
                "AA,KK,QQ,JJ,77,AKs,AQs,AJs,KQs,KJs,QJs,JTs"
            ],
            "actions": [],
            "hero_player": 1,
            "hero_combo": "AcAh",
            "max_iterations": 30000,
            "num_threads": 4
        }"#).unwrap();
        let req_sp = SearchRequest::from_json(&j_sp).unwrap();
        let res_sp = run_search(&req_sp, None);
        assert_eq!(res_sp.target_player, Some(1), "all-in seat 0 must be skipped in action order");
        assert!(res_sp.actions.iter().any(|a| a.kind == ActionKind::Bet), "side-pot bets must be offered");
        let hf = res_sp.hero_freqs.expect("hero freqs for AcAh");
        let he = res_sp.hero_evs_bb.expect("hero evs for AcAh");
        let bet_freq: f64 = res_sp
            .actions
            .iter()
            .enumerate()
            .filter(|(_, a)| matches!(a.kind, ActionKind::Bet | ActionKind::AllIn))
            .map(|(i, _)| hf[i])
            .sum();
        let max_ev = he.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            bet_freq > 0.20 && max_ev > 31.0,
            "top set AcAh must extract >30bb main-pot + side-pot value (bet or check-trap); actions={:?} freqs={:?} evs={:?}",
            res_sp.actions, hf, he
        );

        // And when OOP (Seat 1) checks, IP (Seat 2) holding top set AcAh MUST value-bet into the side pot (>85%)!
        let j_sp_ip = Json::parse(r#"{
            "board": "AsKd7c4h2s",
            "starting_pot_bb": 30.0,
            "stacks_bb": [0.0, 40.0, 40.0],
            "ranges": [
                "AA,KK,QQ,JJ,TT,99,AKs,AQs,AJs,ATs,KQs,AKo",
                "AA,KK,77,AKs,AQs,KQs,QJs,JTs,T9s,98s",
                "AA,KK,QQ,JJ,77,AKs,AQs,AJs,KQs,KJs,QJs,JTs,AcAh"
            ],
            "actions": [{"kind": "check"}],
            "hero_player": 2,
            "hero_combo": "AcAh",
            "max_iterations": 30000,
            "num_threads": 4
        }"#).unwrap();
        let res_ip = run_search(&SearchRequest::from_json(&j_sp_ip).unwrap(), None);
        assert_eq!(res_ip.target_player, Some(2));
        let hf_ip = res_ip.hero_freqs.expect("hero freqs IP AcAh");
        let ip_bet_freq: f64 = res_ip
            .actions
            .iter()
            .enumerate()
            .filter(|(_, a)| matches!(a.kind, ActionKind::Bet | ActionKind::AllIn))
            .map(|(i, _)| hf_ip[i])
            .sum();
        assert!(
            ip_bet_freq > 0.85,
            "IP top set AcAh after check must value-bet side pot (>85%); actions={:?} freqs={:?}",
            res_ip.actions, hf_ip
        );

        // 2. SearchCache must isolate different `bubble_factors` (never return a Chip-EV cached tree for ICM).
        let mut cache = SearchCache::new(4);
        let j1 = Json::parse(r#"{
            "board": "Ks8d4c2h7s",
            "starting_pot_bb": 10.0,
            "stacks_bb": [15.0, 15.0],
            "ranges": ["AA,KK,65s,53s", "KQo,KJo,QJs"],
            "bubble_factors": [1.0, 1.0],
            "max_iterations": 100,
            "num_threads": 2
        }"#).unwrap();
        let j2 = Json::parse(r#"{
            "board": "Ks8d4c2h7s",
            "starting_pot_bb": 10.0,
            "stacks_bb": [15.0, 15.0],
            "ranges": ["AA,KK,65s,53s", "KQo,KJo,QJs"],
            "bubble_factors": [1.0, 2.0],
            "max_iterations": 100,
            "num_threads": 2
        }"#).unwrap();
        let r1 = run_search_cached(&SearchRequest::from_json(&j1).unwrap(), None, &mut cache);
        assert!(!r1.cache_hit);
        let r2 = run_search_cached(&SearchRequest::from_json(&j2).unwrap(), None, &mut cache);
        assert!(!r2.cache_hit, "different bubble_factors must NOT hit Chip-EV cache");
    }
}
