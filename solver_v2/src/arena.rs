//! Multi-way duplicate-deal evaluation arena (bb/100 +- SE) to measure real playing strength
//! rather than only exploitability against one equilibrium.

use crate::blueprint::InferenceBlueprint;
use crate::config::CHIPS_PER_BB;
use crate::eval::{evaluate7, init_tables, settle_showdown};
use crate::rng::Rng;
use crate::tree::{ActionKind, NodeKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentKind {
    Blueprint,
    Random,
    AlwaysCallCheck,
    TightAggressive,
}

impl AgentKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "blueprint" | "bp" => Ok(AgentKind::Blueprint),
            "random" | "rand" => Ok(AgentKind::Random),
            "call" | "station" | "passive" => Ok(AgentKind::AlwaysCallCheck),
            "tag" | "agg" => Ok(AgentKind::TightAggressive),
            _ => Err(format!("unknown agent '{}'", s)),
        }
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            AgentKind::Blueprint => "blueprint",
            AgentKind::Random => "random",
            AgentKind::AlwaysCallCheck => "call_station",
            AgentKind::TightAggressive => "tag",
        }
    }
}

pub struct MatchReport {
    pub hands: usize,
    pub num_players: usize,
    pub agents: Vec<String>,
    /// Mean bb/100 per agent.
    pub bb_per_100: Vec<f64>,
    /// Standard error of bb/100 per agent.
    pub se_bb_per_100: Vec<f64>,
}

fn play_single_hand(
    bp: &InferenceBlueprint,
    seat_agents: &[AgentKind],
    holes: &[[u8; 2]; 8],
    board: &[u8; 5],
    ranks: &[u32; 8],
    rng: &mut Rng,
) -> [f64; 8] {
    let n = bp.tree.config.num_players;
    let mut node_id = 0u32;
    let mut probs = [0.0f32; 16];

    loop {
        match bp.tree.nodes[node_id as usize] {
            NodeKind::TerminalFold {
                winner,
                investments,
                saw_flop,
            } => {
                let mut pot = 0.0f64;
                for p in 0..n {
                    pot += investments[p] as f64;
                }
                let rake = if saw_flop && bp.tree.config.rake_pct > 0.0 {
                    (pot * bp.tree.config.rake_pct)
                        .min(bp.tree.config.rake_cap_bb * CHIPS_PER_BB as f64)
                } else {
                    0.0
                };
                let mut net = [0.0f64; 8];
                for p in 0..n {
                    net[p] = -(investments[p] as f64);
                }
                net[winner as usize] += pot - rake;
                return net;
            }
            NodeKind::TerminalShowdown {
                active_mask,
                investments,
                saw_flop,
            } => {
                let mut inv_f = [0.0f64; 8];
                for p in 0..n {
                    inv_f[p] = investments[p] as f64;
                }
                return settle_showdown(
                    n,
                    &inv_f,
                    0.0,
                    active_mask,
                    ranks,
                    bp.tree.config.rake_pct,
                    bp.tree.config.rake_cap_bb * CHIPS_PER_BB as f64,
                    saw_flop,
                );
            }
            NodeKind::Decision {
                player,
                street,
                num_actions,
                ..
            } => {
                let p = player as usize;
                let na = num_actions as usize;
                let acts = bp.tree.node_actions(node_id);
                let kids = bp.tree.node_children(node_id);

                let ai = match seat_agents[p] {
                    AgentKind::Blueprint => {
                        let blen = if street == 0 { 0 } else { street as usize + 2 };
                        let b = bp.abstraction.bucket(street as usize, holes[p], &board[..blen]) as usize;
                        bp.strategy(node_id, b, &mut probs);
                        rng.sample_probs(&probs[..na])
                    }
                    AgentKind::Random => rng.gen_range_usize(na),
                    AgentKind::AlwaysCallCheck => acts
                        .iter()
                        .position(|a| matches!(a.kind, ActionKind::Check | ActionKind::Call))
                        .unwrap_or(0),
                    AgentKind::TightAggressive => {
                        // Simple heuristic baseline: raise/bet with top ~30% bucket, call next 25%, else check/fold.
                        let blen = if street == 0 { 0 } else { street as usize + 2 };
                        let b = bp.abstraction.bucket(street as usize, holes[p], &board[..blen]) as f32;
                        let nb = bp.abstraction.num_buckets(street as usize) as f32;
                        // For preflop class 0..169, lower index is stronger; postflop centroids are sorted ascending.
                        let strength = if street == 0 {
                            1.0 - (b / nb)
                        } else {
                            b / nb
                        };
                        if strength > 0.72 {
                            acts.iter()
                                .position(|a| matches!(a.kind, ActionKind::Raise | ActionKind::Bet | ActionKind::AllIn))
                                .unwrap_or(na - 1)
                        } else if strength > 0.45 {
                            acts.iter()
                                .position(|a| matches!(a.kind, ActionKind::Check | ActionKind::Call))
                                .unwrap_or(0)
                        } else {
                            acts.iter()
                                .position(|a| matches!(a.kind, ActionKind::Check | ActionKind::Fold))
                                .unwrap_or(0)
                        }
                    }
                };
                node_id = kids[ai];
            }
        }
    }
}

/// Evaluate `agents` (length == `num_players`) over `deals` duplicate-rotated deals
/// (each deal rotated through all `N` cyclic seat shifts to slash card-distribution variance).
pub fn run_match(
    bp: &InferenceBlueprint,
    agents: &[AgentKind],
    deals: usize,
    seed: u64,
    num_threads: usize,
) -> MatchReport {
    init_tables();
    let n = bp.tree.config.num_players;
    assert_eq!(agents.len(), n);
    let nt = num_threads.max(1);
    let per_t = (deals + nt - 1) / nt;

    let parts: Vec<Vec<[f64; 8]>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..nt {
            let count = per_t.min(deals.saturating_sub(tid * per_t));
            let s_seed = seed ^ ((tid as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
            handles.push(s.spawn(move || {
                let mut rng = Rng::seed_from_u64(s_seed);
                let mut deal_totals = Vec::with_capacity(count);
                let mut cards = [0u8; 21];
                let total_cards = 2 * n + 5;
                let mut seat_agents = [AgentKind::Blueprint; 8];

                for _ in 0..count {
                    rng.deal_cards(&mut cards[..total_cards]);
                    let mut holes = [[0u8; 2]; 8];
                    for p in 0..n {
                        holes[p] = [cards[2 * p], cards[2 * p + 1]];
                    }
                    let b_off = 2 * n;
                    let board = [
                        cards[b_off],
                        cards[b_off + 1],
                        cards[b_off + 2],
                        cards[b_off + 3],
                        cards[b_off + 4],
                    ];
                    let mut ranks = [0u32; 8];
                    for p in 0..n {
                        let h = holes[p];
                        ranks[p] = evaluate7([h[0], h[1], board[0], board[1], board[2], board[3], board[4]]);
                    }

                    // Duplicate-deal cyclic seat rotations (all N rotations share the exact same cards).
                    let mut agent_sum = [0.0f64; 8];
                    for rot in 0..n {
                        for seat in 0..n {
                            let agent_idx = (seat + rot) % n;
                            seat_agents[seat] = agents[agent_idx];
                        }
                        let net = play_single_hand(bp, &seat_agents[..n], &holes, &board, &ranks, &mut rng);
                        for seat in 0..n {
                            let agent_idx = (seat + rot) % n;
                            agent_sum[agent_idx] += net[seat] / (CHIPS_PER_BB as f64);
                        }
                    }
                    for a in 0..n {
                        agent_sum[a] /= n as f64; // mean bb per hand for this duplicate deal
                    }
                    deal_totals.push(agent_sum);
                }
                deal_totals
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut all = Vec::with_capacity(deals);
    for p in parts {
        all.extend(p);
    }
    let m = all.len().max(1) as f64;
    let mut bb_per_100 = vec![0.0f64; n];
    let mut se_bb_per_100 = vec![0.0f64; n];
    for a in 0..n {
        let mean = all.iter().map(|r| r[a]).sum::<f64>() / m;
        let var = all.iter().map(|r| (r[a] - mean).powi(2)).sum::<f64>() / (m - 1.0).max(1.0);
        bb_per_100[a] = mean * 100.0;
        se_bb_per_100[a] = (var / m).sqrt() * 100.0;
    }

    MatchReport {
        hands: all.len() * n,
        num_players: n,
        agents: agents.iter().map(|a| a.as_str().to_string()).collect(),
        bb_per_100,
        se_bb_per_100,
    }
}
