//! Ultra-fast 7-card poker hand evaluator and exact multi-way side-pot payout solver.
//!
//! Hand rank encoding matches `preflop_hud/evaluator.py`:
//!   score = category * 13^5 + subscore (higher beats lower, equal = tie)
//!   categories: 0=HighCard, 1=Pair, 2=TwoPair, 3=Trips, 4=Straight,
//!               5=Flush, 6=FullHouse, 7=Quads, 8=StraightFlush.

use std::sync::OnceLock;

use crate::cards::{card_rank, card_suit};

const B: u32 = 13;
const B5: u32 = 13 * 13 * 13 * 13 * 13; // 371_293

struct EvalTables {
    straight_top: [i8; 8192],
    top5: [u32; 8192],
    top3: [u32; 8192],
    top2: [u32; 8192],
    highbit: [i8; 8192],
}

static TABLES: OnceLock<EvalTables> = OnceLock::new();

fn build_tables() -> EvalTables {
    let mut straight_top = [-1i8; 8192];
    let mut top5 = [0u32; 8192];
    let mut top3 = [0u32; 8192];
    let mut top2 = [0u32; 8192];
    let mut highbit = [-1i8; 8192];

    let wheel: usize = (1 << 12) | 0b1111;
    for m in 0..8192usize {
        for t in (4..=12).rev() {
            let w = 0b11111usize << (t - 4);
            if (m & w) == w {
                straight_top[m] = t as i8;
                break;
            }
        }
        if straight_top[m] < 0 && (m & wheel) == wheel {
            straight_top[m] = 3;
        }
        let mut ranks = [0u32; 5];
        let mut k = 0usize;
        for r in (0..13u32).rev() {
            if (m >> r) & 1 != 0 {
                if k == 0 {
                    highbit[m] = r as i8;
                }
                if k < 5 {
                    ranks[k] = r;
                    k += 1;
                }
            }
        }
        top5[m] = (((ranks[0] * B + ranks[1]) * B + ranks[2]) * B + ranks[3]) * B + ranks[4];
        top3[m] = (ranks[0] * B + ranks[1]) * B + ranks[2];
        top2[m] = ranks[0] * B + ranks[1];
    }

    EvalTables {
        straight_top,
        top5,
        top3,
        top2,
        highbit,
    }
}

#[inline(always)]
fn tables() -> &'static EvalTables {
    TABLES.get_or_init(build_tables)
}

/// Ensure lookup tables are initialized before hot parallel loops.
pub fn init_tables() {
    let _ = tables();
}

/// Evaluate a 7-card hand (cards in 0..52, distinct). Higher beats lower; ties have equal score.
#[inline]
pub fn evaluate7(cards: [u8; 7]) -> u32 {
    let t = tables();

    let mut rank_counts = [0u8; 13];
    let mut suit_masks = [0u16; 4];
    let mut suit_counts = [0u8; 4];
    let mut rank_mask: u16 = 0;

    for &c in &cards {
        let r = card_rank(c) as usize;
        let s = card_suit(c) as usize;
        rank_counts[r] += 1;
        let bit = 1u16 << r;
        rank_mask |= bit;
        suit_masks[s] |= bit;
        suit_counts[s] += 1;
    }

    // Check flush & straight flush first.
    let mut flush_mask: u16 = 0;
    for s in 0..4 {
        if suit_counts[s] >= 5 {
            flush_mask = suit_masks[s];
            let sf = t.straight_top[flush_mask as usize];
            if sf >= 0 {
                return 8 * B5 + sf as u32;
            }
            break;
        }
    }

    // Classify rank multiplicities without sorting.
    let mut quad: i32 = -1;
    let mut trip1: i32 = -1;
    let mut trip2: i32 = -1;
    let mut pair1: i32 = -1;
    let mut pair2: i32 = -1;

    for r in (0..13).rev() {
        match rank_counts[r] {
            4 => quad = r as i32,
            3 => {
                if trip1 < 0 {
                    trip1 = r as i32;
                } else {
                    trip2 = r as i32;
                }
            }
            2 => {
                if pair1 < 0 {
                    pair1 = r as i32;
                } else if pair2 < 0 {
                    pair2 = r as i32;
                }
            }
            _ => {}
        }
    }

    if quad >= 0 {
        let q = quad as u32;
        let kick = t.highbit[(rank_mask & !(1u16 << q)) as usize] as u32;
        let enc = (((q * B + q) * B + q) * B + q) * B + kick;
        return 7 * B5 + enc;
    }

    if trip1 >= 0 && (trip2 >= 0 || pair1 >= 0) {
        let tr = trip1 as u32;
        let pr = if trip2 >= 0 && trip2 > pair1 {
            trip2 as u32
        } else {
            pair1 as u32
        };
        let enc = (((tr * B + tr) * B + tr) * B + pr) * B + pr;
        return 6 * B5 + enc;
    }

    if flush_mask != 0 {
        return 5 * B5 + t.top5[flush_mask as usize];
    }

    let st = t.straight_top[rank_mask as usize];
    if st >= 0 {
        return 4 * B5 + st as u32;
    }

    if trip1 >= 0 {
        let tr = trip1 as u32;
        let rem = (rank_mask & !(1u16 << tr)) as usize;
        let k2 = t.top2[rem];
        let enc = ((tr * B + tr) * B + tr) * (B * B) + k2;
        return 3 * B5 + enc;
    }

    if pair1 >= 0 && pair2 >= 0 {
        let p1 = pair1 as u32;
        let p2 = pair2 as u32;
        let kick = t.highbit[(rank_mask & !(1u16 << p1) & !(1u16 << p2)) as usize] as u32;
        let enc = (((p1 * B + p1) * B + p2) * B + p2) * B + kick;
        return 2 * B5 + enc;
    }

    if pair1 >= 0 {
        let p1 = pair1 as u32;
        let rem = (rank_mask & !(1u16 << p1)) as usize;
        let k3 = t.top3[rem];
        let enc = (p1 * B + p1) * (B * B * B) + k3;
        return 1 * B5 + enc;
    }

    t.top5[rank_mask as usize]
}

/// Evaluate a 5-card or 6-card hand (used for flop/turn heuristics).
#[inline]
pub fn evaluate_n(cards: &[u8]) -> u32 {
    let t = tables();
    let mut rank_counts = [0u8; 13];
    let mut suit_masks = [0u16; 4];
    let mut suit_counts = [0u8; 4];
    let mut rank_mask: u16 = 0;

    for &c in cards {
        let r = card_rank(c) as usize;
        let s = card_suit(c) as usize;
        rank_counts[r] += 1;
        let bit = 1u16 << r;
        rank_mask |= bit;
        suit_masks[s] |= bit;
        suit_counts[s] += 1;
    }

    let mut flush_mask: u16 = 0;
    for s in 0..4 {
        if suit_counts[s] >= 5 {
            flush_mask = suit_masks[s];
            let sf = t.straight_top[flush_mask as usize];
            if sf >= 0 {
                return 8 * B5 + sf as u32;
            }
            break;
        }
    }

    let mut quad: i32 = -1;
    let mut trip1: i32 = -1;
    let mut trip2: i32 = -1;
    let mut pair1: i32 = -1;
    let mut pair2: i32 = -1;

    for r in (0..13).rev() {
        match rank_counts[r] {
            4 => quad = r as i32,
            3 => {
                if trip1 < 0 {
                    trip1 = r as i32;
                } else {
                    trip2 = r as i32;
                }
            }
            2 => {
                if pair1 < 0 {
                    pair1 = r as i32;
                } else if pair2 < 0 {
                    pair2 = r as i32;
                }
            }
            _ => {}
        }
    }

    if quad >= 0 {
        let q = quad as u32;
        let rem = (rank_mask & !(1u16 << q)) as usize;
        let kick = if rem != 0 { t.highbit[rem] as u32 } else { 0 };
        let enc = (((q * B + q) * B + q) * B + q) * B + kick;
        return 7 * B5 + enc;
    }
    if trip1 >= 0 && (trip2 >= 0 || pair1 >= 0) {
        let tr = trip1 as u32;
        let pr = if trip2 >= 0 && trip2 > pair1 { trip2 as u32 } else { pair1 as u32 };
        let enc = (((tr * B + tr) * B + tr) * B + pr) * B + pr;
        return 6 * B5 + enc;
    }
    if flush_mask != 0 {
        return 5 * B5 + t.top5[flush_mask as usize];
    }
    let st = t.straight_top[rank_mask as usize];
    if st >= 0 {
        return 4 * B5 + st as u32;
    }
    if trip1 >= 0 {
        let tr = trip1 as u32;
        let rem = (rank_mask & !(1u16 << tr)) as usize;
        let k2 = t.top2[rem];
        return 3 * B5 + ((tr * B + tr) * B + tr) * (B * B) + k2;
    }
    if pair1 >= 0 && pair2 >= 0 {
        let p1 = pair1 as u32;
        let p2 = pair2 as u32;
        let rem = (rank_mask & !(1u16 << p1) & !(1u16 << p2)) as usize;
        let kick = if rem != 0 { t.highbit[rem] as u32 } else { 0 };
        return 2 * B5 + (((p1 * B + p1) * B + p2) * B + p2) * B + kick;
    }
    if pair1 >= 0 {
        let p1 = pair1 as u32;
        let rem = (rank_mask & !(1u16 << p1)) as usize;
        return 1 * B5 + (p1 * B + p1) * (B * B * B) + t.top3[rem];
    }
    t.top5[rank_mask as usize]
}

/// Exact multi-way side-pot payout computation for up to 8 players.
///
/// - `num_players`: N <= 8
/// - `investments`: total chips each player put in (blinds + antes + bets)
/// - `dead_pot`: extra dead money not attributed to any player in `investments` (0.0 for full hand)
/// - `active_mask`: bitmask of players who have NOT folded (bit `p` set => eligible to win)
/// - `ranks`: 7-card hand score for each player (only read where `active_mask` bit is set)
/// - `rake_pct`: e.g. 0.05 for 5% (0.0 in tournaments)
/// - `rake_cap`: max rake in chip units (same units as `investments`)
/// - `saw_flop`: if false and no-flop-no-drop applies, rake is 0
///
/// Returns net chip payoff for each player (chips won minus `investments[p]`).
#[inline]
pub fn settle_showdown(
    num_players: usize,
    investments: &[f64],
    dead_pot: f64,
    active_mask: u8,
    ranks: &[u32],
    rake_pct: f64,
    rake_cap: f64,
    saw_flop: bool,
) -> [f64; 8] {
    let mut net = [0.0f64; 8];
    let mut total_pot = dead_pot;
    for p in 0..num_players {
        net[p] = -investments[p];
        total_pot += investments[p];
    }

    // Fast path: single surviving player (fold win)
    if active_mask.count_ones() == 1 {
        let winner = active_mask.trailing_zeros() as usize;
        let rake = if saw_flop && rake_pct > 0.0 {
            (total_pot * rake_pct).min(rake_cap)
        } else {
            0.0
        };
        net[winner] += total_pot - rake;
        return net;
    }

    // Collect distinct positive investment caps among active players.
    let mut levels = [0.0f64; 8];
    let mut n_levels = 0usize;
    for p in 0..num_players {
        if (active_mask >> p) & 1 != 0 && investments[p] > 0.0 {
            levels[n_levels] = investments[p];
            n_levels += 1;
        }
    }
    // Sort active investment levels ascending (N <= 8 insertion sort).
    for i in 1..n_levels {
        let key = levels[i];
        let mut j = i;
        while j > 0 && levels[j - 1] > key {
            levels[j] = levels[j - 1];
            j -= 1;
        }
        levels[j] = key;
    }

    // Compute total rake on contested pot (pro-rated across slices so sum(net) == -rake).
    // First determine uncalled excess returned to any single highest active investor.
    let mut won = [0.0f64; 8];
    let mut prev = 0.0f64;

    // Distribute slices (up to 1 main-pot `dead_pot` slice + 8 side-pot investment levels).
    let mut slice_pots = [0.0f64; 9];
    let mut slice_masks = [0u8; 9];
    let mut n_slices = 0usize;

    // Prior-street `dead_pot` is ALWAYS contested by ALL remaining `active_mask` players,
    // including any player who entered the street already all-in (`investments[p] == 0.0`)
    // while deeper players bet into a postflop side pot (`investments[q] > 0.0`).
    if dead_pot > 0.0 {
        slice_pots[0] = dead_pot;
        slice_masks[0] = active_mask;
        n_slices = 1;
    }

    for li in 0..n_levels {
        let cap = levels[li];
        if cap <= prev + 1e-9 {
            continue;
        }
        let mut slice = 0.0f64;
        let mut elig_mask: u8 = 0;
        for p in 0..num_players {
            if investments[p] > prev {
                slice += (investments[p].min(cap)) - prev;
            }
            if (active_mask >> p) & 1 != 0 && investments[p] + 1e-9 >= cap {
                elig_mask |= 1u8 << p;
            }
        }
        if elig_mask.count_ones() == 1 {
            // Uncalled excess bet returned directly, not raked.
            let solo = elig_mask.trailing_zeros() as usize;
            won[solo] += slice;
        } else if slice > 0.0 {
            slice_pots[n_slices] = slice;
            slice_masks[n_slices] = elig_mask;
            n_slices += 1;
        }
        prev = cap;
    }
    // Any chips from folded players above the highest active cap (rare/impossible in legal play,
    // included for safety) go to the highest active tier.
    for p in 0..num_players {
        if investments[p] > prev + 1e-9 && n_slices > 0 {
            slice_pots[n_slices - 1] += investments[p] - prev;
        }
    }
    let contested_pot: f64 = slice_pots[..n_slices].iter().sum();

    let rake = if saw_flop && rake_pct > 0.0 && contested_pot > 0.0 {
        (contested_pot * rake_pct).min(rake_cap)
    } else {
        0.0
    };
    let keep_ratio = if contested_pot > 0.0 {
        (contested_pot - rake) / contested_pot
    } else {
        1.0
    };

    for si in 0..n_slices {
        let elig = slice_masks[si];
        let mut best_rank = 0u32;
        for p in 0..num_players {
            if (elig >> p) & 1 != 0 && ranks[p] > best_rank {
                best_rank = ranks[p];
            }
        }
        let mut winners = 0u32;
        for p in 0..num_players {
            if (elig >> p) & 1 != 0 && ranks[p] == best_rank {
                winners += 1;
            }
        }
        let share = (slice_pots[si] * keep_ratio) / (winners as f64);
        for p in 0..num_players {
            if (elig >> p) & 1 != 0 && ranks[p] == best_rank {
                won[p] += share;
            }
        }
    }

    for p in 0..num_players {
        net[p] += won[p];
    }
    net
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::parse_cards;

    fn eval_str(s: &str) -> u32 {
        let c = parse_cards(s).unwrap();
        assert_eq!(c.len(), 7);
        evaluate7([c[0], c[1], c[2], c[3], c[4], c[5], c[6]])
    }

    #[test]
    fn test_hand_category_ordering() {
        let hc = eval_str("AsKd9c7h4s3d2c");
        let pair = eval_str("AsAd9c7h4s3d2c");
        let two_pair = eval_str("AsAd9c9h4s3d2c");
        let trips = eval_str("AsAdAc9h4s3d2c");
        let wheel = eval_str("As2d3c4h5sKd9c");
        let broadway = eval_str("AsKdQcJhTs3d2c");
        let flush = eval_str("AsKs9s7s4s3d2c");
        let fh = eval_str("AsAdAc9h9s3d2c");
        let quads = eval_str("AsAdAcAh9s3d2c");
        let sf = eval_str("9sTsJsQsKs3d2c");
        let rf = eval_str("TsJsQsKsAs3d2c");

        assert!(hc < pair);
        assert!(pair < two_pair);
        assert!(two_pair < trips);
        assert!(trips < wheel);
        assert!(wheel < broadway);
        assert!(broadway < flush);
        assert!(flush < fh);
        assert!(fh < quads);
        assert!(quads < sf);
        assert!(sf < rf);
    }

    #[test]
    fn test_side_pots_3way() {
        // P0 puts in 100 (best hand), P1 puts in 300 (worst), P2 puts in 300 (second best)
        // Main pot = 300 -> P0 wins 300 (net +200)
        // Side pot = 400 -> P2 wins 400 (net +100)
        // P1 net = -300
        let inv = [100.0, 300.0, 300.0];
        let ranks = [500, 100, 300];
        let net = settle_showdown(3, &inv, 0.0, 0b111, &ranks, 0.0, 0.0, true);
        assert!((net[0] - 200.0).abs() < 1e-6);
        assert!((net[1] + 300.0).abs() < 1e-6);
        assert!((net[2] - 100.0).abs() < 1e-6);
    }

    #[test]
    fn test_side_pots_with_folded_dead_and_tie() {
        // P0 folded after putting in 50; P1 and P2 tied after putting in 100 each; dead = 20.
        // Total pot = 270 -> P1 and P2 split 135 each (net +35), P0 net -50.
        let inv = [50.0, 100.0, 100.0];
        let ranks = [999, 400, 400];
        let net = settle_showdown(3, &inv, 20.0, 0b110, &ranks, 0.0, 0.0, true);
        assert!((net[0] + 50.0).abs() < 1e-6);
        assert!((net[1] - 35.0).abs() < 1e-6);
        assert!((net[2] - 35.0).abs() < 1e-6);
    }

    #[test]
    fn test_side_pots_rake() {
        let inv = [100.0, 100.0];
        let ranks = [500, 400];
        let net = settle_showdown(2, &inv, 0.0, 0b11, &ranks, 0.05, 30.0, true);
        // Pot 200, 5% rake = 10 -> winner nets +90, loser -100.
        assert!((net[0] - 90.0).abs() < 1e-6);
        assert!((net[1] + 100.0).abs() < 1e-6);
    }

    #[test]
    fn test_side_pot_with_preflop_allin_zero_flop_inv() {
        // P0 went all-in preflop (0 postflop inv); dead_pot = 300 (main pot contested by all 3).
        // P1 and P2 bet 200 each on the flop (400 side pot contested only by P1 & P2).
        // P0 has best hand -> wins 300 main pot (net +300); P1 beats P2 -> wins 400 side pot (net +200);
        // P2 loses 200 (net -200). Total net = +300 == dead_pot.
        let inv = [0.0, 200.0, 200.0];
        let ranks = [900, 500, 200];
        let net = settle_showdown(3, &inv, 300.0, 0b111, &ranks, 0.0, 0.0, true);
        assert!((net[0] - 300.0).abs() < 1e-6, "P0 must win preflop main pot: {:?}", net);
        assert!((net[1] - 200.0).abs() < 1e-6, "P1 must win side pot: {:?}", net);
        assert!((net[2] + 200.0).abs() < 1e-6, "P2 must lose side bet: {:?}", net);

        // Now P1 bets 200 on the flop and P2 folds -> P0 & P1 contest 300 main pot, P1's uncalled 200
        // is returned unraked. With 5% rake (cap 50), rake is 5% of 300 = 15 (not 25!).
        let inv_unc = [0.0, 200.0, 0.0];
        let net_unc = settle_showdown(3, &inv_unc, 300.0, 0b011, &ranks, 0.05, 50.0, true);
        assert!((net_unc[0] - 285.0).abs() < 1e-6, "P0 wins raked main pot (285): {:?}", net_unc);
        assert!(net_unc[1].abs() < 1e-6, "P1 uncalled 200 returned unraked (net 0): {:?}", net_unc);
        assert!(net_unc[2].abs() < 1e-6);
    }
}
