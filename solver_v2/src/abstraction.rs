//! Potential-aware & texture/draw/blocker-aware card abstraction with exact lossless suit
//! isomorphism and lock-free caching.
//!
//! - Preflop (street 0): exact 169 starting hand classes (0..168).
//! - Postflop (streets 1..3):
//!   1. Lossless suit isomorphism maps any `(hole[2], board[3..5])` to a unique 42-bit canonical key.
//!   2. `SV2BKT02` (default for new builds):
//!      - Flop & Turn: 16-dim feature vector combining 6-bin river-equity potential EMD histogram,
//!        mean/std equity, made-hand category, flush draw & nut-flush blocker, straight draw & made
//!        straight, board flush/paired/straight textures, board high/overcards, and top-end blocker.
//!      - River: 8-dim k-means clustering over river equity, made-hand tier, nut-flush blocker,
//!        straight/blocker, board flush/paired/straight danger, and kicker rank.
//!      - Exact branch-and-bound nearest-centroid lookup using ascending equity sort order (`~5-10x`
//!        faster than linear scan for 600–1,000+ buckets).
//!   3. `SV2BKT01` (legacy 8-dim Flop/Turn + 1D River equity): 100% backward-compatible on load.
//!   4. Lock-free `AtomicU64` direct-mapped cache packs exact 45-bit canonical tag + 16-bit bucket
//!      ID in one atomic word (zero mutexes, zero hash-collision false hits).

use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cards::{card_rank, card_suit, make_card, preflop_class_169, NUM_PREFLOP_CLASSES};
use crate::eval::evaluate7;
use crate::rng::Rng;

pub const FEAT_DIM: usize = 8;
pub const FEAT_DIM_V2: usize = 16;
pub const RIVER_FEAT_DIM_V2: usize = 8;
const BUCKETS_MAGIC_V1: &[u8; 8] = b"SV2BKT01";
const BUCKETS_MAGIC_V2: &[u8; 8] = b"SV2BKT02";

/// All 10 5-card straight rank bitmasks (bit 0 = 2 .. bit 12 = A; 0x100F = A-2-3-4-5 wheel).
const STRAIGHT_WINDOWS: [u16; 10] = [
    0x100F, 0x001F, 0x003E, 0x007C, 0x00F8, 0x01F0, 0x03E0, 0x07C0, 0x0F80, 0x1F00,
];

/// Canonicalize `(hole, board)` under exact lossless suit isomorphism.
/// Returns `(canonical_key_42bits, canonical_hole, canonical_board_len, canonical_board)`.
///
/// Two `(hole, board)` tuples are suit-isomorphic iff they produce the exact same `u64` key.
#[inline]
pub fn canonicalize(hole: [u8; 2], board: &[u8]) -> (u64, [u8; 2], [u8; 5]) {
    let mut b_mask = [0u16; 4];
    let mut h_mask = [0u16; 4];
    for &c in board {
        b_mask[card_suit(c) as usize] |= 1u16 << card_rank(c);
    }
    for &c in &hole {
        h_mask[card_suit(c) as usize] |= 1u16 << card_rank(c);
    }

    // Score each suit by (board_rank_mask << 13) | hole_rank_mask and sort descending.
    let mut order = [0u8, 1, 2, 3];
    let scores = [
        ((b_mask[0] as u32) << 13) | (h_mask[0] as u32),
        ((b_mask[1] as u32) << 13) | (h_mask[1] as u32),
        ((b_mask[2] as u32) << 13) | (h_mask[2] as u32),
        ((b_mask[3] as u32) << 13) | (h_mask[3] as u32),
    ];
    // 4-element sorting network (descending by score).
    macro_rules! cmp_swap {
        ($i:expr, $j:expr) => {
            if scores[order[$i] as usize] < scores[order[$j] as usize] {
                order.swap($i, $j);
            }
        };
    }
    cmp_swap!(0, 1);
    cmp_swap!(2, 3);
    cmp_swap!(0, 2);
    cmp_swap!(1, 3);
    cmp_swap!(1, 2);

    let mut inv = [0u8; 4];
    for new_s in 0..4u8 {
        inv[order[new_s as usize] as usize] = new_s;
    }

    let mut ch = [
        make_card(card_rank(hole[0]), inv[card_suit(hole[0]) as usize]),
        make_card(card_rank(hole[1]), inv[card_suit(hole[1]) as usize]),
    ];
    if ch[0] > ch[1] {
        ch.swap(0, 1);
    }

    let n = board.len();
    let mut cb = [0u8; 5];
    for i in 0..n {
        let c = board[i];
        cb[i] = make_card(card_rank(c), inv[card_suit(c) as usize]);
    }
    // Insertion sort canonical board ascending (n <= 5).
    for i in 1..n {
        let k = cb[i];
        let mut j = i;
        while j > 0 && cb[j - 1] > k {
            cb[j] = cb[j - 1];
            j -= 1;
        }
        cb[j] = k;
    }

    // Pack into 42-bit key (6 bits per card).
    let mut key: u64 = (ch[0] as u64) | ((ch[1] as u64) << 6);
    for i in 0..n {
        key |= (cb[i] as u64) << (12 + 6 * i);
    }
    (key, ch, cb)
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Compute deterministic river hand strength in [0, 1] for a canonical (hole, 5-card board).
/// Uses `n_opp` deterministic opponent hands seeded strictly from `canon_key`, guaranteeing
/// identical output for all suit-isomorphic hands.
#[inline]
pub fn river_equity(canon_key: u64, ch: [u8; 2], cb: [u8; 5], n_opp: usize) -> f32 {
    let hero_score = evaluate7([ch[0], ch[1], cb[0], cb[1], cb[2], cb[3], cb[4]]);
    let dead_mask: u64 = (1u64 << ch[0])
        | (1u64 << ch[1])
        | (1u64 << cb[0])
        | (1u64 << cb[1])
        | (1u64 << cb[2])
        | (1u64 << cb[3])
        | (1u64 << cb[4]);

    let mut avail = [0u8; 45];
    let mut na = 0usize;
    for c in 0..52u8 {
        if (dead_mask >> c) & 1 == 0 {
            avail[na] = c;
            na += 1;
        }
    }

    // Fast exact evaluation if n_opp >= 990, otherwise deterministic stratified sample.
    if n_opp >= 990 {
        let mut wins = 0u32;
        let mut ties = 0u32;
        for i in 0..na {
            let o1 = avail[i];
            for j in (i + 1)..na {
                let s = evaluate7([o1, avail[j], cb[0], cb[1], cb[2], cb[3], cb[4]]);
                if hero_score > s {
                    wins += 1;
                } else if hero_score == s {
                    ties += 1;
                }
            }
        }
        return (wins as f32 + 0.5 * ties as f32) / 990.0;
    }

    let mut rng = Rng::seed_from_u64(mix64(canon_key ^ 0x517cc1b727220a95));
    let mut wins = 0u32;
    let mut ties = 0u32;
    for _ in 0..n_opp {
        let i = rng.gen_range_usize(na);
        let mut j = rng.gen_range_usize(na - 1);
        if j >= i {
            j += 1;
        }
        let s = evaluate7([avail[i], avail[j], cb[0], cb[1], cb[2], cb[3], cb[4]]);
        if hero_score > s {
            wins += 1;
        } else if hero_score == s {
            ties += 1;
        }
    }
    (wins as f32 + 0.5 * ties as f32) / (n_opp as f32)
}

/// Potential-aware 8-dim equity-transition histogram for a canonical Flop (3 cards) or Turn (4 cards):
///   dims 0..6: probability mass in river-equity bins [0..0.15, 0.15..0.35, 0.35..0.55, 0.55..0.75, 0.75..0.90, 0.90..1.0]
///   dim 6:     mean river equity
///   dim 7:     std dev of river equity across runouts (separates made hands from draws)
pub fn potential_features(
    canon_key: u64,
    ch: [u8; 2],
    cb: &[u8],
    n_runouts: usize,
    n_opp_per_runout: usize,
) -> [f32; FEAT_DIM] {
    let mut dead_mask: u64 = (1u64 << ch[0]) | (1u64 << ch[1]);
    for &c in cb {
        dead_mask |= 1u64 << c;
    }
    let mut avail = [0u8; 47];
    let mut na = 0usize;
    for c in 0..52u8 {
        if (dead_mask >> c) & 1 == 0 {
            avail[na] = c;
            na += 1;
        }
    }

    let mut rng = Rng::seed_from_u64(mix64(canon_key ^ 0xa24baed4963ee407));
    let mut bins = [0.0f32; 6];
    let mut sum = 0.0f32;
    let mut sum_sq = 0.0f32;
    let is_turn = cb.len() == 4;
    let actual_runouts = if is_turn && n_runouts >= na { na } else { n_runouts };

    for r_idx in 0..actual_runouts {
        let (r1, r2) = if is_turn {
            let rv = if actual_runouts == na {
                avail[r_idx]
            } else {
                avail[rng.gen_range_usize(na)]
            };
            (cb[3], rv)
        } else {
            let i = rng.gen_range_usize(na);
            let mut j = rng.gen_range_usize(na - 1);
            if j >= i {
                j += 1;
            }
            (avail[i], avail[j])
        };

        let board5 = [cb[0], cb[1], cb[2], r1, r2];
        let hero_s = evaluate7([ch[0], ch[1], board5[0], board5[1], board5[2], board5[3], board5[4]]);
        let mut wins = 0u32;
        let mut ties = 0u32;
        let mut done = 0usize;
        while done < n_opp_per_runout {
            let o1 = avail[rng.gen_range_usize(na)];
            if o1 == r1 || o1 == r2 {
                continue;
            }
            let o2 = avail[rng.gen_range_usize(na)];
            if o2 == o1 || o2 == r1 || o2 == r2 {
                continue;
            }
            let opp_s = evaluate7([o1, o2, board5[0], board5[1], board5[2], board5[3], board5[4]]);
            if hero_s > opp_s {
                wins += 1;
            } else if hero_s == opp_s {
                ties += 1;
            }
            done += 1;
        }
        let eq = (wins as f32 + 0.5 * ties as f32) / (n_opp_per_runout as f32);
        let b = if eq < 0.15 {
            0
        } else if eq < 0.35 {
            1
        } else if eq < 0.55 {
            2
        } else if eq < 0.75 {
            3
        } else if eq < 0.90 {
            4
        } else {
            5
        };
        bins[b] += 1.0;
        sum += eq;
        sum_sq += eq * eq;
    }

    let inv = 1.0 / (actual_runouts as f32);
    let mean = sum * inv;
    let var = (sum_sq * inv - mean * mean).max(0.0);
    let mut feat = [0.0f32; FEAT_DIM];
    for i in 0..6 {
        feat[i] = bins[i] * inv;
    }
    feat[6] = mean;
    feat[7] = var.sqrt();
    feat
}

#[inline]
fn dist_sq(a: &[f32; FEAT_DIM], b: &[f32; FEAT_DIM]) -> f32 {
    // Weighted L2 emphasizing mean equity + equity distribution histogram (EMD-like via CDF).
    // Compute CDF difference on bins 0..6 (exact 1D Earth Mover's Distance on the 6 strength bins!)
    let mut cdf_a = 0.0f32;
    let mut cdf_b = 0.0f32;
    let mut emd_sq = 0.0f32;
    for i in 0..6 {
        cdf_a += a[i];
        cdf_b += b[i];
        let d = cdf_a - cdf_b;
        emd_sq += d * d;
    }
    let dm = a[6] - b[6];
    let ds = a[7] - b[7];
    emd_sq + 4.0 * dm * dm + 1.5 * ds * ds
}

/// Strictly suit-isomorphic board-texture, draw, made-hand, and nut-blocker features.
/// Returns `(made_cat, flush_feat, straight_feat, b_flush_tex, b_pair_tex, b_str_tex, b_hi_over, top_blk)`.
#[inline]
pub fn texture_draw_blocker_features(ch: [u8; 2], cb: &[u8]) -> [f32; 8] {
    let blen = cb.len();
    let mut b_rank_cnt = [0u8; 13];
    let mut c_rank_cnt = [0u8; 13];
    let mut b_suit_cnt = [0u8; 4];
    let mut h_suit_cnt = [0u8; 4];
    let mut b_suit_rmask = [0u16; 4];
    let mut h_suit_max_r = [-1i8; 4];
    let mut b_rmask = 0u16;
    let mut max_b_rank = 0u8;
    let mut min_b_rank = 12u8;

    for &c in cb {
        let r = card_rank(c);
        let s = card_suit(c) as usize;
        b_rank_cnt[r as usize] += 1;
        c_rank_cnt[r as usize] += 1;
        b_suit_cnt[s] += 1;
        b_suit_rmask[s] |= 1u16 << r;
        b_rmask |= 1u16 << r;
        if r > max_b_rank {
            max_b_rank = r;
        }
        if r < min_b_rank {
            min_b_rank = r;
        }
    }

    let hr0 = card_rank(ch[0]);
    let hr1 = card_rank(ch[1]);
    let hs0 = card_suit(ch[0]) as usize;
    let hs1 = card_suit(ch[1]) as usize;
    c_rank_cnt[hr0 as usize] += 1;
    c_rank_cnt[hr1 as usize] += 1;
    h_suit_cnt[hs0] += 1;
    h_suit_cnt[hs1] += 1;
    if hr0 as i8 > h_suit_max_r[hs0] {
        h_suit_max_r[hs0] = hr0 as i8;
    }
    if hr1 as i8 > h_suit_max_r[hs1] {
        h_suit_max_r[hs1] = hr1 as i8;
    }
    let h_rmask = (1u16 << hr0) | (1u16 << hr1);
    let comb_rmask = b_rmask | h_rmask;

    // 1. Board flush texture (strictly suit-isomorphic: max count across suits)
    let max_b_suit = *b_suit_cnt.iter().max().unwrap_or(&0);
    let b_flush_tex = if blen < 5 {
        match max_b_suit {
            0 | 1 => 0.0,
            2 => 0.33,
            3 => 0.72,
            _ => 1.0,
        }
    } else {
        match max_b_suit {
            0..=2 => 0.0,
            3 => 0.55,
            4 => 0.90,
            _ => 1.0,
        }
    };

    // 2. Board paired texture
    let mut b_pairs = 0u8;
    let mut b_trips_plus = false;
    for &cnt in &b_rank_cnt {
        if cnt >= 3 {
            b_trips_plus = true;
        } else if cnt == 2 {
            b_pairs += 1;
        }
    }
    let b_pair_tex = if b_trips_plus {
        1.0
    } else if b_pairs >= 2 {
        0.82
    } else if b_pairs == 1 {
        0.52
    } else {
        0.0
    };

    // 3. Board straight connectivity (max board cards in any 5-rank straight window)
    let mut max_b_win = 0u32;
    let mut hero_has_straight = false;
    let mut hero_blocks_str_win = false;
    for &w in &STRAIGHT_WINDOWS {
        let bw = (b_rmask & w).count_ones();
        if bw > max_b_win {
            max_b_win = bw;
        }
        let cw = (comb_rmask & w).count_ones();
        if cw == 5 && bw < 5 {
            hero_has_straight = true;
        }
        if bw >= 3 && (h_rmask & (w & !b_rmask)) != 0 {
            hero_blocks_str_win = true;
        }
    }
    let b_str_tex = if blen < 5 {
        match max_b_win {
            0..=2 => 0.0,
            3 => 0.45,
            _ => 1.0,
        }
    } else {
        match max_b_win {
            0..=2 => 0.0,
            3 => 0.40,
            4 => 0.85,
            _ => 1.0,
        }
    };

    // 4. Flush made / draw / nut-flush blocker (max across suits -> 100% suit-isomorphic)
    let mut flush_feat = 0.0f32;
    let mut hero_has_flush = false;
    for s in 0..4 {
        let bc = b_suit_cnt[s];
        let hc = h_suit_cnt[s];
        if hc == 0 {
            continue;
        }
        let tot = bc + hc;
        let bsm = b_suit_rmask[s];
        let mut nut_missing = -1i8;
        let mut second_missing = -1i8;
        for r in (0..13i8).rev() {
            if ((bsm >> (r as u16)) & 1) == 0 {
                if nut_missing < 0 {
                    nut_missing = r;
                } else {
                    second_missing = r;
                    break;
                }
            }
        }
        let hmax = h_suit_max_r[s];
        let val = if tot >= 5 {
            hero_has_flush = true;
            if hmax == nut_missing { 1.00 } else { 0.82 }
        } else if blen < 5 && tot == 4 {
            if hmax == nut_missing { 0.75 } else { 0.55 }
        } else if bc >= 3 {
            if hmax == nut_missing {
                0.52
            } else if hmax == second_missing {
                0.28
            } else {
                0.10
            }
        } else if blen == 3 && tot == 3 {
            if hmax == nut_missing { 0.22 } else { 0.14 }
        } else {
            0.0
        };
        if val > flush_feat {
            flush_feat = val;
        }
    }

    // 5. Straight made / OESD / gutshot / River blocker
    let straight_feat = if hero_has_straight {
        1.0
    } else if blen < 5 {
        let mut out_ranks = 0u32;
        for r in 0..13u16 {
            if ((comb_rmask >> r) & 1) != 0 {
                continue;
            }
            let test_m = comb_rmask | (1u16 << r);
            let test_b = b_rmask | (1u16 << r);
            let mut completes = false;
            for &w in &STRAIGHT_WINDOWS {
                if (test_m & w).count_ones() == 5 && (test_b & w).count_ones() < 5 {
                    completes = true;
                    break;
                }
            }
            if completes {
                out_ranks += 1;
            }
        }
        if out_ranks >= 2 {
            0.72
        } else if out_ranks == 1 {
            0.38
        } else {
            0.0
        }
    } else if hero_blocks_str_win {
        0.48
    } else {
        0.0
    };

    // 6. Made-hand category (strictly distinguishing hero-improved hands from board pairs!)
    let mut c_quads = false;
    let mut c_trips = 0u8;
    let mut c_pairs = 0u8;
    let mut hero_quads = false;
    let mut hero_trips = false;
    let mut hero_pair_ranks = 0u8;
    let mut hero_best_pair_rank = -1i8;
    for r in 0..13usize {
        let cnt = c_rank_cnt[r];
        let bcnt = b_rank_cnt[r];
        let h_in = cnt > bcnt;
        if cnt >= 4 {
            c_quads = true;
            if h_in {
                hero_quads = true;
            }
        } else if cnt == 3 {
            c_trips += 1;
            if h_in {
                hero_trips = true;
            }
        } else if cnt == 2 {
            c_pairs += 1;
            if h_in {
                hero_pair_ranks += 1;
                hero_best_pair_rank = r as i8;
            }
        }
    }
    let hero_fh = (c_trips >= 2 && hero_trips)
        || (c_trips >= 1 && c_pairs >= 1 && (hero_trips || hero_pair_ranks >= 1));
    let made_cat = if hero_quads || hero_fh || (hero_has_flush && hero_has_straight) {
        1.00
    } else if hero_has_flush || hero_has_straight {
        0.90
    } else if hero_trips {
        0.82
    } else if hero_pair_ranks >= 2 {
        0.74
    } else if hero_pair_ranks == 1 {
        let pr = hero_best_pair_rank as u8;
        if hr0 == hr1 && pr > max_b_rank {
            0.62 // overpair
        } else if pr >= max_b_rank {
            0.52 // top pair (or paired top board card)
        } else if hr0 == hr1 && pr < min_b_rank {
            0.20 // underpair
        } else if pr <= min_b_rank {
            0.24 // bottom pair
        } else {
            0.36 // middle pair
        }
    } else if c_quads {
        0.12
    } else {
        // High card (distinguish Ace-high slightly from low air)
        if hr0.max(hr1) == 12 { 0.08 } else { 0.0 }
    };

    // 7. Board high-card + hero overcards relation
    let overcards = ((hr0 > max_b_rank) as u8) + ((hr1 > max_b_rank) as u8);
    let b_hi_over = 0.5 * (max_b_rank as f32 / 12.0) + 0.5 * (overcards as f32 / 2.0);

    // 8. Top-end blocker / kicker rank
    let hi_hole = hr0.max(hr1) as f32 / 12.0;
    let blocks_top = (hr0 == max_b_rank || hr1 == max_b_rank || hr0 == 12 || hr1 == 12) as u8;
    let top_blk = 0.65 * hi_hole + 0.35 * (blocks_top as f32);

    [
        made_cat,
        flush_feat,
        straight_feat,
        b_flush_tex,
        b_pair_tex,
        b_str_tex,
        b_hi_over,
        top_blk,
    ]
}

/// 16-dim texture + draw + blocker + potential-aware feature vector for Flop/Turn (`SV2BKT02`).
pub fn potential_features_v2(
    canon_key: u64,
    ch: [u8; 2],
    cb: &[u8],
    n_runouts: usize,
    n_opp_per_runout: usize,
) -> [f32; FEAT_DIM_V2] {
    let base = potential_features(canon_key, ch, cb, n_runouts, n_opp_per_runout);
    let tex = texture_draw_blocker_features(ch, cb);
    let mut f = [0.0f32; FEAT_DIM_V2];
    f[..8].copy_from_slice(&base);
    f[8..16].copy_from_slice(&tex);
    f
}

/// 8-dim texture + blocker + equity feature vector for River (`SV2BKT02`).
pub fn river_features_v2(canon_key: u64, ch: [u8; 2], cb: [u8; 5], n_opp: usize) -> [f32; RIVER_FEAT_DIM_V2] {
    let eq = river_equity(canon_key, ch, cb, n_opp);
    let tex = texture_draw_blocker_features(ch, &cb);
    let hi_hole = card_rank(ch[0]).max(card_rank(ch[1])) as f32 / 12.0;
    [
        eq,     // 0: river equity (primary sort key)
        tex[0], // 1: made_hand_cat
        tex[1], // 2: flush / nut-flush blocker
        tex[2], // 3: straight / nut-straight blocker
        tex[3], // 4: board flush danger
        tex[4], // 5: board paired danger
        tex[5], // 6: board straight danger
        hi_hole, // 7: highest hole kicker/showdown rank
    ]
}

const V2_PRIMARY_WEIGHT: f32 = 4.0;
const RIVER_V2_PRIMARY_WEIGHT: f32 = 6.0;

#[inline]
fn dist_sq_v2(a: &[f32; FEAT_DIM_V2], b: &[f32; FEAT_DIM_V2]) -> f32 {
    let mut cdf_a = 0.0f32;
    let mut cdf_b = 0.0f32;
    let mut emd_sq = 0.0f32;
    for i in 0..6 {
        cdf_a += a[i];
        cdf_b += b[i];
        let d = cdf_a - cdf_b;
        emd_sq += d * d;
    }
    let dm = a[6] - b[6];
    let ds = a[7] - b[7];
    let d8 = a[8] - b[8];
    let d9 = a[9] - b[9];
    let d10 = a[10] - b[10];
    let d11 = a[11] - b[11];
    let d12 = a[12] - b[12];
    let d13 = a[13] - b[13];
    let d14 = a[14] - b[14];
    let d15 = a[15] - b[15];
    emd_sq
        + V2_PRIMARY_WEIGHT * dm * dm
        + 1.50 * ds * ds
        + 0.90 * d8 * d8
        + 0.95 * d9 * d9
        + 0.80 * d10 * d10
        + 0.65 * d11 * d11
        + 0.65 * d12 * d12
        + 0.70 * d13 * d13
        + 0.45 * d14 * d14
        + 0.50 * d15 * d15
}

#[inline]
fn dist_sq_river_v2(a: &[f32; RIVER_FEAT_DIM_V2], b: &[f32; RIVER_FEAT_DIM_V2]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    let d3 = a[3] - b[3];
    let d4 = a[4] - b[4];
    let d5 = a[5] - b[5];
    let d6 = a[6] - b[6];
    let d7 = a[7] - b[7];
    RIVER_V2_PRIMARY_WEIGHT * d0 * d0
        + 0.90 * d1 * d1
        + 0.95 * d2 * d2
        + 0.80 * d3 * d3
        + 0.65 * d4 * d4
        + 0.65 * d5 * d5
        + 0.70 * d6 * d6
        + 0.40 * d7 * d7
}

/// Exact branch-and-bound nearest centroid search on centroids sorted ascending by `c[KEY_DIM]`.
/// Because `KEY_WEIGHT * (f[KEY_DIM] - c[KEY_DIM])^2` is a non-negative lower bound on `dist_fn`,
/// scanning outward from `partition_point` and breaking as soon as the lower bound `>= best_d`
/// is 100% mathematically identical to an exhaustive scan while visiting ~5–10x fewer centroids.
#[inline]
fn nearest_sorted_generic<const D: usize, F>(
    centroids: &[[f32; D]],
    feat: &[f32; D],
    key_dim: usize,
    key_weight: f32,
    dist_fn: F,
) -> usize
where
    F: Fn(&[f32; D], &[f32; D]) -> f32,
{
    let k = centroids.len();
    if k <= 1 {
        return 0;
    }
    let key = feat[key_dim];
    let pos = centroids.partition_point(|c| c[key_dim] < key);
    let mut best_c = pos.min(k - 1);
    let mut best_d = dist_fn(feat, &centroids[best_c]);
    if pos > 0 {
        let d_left = dist_fn(feat, &centroids[pos - 1]);
        if d_left < best_d {
            best_d = d_left;
            best_c = pos - 1;
        }
    }
    // Scan right from pos + 1
    let mut hi = pos + 1;
    while hi < k {
        let dk = centroids[hi][key_dim] - key;
        if key_weight * dk * dk >= best_d {
            break;
        }
        let d = dist_fn(feat, &centroids[hi]);
        if d < best_d {
            best_d = d;
            best_c = hi;
        }
        hi += 1;
    }
    // Scan left from pos - 2
    if pos >= 2 {
        let mut lo = pos - 2;
        loop {
            let dk = key - centroids[lo][key_dim];
            if key_weight * dk * dk >= best_d {
                break;
            }
            let d = dist_fn(feat, &centroids[lo]);
            if d < best_d {
                best_d = d;
                best_c = lo;
            }
            if lo == 0 {
                break;
            }
            lo -= 1;
        }
    }
    best_c
}

/// Parallel k-means++ clustering generic over feature dimension `D` and exact distance `dist_fn`.
/// Sorts centroids ascending by `key_dim` each iteration so assignment uses exact branch-and-bound.
fn kmeans_cluster_generic<const D: usize, F>(
    data: &[[f32; D]],
    k: usize,
    iters: usize,
    seed: u64,
    num_threads: usize,
    key_dim: usize,
    key_weight: f32,
    dist_fn: F,
) -> Vec<[f32; D]>
where
    F: Fn(&[f32; D], &[f32; D]) -> f32 + Sync,
{
    let n = data.len();
    assert!(n >= k && k > 0, "need at least k samples for k-means");
    let mut rng = Rng::seed_from_u64(seed);
    let mut centroids = Vec::with_capacity(k);

    // k-means++ initialization
    centroids.push(data[rng.gen_range_usize(n)]);
    let mut min_d = vec![f32::MAX; n];
    for c_idx in 1..k {
        let last = centroids[c_idx - 1];
        let mut total = 0.0f64;
        for i in 0..n {
            let d = dist_fn(&data[i], &last);
            if d < min_d[i] {
                min_d[i] = d;
            }
            total += min_d[i] as f64;
        }
        let target = rng.next_f64() * total;
        let mut acc = 0.0f64;
        let mut pick = n - 1;
        for i in 0..n {
            acc += min_d[i] as f64;
            if acc >= target {
                pick = i;
                break;
            }
        }
        centroids.push(data[pick]);
    }
    centroids.sort_by(|a, b| {
        a[key_dim]
            .partial_cmp(&b[key_dim])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let nt = num_threads.max(1);
    let dist_ref = &dist_fn;
    for _ in 0..iters {
        let chunk_size = (n + nt - 1) / nt;
        let partials: Vec<(Vec<[f64; D]>, Vec<u32>)> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk in data.chunks(chunk_size) {
                let c_ref = &centroids;
                handles.push(s.spawn(move || {
                    let mut sums = vec![[0.0f64; D]; k];
                    let mut counts = vec![0u32; k];
                    for pt in chunk {
                        let best_c =
                            nearest_sorted_generic(c_ref, pt, key_dim, key_weight, dist_ref);
                        counts[best_c] += 1;
                        for d in 0..D {
                            sums[best_c][d] += pt[d] as f64;
                        }
                    }
                    (sums, counts)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut sums = vec![[0.0f64; D]; k];
        let mut counts = vec![0u32; k];
        for (ps, pc) in partials {
            for ci in 0..k {
                counts[ci] += pc[ci];
                for d in 0..D {
                    sums[ci][d] += ps[ci][d];
                }
            }
        }
        for ci in 0..k {
            if counts[ci] > 0 {
                let inv = 1.0 / (counts[ci] as f64);
                for d in 0..D {
                    centroids[ci][d] = (sums[ci][d] * inv) as f32;
                }
            } else {
                centroids[ci] = data[rng.gen_range_usize(n)];
            }
        }
        centroids.sort_by(|a, b| {
            a[key_dim]
                .partial_cmp(&b[key_dim])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    centroids
}

/// Lock-free collision-free direct-mapped cache packing (exact_45bit_tag << 16) | bucket_u16.
struct BucketCache {
    slots: Vec<AtomicU64>,
    mask: usize,
}

impl BucketCache {
    fn new(pow2_slots: usize) -> Self {
        assert!(pow2_slots.is_power_of_two());
        let mut slots = Vec::with_capacity(pow2_slots);
        for _ in 0..pow2_slots {
            slots.push(AtomicU64::new(0));
        }
        Self {
            slots,
            mask: pow2_slots - 1,
        }
    }

    #[inline(always)]
    fn make_tag(street: u8, canon_key: u64) -> u64 {
        // Bit 44 = valid flag (1), bits 42..44 = street (1..3), bits 0..42 = exact canonical key
        (1u64 << 44) | ((street as u64) << 42) | canon_key
    }

    #[inline(always)]
    fn get(&self, street: u8, canon_key: u64) -> Option<u16> {
        let tag = Self::make_tag(street, canon_key);
        let idx = (mix64(tag) as usize) & self.mask;
        let word = self.slots[idx].load(Ordering::Relaxed);
        if (word >> 16) == tag {
            Some((word & 0xFFFF) as u16)
        } else {
            None
        }
    }

    #[inline(always)]
    fn put(&self, street: u8, canon_key: u64, bucket: u16) {
        let tag = Self::make_tag(street, canon_key);
        let idx = (mix64(tag) as usize) & self.mask;
        let word = (tag << 16) | (bucket as u64);
        self.slots[idx].store(word, Ordering::Relaxed);
    }
}

pub struct CardAbstraction {
    /// Abstraction version: `1` = legacy `SV2BKT01` (8D flop/turn + 1D river),
    /// `2` = texture/draw/blocker-aware `SV2BKT02` (16D flop/turn + 8D river k-means).
    pub version: u8,
    pub flop_buckets: usize,
    pub turn_buckets: usize,
    pub river_buckets: usize,
    flop_centroids_v1: Vec<[f32; FEAT_DIM]>,
    turn_centroids_v1: Vec<[f32; FEAT_DIM]>,
    flop_centroids_v2: Vec<[f32; FEAT_DIM_V2]>,
    turn_centroids_v2: Vec<[f32; FEAT_DIM_V2]>,
    river_centroids_v2: Vec<[f32; RIVER_FEAT_DIM_V2]>,
    flop_cache: BucketCache,
    turn_cache: BucketCache,
    river_cache: BucketCache,
}

impl CardAbstraction {
    /// Build a new `SV2BKT02` texture/draw/blocker-aware card abstraction by sampling canonical
    /// flop, turn, and river boards and running parallel k-means++ clustering.
    pub fn build(
        flop_buckets: usize,
        turn_buckets: usize,
        river_buckets: usize,
        samples_per_street: usize,
        kmeans_iters: usize,
        seed: u64,
        num_threads: usize,
    ) -> Self {
        crate::eval::init_tables();
        let nt = num_threads.max(1);

        let sample_ft = |board_len: usize, runouts: usize, opps: usize, s_seed: u64| {
            let per_t = (samples_per_street + nt - 1) / nt;
            let parts: Vec<Vec<[f32; FEAT_DIM_V2]>> = std::thread::scope(|s| {
                let mut handles = Vec::new();
                for tid in 0..nt {
                    handles.push(s.spawn(move || {
                        let mut rng =
                            Rng::seed_from_u64(s_seed ^ ((tid as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)));
                        let mut out = Vec::with_capacity(per_t);
                        let mut cards = [0u8; 7];
                        for _ in 0..per_t {
                            rng.deal_cards(&mut cards[..(2 + board_len)]);
                            let hole = [cards[0], cards[1]];
                            let board = &cards[2..(2 + board_len)];
                            let (key, ch, cb) = canonicalize(hole, board);
                            out.push(potential_features_v2(
                                key,
                                ch,
                                &cb[..board_len],
                                runouts,
                                opps,
                            ));
                        }
                        out
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut all = Vec::with_capacity(samples_per_street);
            for p in parts {
                all.extend(p);
            }
            all.truncate(samples_per_street);
            all
        };

        let sample_river = |opps: usize, s_seed: u64| {
            let per_t = (samples_per_street + nt - 1) / nt;
            let parts: Vec<Vec<[f32; RIVER_FEAT_DIM_V2]>> = std::thread::scope(|s| {
                let mut handles = Vec::new();
                for tid in 0..nt {
                    handles.push(s.spawn(move || {
                        let mut rng =
                            Rng::seed_from_u64(s_seed ^ ((tid as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)));
                        let mut out = Vec::with_capacity(per_t);
                        let mut cards = [0u8; 7];
                        for _ in 0..per_t {
                            rng.deal_cards(&mut cards[..7]);
                            let hole = [cards[0], cards[1]];
                            let board = &cards[2..7];
                            let (key, ch, cb) = canonicalize(hole, board);
                            out.push(river_features_v2(key, ch, cb, opps));
                        }
                        out
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut all = Vec::with_capacity(samples_per_street);
            for p in parts {
                all.extend(p);
            }
            all.truncate(samples_per_street);
            all
        };

        let flop_feats = sample_ft(3, 20, 12, seed ^ 0x1111);
        let flop_centroids = kmeans_cluster_generic(
            &flop_feats,
            flop_buckets,
            kmeans_iters,
            seed ^ 0x2222,
            nt,
            6,
            V2_PRIMARY_WEIGHT,
            dist_sq_v2,
        );

        let turn_feats = sample_ft(4, 20, 14, seed ^ 0x3333);
        let turn_centroids = kmeans_cluster_generic(
            &turn_feats,
            turn_buckets,
            kmeans_iters,
            seed ^ 0x4444,
            nt,
            6,
            V2_PRIMARY_WEIGHT,
            dist_sq_v2,
        );

        let river_feats = sample_river(64, seed ^ 0x5555);
        let river_centroids = kmeans_cluster_generic(
            &river_feats,
            river_buckets,
            kmeans_iters,
            seed ^ 0x6666,
            nt,
            0,
            RIVER_V2_PRIMARY_WEIGHT,
            dist_sq_river_v2,
        );

        Self::from_centroids_v2(flop_centroids, turn_centroids, river_centroids)
    }

    pub fn from_centroids(
        flop_centroids: Vec<[f32; FEAT_DIM]>,
        turn_centroids: Vec<[f32; FEAT_DIM]>,
        river_buckets: usize,
    ) -> Self {
        Self {
            version: 1,
            flop_buckets: flop_centroids.len(),
            turn_buckets: turn_centroids.len(),
            river_buckets,
            flop_centroids_v1: flop_centroids,
            turn_centroids_v1: turn_centroids,
            flop_centroids_v2: Vec::new(),
            turn_centroids_v2: Vec::new(),
            river_centroids_v2: Vec::new(),
            flop_cache: BucketCache::new(1 << 21),
            turn_cache: BucketCache::new(1 << 22),
            river_cache: BucketCache::new(1 << 21),
        }
    }

    pub fn from_centroids_v2(
        flop_centroids: Vec<[f32; FEAT_DIM_V2]>,
        turn_centroids: Vec<[f32; FEAT_DIM_V2]>,
        river_centroids: Vec<[f32; RIVER_FEAT_DIM_V2]>,
    ) -> Self {
        Self {
            version: 2,
            flop_buckets: flop_centroids.len(),
            turn_buckets: turn_centroids.len(),
            river_buckets: river_centroids.len(),
            flop_centroids_v1: Vec::new(),
            turn_centroids_v1: Vec::new(),
            flop_centroids_v2: flop_centroids,
            turn_centroids_v2: turn_centroids,
            river_centroids_v2: river_centroids,
            flop_cache: BucketCache::new(1 << 21),
            turn_cache: BucketCache::new(1 << 22),
            river_cache: BucketCache::new(1 << 21),
        }
    }

    /// Clone centroids & version metadata with fresh lock-free lookup caches (zero disk I/O).
    pub fn clone_fresh_caches(&self) -> Self {
        Self {
            version: self.version,
            flop_buckets: self.flop_buckets,
            turn_buckets: self.turn_buckets,
            river_buckets: self.river_buckets,
            flop_centroids_v1: self.flop_centroids_v1.clone(),
            turn_centroids_v1: self.turn_centroids_v1.clone(),
            flop_centroids_v2: self.flop_centroids_v2.clone(),
            turn_centroids_v2: self.turn_centroids_v2.clone(),
            river_centroids_v2: self.river_centroids_v2.clone(),
            flop_cache: BucketCache::new(1 << 21),
            turn_cache: BucketCache::new(1 << 22),
            river_cache: BucketCache::new(1 << 21),
        }
    }

    /// Lightweight built-in abstraction (no clustering wait; great for unit tests & smoke runs).
    pub fn fast_default(flop_buckets: usize, turn_buckets: usize, river_buckets: usize) -> Self {
        let make_linear = |k: usize| -> Vec<[f32; FEAT_DIM]> {
            let mut v = Vec::with_capacity(k);
            for i in 0..k {
                let eq = (i as f32 + 0.5) / (k as f32);
                let mut f = [0.0f32; FEAT_DIM];
                let bin = ((eq * 6.0) as usize).min(5);
                f[bin] = 1.0;
                f[6] = eq;
                f[7] = 0.15;
                v.push(f);
            }
            v
        };
        Self::from_centroids(
            make_linear(flop_buckets),
            make_linear(turn_buckets),
            river_buckets,
        )
    }

    #[inline]
    pub fn num_buckets(&self, street: usize) -> usize {
        match street {
            0 => NUM_PREFLOP_CLASSES,
            1 => self.flop_buckets,
            2 => self.turn_buckets,
            3 => self.river_buckets,
            _ => unreachable!(),
        }
    }

    #[inline]
    fn nearest_v1(centroids: &[[f32; FEAT_DIM]], feat: &[f32; FEAT_DIM]) -> u16 {
        nearest_sorted_generic(centroids, feat, 6, 4.0, dist_sq) as u16
    }

    #[inline]
    fn nearest_v2(centroids: &[[f32; FEAT_DIM_V2]], feat: &[f32; FEAT_DIM_V2]) -> u16 {
        nearest_sorted_generic(centroids, feat, 6, V2_PRIMARY_WEIGHT, dist_sq_v2) as u16
    }

    #[inline]
    fn nearest_river_v2(
        centroids: &[[f32; RIVER_FEAT_DIM_V2]],
        feat: &[f32; RIVER_FEAT_DIM_V2],
    ) -> u16 {
        nearest_sorted_generic(centroids, feat, 0, RIVER_V2_PRIMARY_WEIGHT, dist_sq_river_v2) as u16
    }

    /// Return bucket ID for `(hole, board)` on `street` (`0=preflop, 1=flop, 2=turn, 3=river`).
    #[inline]
    pub fn bucket(&self, street: usize, hole: [u8; 2], board: &[u8]) -> u16 {
        match street {
            0 => preflop_class_169(hole[0], hole[1]) as u16,
            1 => {
                debug_assert!(board.len() >= 3);
                let (key, ch, cb) = canonicalize(hole, &board[..3]);
                if let Some(b) = self.flop_cache.get(1, key) {
                    return b;
                }
                let b = if self.version >= 2 {
                    let feat = potential_features_v2(key, ch, &cb[..3], 16, 10);
                    Self::nearest_v2(&self.flop_centroids_v2, &feat)
                } else {
                    let feat = potential_features(key, ch, &cb[..3], 16, 10);
                    Self::nearest_v1(&self.flop_centroids_v1, &feat)
                };
                self.flop_cache.put(1, key, b);
                b
            }
            2 => {
                debug_assert!(board.len() >= 4);
                let (key, ch, cb) = canonicalize(hole, &board[..4]);
                if let Some(b) = self.turn_cache.get(2, key) {
                    return b;
                }
                let b = if self.version >= 2 {
                    let feat = potential_features_v2(key, ch, &cb[..4], 16, 12);
                    Self::nearest_v2(&self.turn_centroids_v2, &feat)
                } else {
                    let feat = potential_features(key, ch, &cb[..4], 16, 12);
                    Self::nearest_v1(&self.turn_centroids_v1, &feat)
                };
                self.turn_cache.put(2, key, b);
                b
            }
            3 => {
                debug_assert!(board.len() >= 5);
                let (key, ch, cb) = canonicalize(hole, &board[..5]);
                if let Some(b) = self.river_cache.get(3, key) {
                    return b;
                }
                let b = if self.version >= 2 {
                    let feat = river_features_v2(key, ch, cb, 64);
                    Self::nearest_river_v2(&self.river_centroids_v2, &feat)
                } else {
                    let eq = river_equity(key, ch, cb, 64);
                    ((eq * self.river_buckets as f32) as usize).min(self.river_buckets - 1) as u16
                };
                self.river_cache.put(3, key, b);
                b
            }
            _ => unreachable!(),
        }
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        crate::blueprint::write_file_atomic(path, 1 << 16, |w| {
            if self.version >= 2 {
                w.write_all(BUCKETS_MAGIC_V2)?;
                w.write_all(&(self.flop_buckets as u32).to_le_bytes())?;
                w.write_all(&(self.turn_buckets as u32).to_le_bytes())?;
                w.write_all(&(self.river_buckets as u32).to_le_bytes())?;
                w.write_all(&(FEAT_DIM_V2 as u32).to_le_bytes())?;
                w.write_all(&(RIVER_FEAT_DIM_V2 as u32).to_le_bytes())?;
                for c in &self.flop_centroids_v2 {
                    for &x in c {
                        w.write_all(&x.to_le_bytes())?;
                    }
                }
                for c in &self.turn_centroids_v2 {
                    for &x in c {
                        w.write_all(&x.to_le_bytes())?;
                    }
                }
                for c in &self.river_centroids_v2 {
                    for &x in c {
                        w.write_all(&x.to_le_bytes())?;
                    }
                }
            } else {
                w.write_all(BUCKETS_MAGIC_V1)?;
                w.write_all(&(self.flop_buckets as u32).to_le_bytes())?;
                w.write_all(&(self.turn_buckets as u32).to_le_bytes())?;
                w.write_all(&(self.river_buckets as u32).to_le_bytes())?;
                for c in &self.flop_centroids_v1 {
                    for &x in c {
                        w.write_all(&x.to_le_bytes())?;
                    }
                }
                for c in &self.turn_centroids_v1 {
                    for &x in c {
                        w.write_all(&x.to_le_bytes())?;
                    }
                }
            }
            Ok(())
        })
    }

    pub fn load<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let mut r = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        let read_u32 = |r: &mut BufReader<File>| -> std::io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };

        if &magic == BUCKETS_MAGIC_V1 {
            let fb = read_u32(&mut r)? as usize;
            let tb = read_u32(&mut r)? as usize;
            let rb = read_u32(&mut r)? as usize;
            let read_cents_v1 =
                |r: &mut BufReader<File>, k: usize| -> std::io::Result<Vec<[f32; FEAT_DIM]>> {
                    let mut out = Vec::with_capacity(k);
                    for _ in 0..k {
                        let mut f = [0.0f32; FEAT_DIM];
                        for x in &mut f {
                            let mut b = [0u8; 4];
                            r.read_exact(&mut b)?;
                            *x = f32::from_le_bytes(b);
                        }
                        out.push(f);
                    }
                    Ok(out)
                };
            let fc = read_cents_v1(&mut r, fb)?;
            let tc = read_cents_v1(&mut r, tb)?;
            Ok(Self::from_centroids(fc, tc, rb))
        } else if &magic == BUCKETS_MAGIC_V2 {
            let fb = read_u32(&mut r)? as usize;
            let tb = read_u32(&mut r)? as usize;
            let rb = read_u32(&mut r)? as usize;
            let fd = read_u32(&mut r)? as usize;
            let rfd = read_u32(&mut r)? as usize;
            if fd != FEAT_DIM_V2 || rfd != RIVER_FEAT_DIM_V2 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unexpected v2 feature dims ({}, {})", fd, rfd),
                ));
            }
            let read_cents_ft =
                |r: &mut BufReader<File>, k: usize| -> std::io::Result<Vec<[f32; FEAT_DIM_V2]>> {
                    let mut out = Vec::with_capacity(k);
                    for _ in 0..k {
                        let mut f = [0.0f32; FEAT_DIM_V2];
                        for x in &mut f {
                            let mut b = [0u8; 4];
                            r.read_exact(&mut b)?;
                            *x = f32::from_le_bytes(b);
                        }
                        out.push(f);
                    }
                    Ok(out)
                };
            let read_cents_rv =
                |r: &mut BufReader<File>, k: usize| -> std::io::Result<Vec<[f32; RIVER_FEAT_DIM_V2]>> {
                    let mut out = Vec::with_capacity(k);
                    for _ in 0..k {
                        let mut f = [0.0f32; RIVER_FEAT_DIM_V2];
                        for x in &mut f {
                            let mut b = [0u8; 4];
                            r.read_exact(&mut b)?;
                            *x = f32::from_le_bytes(b);
                        }
                        out.push(f);
                    }
                    Ok(out)
                };
            let fc = read_cents_ft(&mut r, fb)?;
            let tc = read_cents_ft(&mut r, tb)?;
            let rc = read_cents_rv(&mut r, rb)?;
            Ok(Self::from_centroids_v2(fc, tc, rc))
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid buckets file magic",
            ))
        }
    }

    /// Access the `SV2BKT02` Turn centroids (returns `None` for legacy `SV2BKT01`).
    pub fn turn_centroids_v2(&self) -> Option<&[[f32; FEAT_DIM_V2]]> {
        if self.version >= 2 && !self.turn_centroids_v2.is_empty() {
            Some(&self.turn_centroids_v2)
        } else {
            None
        }
    }

    /// Construct a lightweight Turn-only `SV2BKT02` abstraction from embedded Turn centroids
    /// (used by `TurnValueNet` so `.tvn` files are 100% self-contained without needing a `.bkt` file).
    pub fn from_turn_centroids_v2(turn_centroids: Vec<[f32; FEAT_DIM_V2]>) -> Self {
        let tb = turn_centroids.len();
        Self {
            version: 2,
            flop_buckets: 0,
            turn_buckets: tb,
            river_buckets: 0,
            flop_centroids_v1: Vec::new(),
            turn_centroids_v1: Vec::new(),
            flop_centroids_v2: Vec::new(),
            turn_centroids_v2: turn_centroids,
            river_centroids_v2: Vec::new(),
            flop_cache: BucketCache::new(1 << 10),
            turn_cache: BucketCache::new(1 << 20),
            river_cache: BucketCache::new(1 << 10),
        }
    }

    /// Cache memory footprint in bytes (useful for RAM budgeting).
    pub fn cache_bytes(&self) -> usize {
        (self.flop_cache.slots.len() + self.turn_cache.slots.len() + self.river_cache.slots.len())
            * std::mem::size_of::<AtomicU64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::parse_cards;

    #[test]
    fn test_suit_isomorphism_exact() {
        let h1 = parse_cards("AhQh").unwrap();
        let b1 = parse_cards("Kh7h2c").unwrap();
        let h2 = parse_cards("AsQs").unwrap();
        let b2 = parse_cards("Ks7s2d").unwrap();
        let (k1, _, _) = canonicalize([h1[0], h1[1]], &b1);
        let (k2, _, _) = canonicalize([h2[0], h2[1]], &b2);
        assert_eq!(k1, k2);

        // Non-isomorphic (offsuit queen instead of suited flush draw) must differ
        let h3 = parse_cards("AhQd").unwrap();
        let (k3, _, _) = canonicalize([h3[0], h3[1]], &b1);
        assert_ne!(k1, k3);
    }

    #[test]
    fn test_buckets_v2_consistent_save_load_and_v1_compat() {
        let abs = CardAbstraction::build(24, 24, 24, 300, 6, 42, 2);
        assert_eq!(abs.version, 2);
        let h1 = parse_cards("AhQh").unwrap();
        let b1 = parse_cards("Kh7h2cTd3s").unwrap();
        let h2 = parse_cards("AsQs").unwrap();
        let b2 = parse_cards("Ks7s2dTc3h").unwrap();
        for st in 0..4 {
            let bl = if st == 0 { 0 } else { st + 2 };
            assert_eq!(
                abs.bucket(st, [h1[0], h1[1]], &b1[..bl]),
                abs.bucket(st, [h2[0], h2[1]], &b2[..bl])
            );
        }

        // Round-trip save/load SV2BKT02
        let tmp_v2 = std::env::temp_dir().join("sv2_test_bkt_v2.bkt");
        abs.save(&tmp_v2).unwrap();
        let loaded_v2 = CardAbstraction::load(&tmp_v2).unwrap();
        let _ = std::fs::remove_file(&tmp_v2);
        assert_eq!(loaded_v2.version, 2);
        for st in 0..4 {
            let bl = if st == 0 { 0 } else { st + 2 };
            assert_eq!(
                abs.bucket(st, [h1[0], h1[1]], &b1[..bl]),
                loaded_v2.bucket(st, [h1[0], h1[1]], &b1[..bl])
            );
        }

        // Round-trip save/load legacy SV2BKT01 (fast_default produces v1)
        let abs_v1 = CardAbstraction::fast_default(16, 16, 20);
        assert_eq!(abs_v1.version, 1);
        let tmp_v1 = std::env::temp_dir().join("sv2_test_bkt_v1.bkt");
        abs_v1.save(&tmp_v1).unwrap();
        let loaded_v1 = CardAbstraction::load(&tmp_v1).unwrap();
        let _ = std::fs::remove_file(&tmp_v1);
        assert_eq!(loaded_v1.version, 1);
        for st in 0..4 {
            let bl = if st == 0 { 0 } else { st + 2 };
            assert_eq!(
                abs_v1.bucket(st, [h1[0], h1[1]], &b1[..bl]),
                loaded_v1.bucket(st, [h1[0], h1[1]], &b1[..bl])
            );
        }
    }

    #[test]
    fn test_v2_texture_draw_blocker_features_and_exact_branch_and_bound() {
        // 1. River nut-flush blocker (`AsTd` vs `AcTd` on 3-spade river `Ks9s4s2d7h`):
        let b_3s = parse_cards("Ks9s4s2d7h").unwrap();
        let h_blk = parse_cards("AsTd").unwrap();
        let h_noblk = parse_cards("AcTd").unwrap();
        let f_blk = texture_draw_blocker_features([h_blk[0], h_blk[1]], &b_3s);
        let f_noblk = texture_draw_blocker_features([h_noblk[0], h_noblk[1]], &b_3s);
        assert!(f_blk[1] >= 0.50, "As on 3-spade board must register nut-flush blocker: {}", f_blk[1]);
        assert!(f_noblk[1] < 0.05, "Ac on 3-spade board has no flush blocker: {}", f_noblk[1]);
        assert!(f_blk[3] >= 0.50, "3-spade river must register flush danger: {}", f_blk[3]);

        // 2. Turn 4-to-a-straight texture (`JsTs7d8c`):
        let b_4str = parse_cards("JsTs7d8c").unwrap();
        let h_str = parse_cards("Jc9d").unwrap();
        let f_4str = texture_draw_blocker_features([h_str[0], h_str[1]], &b_4str);
        assert!(f_4str[2] >= 0.99, "Jc9d on JsTs7d8c has made straight: {}", f_4str[2]);
        assert!(f_4str[5] >= 0.99, "JsTs7d8c is 4-to-a-straight board: {}", f_4str[5]);

        // 3. Flop nut flush draw vs dry paired board:
        let b_2s = parse_cards("Ks7s2d").unwrap();
        let h_nfd = parse_cards("AsQs").unwrap();
        let f_nfd = texture_draw_blocker_features([h_nfd[0], h_nfd[1]], &b_2s);
        assert!((f_nfd[1] - 0.75).abs() < 1e-4, "AsQs on Ks7s2d is nut flush draw: {}", f_nfd[1]);

        // 4. Verify branch-and-bound nearest_v2 & nearest_river_v2 match exhaustive brute force 100%!
        let abs = CardAbstraction::build(40, 40, 40, 400, 6, 99, 2);
        let mut rng = Rng::seed_from_u64(12345);
        let mut cards = [0u8; 7];
        for _ in 0..50 {
            rng.deal_cards(&mut cards);
            let h = [cards[0], cards[1]];
            let (kf, chf, cbf) = canonicalize(h, &cards[2..5]);
            let ff = potential_features_v2(kf, chf, &cbf[..3], 16, 10);
            let fast_f = CardAbstraction::nearest_v2(&abs.flop_centroids_v2, &ff) as usize;
            let brute_f = abs
                .flop_centroids_v2
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| dist_sq_v2(&ff, a).partial_cmp(&dist_sq_v2(&ff, b)).unwrap())
                .unwrap()
                .0;
            assert!(
                (dist_sq_v2(&ff, &abs.flop_centroids_v2[fast_f])
                    - dist_sq_v2(&ff, &abs.flop_centroids_v2[brute_f]))
                .abs()
                    < 1e-6,
                "branch-and-bound flop mismatch: fast={} brute={}",
                fast_f,
                brute_f
            );

            let (kr, chr, cbr) = canonicalize(h, &cards[2..7]);
            let fr = river_features_v2(kr, chr, cbr, 64);
            let fast_r = CardAbstraction::nearest_river_v2(&abs.river_centroids_v2, &fr) as usize;
            let brute_r = abs
                .river_centroids_v2
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    dist_sq_river_v2(&fr, a)
                        .partial_cmp(&dist_sq_river_v2(&fr, b))
                        .unwrap()
                })
                .unwrap()
                .0;
            assert!(
                (dist_sq_river_v2(&fr, &abs.river_centroids_v2[fast_r])
                    - dist_sq_river_v2(&fr, &abs.river_centroids_v2[brute_r]))
                .abs()
                    < 1e-6,
                "branch-and-bound river mismatch: fast={} brute={}",
                fast_r,
                brute_r
            );
        }
    }
}
