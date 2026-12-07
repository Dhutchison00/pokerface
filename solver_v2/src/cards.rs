//! Card, combo (0..1326), and 169 starting hand class utilities.
//!
//! Card encoding matches `preflop_hud/evaluator.py` and GTOpen:
//!   card = rank * 4 + suit
//!   rank: 0=2, 1=3, ..., 8=T, 9=J, 10=Q, 11=K, 12=A
//!   suit: 0=c, 1=d, 2=h, 3=s
//!
//! 169 hand class encoding matches `preflop_hud/cards.py`:
//!   grid row r = 12 - hi_rank (0=A .. 12=2), col c = 12 - lo_rank
//!   pairs on diagonal (r == c), suited above diagonal (r < c), offsuit below diagonal (r > c)
//!   Wait: verify exact ordering in `preflop_hud/cards.py`! We expose `hand_class_169` matching
//!   row-major 13x13 grid (AA=0, AKs=1, ..., AKo=13, KK=14, ..., 22=168).

pub const RANKS: [char; 13] = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A'];
pub const SUITS: [char; 4] = ['c', 'd', 'h', 's'];
pub const NUM_CARDS: usize = 52;
pub const NUM_COMBOS: usize = 1326;
pub const NUM_PREFLOP_CLASSES: usize = 169;

#[inline(always)]
pub const fn card_rank(c: u8) -> u8 {
    c >> 2
}

#[inline(always)]
pub const fn card_suit(c: u8) -> u8 {
    c & 3
}

#[inline(always)]
pub const fn make_card(rank: u8, suit: u8) -> u8 {
    (rank << 2) | suit
}

pub fn parse_card(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() != 2 {
        return None;
    }
    let r = match b[0].to_ascii_uppercase() {
        b'2' => 0,
        b'3' => 1,
        b'4' => 2,
        b'5' => 3,
        b'6' => 4,
        b'7' => 5,
        b'8' => 6,
        b'9' => 7,
        b'T' => 8,
        b'J' => 9,
        b'Q' => 10,
        b'K' => 11,
        b'A' => 12,
        _ => return None,
    };
    let su = match b[1].to_ascii_lowercase() {
        b'c' => 0,
        b'd' => 1,
        b'h' => 2,
        b's' => 3,
        _ => return None,
    };
    Some(make_card(r, su))
}

pub fn format_card(c: u8) -> String {
    let mut s = String::with_capacity(2);
    s.push(RANKS[card_rank(c) as usize]);
    s.push(SUITS[card_suit(c) as usize]);
    s
}

pub fn parse_cards(s: &str) -> Option<Vec<u8>> {
    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    if clean.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    let bytes = clean.as_bytes();
    for i in (0..bytes.len()).step_by(2) {
        let sub = std::str::from_utf8(&bytes[i..i + 2]).ok()?;
        out.push(parse_card(sub)?);
    }
    Some(out)
}

/// Canonical combo index 0..1326 for two distinct cards (order-independent, matches PAIRS ordering:
/// pairs (a, b) with 0 <= a < b < 52 in lexicographic order of (a, b)).
#[inline(always)]
pub const fn combo_index(c1: u8, c2: u8) -> usize {
    let (a, b) = if c1 < c2 { (c1 as usize, c2 as usize) } else { (c2 as usize, c1 as usize) };
    // Number of pairs with first element < a is sum_{k=0}^{a-1} (51 - k) = a*(103 - a)/2
    a * (103 - a) / 2 + (b - a - 1)
}

/// Inverse of `combo_index`: returns `(lo, hi)` with `lo < hi`.
pub fn combo_cards(idx: usize) -> (u8, u8) {
    debug_assert!(idx < NUM_COMBOS);
    let mut a = 0usize;
    let mut rem = idx;
    while rem >= 51 - a {
        rem -= 51 - a;
        a += 1;
    }
    let b = a + 1 + rem;
    (a as u8, b as u8)
}

pub fn format_combo(c1: u8, c2: u8) -> String {
    // High card first (standard poker notation, e.g., "AsKh"), tiebreak by suit desc.
    let (hi, lo) = if c1 > c2 { (c1, c2) } else { (c2, c1) };
    let mut s = String::with_capacity(4);
    s.push(RANKS[card_rank(hi) as usize]);
    s.push(SUITS[card_suit(hi) as usize]);
    s.push(RANKS[card_rank(lo) as usize]);
    s.push(SUITS[card_suit(lo) as usize]);
    s
}

pub fn parse_combo(s: &str) -> Option<(u8, u8)> {
    let cards = parse_cards(s)?;
    if cards.len() != 2 || cards[0] == cards[1] {
        return None;
    }
    Some(if cards[0] < cards[1] {
        (cards[0], cards[1])
    } else {
        (cards[1], cards[0])
    })
}

/// 169 starting hand class matching `preflop_hud/cards.py` row-major 13x13 grid:
///   row 0 = A .. row 12 = 2
///   index = row * 13 + col
///   pairs: (r, r), suited: (hi_idx, lo_idx) with hi_idx < lo_idx, offsuit: (lo_idx, hi_idx)
#[inline(always)]
pub const fn preflop_class_169(c1: u8, c2: u8) -> usize {
    let r1 = card_rank(c1) as usize;
    let r2 = card_rank(c2) as usize;
    let (hi, lo) = if r1 >= r2 { (r1, r2) } else { (r2, r1) };
    let hi_row = 12 - hi;
    let lo_row = 12 - lo;
    if hi == lo {
        hi_row * 13 + hi_row
    } else if card_suit(c1) == card_suit(c2) {
        hi_row * 13 + lo_row
    } else {
        lo_row * 13 + hi_row
    }
}

pub fn preflop_class_name(cls: usize) -> String {
    debug_assert!(cls < 169);
    let r = cls / 13;
    let c = cls % 13;
    let rk_r = RANKS[12 - r];
    let rk_c = RANKS[12 - c];
    if r == c {
        format!("{}{}", rk_r, rk_c)
    } else if r < c {
        format!("{}{}s", rk_r, rk_c)
    } else {
        format!("{}{}o", rk_c, rk_r)
    }
}

pub fn preflop_class_combos(cls: usize) -> Vec<(u8, u8)> {
    let mut out = Vec::with_capacity(12);
    for a in 0..52u8 {
        for b in (a + 1)..52u8 {
            if preflop_class_169(a, b) == cls {
                out.push((a, b));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_combo_roundtrip() {
        for idx in 0..NUM_COMBOS {
            let (a, b) = combo_cards(idx);
            assert!(a < b && b < 52);
            assert_eq!(combo_index(a, b), idx);
            assert_eq!(combo_index(b, a), idx);
        }
    }

    #[test]
    fn test_preflop_169_counts() {
        let mut counts = [0usize; 169];
        for idx in 0..NUM_COMBOS {
            let (a, b) = combo_cards(idx);
            counts[preflop_class_169(a, b)] += 1;
        }
        assert_eq!(counts.iter().sum::<usize>(), 1326);
        // AA = 0 (6 combos), AKs = 1 (4 combos), AKo = 13 (12 combos), 22 = 168 (6 combos)
        assert_eq!(preflop_class_name(0), "AA");
        assert_eq!(counts[0], 6);
        assert_eq!(preflop_class_name(1), "AKs");
        assert_eq!(counts[1], 4);
        assert_eq!(preflop_class_name(13), "AKo");
        assert_eq!(counts[13], 12);
        assert_eq!(preflop_class_name(168), "22");
        assert_eq!(counts[168], 6);
    }
}
