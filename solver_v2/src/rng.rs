//! Fast deterministic PRNG (Xoshiro256++ + SplitMix64 seeding) for parallel MCCFR.

#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn seed_from_u64(mut seed: u64) -> Self {
        let mut next = || {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        let mut s = [next(), next(), next(), next()];
        if s == [0; 4] {
            s[0] = 1;
        }
        Self { s }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline(always)]
    pub fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1) using top 53 bits.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline(always)]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    #[inline(always)]
    pub fn gen_range_usize(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        ((self.next_u64() as u128 * upper as u128) >> 64) as usize
    }

    /// Sample an index from a probability slice (assumed sum ~ 1.0, falls back to last non-zero).
    #[inline]
    pub fn sample_probs(&mut self, probs: &[f32]) -> usize {
        let mut r = self.next_f32();
        let mut last = probs.len() - 1;
        for (i, &p) in probs.iter().enumerate() {
            if p > 0.0 {
                last = i;
            }
            if r < p {
                return i;
            }
            r -= p;
        }
        last
    }

    /// Deal `count` distinct cards from 0..52 without replacement into `out`.
    #[inline]
    pub fn deal_cards(&mut self, out: &mut [u8]) {
        let mut deck = [0u8; 52];
        for i in 0..52 {
            deck[i] = i as u8;
        }
        for i in 0..out.len() {
            let j = i + self.gen_range_usize(52 - i);
            deck.swap(i, j);
            out[i] = deck[i];
        }
    }
}
