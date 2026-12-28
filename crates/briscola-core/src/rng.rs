//! SplitMix64 with unbiased bounded sampling (Lemire's method) and the
//! per-(base seed, env index, game counter) seed derivation shared with the
//! Python reference oracle.

pub const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// SplitMix64 finalizer.
#[inline(always)]
pub const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Derive the SplitMix64 stream state for a game.
///
/// `base` is the slot's base seed, `env_index` the slot index and
/// `game_counter` the number of games that slot has already finished.
#[inline]
pub fn game_seed(base: u64, env_index: u64, game_counter: u64) -> u64 {
    let mut h = mix64(base.wrapping_add(GOLDEN_GAMMA));
    h = mix64(h ^ env_index.wrapping_mul(0xD1B5_4A32_D192_ED03));
    h = mix64(h ^ game_counter.wrapping_mul(0x94D0_49BB_1331_11EB));
    h
}

/// A tiny SplitMix64 generator. 8 bytes, `Copy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rng {
    state: u64,
}

impl Rng {
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn state(&self) -> u64 {
        self.state
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GOLDEN_GAMMA);
        mix64(self.state)
    }

    /// Uniform integer in `[0, bound)`, unbiased. Lemire's multiply-high
    /// method with rejection; see docs/rules.md for the reference version.
    #[inline]
    pub fn bounded(&mut self, bound: u32) -> u32 {
        debug_assert!(bound >= 1);
        let mut x = self.next_u64() as u32 as u64;
        let mut m = x * bound as u64;
        let mut low = m as u32;
        if low < bound {
            let threshold = bound.wrapping_neg() % bound;
            while low < threshold {
                x = self.next_u64() as u32 as u64;
                m = x * bound as u64;
                low = m as u32;
            }
        }
        (m >> 32) as u32
    }

    /// In-place Fisher-Yates shuffle using unbiased bounded draws.
    #[inline]
    pub fn shuffle_40(&mut self, deck: &mut [u8; 40]) {
        for i in (1..40).rev() {
            let j = self.bounded(i as u32 + 1) as usize;
            deck.swap(i, j);
        }
    }
}
