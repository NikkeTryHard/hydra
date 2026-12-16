//! Shared deterministic SplitMix64 PRNG and bit-mixing primitives.

pub(crate) const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
pub(crate) const SPLITMIX_MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
pub(crate) const SPLITMIX_MUL2: u64 = 0x94D0_49BB_1331_11EB;
pub(crate) const SPLITMIX_SEED_XOR: u64 = 0xA076_1D64_78BD_642F;

/// Applies the Stafford Variant 13 avalanche finalizer of SplitMix64.
#[inline]
pub(crate) const fn splitmix64_finalize(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX_MUL1);
    z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_MUL2);
    z ^ (z >> 31)
}

/// Applies one SplitMix64 mixing step (adds Weyl gamma constant then finalizes).
#[inline]
pub(crate) const fn splitmix64_mix(z: u64) -> u64 {
    splitmix64_finalize(z.wrapping_add(SPLITMIX_GAMMA))
}

/// Deterministic SplitMix64 generator used for corpus shuffling and reservoir sampling.
pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    pub(crate) const fn new(seed: u64) -> Self {
        Self(seed ^ SPLITMIX_SEED_XOR)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn from_raw_state(state: u64) -> Self {
        Self(state)
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(SPLITMIX_GAMMA);
        splitmix64_finalize(self.0)
    }

    #[inline]
    pub(crate) fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0, "gen_range upper bound must be > 0");
        let u = upper as u64;
        let zone = u64::MAX - (u64::MAX % u);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % u) as usize;
            }
        }
    }
}
