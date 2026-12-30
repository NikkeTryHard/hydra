use super::tile_map::{
    SEAT_COL_RIVER_MAN_RATIO, SEAT_COL_RIVER_PIN_RATIO, SEAT_ROW_FIRST, swap_face_mp,
    swap_waits_mask_mp,
};
use crate::mahjax_wire::{ACTION_WIDTH, TILE_FACES};
use crate::mahjax_wire_v71::{TOKEN_ELEMS_V71, TOKEN_WIDTH_V71};
use crate::rng::{SPLITMIX_GAMMA, SPLITMIX_MUL1, splitmix64_finalize};

#[inline]
pub(crate) const fn swap_action_id_mp(action_id: i8) -> i8 {
    match action_id {
        // Hand discards: Man 0..9 <-> Pin 9..18, red 5m (34) <-> red 5p (35).
        0..=8 => action_id + 9,
        9..=17 => action_id - 9,
        34 => 35,
        35 => 34,
        // Self-kan (Ankan / Kakan): 37 + face -> Man 37..46 <-> Pin 46..55.
        37..=45 => action_id + 9,
        46..=54 => action_id - 9,
        // Fused single-step Riichi + Tedashi: 87 + t37 -> Man 87..96 <-> Pin 96..105,
        // red 5m (87 + 34 = 121) <-> red 5p (87 + 35 = 122).
        // 124 (kActionRiichiTsumogiri) and all other action IDs are suit-agnostic.
        87..=95 => action_id + 9,
        96..=104 => action_id - 9,
        121 => 122,
        122 => 121,
        _ => action_id,
    }
}

/// Applies the exact `m <-> p` suit-swap involution in-place to a single v7.1 decision.
///
/// Candidate action rows are transformed in-place without reordering, so `chosen_u8` remains exact
/// and permutation-invariant candidate scoring is preserved bit-for-bit.
pub(crate) fn augment_decision_mp_swap(
    tokens_bf16: &mut [u16; TOKEN_ELEMS_V71],
    actions_i8: &mut [i8],
    legal_count: usize,
    b1_owner_u8: Option<&mut [u8; TILE_FACES]>,
    b2b_waits_u64: Option<&mut [u64; 3]>,
) {
    debug_assert!(actions_i8.len() >= legal_count * ACTION_WIDTH);

    // 1. Tile tokens: swap rows 0..9 (Man) with rows 9..18 (Pin), 64 BF16 values per row.
    const SUIT_ELEMS: usize = 9 * TOKEN_WIDTH_V71;
    let (man_rows, rest) = tokens_bf16.split_at_mut(SUIT_ELEMS);
    let pin_rows = &mut rest[..SUIT_ELEMS];
    man_rows.swap_with_slice(pin_rows);

    // 2. Seat tokens (rows 34..37): swap river_suit_ratios col 45 (Man) <-> col 46 (Pin).
    // All other seat columns and all match token columns (row 38) are invariant under m <-> p.
    for rel in 0..4usize {
        let base = (SEAT_ROW_FIRST + rel) * TOKEN_WIDTH_V71;
        tokens_bf16.swap(
            base + SEAT_COL_RIVER_MAN_RATIO,
            base + SEAT_COL_RIVER_PIN_RATIO,
        );
    }

    // 3. Candidate action descriptors [legal_count, 16].
    for r in 0..legal_count {
        let desc = &mut actions_i8[r * ACTION_WIDTH..(r + 1) * ACTION_WIDTH];
        desc[0] = swap_action_id_mp(desc[0]);
        desc[3] = swap_face_mp(desc[3]);
        desc[7] = swap_face_mp(desc[7]);
        desc[8] = swap_face_mp(desc[8]);
        desc[9] = swap_face_mp(desc[9]);
        desc[10] = swap_face_mp(desc[10]);
    }

    // 4. Optional belief targets.
    if let Some(b1) = b1_owner_u8 {
        for f in 0..9usize {
            b1.swap(f, f + 9);
        }
    }
    if let Some(b2b) = b2b_waits_u64 {
        for w in b2b {
            *w = swap_waits_mask_mp(*w);
        }
    }
}

/// Deterministic SplitMix64-based 50/50 coin flip for seeded `augment_mode == 2`.
#[inline]
pub(crate) const fn should_swap_seeded(seed: u64, game_idx: usize, dec_idx: usize) -> bool {
    let z = seed
        .wrapping_add((game_idx as u64).wrapping_mul(SPLITMIX_GAMMA))
        .wrapping_add((dec_idx as u64).wrapping_mul(SPLITMIX_MUL1))
        ^ 0xD1B5_4A32_D192_ED03;
    (splitmix64_finalize(z) & 1) != 0
}
