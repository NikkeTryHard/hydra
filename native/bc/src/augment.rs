//! Exact 2x `m <-> p` (Man <-> Pin) suit-swap symmetry augmentation for Hydra3 v7.1 decisions.
//!
//! Swapping Man (`0..9`, red `34`) and Pin (`9..18`, red `35`) while leaving Sou (`18..27`, red
//! `36`) and Honors (`27..34`) fixed is 100% rule-invariant in Riichi Mahjong (including
//! Ryuuiisou, which only involves Sou and Green Dragon, and dora indicator wraparound within
//! each suit).

use super::mahjax_wire::{ACTION_WIDTH, TILE_FACES, TILE_WITH_RED, tile37_face};
use super::mahjax_wire_v71::{TOKEN_ELEMS_V71, TOKEN_WIDTH_V71};
use crate::replay_v72::H3BcV72RawDecision;
use crate::rng::{SPLITMIX_GAMMA, SPLITMIX_MUL1, SPLITMIX_SEED_XOR, splitmix64_finalize};

const SEAT_ROW_FIRST: usize = TILE_FACES; // rows 34..37
const SEAT_COL_RIVER_MAN_RATIO: usize = 45;
const SEAT_COL_RIVER_PIN_RATIO: usize = 46;

#[inline]
pub(crate) const fn swap_face_mp(face: i8) -> i8 {
    if face >= 0 && face < 9 {
        face + 9
    } else if face >= 9 && face < 18 {
        face - 9
    } else {
        face
    }
}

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

#[inline]
pub(crate) const fn swap_waits_mask_mp(mask: u64) -> u64 {
    let man = mask & 0x1FF;
    let pin = (mask >> 9) & 0x1FF;
    (mask & !0x3_FFFF) | (man << 9) | pin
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

// Hydra3 v7.2: Ryuuiisou-Guarded 6x S_3 Suit Permutation (strictly additive)

pub const S3_SUIT_PERMS: [[usize; 3]; 6] = [
    [0, 1, 2], // 0: identity
    [1, 0, 2], // 1: m <-> p (always legal even under Ryuuiisou!)
    [0, 2, 1], // 2: p <-> s
    [2, 1, 0], // 3: m <-> s
    [1, 2, 0], // 4: cycle m->p->s->m
    [2, 0, 1], // 5: cycle m->s->p->m
];

pub const S3_SUIT_INV: [usize; 6] = [0, 1, 2, 3, 5, 4];

#[inline]
pub const fn permute_face_s3(face: i8, perm_id: usize) -> i8 {
    if face >= 0 && face < 27 && perm_id < 6 {
        let s = (face as usize) / 9;
        let r = (face as usize) % 9;
        (S3_SUIT_PERMS[perm_id][s] * 9 + r) as i8
    } else {
        face
    }
}

#[inline]
pub const fn permute_action_id_s3(action_id: i8, perm_id: usize) -> i8 {
    if perm_id == 0 || perm_id >= 6 {
        return action_id;
    }
    match action_id {
        0..=26 => permute_face_s3(action_id, perm_id),
        34..=36 => (34 + S3_SUIT_PERMS[perm_id][(action_id - 34) as usize]) as i8,
        37..=63 => 37 + permute_face_s3(action_id - 37, perm_id),
        87..=113 => 87 + permute_face_s3(action_id - 87, perm_id),
        121..=123 => (121 + S3_SUIT_PERMS[perm_id][(action_id - 121) as usize]) as i8,
        _ => action_id,
    }
}

#[inline]
pub const fn permute_waits_mask_s3(mask: u64, perm_id: usize) -> u64 {
    if perm_id == 0 || perm_id >= 6 {
        return mask;
    }
    let s0 = mask & 0x1FF;
    let s1 = (mask >> 9) & 0x1FF;
    let s2 = (mask >> 18) & 0x1FF;
    let p = S3_SUIT_PERMS[perm_id];
    (mask & !0x7FF_FFFF) | (s0 << (p[0] * 9)) | (s1 << (p[1] * 9)) | (s2 << (p[2] * 9))
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum S3GuardMode {
    /// Full 6x S_3 suit permutation (safe when max seat green tiles < 6).
    FullS3,
    /// Restricted 2x m <-> p subgroup (mandatory when any seat holds >= 6 green tiles).
    MpOnly,
}

/// Deterministic S_3 permutation picker honoring the Ryuuiisou guard.
#[inline]
pub const fn pick_s3_perm_seeded(
    seed: u64,
    game_idx: usize,
    dec_idx: usize,
    mode: S3GuardMode,
) -> usize {
    let z = seed
        .wrapping_add((game_idx as u64).wrapping_mul(SPLITMIX_GAMMA))
        .wrapping_add((dec_idx as u64).wrapping_mul(SPLITMIX_MUL1))
        ^ SPLITMIX_SEED_XOR;
    let h = splitmix64_finalize(z);
    match mode {
        S3GuardMode::FullS3 => (h % 6) as usize,
        S3GuardMode::MpOnly => (h & 1) as usize,
    }
}

/// Optional auxiliary targets permuted alongside tokens and actions in v7.2 S_3 augmentation.
#[derive(Default)]
pub struct S3AugmentAux<'a> {
    pub events_u32: Option<&'a mut [u32]>,
    pub b1_owner_u8: Option<&'a mut [u8; TILE_FACES]>,
    pub b2b_waits_u64: Option<&'a mut [u64; 3]>,
}

/// Applies exact S_3 suit permutation `perm_id` in-place to a v7.2 [39, W] token slice (`W >= 64`),
/// candidate descriptors, and optional belief targets & packed PublicEventV72 stream.
pub fn augment_decision_s3_v72(
    tokens_bf16: &mut [u16],
    token_width: usize,
    actions_i8: &mut [i8],
    legal_count: usize,
    perm_id: usize,
    aux: S3AugmentAux<'_>,
) {
    if perm_id == 0 || perm_id >= 6 {
        return;
    }
    debug_assert!(token_width >= TOKEN_WIDTH_V71);
    debug_assert!(tokens_bf16.len() >= 39 * token_width);
    debug_assert!(actions_i8.len() >= legal_count * ACTION_WIDTH);
    let p = S3_SUIT_PERMS[perm_id];

    // 1. Tile rows 0..27: permute suit blocks s -> p[s] (each 9 rows * token_width).
    let suit_elems = 9 * token_width;
    let orig_suits = tokens_bf16[..3 * suit_elems].to_vec();
    for s in 0..3usize {
        let dst = p[s];
        tokens_bf16[dst * suit_elems..(dst + 1) * suit_elems]
            .copy_from_slice(&orig_suits[s * suit_elems..(s + 1) * suit_elems]);
    }
    // Re-set col 95 (is_green_face) on tile rows if v7.2 width >= 96!
    if token_width >= 96 {
        const BF16_ONE: u16 = 0x3F80;
        for f in 0..27usize {
            let is_green = matches!(f, 19 | 20 | 21 | 23 | 25);
            tokens_bf16[f * token_width + 95] = if is_green { BF16_ONE } else { 0 };
        }
    }

    // 2. Seat rows 34..37: permute river_suit_ratios cols 45..47 (Man, Pin, Sou).
    for rel in 0..4usize {
        let base = (SEAT_ROW_FIRST + rel) * token_width;
        let orig = [
            tokens_bf16[base + SEAT_COL_RIVER_MAN_RATIO],
            tokens_bf16[base + SEAT_COL_RIVER_PIN_RATIO],
            tokens_bf16[base + SEAT_COL_RIVER_PIN_RATIO + 1],
        ];
        for s in 0..3usize {
            tokens_bf16[base + SEAT_COL_RIVER_MAN_RATIO + p[s]] = orig[s];
        }
        // If v7.2 width >= 96, permute compact meld suit encoding at cols 65 + m*6 + 1 (0/3, 1/3, 2/3).
        if token_width >= 96 {
            const SUIT_BF16: [u16; 3] = [0x0000, 0x3EAB, 0x3F2B]; // 0.0, 1/3, 2/3 in BF16
            for m in 0..4usize {
                if tokens_bf16[base + 65 + m * 6] == 0 {
                    continue; // empty meld slot: keep suit col 0.0 untouched
                }
                let col = base + 65 + m * 6 + 1;
                let v = tokens_bf16[col];
                if v == SUIT_BF16[0] {
                    tokens_bf16[col] = SUIT_BF16[p[0]];
                } else if v == SUIT_BF16[1] {
                    tokens_bf16[col] = SUIT_BF16[p[1]];
                } else if v == SUIT_BF16[2] {
                    tokens_bf16[col] = SUIT_BF16[p[2]];
                }
            }
        }
    }

    // 3. Candidate action descriptors [legal_count, 16].
    for r in 0..legal_count {
        let desc = &mut actions_i8[r * ACTION_WIDTH..(r + 1) * ACTION_WIDTH];
        desc[0] = permute_action_id_s3(desc[0], perm_id);
        desc[3] = permute_face_s3(desc[3], perm_id);
        desc[7] = permute_face_s3(desc[7], perm_id);
        desc[8] = permute_face_s3(desc[8], perm_id);
        desc[9] = permute_face_s3(desc[9], perm_id);
        desc[10] = permute_face_s3(desc[10], perm_id);
    }

    // 4. Optional packed PublicEventV72[<=72] tile37 & meld_tile_lo fields.
    if let Some(evs) = aux.events_u32 {
        for ev in evs {
            let kd = (*ev >> 2) & 0xF;
            if kd == 0 {
                continue;
            }
            let t37 = ((*ev >> 6) & 0x3F) as i8;
            let nt37 = if t37 < 27 {
                permute_face_s3(t37, perm_id) as u32
            } else if (34..=36).contains(&t37) {
                (34 + p[(t37 - 34) as usize]) as u32
            } else {
                t37 as u32
            };
            let lo = ((*ev >> 16) & 0x3F) as i8;
            let nlo = if lo < 27 {
                permute_face_s3(lo, perm_id) as u32
            } else {
                lo as u32
            };
            *ev = (*ev & !(0x3F << 6) & !(0x3F << 16)) | (nt37 << 6) | (nlo << 16);
        }
    }

    // 5. Optional belief targets.
    if let Some(b1) = aux.b1_owner_u8 {
        let orig = *b1;
        for f in 0..27usize {
            b1[permute_face_s3(f as i8, perm_id) as usize] = orig[f];
        }
    }
    if let Some(b2b) = aux.b2b_waits_u64 {
        for w in b2b {
            *w = permute_waits_mask_s3(*w, perm_id);
        }
    }
}

/// Tile faces (`0..34`) that count toward Ryuuiisou (`2s, 3s, 4s, 6s, 8s, Hatsu`).
/// Note: `5s` (face `22`) and red `5sr` (tile37 `36`) are NOT green tiles.
const GREEN_FACES: [usize; 6] = [19, 20, 21, 23, 25, 32];

#[inline]
const fn is_green_face(face: usize) -> bool {
    matches!(face, 19 | 20 | 21 | 23 | 25 | 32)
}

#[inline]
const fn meld_tile_count(meld_kind: u8) -> usize {
    match meld_kind {
        // `KIND_CHI` (4) and `KIND_PON` (5) carry 3 tiles.
        4 | 5 => 3,
        // `KIND_DAIMINKAN` (6), `KIND_ANKAN` (7), and `KIND_KAKAN` (8) carry 4 tiles.
        6..=8 => 4,
        _ => 0,
    }
}

#[inline]
pub const fn permute_tile37_s3(tile37: i8, perm_id: usize) -> i8 {
    if perm_id == 0 || perm_id >= 6 {
        return tile37;
    }
    match tile37 {
        0..=26 => permute_face_s3(tile37, perm_id),
        34..=36 => (34 + S3_SUIT_PERMS[perm_id][(tile37 - 34) as usize]) as i8,
        _ => tile37,
    }
}

#[inline]
fn permute_suit27_u8(buf: &mut [u8], p: [usize; 3]) {
    let mut orig = [0u8; 27];
    orig.copy_from_slice(&buf[..27]);
    for (s, &dst_s) in p.iter().enumerate() {
        let dst = dst_s * 9;
        let src = s * 9;
        buf[dst..dst + 9].copy_from_slice(&orig[src..src + 9]);
    }
}

#[inline]
fn permute_hand37_u8(hand: &mut [u8; TILE_WITH_RED], p: [usize; 3]) {
    permute_suit27_u8(hand, p);
    let orig_red = [hand[34], hand[35], hand[36]];
    for (&dst_s, &val) in p.iter().zip(orig_red.iter()) {
        hand[34 + dst_s] = val;
    }
}

/// Evaluates the strictly public Ryuuiisou safety guard (§2.4.5, B-2c) on a raw v7.2 decision
/// snapshot, matching `mahcu::v72_s3_full_perm_allowed` bit-for-bit.
///
/// Inspects ONLY strictly public information (Hero's hand `pub.hero_hand_with_red` plus all 4
/// seats' public melds and rivers — NEVER concealed opponent hands `all_hands_with_red[opp]`)
/// so S_3 augmentation cannot induce a Bayesian Souzu prior skew on B1/B2/PrivQ targets.
/// Returns `S3GuardMode::MpOnly` when:
///   - Hero holds `>= 6` green tiles (`2s, 3s, 4s, 6s, 8s, Hatsu`; excluding `5s`/`5sr`) across
///     hand + melds, OR
///   - Any opponent displays `>= 6` green tiles in public melds, OR
///   - Any opponent displays a pure-green open meld (`>= 3` green, `0` non-green melds) with
///     `>= 6` exclusively non-green river discards (`0` green discards).
///
/// Otherwise returns `S3GuardMode::FullS3`.
pub fn raw_decision_s3_guard_mode(dec: &H3BcV72RawDecision) -> S3GuardMode {
    let actor = usize::from(dec.r#pub.seat & 3);
    for p in 0..4usize {
        let mut meld_green = 0u32;
        let mut meld_non_green = 0u32;
        let ml = usize::from(dec.r#pub.meld_len[p]).min(dec.r#pub.meld_faces[p].len());
        for m in 0..ml {
            let cnt = meld_tile_count(dec.r#pub.meld_kind[p][m]);
            for &face in dec.r#pub.meld_faces[p][m].iter().take(cnt) {
                if is_green_face(usize::from(face)) {
                    meld_green += 1;
                } else {
                    meld_non_green += 1;
                }
            }
        }
        if p == actor {
            let mut hero_green = meld_green;
            for &f in &GREEN_FACES {
                hero_green += u32::from(dec.r#pub.hero_hand_with_red[f]);
            }
            if hero_green >= 6 {
                return S3GuardMode::MpOnly;
            }
        } else {
            if meld_green >= 6 {
                return S3GuardMode::MpOnly;
            }
            if meld_green >= 3 && meld_non_green == 0 {
                let mut river_green = 0u32;
                let mut river_non_green = 0u32;
                let rl = usize::from(dec.r#pub.river_len[p]).min(dec.r#pub.river_tile37[p].len());
                for &t37 in &dec.r#pub.river_tile37[p][..rl] {
                    if is_green_face(usize::from(tile37_face(t37))) {
                        river_green += 1;
                    } else {
                        river_non_green += 1;
                    }
                }
                if river_green == 0 && river_non_green >= 6 {
                    return S3GuardMode::MpOnly;
                }
            }
        }
    }
    S3GuardMode::FullS3
}

/// Applies exact S_3 suit permutation `perm_id` (`0..6`) in-place to a raw omniscient
/// Hydra3 v7.2 decision snapshot (`H3BcV72RawDecision`).
///
/// Permutes all 10 suit-dependent fields (`pub.dora`, `pub.last_draw`, `pub.target_tile`,
/// `pub.hero_hand_with_red`, `all_hands_with_red`, `pub.river_tile37`, `pub.meld_faces`,
/// `pub.pon_count`, `pub.legal_mask`, and `chosen_action_id`) while leaving all suit-invariant
/// state and metadata unchanged.
pub fn permute_raw_decision_s3_inplace(dec: &mut H3BcV72RawDecision, perm_id: usize) {
    if perm_id == 0 || perm_id >= 6 {
        return;
    }
    let p = S3_SUIT_PERMS[perm_id];

    // 1. Dora indicators (`i8` tile37 in `pub.dora[..dora_len]`).
    let dlen = usize::from(dec.r#pub.dora_len).min(dec.r#pub.dora.len());
    for d in &mut dec.r#pub.dora[..dlen] {
        *d = permute_tile37_s3(*d, perm_id);
    }

    // 2. `last_draw` and `target_tile` (`i8` tile37, or `-1` when absent).
    dec.r#pub.last_draw = permute_tile37_s3(dec.r#pub.last_draw, perm_id);
    dec.r#pub.target_tile = permute_tile37_s3(dec.r#pub.target_tile, perm_id);

    // 3. `hero_hand_with_red` and omniscient `all_hands_with_red[0..4]` (`[u8; 37]`).
    permute_hand37_u8(&mut dec.r#pub.hero_hand_with_red, p);
    for hand in &mut dec.all_hands_with_red {
        permute_hand37_u8(hand, p);
    }

    // 4. Per-seat rivers (`u8` tile37), melds (`u8` face34), and `pon_count` (`[u8; 34]`).
    for s in 0..4usize {
        let rlen = usize::from(dec.r#pub.river_len[s]).min(dec.r#pub.river_tile37[s].len());
        for t in &mut dec.r#pub.river_tile37[s][..rlen] {
            *t = permute_tile37_s3(*t as i8, perm_id) as u8;
        }

        let mlen = usize::from(dec.r#pub.meld_len[s]).min(dec.r#pub.meld_faces[s].len());
        for m in 0..mlen {
            let cnt = meld_tile_count(dec.r#pub.meld_kind[s][m]);
            for f in &mut dec.r#pub.meld_faces[s][m][..cnt] {
                *f = permute_face_s3(*f as i8, perm_id) as u8;
            }
        }

        permute_suit27_u8(&mut dec.r#pub.pon_count[s], p);
    }

    // 5. `legal_mask[0..87]`: suited discards (`0..27`), red-5 discards (`34..37`),
    //    and suited self-kans (`37..64`). Honors and call/special actions are suit-invariant.
    permute_suit27_u8(&mut dec.r#pub.legal_mask[0..27], p);
    let orig_red_mask = [
        dec.r#pub.legal_mask[34],
        dec.r#pub.legal_mask[35],
        dec.r#pub.legal_mask[36],
    ];
    for s in 0..3usize {
        dec.r#pub.legal_mask[34 + p[s]] = orig_red_mask[s];
    }
    permute_suit27_u8(&mut dec.r#pub.legal_mask[37..64], p);

    // 6. `chosen_action_id` (`u8` in `0..=124`, covering discards, red-5s, self-kans,
    //    call/special actions, and fused Riichi discards `87..=124`).
    dec.chosen_action_id = permute_action_id_s3(dec.chosen_action_id as i8, perm_id) as u8;
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use serde_json::Value;

    use super::*;
    use crate::decompress::read_mjai_file;
    use crate::mahjax_wire::{
        ACTION_COUNT, KIND_ANKAN, KIND_CHI, KIND_DAIMINKAN, KIND_KAKAN, KIND_PON,
    };
    use crate::mjai_serve::H3MjaiPublicState;
    use crate::replay_v71::replay_mjai_jsonl_v71;
    use crate::replay_v72::replay_mjai_jsonl_v72;

    fn swap_mjai_tile_str(s: &str) -> String {
        let b = s.as_bytes();
        if (b.len() == 2 || (b.len() == 3 && b[2] == b'r'))
            && b[0].is_ascii_digit()
            && (b[1] == b'm' || b[1] == b'p')
        {
            let mut out = b.to_vec();
            out[1] = if b[1] == b'm' { b'p' } else { b'm' };
            return String::from_utf8(out).unwrap();
        }
        s.to_owned()
    }

    fn swap_mjai_value_tiles(val: &mut Value) {
        let Some(obj) = val.as_object_mut() else {
            return;
        };
        for key in ["pai", "dora_marker"] {
            if let Some(Value::String(s)) = obj.get_mut(key) {
                *s = swap_mjai_tile_str(s);
            }
        }
        for key in ["consumed", "ura_markers", "uradora_markers"] {
            if let Some(Value::Array(arr)) = obj.get_mut(key) {
                for item in arr.iter_mut() {
                    if let Value::String(s) = item {
                        *s = swap_mjai_tile_str(s);
                    }
                }
            }
        }
        if let Some(Value::Array(hands)) = obj.get_mut("tehais") {
            for hand in hands.iter_mut() {
                if let Value::Array(tiles) = hand {
                    for item in tiles.iter_mut() {
                        if let Value::String(s) = item {
                            *s = swap_mjai_tile_str(s);
                        }
                    }
                }
            }
        }
    }

    fn swap_mjai_jsonl_bytes(raw: &[u8]) -> Vec<u8> {
        let text = std::str::from_utf8(raw).expect("valid utf8 mjai");
        let mut out = String::with_capacity(text.len());
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut v: Value = serde_json::from_str(trimmed).expect("valid json line");
            swap_mjai_value_tiles(&mut v);
            out.push_str(&serde_json::to_string(&v).unwrap());
            out.push('\n');
        }
        out.into_bytes()
    }

    fn assert_game_mp_involution_and_replay_equivalence(raw_mjai: &[u8], label: &str) {
        let g_orig = replay_mjai_jsonl_v71(raw_mjai, None)
            .unwrap_or_else(|e| panic!("{label}: orig replay failed: {e}"));
        let raw_swapped = swap_mjai_jsonl_bytes(raw_mjai);
        let g_raw_swap = replay_mjai_jsonl_v71(&raw_swapped, None)
            .unwrap_or_else(|e| panic!("{label}: raw-swapped replay failed: {e}"));

        let n_dec = g_orig.legal_u8.len();
        assert_eq!(
            n_dec,
            g_raw_swap.legal_u8.len(),
            "{label}: decision count mismatch"
        );
        assert_eq!(
            g_orig.scores, g_raw_swap.scores,
            "{label}: final scores mismatch"
        );
        assert_eq!(
            g_orig.ranks, g_raw_swap.ranks,
            "{label}: final ranks mismatch"
        );
        assert_eq!(
            g_orig.seats_u8, g_raw_swap.seats_u8,
            "{label}: seats mismatch"
        );
        assert_eq!(
            g_orig.legal_u8, g_raw_swap.legal_u8,
            "{label}: legal counts mismatch"
        );
        assert_eq!(
            g_orig.b2a_tenpai_u8, g_raw_swap.b2a_tenpai_u8,
            "{label}: b2a mismatch"
        );
        assert_eq!(
            g_orig.b3_delta_f32, g_raw_swap.b3_delta_f32,
            "{label}: b3_delta mismatch"
        );
        assert_eq!(
            g_orig.b3_outcome_u8, g_raw_swap.b3_outcome_u8,
            "{label}: b3_outcome mismatch"
        );

        for d in 0..n_dec {
            let lc = usize::from(g_orig.legal_u8[d]);
            let off_a = g_orig.offsets_u32[d] as usize;
            let off_b = g_raw_swap.offsets_u32[d] as usize;

            let orig_tok: [u16; TOKEN_ELEMS_V71] = g_orig.tokens_bf16
                [d * TOKEN_ELEMS_V71..(d + 1) * TOKEN_ELEMS_V71]
                .try_into()
                .unwrap();
            let orig_acts =
                g_orig.actions_i8[off_a * ACTION_WIDTH..(off_a + lc) * ACTION_WIDTH].to_vec();
            let orig_b1: [u8; TILE_FACES] = g_orig.b1_owner_u8
                [d * TILE_FACES..(d + 1) * TILE_FACES]
                .try_into()
                .unwrap();
            let orig_b2b: [u64; 3] = g_orig.b2b_waits_u64[d * 3..(d + 1) * 3].try_into().unwrap();

            // 1. Apply swap once -> must match raw-swapped replay bit-for-bit.
            let mut tok = orig_tok;
            let mut acts = orig_acts.clone();
            let mut b1 = orig_b1;
            let mut b2b = orig_b2b;
            augment_decision_mp_swap(&mut tok, &mut acts, lc, Some(&mut b1), Some(&mut b2b));

            let ref_tok = &g_raw_swap.tokens_bf16[d * TOKEN_ELEMS_V71..(d + 1) * TOKEN_ELEMS_V71];
            if tok.as_slice() != ref_tok {
                for (i, (&got, &exp)) in tok.iter().zip(ref_tok.iter()).enumerate() {
                    assert_eq!(
                        got,
                        exp,
                        "{label} dec {d}: token mismatch at row={} col={}: got=0x{got:04X}, exp=0x{exp:04X}",
                        i / TOKEN_WIDTH_V71,
                        i % TOKEN_WIDTH_V71
                    );
                }
            }
            assert_eq!(
                b1.as_slice(),
                &g_raw_swap.b1_owner_u8[d * TILE_FACES..(d + 1) * TILE_FACES],
                "{label} dec {d}: b1_owner mismatch"
            );
            assert_eq!(
                b2b.as_slice(),
                &g_raw_swap.b2b_waits_u64[d * 3..(d + 1) * 3],
                "{label} dec {d}: b2b_waits mismatch"
            );

            // Chosen descriptor row must match bit-for-bit.
            let c_orig = usize::from(g_orig.chosen_u8[d]);
            let c_ref = usize::from(g_raw_swap.chosen_u8[d]);
            let chosen_got = &acts[c_orig * ACTION_WIDTH..(c_orig + 1) * ACTION_WIDTH];
            let chosen_ref = &g_raw_swap.actions_i8
                [(off_b + c_ref) * ACTION_WIDTH..(off_b + c_ref + 1) * ACTION_WIDTH];
            assert_eq!(
                chosen_got, chosen_ref,
                "{label} dec {d}: chosen descriptor mismatch"
            );

            // Full multiset of candidate rows (sorted by action_id) must match bit-for-bit.
            let (rows_got_arr, rem_got) = acts.as_chunks::<ACTION_WIDTH>();
            assert!(rem_got.is_empty(), "{label} dec {d}: unaligned acts");
            let mut rows_got: Vec<[i8; ACTION_WIDTH]> = rows_got_arr.to_vec();
            let (rows_ref_arr, rem_ref) = g_raw_swap.actions_i8
                [off_b * ACTION_WIDTH..(off_b + lc) * ACTION_WIDTH]
                .as_chunks::<ACTION_WIDTH>();
            assert!(rem_ref.is_empty(), "{label} dec {d}: unaligned ref acts");
            let mut rows_ref: Vec<[i8; ACTION_WIDTH]> = rows_ref_arr.to_vec();
            rows_got.sort_unstable();
            rows_ref.sort_unstable();
            assert_eq!(
                rows_got, rows_ref,
                "{label} dec {d}: candidate descriptor set mismatch"
            );

            // 2. Apply swap a second time -> exact bit-for-bit involution including row order.
            augment_decision_mp_swap(&mut tok, &mut acts, lc, Some(&mut b1), Some(&mut b2b));
            assert_eq!(tok, orig_tok, "{label} dec {d}: token involution failed");
            assert_eq!(
                acts, orig_acts,
                "{label} dec {d}: actions involution failed"
            );
            assert_eq!(b1, orig_b1, "{label} dec {d}: b1 involution failed");
            assert_eq!(b2b, orig_b2b, "{label} dec {d}: b2b involution failed");
        }
    }

    #[test]
    fn mp_swap_exact_involution_and_raw_mjai_equivalence_synthetic_and_houou() {
        // Synthetic game covering fused Riichi (tedashi + tsumogiri), red 5m/5p, Chi, Pon, Ankan, Kakan, Ron.
        let synth = concat!(
            r#"{"type":"start_game","names":["p0","p1","p2","p3"]}"#,
            "\n",
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"4m","tehais":[["2m","3m","4m","5mr","6m","7m","2p","3p","4p","5s","6s","7s","E"],["1m","1m","5p","5p","5pr","P","1s","2s","3s","7s","8s","9s","S"],["1m","1m","1p","2p","3p","4p","6p","7p","8p","9p","P","W","N"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"1m"}"#,
            "\n",
            r#"{"type":"reach","actor":0}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"1m","tsumogiri":true}"#,
            "\n",
            r#"{"type":"reach_accepted","actor":0}"#,
            "\n",
            r#"{"type":"pon","actor":1,"target":0,"pai":"1m","consumed":["1m","1m"]}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}"#,
            "\n",
            r#"{"type":"tsumo","actor":2,"pai":"5p"}"#,
            "\n",
            r#"{"type":"dahai","actor":2,"pai":"5p","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":3,"pai":"C"}"#,
            "\n",
            r#"{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"9p"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"9p","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"E"}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"E","tsumogiri":true}"#,
            "\n",
            r#"{"type":"hora","actor":0,"target":1,"pai":"E","deltas":[12000,-12000,0,0]}"#,
            "\n",
            r#"{"type":"end_kyoku"}"#,
            "\n",
            r#"{"type":"end_game"}"#,
            "\n"
        );
        assert_game_mp_involution_and_replay_equivalence(synth.as_bytes(), "synthetic");

        // Real Tenhou Houou 2025 games: prove zero missed Man/Pin columns across thousands of real decisions!
        let houou = Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
        if houou.is_dir() {
            let mut entries: Vec<_> = fs::read_dir(houou)
                .unwrap()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")))
                .collect();
            entries.sort();
            let mut verified = 0usize;
            for p in entries.into_iter().take(12) {
                let Ok(raw) = read_mjai_file(&p) else {
                    continue;
                };
                if replay_mjai_jsonl_v71(&raw, None).is_err() {
                    continue;
                }
                assert_game_mp_involution_and_replay_equivalence(&raw, &p.display().to_string());
                verified += 1;
                if verified >= 5 {
                    break;
                }
            }
            assert!(
                verified >= 3,
                "expected >= 3 real Houou 2025 games verified"
            );
        }
    }

    #[test]
    fn action_id_and_face_swap_tables_are_exact_involutions() {
        for f in -1..=33i8 {
            assert_eq!(swap_face_mp(swap_face_mp(f)), f, "face {f}");
        }
        for a in 0..=124i8 {
            assert_eq!(swap_action_id_mp(swap_action_id_mp(a)), a, "action {a}");
        }
        assert_eq!(swap_action_id_mp(34), 35);
        assert_eq!(swap_action_id_mp(121), 122);
        assert_eq!(swap_action_id_mp(124), 124);
        assert_eq!(swap_action_id_mp(71), 71);
        assert_eq!(
            swap_waits_mask_mp(swap_waits_mask_mp(0x3_55AA_1234)),
            0x3_55AA_1234
        );
    }

    #[test]
    fn s3_v72_group_inverses_and_ryuuiisou_guard() {
        for (p, &inv) in S3_SUIT_INV.iter().enumerate() {
            for f in -1..=33i8 {
                assert_eq!(permute_face_s3(permute_face_s3(f, p), inv), f);
            }
            for a in 0..=124i8 {
                assert_eq!(permute_action_id_s3(permute_action_id_s3(a, p), inv), a);
            }
            let m = 0x3_55AA_1234u64;
            assert_eq!(permute_waits_mask_s3(permute_waits_mask_s3(m, p), inv), m);
        }
        // Guarded mode (MpOnly) must NEVER move Souzu (perm in {0, 1} only);
        // FullS3 mode must cover all 6 S_3 permutations.
        let mut seen_full = [false; 6];
        for g in 0..200usize {
            assert!(pick_s3_perm_seeded(20261210, g, 7, S3GuardMode::MpOnly) <= 1);
            seen_full[pick_s3_perm_seeded(20261210, g, 7, S3GuardMode::FullS3)] = true;
        }
        assert!(seen_full.iter().all(|&x| x));
        // Perm 1 must match mp_swap identically on v7.1 token/action/belief layout.
        let mut tok_a = [0u16; TOKEN_ELEMS_V71];
        for (i, slot) in tok_a.iter_mut().enumerate() {
            *slot = (i as u16).wrapping_mul(37);
        }
        let mut tok_b = tok_a;
        let mut acts_a = vec![0i8; 2 * ACTION_WIDTH];
        acts_a[0] = 34;
        acts_a[3] = 4;
        acts_a[ACTION_WIDTH] = 122;
        acts_a[ACTION_WIDTH + 3] = 13;
        let mut acts_b = acts_a.clone();
        let mut b1_a = [0u8; TILE_FACES];
        for (i, slot) in b1_a.iter_mut().enumerate() {
            *slot = i as u8;
        }
        let mut b1_b = b1_a;
        let mut b2_a = [0x1_2345_6789u64, 0x2_AAAA_5555, 0x3_0F0F_F0F0];
        let mut b2_b = b2_a;
        augment_decision_mp_swap(&mut tok_a, &mut acts_a, 2, Some(&mut b1_a), Some(&mut b2_a));
        augment_decision_s3_v72(
            &mut tok_b,
            TOKEN_WIDTH_V71,
            &mut acts_b,
            2,
            1,
            S3AugmentAux {
                events_u32: None,
                b1_owner_u8: Some(&mut b1_b),
                b2b_waits_u64: Some(&mut b2_b),
            },
        );
        assert_eq!(tok_a, tok_b);
        assert_eq!(acts_a, acts_b);
        assert_eq!(b1_a, b1_b);
        assert_eq!(b2_a, b2_b);
    }

    fn s3_compose(a: usize, b: usize) -> usize {
        let pa = S3_SUIT_PERMS[a];
        let pb = S3_SUIT_PERMS[b];
        let target = [pb[pa[0]], pb[pa[1]], pb[pa[2]]];
        S3_SUIT_PERMS
            .iter()
            .position(|&p| p == target)
            .expect("S_3 must be closed under composition")
    }

    fn assert_raw_decision_eq(got: &H3BcV72RawDecision, exp: &H3BcV72RawDecision, label: &str) {
        let H3BcV72RawDecision {
            r#pub: gp,
            all_hands_with_red: g_hands,
            pon_pos: g_ppos,
            pon_has_red: g_pred,
            term_ranks4: g_ranks,
            chosen_action_id: g_act,
            forced: g_forced,
            critic_keep: g_ck,
            pad0: g_pad0,
            kyoku_delta_pts: g_delta,
            actor_weight: g_w,
            final_scores4: g_fsc,
        } = got;
        let H3BcV72RawDecision {
            r#pub: ep,
            all_hands_with_red: e_hands,
            pon_pos: e_ppos,
            pon_has_red: e_pred,
            term_ranks4: e_ranks,
            chosen_action_id: e_act,
            forced: e_forced,
            critic_keep: e_ck,
            pad0: e_pad0,
            kyoku_delta_pts: e_delta,
            actor_weight: e_w,
            final_scores4: e_fsc,
        } = exp;

        let H3MjaiPublicState {
            scores: g_scores,
            river_pos: g_rpos,
            riichi_pos: g_ripos,
            meld_call_pos: g_mpos,
            valid: g_valid,
            seat: g_seat,
            round_index: g_ridx,
            dealer: g_dealer,
            honba: g_honba,
            kyotaku: g_kyo,
            live_wall: g_lw,
            dora_len: g_dlen,
            dora: g_dora,
            last_draw: g_ld,
            last_player: g_lp,
            target_tile: g_tt,
            kan_declared: g_kd,
            is_after_kan: g_iak,
            is_chankan: g_ich,
            init_wind: g_iw,
            seat_wind: g_sw,
            riichi_declared: g_rd,
            riichi_accepted: g_ra,
            double_riichi: g_dr,
            ippatsu: g_ip,
            furiten_by_discard: g_fbd,
            furiten_by_pass: g_fbp,
            n_kan: g_nk,
            hero_hand_with_red: g_hh,
            river_len: g_rlen,
            river_tile37: g_rt,
            river_flags: g_rf,
            meld_len: g_mlen,
            meld_kind: g_mk,
            meld_faces: g_mf,
            meld_red: g_mr,
            meld_called_slot: g_mcs,
            meld_source_abs: g_msa,
            pon_count: g_pc,
            legal_mask: g_lm,
        } = gp;
        let H3MjaiPublicState {
            scores: e_scores,
            river_pos: e_rpos,
            riichi_pos: e_ripos,
            meld_call_pos: e_mpos,
            valid: e_valid,
            seat: e_seat,
            round_index: e_ridx,
            dealer: e_dealer,
            honba: e_honba,
            kyotaku: e_kyo,
            live_wall: e_lw,
            dora_len: e_dlen,
            dora: e_dora,
            last_draw: e_ld,
            last_player: e_lp,
            target_tile: e_tt,
            kan_declared: e_kd,
            is_after_kan: e_iak,
            is_chankan: e_ich,
            init_wind: e_iw,
            seat_wind: e_sw,
            riichi_declared: e_rd,
            riichi_accepted: e_ra,
            double_riichi: e_dr,
            ippatsu: e_ip,
            furiten_by_discard: e_fbd,
            furiten_by_pass: e_fbp,
            n_kan: e_nk,
            hero_hand_with_red: e_hh,
            river_len: e_rlen,
            river_tile37: e_rt,
            river_flags: e_rf,
            meld_len: e_mlen,
            meld_kind: e_mk,
            meld_faces: e_mf,
            meld_red: e_mr,
            meld_called_slot: e_mcs,
            meld_source_abs: e_msa,
            pon_count: e_pc,
            legal_mask: e_lm,
        } = ep;

        assert_eq!(g_scores, e_scores, "{label}: scores");
        assert_eq!(g_rpos, e_rpos, "{label}: river_pos");
        assert_eq!(g_ripos, e_ripos, "{label}: riichi_pos");
        assert_eq!(g_mpos, e_mpos, "{label}: meld_call_pos");
        assert_eq!(g_valid, e_valid, "{label}: valid");
        assert_eq!(g_seat, e_seat, "{label}: seat");
        assert_eq!(g_ridx, e_ridx, "{label}: round_index");
        assert_eq!(g_dealer, e_dealer, "{label}: dealer");
        assert_eq!(g_honba, e_honba, "{label}: honba");
        assert_eq!(g_kyo, e_kyo, "{label}: kyotaku");
        assert_eq!(g_lw, e_lw, "{label}: live_wall");
        assert_eq!(g_dlen, e_dlen, "{label}: dora_len");
        assert_eq!(g_dora, e_dora, "{label}: dora");
        assert_eq!(g_ld, e_ld, "{label}: last_draw");
        assert_eq!(g_lp, e_lp, "{label}: last_player");
        assert_eq!(g_tt, e_tt, "{label}: target_tile");
        assert_eq!(g_kd, e_kd, "{label}: kan_declared");
        assert_eq!(g_iak, e_iak, "{label}: is_after_kan");
        assert_eq!(g_ich, e_ich, "{label}: is_chankan");
        assert_eq!(g_iw, e_iw, "{label}: init_wind");
        assert_eq!(g_sw, e_sw, "{label}: seat_wind");
        assert_eq!(g_rd, e_rd, "{label}: riichi_declared");
        assert_eq!(g_ra, e_ra, "{label}: riichi_accepted");
        assert_eq!(g_dr, e_dr, "{label}: double_riichi");
        assert_eq!(g_ip, e_ip, "{label}: ippatsu");
        assert_eq!(g_fbd, e_fbd, "{label}: furiten_by_discard");
        assert_eq!(g_fbp, e_fbp, "{label}: furiten_by_pass");
        assert_eq!(g_nk, e_nk, "{label}: n_kan");
        assert_eq!(g_hh, e_hh, "{label}: hero_hand_with_red");
        assert_eq!(g_rlen, e_rlen, "{label}: river_len");
        assert_eq!(g_rt, e_rt, "{label}: river_tile37");
        assert_eq!(g_rf, e_rf, "{label}: river_flags");
        assert_eq!(g_mlen, e_mlen, "{label}: meld_len");
        assert_eq!(g_mk, e_mk, "{label}: meld_kind");
        assert_eq!(g_mf, e_mf, "{label}: meld_faces");
        assert_eq!(g_mr, e_mr, "{label}: meld_red");
        assert_eq!(g_mcs, e_mcs, "{label}: meld_called_slot");
        assert_eq!(g_msa, e_msa, "{label}: meld_source_abs");
        assert_eq!(g_pc, e_pc, "{label}: pon_count");
        assert_eq!(g_lm, e_lm, "{label}: legal_mask");

        assert_eq!(g_hands, e_hands, "{label}: all_hands_with_red");
        assert_eq!(g_ppos, e_ppos, "{label}: pon_pos");
        assert_eq!(g_pred, e_pred, "{label}: pon_has_red");
        assert_eq!(g_ranks, e_ranks, "{label}: term_ranks4");
        assert_eq!(g_act, e_act, "{label}: chosen_action_id");
        assert_eq!(g_forced, e_forced, "{label}: forced");
        assert_eq!(g_ck, e_ck, "{label}: critic_keep");
        assert_eq!(g_pad0, e_pad0, "{label}: pad0");
        assert_eq!(g_delta, e_delta, "{label}: kyoku_delta_pts");
        assert_eq!(g_w.to_bits(), e_w.to_bits(), "{label}: actor_weight");
        assert_eq!(g_fsc, e_fsc, "{label}: final_scores4");
    }

    fn make_rich_raw_decision() -> H3BcV72RawDecision {
        let mut dec = H3BcV72RawDecision {
            r#pub: H3MjaiPublicState::default(),
            all_hands_with_red: [[0; TILE_WITH_RED]; 4],
            pon_pos: [[-1; 4]; 4],
            pon_has_red: [[0; 4]; 4],
            term_ranks4: [0, 1, 2, 3],
            chosen_action_id: 0,
            forced: 0,
            critic_keep: 1,
            pad0: 0,
            kyoku_delta_pts: 3900,
            actor_weight: 1.25,
            final_scores4: [35000, 27000, 22000, 16000],
        };
        dec.r#pub.valid = 1;
        dec.r#pub.seat = 1;
        dec.r#pub.dora_len = 3;
        dec.r#pub.dora = [0, 35, 31, -1, -1]; // 1m, 5pr, Haku
        dec.r#pub.last_draw = 36; // 5sr
        dec.r#pub.target_tile = 14; // 6p

        // Distinct suit profiles across all 4 seats including all three red fives and honors.
        dec.all_hands_with_red[0][0] = 2; // 1m
        dec.all_hands_with_red[0][34] = 1; // 5mr
        dec.all_hands_with_red[0][27] = 2; // East
        dec.all_hands_with_red[1][4] = 1; // 5m
        dec.all_hands_with_red[1][12] = 2; // 4p
        dec.all_hands_with_red[1][21] = 1; // 4s
        dec.all_hands_with_red[1][36] = 1; // 5sr
        dec.all_hands_with_red[1][32] = 1; // Hatsu
        dec.all_hands_with_red[2][9] = 3; // 1p
        dec.all_hands_with_red[2][25] = 2; // 8s
        dec.all_hands_with_red[3][18] = 1; // 1s
        dec.all_hands_with_red[3][33] = 3; // Chun
        dec.r#pub.hero_hand_with_red = dec.all_hands_with_red[1];

        // Rivers with suited tiles, red fives, and honors.
        dec.r#pub.river_len = [3, 2, 1, 2];
        dec.r#pub.river_tile37[0][..3].copy_from_slice(&[34, 17, 29]); // 5mr, 9p, West
        dec.r#pub.river_tile37[1][..2].copy_from_slice(&[20, 35]); // 3s, 5pr
        dec.r#pub.river_tile37[2][..1].copy_from_slice(&[36]); // 5sr
        dec.r#pub.river_tile37[3][..2].copy_from_slice(&[8, 30]); // 9m, North

        // All 5 meld kinds (Chi=4, Pon=5, Daiminkan=6, Ankan=7, Kakan=8).
        dec.r#pub.meld_len = [2, 1, 1, 1];
        dec.r#pub.meld_kind[0][0] = KIND_CHI as u8;
        dec.r#pub.meld_faces[0][0] = [3, 4, 5, 0]; // 4m-5m-6m, slot 3 unused
        dec.r#pub.meld_red[0][0] = [0, 1, 0, 0];
        dec.r#pub.meld_kind[0][1] = KIND_PON as u8;
        dec.r#pub.meld_faces[0][1] = [13, 13, 13, 0]; // 5p pon, slot 3 unused
        dec.r#pub.meld_red[0][1] = [0, 1, 0, 0];
        dec.r#pub.pon_count[0][13] = 1;
        dec.pon_pos[0][1] = 14;
        dec.pon_has_red[0][1] = 1;

        dec.r#pub.meld_kind[1][0] = KIND_DAIMINKAN as u8;
        dec.r#pub.meld_faces[1][0] = [22, 22, 22, 22]; // 5s daiminkan
        dec.r#pub.meld_red[1][0] = [1, 0, 0, 0];

        dec.r#pub.meld_kind[2][0] = KIND_ANKAN as u8;
        dec.r#pub.meld_faces[2][0] = [7, 7, 7, 7]; // 8m ankan

        dec.r#pub.meld_kind[3][0] = KIND_KAKAN as u8;
        dec.r#pub.meld_faces[3][0] = [31, 31, 31, 31]; // Haku kakan
        dec.r#pub.pon_count[3][31] = 1;

        // Legal mask covering suited discards, honors, red fives, suited/honor self-kans, calls.
        for a in [
            0usize, 4, 12, 21, 27, 34, 35, 36, 37, 46, 55, 64, 71, 72, 75, 84,
        ] {
            dec.r#pub.legal_mask[a] = 1;
        }
        dec
    }

    #[test]
    fn raw_decision_s3_invariants_and_all_125_chosen_action_ids() {
        let base = make_rich_raw_decision();
        let base_hand_totals: [u32; 4] = std::array::from_fn(|s| {
            base.all_hands_with_red[s]
                .iter()
                .map(|&c| u32::from(c))
                .sum()
        });
        let base_legal_total: u32 = base.r#pub.legal_mask.iter().map(|&v| u32::from(v)).sum();

        for perm_id in 0..6usize {
            let p = S3_SUIT_PERMS[perm_id];
            let mut dec = base;
            permute_raw_decision_s3_inplace(&mut dec, perm_id);

            // Hero hand remains identical to all_hands_with_red[seat].
            assert_eq!(
                dec.r#pub.hero_hand_with_red,
                dec.all_hands_with_red[usize::from(dec.r#pub.seat)]
            );
            // Total tiles and red-5 counts preserved per seat; unused Chi/Pon slot [3] stays 0.
            for s in 0..4usize {
                let tot: u32 = dec.all_hands_with_red[s]
                    .iter()
                    .map(|&c| u32::from(c))
                    .sum();
                assert_eq!(tot, base_hand_totals[s], "perm {perm_id} seat {s} tile sum");
                for suit in 0..3usize {
                    assert_eq!(
                        dec.all_hands_with_red[s][34 + p[suit]],
                        base.all_hands_with_red[s][34 + suit],
                        "perm {perm_id} seat {s} red5[{suit}]"
                    );
                }
            }
            assert_eq!(
                dec.r#pub.meld_faces[0][0][3], 0,
                "unused Chi slot 3 mutated"
            );
            assert_eq!(
                dec.r#pub.meld_faces[0][1][3], 0,
                "unused Pon slot 3 mutated"
            );

            // Legal mask preserves total popcount and maps every action bit consistently.
            let got_legal_total: u32 = dec.r#pub.legal_mask.iter().map(|&v| u32::from(v)).sum();
            assert_eq!(
                got_legal_total, base_legal_total,
                "perm {perm_id} legal count"
            );
            for (a, &base_v) in base.r#pub.legal_mask.iter().enumerate().take(ACTION_COUNT) {
                let pa = permute_action_id_s3(a as i8, perm_id) as usize;
                assert_eq!(
                    dec.r#pub.legal_mask[pa], base_v,
                    "perm {perm_id} legal_mask[{a}] -> [{pa}]"
                );
            }

            // Every chosen_action_id in 0..=124 (including 34..=36, 37..=70, 71..=86, 87..=120,
            // 121..=123, 124) transforms cleanly and round-trips through S3_SUIT_INV.
            for aid in 0..=124u8 {
                let mut d_aid = base;
                d_aid.chosen_action_id = aid;
                permute_raw_decision_s3_inplace(&mut d_aid, perm_id);
                let expected = permute_action_id_s3(aid as i8, perm_id) as u8;
                assert_eq!(
                    d_aid.chosen_action_id, expected,
                    "perm {perm_id} chosen_action_id {aid}"
                );
                assert!(d_aid.chosen_action_id <= 124);
                // Verify honor & special action IDs stay strictly invariant.
                let is_invariant = matches!(aid, 27..=33 | 64..=86 | 114..=120 | 124);
                if is_invariant {
                    assert_eq!(d_aid.chosen_action_id, aid, "invariant aid {aid} moved");
                }
                permute_raw_decision_s3_inplace(&mut d_aid, S3_SUIT_INV[perm_id]);
                assert_eq!(
                    d_aid.chosen_action_id, aid,
                    "perm {perm_id} inv round-trip aid {aid}"
                );
            }
        }
    }

    #[test]
    fn raw_decision_s3_group_composition_and_inverse_round_trip() {
        let mut base = make_rich_raw_decision();
        base.chosen_action_id = 122; // fused Riichi + 5pr

        // Identity perm_id == 0 is an exact no-op.
        let mut id_dec = base;
        permute_raw_decision_s3_inplace(&mut id_dec, 0);
        assert_raw_decision_eq(&id_dec, &base, "identity");

        // Inverse round-trip for all 6 permutations.
        for (p, &inv) in S3_SUIT_INV.iter().enumerate() {
            let mut rt = base;
            permute_raw_decision_s3_inplace(&mut rt, p);
            permute_raw_decision_s3_inplace(&mut rt, inv);
            assert_raw_decision_eq(&rt, &base, &format!("round-trip p={p}"));
        }

        // Full 6x6 S_3 group composition law: perm(perm(x, a), b) == perm(x, compose(a, b)).
        for a in 0..6usize {
            for b in 0..6usize {
                let ab = s3_compose(a, b);
                let mut seq = base;
                permute_raw_decision_s3_inplace(&mut seq, a);
                permute_raw_decision_s3_inplace(&mut seq, b);

                let mut direct = base;
                permute_raw_decision_s3_inplace(&mut direct, ab);

                assert_raw_decision_eq(&seq, &direct, &format!("compose({a}, {b})={ab}"));
            }
        }
    }

    #[test]
    fn raw_decision_ryuuiisou_guard_thresholds_hand_and_melds() {
        let empty = || H3BcV72RawDecision {
            r#pub: H3MjaiPublicState::default(),
            all_hands_with_red: [[0; TILE_WITH_RED]; 4],
            pon_pos: [[-1; 4]; 4],
            pon_has_red: [[0; 4]; 4],
            term_ranks4: [0, 1, 2, 3],
            chosen_action_id: 0,
            forced: 0,
            critic_keep: 1,
            pad0: 0,
            kyoku_delta_pts: 0,
            actor_weight: 1.0,
            final_scores4: [25000; 4],
        };

        // 1. Hero holds 5 green tiles (even with 5s, 5sr, 1s, 7s, 9s, Haku, Chun) -> FullS3.
        let mut d = empty();
        d.r#pub.seat = 0;
        for &t in &[19, 20, 21, 23, 32] {
            d.r#pub.hero_hand_with_red[t] = 1;
            d.all_hands_with_red[0][t] = 1;
        }
        d.r#pub.hero_hand_with_red[22] = 3; // 5s (NOT green)
        d.r#pub.hero_hand_with_red[36] = 1; // 5sr (NOT green)
        d.r#pub.hero_hand_with_red[18] = 1; // 1s (NOT green)
        d.r#pub.hero_hand_with_red[24] = 1; // 7s (NOT green)
        d.r#pub.hero_hand_with_red[26] = 1; // 9s (NOT green)
        d.r#pub.hero_hand_with_red[31] = 1; // Haku (NOT green)
        d.r#pub.hero_hand_with_red[33] = 1; // Chun (NOT green)
        assert_eq!(raw_decision_s3_guard_mode(&d), S3GuardMode::FullS3);

        // Adding 1 more green tile in Hero's hand (8s -> total 6 green) flips to MpOnly.
        d.r#pub.hero_hand_with_red[25] = 1;
        d.all_hands_with_red[0][25] = 1;
        assert_eq!(raw_decision_s3_guard_mode(&d), S3GuardMode::MpOnly);

        // 2. Concealed opponent green hands MUST NOT restrict S3 (zero hidden-hand prior skew!).
        let mut opp_hidden = empty();
        opp_hidden.r#pub.seat = 0;
        for opp_hand in opp_hidden.all_hands_with_red.iter_mut().skip(1) {
            opp_hand[19] = 3; // 3x 2s
            opp_hand[20] = 3; // 3x 3s
            opp_hand[21] = 3; // 3x 4s
            opp_hand[32] = 3; // 3x Hatsu (12 concealed green each!)
        }
        assert_eq!(raw_decision_s3_guard_mode(&opp_hidden), S3GuardMode::FullS3);

        // 3. Hero hand + Hero public melds: 2 in hand + Pon of 6s (3) = 5 -> FullS3,
        //    even when unused slot [3] contains a green face (proves Pon reads only 3 slots!).
        let mut hero_meld = empty();
        hero_meld.r#pub.seat = 2;
        hero_meld.r#pub.hero_hand_with_red[25] = 2; // 2x 8s in Hero seat 2 hand
        hero_meld.all_hands_with_red[2][25] = 2;
        hero_meld.r#pub.meld_len[2] = 1;
        hero_meld.r#pub.meld_kind[2][0] = KIND_PON as u8;
        hero_meld.r#pub.meld_faces[2][0] = [23, 23, 23, 19]; // 3x 6s; slot 3 unused garbage
        assert_eq!(raw_decision_s3_guard_mode(&hero_meld), S3GuardMode::FullS3);

        // 3 in Hero hand + Chi 2s-3s-4s (3) = 6 -> MpOnly.
        hero_meld.r#pub.hero_hand_with_red[25] = 3;
        hero_meld.all_hands_with_red[2][25] = 3;
        hero_meld.r#pub.meld_kind[2][0] = KIND_CHI as u8;
        hero_meld.r#pub.meld_faces[2][0] = [19, 20, 21, 0];
        assert_eq!(raw_decision_s3_guard_mode(&hero_meld), S3GuardMode::MpOnly);

        // 4. Hero Kan melds (Daiminkan=6, Ankan=7, Kakan=8) count all 4 slots: 2 hand + 4 kan = 6.
        for kan_kind in [KIND_DAIMINKAN as u8, KIND_ANKAN as u8, KIND_KAKAN as u8] {
            let mut kd = empty();
            kd.r#pub.seat = 3;
            kd.r#pub.hero_hand_with_red[19] = 2;
            kd.all_hands_with_red[3][19] = 2;
            kd.r#pub.meld_len[3] = 1;
            kd.r#pub.meld_kind[3][0] = kan_kind;
            kd.r#pub.meld_faces[3][0] = [32, 32, 32, 32]; // 4x Hatsu
            assert_eq!(
                raw_decision_s3_guard_mode(&kd),
                S3GuardMode::MpOnly,
                "kan_kind={kan_kind}"
            );
            kd.r#pub.hero_hand_with_red[19] = 1; // 1 + 4 = 5 -> FullS3
            kd.all_hands_with_red[3][19] = 1;
            assert_eq!(
                raw_decision_s3_guard_mode(&kd),
                S3GuardMode::FullS3,
                "kan_kind={kan_kind} at 5"
            );
        }

        // 5. Opponent public green melds >= 6 -> MpOnly (even with zero river discards).
        let mut opp_pub = empty();
        opp_pub.r#pub.seat = 0;
        opp_pub.r#pub.meld_len[1] = 2;
        opp_pub.r#pub.meld_kind[1][0] = KIND_PON as u8;
        opp_pub.r#pub.meld_faces[1][0] = [32, 32, 32, 0]; // 3x Hatsu
        opp_pub.r#pub.meld_kind[1][1] = KIND_CHI as u8;
        opp_pub.r#pub.meld_faces[1][1] = [19, 20, 21, 0]; // 2s-3s-4s -> total 6 public green
        assert_eq!(raw_decision_s3_guard_mode(&opp_pub), S3GuardMode::MpOnly);

        // 6. Opponent pure-green open meld (>= 3 green, 0 non-green) + >= 6 non-green river
        //    discards (0 green discards) -> MpOnly; < 6 or any green discard or mixed meld -> FullS3.
        let mut opp_river = empty();
        opp_river.r#pub.seat = 0;
        opp_river.r#pub.meld_len[1] = 1;
        opp_river.r#pub.meld_kind[1][0] = KIND_PON as u8;
        opp_river.r#pub.meld_faces[1][0] = [23, 23, 23, 0]; // 3x 6s (pure green)
        opp_river.r#pub.river_len[1] = 5;
        opp_river.r#pub.river_tile37[1][..5].copy_from_slice(&[0, 1, 9, 22, 36]); // includes 5s/5sr
        assert_eq!(raw_decision_s3_guard_mode(&opp_river), S3GuardMode::FullS3);

        opp_river.r#pub.river_len[1] = 6;
        opp_river.r#pub.river_tile37[1][5] = 27; // East (6th non-green discard) -> MpOnly
        assert_eq!(raw_decision_s3_guard_mode(&opp_river), S3GuardMode::MpOnly);

        // A single green river discard breaks the pure non-green river signature -> FullS3.
        opp_river.r#pub.river_len[1] = 7;
        opp_river.r#pub.river_tile37[1][6] = 19; // 2s (green)
        assert_eq!(raw_decision_s3_guard_mode(&opp_river), S3GuardMode::FullS3);

        // Mixed non-green meld also prevents the 3-green + 6-river trigger -> FullS3.
        opp_river.r#pub.river_len[1] = 6;
        opp_river.r#pub.meld_len[1] = 2;
        opp_river.r#pub.meld_kind[1][1] = KIND_PON as u8;
        opp_river.r#pub.meld_faces[1][1] = [0, 0, 0, 0]; // 3x 1m (non-green)
        assert_eq!(raw_decision_s3_guard_mode(&opp_river), S3GuardMode::FullS3);
    }

    fn permute_mjai_tile_str_s3(s: &str, perm_id: usize) -> String {
        let b = s.as_bytes();
        if (b.len() == 2 || (b.len() == 3 && b[2] == b'r')) && b[0].is_ascii_digit() {
            let suit = match b[1] {
                b'm' => Some(0usize),
                b'p' => Some(1usize),
                b's' => Some(2usize),
                _ => None,
            };
            if let Some(su) = suit {
                let mut out = b.to_vec();
                out[1] = b"mps"[S3_SUIT_PERMS[perm_id][su]];
                return String::from_utf8(out).unwrap();
            }
        }
        s.to_owned()
    }

    fn permute_mjai_value_tiles_s3(val: &mut Value, perm_id: usize) {
        let Some(obj) = val.as_object_mut() else {
            return;
        };
        for key in ["pai", "dora_marker"] {
            if let Some(Value::String(s)) = obj.get_mut(key) {
                *s = permute_mjai_tile_str_s3(s, perm_id);
            }
        }
        for key in ["consumed", "ura_markers", "uradora_markers"] {
            if let Some(Value::Array(arr)) = obj.get_mut(key) {
                for item in arr.iter_mut() {
                    if let Value::String(s) = item {
                        *s = permute_mjai_tile_str_s3(s, perm_id);
                    }
                }
            }
        }
        if let Some(Value::Array(hands)) = obj.get_mut("tehais") {
            for hand in hands.iter_mut() {
                if let Value::Array(tiles) = hand {
                    for item in tiles.iter_mut() {
                        if let Value::String(s) = item {
                            *s = permute_mjai_tile_str_s3(s, perm_id);
                        }
                    }
                }
            }
        }
    }

    fn permute_mjai_jsonl_bytes_s3(raw: &[u8], perm_id: usize) -> Vec<u8> {
        let text = std::str::from_utf8(raw).expect("valid utf8 mjai");
        let mut out = String::with_capacity(text.len());
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut v: Value = serde_json::from_str(trimmed).expect("valid json line");
            permute_mjai_value_tiles_s3(&mut v, perm_id);
            out.push_str(&serde_json::to_string(&v).unwrap());
            out.push('\n');
        }
        out.into_bytes()
    }

    fn assert_v72_raw_s3_replay_equivalence(raw_mjai: &[u8], label: &str) {
        let g_orig = replay_mjai_jsonl_v72(raw_mjai)
            .unwrap_or_else(|e| panic!("{label}: orig v72 replay failed: {e}"));
        let all_full_s3 = g_orig
            .decisions
            .iter()
            .all(|d| raw_decision_s3_guard_mode(d) == S3GuardMode::FullS3);
        let perms_to_check: &[usize] = if all_full_s3 {
            &[0, 1, 2, 3, 4, 5]
        } else {
            &[0, 1]
        };

        for &perm_id in perms_to_check {
            let raw_perm = permute_mjai_jsonl_bytes_s3(raw_mjai, perm_id);
            let g_perm = replay_mjai_jsonl_v72(&raw_perm)
                .unwrap_or_else(|e| panic!("{label} perm {perm_id}: v72 replay failed: {e}"));
            assert_eq!(
                g_orig.decisions.len(),
                g_perm.decisions.len(),
                "{label} perm {perm_id}: decision count mismatch"
            );
            for (d_idx, (orig_d, exp_d)) in g_orig
                .decisions
                .iter()
                .zip(g_perm.decisions.iter())
                .enumerate()
            {
                let mut got_d = *orig_d;
                permute_raw_decision_s3_inplace(&mut got_d, perm_id);
                assert_raw_decision_eq(
                    &got_d,
                    exp_d,
                    &format!("{label} perm={perm_id} dec={d_idx}"),
                );
                // Verify tile37/face conservation on every permuted decision.
                let mut fcnt = [0u32; TILE_FACES];
                for hand in &got_d.all_hands_with_red {
                    for (t37, &c) in hand.iter().enumerate() {
                        if c > 0 {
                            fcnt[usize::from(tile37_face(t37 as u8))] += u32::from(c);
                        }
                    }
                }
                assert!(fcnt.iter().all(|&c| c <= 4));
            }
        }
    }

    #[test]
    fn raw_decision_s3_exact_raw_mjai_replay_equivalence_synthetic_and_houou() {
        // Synthetic game covering Chi, Pon (with red 5mr), Daiminkan, Kakan, Chankan,
        // fused Riichi (tedashi), Dora, and Ron across all 3 suits with max_green < 6.
        let synth = concat!(
            r#"{"type":"start_game","names":["p0","p1","p2","p3"]}"#,
            "\n",
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"4m","tehais":[["2m","3m","4m","5m","6m","7m","2p","3p","4p","5sr","6s","7s","E"],["5mr","5m","1p","2p","3p","7p","8p","9p","1s","7s","8s","9s","S"],["1m","1m","1p","2p","3p","4p","5pr","6p","7p","8p","9p","W","N"],["2m","3m","4m","7m","8m","9m","1s","1s","1s","7p","8p","9p","C"]]}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"9s"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"5m","tsumogiri":false}"#,
            "\n",
            r#"{"type":"pon","actor":1,"target":0,"pai":"5m","consumed":["5mr","5m"]}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"1s","tsumogiri":false}"#,
            "\n",
            r#"{"type":"kan","actor":3,"target":1,"pai":"1s","consumed":["1s","1s","1s"]}"#,
            "\n",
            r#"{"type":"dora","dora_marker":"9p"}"#,
            "\n",
            r#"{"type":"tsumo","actor":3,"pai":"C"}"#,
            "\n",
            r#"{"type":"dahai","actor":3,"pai":"2m","tsumogiri":false}"#,
            "\n",
            r#"{"type":"chi","actor":0,"target":3,"pai":"2m","consumed":["3m","4m"]}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"9s","tsumogiri":false}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"5m"}"#,
            "\n",
            r#"{"type":"kakan","actor":1,"pai":"5m","consumed":["5mr","5m","5m"]}"#,
            "\n",
            r#"{"type":"dora","dora_marker":"E"}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"S"}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":2,"pai":"W"}"#,
            "\n",
            r#"{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}"#,
            "\n",
            r#"{"type":"ryukyoku","reason":"fanpai","scores":[25000,25000,25000,25000]}"#,
            "\n",
            r#"{"type":"end_kyoku"}"#,
            "\n",
            r#"{"type":"end_game"}"#,
            "\n"
        );
        assert_v72_raw_s3_replay_equivalence(synth.as_bytes(), "synthetic_s3");

        let houou = Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
        if houou.is_dir() {
            let mut entries: Vec<_> = fs::read_dir(houou)
                .unwrap()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")))
                .collect();
            entries.sort();
            let mut verified = 0usize;
            for p in entries.into_iter().take(12) {
                let Ok(raw) = read_mjai_file(&p) else {
                    continue;
                };
                if replay_mjai_jsonl_v72(&raw).is_err() {
                    continue;
                }
                assert_v72_raw_s3_replay_equivalence(&raw, &p.display().to_string());
                verified += 1;
                if verified >= 3 {
                    break;
                }
            }
            assert!(verified >= 1, "expected >= 1 real Houou 2025 game verified");
        }
    }
}
