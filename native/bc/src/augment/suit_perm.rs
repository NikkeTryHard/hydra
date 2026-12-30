use super::tile_map::{SEAT_COL_RIVER_MAN_RATIO, SEAT_COL_RIVER_PIN_RATIO, SEAT_ROW_FIRST};
use crate::mahjax_wire::{ACTION_WIDTH, TILE_FACES};
use crate::mahjax_wire_v71::TOKEN_WIDTH_V71;
use crate::rng::{SPLITMIX_GAMMA, SPLITMIX_MUL1, SPLITMIX_SEED_XOR, splitmix64_finalize};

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
