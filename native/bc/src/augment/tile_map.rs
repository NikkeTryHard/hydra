use super::suit_perm::{S3_SUIT_PERMS, S3GuardMode, permute_action_id_s3, permute_face_s3};
use crate::mahjax_wire::{TILE_FACES, TILE_WITH_RED, tile37_face};
use crate::replay_v72::H3BcV72RawDecision;

pub(super) const SEAT_ROW_FIRST: usize = TILE_FACES; // rows 34..37
pub(super) const SEAT_COL_RIVER_MAN_RATIO: usize = 45;
pub(super) const SEAT_COL_RIVER_PIN_RATIO: usize = 46;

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
pub(crate) const fn swap_waits_mask_mp(mask: u64) -> u64 {
    let man = mask & 0x1FF;
    let pin = (mask >> 9) & 0x1FF;
    (mask & !0x3_FFFF) | (man << 9) | pin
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
        *d = super::permute_tile37_s3(*d, perm_id);
    }

    // 2. `last_draw` and `target_tile` (`i8` tile37, or `-1` when absent).
    dec.r#pub.last_draw = super::permute_tile37_s3(dec.r#pub.last_draw, perm_id);
    dec.r#pub.target_tile = super::permute_tile37_s3(dec.r#pub.target_tile, perm_id);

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
