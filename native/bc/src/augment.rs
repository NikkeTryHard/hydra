//! Exact 2x `m <-> p` (Man <-> Pin) suit-swap symmetry augmentation for Hydra3 v7.1 decisions.
//!
//! Swapping Man (`0..9`, red `34`) and Pin (`9..18`, red `35`) while leaving Sou (`18..27`, red
//! `36`) and Honors (`27..34`) fixed is 100% rule-invariant in Riichi Mahjong (including
//! Ryuuiisou, which only involves Sou and Green Dragon, and dora indicator wraparound within
//! each suit).

use super::mahjax_wire::{ACTION_WIDTH, TILE_FACES};
use super::mahjax_wire_v71::{TOKEN_ELEMS_V71, TOKEN_WIDTH_V71};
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

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use serde_json::Value;

    use super::*;
    use crate::decompress::read_mjai_file;
    use crate::replay_v71::replay_mjai_jsonl_v71;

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
}
