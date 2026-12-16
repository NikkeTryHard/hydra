//! Bit-exact Hydra3 v7.1 `[39, 64]` BF16 token wire, fused single-step Riichi
//! `[K, 16]` `i8` action descriptors (`0..124`), and B1/B2/B3 ground-truth packers.
//! Matches `v71_wire_abi.txt` (§1–§7) and `mahcu/include/mahcu/token_wire_v71.hpp` bit-for-bit.

use super::mahjax_wire::{
    ACTION_CHI_L, ACTION_CHI_R_RED, ACTION_COUNT, ACTION_KYUUSHU, ACTION_OPEN_KAN, ACTION_PON,
    ACTION_PON_RED, ACTION_RIICHI, ACTION_RON, ACTION_TSUMO, ACTION_TSUMOGIRI, ACTION_WIDTH,
    KIND_ANKAN, KIND_CHI, KIND_DAIMINKAN, KIND_KAKAN, KIND_PON, KIND_RIICHI_DISCARD, SOURCE_ABSENT,
    TILE_FACES, TILE_WITH_RED, TOKEN_COUNT, WireState, f32_to_bf16, red_tile37_for_face,
    tile37_face, tile37_is_red,
};
use super::shanten_v71::{
    NodePhase, ShantenInput, ShantenTable, ShantenV71Out, compute_shanten_v71,
    opponent_tenpai_and_waits,
};

pub(crate) const TOKEN_WIDTH_V71: usize = 64;
pub(crate) const TOKEN_ELEMS_V71: usize = TOKEN_COUNT * TOKEN_WIDTH_V71; // 2496
pub(crate) const ACTION_RIICHI_DISCARD_FIRST: usize = 87;
pub(crate) const ACTION_RIICHI_TSUMOGIRI: usize = 124;
pub(crate) const ACTION_COUNT_V71: usize = 125;

/// Precomputed `f32_to_bf16_rne(exp_f64(-0.08 * i))` for `i in 0..256` (CRC32 `0x1C8E9FF5`).
pub(crate) const RECENCY_STEP_LUT: [u16; 256] = [
    0x3F80, 0x3F6C, 0x3F5A, 0x3F49, 0x3F3A, 0x3F2C, 0x3F1E, 0x3F12, 0x3F07, 0x3EF9, 0x3EE6, 0x3ED4,
    0x3EC4, 0x3EB5, 0x3EA7, 0x3E9A, 0x3E8E, 0x3E83, 0x3E73, 0x3E60, 0x3E4F, 0x3E3F, 0x3E30, 0x3E23,
    0x3E16, 0x3E0B, 0x3E00, 0x3DEC, 0x3DDA, 0x3DC9, 0x3DBA, 0x3DAC, 0x3D9E, 0x3D92, 0x3D87, 0x3D79,
    0x3D66, 0x3D54, 0x3D44, 0x3D35, 0x3D27, 0x3D1A, 0x3D0E, 0x3D03, 0x3CF2, 0x3CE0, 0x3CCF, 0x3CBF,
    0x3CB0, 0x3CA3, 0x3C96, 0x3C8B, 0x3C80, 0x3C6C, 0x3C5A, 0x3C49, 0x3C3A, 0x3C2B, 0x3C1E, 0x3C12,
    0x3C07, 0x3BF9, 0x3BE6, 0x3BD4, 0x3BC4, 0x3BB5, 0x3BA7, 0x3B9A, 0x3B8E, 0x3B83, 0x3B72, 0x3B60,
    0x3B4F, 0x3B3F, 0x3B30, 0x3B22, 0x3B16, 0x3B0A, 0x3B00, 0x3AEC, 0x3ADA, 0x3AC9, 0x3ABA, 0x3AAB,
    0x3A9E, 0x3A92, 0x3A87, 0x3A79, 0x3A66, 0x3A54, 0x3A44, 0x3A35, 0x3A27, 0x3A1A, 0x3A0E, 0x3A03,
    0x39F2, 0x39E0, 0x39CE, 0x39BF, 0x39B0, 0x39A2, 0x3996, 0x398A, 0x397F, 0x396C, 0x395A, 0x3949,
    0x3939, 0x392B, 0x391E, 0x3912, 0x3907, 0x38F9, 0x38E6, 0x38D4, 0x38C4, 0x38B5, 0x38A7, 0x389A,
    0x388E, 0x3883, 0x3872, 0x385F, 0x384E, 0x383E, 0x3830, 0x3822, 0x3816, 0x380A, 0x37FF, 0x37EC,
    0x37DA, 0x37C9, 0x37B9, 0x37AB, 0x379E, 0x3792, 0x3787, 0x3779, 0x3765, 0x3754, 0x3743, 0x3734,
    0x3727, 0x371A, 0x370E, 0x3703, 0x36F2, 0x36DF, 0x36CE, 0x36BE, 0x36B0, 0x36A2, 0x3696, 0x368A,
    0x367F, 0x366C, 0x3659, 0x3649, 0x3639, 0x362B, 0x361E, 0x3612, 0x3607, 0x35F8, 0x35E5, 0x35D4,
    0x35C3, 0x35B4, 0x35A6, 0x359A, 0x358E, 0x3583, 0x3572, 0x355F, 0x354E, 0x353E, 0x3530, 0x3522,
    0x3516, 0x350A, 0x34FF, 0x34EB, 0x34D9, 0x34C9, 0x34B9, 0x34AB, 0x349E, 0x3492, 0x3486, 0x3478,
    0x3465, 0x3454, 0x3443, 0x3434, 0x3426, 0x341A, 0x340E, 0x3403, 0x33F2, 0x33DF, 0x33CE, 0x33BE,
    0x33AF, 0x33A2, 0x3396, 0x338A, 0x337F, 0x336B, 0x3359, 0x3348, 0x3339, 0x332B, 0x331E, 0x3312,
    0x3306, 0x32F8, 0x32E5, 0x32D3, 0x32C3, 0x32B4, 0x32A6, 0x329A, 0x328E, 0x3283, 0x3272, 0x325F,
    0x324E, 0x323E, 0x322F, 0x3222, 0x3215, 0x320A, 0x31FF, 0x31EB, 0x31D9, 0x31C8, 0x31B9, 0x31AB,
    0x319E, 0x3191, 0x3186, 0x3178, 0x3165, 0x3153, 0x3143, 0x3134, 0x3126, 0x3119, 0x310E, 0x3103,
    0x30F1, 0x30DF, 0x30CE, 0x30BE,
];

/// Precomputed `f32_to_bf16_rne(exp_f64(-0.15 * i))` for `i in 0..32` (CRC32 `0x7E7CD969`).
pub(crate) const RECENCY_TURN_LUT: [u16; 32] = [
    0x3F80, 0x3F5C, 0x3F3E, 0x3F23, 0x3F0C, 0x3EF2, 0x3ED0, 0x3EB3, 0x3E9A, 0x3E85, 0x3E64, 0x3E45,
    0x3E29, 0x3E12, 0x3DFB, 0x3DD8, 0x3DBA, 0x3DA0, 0x3D8A, 0x3D6D, 0x3D4C, 0x3D30, 0x3D17, 0x3D02,
    0x3CE0, 0x3CC1, 0x3CA6, 0x3C8F, 0x3C76, 0x3C53, 0x3C36, 0x3C1D,
];

#[derive(Clone, Copy)]
pub(crate) struct RuleFlagsV71 {
    pub round_limit: u8,
    pub enable_kiriage_mangan: bool,
    pub enable_west_round: bool,
    pub enable_tobi: bool,
    pub enable_agariyame: bool,
    pub public_observer_view: bool,
}

impl RuleFlagsV71 {
    pub(crate) const fn tenhou_hanchan() -> Self {
        Self {
            round_limit: 7,
            enable_kiriage_mangan: false,
            enable_west_round: true,
            enable_tobi: true,
            enable_agariyame: true,
            public_observer_view: false,
        }
    }
}

#[inline]
pub(crate) const fn dora_of_indicator(ind_face: usize) -> usize {
    if ind_face < 27 {
        let r = ind_face % 9;
        ind_face - r + if r == 8 { 0 } else { r + 1 }
    } else if ind_face < 31 {
        27 + (ind_face - 27 + 1) % 4
    } else {
        31 + (ind_face - 31 + 1) % 3
    }
}

#[inline]
const fn is_terminal_or_honor(f: usize) -> bool {
    f >= 27 || f.is_multiple_of(9) || f % 9 == 8
}

#[inline]
fn suji_val(genbutsu: &[bool; TILE_FACES], f: usize) -> f32 {
    if f >= 27 {
        return 0.0;
    }
    let (r, b) = (f % 9, f - (f % 9));
    if r <= 2 {
        f32::from(u8::from(genbutsu[b + r + 3]))
    } else if r >= 6 {
        f32::from(u8::from(genbutsu[b + r - 3]))
    } else {
        0.5 * f32::from(u8::from(genbutsu[b + r - 3]))
            + 0.5 * f32::from(u8::from(genbutsu[b + r + 3]))
    }
}

#[inline]
fn set_f(out: &mut [u16], idx: usize, v: f32) {
    out[idx] = f32_to_bf16(v);
}
#[inline]
fn set_b(out: &mut [u16], idx: usize, v: bool) {
    out[idx] = if v { 0x3F80 } else { 0 };
}

pub(crate) struct WireV71Prep {
    pub sh: ShantenV71Out,
    pub tiles_seen: [u8; TILE_FACES],
    pub dora_mult: [u8; TILE_FACES],
    pub dora_ind_cnt: [u8; TILE_FACES],
    pub own_red: [bool; TILE_FACES],
    pub pub_red: [bool; TILE_FACES],
    pub own_disc_mask: [[bool; TILE_FACES]; 4],
    pub genbutsu: [[bool; TILE_FACES]; 4],
    pub disc_recency: [[u16; TILE_FACES]; 4],
    pub tedashi_recency: [[u16; TILE_FACES]; 4],
    pub riichi_decl_face: [Option<usize>; 4],
    pub riichi_slot: [Option<usize>; 4],
    pub riichi_called: [bool; 4],
    pub last_tedashi_face: [Option<usize>; 4],
    pub tedashi_count: [u8; 4],
    pub suit_disc_cnt: [[u8; 4]; 4],
    pub nagashi_intact: [bool; 4],
    pub meld_cnt_seat: [[u8; TILE_FACES]; 4],
    pub meld_kind_flags: [[bool; 4]; TILE_FACES],
    pub meld_was_called: [bool; TILE_FACES],
    pub meld_called_tsumo: [bool; TILE_FACES],
    pub meld_src_seat: [[bool; 4]; TILE_FACES],
    pub meld_max_call_pos: [u16; TILE_FACES],
    pub is_discard_node: bool,
    pub holds_draw: bool,
    pub drawn_present: bool,
    pub drawn_face: i32,
    pub drawn_red: bool,
}

/// Computes public counts, genbutsu/recency tables, and exact shanten/ukeire once per decision.
pub(crate) fn prepare_v71(
    table: &ShantenTable,
    state: &WireState,
    actor: u8,
    legacy_legal: &[bool; ACTION_COUNT],
) -> WireV71Prep {
    let a_us = usize::from(actor);
    let is_discard_node =
        legacy_legal[..TILE_WITH_RED].iter().any(|&x| x) || legacy_legal[ACTION_TSUMOGIRI];
    let holds_draw = is_discard_node || legacy_legal[ACTION_TSUMO];
    let drawn_present =
        holds_draw && state.last_draw >= 0 && (state.last_draw as usize) < TILE_WITH_RED;
    let drawn_face = if drawn_present {
        i32::from(tile37_face(state.last_draw as u8))
    } else {
        -1
    };
    let drawn_red = drawn_present && tile37_is_red(state.last_draw as u8);

    let (mut pub_cnt, mut pub_red, mut own_red) =
        ([0u8; TILE_FACES], [false; TILE_FACES], [false; TILE_FACES]);
    for (f, slot) in own_red.iter_mut().enumerate() {
        *slot = red_tile37_for_face(f as u8)
            .is_some_and(|rt| state.hand_with_red[a_us][usize::from(rt)] > 0);
    }

    let (mut own_disc_mask, mut genbutsu) = ([[false; TILE_FACES]; 4], [[false; TILE_FACES]; 4]);
    let (mut disc_recency, mut tedashi_recency) =
        ([[0u16; TILE_FACES]; 4], [[0u16; TILE_FACES]; 4]);
    let (mut riichi_decl_face, mut riichi_slot, mut riichi_disc_pos) =
        ([None; 4], [None; 4], [0u16; 4]);
    let (mut riichi_called, mut last_tedashi_face, mut tedashi_count) =
        ([false; 4], [None; 4], [0u8; 4]);
    let (mut suit_disc_cnt, mut nagashi_intact) = ([[0u8; 4]; 4], [true; 4]);

    // Pass 1 over ALL rivers (accumulating own_disc_mask/genbutsu/recency BEFORE skipping gray!).
    for seat in 0..4usize {
        let rlen = state.river_len[seat];
        for (slot, r) in state.rivers[seat][..rlen].iter().enumerate() {
            let f = usize::from(tile37_face(r.tile37));
            if f >= TILE_FACES {
                continue;
            }
            let turns_ago = (rlen - 1 - slot).min(31);
            own_disc_mask[seat][f] = true;
            genbutsu[seat][f] = true;
            disc_recency[seat][f] = RECENCY_TURN_LUT[turns_ago];
            if !r.tsumogiri {
                tedashi_recency[seat][f] = RECENCY_TURN_LUT[turns_ago];
                last_tedashi_face[seat] = Some(f);
                tedashi_count[seat] = tedashi_count[seat].saturating_add(1);
            }
            if r.riichi {
                riichi_decl_face[seat] = Some(f);
                riichi_slot[seat] = Some(slot);
                riichi_disc_pos[seat] = r.history_pos;
                if r.gray {
                    riichi_called[seat] = true;
                }
            }
            suit_disc_cnt[seat][if f < 27 { f / 9 } else { 3 }] += 1;
            if r.gray || !is_terminal_or_honor(f) {
                nagashi_intact[seat] = false;
            }
            if !r.gray {
                pub_cnt[f] = pub_cnt[f].saturating_add(1);
                if tile37_is_red(r.tile37) {
                    pub_red[f] = true;
                }
            }
        }
    }
    for opp in 0..4usize {
        let rpos = riichi_disc_pos[opp];
        if (state.riichi_accepted[opp] || state.riichi_declared[opp]) && rpos > 0 {
            for seat in 0..4usize {
                for r in &state.rivers[seat][..state.river_len[seat]] {
                    if r.history_pos > rpos {
                        let f = usize::from(tile37_face(r.tile37));
                        if f < TILE_FACES {
                            genbutsu[opp][f] = true;
                        }
                    }
                }
            }
        }
    }

    // Pass 2 over ALL melds.
    let (mut meld_cnt_seat, mut meld_kind_flags) =
        ([[0u8; TILE_FACES]; 4], [[false; 4]; TILE_FACES]);
    let (mut meld_was_called, mut meld_called_tsumo) = ([false; TILE_FACES], [false; TILE_FACES]);
    let (mut meld_src_seat, mut meld_max_call_pos) = ([[false; 4]; TILE_FACES], [0u16; TILE_FACES]);
    for seat in 0..4usize {
        let rel = (seat + 4 - a_us) % 4;
        for m in &state.melds[seat][..state.meld_len[seat]] {
            let kflag: Option<usize> = match i32::from(m.kind) {
                KIND_CHI => Some(0),
                KIND_PON => Some(1),
                KIND_DAIMINKAN | KIND_KAKAN => Some(2),
                KIND_ANKAN => Some(3),
                _ => None,
            };
            for slot in 0..usize::from(m.count) {
                let f = usize::from(m.faces[slot]);
                if f >= TILE_FACES {
                    continue;
                }
                pub_cnt[f] = pub_cnt[f].saturating_add(1);
                if m.red[slot] {
                    pub_red[f] = true;
                }
                meld_cnt_seat[rel][f] = meld_cnt_seat[rel][f].saturating_add(1);
                if let Some(kf) = kflag {
                    meld_kind_flags[f][kf] = true;
                }
                meld_max_call_pos[f] = meld_max_call_pos[f].max(m.call_pos);
                if m.called_slot >= 0 && slot == m.called_slot as usize {
                    meld_was_called[f] = true;
                    if m.called_drawn {
                        meld_called_tsumo[f] = true;
                    }
                    if m.source_abs < 4 {
                        meld_src_seat[f][(usize::from(m.source_abs) + 4 - a_us) % 4] = true;
                    }
                }
            }
        }
    }

    // Pass 3 over open dora indicators.
    let (mut dora_mult, mut dora_ind_cnt) = ([0u8; TILE_FACES], [0u8; TILE_FACES]);
    for &d in state.dora.iter().take(state.dora_len.min(5)) {
        if d >= 0 {
            let f = usize::from(tile37_face(d as u8));
            if f < TILE_FACES {
                pub_cnt[f] = pub_cnt[f].saturating_add(1);
                if tile37_is_red(d as u8) {
                    pub_red[f] = true;
                }
                dora_ind_cnt[f] += 1;
                dora_mult[dora_of_indicator(f)] += 1;
            }
        }
    }
    let tiles_seen: [u8; TILE_FACES] =
        std::array::from_fn(|f| state.hand34[a_us][f].saturating_add(pub_cnt[f]).min(4));
    let sh = compute_shanten_v71(
        table,
        &ShantenInput {
            hand34: &state.hand34[a_us],
            meld_count: state.meld_len[a_us] as u8,
            phase: if is_discard_node {
                NodePhase::Discard
            } else {
                NodePhase::Response
            },
            tiles_seen: &tiles_seen,
            dora_mult: &dora_mult,
            own_red: &own_red,
            pub_red: &pub_red,
            own_discarded_river: &own_disc_mask[a_us],
        },
    );
    WireV71Prep {
        sh,
        tiles_seen,
        dora_mult,
        dora_ind_cnt,
        own_red,
        pub_red,
        own_disc_mask,
        genbutsu,
        disc_recency,
        tedashi_recency,
        riichi_decl_face,
        riichi_slot,
        riichi_called,
        last_tedashi_face,
        tedashi_count,
        suit_disc_cnt,
        nagashi_intact,
        meld_cnt_seat,
        meld_kind_flags,
        meld_was_called,
        meld_called_tsumo,
        meld_src_seat,
        meld_max_call_pos,
        is_discard_node,
        holds_draw,
        drawn_present,
        drawn_face,
        drawn_red,
    }
}

/// Expands a legacy 87-action legal mask into the v7.1 125-action fused-Riichi mask (`87..124`).
pub(crate) fn expand_legal_v71(
    state: &WireState,
    legacy_legal: &[bool; ACTION_COUNT],
    sh: &ShantenV71Out,
) -> [bool; ACTION_COUNT_V71] {
    let mut out = [false; ACTION_COUNT_V71];
    out[..ACTION_COUNT].copy_from_slice(legacy_legal);
    out[ACTION_RIICHI] = false;
    if legacy_legal[ACTION_RIICHI] {
        for (t37, &is_leg) in legacy_legal.iter().enumerate().take(TILE_WITH_RED) {
            let face = usize::from(tile37_face(t37 as u8));
            if is_leg && sh.riichi_tenpai[face] {
                out[ACTION_RIICHI_DISCARD_FIRST + t37] = true;
            }
        }
        if legacy_legal[ACTION_TSUMOGIRI]
            && state.last_draw >= 0
            && (state.last_draw as usize) < TILE_WITH_RED
        {
            let face = usize::from(tile37_face(state.last_draw as u8));
            if sh.riichi_tenpai[face] {
                out[ACTION_RIICHI_TSUMOGIRI] = true;
            }
        }
    }
    out
}

/// Encodes `[39, 64]` BF16 tokens directly into `out_bf16` (`2496` `u16`s).
pub(crate) fn encode_tokens_v71(
    state: &WireState,
    actor: u8,
    legal_v71: &[bool; ACTION_COUNT_V71],
    prep: &WireV71Prep,
    rules: RuleFlagsV71,
    out_bf16: &mut [u16],
) {
    debug_assert_eq!(out_bf16.len(), TOKEN_ELEMS_V71);
    out_bf16.fill(0);
    let (a_us, round_wind, cur_step) = (
        usize::from(actor),
        (state.round_index / 4) % 4,
        state.history_pos,
    );
    let meld_cnt_actor = state.meld_len[a_us];
    let target_face: i32 = if !prep.is_discard_node && state.target_tile >= 0 {
        i32::from(tile37_face(state.target_tile as u8))
    } else {
        -1
    };

    // A. Tile Tokens (rows 0..33)
    for f in 0..TILE_FACES {
        let base = f * TOKEN_WIDTH_V71;
        let (hc, held) = (state.hand34[a_us][f], state.hand34[a_us][f] > 0);
        let is_drawn = prep.drawn_present && prep.drawn_face == f as i32;
        let is_disc_legal = legal_v71[f]
            || red_tile37_for_face(f as u8).is_some_and(|rt| legal_v71[usize::from(rt)])
            || (is_drawn && legal_v71[ACTION_TSUMOGIRI]);

        set_f(out_bf16, base, f32::from(hc)); // col 0: RAW 0..4 (Edit Scorer invariant)
        set_b(out_bf16, base + 1, prep.own_red[f]); // col 1: RAW 0..1 (Edit Scorer invariant)
        set_b(out_bf16, base + 2, is_drawn);
        set_b(out_bf16, base + 3, is_drawn && prep.drawn_red);
        set_f(out_bf16, base + 4, f32::from(prep.tiles_seen[f]) * 0.25);
        set_f(out_bf16, base + 5, f32::from(4 - prep.tiles_seen[f]) * 0.25);
        set_b(out_bf16, base + 6, prep.pub_red[f]);
        set_f(
            out_bf16,
            base + 7,
            (f32::from(prep.dora_mult[f]) * 0.25).min(1.25),
        );
        set_f(out_bf16, base + 8, f32::from(prep.dora_ind_cnt[f]) * 0.25);
        let yakuhai = if f >= 31 {
            0.5
        } else if f >= 27 {
            let (w, rw, sw) = ((f - 27) as u8, round_wind, state.seat_wind[a_us]);
            if w == rw && w == sw {
                1.0
            } else if w == rw || w == sw {
                0.5
            } else {
                0.0
            }
        } else {
            0.0
        };
        set_f(out_bf16, base + 9, yakuhai);
        set_b(out_bf16, base + 10, target_face == f as i32);
        set_b(
            out_bf16,
            base + 11,
            prep.is_discard_node && held && !is_disc_legal,
        );
        set_b(out_bf16, base + 12, prep.tiles_seen[f] == 4);
        set_b(out_bf16, base + 13, prep.tiles_seen[f] == 3);
        set_b(out_bf16, base + 14, prep.own_disc_mask[a_us][f]);
        set_b(out_bf16, base + 15, is_disc_legal);
        set_b(out_bf16, base + 16, prep.sh.is_own_wait[f]);
        set_b(out_bf16, base + 17, prep.sh.is_effective_tile[f]);

        if prep.is_discard_node && held {
            let sh = &prep.sh;
            set_f(
                out_bf16,
                base + 18,
                f32::from((7 - sh.d_min[f]).max(0)) / 7.0,
            );
            set_f(
                out_bf16,
                base + 19,
                f32::from((7 - sh.d_norm[f]).max(0)) / 7.0,
            );
            if meld_cnt_actor == 0 {
                set_f(
                    out_bf16,
                    base + 20,
                    f32::from((7 - sh.d_pairs[f]).max(0)) / 7.0,
                );
                set_f(
                    out_bf16,
                    base + 21,
                    f32::from((7 - sh.d_orph[f]).max(0)) / 7.0,
                );
            }
            let keeps_best = sh.d_min[f] == sh.min_d_sh;
            set_b(out_bf16, base + 22, keeps_best);
            set_b(out_bf16, base + 23, sh.riichi_tenpai[f]);
            set_f(
                out_bf16,
                base + 24,
                (f32::from(sh.ukeire_live[f]) * 0.03125).min(1.5),
            );
            set_f(
                out_bf16,
                base + 25,
                (f32::from(sh.ukeire_kinds[f]) * 0.0625).min(1.0),
            );
            set_b(
                out_bf16,
                base + 26,
                keeps_best && sh.max_best_ukeire > 0 && sh.ukeire_live[f] == sh.max_best_ukeire,
            );
            set_b(out_bf16, base + 27, sh.disc_tenpai_furiten[f]);
            set_f(
                out_bf16,
                base + 62,
                (f32::from(sh.ukeire_dora[f]) * 0.125).min(2.0),
            );
            set_f(
                out_bf16,
                base + 63,
                (f32::from(sh.ukeire_live[f]) / f32::from(sh.max_best_ukeire.max(1))).min(1.5),
            );
        }
        for rel in 1..=3usize {
            let (opp, ob) = ((a_us + rel) % 4, base + 28 + (rel - 1) * 6);
            set_b(out_bf16, ob, prep.genbutsu[opp][f]);
            set_f(out_bf16, ob + 1, suji_val(&prep.genbutsu[opp], f));
            out_bf16[ob + 2] = prep.disc_recency[opp][f];
            out_bf16[ob + 3] = prep.tedashi_recency[opp][f];
            set_b(out_bf16, ob + 4, prep.riichi_decl_face[opp] == Some(f));
            set_b(out_bf16, ob + 5, prep.last_tedashi_face[opp] == Some(f));
        }
        for rel in 0..4usize {
            set_f(
                out_bf16,
                base + 46 + rel,
                f32::from(prep.meld_cnt_seat[rel][f]) * 0.25,
            );
            set_b(out_bf16, base + 50 + rel, prep.meld_kind_flags[f][rel]);
            set_b(out_bf16, base + 56 + rel, prep.meld_src_seat[f][rel]);
        }
        set_b(out_bf16, base + 54, prep.meld_was_called[f]);
        set_b(out_bf16, base + 55, prep.meld_called_tsumo[f]);
        if prep.meld_max_call_pos[f] > 0 {
            out_bf16[base + 60] = RECENCY_STEP_LUT
                [usize::from(cur_step.saturating_sub(prep.meld_max_call_pos[f])).min(255)];
        }
        out_bf16[base + 61] = prep.disc_recency[a_us][f];
    }

    // B. Seat Tokens (rows 34..37, rel = 0..3)
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| {
        state.scores[b]
            .cmp(&state.scores[a])
            .then_with(|| state.init_wind[a].cmp(&state.init_wind[b]))
    });
    let mut ranks = [0u8; 4];
    for (pos, &s) in order.iter().enumerate() {
        ranks[s] = (pos + 1) as u8;
    }
    let actor_score = state.scores[a_us];
    let any_riichi_legal = legal_v71[ACTION_RIICHI_DISCARD_FIRST..ACTION_COUNT_V71]
        .iter()
        .any(|&v| v);
    let any_call_legal = legal_v71[TILE_WITH_RED..ACTION_TSUMOGIRI]
        .iter()
        .any(|&v| v)
        || legal_v71[ACTION_PON]
        || legal_v71[ACTION_PON_RED]
        || legal_v71[ACTION_OPEN_KAN]
        || legal_v71[ACTION_CHI_L..=ACTION_CHI_R_RED]
            .iter()
            .any(|&v| v);

    for rel in 0..4usize {
        let (abs, base) = ((a_us + rel) % 4, (TILE_FACES + rel) * TOKEN_WIDTH_V71);
        let sc = state.scores[abs];
        set_b(out_bf16, base + rel, true);
        set_b(
            out_bf16,
            base + 4 + usize::from(state.seat_wind[abs] & 3),
            true,
        );
        set_b(
            out_bf16,
            base + 8 + usize::from(state.init_wind[abs] & 3),
            true,
        );
        set_f(
            out_bf16,
            base + 12,
            (sc as f32 / 100_000.0).clamp(-0.5, 1.5),
        );
        set_f(
            out_bf16,
            base + 13,
            ((sc - 25_000) as f32 * (1.0 / 8192.0)).clamp(-4.0, 8.0),
        );
        set_f(
            out_bf16,
            base + 14,
            ((sc - 30_000) as f32 * (1.0 / 8192.0)).clamp(-4.0, 6.0),
        );
        set_f(
            out_bf16,
            base + 15,
            ((sc - actor_score) as f32 * (1.0 / 8192.0)).clamp(-8.0, 8.0),
        );
        set_f(
            out_bf16,
            base + 16,
            ((sc - actor_score) as f32 * (1.0 / 2048.0)).clamp(-1.0, 1.0),
        );
        set_f(
            out_bf16,
            base + 17,
            (sc as f32 * (1.0 / 8192.0)).clamp(-1.0, 1.0),
        );
        set_b(out_bf16, base + 18, sc >= 30_000);
        set_b(out_bf16, base + 19, sc < 1_000);
        set_b(
            out_bf16,
            base + 20 + usize::from(ranks[abs].saturating_sub(1).min(3)),
            true,
        );
        set_b(
            out_bf16,
            base + 24,
            rel != 0 && state.init_wind[abs] < state.init_wind[a_us],
        );
        set_b(out_bf16, base + 25, state.seat_wind[abs] == round_wind);
        set_b(out_bf16, base + 26, state.riichi_accepted[abs]);
        set_b(out_bf16, base + 27, state.riichi_declared[abs]);
        set_b(out_bf16, base + 28, state.double_riichi[abs]);
        set_b(out_bf16, base + 29, state.ippatsu[abs]);
        set_b(out_bf16, base + 30, prep.riichi_called[abs]);
        set_b(out_bf16, base + 31, state.is_concealed(abs));

        let (mlen, mut ankan_cnt, mut doras_owned, mut aka_owned) =
            (state.meld_len[abs], 0usize, 0u16, 0u8);
        let (mut open_all_tanyao, mut has_yakuhai_meld, mut open_suited_mask) = (true, false, 0u8);
        for m in &state.melds[abs][..mlen] {
            let is_ankan = i32::from(m.kind) == KIND_ANKAN;
            if is_ankan {
                ankan_cnt += 1;
            }
            for slot in 0..usize::from(m.count) {
                let f = usize::from(m.faces[slot]);
                if f < TILE_FACES {
                    doras_owned += u16::from(prep.dora_mult[f]) + u16::from(m.red[slot]);
                    aka_owned += u8::from(m.red[slot]);
                    if !is_ankan {
                        if is_terminal_or_honor(f) {
                            open_all_tanyao = false;
                        }
                        if f < 27 {
                            open_suited_mask |= 1u8 << (f / 9);
                        }
                    }
                }
            }
            if matches!(
                i32::from(m.kind),
                KIND_PON | KIND_DAIMINKAN | KIND_KAKAN | KIND_ANKAN
            ) {
                let f0 = usize::from(m.faces[0]);
                if f0 >= 31
                    || (f0 >= 27
                        && (((f0 - 27) as u8 == round_wind)
                            || ((f0 - 27) as u8 == state.seat_wind[abs])))
                {
                    has_yakuhai_meld = true;
                }
            }
        }
        if rel == 0 {
            for f in 0..TILE_FACES {
                doras_owned += u16::from(state.hand34[a_us][f]) * u16::from(prep.dora_mult[f]);
            }
            for &r in &state.hand_with_red[a_us][34..37] {
                doras_owned += u16::from(r);
                aka_owned += r;
            }
        }
        let open_cnt = mlen.saturating_sub(ankan_cnt);
        set_f(out_bf16, base + 32, mlen as f32 * 0.25);
        set_f(out_bf16, base + 33, open_cnt as f32 * 0.25);
        set_f(out_bf16, base + 34, f32::from(state.n_kan[abs]) * 0.25);
        set_f(
            out_bf16,
            base + 35,
            (f32::from(doras_owned) * 0.125).min(2.0),
        );
        set_f(out_bf16, base + 36, f32::from(aka_owned) / 3.0);

        let rlen = state.river_len[abs];
        set_f(out_bf16, base + 37, rlen as f32 / 24.0);
        set_f(
            out_bf16,
            base + 38,
            f32::from(prep.tedashi_count[abs]) / (rlen.max(1) as f32),
        );
        if state.riichi_accepted[abs]
            && let Some(rslot) = prep.riichi_slot[abs]
        {
            set_f(
                out_bf16,
                base + 39,
                rlen.saturating_sub(1 + rslot).min(18) as f32 / 18.0,
            );
        }
        set_b(out_bf16, base + 40, state.last_player == abs as i8);
        if rlen > 0 {
            let last_r = state.rivers[abs][rlen - 1];
            let lf = usize::from(tile37_face(last_r.tile37));
            set_b(out_bf16, base + 41, !last_r.tsumogiri);
            set_b(
                out_bf16,
                base + 42,
                (lf < TILE_FACES && prep.dora_mult[lf] > 0) || tile37_is_red(last_r.tile37),
            );
        }
        if state.last_public_pos[abs] > 0 {
            out_bf16[base + 43] = RECENCY_STEP_LUT
                [usize::from(cur_step.saturating_sub(state.last_public_pos[abs])).min(255)];
        }
        if state.last_call_pos[abs] > 0 {
            out_bf16[base + 44] = RECENCY_STEP_LUT
                [usize::from(cur_step.saturating_sub(state.last_call_pos[abs])).min(255)];
        }
        let rdenom = rlen.max(1) as f32;
        for (s, &cnt) in prep.suit_disc_cnt[abs].iter().enumerate() {
            set_f(out_bf16, base + 45 + s, f32::from(cnt) / rdenom);
        }
        set_b(out_bf16, base + 49, open_cnt > 0 && open_all_tanyao);
        set_b(out_bf16, base + 50, has_yakuhai_meld);
        set_b(
            out_bf16,
            base + 51,
            open_cnt > 0 && open_suited_mask.count_ones() == 1,
        );
        if rel != 0 {
            let g_in_hand: u8 = (0..TILE_FACES)
                .filter(|&f| prep.genbutsu[abs][f])
                .map(|f| state.hand34[a_us][f])
                .sum();
            set_f(out_bf16, base + 52, f32::from(g_in_hand) / 14.0);
        } else {
            set_b(out_bf16, base + 53, state.furiten_by_discard[a_us]);
            set_b(
                out_bf16,
                base + 54,
                state.furiten_by_pass[a_us] && !state.riichi_accepted[a_us],
            );
            set_b(
                out_bf16,
                base + 55,
                state.furiten_by_pass[a_us] && state.riichi_accepted[a_us],
            );
            set_b(
                out_bf16,
                base + 56,
                legal_v71[ACTION_TSUMO] || legal_v71[ACTION_RON],
            );
            set_b(out_bf16, base + 57, any_riichi_legal);
            set_b(out_bf16, base + 58, legal_v71[ACTION_KYUUSHU]);
            set_b(out_bf16, base + 59, any_call_legal);
        }
        set_b(out_bf16, base + 60, prep.nagashi_intact[abs]);
    }

    // C. Match Token (row 38)
    let mb = (TILE_FACES + 4) * TOKEN_WIDTH_V71;
    let rlim = rules.round_limit.max(1);
    set_b(out_bf16, mb + usize::from(round_wind.min(2)), true);
    set_b(out_bf16, mb + 3 + usize::from(state.round_index % 4), true);
    set_f(
        out_bf16,
        mb + 7,
        (f32::from(state.round_index) / f32::from(rlim)).clamp(0.0, 1.5),
    );
    set_b(out_bf16, mb + 8, rules.round_limit >= 7);
    set_b(out_bf16, mb + 9, state.round_index == rules.round_limit);
    set_b(out_bf16, mb + 10, state.round_index > rules.round_limit);
    set_b(
        out_bf16,
        mb + 11,
        state.round_index >= rules.round_limit.saturating_add(4),
    );
    set_f(
        out_bf16,
        mb + 12,
        (f32::from(state.honba) * 0.125).clamp(0.0, 2.0),
    );
    set_f(
        out_bf16,
        mb + 13,
        (f32::from(state.kyotaku) * 0.25).clamp(0.0, 2.5),
    );
    let table_bonus = i32::from(state.kyotaku) * 1000 + i32::from(state.honba) * 300;
    set_f(
        out_bf16,
        mb + 14,
        (table_bonus as f32 * (1.0 / 4096.0)).clamp(0.0, 4.0),
    );
    set_f(out_bf16, mb + 15, f32::from(state.live_wall) / 70.0);
    set_b(out_bf16, mb + 16, state.live_wall < 4);
    set_b(
        out_bf16,
        mb + 17,
        state.live_wall == 0 && !state.is_after_kan,
    );
    set_b(out_bf16, mb + 18, state.is_after_kan);
    let total_melds: usize = state.meld_len.iter().sum();
    set_b(
        out_bf16,
        mb + 19,
        total_melds == 0 && state.river_len[a_us] == 0 && state.live_wall >= 66,
    );
    let tot_kans = state.total_kans();
    let players_with_kan = state.n_kan.iter().filter(|&&k| k > 0).count();
    set_f(out_bf16, mb + 20, f32::from(tot_kans) * 0.25);
    set_b(out_bf16, mb + 21, tot_kans == 4 && players_with_kan >= 2);
    let phase_idx = if prep.holds_draw {
        0
    } else if state.kan_declared {
        2
    } else {
        1
    };
    set_b(out_bf16, mb + 22 + phase_idx, true);
    let n_riichi = state.riichi_accepted.iter().filter(|&&r| r).count() as u8;
    set_f(out_bf16, mb + 25, f32::from(n_riichi) * 0.25);
    let dora_cnt = state.dora_len.min(5);
    set_f(out_bf16, mb + 26, dora_cnt as f32 / 5.0);
    let mut doras_seen: usize = (0..TILE_FACES)
        .map(|f| usize::from(prep.dora_mult[f]) * usize::from(prep.tiles_seen[f]))
        .sum();
    for &f5 in &[4usize, 13, 22] {
        if prep.own_red[f5] || prep.pub_red[f5] {
            doras_seen += 1;
        }
    }
    set_f(
        out_bf16,
        mb + 27,
        ((dora_cnt * 4 + 3).saturating_sub(doras_seen) as f32 / 23.0).clamp(0.0, 1.0),
    );

    let (smax, smin) = (state.scores[order[0]], state.scores[order[3]]);
    let a_rank_idx = usize::from(ranks[a_us].saturating_sub(1).min(3));
    let score_above = if a_rank_idx > 0 {
        state.scores[order[a_rank_idx - 1]]
    } else {
        actor_score
    };
    let score_below = if a_rank_idx < 3 {
        state.scores[order[a_rank_idx + 1]]
    } else {
        actor_score
    };
    set_f(
        out_bf16,
        mb + 28,
        ((actor_score - 25_000) as f32 * (1.0 / 8192.0)).clamp(-4.0, 8.0),
    );
    set_f(
        out_bf16,
        mb + 29,
        ((actor_score - 30_000) as f32 * (1.0 / 8192.0)).clamp(-4.0, 6.0),
    );
    set_f(
        out_bf16,
        mb + 30,
        ((smax - 30_000) as f32 * (1.0 / 8192.0)).clamp(-3.0, 6.0),
    );
    set_b(out_bf16, mb + 31, smax >= 30_000);
    set_f(
        out_bf16,
        mb + 32,
        (smin as f32 * (1.0 / 8192.0)).clamp(-1.0, 3.0),
    );
    set_f(
        out_bf16,
        mb + 33,
        ((smax - smin) as f32 * (1.0 / 32768.0)).clamp(0.0, 3.0),
    );
    set_f(
        out_bf16,
        mb + 34,
        ((smax - actor_score) as f32 * (1.0 / 8192.0)).clamp(0.0, 8.0),
    );
    set_f(
        out_bf16,
        mb + 35,
        ((smax - actor_score) as f32 * (1.0 / 2048.0)).clamp(0.0, 1.0),
    );
    set_f(
        out_bf16,
        mb + 36,
        ((score_above - actor_score) as f32 * (1.0 / 8192.0)).clamp(0.0, 8.0),
    );
    set_f(
        out_bf16,
        mb + 37,
        ((score_above - actor_score) as f32 * (1.0 / 2048.0)).clamp(0.0, 1.0),
    );
    set_f(
        out_bf16,
        mb + 38,
        ((actor_score - score_below) as f32 * (1.0 / 8192.0)).clamp(0.0, 8.0),
    );
    set_f(
        out_bf16,
        mb + 39,
        ((actor_score - score_below) as f32 * (1.0 / 2048.0)).clamp(0.0, 1.0),
    );
    set_f(
        out_bf16,
        mb + 40,
        ((actor_score - smin) as f32 * (1.0 / 8192.0)).clamp(0.0, 8.0),
    );
    set_f(
        out_bf16,
        mb + 41,
        ((actor_score - smin) as f32 * (1.0 / 2048.0)).clamp(0.0, 1.0),
    );
    let is_oya = state.dealer == actor;
    set_b(
        out_bf16,
        mb + 42,
        a_rank_idx > 0 && (score_above - actor_score) <= 1000 + table_bonus,
    );
    set_b(
        out_bf16,
        mb + 43,
        a_rank_idx > 0
            && (score_above - actor_score) <= if is_oya { 12000 } else { 8000 } + table_bonus,
    );
    set_b(
        out_bf16,
        mb + 44,
        a_rank_idx > 0
            && (score_above - actor_score) <= if is_oya { 18000 } else { 12000 } + table_bonus,
    );
    set_b(
        out_bf16,
        mb + 45,
        a_rank_idx < 3 && (actor_score - smin) <= 8000,
    );

    set_b(
        out_bf16,
        mb + 46 + (prep.sh.full_shanten.clamp(-1, 6) + 1) as usize,
        true,
    );
    if prep.is_discard_node {
        set_f(
            out_bf16,
            mb + 54,
            (f32::from(prep.sh.max_best_ukeire) * 0.03125).clamp(0.0, 1.5),
        );
        set_f(
            out_bf16,
            mb + 55,
            (f32::from(prep.sh.max_tenpai_wait_live) * 0.0625).clamp(0.0, 1.5),
        );
        set_b(out_bf16, mb + 56, prep.sh.riichi_tenpai.iter().any(|&v| v));
        set_b(
            out_bf16,
            mb + 57,
            (0..TILE_FACES).any(|f| prep.sh.riichi_tenpai[f] && !prep.sh.disc_tenpai_furiten[f]),
        );
    } else {
        set_f(
            out_bf16,
            mb + 54,
            (f32::from(prep.sh.full_ukeire_live) * 0.03125).clamp(0.0, 1.5),
        );
        set_f(
            out_bf16,
            mb + 55,
            if prep.sh.full_shanten == 0 {
                (f32::from(prep.sh.live_wait_cnt) * 0.0625).clamp(0.0, 1.5)
            } else {
                0.0
            },
        );
    }
    set_b(
        out_bf16,
        mb + 58,
        !prep.is_discard_node && state.target_tile >= 0 && tile37_is_red(state.target_tile as u8),
    );
    set_b(out_bf16, mb + 59, rules.enable_kiriage_mangan);
    set_b(out_bf16, mb + 60, rules.enable_west_round);
    set_b(out_bf16, mb + 61, rules.enable_tobi);
    set_b(out_bf16, mb + 62, rules.enable_agariyame);
    set_b(out_bf16, mb + 63, rules.public_observer_view);
}

/// Encodes packed `int8_t[K, 16]` action descriptors for `0..124` (fused Riichi `87..124`).
/// Delegates `0..86` to `WireState::encode_actions` for guaranteed parity and appends `87..124`.
pub(crate) fn encode_actions_v71(
    state: &WireState,
    actor: u8,
    legal_v71: &[bool; ACTION_COUNT_V71],
    chosen_action: usize,
    out_actions: &mut Vec<i8>,
) -> Option<(usize, usize)> {
    if chosen_action >= ACTION_COUNT_V71 || !legal_v71[chosen_action] {
        return None;
    }
    let mut leg87 = [false; ACTION_COUNT];
    leg87.copy_from_slice(&legal_v71[..ACTION_COUNT]);
    let mut legal_count = 0usize;
    let mut chosen_index = None;
    if let Some(first87) = leg87.iter().position(|&v| v) {
        let anchor = if chosen_action < ACTION_COUNT && leg87[chosen_action] {
            chosen_action
        } else {
            first87
        };
        let mut tmp_i32 = Vec::with_capacity(24 * ACTION_WIDTH);
        let (cnt87, idx87, _) = state.encode_actions(actor, &leg87, anchor, &mut tmp_i32)?;
        out_actions.extend(tmp_i32.iter().map(|&v| v as i8));
        if chosen_action < ACTION_COUNT {
            chosen_index = Some(idx87);
        }
        legal_count += cnt87;
    }
    let last_draw_u8 = state.last_draw.max(0) as u8;
    for (action, &is_leg) in legal_v71
        .iter()
        .enumerate()
        .skip(ACTION_RIICHI_DISCARD_FIRST)
    {
        if !is_leg {
            continue;
        }
        if action == chosen_action {
            chosen_index = Some(legal_count);
        }
        legal_count += 1;
        let is_tg = action == ACTION_RIICHI_TSUMOGIRI;
        let t37 = if is_tg {
            last_draw_u8
        } else {
            (action - ACTION_RIICHI_DISCARD_FIRST) as u8
        };
        let (pf, pr) = (tile37_face(t37) as i8, i8::from(tile37_is_red(t37)));
        out_actions.extend_from_slice(&[
            action as i8,
            KIND_RIICHI_DISCARD as i8,
            SOURCE_ABSENT as i8,
            pf,
            pr,
            i8::from(is_tg),
            1,
            pf,
            -1,
            -1,
            -1,
            pr,
            0,
            0,
            0,
            0,
        ]);
    }
    debug_assert_eq!(out_actions.len() % ACTION_WIDTH, 0);
    chosen_index.map(|idx| (legal_count, idx))
}

/// Computes exact B1 (`[34]`), B2a (`[3]`), and B2b (`[3]`) ground-truth belief labels.
pub(crate) fn compute_b1_b2_targets(
    table: &ShantenTable,
    state: &WireState,
    actor: u8,
    tiles_seen: &[u8; TILE_FACES],
) -> ([u8; TILE_FACES], [u8; 3], [u64; 3]) {
    let a_us = usize::from(actor);
    let mut b1 = [0u8; TILE_FACES];
    for (f, slot) in b1.iter_mut().enumerate() {
        if tiles_seen[f] >= 4 {
            *slot = 255;
            continue;
        }
        let (mut best_rel, mut best_cnt) = (0u8, 0u8);
        for rel in 1..=3usize {
            let c = state.hand34[(a_us + rel) % 4][f];
            if c > best_cnt {
                best_cnt = c;
                best_rel = rel as u8;
            }
        }
        *slot = best_rel;
    }
    let (mut b2a, mut b2b) = ([0u8; 3], [0u64; 3]);
    for rel in 1..=3usize {
        let opp = (a_us + rel) % 4;
        let (tp, waits) =
            opponent_tenpai_and_waits(table, &state.hand34[opp], state.meld_len[opp] as u8);
        b2a[rel - 1] = u8::from(tp);
        b2b[rel - 1] = waits;
    }
    (b1, b2a, b2b)
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum KyokuOutcomeV71 {
    ActorWin = 0,
    ActorDealIn = 1,
    OtherWin = 2,
    Draw = 3,
}

/// B3 kyoku-end target: normalized delta in `[-1, 1]` (clipped at +-24,000 pts)
/// and 4-class outcome (`0=actor_win, 1=actor_deal_in, 2=other_win, 3=draw`).
#[inline]
pub(crate) fn encode_b3_target_v71(delta_pts: i32, outcome: KyokuOutcomeV71) -> (f32, u8) {
    (
        (delta_pts as f32 / 24_000.0).clamp(-1.0, 1.0),
        outcome as u8,
    )
}
