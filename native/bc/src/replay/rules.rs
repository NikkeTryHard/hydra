//! Pure Riichi Mahjong hand-evaluation, legality-mask, and priority rules shared across
//! offline MJAI replay (`replay`, `replay_v71`) and live zero-leakage serving (`mjai_serve`).

use riichienv_core::agari;
use riichienv_core::hand_evaluator::HandEvaluator;
use riichienv_core::types::{Conditions, Hand, Meld, MeldType, Wind};

use super::events::tile37_to_tid136;
use crate::mahjax_wire::{
    ACTION_CHI_L, ACTION_CHI_L_RED, ACTION_CHI_M, ACTION_CHI_M_RED, ACTION_CHI_R, ACTION_CHI_R_RED,
    ACTION_COUNT, ACTION_KYUUSHU, ACTION_OPEN_KAN, ACTION_PASS, ACTION_PON, ACTION_PON_RED,
    ACTION_RIICHI, ACTION_RON, ACTION_TSUMO, ACTION_TSUMOGIRI, KIND_ANKAN, KIND_CHI,
    KIND_DAIMINKAN, KIND_KAKAN, KIND_PON, TILE_FACES, TILE_WITH_RED, WireState, is_five_face,
    red_tile37_for_face, tile37_face, tile37_is_red,
};

fn build_hand136_and_melds(
    state: &WireState,
    seat: usize,
    drop_tile37: Option<u8>,
) -> (Vec<u8>, Vec<Meld>) {
    let mut hand_counts = state.hand_with_red[seat];
    if let Some(dt) = drop_tile37
        && hand_counts[usize::from(dt)] > 0
    {
        hand_counts[usize::from(dt)] -= 1;
    }
    let mut tiles_136 = Vec::with_capacity(14);
    for (t37, &cnt) in hand_counts.iter().enumerate() {
        for c in 0..cnt {
            tiles_136.push(tile37_to_tid136(t37 as u8, c));
        }
    }
    let mut melds = Vec::with_capacity(state.meld_len[seat]);
    for m in &state.melds[seat][..state.meld_len[seat]] {
        let mtype = match m.kind as i32 {
            KIND_CHI => MeldType::Chi,
            KIND_PON => MeldType::Pon,
            KIND_DAIMINKAN => MeldType::Daiminkan,
            KIND_ANKAN => MeldType::Ankan,
            KIND_KAKAN => MeldType::Kakan,
            _ => continue,
        };
        let mut mtiles = Vec::with_capacity(usize::from(m.count));
        let mut seen_face = [0u8; TILE_FACES];
        for slot in 0..usize::from(m.count) {
            let f = m.faces[slot];
            let tid = if m.red[slot] {
                f * 4
            } else {
                let c = seen_face[usize::from(f)];
                seen_face[usize::from(f)] = c + 1;
                tile37_to_tid136(f, c)
            };
            mtiles.push(tid);
        }
        melds.push(Meld {
            meld_type: mtype,
            tiles: mtiles,
            opened: m.kind != KIND_ANKAN as u8,
            from_who: -1,
            called_tile: None,
        });
    }
    (tiles_136, melds)
}

fn dora136(state: &WireState) -> Vec<u8> {
    let mut out = Vec::with_capacity(state.dora_len);
    for &d in state.dora.iter().take(state.dora_len.min(5)) {
        if d >= 0 {
            out.push(tile37_to_tid136(d as u8, 0));
        }
    }
    out
}

pub(crate) fn hand34_is_agari_with(hand34: &[u8; TILE_FACES], extra_face: Option<u8>) -> bool {
    let mut h = Hand::default();
    h.counts.copy_from_slice(hand34);
    if let Some(f) = extra_face {
        h.counts[usize::from(f)] += 1;
    }
    agari::is_agari(&mut h)
}

pub(crate) fn hand34_waits_mask(hand34: &[u8; TILE_FACES]) -> u64 {
    let mut h = Hand::default();
    h.counts.copy_from_slice(hand34);
    let mut mask = 0u64;
    for f in 0..TILE_FACES {
        if h.counts[f] < 4 {
            h.counts[f] += 1;
            if agari::is_agari(&mut h) {
                mask |= 1u64 << f;
            }
            h.counts[f] -= 1;
        }
    }
    mask
}

pub(crate) fn riichi_discard_mask37(state: &WireState, seat: usize) -> [bool; TILE_WITH_RED] {
    let mut valid = [false; TILE_WITH_RED];
    let mut face_tenpai = [false; TILE_FACES];
    let mut h = Hand::default();
    h.counts.copy_from_slice(&state.hand34[seat]);
    for f in 0..TILE_FACES {
        if h.counts[f] == 0 {
            continue;
        }
        h.counts[f] -= 1;
        face_tenpai[f] = agari::is_tenpai(&mut h);
        h.counts[f] += 1;
    }
    for t37 in 0..TILE_WITH_RED {
        if state.hand_with_red[seat][t37] > 0 && face_tenpai[usize::from(tile37_face(t37 as u8))] {
            valid[t37] = true;
        }
    }
    valid
}

/// Evaluates base win legality and base points (excluding honba and riichi sticks, which callers
/// apply explicitly so `riichienv-core` does not double-count honba).
pub(crate) fn eval_win(
    state: &WireState,
    seat: usize,
    win_tile37: u8,
    is_tsumo: bool,
    chankan: bool,
    drop_from_hand: bool,
    uras: &[u8],
) -> riichienv_core::types::WinResult {
    let drop = if drop_from_hand {
        Some(win_tile37)
    } else {
        None
    };
    let (tiles_136, melds) = build_hand136_and_melds(state, seat, drop);
    let eval = HandEvaluator::new(tiles_136, melds);
    let cond = Conditions {
        tsumo: is_tsumo,
        riichi: state.riichi_accepted[seat],
        double_riichi: state.double_riichi[seat],
        ippatsu: state.ippatsu[seat],
        player_wind: Wind::from(state.seat_wind[seat]),
        round_wind: Wind::from(state.round_index / 4),
        chankan,
        haitei: is_tsumo && state.live_wall == 0 && !state.is_after_kan,
        houtei: !is_tsumo && !chankan && state.live_wall == 0 && !state.is_after_kan,
        rinshan: is_tsumo && state.is_after_kan,
        tsumo_first_turn: is_tsumo
            && state.is_first_turn
            && state.river_len[seat] == 0
            && !state.any_calls,
        // Pass 0 so `WinResult` reports pure base points without honba/kyotaku; callers add
        // honba and kyotaku once (avoiding double-counting against `riichienv-core`).
        riichi_sticks: 0,
        honba: 0,
        ..Default::default()
    };
    let win_tid = tile37_to_tid136(win_tile37, 0);
    let ura_tids: Vec<u8> = uras.iter().map(|&u| tile37_to_tid136(u, 0)).collect();
    eval.calc(win_tid, dora136(state), ura_tids, Some(cond))
}

pub(crate) fn update_discard_furiten(state: &mut WireState, seat: usize) {
    let waits = hand34_waits_mask(&state.hand34[seat]);
    if waits == 0 {
        state.furiten_by_discard[seat] = false;
        return;
    }
    let mut hit = false;
    for r in &state.rivers[seat][..state.river_len[seat]] {
        let f = tile37_face(r.tile37);
        if (waits & (1u64 << f)) != 0 {
            hit = true;
            break;
        }
    }
    state.furiten_by_discard[seat] = hit;
}

pub(crate) fn draw_legal_mask(state: &WireState, seat: usize) -> [bool; ACTION_COUNT] {
    let mut mask = [false; ACTION_COUNT];
    let has_draw = state.last_draw >= 0 && (state.last_draw as usize) < TILE_WITH_RED;
    let hand = &state.hand_with_red[seat];
    let hand34 = &state.hand34[seat];

    if state.riichi_declared[seat] {
        // Step 2 of 2-step MahJax Riichi: only tenpai-preserving discards.
        let rmask = riichi_discard_mask37(state, seat);
        for t37 in 0..TILE_WITH_RED {
            if rmask[t37] {
                if has_draw && t37 == state.last_draw as usize {
                    mask[ACTION_TSUMOGIRI] = true;
                    if hand[t37] >= 2 {
                        mask[t37] = true;
                    }
                } else {
                    mask[t37] = true;
                }
            }
        }
        return mask;
    }

    if state.riichi_accepted[seat] {
        // Post-riichi draw: tsumogiri, tsumo, and wait-preserving ankan on drawn tile.
        if has_draw {
            mask[ACTION_TSUMOGIRI] = true;
            let dt = state.last_draw as u8;
            if hand34_is_agari_with(hand34, None) {
                let res = eval_win(state, seat, dt, true, false, true, &[]);
                if res.is_win {
                    mask[ACTION_TSUMO] = true;
                }
            }
            let df = usize::from(tile37_face(dt));
            if hand34[df] == 4 && state.live_wall > 0 && state.total_kans() < 4 {
                let mut pre = *hand34;
                pre[df] -= 1;
                let w_pre = hand34_waits_mask(&pre);
                if (w_pre & (1u64 << df)) == 0 {
                    let mut post = *hand34;
                    post[df] = 0;
                    let w_post = hand34_waits_mask(&post);
                    if w_pre != 0 && w_pre == w_post {
                        mask[TILE_WITH_RED + df] = true;
                    }
                }
            }
        }
        return mask;
    }

    // Normal draw or post-call discard
    let forb = state.forbidden_discards[seat];
    for t37 in 0..TILE_WITH_RED {
        if hand[t37] == 0 {
            continue;
        }
        let face = tile37_face(t37 as u8);
        if (forb & (1u64 << face)) != 0 {
            continue;
        }
        if has_draw && t37 == state.last_draw as usize {
            if hand[t37] >= 2 {
                mask[t37] = true;
            }
        } else {
            mask[t37] = true;
        }
    }
    if has_draw {
        mask[ACTION_TSUMOGIRI] = true;
        let dt = state.last_draw as u8;
        // Tsumo
        if hand34_is_agari_with(hand34, None) {
            let res = eval_win(state, seat, dt, true, false, true, &[]);
            if res.is_win {
                mask[ACTION_TSUMO] = true;
            }
        }
        // Self kan (Ankan / Kakan)
        if state.live_wall > 0 && state.total_kans() < 4 {
            for f in 0..TILE_FACES {
                if hand34[f] == 4 || (hand34[f] >= 1 && state.pon_count[seat][f] > 0) {
                    mask[TILE_WITH_RED + f] = true;
                }
            }
        }
        // Riichi (Step 1 declaration)
        if state.is_concealed(seat)
            && state.live_wall >= 4
            && state.scores[seat] >= 1000
            && riichi_discard_mask37(state, seat).iter().any(|&v| v)
        {
            mask[ACTION_RIICHI] = true;
        }
        // Kyuushu kyuuhai (9+ distinct terminals/honors on uninterrupted first turn)
        if state.is_first_turn && !state.any_calls && state.river_len[seat] == 0 {
            const YAOCHUU: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
            let distinct = YAOCHUU.iter().filter(|&&f| hand34[f] > 0).count();
            if distinct >= 9 {
                mask[ACTION_KYUUSHU] = true;
            }
        }
    }
    mask
}

fn has_non_forbidden_after(
    hand34: &[u8; TILE_FACES],
    remove_faces: &[usize],
    forb_mask: u64,
) -> bool {
    let mut rem = *hand34;
    for &f in remove_faces {
        if rem[f] == 0 {
            return false;
        }
        rem[f] -= 1;
    }
    for (f, &c) in rem.iter().enumerate() {
        if c > 0 && (forb_mask & (1u64 << f)) == 0 {
            return true;
        }
    }
    false
}

pub(crate) fn response_legal_mask(
    state: &WireState,
    seat: usize,
    discarder: usize,
    tile37: u8,
    is_chankan: bool,
) -> [bool; ACTION_COUNT] {
    let mut mask = [false; ACTION_COUNT];
    let hand = &state.hand_with_red[seat];
    let hand34 = &state.hand34[seat];
    let face = tile37_face(tile37);
    let f_us = usize::from(face);
    let mut any_claim = false;

    // 1. Ron (not furiten + valid win)
    if !state.furiten_by_discard[seat]
        && !state.furiten_by_pass[seat]
        && hand34_is_agari_with(hand34, Some(face))
    {
        let res = eval_win(state, seat, tile37, false, is_chankan, false, &[]);
        if res.is_win {
            mask[ACTION_RON] = true;
            any_claim = true;
        }
    }

    if is_chankan || state.riichi_accepted[seat] || state.live_wall == 0 {
        if any_claim {
            mask[ACTION_PASS] = true;
        }
        return mask;
    }

    // 2. Pon / Open Kan
    let own_face_cnt = hand34[f_us];
    let own_red_cnt = red_tile37_for_face(face).map_or(0, |rt| hand[usize::from(rt)]);
    let own_black_cnt = hand[f_us];
    let pon_forb = 1u64 << f_us;
    if own_black_cnt >= 2 && has_non_forbidden_after(hand34, &[f_us, f_us], pon_forb) {
        mask[ACTION_PON] = true;
        any_claim = true;
    }
    if own_red_cnt >= 1
        && own_black_cnt >= 1
        && has_non_forbidden_after(hand34, &[f_us, f_us], pon_forb)
    {
        mask[ACTION_PON_RED] = true;
        any_claim = true;
    }
    if own_face_cnt >= 3 && state.total_kans() < 4 {
        mask[ACTION_OPEN_KAN] = true;
        any_claim = true;
    }

    // 3. Chi (left player only, suited tiles 0..27)
    if seat == (discarder + 1) % 4 && f_us < 27 {
        let rank = f_us % 9;
        let check_chi = |c0: usize,
                         c1: usize,
                         extra_forb: Option<usize>,
                         normal_id: usize,
                         red_id: usize,
                         mask: &mut [bool; ACTION_COUNT],
                         any_claim: &mut bool| {
            let mut forb = 1u64 << f_us;
            if let Some(ef) = extra_forb {
                forb |= 1u64 << ef;
            }
            if hand34[c0] == 0
                || hand34[c1] == 0
                || !has_non_forbidden_after(hand34, &[c0, c1], forb)
            {
                return;
            }
            let r0 = red_tile37_for_face(c0 as u8).map_or(0, |rt| hand[usize::from(rt)]);
            let r1 = red_tile37_for_face(c1 as u8).map_or(0, |rt| hand[usize::from(rt)]);
            let b0 = hand[c0];
            let b1 = hand[c1];
            if b0 >= 1 && b1 >= 1 {
                mask[normal_id] = true;
                *any_claim = true;
            }
            if (r0 >= 1 && hand34[c1] >= 1) || (r1 >= 1 && hand34[c0] >= 1) {
                mask[red_id] = true;
                *any_claim = true;
            }
        };
        if rank <= 6 {
            let extra = if rank <= 5 { Some(f_us + 3) } else { None };
            check_chi(
                f_us + 1,
                f_us + 2,
                extra,
                ACTION_CHI_L,
                ACTION_CHI_L_RED,
                &mut mask,
                &mut any_claim,
            );
        }
        if (1..=7).contains(&rank) {
            check_chi(
                f_us - 1,
                f_us + 1,
                None,
                ACTION_CHI_M,
                ACTION_CHI_M_RED,
                &mut mask,
                &mut any_claim,
            );
        }
        if rank >= 2 {
            let extra = if rank >= 3 { Some(f_us - 3) } else { None };
            check_chi(
                f_us - 2,
                f_us - 1,
                extra,
                ACTION_CHI_R,
                ACTION_CHI_R_RED,
                &mut mask,
                &mut any_claim,
            );
        }
    }

    if any_claim {
        mask[ACTION_PASS] = true;
    }
    mask
}

pub(crate) fn chi_action_id(target_face: u8, c0_t37: u8, c1_t37: u8) -> Option<usize> {
    let f0 = tile37_face(c0_t37);
    let f1 = tile37_face(c1_t37);
    let (lo, hi) = if f0 <= f1 { (f0, f1) } else { (f1, f0) };
    let uses_red = tile37_is_red(c0_t37) || tile37_is_red(c1_t37);
    if lo == target_face.wrapping_add(1) && hi == target_face.wrapping_add(2) {
        Some(if uses_red {
            ACTION_CHI_L_RED
        } else {
            ACTION_CHI_L
        })
    } else if lo.wrapping_add(1) == target_face && hi == target_face.wrapping_add(1) {
        Some(if uses_red {
            ACTION_CHI_M_RED
        } else {
            ACTION_CHI_M
        })
    } else if lo.wrapping_add(2) == target_face && hi.wrapping_add(1) == target_face {
        Some(if uses_red {
            ACTION_CHI_R_RED
        } else {
            ACTION_CHI_R
        })
    } else {
        None
    }
}

pub(crate) fn claims_open_to_rs(
    masks: &[[bool; ACTION_COUNT]; 4],
    seat: usize,
) -> [bool; ACTION_COUNT] {
    let mut other_ron = false;
    let mut other_pon = false;
    for (p, row) in masks.iter().enumerate() {
        if p == seat {
            continue;
        }
        other_ron |= row[ACTION_RON];
        other_pon |= row[ACTION_PON] || row[ACTION_PON_RED] || row[ACTION_OPEN_KAN];
    }
    let mut out = masks[seat];
    if other_ron {
        out[ACTION_PON] = false;
        out[ACTION_PON_RED] = false;
        out[ACTION_OPEN_KAN] = false;
    }
    if other_ron || other_pon {
        for slot in &mut out[ACTION_CHI_L..=ACTION_CHI_R_RED] {
            *slot = false;
        }
    }
    if out[ACTION_RON] {
        for (a, slot) in out.iter_mut().enumerate() {
            if a != ACTION_RON && a != ACTION_PASS {
                *slot = false;
            }
        }
    }
    out
}

pub(crate) fn next_meld_player_rs(
    masks: &[[bool; ACTION_COUNT]; 4],
    discarder: usize,
) -> Option<usize> {
    let mut ron_count = 0usize;
    let mut best_priority = -1i32;
    let mut best_player = None;
    for (player, row) in masks.iter().enumerate() {
        let priority = if row[ACTION_RON] {
            ron_count += 1;
            3
        } else if row[ACTION_OPEN_KAN] {
            2
        } else if row[ACTION_PON] || row[ACTION_PON_RED] {
            1
        } else if row[ACTION_CHI_L..=ACTION_CHI_R_RED].iter().any(|&v| v) {
            0
        } else {
            -1
        };
        if priority > best_priority {
            best_priority = priority;
            best_player = Some(player);
        }
    }
    if ron_count > 1 {
        for rel in 1..4usize {
            let p = (discarder + rel) % 4;
            if masks[p][ACTION_RON] {
                return Some(p);
            }
        }
    }
    best_player
}

pub(crate) fn ranks_from_scores(scores: [i32; 4], init_wind: [u8; 4]) -> [u8; 4] {
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| {
        scores[b]
            .cmp(&scores[a])
            .then_with(|| init_wind[a].cmp(&init_wind[b]))
    });
    let mut ranks = [0u8; 4];
    for (pos, &seat) in order.iter().enumerate() {
        ranks[seat] = (pos + 1) as u8;
    }
    ranks
}

/// Remove a tile from `seat`, tolerating red/black five notation mismatches in converter logs.
pub(crate) fn remove_tile_flex_five(st: &mut WireState, seat: usize, t: u8) -> Option<u8> {
    if st.remove_tile(seat, t) {
        return Some(t);
    }
    let face = tile37_face(t);
    if is_five_face(face) {
        let alt = if tile37_is_red(t) {
            face
        } else {
            red_tile37_for_face(face)?
        };
        if st.remove_tile(seat, alt) {
            return Some(alt);
        }
    }
    None
}
