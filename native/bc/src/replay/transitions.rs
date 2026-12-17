//! Shared full-information table-state transitions and fallback scoring helpers used by both
//! v7 (`replay`) and v7.1 (`replay_v71`) MJAI replay loops.

use super::events::{RawEvent, parse_tile37};
use super::rules::{
    chi_action_id, eval_win, hand34_is_agari_with, hand34_waits_mask, remove_tile_flex_five,
    response_legal_mask, update_discard_furiten,
};
use crate::mahjax_wire::{
    ACTION_COUNT, ACTION_OPEN_KAN, ACTION_PASS, ACTION_PON, ACTION_PON_RED, ACTION_RON, KIND_ANKAN,
    KIND_CHI, KIND_DAIMINKAN, KIND_KAKAN, KIND_PON, RiverTile, WireMeld, WireState, is_five_face,
    tile37_face, tile37_is_red,
};

pub(crate) fn mark_last_discard_gray(st: &mut WireState, target: usize) -> (u16, bool) {
    let rlen = st.river_len[target];
    if rlen > 0 {
        let last = &mut st.rivers[target][rlen - 1];
        last.gray = true;
        (last.history_pos, last.tsumogiri)
    } else {
        (0, false)
    }
}

pub(crate) fn apply_chi_state(
    st: &mut WireState,
    actor: usize,
    target: usize,
    pai: &str,
    consumed: &[String],
) -> Result<(), String> {
    if actor >= 4 || target >= 4 || consumed.len() != 2 {
        return Err("bad chi".to_owned());
    }
    let src = if st.last_player >= 0 && st.last_player as usize != actor {
        st.last_player as usize
    } else {
        target
    };
    let called = parse_tile37(pai).ok_or("bad chi pai")?;
    let c0 = remove_tile_flex_five(st, actor, parse_tile37(&consumed[0]).ok_or("bad chi c0")?)
        .ok_or("chi consumed tile missing")?;
    let c1 = remove_tile_flex_five(st, actor, parse_tile37(&consumed[1]).ok_or("bad chi c1")?)
        .ok_or("chi consumed tile missing")?;
    let (called_exp, called_drawn) = mark_last_discard_gray(st, src);
    let pos = st.next_history_pos();
    let mut tri = [
        (tile37_face(called), tile37_is_red(called), true),
        (tile37_face(c0), tile37_is_red(c0), false),
        (tile37_face(c1), tile37_is_red(c1), false),
    ];
    tri.sort_unstable_by_key(|x| x.0);
    let (mut faces, mut red, mut called_slot) = ([0u8; 4], [false; 4], 0i8);
    for (i, &(f, r, is_c)) in tri.iter().enumerate() {
        faces[i] = f;
        red[i] = r;
        if is_c {
            called_slot = i as i8;
        }
    }
    let mlen = st.meld_len[actor];
    if mlen >= 4 {
        return Err("meld overflow".to_owned());
    }
    st.melds[actor][mlen] = WireMeld {
        kind: KIND_CHI as u8,
        faces,
        red,
        count: 3,
        called_slot,
        source_abs: src as u8,
        call_pos: pos,
        called_exposure: called_exp,
        called_drawn,
    };
    st.meld_len[actor] = mlen + 1;
    st.current_player = actor as u8;
    st.last_draw = -1;
    st.last_public_pos[actor] = pos;
    st.last_call_pos[actor] = pos;
    st.any_calls = true;
    st.is_first_turn = false;
    st.ippatsu = [false; 4];
    if !st.riichi_accepted[actor] {
        st.furiten_by_pass[actor] = false;
    }
    // Kuikae forbidden discards
    let (cf, a, b) = (
        usize::from(tile37_face(called)),
        usize::from(tile37_face(c0)),
        usize::from(tile37_face(c1)),
    );
    let (lo, hi, mut forb) = (a.min(b), a.max(b), 1u64 << cf);
    if lo == cf + 1 && hi == cf + 2 && cf % 9 <= 5 {
        forb |= 1u64 << (cf + 3);
    } else if cf >= 3 && hi + 1 == cf && lo + 2 == cf && cf % 9 >= 3 {
        forb |= 1u64 << (cf - 3);
    }
    st.forbidden_discards[actor] = forb;
    Ok(())
}

pub(crate) fn apply_pon_state(
    st: &mut WireState,
    actor: usize,
    target: usize,
    pai: &str,
    consumed: &[String],
) -> Result<(), String> {
    if actor >= 4 || target >= 4 || consumed.len() != 2 {
        return Err("bad pon".to_owned());
    }
    let src = if st.last_player >= 0 && st.last_player as usize != actor {
        st.last_player as usize
    } else {
        target
    };
    let called = parse_tile37(pai).ok_or("bad pon pai")?;
    let c0 = remove_tile_flex_five(st, actor, parse_tile37(&consumed[0]).ok_or("bad pon c0")?)
        .ok_or("pon consumed tile missing")?;
    let c1 = remove_tile_flex_five(st, actor, parse_tile37(&consumed[1]).ok_or("bad pon c1")?)
        .ok_or("pon consumed tile missing")?;
    let (called_exp, called_drawn) = mark_last_discard_gray(st, src);
    let pos = st.next_history_pos();
    let face = tile37_face(called);
    let mut red = [false; 4];
    if tile37_is_red(called) {
        red[0] = true;
    } else if tile37_is_red(c0) || tile37_is_red(c1) {
        red[1] = true;
    }
    let mlen = st.meld_len[actor];
    if mlen >= 4 {
        return Err("meld overflow".to_owned());
    }
    st.melds[actor][mlen] = WireMeld {
        kind: KIND_PON as u8,
        faces: [face, face, face, 0],
        red,
        count: 3,
        called_slot: 0,
        source_abs: src as u8,
        call_pos: pos,
        called_exposure: called_exp,
        called_drawn,
    };
    st.meld_len[actor] = mlen + 1;
    st.pon_count[actor][usize::from(face)] += 1;
    st.current_player = actor as u8;
    st.last_draw = -1;
    st.last_public_pos[actor] = pos;
    st.last_call_pos[actor] = pos;
    st.any_calls = true;
    st.is_first_turn = false;
    st.ippatsu = [false; 4];
    if !st.riichi_accepted[actor] {
        st.furiten_by_pass[actor] = false;
    }
    st.forbidden_discards[actor] = 1u64 << face;
    Ok(())
}

pub(crate) fn apply_daiminkan_state(
    st: &mut WireState,
    actor: usize,
    target: usize,
    pai: &str,
    consumed: &[String],
) -> Result<(), String> {
    if actor >= 4 || target >= 4 || consumed.len() != 3 {
        return Err("bad daiminkan".to_owned());
    }
    let src = if st.last_player >= 0 && st.last_player as usize != actor {
        st.last_player as usize
    } else {
        target
    };
    let called = parse_tile37(pai).ok_or("bad daiminkan pai")?;
    let mut any_red = tile37_is_red(called);
    for cs in consumed {
        let act = remove_tile_flex_five(st, actor, parse_tile37(cs).ok_or("bad daiminkan c")?)
            .ok_or("daiminkan consumed missing")?;
        any_red |= tile37_is_red(act);
    }
    let (called_exp, called_drawn) = mark_last_discard_gray(st, src);
    let pos = st.next_history_pos();
    let face = tile37_face(called);
    let mut red = [false; 4];
    if any_red {
        red[usize::from(!tile37_is_red(called))] = true;
    }
    let mlen = st.meld_len[actor];
    if mlen >= 4 {
        return Err("meld overflow".to_owned());
    }
    st.melds[actor][mlen] = WireMeld {
        kind: KIND_DAIMINKAN as u8,
        faces: [face; 4],
        red,
        count: 4,
        called_slot: 0,
        source_abs: src as u8,
        call_pos: pos,
        called_exposure: called_exp,
        called_drawn,
    };
    st.meld_len[actor] = mlen + 1;
    st.n_kan[actor] += 1;
    st.flush_pending_dora();
    st.defer_kan_dora = st.defer_kan_dora.saturating_add(1);
    st.current_player = actor as u8;
    st.last_draw = -1;
    st.is_after_kan = true;
    st.last_public_pos[actor] = pos;
    st.last_call_pos[actor] = pos;
    st.any_calls = true;
    st.is_first_turn = false;
    st.ippatsu = [false; 4];
    if !st.riichi_accepted[actor] {
        st.furiten_by_pass[actor] = false;
    }
    Ok(())
}

pub(crate) fn apply_ankan_state(
    st: &mut WireState,
    actor: usize,
    face: u8,
    consumed: &[String],
) -> Result<(), String> {
    st.flush_pending_dora();
    if st.hand34[actor][usize::from(face)] != 4 {
        return Err("ankan tile missing".to_owned());
    }
    let mut any_red = false;
    for cs in consumed {
        let act = remove_tile_flex_five(st, actor, parse_tile37(cs).ok_or("bad ankan")?)
            .ok_or("ankan tile missing")?;
        any_red |= tile37_is_red(act);
    }
    let pos = st.next_history_pos();
    let mlen = st.meld_len[actor];
    if mlen >= 4 {
        return Err("meld overflow".to_owned());
    }
    st.melds[actor][mlen] = WireMeld {
        kind: KIND_ANKAN as u8,
        faces: [face; 4],
        red: [any_red, false, false, false],
        count: 4,
        called_slot: -1,
        source_abs: 4,
        call_pos: pos,
        called_exposure: 0,
        called_drawn: false,
    };
    st.meld_len[actor] = mlen + 1;
    st.n_kan[actor] += 1;
    st.last_draw = -1;
    st.is_after_kan = true;
    st.last_public_pos[actor] = pos;
    st.last_call_pos[actor] = pos;
    st.any_calls = true;
    st.is_first_turn = false;
    st.ippatsu = [false; 4];
    Ok(())
}

pub(crate) fn apply_dora_event(st: &mut WireState, dora_marker: &str) {
    if let Some(d) = parse_tile37(dora_marker) {
        if st.reveal_kan_dora == 0 && st.defer_kan_dora > 0 {
            if st.pending_dora_len < 5 {
                st.pending_dora[st.pending_dora_len] = d as i8;
                st.pending_dora_len += 1;
            }
            st.defer_kan_dora -= 1;
        } else {
            if st.reveal_kan_dora > 0 {
                st.reveal_kan_dora -= 1;
            }
            // Flush any earlier queued pending kan-dora before revealing an immediate dora so
            // chained-kan indicators remain strictly chronological [D0, D1, D2].
            let plen = st.pending_dora_len.min(st.pending_dora.len());
            if plen > 0 {
                for &pd in &st.pending_dora[..plen] {
                    if pd >= 0 && st.dora_len < 5 {
                        st.dora[st.dora_len] = pd;
                        st.dora_len += 1;
                    }
                }
                st.pending_dora[..plen].fill(-1);
                st.pending_dora_len = 0;
            }
            if st.dora_len < 5 {
                st.dora[st.dora_len] = d as i8;
                st.dora_len += 1;
            }
        }
    }
}

pub(crate) fn apply_hora_fallback_score(
    st: &mut WireState,
    actor: usize,
    target: usize,
    pai: Option<&str>,
    uradora_markers: Option<&[String]>,
    sc: &mut [i32; 4],
) {
    let fb = if actor == target && st.last_draw >= 0 {
        Some(st.last_draw as u8)
    } else if st.target_tile >= 0 {
        Some(st.target_tile as u8)
    } else {
        None
    };
    let Some(wt) = pai.and_then(parse_tile37).or(fb) else {
        return;
    };
    let uras: Vec<u8> = uradora_markers.map_or_else(Vec::new, |v| {
        v.iter().filter_map(|s| parse_tile37(s)).collect()
    });
    let is_t = actor == target;
    let res = eval_win(st, actor, wt, is_t, st.kan_declared, is_t, &uras);
    if !res.is_win {
        return;
    }
    let kpts = i32::from(st.kyotaku) * 1000;
    st.kyotaku = 0;
    if is_t {
        if actor == usize::from(st.dealer) {
            let each = res.tsumo_agari_ko as i32 + i32::from(st.honba) * 100;
            for (s, slot) in sc.iter_mut().enumerate() {
                *slot += if s == actor { each * 3 + kpts } else { -each };
            }
        } else {
            let po = res.tsumo_agari_oya as i32 + i32::from(st.honba) * 100;
            let pk = res.tsumo_agari_ko as i32 + i32::from(st.honba) * 100;
            for (s, slot) in sc.iter_mut().enumerate() {
                *slot += if s == actor {
                    po + pk * 2 + kpts
                } else if s == usize::from(st.dealer) {
                    -po
                } else {
                    -pk
                };
            }
        }
    } else {
        let pay = res.ron_agari as i32 + i32::from(st.honba) * 300;
        sc[actor] += pay + kpts;
        sc[target] -= pay;
    }
}

pub(crate) fn compute_ryukyoku_fallback_scores(st: &WireState, reason: Option<&str>) -> [i32; 4] {
    let exh = st.live_wall == 0 && reason.is_none_or(|r| r == "fanpai" || r == "exhaustive");
    let mut sc = st.scores;
    if exh {
        let tp: [bool; 4] = std::array::from_fn(|s| hand34_waits_mask(&st.hand34[s]) != 0);
        let n_tp = tp.iter().filter(|&&x| x).count() as i32;
        if (1..=3).contains(&n_tp) {
            let (gain, loss) = (3000 / n_tp, 3000 / (4 - n_tp));
            for (s, slot) in sc.iter_mut().enumerate() {
                *slot += if tp[s] { gain } else { -loss };
            }
        }
    }
    sc
}

pub(crate) fn peek_claim_actions(
    events: &[RawEvent],
    start_idx: usize,
    disc_tile37: u8,
) -> [Option<usize>; 4] {
    let mut peek_idx = start_idx;
    while peek_idx < events.len()
        && matches!(
            events[peek_idx],
            RawEvent::ReachAccepted { .. } | RawEvent::Dora { .. }
        )
    {
        peek_idx += 1;
    }
    let mut out = [None; 4];
    if let Some(ev) = events.get(peek_idx) {
        match ev {
            RawEvent::Chi {
                actor, consumed, ..
            } if *actor < 4 && consumed.len() == 2 => {
                if let (Some(c0), Some(c1)) =
                    (parse_tile37(&consumed[0]), parse_tile37(&consumed[1]))
                {
                    out[*actor] = chi_action_id(tile37_face(disc_tile37), c0, c1);
                }
            }
            RawEvent::Pon {
                actor, consumed, ..
            } if *actor < 4 && consumed.len() == 2 => {
                if let (Some(c0), Some(c1)) =
                    (parse_tile37(&consumed[0]), parse_tile37(&consumed[1]))
                {
                    out[*actor] = Some(if tile37_is_red(c0) || tile37_is_red(c1) {
                        ACTION_PON_RED
                    } else {
                        ACTION_PON
                    });
                }
            }
            RawEvent::Daiminkan { actor, .. } if *actor < 4 => {
                out[*actor] = Some(ACTION_OPEN_KAN);
            }
            RawEvent::Hora { .. } => {
                let mut h = peek_idx;
                while let Some(RawEvent::Hora {
                    actor: ha,
                    target: ht,
                    ..
                }) = events.get(h)
                {
                    if *ha < 4 && *ha != *ht {
                        out[*ha] = Some(ACTION_RON);
                    }
                    h += 1;
                }
            }
            _ => {}
        }
    }
    out
}

#[allow(clippy::too_many_arguments, reason = "start_kyoku event fields")]
pub(crate) fn build_start_kyoku_state(
    bakaze: &str,
    kyoku: u8,
    honba: u8,
    kyoutaku: u8,
    oya: u8,
    scores: &[i32],
    dora_marker: &str,
    tehais: &[Vec<String>],
    game_init_wind: &mut Option<[u8; 4]>,
) -> Result<(WireState, [i32; 4]), String> {
    if scores.len() != 4 || tehais.len() != 4 || oya >= 4 {
        return Err("non-4p start_kyoku".to_owned());
    }
    let sc = [scores[0], scores[1], scores[2], scores[3]];
    let rw: u8 = match bakaze {
        "E" => 0,
        "S" => 1,
        "W" => 2,
        "N" => 3,
        _ => 0,
    };
    let round_index = rw.saturating_mul(4).saturating_add(kyoku.saturating_sub(1));
    let d0 = parse_tile37(dora_marker).ok_or("bad dora_marker")?;
    let init_w = *game_init_wind.get_or_insert_with(|| {
        std::array::from_fn(|seat| ((seat + 4 - usize::from(oya)) % 4) as u8)
    });
    let mut st = WireState::new_round(round_index, oya, honba, kyoutaku, sc, d0, init_w);
    // Handle both 13-tile+tsumo (Tenhou/Throne) and 14-tile dealer hand (Majsoul Jade).
    let mut synthetic_draw: Option<u8> = None;
    for (seat, hand_strs) in tehais.iter().enumerate() {
        if seat == usize::from(oya) && hand_strs.len() == 14 {
            for ts in &hand_strs[..13] {
                st.add_tile(seat, parse_tile37(ts).ok_or("bad tehai tile")?);
            }
            synthetic_draw = Some(parse_tile37(&hand_strs[13]).ok_or("bad 14th tile")?);
        } else if hand_strs.len() == 13 {
            for ts in hand_strs {
                st.add_tile(seat, parse_tile37(ts).ok_or("bad tehai tile")?);
            }
        } else {
            return Err(format!(
                "unexpected hand len {} for seat {seat}",
                hand_strs.len()
            ));
        }
    }
    if let Some(drawn) = synthetic_draw {
        st.add_tile(usize::from(oya), drawn);
        st.last_draw = drawn as i8;
        st.current_player = oya;
        st.live_wall = st.live_wall.saturating_sub(1);
    }
    Ok((st, sc))
}

pub(crate) fn apply_kakan_pre_chankan_state(
    st: &mut WireState,
    actor: usize,
    t: u8,
) -> Result<(), String> {
    let face = tile37_face(t);
    // Avoid flushing already-queued early pending_dora before the Chankan window (Tenhou
    // chankan_precedes_pending_kan_dora = true), while promoting unemitted defer_kan_dora so
    // late-dora feeds (RiichiEnv v0.4.12) reveal Kan #1's dora after Chankan passes.
    st.reveal_kan_dora = st.reveal_kan_dora.saturating_add(st.defer_kan_dora);
    st.defer_kan_dora = 1;
    if !st.remove_tile(actor, t) {
        return Err("kakan tile missing".to_owned());
    }
    let pos = st.next_history_pos();
    for m in &mut st.melds[actor][..st.meld_len[actor]] {
        if m.kind == KIND_PON as u8 && m.faces[0] == face {
            m.kind = KIND_KAKAN as u8;
            m.faces[3] = face;
            m.count = 4;
            m.call_pos = pos;
            if is_five_face(face) && (tile37_is_red(t) || m.red[0] || m.red[1]) && !m.red[0] {
                m.red[1] = true;
            }
            break;
        }
    }
    st.pon_count[actor][usize::from(face)] =
        st.pon_count[actor][usize::from(face)].saturating_sub(1);
    st.last_draw = -1;
    st.last_player = actor as i8;
    st.target_tile = t as i8;
    st.kan_declared = true;
    st.last_public_pos[actor] = pos;
    st.last_call_pos[actor] = pos;
    Ok(())
}

pub(crate) fn apply_dahai_pre_response_state(
    st: &mut WireState,
    actor: usize,
    t: u8,
    actual_tsumogiri: bool,
    was_riichi_decl: bool,
    events: &[RawEvent],
    idx: &mut usize,
) -> Result<bool, String> {
    if !st.remove_tile(actor, t) {
        return Err("dahai tile not in hand".to_owned());
    }
    let pos = st.next_history_pos();
    let rlen = st.river_len[actor];
    if rlen >= 32 {
        return Err("river overflow".to_owned());
    }
    st.rivers[actor][rlen] = RiverTile {
        tile37: t,
        history_pos: pos,
        tsumogiri: actual_tsumogiri,
        riichi: was_riichi_decl,
        gray: false,
    };
    st.river_len[actor] = rlen + 1;
    st.last_public_pos[actor] = pos;
    st.last_discard_pos[actor] = pos;
    st.last_player = actor as i8;
    st.target_tile = t as i8;
    st.last_draw = -1;
    let had_after_kan = st.is_after_kan;
    st.is_after_kan = false;
    st.kan_declared = false;
    st.forbidden_discards[actor] = 0;
    st.ippatsu[actor] = false;
    update_discard_furiten(st, actor);
    st.flush_pending_dora();
    // Apply any kan-dora revealed immediately upon this discard before responses.
    while let Some(RawEvent::Dora { dora_marker }) = events.get(*idx + 1) {
        st.reveal_kan_dora = st.reveal_kan_dora.saturating_sub(1);
        if st.dora_len < 5
            && let Some(d) = parse_tile37(dora_marker)
        {
            st.dora[st.dora_len] = d as i8;
            st.dora_len += 1;
        }
        *idx += 1;
    }
    Ok(had_after_kan)
}

pub(crate) fn build_response_masks(
    st: &mut WireState,
    actor: usize,
    t: u8,
    had_after_kan: bool,
) -> [[bool; ACTION_COUNT]; 4] {
    let face = tile37_face(t);
    let mut masks = [[false; ACTION_COUNT]; 4];
    for rel in 1..4usize {
        let s = (actor + rel) % 4;
        let mut rmask = response_legal_mask(st, s, actor, t, false);
        rmask[ACTION_PASS] = false;
        if hand34_is_agari_with(&st.hand34[s], Some(face)) && !rmask[ACTION_RON] {
            st.furiten_by_pass[s] = true;
        }
        masks[s] = rmask;
    }
    let is_four_wind = st.is_first_turn && !st.any_calls && st.river_len == [1, 1, 1, 1] && {
        let f0 = tile37_face(st.rivers[0][0].tile37);
        (27..31).contains(&f0) && (1..4).all(|p| tile37_face(st.rivers[p][0].tile37) == f0)
    };
    let is_four_kan =
        had_after_kan && st.total_kans() == 4 && st.n_kan.iter().filter(|&&k| k > 0).count() >= 2;
    if is_four_wind || is_four_kan {
        for row in &mut masks {
            for (a, slot) in row.iter_mut().enumerate() {
                if a != ACTION_RON {
                    *slot = false;
                }
            }
        }
    }
    masks
}
