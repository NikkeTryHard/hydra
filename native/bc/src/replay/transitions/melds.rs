use super::super::events::parse_tile37;
use super::super::rules::remove_tile_flex_five;
use crate::mahjax_wire::{
    KIND_ANKAN, KIND_CHI, KIND_DAIMINKAN, KIND_PON, WireMeld, WireState, tile37_face, tile37_is_red,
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
