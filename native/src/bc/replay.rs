//! Fast MJAI replay into MahJax-wire BC decisions using `riichienv-core` hand evaluation.

use riichienv_core::agari;
use riichienv_core::hand_evaluator::HandEvaluator;
use riichienv_core::types::{Conditions, Hand, Meld, MeldType, Wind};
use serde::Deserialize;

use super::mahjax_wire::{
    ACTION_CHI_L, ACTION_CHI_L_RED, ACTION_CHI_M, ACTION_CHI_M_RED, ACTION_CHI_R, ACTION_CHI_R_RED,
    ACTION_COUNT, ACTION_KYUUSHU, ACTION_OPEN_KAN, ACTION_PASS, ACTION_PON, ACTION_PON_RED,
    ACTION_RIICHI, ACTION_RON, ACTION_TSUMO, ACTION_TSUMOGIRI, ACTION_WIDTH, KIND_ANKAN, KIND_CHI,
    KIND_DAIMINKAN, KIND_KAKAN, KIND_PON, TILE_FACES, TILE_WITH_RED, TOKEN_ELEMS, WireMeld,
    WireState, is_five_face, red_tile37_for_face, tile37_face, tile37_is_red,
};

#[derive(Deserialize)]
struct PlayerMeta {
    final_score: Option<i32>,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum RawEvent {
    #[serde(rename = "start_game")]
    StartGame {
        #[serde(default)]
        players: Option<Vec<PlayerMeta>>,
    },
    #[serde(rename = "start_kyoku")]
    StartKyoku {
        bakaze: String,
        kyoku: u8,
        honba: u8,
        #[serde(alias = "kyotaku", default)]
        kyoutaku: u8,
        oya: u8,
        scores: Vec<i32>,
        dora_marker: String,
        tehais: Vec<Vec<String>>,
    },
    #[serde(rename = "tsumo")]
    Tsumo { actor: usize, pai: String },
    #[serde(rename = "dahai")]
    Dahai {
        actor: usize,
        pai: String,
        #[serde(default)]
        tsumogiri: bool,
    },
    #[serde(rename = "reach")]
    Reach { actor: usize },
    #[serde(rename = "reach_accepted")]
    ReachAccepted { actor: usize },
    #[serde(rename = "chi")]
    Chi {
        actor: usize,
        target: usize,
        pai: String,
        consumed: Vec<String>,
    },
    #[serde(rename = "pon")]
    Pon {
        actor: usize,
        target: usize,
        pai: String,
        consumed: Vec<String>,
    },
    #[serde(rename = "kan", alias = "daiminkan")]
    Daiminkan {
        actor: usize,
        target: usize,
        pai: String,
        consumed: Vec<String>,
    },
    #[serde(rename = "ankan")]
    Ankan { actor: usize, consumed: Vec<String> },
    #[serde(rename = "kakan")]
    Kakan { actor: usize, pai: String },
    #[serde(rename = "dora")]
    Dora { dora_marker: String },
    #[serde(rename = "hora")]
    Hora {
        actor: usize,
        target: usize,
        pai: Option<String>,
        #[serde(alias = "ura_markers", default)]
        uradora_markers: Option<Vec<String>>,
        #[serde(default)]
        scores: Option<Vec<i32>>,
        #[serde(alias = "deltas", default)]
        delta: Option<Vec<i32>>,
    },
    #[serde(rename = "ryukyoku")]
    Ryukyoku {
        #[serde(default)]
        reason: Option<String>,
        #[serde(default)]
        scores: Option<Vec<i32>>,
        #[serde(alias = "deltas", default)]
        delta: Option<Vec<i32>>,
    },
    #[serde(rename = "end_kyoku")]
    EndKyoku,
    #[serde(rename = "end_game")]
    EndGame,
    #[serde(other)]
    Other,
}

pub(crate) struct EncodedGame {
    pub tokens_bf16: Vec<u16>,
    pub actions_i32: Vec<i32>,
    pub legal: Vec<u16>,
    pub max_readout_tokens: u8,
    pub chosen_index: Vec<u16>,
    pub seats: Vec<u8>,
    pub targets: Vec<f32>,
    pub scores: [i32; 4],
    pub ranks: [u8; 4],
}

pub(crate) fn parse_tile37(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    if b.len() == 1 {
        return match b[0] {
            b'E' => Some(27),
            b'S' => Some(28),
            b'W' => Some(29),
            b'N' => Some(30),
            b'P' => Some(31),
            b'F' => Some(32),
            b'C' => Some(33),
            _ => None,
        };
    }
    let red_suffix = b.len() == 3 && b[2] == b'r';
    if b.len() != 2 && !red_suffix {
        return None;
    }
    let digit = b[0];
    let suit = b[1];
    if suit == b'z' && !red_suffix && (b'1'..=b'7').contains(&digit) {
        return Some(27 + (digit - b'1'));
    }
    let suit_idx: u8 = match suit {
        b'm' => 0,
        b'p' => 1,
        b's' => 2,
        _ => return None,
    };
    if digit == b'0' || (digit == b'5' && red_suffix) {
        return Some(34 + suit_idx);
    }
    if (b'1'..=b'9').contains(&digit) && !red_suffix {
        return Some(suit_idx * 9 + (digit - b'1'));
    }
    None
}

fn tile37_to_tid136(tile37: u8, copy_offset: u8) -> u8 {
    match tile37 {
        34 => 16,
        35 => 52,
        36 => 88,
        f => {
            if is_five_face(f) {
                f * 4 + 1 + (copy_offset % 3)
            } else {
                f * 4 + (copy_offset % 4)
            }
        }
    }
}

fn build_hand136_and_melds(state: &WireState, seat: usize, drop_tile37: Option<u8>) -> (Vec<u8>, Vec<Meld>) {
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

fn hand34_is_agari_with(hand34: &[u8; TILE_FACES], extra_face: Option<u8>) -> bool {
    let mut h = Hand::default();
    h.counts.copy_from_slice(hand34);
    if let Some(f) = extra_face {
        h.counts[usize::from(f)] += 1;
    }
    agari::is_agari(&mut h)
}

fn hand34_waits_mask(hand34: &[u8; TILE_FACES]) -> u64 {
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

fn riichi_discard_mask37(state: &WireState, seat: usize) -> [bool; TILE_WITH_RED] {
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

fn eval_win(
    state: &WireState,
    seat: usize,
    win_tile37: u8,
    is_tsumo: bool,
    chankan: bool,
    drop_from_hand: bool,
    uras: &[u8],
) -> riichienv_core::types::WinResult {
    let drop = if drop_from_hand { Some(win_tile37) } else { None };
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
        tsumo_first_turn: is_tsumo && state.is_first_turn && state.river_len[seat] == 0 && !state.any_calls,
        riichi_sticks: u32::from(state.kyotaku),
        honba: u32::from(state.honba),
        ..Default::default()
    };
    let win_tid = tile37_to_tid136(win_tile37, 0);
    let ura_tids: Vec<u8> = uras.iter().map(|&u| tile37_to_tid136(u, 0)).collect();
    eval.calc(win_tid, dora136(state), ura_tids, Some(cond))
}

fn update_discard_furiten(state: &mut WireState, seat: usize) {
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

fn draw_legal_mask(state: &WireState, seat: usize) -> [bool; ACTION_COUNT] {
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
                let mut post = *hand34;
                post[df] = 0;
                let w_post = hand34_waits_mask(&post);
                if w_pre != 0 && w_pre == w_post {
                    mask[TILE_WITH_RED + df] = true;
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

fn has_non_forbidden_after(hand34: &[u8; TILE_FACES], remove_faces: &[usize], forb_mask: u64) -> bool {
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

fn response_legal_mask(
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
        let check_chi = |c0: usize, c1: usize, extra_forb: Option<usize>, normal_id: usize, red_id: usize, mask: &mut [bool; ACTION_COUNT], any_claim: &mut bool| {
            let mut forb = 1u64 << f_us;
            if let Some(ef) = extra_forb {
                forb |= 1u64 << ef;
            }
            if hand34[c0] == 0 || hand34[c1] == 0 || !has_non_forbidden_after(hand34, &[c0, c1], forb) {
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
            check_chi(f_us + 1, f_us + 2, extra, ACTION_CHI_L, ACTION_CHI_L_RED, &mut mask, &mut any_claim);
        }
        if (1..=7).contains(&rank) {
            check_chi(f_us - 1, f_us + 1, None, ACTION_CHI_M, ACTION_CHI_M_RED, &mut mask, &mut any_claim);
        }
        if rank >= 2 {
            let extra = if rank >= 3 { Some(f_us - 3) } else { None };
            check_chi(f_us - 2, f_us - 1, extra, ACTION_CHI_R, ACTION_CHI_R_RED, &mut mask, &mut any_claim);
        }
    }

    if any_claim {
        mask[ACTION_PASS] = true;
    }
    mask
}

fn chi_action_id(target_face: u8, c0_t37: u8, c1_t37: u8) -> Option<usize> {
    let f0 = tile37_face(c0_t37);
    let f1 = tile37_face(c1_t37);
    let (lo, hi) = if f0 <= f1 { (f0, f1) } else { (f1, f0) };
    let uses_red = tile37_is_red(c0_t37) || tile37_is_red(c1_t37);
    if lo == target_face.wrapping_add(1) && hi == target_face.wrapping_add(2) {
        Some(if uses_red { ACTION_CHI_L_RED } else { ACTION_CHI_L })
    } else if lo.wrapping_add(1) == target_face && hi == target_face.wrapping_add(1) {
        Some(if uses_red { ACTION_CHI_M_RED } else { ACTION_CHI_M })
    } else if lo.wrapping_add(2) == target_face && hi.wrapping_add(1) == target_face {
        Some(if uses_red { ACTION_CHI_R_RED } else { ACTION_CHI_R })
    } else {
        None
    }
}

fn ranks_from_scores(scores: [i32; 4]) -> [u8; 4] {
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| scores[b].cmp(&scores[a]).then_with(|| a.cmp(&b)));
    let mut ranks = [0u8; 4];
    for (pos, &seat) in order.iter().enumerate() {
        ranks[seat] = (pos + 1) as u8;
    }
    ranks
}

struct ReplayBuffers {
    tokens_bf16: Vec<u16>,
    actions_i32: Vec<i32>,
    legal: Vec<u16>,
    chosen: Vec<u16>,
    max_readout_tokens: u8,
    seats: Vec<u8>,
}

impl ReplayBuffers {
    fn new() -> Self {
        Self {
            tokens_bf16: Vec::with_capacity(1024 * TOKEN_ELEMS),
            actions_i32: Vec::with_capacity(9000 * ACTION_WIDTH),
            legal: Vec::with_capacity(1024),
            chosen: Vec::with_capacity(1024),
            max_readout_tokens: 0,
            seats: Vec::with_capacity(1024),
        }
    }
}

fn emit_decision(
    state: &WireState,
    actor: u8,
    legal: &[bool; ACTION_COUNT],
    chosen: usize,
    bufs: &mut ReplayBuffers,
) -> bool {
    let act_start = bufs.actions_i32.len();
    let Some((lcnt, cidx, readout_tokens)) =
        state.encode_actions(actor, legal, chosen, &mut bufs.actions_i32)
    else {
        bufs.actions_i32.truncate(act_start);
        return false;
    };
    let tok_start = bufs.tokens_bf16.len();
    bufs.tokens_bf16.resize(tok_start + TOKEN_ELEMS, 0);
    state.encode_tokens(actor, legal, &mut bufs.tokens_bf16[tok_start..]);
    bufs.legal.push(lcnt as u16);
    bufs.max_readout_tokens = bufs.max_readout_tokens.max(readout_tokens);
    bufs.chosen.push(cidx as u16);
    bufs.seats.push(actor);
    true
}

fn apply_kakan(
    st: &mut WireState,
    actor: usize,
    t: u8,
    events: &[RawEvent],
    idx: usize,
    bufs: &mut ReplayBuffers,
) -> Result<(), String> {
    let face = tile37_face(t);
    let legal = draw_legal_mask(st, actor);
    let chosen = TILE_WITH_RED + usize::from(face);
    if !emit_decision(st, actor as u8, &legal, chosen, bufs) {
        return Err("kakan not legal".to_owned());
    }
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
    st.n_kan[actor] += 1;
    st.last_draw = -1;
    st.last_player = actor as i8;
    st.target_tile = t as i8;
    st.kan_declared = true;
    st.is_after_kan = true;
    st.last_public_pos[actor] = pos;
    st.last_call_pos[actor] = pos;
    st.ippatsu = [false; 4];

    // Check chankan ron responders
    let mut chankan_ron = [false; 4];
    let mut h = idx + 1;
    while h < events.len() {
        if let RawEvent::Hora {
            actor: h_act,
            target: h_tgt,
            ..
        } = &events[h]
        {
            if *h_act < 4 && *h_act != *h_tgt {
                chankan_ron[*h_act] = true;
            }
            h += 1;
        } else {
            break;
        }
    }
    for rel in 1..4usize {
        let s = (actor + rel) % 4;
        let rmask = response_legal_mask(st, s, actor, t, true);
        if !rmask[ACTION_PASS] {
            continue;
        }
        let chosen_resp = if chankan_ron[s] { ACTION_RON } else { ACTION_PASS };
        st.current_player = s as u8;
        if !emit_decision(st, s as u8, &rmask, chosen_resp, bufs) {
            return Err("chankan response not legal".to_owned());
        }
        if chosen_resp == ACTION_PASS && rmask[ACTION_RON] {
            st.furiten_by_pass[s] = true;
        }
    }
    Ok(())
}

/// Remove a tile from `seat`, tolerating red/black five notation mismatches in converter logs.
fn remove_tile_flex_five(st: &mut WireState, seat: usize, t: u8) -> Option<u8> {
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

/// Replay one MJAI JSONL payload into MahJax-aligned BC decisions.
pub(crate) fn replay_mjai_jsonl(data: &[u8]) -> Result<EncodedGame, String> {
    let text = std::str::from_utf8(data).map_err(|e| format!("invalid utf-8: {e}"))?;
    let mut events = Vec::with_capacity(1024);
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ev: RawEvent =
            serde_json::from_str(trimmed).map_err(|e| format!("json parse error: {e}"))?;
        events.push(ev);
    }
    if events.is_empty() {
        return Err("empty mjai stream".to_owned());
    }

    let mut meta_final_scores: Option<[i32; 4]> = None;
    if let RawEvent::StartGame { players: Some(ps) } = &events[0]
        && ps.len() == 4
        && ps.iter().all(|p| p.final_score.is_some())
    {
        let mut arr = [0i32; 4];
        for (i, p) in ps.iter().enumerate() {
            arr[i] = p.final_score.unwrap_or(0);
        }
        meta_final_scores = Some(arr);
    }

    let mut bufs = ReplayBuffers::new();

    let mut state_opt: Option<WireState> = None;
    let mut last_round_start_scores: Option<[i32; 4]> = None;
    let mut last_round_riichi_accepted = [false; 4];
    let mut last_round_end_scores: Option<[i32; 4]> = None;
    let mut last_round_acc_deltas: Option<[i32; 4]> = None;
    let mut last_round_hora_scores: Option<[i32; 4]> = None;
    let mut round_ended_with_deltas = false;

    let mut idx = 0usize;
    while idx < events.len() {
        match &events[idx] {
            RawEvent::StartKyoku {
                bakaze,
                kyoku,
                honba,
                kyoutaku,
                oya,
                scores,
                dora_marker,
                tehais,
            } => {
                if scores.len() != 4 || tehais.len() != 4 || *oya >= 4 {
                    return Err("non-4p start_kyoku".to_owned());
                }
                let rw: u8 = match bakaze.as_str() {
                    "E" => 0,
                    "S" => 1,
                    "W" => 2,
                    "N" => 3,
                    _ => 0,
                };
                let round_index = rw.saturating_mul(4).saturating_add(kyoku.saturating_sub(1));
                let d0 = parse_tile37(dora_marker).ok_or("bad dora_marker")?;
                let sc = [scores[0], scores[1], scores[2], scores[3]];
                let mut st = WireState::new_round(round_index, *oya, *honba, *kyoutaku, sc, d0);

                // Handle both 13-tile+tsumo (Tenhou/Throne) and 14-tile dealer hand (Majsoul Jade).
                let mut synthetic_draw: Option<u8> = None;
                for (seat, hand_strs) in tehais.iter().enumerate() {
                    if seat == usize::from(*oya) && hand_strs.len() == 14 {
                        for ts in &hand_strs[..13] {
                            let t = parse_tile37(ts).ok_or("bad tehai tile")?;
                            st.add_tile(seat, t);
                        }
                        let drawn = parse_tile37(&hand_strs[13]).ok_or("bad 14th tehai tile")?;
                        synthetic_draw = Some(drawn);
                    } else if hand_strs.len() == 13 {
                        for ts in hand_strs {
                            let t = parse_tile37(ts).ok_or("bad tehai tile")?;
                            st.add_tile(seat, t);
                        }
                    } else {
                        return Err(format!("unexpected hand len {} for seat {seat}", hand_strs.len()));
                    }
                }
                if let Some(drawn) = synthetic_draw {
                    st.add_tile(usize::from(*oya), drawn);
                    st.last_draw = drawn as i8;
                    st.current_player = *oya;
                    st.live_wall = st.live_wall.saturating_sub(1);
                }
                last_round_start_scores = Some(sc);
                last_round_riichi_accepted = [false; 4];
                last_round_end_scores = None;
                last_round_acc_deltas = None;
                last_round_hora_scores = None;
                round_ended_with_deltas = false;
                state_opt = Some(st);
                idx += 1;
            }
            RawEvent::Tsumo { actor, pai } => {
                let Some(st) = state_opt.as_mut() else {
                    return Err("tsumo before start_kyoku".to_owned());
                };
                if *actor >= 4 {
                    return Err("bad tsumo actor".to_owned());
                }
                let t = parse_tile37(pai).ok_or("bad tsumo pai")?;
                st.add_tile(*actor, t);
                st.current_player = *actor as u8;
                st.last_draw = t as i8;
                st.forbidden_discards[*actor] = 0;
                st.kan_declared = false;
                st.live_wall = st.live_wall.saturating_sub(1);
                if st.river_len[*actor] > 0 {
                    st.is_first_turn = false;
                }
                // Own turn resets temporary furiten (non-riichi)
                if !st.riichi_accepted[*actor] {
                    st.furiten_by_pass[*actor] = false;
                }
                idx += 1;
            }
            RawEvent::Reach { actor } => {
                let Some(st) = state_opt.as_mut() else {
                    return Err("reach before start_kyoku".to_owned());
                };
                if *actor >= 4 {
                    return Err("bad reach actor".to_owned());
                }
                let legal = draw_legal_mask(st, *actor);
                if !emit_decision(st, *actor as u8, &legal, ACTION_RIICHI, &mut bufs) {
                    return Err("reach not legal".to_owned());
                }
                let pos = st.next_history_pos();
                st.riichi_declared[*actor] = true;
                st.riichi_declared_pos[*actor] = pos;
                st.last_public_pos[*actor] = pos;
                if st.is_first_turn && !st.any_calls && st.river_len[*actor] == 0 {
                    st.double_riichi[*actor] = true;
                }
                idx += 1;
            }
            RawEvent::ReachAccepted { actor } => {
                let Some(st) = state_opt.as_mut() else {
                    return Err("reach_accepted before start_kyoku".to_owned());
                };
                if *actor >= 4 {
                    return Err("bad reach_accepted actor".to_owned());
                }
                st.riichi_declared[*actor] = false;
                st.riichi_accepted[*actor] = true;
                st.ippatsu[*actor] = true;
                st.scores[*actor] -= 1000;
                st.kyotaku = st.kyotaku.saturating_add(1);
                last_round_riichi_accepted[*actor] = true;
                idx += 1;
            }
            RawEvent::Dahai {
                actor,
                pai,
                tsumogiri,
            } => {
                let Some(st) = state_opt.as_mut() else {
                    return Err("dahai before start_kyoku".to_owned());
                };
                if *actor >= 4 {
                    return Err("bad dahai actor".to_owned());
                }
                let t = parse_tile37(pai).ok_or("bad dahai pai")?;
                let legal = draw_legal_mask(st, *actor);
                let chosen = if (*tsumogiri && legal[ACTION_TSUMOGIRI])
                    || (st.last_draw == t as i8 && !legal[usize::from(t)] && legal[ACTION_TSUMOGIRI])
                {
                    ACTION_TSUMOGIRI
                } else {
                    usize::from(t)
                };
                if !emit_decision(st, *actor as u8, &legal, chosen, &mut bufs) {
                    return Err("dahai not legal".to_owned());
                }

                // Apply discard
                let was_riichi_decl = st.riichi_declared[*actor];
                if !st.remove_tile(*actor, t) {
                    return Err("dahai tile not in hand".to_owned());
                }
                let pos = st.next_history_pos();
                let rlen = st.river_len[*actor];
                if rlen >= 32 {
                    return Err("river overflow".to_owned());
                }
                let actual_tsumogiri = chosen == ACTION_TSUMOGIRI;
                st.rivers[*actor][rlen] = super::mahjax_wire::RiverTile {
                    tile37: t,
                    history_pos: pos,
                    tsumogiri: actual_tsumogiri,
                    riichi: was_riichi_decl,
                    gray: false,
                };
                st.river_len[*actor] = rlen + 1;
                st.last_public_pos[*actor] = pos;
                st.last_discard_pos[*actor] = pos;
                st.last_player = *actor as i8;
                st.target_tile = t as i8;
                st.last_draw = -1;
                st.is_after_kan = false;
                st.kan_declared = false;
                st.forbidden_discards[*actor] = 0;
                st.ippatsu[*actor] = false;
                update_discard_furiten(st, *actor);

                // Apply any kan-dora revealed immediately upon this discard before responses.
                while idx + 1 < events.len() {
                    if let RawEvent::Dora { dora_marker } = &events[idx + 1] {
                        if st.dora_len < 5
                            && let Some(d) = parse_tile37(dora_marker)
                        {
                            st.dora[st.dora_len] = d as i8;
                            st.dora_len += 1;
                        }
                        idx += 1;
                    } else {
                        break;
                    }
                }

                // Peek ahead past ReachAccepted / Dora to resolve response claims + implicit passes.
                let mut peek_idx = idx + 1;
                while peek_idx < events.len()
                    && matches!(
                        events[peek_idx],
                        RawEvent::ReachAccepted { .. } | RawEvent::Dora { .. }
                    )
                {
                    peek_idx += 1;
                }
                let mut claim_action_by_seat: [Option<usize>; 4] = [None; 4];
                if peek_idx < events.len() {
                    match &events[peek_idx] {
                        RawEvent::Chi {
                            actor: c_act,
                            consumed,
                            ..
                        } if *c_act < 4 && consumed.len() == 2 => {
                            if let (Some(c0), Some(c1)) =
                                (parse_tile37(&consumed[0]), parse_tile37(&consumed[1]))
                            {
                                claim_action_by_seat[*c_act] = chi_action_id(tile37_face(t), c0, c1);
                            }
                        }
                        RawEvent::Pon {
                            actor: c_act,
                            consumed,
                            ..
                        } if *c_act < 4 && consumed.len() == 2 => {
                            if let (Some(c0), Some(c1)) =
                                (parse_tile37(&consumed[0]), parse_tile37(&consumed[1]))
                            {
                                let uses_red = tile37_is_red(c0) || tile37_is_red(c1);
                                claim_action_by_seat[*c_act] =
                                    Some(if uses_red { ACTION_PON_RED } else { ACTION_PON });
                            }
                        }
                        RawEvent::Daiminkan { actor: c_act, .. } if *c_act < 4 => {
                            claim_action_by_seat[*c_act] = Some(ACTION_OPEN_KAN);
                        }
                        RawEvent::Hora { .. } => {
                            let mut h = peek_idx;
                            while h < events.len() {
                                if let RawEvent::Hora {
                                    actor: h_act,
                                    target: h_tgt,
                                    ..
                                } = &events[h]
                                {
                                    if *h_act < 4 && *h_act != *h_tgt {
                                        claim_action_by_seat[*h_act] = Some(ACTION_RON);
                                    }
                                    h += 1;
                                } else {
                                    break;
                                }
                            }
                        }
                        _ => {}
                    }
                }

                // Match MahJax's response priority order: Ron (0) > Pon/OpenKan (1) > Chi (2),
                // tie-breaking by turn order, stopping lower tiers once a higher tier claims.
                let mut responders: Vec<(u8, usize, usize, [bool; ACTION_COUNT])> =
                    Vec::with_capacity(3);
                for rel in 1..4usize {
                    let s = (*actor + rel) % 4;
                    let rmask = response_legal_mask(st, s, *actor, t, false);
                    if !rmask[ACTION_PASS] {
                        continue;
                    }
                    let tier = if rmask[ACTION_RON] {
                        0u8
                    } else if rmask[ACTION_PON] || rmask[ACTION_PON_RED] || rmask[ACTION_OPEN_KAN] {
                        1u8
                    } else {
                        2u8
                    };
                    responders.push((tier, rel, s, rmask));
                }
                responders.sort_unstable_by_key(|&(tier, rel, _, _)| (tier, rel));

                let mut max_tier: Option<u8> = None;
                for (tier, _rel, s, rmask) in responders {
                    if max_tier.is_some_and(|lim| tier > lim) {
                        break;
                    }
                    let chosen_resp = claim_action_by_seat[s].unwrap_or(ACTION_PASS);
                    st.current_player = s as u8;
                    if !emit_decision(st, s as u8, &rmask, chosen_resp, &mut bufs) {
                        return Err("response action not legal".to_owned());
                    }
                    if chosen_resp == ACTION_PASS && rmask[ACTION_RON] {
                        st.furiten_by_pass[s] = true;
                    } else if chosen_resp == ACTION_RON {
                        max_tier = Some(0);
                    } else if chosen_resp != ACTION_PASS {
                        max_tier = Some(max_tier.map_or(1, |x| x.min(1)));
                    }
                }

                idx += 1;
            }
            RawEvent::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                let Some(st) = state_opt.as_mut() else {
                    return Err("chi before start_kyoku".to_owned());
                };
                if *actor >= 4 || *target >= 4 || consumed.len() != 2 {
                    return Err("bad chi".to_owned());
                }
                let src = if st.last_player >= 0 && st.last_player as usize != *actor {
                    st.last_player as usize
                } else {
                    *target
                };
                let called = parse_tile37(pai).ok_or("bad chi pai")?;
                let c0 = parse_tile37(&consumed[0]).ok_or("bad chi c0")?;
                let c1 = parse_tile37(&consumed[1]).ok_or("bad chi c1")?;
                let Some(c0) = remove_tile_flex_five(st, *actor, c0) else {
                    return Err("chi consumed tile missing".to_owned());
                };
                let Some(c1) = remove_tile_flex_five(st, *actor, c1) else {
                    return Err("chi consumed tile missing".to_owned());
                };
                let (called_exp, called_drawn) = mark_last_discard_gray(st, src);
                let pos = st.next_history_pos();
                let mut tri = [
                    (tile37_face(called), tile37_is_red(called), true),
                    (tile37_face(c0), tile37_is_red(c0), false),
                    (tile37_face(c1), tile37_is_red(c1), false),
                ];
                tri.sort_unstable_by_key(|x| x.0);
                let mut faces = [0u8; 4];
                let mut red = [false; 4];
                let mut called_slot = 0i8;
                for (i, &(f, r, is_c)) in tri.iter().enumerate() {
                    faces[i] = f;
                    red[i] = r;
                    if is_c {
                        called_slot = i as i8;
                    }
                }
                let mlen = st.meld_len[*actor];
                if mlen >= 4 {
                    return Err("meld overflow".to_owned());
                }
                st.melds[*actor][mlen] = WireMeld {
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
                st.meld_len[*actor] = mlen + 1;
                st.current_player = *actor as u8;
                st.last_draw = -1;
                st.last_public_pos[*actor] = pos;
                st.last_call_pos[*actor] = pos;
                st.any_calls = true;
                st.is_first_turn = false;
                st.ippatsu = [false; 4];

                // Kuikae forbidden discards
                let cf = usize::from(tile37_face(called));
                let mut forb = 1u64 << cf;
                let (lo, hi) = {
                    let a = usize::from(tile37_face(c0));
                    let b = usize::from(tile37_face(c1));
                    if a <= b { (a, b) } else { (b, a) }
                };
                if lo == cf + 1 && hi == cf + 2 && cf % 9 <= 5 {
                    forb |= 1u64 << (cf + 3);
                } else if cf >= 3 && hi + 1 == cf && lo + 2 == cf && cf % 9 >= 3 {
                    forb |= 1u64 << (cf - 3);
                }
                st.forbidden_discards[*actor] = forb;
                idx += 1;
            }
            RawEvent::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                let Some(st) = state_opt.as_mut() else {
                    return Err("pon before start_kyoku".to_owned());
                };
                if *actor >= 4 || *target >= 4 || consumed.len() != 2 {
                    return Err("bad pon".to_owned());
                }
                let src = if st.last_player >= 0 && st.last_player as usize != *actor {
                    st.last_player as usize
                } else {
                    *target
                };
                let called = parse_tile37(pai).ok_or("bad pon pai")?;
                let c0 = parse_tile37(&consumed[0]).ok_or("bad pon c0")?;
                let c1 = parse_tile37(&consumed[1]).ok_or("bad pon c1")?;
                let Some(c0) = remove_tile_flex_five(st, *actor, c0) else {
                    return Err("pon consumed tile missing".to_owned());
                };
                let Some(c1) = remove_tile_flex_five(st, *actor, c1) else {
                    return Err("pon consumed tile missing".to_owned());
                };
                let (called_exp, called_drawn) = mark_last_discard_gray(st, src);
                let pos = st.next_history_pos();
                let face = tile37_face(called);
                let has_red = tile37_is_red(called) || tile37_is_red(c0) || tile37_is_red(c1);
                let mut red = [false; 4];
                if has_red {
                    if tile37_is_red(called) {
                        red[0] = true;
                    } else {
                        red[1] = true;
                    }
                }
                let mlen = st.meld_len[*actor];
                if mlen >= 4 {
                    return Err("meld overflow".to_owned());
                }
                st.melds[*actor][mlen] = WireMeld {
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
                st.meld_len[*actor] = mlen + 1;
                st.pon_count[*actor][usize::from(face)] += 1;
                st.current_player = *actor as u8;
                st.last_draw = -1;
                st.last_public_pos[*actor] = pos;
                st.last_call_pos[*actor] = pos;
                st.any_calls = true;
                st.is_first_turn = false;
                st.ippatsu = [false; 4];
                st.forbidden_discards[*actor] = 1u64 << face;
                idx += 1;
            }
            RawEvent::Daiminkan {
                actor,
                target,
                pai,
                consumed,
            } => {
                let Some(st) = state_opt.as_mut() else {
                    return Err("daiminkan before start_kyoku".to_owned());
                };
                if *actor >= 4 || *target >= 4 || consumed.len() != 3 {
                    return Err("bad daiminkan".to_owned());
                }
                let src = if st.last_player >= 0 && st.last_player as usize != *actor {
                    st.last_player as usize
                } else {
                    *target
                };
                let called = parse_tile37(pai).ok_or("bad daiminkan pai")?;
                let mut any_red = tile37_is_red(called);
                for cs in consumed {
                    let c = parse_tile37(cs).ok_or("bad daiminkan consumed")?;
                    let Some(actual) = remove_tile_flex_five(st, *actor, c) else {
                        return Err("daiminkan consumed missing".to_owned());
                    };
                    any_red |= tile37_is_red(actual);
                }
                let (called_exp, called_drawn) = mark_last_discard_gray(st, src);
                let pos = st.next_history_pos();
                let face = tile37_face(called);
                let mut red = [false; 4];
                if any_red {
                    if tile37_is_red(called) {
                        red[0] = true;
                    } else {
                        red[1] = true;
                    }
                }
                let mlen = st.meld_len[*actor];
                if mlen >= 4 {
                    return Err("meld overflow".to_owned());
                }
                st.melds[*actor][mlen] = WireMeld {
                    kind: KIND_DAIMINKAN as u8,
                    faces: [face, face, face, face],
                    red,
                    count: 4,
                    called_slot: 0,
                    source_abs: src as u8,
                    call_pos: pos,
                    called_exposure: called_exp,
                    called_drawn,
                };
                st.meld_len[*actor] = mlen + 1;
                st.n_kan[*actor] += 1;
                st.current_player = *actor as u8;
                st.last_draw = -1;
                st.is_after_kan = true;
                st.last_public_pos[*actor] = pos;
                st.last_call_pos[*actor] = pos;
                st.any_calls = true;
                st.is_first_turn = false;
                st.ippatsu = [false; 4];
                idx += 1;
            }
            RawEvent::Ankan { actor, consumed } => {
                let Some(st) = state_opt.as_mut() else {
                    return Err("ankan before start_kyoku".to_owned());
                };
                if *actor >= 4 || consumed.len() != 4 {
                    return Err("bad ankan".to_owned());
                }
                let c0 = parse_tile37(&consumed[0]).ok_or("bad ankan tile")?;
                let face = tile37_face(c0);
                let f_us = usize::from(face);
                // Majsoul Jade logs emit kakan as {"type":"ankan","consumed":[x,x,x,x]}
                // when the actor already holds a pon of `face` and draws the 4th copy.
                if st.pon_count[*actor][f_us] > 0 && st.hand34[*actor][f_us] == 1 {
                    let kakan_tile = if let Some(rt) = red_tile37_for_face(face)
                        && st.hand_with_red[*actor][usize::from(rt)] > 0
                    {
                        rt
                    } else {
                        face
                    };
                    apply_kakan(st, *actor, kakan_tile, &events, idx, &mut bufs)?;
                    idx += 1;
                    continue;
                }
                let legal = draw_legal_mask(st, *actor);
                let chosen = TILE_WITH_RED + f_us;
                if !emit_decision(st, *actor as u8, &legal, chosen, &mut bufs) {
                    return Err("ankan not legal".to_owned());
                }
                if st.hand34[*actor][f_us] != 4 {
                    return Err("ankan tile missing".to_owned());
                }
                let mut any_red = false;
                for cs in consumed {
                    let c = parse_tile37(cs).ok_or("bad ankan tile")?;
                    let Some(actual) = remove_tile_flex_five(st, *actor, c) else {
                        return Err("ankan tile missing".to_owned());
                    };
                    any_red |= tile37_is_red(actual);
                }
                let pos = st.next_history_pos();
                let mut red = [false; 4];
                if any_red {
                    red[0] = true;
                }
                let mlen = st.meld_len[*actor];
                if mlen >= 4 {
                    return Err("meld overflow".to_owned());
                }
                st.melds[*actor][mlen] = WireMeld {
                    kind: KIND_ANKAN as u8,
                    faces: [face, face, face, face],
                    red,
                    count: 4,
                    called_slot: -1,
                    source_abs: 4,
                    call_pos: pos,
                    called_exposure: 0,
                    called_drawn: false,
                };
                st.meld_len[*actor] = mlen + 1;
                st.n_kan[*actor] += 1;
                st.last_draw = -1;
                st.is_after_kan = true;
                st.last_public_pos[*actor] = pos;
                st.last_call_pos[*actor] = pos;
                st.any_calls = true;
                st.is_first_turn = false;
                st.ippatsu = [false; 4];
                idx += 1;
            }
            RawEvent::Kakan { actor, pai } => {
                let Some(st) = state_opt.as_mut() else {
                    return Err("kakan before start_kyoku".to_owned());
                };
                if *actor >= 4 {
                    return Err("bad kakan actor".to_owned());
                }
                let t = parse_tile37(pai).ok_or("bad kakan pai")?;
                apply_kakan(st, *actor, t, &events, idx, &mut bufs)?;
                idx += 1;
            }
            RawEvent::Dora { dora_marker } => {
                if let Some(st) = state_opt.as_mut()
                    && st.dora_len < 5
                    && let Some(d) = parse_tile37(dora_marker)
                {
                    st.dora[st.dora_len] = d as i8;
                    st.dora_len += 1;
                }
                idx += 1;
            }
            RawEvent::Hora {
                actor,
                target,
                pai,
                uradora_markers,
                scores,
                delta,
            } => {
                if let Some(st) = state_opt.as_mut()
                    && *actor < 4
                    && *target < 4
                {
                    // Tsumo decision (Ron decisions were already emitted in Dahai/Kakan window)
                    if *actor == *target {
                        let legal = draw_legal_mask(st, *actor);
                        if !emit_decision(st, *actor as u8, &legal, ACTION_TSUMO, &mut bufs) {
                            return Err("tsumo not legal".to_owned());
                        }
                    }

                    if let Some(sc) = scores
                        && sc.len() == 4
                    {
                        last_round_end_scores = Some([sc[0], sc[1], sc[2], sc[3]]);
                        round_ended_with_deltas = true;
                    } else if let Some(dl) = delta
                        && dl.len() == 4
                    {
                        let acc = last_round_acc_deltas.get_or_insert([0; 4]);
                        for i in 0..4 {
                            acc[i] += dl[i];
                        }
                        round_ended_with_deltas = true;
                    } else if meta_final_scores.is_none() {
                        // Compute fallback score change via riichienv-core HandEvaluator
                        let fallback_win = if *actor == *target && st.last_draw >= 0 {
                            Some(st.last_draw as u8)
                        } else if st.target_tile >= 0 {
                            Some(st.target_tile as u8)
                        } else {
                            None
                        };
                        let win_t = pai.as_deref().and_then(parse_tile37).or(fallback_win);
                        if let Some(wt) = win_t {
                            let uras: Vec<u8> = uradora_markers
                                .as_ref()
                                .map(|v| v.iter().filter_map(|s| parse_tile37(s)).collect())
                                .unwrap_or_default();
                            let is_tsumo = *actor == *target;
                            let res =
                                eval_win(st, *actor, wt, is_tsumo, st.kan_declared, is_tsumo, &uras);
                            let sc = last_round_hora_scores.get_or_insert(st.scores);
                            if res.is_win {
                                let kyotaku_pts = i32::from(st.kyotaku) * 1000;
                                st.kyotaku = 0;
                                if is_tsumo {
                                    if *actor == usize::from(st.dealer) {
                                        let each =
                                            res.tsumo_agari_ko as i32 + i32::from(st.honba) * 100;
                                        for (s, slot) in sc.iter_mut().enumerate() {
                                            if s == *actor {
                                                *slot += each * 3 + kyotaku_pts;
                                            } else {
                                                *slot -= each;
                                            }
                                        }
                                    } else {
                                        let pay_oya =
                                            res.tsumo_agari_oya as i32 + i32::from(st.honba) * 100;
                                        let pay_ko =
                                            res.tsumo_agari_ko as i32 + i32::from(st.honba) * 100;
                                        for (s, slot) in sc.iter_mut().enumerate() {
                                            if s == *actor {
                                                *slot += pay_oya + pay_ko * 2 + kyotaku_pts;
                                            } else if s == usize::from(st.dealer) {
                                                *slot -= pay_oya;
                                            } else {
                                                *slot -= pay_ko;
                                            }
                                        }
                                    }
                                } else {
                                    let pay = res.ron_agari as i32 + i32::from(st.honba) * 300;
                                    sc[*actor] += pay + kyotaku_pts;
                                    sc[*target] -= pay;
                                }
                            }
                        }
                    }
                }
                idx += 1;
            }
            RawEvent::Ryukyoku {
                reason,
                scores,
                delta,
            } => {
                if let Some(st) = state_opt.as_ref()
                    && st.last_draw >= 0
                {
                    let cur = usize::from(st.current_player);
                    if cur < 4 {
                        let legal = draw_legal_mask(st, cur);
                        if legal[ACTION_KYUUSHU] {
                            let _ = emit_decision(st, st.current_player, &legal, ACTION_KYUUSHU, &mut bufs);
                        }
                    }
                }
                if let Some(sc) = scores
                    && sc.len() == 4
                {
                    last_round_end_scores = Some([sc[0], sc[1], sc[2], sc[3]]);
                    round_ended_with_deltas = true;
                } else if let Some(dl) = delta
                    && dl.len() == 4
                {
                    let acc = last_round_acc_deltas.get_or_insert([0; 4]);
                    for i in 0..4 {
                        acc[i] += dl[i];
                    }
                    round_ended_with_deltas = true;
                } else if meta_final_scores.is_none()
                    && let Some(st) = state_opt.as_ref()
                {
                    let is_exhaustive = st.live_wall == 0
                        && reason
                            .as_deref()
                            .is_none_or(|r| r == "fanpai" || r == "exhaustive");
                    let mut sc = st.scores;
                    if is_exhaustive {
                        let mut tenpai = [false; 4];
                        for (s, tp) in tenpai.iter_mut().enumerate() {
                            *tp = hand34_waits_mask(&st.hand34[s]) != 0;
                        }
                        let n_tp = tenpai.iter().filter(|&&x| x).count() as i32;
                        if (1..=3).contains(&n_tp) {
                            let gain = 3000 / n_tp;
                            let loss = 3000 / (4 - n_tp);
                            for (s, slot) in sc.iter_mut().enumerate() {
                                if tenpai[s] {
                                    *slot += gain;
                                } else {
                                    *slot -= loss;
                                }
                            }
                        }
                    }
                    last_round_hora_scores = Some(sc);
                }
                idx += 1;
            }
            RawEvent::StartGame { .. } | RawEvent::EndKyoku | RawEvent::EndGame | RawEvent::Other => {
                idx += 1;
            }
        }
    }

    if bufs.legal.is_empty() {
        return Err("game produced zero decisions".to_owned());
    }

    let final_scores = if let Some(sc) = meta_final_scores {
        sc
    } else if let Some(sc) = last_round_end_scores {
        sc
    } else if round_ended_with_deltas
        && let (Some(start_sc), Some(deltas)) = (last_round_start_scores, last_round_acc_deltas)
    {
        let mut sc = [0i32; 4];
        for i in 0..4 {
            let riichi_sub = if last_round_riichi_accepted[i] { 1000 } else { 0 };
            sc[i] = start_sc[i] + deltas[i] - riichi_sub;
        }
        sc
    } else if let Some(sc) = last_round_hora_scores {
        sc
    } else if let Some(st) = state_opt {
        st.scores
    } else {
        return Err("could not determine final game scores".to_owned());
    };

    let ranks = ranks_from_scores(final_scores);
    let targets: Vec<f32> = bufs
        .seats
        .iter()
        .map(|&s| 2.5 - f32::from(ranks[usize::from(s)]))
        .collect();

    Ok(EncodedGame {
        tokens_bf16: bufs.tokens_bf16,
        actions_i32: bufs.actions_i32,
        legal: bufs.legal,
        max_readout_tokens: bufs.max_readout_tokens,
        chosen_index: bufs.chosen,
        seats: bufs.seats,
        targets,
        scores: final_scores,
        ranks,
    })
}

fn mark_last_discard_gray(st: &mut WireState, target: usize) -> (u16, bool) {
    let rlen = st.river_len[target];
    if rlen > 0 {
        let last = &mut st.rivers[target][rlen - 1];
        last.gray = true;
        (last.history_pos, last.tsumogiri)
    } else {
        (0, false)
    }
}
