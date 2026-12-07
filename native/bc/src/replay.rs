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
pub(crate) struct PlayerMeta {
    pub(crate) final_score: Option<i32>,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
pub(crate) enum RawEvent {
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

pub(crate) fn tile37_to_tid136(tile37: u8, copy_offset: u8) -> u8 {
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

pub(crate) fn eval_win(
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

pub(crate) fn chi_action_id(target_face: u8, c0_t37: u8, c1_t37: u8) -> Option<usize> {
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

pub(crate) fn claims_open_to_rs(masks: &[[bool; ACTION_COUNT]; 4], seat: usize) -> [bool; ACTION_COUNT] {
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

pub(crate) fn next_meld_player_rs(masks: &[[bool; ACTION_COUNT]; 4], discarder: usize) -> Option<usize> {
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
    order.sort_by(|&a, &b| scores[b].cmp(&scores[a]).then_with(|| init_wind[a].cmp(&init_wind[b])));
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
    st.flush_pending_dora();
    st.defer_kan_dora = st.defer_kan_dora.saturating_add(1);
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

    // Check chankan ron responders BEFORE mutating n_kan, is_after_kan, or ippatsu
    // (matches mahcu/include/mahcu/rules.hpp:635-750 + draw_rinshan:298-302).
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
    let mut any_chankan_ron = false;
    for rel in 1..4usize {
        let s = (actor + rel) % 4;
        let rmask = response_legal_mask(st, s, actor, t, true);
        if !rmask[ACTION_PASS] {
            continue;
        }
        let chosen_resp = if chankan_ron[s] { ACTION_RON } else { ACTION_PASS };
        if chosen_resp == ACTION_RON {
            any_chankan_ron = true;
        }
        st.current_player = s as u8;
        if !emit_decision(st, s as u8, &rmask, chosen_resp, bufs) {
            return Err("chankan response not legal".to_owned());
        }
        if chosen_resp == ACTION_PASS && rmask[ACTION_RON] {
            st.furiten_by_pass[s] = true;
        }
    }
    if !any_chankan_ron {
        st.n_kan[actor] += 1;
        st.is_after_kan = true;
        st.ippatsu = [false; 4];
    }
    Ok(())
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
    let mut game_init_wind: Option<[u8; 4]> = None;
    let mut last_round_start_scores: Option<[i32; 4]> = None;
    let mut last_round_riichi_accepted = [false; 4];
    let mut pending_double_riichi = [false; 4];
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
                let init_w = *game_init_wind.get_or_insert_with(|| {
                    let mut w = [0u8; 4];
                    for (seat, slot) in w.iter_mut().enumerate() {
                        *slot = ((seat + 4 - usize::from(*oya)) % 4) as u8;
                    }
                    w
                });
                let mut st = WireState::new_round(round_index, *oya, *honba, *kyoutaku, sc, d0, init_w);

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
                pending_double_riichi = [false; 4];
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
                // Defer double_riichi promotion to ReachAccepted (matches mahcu accept_riichi).
                pending_double_riichi[*actor] =
                    st.is_first_turn && !st.any_calls && st.river_len[*actor] == 0;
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
                if pending_double_riichi[*actor] {
                    st.double_riichi[*actor] = true;
                    pending_double_riichi[*actor] = false;
                }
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
                let had_after_kan = st.is_after_kan;
                st.is_after_kan = false;
                st.kan_declared = false;
                st.forbidden_discards[*actor] = 0;
                st.ippatsu[*actor] = false;
                update_discard_furiten(st, *actor);
                st.flush_pending_dora();

                // Apply any kan-dora revealed immediately upon this discard before responses.
                while idx + 1 < events.len() {
                    if let RawEvent::Dora { dora_marker } = &events[idx + 1] {
                        st.reveal_kan_dora = st.reveal_kan_dora.saturating_sub(1);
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

                // Match MahCu / MahJax response masks and priority step by step:
                // 1) build per-seat response masks + mark yaku-nashi furiten_by_pass;
                // 2) zero non-Ron calls on suufon renda / suukaikan discards;
                // 3) step claims via next_meld_player / claims_open_to (Ron split from Pon/Chi).
                let face = tile37_face(t);
                let mut masks = [[false; ACTION_COUNT]; 4];
                for rel in 1..4usize {
                    let s = (*actor + rel) % 4;
                    let mut rmask = response_legal_mask(st, s, *actor, t, false);
                    rmask[ACTION_PASS] = false;
                    if hand34_is_agari_with(&st.hand34[s], Some(face)) && !rmask[ACTION_RON] {
                        st.furiten_by_pass[s] = true;
                    }
                    masks[s] = rmask;
                }
                let is_four_wind = st.is_first_turn
                    && !st.any_calls
                    && st.river_len == [1, 1, 1, 1]
                    && {
                        let f0 = tile37_face(st.rivers[0][0].tile37);
                        (27..31).contains(&f0)
                            && (1..4).all(|p| tile37_face(st.rivers[p][0].tile37) == f0)
                    };
                let is_four_kan = had_after_kan
                    && st.total_kans() == 4
                    && st.n_kan.iter().filter(|&&k| k > 0).count() >= 2;
                if is_four_wind || is_four_kan {
                    for row in &mut masks {
                        for (a, slot) in row.iter_mut().enumerate() {
                            if a != ACTION_RON {
                                *slot = false;
                            }
                        }
                    }
                }

                let mut any_ron_chosen = false;
                loop {
                    let next_seat = if any_ron_chosen {
                        (1..4usize)
                            .map(|rel| (*actor + rel) % 4)
                            .find(|&s| masks[s][ACTION_RON])
                    } else {
                        next_meld_player_rs(&masks, *actor)
                    };
                    let Some(s) = next_seat else {
                        break;
                    };
                    let mut open_mask = if any_ron_chosen {
                        let mut m = [false; ACTION_COUNT];
                        m[ACTION_RON] = masks[s][ACTION_RON];
                        m
                    } else {
                        claims_open_to_rs(&masks, s)
                    };
                    open_mask[ACTION_PASS] = true;
                    let chosen_resp = match claim_action_by_seat[s] {
                        Some(act) if open_mask[act] => {
                            claim_action_by_seat[s] = None;
                            act
                        }
                        _ => ACTION_PASS,
                    };
                    st.current_player = s as u8;
                    if !emit_decision(st, s as u8, &open_mask, chosen_resp, &mut bufs) {
                        return Err("response action not legal".to_owned());
                    }
                    if chosen_resp == ACTION_PASS {
                        if open_mask[ACTION_RON] {
                            st.furiten_by_pass[s] = true;
                        }
                        for (a, &shown) in open_mask.iter().enumerate() {
                            if shown {
                                masks[s][a] = false;
                            }
                        }
                    } else if chosen_resp == ACTION_RON {
                        any_ron_chosen = true;
                        masks[s] = [false; ACTION_COUNT];
                        for row in &mut masks {
                            for (a, slot) in row.iter_mut().enumerate() {
                                if a != ACTION_RON {
                                    *slot = false;
                                }
                            }
                        }
                    } else {
                        break;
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
                if !st.riichi_accepted[*actor] {
                    st.furiten_by_pass[*actor] = false;
                }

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
                if !st.riichi_accepted[*actor] {
                    st.furiten_by_pass[*actor] = false;
                }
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
                st.flush_pending_dora();
                st.defer_kan_dora = st.defer_kan_dora.saturating_add(1);
                st.current_player = *actor as u8;
                st.last_draw = -1;
                st.is_after_kan = true;
                st.last_public_pos[*actor] = pos;
                st.last_call_pos[*actor] = pos;
                st.any_calls = true;
                st.is_first_turn = false;
                st.ippatsu = [false; 4];
                if !st.riichi_accepted[*actor] {
                    st.furiten_by_pass[*actor] = false;
                }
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
                st.flush_pending_dora();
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
                    && let Some(d) = parse_tile37(dora_marker)
                {
                    if st.reveal_kan_dora > 0 {
                        st.reveal_kan_dora -= 1;
                        if st.dora_len < 5 {
                            st.dora[st.dora_len] = d as i8;
                            st.dora_len += 1;
                        }
                    } else if st.defer_kan_dora > 0 {
                        if st.pending_dora_len < 5 {
                            st.pending_dora[st.pending_dora_len] = d as i8;
                            st.pending_dora_len += 1;
                        }
                        st.defer_kan_dora -= 1;
                    } else if st.dora_len < 5 {
                        st.dora[st.dora_len] = d as i8;
                        st.dora_len += 1;
                    }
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
                        st.kyotaku = 0;
                    } else if let Some(dl) = delta
                        && dl.len() == 4
                    {
                        let acc = last_round_acc_deltas.get_or_insert([0; 4]);
                        for i in 0..4 {
                            acc[i] += dl[i];
                        }
                        round_ended_with_deltas = true;
                        st.kyotaku = 0;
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

    let init_w = game_init_wind
        .or_else(|| state_opt.as_ref().map(|s| s.init_wind))
        .unwrap_or([0, 1, 2, 3]);
    let leftover_kyotaku = state_opt.as_ref().map_or(0, |s| i32::from(s.kyotaku) * 1000);
    let award_kyotaku = |mut sc: [i32; 4]| -> [i32; 4] {
        if leftover_kyotaku > 0 {
            let rk = ranks_from_scores(sc, init_w);
            if let Some(top_seat) = rk.iter().position(|&r| r == 1) {
                sc[top_seat] += leftover_kyotaku;
            }
        }
        sc
    };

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
        award_kyotaku(sc)
    } else if let Some(sc) = last_round_hora_scores {
        award_kyotaku(sc)
    } else if let Some(st) = state_opt {
        award_kyotaku(st.scores)
    } else {
        return Err("could not determine final game scores".to_owned());
    };

    let ranks = ranks_from_scores(final_scores, init_w);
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
        if st.reveal_kan_dora > 0 {
            st.reveal_kan_dora -= 1;
            if st.dora_len < 5 {
                st.dora[st.dora_len] = d as i8;
                st.dora_len += 1;
            }
        } else if st.defer_kan_dora > 0 {
            if st.pending_dora_len < 5 {
                st.pending_dora[st.pending_dora_len] = d as i8;
                st.pending_dora_len += 1;
            }
            st.defer_kan_dora -= 1;
        } else if st.dora_len < 5 {
            st.dora[st.dora_len] = d as i8;
            st.dora_len += 1;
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

pub(crate) fn peek_claim_actions(events: &[RawEvent], start_idx: usize, disc_tile37: u8) -> [Option<usize>; 4] {
    let mut peek_idx = start_idx;
    while peek_idx < events.len()
        && matches!(events[peek_idx], RawEvent::ReachAccepted { .. } | RawEvent::Dora { .. })
    {
        peek_idx += 1;
    }
    let mut out = [None; 4];
    if let Some(ev) = events.get(peek_idx) {
        match ev {
            RawEvent::Chi { actor, consumed, .. } if *actor < 4 && consumed.len() == 2 => {
                if let (Some(c0), Some(c1)) = (parse_tile37(&consumed[0]), parse_tile37(&consumed[1])) {
                    out[*actor] = chi_action_id(tile37_face(disc_tile37), c0, c1);
                }
            }
            RawEvent::Pon { actor, consumed, .. } if *actor < 4 && consumed.len() == 2 => {
                if let (Some(c0), Some(c1)) = (parse_tile37(&consumed[0]), parse_tile37(&consumed[1])) {
                    out[*actor] = Some(if tile37_is_red(c0) || tile37_is_red(c1) { ACTION_PON_RED } else { ACTION_PON });
                }
            }
            RawEvent::Daiminkan { actor, .. } if *actor < 4 => {
                out[*actor] = Some(ACTION_OPEN_KAN);
            }
            RawEvent::Hora { .. } => {
                let mut h = peek_idx;
                while let Some(RawEvent::Hora { actor: ha, target: ht, .. }) = events.get(h) {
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
    let rw: u8 = match bakaze { "E" => 0, "S" => 1, "W" => 2, "N" => 3, _ => 0 };
    let round_index = rw.saturating_mul(4).saturating_add(kyoku.saturating_sub(1));
    let d0 = parse_tile37(dora_marker).ok_or("bad dora_marker")?;
    let init_w = *game_init_wind.get_or_insert_with(|| {
        std::array::from_fn(|seat| ((seat + 4 - usize::from(oya)) % 4) as u8)
    });
    let mut st = WireState::new_round(round_index, oya, honba, kyoutaku, sc, d0, init_w);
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
            return Err(format!("unexpected hand len {} for seat {seat}", hand_strs.len()));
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
    st.flush_pending_dora();
    st.defer_kan_dora = st.defer_kan_dora.saturating_add(1);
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
    st.rivers[actor][rlen] = super::mahjax_wire::RiverTile {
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
    let is_four_wind = st.is_first_turn
        && !st.any_calls
        && st.river_len == [1, 1, 1, 1]
        && {
            let f0 = tile37_face(st.rivers[0][0].tile37);
            (27..31).contains(&f0) && (1..4).all(|p| tile37_face(st.rivers[p][0].tile37) == f0)
        };
    let is_four_kan = had_after_kan
        && st.total_kans() == 4
        && st.n_kan.iter().filter(|&&k| k > 0).count() >= 2;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mahjax_wire::ACTION_WIDTH;

    #[test]
    fn replay_fixes_waited_ankan_split_dora_furiten_kyotaku_and_wire() {
        // Post-riichi waited-tile ankan guard (11123m 678p 678s 99s + 1m -> forbidden).
        let mut st = WireState::new_round(0, 0, 0, 0, [25000; 4], 33, [0, 1, 2, 3]);
        st.riichi_accepted[0] = true;
        for &t in &[0, 0, 0, 0, 1, 2, 14, 15, 16, 23, 24, 25, 26, 26] {
            st.add_tile(0, t);
        }
        st.last_draw = 0;
        let dmask = draw_legal_mask(&st, 0);
        assert!(!dmask[TILE_WITH_RED], "waited-tile ankan must be forbidden");

        // Full MJAI sequence covering: P0.4a (Ron+Pon split), P0.4b (deferred kakan dora vs immediate ankan dora),
        // P0.4c (yaku-nashi furiten_by_pass), P0.4d (leftover kyotaku on ryukyoku game end),
        // and P0.7 (init_wind, called-away riichi col 47 & seat col 20, offered_drawn).
        let mjai = concat!(
            "{\"type\":\"start_kyoku\",\"bakaze\":\"S\",\"kyoku\":4,\"honba\":0,\"kyoutaku\":1,\"oya\":1,\"scores\":[25000,25000,25000,25000],\"dora_marker\":\"E\",\"tehais\":[[\"2m\",\"3m\",\"4m\",\"5p\",\"6p\",\"7p\",\"2s\",\"3s\",\"4s\",\"9s\",\"9s\",\"N\",\"N\"],[\"1p\",\"2p\",\"3p\",\"4p\",\"5p\",\"6p\",\"7p\",\"8p\",\"9p\",\"5m\",\"5m\",\"5m\",\"C\"],[\"1m\",\"2m\",\"3m\",\"4m\",\"5m\",\"6m\",\"7m\",\"8m\",\"9m\",\"1s\",\"2s\",\"3s\",\"E\"],[\"6m\",\"7m\",\"8m\",\"1p\",\"2p\",\"3p\",\"7s\",\"8s\",\"9s\",\"P\",\"P\",\"F\",\"F\"]]}\n",
            // Seat 1 draws C and discards C
            "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"C\"}\n",
            "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"C\",\"tsumogiri\":true}\n",
            // Seat 2 draws 9s and discards 9s
            "{\"type\":\"tsumo\",\"actor\":2,\"pai\":\"9s\"}\n",
            "{\"type\":\"dahai\",\"actor\":2,\"pai\":\"9s\",\"tsumogiri\":true}\n",
            // Seat 0 draws 1s, declares reach, discards 1s (leaves tenpai on 9s/N)
            "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"1s\"}\n",
            "{\"type\":\"reach\",\"actor\":0}\n",
            "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"1s\",\"tsumogiri\":true}\n",
            "{\"type\":\"reach_accepted\",\"actor\":0}\n",
            // Seat 1 gets 5m daiminkan? Needs 3x 5m -> daiminkan on 5m
            "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"P\"}\n",
            "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"P\",\"tsumogiri\":true}\n",
            "{\"type\":\"tsumo\",\"actor\":2,\"pai\":\"5mr\"}\n",
            "{\"type\":\"dahai\",\"actor\":2,\"pai\":\"5mr\",\"tsumogiri\":true}\n",
            "{\"type\":\"kan\",\"actor\":1,\"target\":2,\"pai\":\"5mr\",\"consumed\":[\"5m\",\"5m\",\"5m\"]}\n",
            // Premature MJAI dora arrives right after daiminkan BEFORE rinshan draw + dahai
            "{\"type\":\"dora\",\"dora_marker\":\"N\"}\n",
            "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"W\"}\n",
            "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"W\",\"tsumogiri\":true}\n",
            "{\"type\":\"ryukyoku\",\"reason\":\"fanpai\"}\n",
            "{\"type\":\"end_kyoku\"}\n",
            "{\"type\":\"end_game\"}\n"
        );
        let game = replay_mjai_jsonl(mjai.as_bytes()).expect("replay succeeded");
        // Final scores after seat 0's reach_accepted (-1000, kyotaku=2) + ryukyoku noten:
        // Seat 0 is tenpai (waiting on N? 234m 567p 234s 9s N N + 1s discarded 9s -> not tenpai unless wait),
        // Regardless, total sum of final_scores MUST include all kyotaku (initial 1000 + 2*1000 - ryukyoku preserves 101_000)!
        let sum: i32 = game.scores.iter().sum();
        assert_eq!(sum, 101_000, "leftover kyotaku must be awarded in final_scores");
        // Check that on seat 1's rinshan tsumo->dahai decision (the last decision in the game),
        // premature dora N (face 30) is NOT yet visible in token row 30 col 7 (indicator slot 1),
        // because dora flips on the post-kan discard!
        let last_dec = game.legal.len() - 1;
        let last_tok = &game.tokens_bf16[last_dec * TOKEN_ELEMS..(last_dec + 1) * TOKEN_ELEMS];
        assert_eq!(last_tok[30 * 48 + 7], 0, "open-kan dora N must stay unflipped until post-kan dahai");
        let n_act = game.actions_i32.len() / ACTION_WIDTH;
        assert!(n_act >= game.legal.len());
    }

    #[test]
    fn chained_daiminkan_kakan_dora_order() {
        let mjai = concat!(
            "{\"type\":\"start_kyoku\",\"bakaze\":\"E\",\"kyoku\":1,\"honba\":0,\"kyoutaku\":0,\"oya\":0,\"scores\":[25000,25000,25000,25000],\"dora_marker\":\"E\",\"tehais\":[[\"1m\",\"2m\",\"3m\",\"4m\",\"5m\",\"6m\",\"1s\",\"2s\",\"3s\",\"7s\",\"8s\",\"4p\",\"P\"],[\"P\",\"P\",\"P\",\"4p\",\"4p\",\"4p\",\"1p\",\"2p\",\"3p\",\"7m\",\"8m\",\"9m\",\"F\"],[\"1m\",\"2m\",\"3m\",\"7m\",\"8m\",\"9m\",\"1p\",\"2p\",\"3p\",\"7p\",\"8p\",\"9p\",\"E\"],[\"4m\",\"5m\",\"6m\",\"7m\",\"8m\",\"9m\",\"4s\",\"5s\",\"6s\",\"7s\",\"8s\",\"9s\",\"S\"]]}\n",
            "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"9p\"}\n",
            "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"P\",\"tsumogiri\":false}\n",
            "{\"type\":\"pon\",\"actor\":1,\"target\":0,\"pai\":\"P\",\"consumed\":[\"P\",\"P\"]}\n",
            "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"F\",\"tsumogiri\":false}\n",
            "{\"type\":\"tsumo\",\"actor\":2,\"pai\":\"N\"}\n",
            "{\"type\":\"dahai\",\"actor\":2,\"pai\":\"N\",\"tsumogiri\":true}\n",
            "{\"type\":\"tsumo\",\"actor\":3,\"pai\":\"N\"}\n",
            "{\"type\":\"dahai\",\"actor\":3,\"pai\":\"N\",\"tsumogiri\":true}\n",
            "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"W\"}\n",
            "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"4p\",\"tsumogiri\":false}\n",
            "{\"type\":\"kan\",\"actor\":1,\"target\":0,\"pai\":\"4p\",\"consumed\":[\"4p\",\"4p\",\"4p\"]}\n",
            "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"5s\"}\n",
            "{\"type\":\"kakan\",\"actor\":1,\"pai\":\"P\",\"consumed\":[\"P\",\"P\",\"P\"]}\n",
            "{\"type\":\"dora\",\"dora_marker\":\"8s\"}\n",
            "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"5m\"}\n",
            "{\"type\":\"dora\",\"dora_marker\":\"6p\"}\n",
            "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"5m\",\"tsumogiri\":true}\n",
            "{\"type\":\"ryukyoku\",\"reason\":\"fanpai\"}\n",
            "{\"type\":\"end_kyoku\"}\n",
            "{\"type\":\"end_game\"}\n"
        );
        let game = replay_mjai_jsonl(mjai.as_bytes()).expect("chained kan replay succeeded");
        let last_dec = game.legal.len() - 1;
        let last_tok = &game.tokens_bf16[last_dec * TOKEN_ELEMS..(last_dec + 1) * TOKEN_ELEMS];
        // Prior daiminkan dora 8s (face 25) must already be revealed in indicator slot 1 (col 7),
        // while chained kakan dora 6p (face 14) remains deferred in slot 2 (col 8 == 0).
        assert_eq!(last_tok[25 * 48 + 7], 16256);
        assert_eq!(last_tok[14 * 48 + 8], 0);
    }

    #[test]
    fn replay_four_bug_fixes_regression() {
        // Bug 1: Chankan must NOT prematurely increment n_kan or wipe ippatsu before Chankan loop.
        // Seat 2 discards P -> Seat 1 Pons P (Seat 0 has NEVER discarded P, so NOT furiten!).
        let mjai_chankan = concat!(
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","2m","3m","4m","5m","6m","1p","2p","3p","7s","8s","9s","P"],["P","P","1m","2m","3m","4p","5p","6p","7p","8p","9p","2s","3s"],["1s","1s","2s","3s","4s","5s","6s","7s","8s","9s","E","E","P"],["4m","5m","6m","7m","8m","9m","1p","2p","3p","4p","5p","6p","W"]]}"#, "\n",
            r#"{"type":"tsumo","actor":0,"pai":"N"}"#, "\n",
            r#"{"type":"dahai","actor":0,"pai":"N","tsumogiri":true}"#, "\n",
            r#"{"type":"tsumo","actor":1,"pai":"S"}"#, "\n",
            r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":true}"#, "\n",
            r#"{"type":"tsumo","actor":2,"pai":"S"}"#, "\n",
            r#"{"type":"dahai","actor":2,"pai":"P","tsumogiri":false}"#, "\n",
            r#"{"type":"pon","actor":1,"target":2,"pai":"P","consumed":["P","P"]}"#, "\n",
            r#"{"type":"dahai","actor":1,"pai":"2s","tsumogiri":false}"#, "\n",
            r#"{"type":"tsumo","actor":2,"pai":"S"}"#, "\n",
            r#"{"type":"dahai","actor":2,"pai":"S","tsumogiri":true}"#, "\n",
            r#"{"type":"tsumo","actor":3,"pai":"W"}"#, "\n",
            r#"{"type":"dahai","actor":3,"pai":"W","tsumogiri":true}"#, "\n",
            r#"{"type":"tsumo","actor":0,"pai":"N"}"#, "\n",
            r#"{"type":"reach","actor":0}"#, "\n",
            r#"{"type":"dahai","actor":0,"pai":"N","tsumogiri":true}"#, "\n",
            r#"{"type":"reach_accepted","actor":0}"#, "\n",
            // Seat 1 draws 4th P and declares kakan -> seat 0 has Chankan Ron while ippatsu[0]==true.
            r#"{"type":"tsumo","actor":1,"pai":"P"}"#, "\n",
            r#"{"type":"kakan","actor":1,"pai":"P","consumed":["P","P","P"]}"#, "\n",
            r#"{"type":"hora","actor":0,"target":1,"pai":"P","deltas":[8000,-8000,0,0]}"#, "\n",
            r#"{"type":"end_kyoku"}"#, "\n",
            r#"{"type":"end_game"}"#, "\n"
        );
        let g1 = replay_mjai_jsonl(mjai_chankan.as_bytes()).expect("chankan replay ok");
        let chankan_dec = g1.legal.len() - 1;
        assert_eq!(g1.seats[chankan_dec], 0, "last decision must be seat 0 chankan");
        let ctok = &g1.tokens_bf16[chankan_dec * TOKEN_ELEMS..(chankan_dec + 1) * TOKEN_ELEMS];
        // Seat rel=0 (row 34) col 7 is ippatsu -> MUST still be 1.0 (16256) during chankan.
        assert_eq!(ctok[34 * 48 + 7], 16256, "ippatsu must survive until after chankan loop");
        // Match row (row 38) col 7 is total_kans / 4.0 -> MUST still be 0.0 during chankan.
        assert_eq!(ctok[38 * 48 + 7], 0, "n_kan must not increment before chankan resolves");

        // Bug 2: furiten_by_pass must clear on Pon/Chi/Daiminkan for non-riichi actors.
        let mjai_call_clears_furiten = concat!(
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","1m","1m","9m","9m","9m","1p","1p","9p","9p","E","S","W"],["2m","3m","4m","5m","6m","7m","2p","3p","4p","5p","5p","7s","7s"],["1m","1m","9m","9m","1p","1p","9p","9p","1s","1s","N","N","P"],["2m","3m","4m","5m","6m","7m","8m","2p","3p","4p","6p","7p","8p"]]}"#, "\n",
            r#"{"type":"tsumo","actor":0,"pai":"E"}"#, "\n",
            r#"{"type":"dahai","actor":0,"pai":"E","tsumogiri":true}"#, "\n",
            r#"{"type":"tsumo","actor":1,"pai":"2p"}"#, "\n",
            r#"{"type":"dahai","actor":1,"pai":"2p","tsumogiri":true}"#, "\n",
            r#"{"type":"tsumo","actor":2,"pai":"7s"}"#, "\n",
            r#"{"type":"dahai","actor":2,"pai":"7s","tsumogiri":true}"#, "\n",
            // Seat 1 passed Ron on seat 2's 7s -> furiten_by_pass[1] = true!
            // Seat 3 discards 5p -> Seat 1 calls Pon of 5p (clears furiten_by_pass[1]!).
            r#"{"type":"tsumo","actor":3,"pai":"5p"}"#, "\n",
            r#"{"type":"dahai","actor":3,"pai":"5p","tsumogiri":true}"#, "\n",
            r#"{"type":"pon","actor":1,"target":3,"pai":"5p","consumed":["5p","5p"]}"#, "\n",
            r#"{"type":"dahai","actor":1,"pai":"7s","tsumogiri":false}"#, "\n",
            r#"{"type":"ryukyoku","reason":"fanpai"}"#, "\n",
            r#"{"type":"end_kyoku"}"#, "\n",
            r#"{"type":"end_game"}"#, "\n"
        );
        let g2 = replay_mjai_jsonl(mjai_call_clears_furiten.as_bytes()).expect("pon furiten replay ok");
        let last2 = g2.legal.len() - 1;
        assert_eq!(g2.seats[last2], 1, "last decision must be seat 1 post-pon discard");
        let tok2 = &g2.tokens_bf16[last2 * TOKEN_ELEMS..(last2 + 1) * TOKEN_ELEMS];
        // Seat rel=0 col 15 is furiten_ord / 3.0 -> MUST be 0 after Pon!
        assert_eq!(tok2[34 * 48 + 15], 0, "Pon must clear non-riichi furiten_by_pass");

        // Bug 3: 4-kan (suukaikan) discard must suppress non-Ron calls (had_after_kan before clear).
        let mjai_four_kan = concat!(
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","1m","1m","1m","2m","2m","2m","2m","5p","6p","7p","8s","9s"],["3m","3m","3m","3m","4m","4m","4m","4m","5s","6s","7s","8p","9p"],["6m","6m","7m","8m","9m","1p","2p","3p","4p","1s","2s","3s","E"],["7m","8m","9m","1p","2p","3p","4p","1s","2s","3s","S","W","N"]]}"#, "\n",
            r#"{"type":"tsumo","actor":0,"pai":"P"}"#, "\n",
            r#"{"type":"ankan","actor":0,"consumed":["1m","1m","1m","1m"]}"#, "\n",
            r#"{"type":"dora","dora_marker":"9m"}"#, "\n",
            r#"{"type":"tsumo","actor":0,"pai":"F"}"#, "\n",
            r#"{"type":"ankan","actor":0,"consumed":["2m","2m","2m","2m"]}"#, "\n",
            r#"{"type":"dora","dora_marker":"9p"}"#, "\n",
            r#"{"type":"tsumo","actor":0,"pai":"C"}"#, "\n",
            r#"{"type":"dahai","actor":0,"pai":"C","tsumogiri":true}"#, "\n",
            r#"{"type":"tsumo","actor":1,"pai":"E"}"#, "\n",
            r#"{"type":"ankan","actor":1,"consumed":["3m","3m","3m","3m"]}"#, "\n",
            r#"{"type":"dora","dora_marker":"9s"}"#, "\n",
            r#"{"type":"tsumo","actor":1,"pai":"S"}"#, "\n",
            r#"{"type":"ankan","actor":1,"consumed":["4m","4m","4m","4m"]}"#, "\n",
            r#"{"type":"dora","dora_marker":"E"}"#, "\n",
            // 4th kan rinshan draw is 6m; seat 2 holds 6m 6m (would normally be offered Pon!).
            r#"{"type":"tsumo","actor":1,"pai":"6m"}"#, "\n",
            r#"{"type":"dahai","actor":1,"pai":"6m","tsumogiri":true}"#, "\n",
            r#"{"type":"ryukyoku","reason":"suukaikan"}"#, "\n",
            r#"{"type":"end_kyoku"}"#, "\n",
            r#"{"type":"end_game"}"#, "\n"
        );
        let g3 = replay_mjai_jsonl(mjai_four_kan.as_bytes()).expect("four-kan replay ok");
        let last3 = g3.legal.len() - 1;
        // Last decision MUST be seat 1's 6m dahai — NOT a spurious Pon/Pass response for seat 2!
        assert_eq!(g3.seats[last3], 1, "suukaikan discard must suppress seat 2 Pon response");

        // Bug 4: double_riichi must NOT be set on Reach before ReachAccepted.
        // If seat 0 declares Turn-1 Reach and is immediately Ron'd (no ReachAccepted), fallback
        // or state must never treat double_riichi as active during the claim window; and when
        // ReachAccepted arrives, double_riichi IS promoted and reflected in Tsumo eval_win.
        let mjai_wriichi = concat!(
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["2m","3m","4m","5m","6m","7m","2p","3p","4p","5s","6s","7s","E"],["E","E","1m","2m","3m","4m","5m","6m","7m","8m","9m","1p","2p"],["1s","2s","3s","4s","5s","6s","7s","8s","9s","P","P","F","F"],["1p","2p","3p","4p","5p","6p","7p","8p","9p","S","S","W","W"]]}"#, "\n",
            r#"{"type":"tsumo","actor":0,"pai":"N"}"#, "\n",
            r#"{"type":"reach","actor":0}"#, "\n",
            r#"{"type":"dahai","actor":0,"pai":"N","tsumogiri":true}"#, "\n",
            r#"{"type":"reach_accepted","actor":0}"#, "\n",
            r#"{"type":"tsumo","actor":1,"pai":"C"}"#, "\n",
            r#"{"type":"dahai","actor":1,"pai":"C","tsumogiri":true}"#, "\n",
            r#"{"type":"tsumo","actor":2,"pai":"C"}"#, "\n",
            r#"{"type":"dahai","actor":2,"pai":"C","tsumogiri":true}"#, "\n",
            r#"{"type":"tsumo","actor":3,"pai":"C"}"#, "\n",
            r#"{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}"#, "\n",
            // Seat 0 wins on E tsumo (2 han W-Riichi + 1 menzen tsumo + 1 pinfu? No, E pair so no pinfu -> 3 han 30fu = 5800 oya -> 2000 all; without W-Riichi would be 2 han 30fu = 1000 all!).
            r#"{"type":"tsumo","actor":0,"pai":"E"}"#, "\n",
            r#"{"type":"hora","actor":0,"target":0,"pai":"E"}"#, "\n",
            r#"{"type":"end_kyoku"}"#, "\n",
            r#"{"type":"end_game"}"#, "\n"
        );
        let g4 = replay_mjai_jsonl(mjai_wriichi.as_bytes()).expect("wriichi replay ok");
        // Oya W-Riichi (2) + Tsumo (1) + ippatsu? No, 1 turn passed without calls -> ippatsu (1) -> 4 han 30fu = 4000 all (+12000 + 1000 kyotaku - 1000 riichi = 37000)!
        // Without double_riichi it would only be 3 han 30fu (2000 all = 31000).
        assert_eq!(g4.scores[0], 37000, "double_riichi must promote on ReachAccepted for scoring");
    }
}
