//! Omniscient 4-player MJAI replay emitting raw Hydra3 v7.2 [`H3BcV72RawDecision`]
//! snapshots for GPU-side `wire_version=7` encoding without CPU shanten or v7.1 wire work.

use riichienv_core::agari;
use riichienv_core::types::Hand;
use serde::Deserialize;

use super::mahjax_wire::{
    ACTION_COUNT, ACTION_KYUUSHU, ACTION_PASS, ACTION_RIICHI, ACTION_RON, ACTION_TSUMO,
    ACTION_TSUMOGIRI, TILE_FACES, TILE_WITH_RED, WireState, red_tile37_for_face, tile37_face,
};
use super::mahjax_wire_v71::{
    ACTION_COUNT_V71, ACTION_RIICHI_DISCARD_FIRST, ACTION_RIICHI_TSUMOGIRI,
};
use super::mjai_serve::H3MjaiPublicState;
use super::replay::{
    RawEvent, apply_ankan_state, apply_chi_state, apply_dahai_pre_response_state,
    apply_daiminkan_state, apply_dora_event, apply_hora_fallback_score,
    apply_kakan_pre_chankan_state, apply_pon_state, build_response_masks, build_start_kyoku_state,
    claims_open_to_rs, compute_ryukyoku_fallback_scores, draw_legal_mask, next_meld_player_rs,
    parse_tile37, peek_claim_actions, ranks_from_scores, response_legal_mask,
};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct H3BcV72RawDecision {
    pub r#pub: H3MjaiPublicState,
    pub all_hands_with_red: [[u8; TILE_WITH_RED]; 4],
    pub pon_pos: [[i16; 4]; 4],
    pub pon_has_red: [[u8; 4]; 4],
    pub term_ranks4: [u8; 4],
    pub chosen_action_id: u8,
    pub forced: u8,
    pub critic_keep: u8,
    pub pad0: u8,
    pub kyoku_delta_pts: i32,
    pub actor_weight: f32,
    pub final_scores4: [i32; 4],
}

const _: () = {
    assert!(size_of::<H3BcV72RawDecision>() == 1168);
    assert!(align_of::<H3BcV72RawDecision>() == 4);
    assert!(!std::mem::needs_drop::<H3BcV72RawDecision>());
};

#[derive(Deserialize)]
struct StartGamePlayerName {
    #[serde(default)]
    name: Option<String>,
}

#[derive(Deserialize)]
struct StartGameNames {
    #[serde(default)]
    names: Option<Vec<String>>,
    #[serde(default)]
    players: Option<Vec<StartGamePlayerName>>,
}

pub(crate) struct EncodedGameV72 {
    pub decisions: Vec<H3BcV72RawDecision>,
    pub kyoku_idx: Vec<u16>,
    pub scores: [i32; 4],
    pub ranks: [u8; 4],
    pub names: [String; 4],
}

struct ReplayV72Buffers {
    decisions: Vec<H3BcV72RawDecision>,
    kyoku_idx: Vec<u16>,
    current_kyoku_idx: u16,
}

impl ReplayV72Buffers {
    fn new() -> Self {
        Self {
            decisions: Vec::with_capacity(512),
            kyoku_idx: Vec::with_capacity(512),
            current_kyoku_idx: 0,
        }
    }
}

struct KyokuTrackerV72 {
    dec_start: usize,
    start_scores: [i32; 4],
    riichi_accepted: [bool; 4],
    end_scores: Option<[i32; 4]>,
    acc_deltas: Option<[i32; 4]>,
    hora_scores: Option<[i32; 4]>,
    finalized: bool,
}

impl KyokuTrackerV72 {
    fn new(dec_start: usize, start_scores: [i32; 4]) -> Self {
        Self {
            dec_start,
            start_scores,
            riichi_accepted: [false; 4],
            end_scores: None,
            acc_deltas: None,
            hora_scores: None,
            finalized: false,
        }
    }

    fn finalize(&mut self, bufs: &mut ReplayV72Buffers, fallback_scores: Option<[i32; 4]>) {
        if self.finalized {
            return;
        }
        self.finalized = true;
        let deltas = if let Some(end_sc) = self.end_scores {
            std::array::from_fn(|s| end_sc[s] - self.start_scores[s])
        } else if let Some(acc) = self.acc_deltas {
            std::array::from_fn(|s| acc[s] - if self.riichi_accepted[s] { 1000 } else { 0 })
        } else if let Some(hs) = self.hora_scores {
            std::array::from_fn(|s| hs[s] - self.start_scores[s])
        } else if let Some(fb) = fallback_scores {
            std::array::from_fn(|s| fb[s] - self.start_scores[s])
        } else {
            [0; 4]
        };
        for dec in &mut bufs.decisions[self.dec_start..] {
            let s = usize::from(dec.r#pub.seat).min(3);
            dec.kyoku_delta_pts = deltas[s];
        }
    }
}

#[inline]
fn is_tenpai_after_discard(hand34: &[u8; TILE_FACES], face: usize) -> bool {
    if face >= TILE_FACES || hand34[face] == 0 {
        return false;
    }
    let mut h = Hand::default();
    h.counts.copy_from_slice(hand34);
    h.counts[face] -= 1;
    agari::is_tenpai(&mut h)
}

fn snapshot_public_state(
    st: &WireState,
    actor: u8,
    legacy_legal: &[bool; ACTION_COUNT],
    is_chankan: bool,
) -> H3MjaiPublicState {
    let me = usize::from(actor).min(3);
    let mut out = H3MjaiPublicState {
        scores: st.scores,
        riichi_pos: st.riichi_declared_pos,
        valid: 1,
        seat: actor,
        round_index: st.round_index,
        dealer: st.dealer,
        honba: st.honba,
        kyotaku: st.kyotaku,
        live_wall: st.live_wall,
        dora_len: st.dora_len.min(5) as u8,
        dora: st.dora,
        last_draw: st.last_draw,
        last_player: st.last_player,
        target_tile: st.target_tile,
        kan_declared: u8::from(st.kan_declared),
        is_after_kan: u8::from(st.is_after_kan),
        is_chankan: u8::from(is_chankan),
        init_wind: st.init_wind,
        seat_wind: st.seat_wind,
        n_kan: st.n_kan,
        hero_hand_with_red: st.hand_with_red[me],
        pon_count: st.pon_count,
        ..Default::default()
    };
    for p in 0..4usize {
        out.riichi_declared[p] = u8::from(st.riichi_declared[p]);
        out.riichi_accepted[p] = u8::from(st.riichi_accepted[p]);
        out.double_riichi[p] = u8::from(st.double_riichi[p]);
        out.ippatsu[p] = u8::from(st.ippatsu[p]);
        out.furiten_by_discard[p] = u8::from(st.furiten_by_discard[p]);
        out.furiten_by_pass[p] = u8::from(st.furiten_by_pass[p]);
        let rl = st.river_len[p].min(24);
        out.river_len[p] = rl as u8;
        for r in 0..rl {
            let rv = st.rivers[p][r];
            out.river_tile37[p][r] = rv.tile37;
            out.river_flags[p][r] =
                u8::from(rv.tsumogiri) | (u8::from(rv.riichi) << 1) | (u8::from(rv.gray) << 2);
            out.river_pos[p][r] = rv.history_pos;
        }
        let ml = st.meld_len[p].min(4);
        out.meld_len[p] = ml as u8;
        for s in 0..ml {
            let m = st.melds[p][s];
            out.meld_kind[p][s] = m.kind;
            out.meld_faces[p][s] = m.faces;
            for k in 0..4usize {
                out.meld_red[p][s][k] = u8::from(m.red[k]);
            }
            out.meld_called_slot[p][s] = m.called_slot;
            out.meld_source_abs[p][s] = m.source_abs;
            out.meld_call_pos[p][s] = m.call_pos;
        }
    }
    for (a, &v) in legacy_legal.iter().enumerate() {
        out.legal_mask[a] = u8::from(v);
    }
    out
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal v7.2 raw decision emitter"
)]
fn emit_decision_v72(
    state: &WireState,
    pon_pos: &[[i16; 4]; 4],
    pon_has_red: &[[u8; 4]; 4],
    actor: u8,
    legacy_legal: &[bool; ACTION_COUNT],
    chosen_v72: usize,
    is_chankan: bool,
    bufs: &mut ReplayV72Buffers,
) -> bool {
    let a_us = usize::from(actor);
    if a_us >= 4 || chosen_v72 >= ACTION_COUNT_V71 || chosen_v72 == ACTION_RIICHI {
        return false;
    }
    let chosen_legal = if chosen_v72 < ACTION_COUNT {
        legacy_legal[chosen_v72]
    } else if chosen_v72 == ACTION_RIICHI_TSUMOGIRI {
        legacy_legal[ACTION_RIICHI]
            && legacy_legal[ACTION_TSUMOGIRI]
            && state.last_draw >= 0
            && (state.last_draw as usize) < TILE_WITH_RED
            && is_tenpai_after_discard(
                &state.hand34[a_us],
                usize::from(tile37_face(state.last_draw as u8)),
            )
    } else {
        let t37 = chosen_v72 - ACTION_RIICHI_DISCARD_FIRST;
        legacy_legal[ACTION_RIICHI]
            && t37 < TILE_WITH_RED
            && legacy_legal[t37]
            && is_tenpai_after_discard(&state.hand34[a_us], usize::from(tile37_face(t37 as u8)))
    };
    if !chosen_legal {
        return false;
    }

    let legal_count = legacy_legal.iter().filter(|&&v| v).count();
    let chosen_action_id = if chosen_v72 < ACTION_COUNT_V71 {
        chosen_v72 as u8
    } else {
        255
    };
    let pub_state = snapshot_public_state(state, actor, legacy_legal, is_chankan);
    bufs.decisions.push(H3BcV72RawDecision {
        r#pub: pub_state,
        all_hands_with_red: state.hand_with_red,
        pon_pos: *pon_pos,
        pon_has_red: *pon_has_red,
        term_ranks4: [0; 4],
        chosen_action_id,
        forced: u8::from(legal_count <= 1),
        critic_keep: 1,
        pad0: 0,
        kyoku_delta_pts: 0,
        actor_weight: 1.0,
        final_scores4: [0; 4],
    });
    bufs.kyoku_idx.push(bufs.current_kyoku_idx);
    true
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal v7.2 kakan + chankan transition"
)]
fn apply_kakan_v72(
    st: &mut WireState,
    pon_pos: &[[i16; 4]; 4],
    pon_has_red: &[[u8; 4]; 4],
    actor: usize,
    t: u8,
    events: &[RawEvent],
    idx: usize,
    bufs: &mut ReplayV72Buffers,
) -> Result<(), String> {
    let face = tile37_face(t);
    let legal = draw_legal_mask(st, actor);
    if !emit_decision_v72(
        st,
        pon_pos,
        pon_has_red,
        actor as u8,
        &legal,
        TILE_WITH_RED + usize::from(face),
        false,
        bufs,
    ) {
        return Err("kakan not legal".to_owned());
    }
    let pre_kakan_pending = st.pending_dora_len;
    apply_kakan_pre_chankan_state(st, actor, t)?;
    let mut chankan_ron = [false; 4];
    let mut h = idx + 1;
    while let Some(RawEvent::Hora {
        actor: ha,
        target: ht,
        ..
    }) = events.get(h)
    {
        if *ha < 4 && *ha != *ht {
            chankan_ron[*ha] = true;
        }
        h += 1;
    }
    let mut any_ron = false;
    for rel in 1..4usize {
        let s = (actor + rel) % 4;
        let rmask = response_legal_mask(st, s, actor, t, true);
        if !rmask[ACTION_PASS] {
            continue;
        }
        let chosen_resp = if chankan_ron[s] {
            ACTION_RON
        } else {
            ACTION_PASS
        };
        any_ron |= chosen_resp == ACTION_RON;
        st.current_player = s as u8;
        if !emit_decision_v72(
            st,
            pon_pos,
            pon_has_red,
            s as u8,
            &rmask,
            chosen_resp,
            true,
            bufs,
        ) {
            return Err("chankan response not legal".to_owned());
        }
        if chosen_resp == ACTION_PASS && rmask[ACTION_RON] {
            st.furiten_by_pass[s] = true;
        }
    }
    if !any_ron {
        st.n_kan[actor] += 1;
        st.is_after_kan = true;
        st.ippatsu = [false; 4];
        let take = pre_kakan_pending.min(st.pending_dora_len);
        if take > 0 {
            for &d in &st.pending_dora[..take] {
                if d >= 0 && st.dora_len < 5 {
                    st.dora[st.dora_len] = d;
                    st.dora_len += 1;
                }
            }
            let rem = st.pending_dora_len - take;
            st.pending_dora.copy_within(take..st.pending_dora_len, 0);
            st.pending_dora[rem..].fill(-1);
            st.pending_dora_len = rem;
        }
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared dahai post-emit transition for normal and fused riichi"
)]
fn apply_dahai_after_emit_v72(
    st: &mut WireState,
    pon_pos: &[[i16; 4]; 4],
    pon_has_red: &[[u8; 4]; 4],
    actor: usize,
    t: u8,
    actual_tsumogiri: bool,
    was_riichi_decl: bool,
    events: &[RawEvent],
    idx: &mut usize,
    bufs: &mut ReplayV72Buffers,
) -> Result<(), String> {
    let had_after_kan = apply_dahai_pre_response_state(
        st,
        actor,
        t,
        actual_tsumogiri,
        was_riichi_decl,
        events,
        idx,
    )?;
    let mut claim_action_by_seat = peek_claim_actions(events, *idx + 1, t);
    let mut masks = build_response_masks(st, actor, t, had_after_kan);
    let mut any_ron_chosen = false;
    loop {
        let next_seat = if any_ron_chosen {
            (1..4usize)
                .map(|rel| (actor + rel) % 4)
                .find(|&s| masks[s][ACTION_RON])
        } else {
            next_meld_player_rs(&masks, actor)
        };
        let Some(s) = next_seat else { break };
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
        if !emit_decision_v72(
            st,
            pon_pos,
            pon_has_red,
            s as u8,
            &open_mask,
            chosen_resp,
            false,
            bufs,
        ) {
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
    *idx += 1;
    Ok(())
}

/// Replays one MJAI JSONL payload into raw omniscient Hydra3 v7.2 decisions without CPU shanten
/// or v7.1 token/action encoding.
pub(crate) fn replay_mjai_jsonl_v72(data: &[u8]) -> Result<EncodedGameV72, String> {
    let text = std::str::from_utf8(data).map_err(|e| format!("invalid utf-8: {e}"))?;
    let mut events = Vec::with_capacity(1024);
    let mut player_names: [String; 4] = std::array::from_fn(|_| String::new());
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            let ev = serde_json::from_str::<RawEvent>(trimmed)
                .map_err(|e| format!("json parse: {e}"))?;
            if matches!(ev, RawEvent::StartGame { .. })
                && let Ok(meta) = serde_json::from_str::<StartGameNames>(trimmed)
            {
                if let Some(ns) = meta.names
                    && ns.len() == 4
                {
                    player_names = ns
                        .try_into()
                        .unwrap_or_else(|_| std::array::from_fn(|_| String::new()));
                } else if let Some(ps) = meta.players
                    && ps.len() == 4
                {
                    for (dst, p) in player_names.iter_mut().zip(ps) {
                        if let Some(name) = p.name {
                            *dst = name;
                        }
                    }
                }
            }
            events.push(ev);
        }
    }
    if events.is_empty() {
        return Err("empty mjai stream".to_owned());
    }

    let mut meta_final_scores: Option<[i32; 4]> = None;
    if let RawEvent::StartGame { players: Some(ps) } = &events[0]
        && ps.len() == 4
        && ps.iter().all(|p| p.final_score.is_some())
    {
        meta_final_scores = Some(std::array::from_fn(|i| ps[i].final_score.unwrap_or(0)));
    }

    let mut bufs = ReplayV72Buffers::new();
    let mut next_kyoku_idx = 0u16;
    let mut state_opt: Option<WireState> = None;
    let mut game_init_wind: Option<[u8; 4]> = None;
    let mut pending_double_riichi = [false; 4];
    let mut pon_pos = [[-1i16; 4]; 4];
    let mut pon_has_red = [[0u8; 4]; 4];
    let mut kyoku: Option<KyokuTrackerV72> = None;

    let mut idx = 0usize;
    while idx < events.len() {
        match &events[idx] {
            RawEvent::StartKyoku {
                bakaze,
                kyoku: k_num,
                honba,
                kyoutaku,
                oya,
                scores,
                dora_marker,
                tehais,
            } => {
                let (st, sc) = build_start_kyoku_state(
                    bakaze,
                    *k_num,
                    *honba,
                    *kyoutaku,
                    *oya,
                    scores,
                    dora_marker,
                    tehais,
                    &mut game_init_wind,
                )?;
                if let Some(kt) = kyoku.as_mut() {
                    kt.finalize(&mut bufs, Some(sc));
                }
                bufs.current_kyoku_idx = next_kyoku_idx;
                next_kyoku_idx = next_kyoku_idx.saturating_add(1);
                pending_double_riichi = [false; 4];
                pon_pos = [[-1i16; 4]; 4];
                pon_has_red = [[0u8; 4]; 4];
                kyoku = Some(KyokuTrackerV72::new(bufs.decisions.len(), sc));
                state_opt = Some(st);
                idx += 1;
            }
            RawEvent::Tsumo { actor, pai } => {
                let st = state_opt.as_mut().ok_or("tsumo before start_kyoku")?;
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
                if !st.riichi_accepted[*actor] {
                    st.furiten_by_pass[*actor] = false;
                }
                idx += 1;
            }
            RawEvent::Reach { actor } => {
                let st = state_opt.as_mut().ok_or("reach before start_kyoku")?;
                if *actor >= 4 {
                    return Err("bad reach actor".to_owned());
                }
                let Some(RawEvent::Dahai {
                    actor: d_actor,
                    pai,
                    tsumogiri,
                }) = events.get(idx + 1)
                else {
                    return Err("reach not followed by dahai".to_owned());
                };
                if *d_actor != *actor {
                    return Err("reach followed by different actor dahai".to_owned());
                }
                let t = parse_tile37(pai).ok_or("bad fused reach dahai pai")?;
                let legacy_legal = draw_legal_mask(st, *actor);
                if !legacy_legal[ACTION_RIICHI] {
                    return Err("fused reach not legal".to_owned());
                }
                let chosen_v72 = if (*tsumogiri && legacy_legal[ACTION_TSUMOGIRI])
                    || (st.last_draw == t as i8
                        && !legacy_legal[usize::from(t)]
                        && legacy_legal[ACTION_TSUMOGIRI])
                {
                    ACTION_RIICHI_TSUMOGIRI
                } else {
                    ACTION_RIICHI_DISCARD_FIRST + usize::from(t)
                };
                if !emit_decision_v72(
                    st,
                    &pon_pos,
                    &pon_has_red,
                    *actor as u8,
                    &legacy_legal,
                    chosen_v72,
                    false,
                    &mut bufs,
                ) {
                    return Err("fused riichi discard not legal".to_owned());
                }
                let rpos = st.next_history_pos();
                st.riichi_declared[*actor] = true;
                st.riichi_declared_pos[*actor] = rpos;
                st.last_public_pos[*actor] = rpos;
                pending_double_riichi[*actor] =
                    st.is_first_turn && !st.any_calls && st.river_len[*actor] == 0;
                idx += 1;
                apply_dahai_after_emit_v72(
                    st,
                    &pon_pos,
                    &pon_has_red,
                    *actor,
                    t,
                    chosen_v72 == ACTION_RIICHI_TSUMOGIRI,
                    true,
                    &events,
                    &mut idx,
                    &mut bufs,
                )?;
            }
            RawEvent::ReachAccepted { actor } => {
                let st = state_opt
                    .as_mut()
                    .ok_or("reach_accepted before start_kyoku")?;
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
                if let Some(kt) = kyoku.as_mut() {
                    kt.riichi_accepted[*actor] = true;
                }
                idx += 1;
            }
            RawEvent::Dahai {
                actor,
                pai,
                tsumogiri,
            } => {
                let st = state_opt.as_mut().ok_or("dahai before start_kyoku")?;
                if *actor >= 4 {
                    return Err("bad dahai actor".to_owned());
                }
                let t = parse_tile37(pai).ok_or("bad dahai pai")?;
                let legal = draw_legal_mask(st, *actor);
                let chosen = if (*tsumogiri && legal[ACTION_TSUMOGIRI])
                    || (st.last_draw == t as i8
                        && !legal[usize::from(t)]
                        && legal[ACTION_TSUMOGIRI])
                {
                    ACTION_TSUMOGIRI
                } else {
                    usize::from(t)
                };
                if !emit_decision_v72(
                    st,
                    &pon_pos,
                    &pon_has_red,
                    *actor as u8,
                    &legal,
                    chosen,
                    false,
                    &mut bufs,
                ) {
                    return Err("dahai not legal".to_owned());
                }
                let was_rd = st.riichi_declared[*actor];
                apply_dahai_after_emit_v72(
                    st,
                    &pon_pos,
                    &pon_has_red,
                    *actor,
                    t,
                    chosen == ACTION_TSUMOGIRI,
                    was_rd,
                    &events,
                    &mut idx,
                    &mut bufs,
                )?;
            }
            RawEvent::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                apply_chi_state(
                    state_opt.as_mut().ok_or("chi before start_kyoku")?,
                    *actor,
                    *target,
                    pai,
                    consumed,
                )?;
                idx += 1;
            }
            RawEvent::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                let st = state_opt.as_mut().ok_or("pon before start_kyoku")?;
                let slot = st.meld_len.get(*actor).copied().unwrap_or(4);
                apply_pon_state(st, *actor, *target, pai, consumed)?;
                if *actor < 4 && slot < 4 {
                    let m = st.melds[*actor][slot];
                    let hand_red = (0..3usize).any(|k| k as i8 != m.called_slot && m.red[k]);
                    pon_pos[*actor][slot] = m.call_pos as i16;
                    pon_has_red[*actor][slot] = u8::from(hand_red);
                }
                idx += 1;
            }
            RawEvent::Daiminkan {
                actor,
                target,
                pai,
                consumed,
            } => {
                apply_daiminkan_state(
                    state_opt.as_mut().ok_or("daiminkan before start_kyoku")?,
                    *actor,
                    *target,
                    pai,
                    consumed,
                )?;
                idx += 1;
            }
            RawEvent::Ankan { actor, consumed } => {
                let st = state_opt.as_mut().ok_or("ankan before start_kyoku")?;
                if *actor >= 4 || consumed.len() != 4 {
                    return Err("bad ankan".to_owned());
                }
                let face = tile37_face(parse_tile37(&consumed[0]).ok_or("bad ankan tile")?);
                let f_us = usize::from(face);
                if st.pon_count[*actor][f_us] > 0 && st.hand34[*actor][f_us] == 1 {
                    let kt = match red_tile37_for_face(face) {
                        Some(rt) if st.hand_with_red[*actor][usize::from(rt)] > 0 => rt,
                        _ => face,
                    };
                    apply_kakan_v72(
                        st,
                        &pon_pos,
                        &pon_has_red,
                        *actor,
                        kt,
                        &events,
                        idx,
                        &mut bufs,
                    )?;
                } else {
                    let legal = draw_legal_mask(st, *actor);
                    if !emit_decision_v72(
                        st,
                        &pon_pos,
                        &pon_has_red,
                        *actor as u8,
                        &legal,
                        TILE_WITH_RED + f_us,
                        false,
                        &mut bufs,
                    ) {
                        return Err("ankan not legal".to_owned());
                    }
                    apply_ankan_state(st, *actor, face, consumed)?;
                }
                idx += 1;
            }
            RawEvent::Kakan { actor, pai } => {
                let st = state_opt.as_mut().ok_or("kakan before start_kyoku")?;
                if *actor >= 4 {
                    return Err("bad kakan actor".to_owned());
                }
                apply_kakan_v72(
                    st,
                    &pon_pos,
                    &pon_has_red,
                    *actor,
                    parse_tile37(pai).ok_or("bad kakan pai")?,
                    &events,
                    idx,
                    &mut bufs,
                )?;
                idx += 1;
            }
            RawEvent::Dora { dora_marker } => {
                if let Some(st) = state_opt.as_mut() {
                    apply_dora_event(st, dora_marker);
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
                    if *actor == *target {
                        let legal = draw_legal_mask(st, *actor);
                        if !emit_decision_v72(
                            st,
                            &pon_pos,
                            &pon_has_red,
                            *actor as u8,
                            &legal,
                            ACTION_TSUMO,
                            false,
                            &mut bufs,
                        ) {
                            return Err("tsumo not legal".to_owned());
                        }
                    }
                    if let Some(kt) = kyoku.as_mut() {
                        if let Some(sc) = scores
                            && sc.len() == 4
                        {
                            kt.end_scores = Some([sc[0], sc[1], sc[2], sc[3]]);
                            st.kyotaku = 0;
                        } else if let Some(dl) = delta
                            && dl.len() == 4
                        {
                            let acc = kt.acc_deltas.get_or_insert([0; 4]);
                            for i in 0..4 {
                                acc[i] += dl[i];
                            }
                            st.kyotaku = 0;
                        } else {
                            let sc = kt.hora_scores.get_or_insert(st.scores);
                            apply_hora_fallback_score(
                                st,
                                *actor,
                                *target,
                                pai.as_deref(),
                                uradora_markers.as_deref(),
                                sc,
                            );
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
                            let _ = emit_decision_v72(
                                st,
                                &pon_pos,
                                &pon_has_red,
                                st.current_player,
                                &legal,
                                ACTION_KYUUSHU,
                                false,
                                &mut bufs,
                            );
                        }
                    }
                }
                if let Some(kt) = kyoku.as_mut() {
                    if let Some(sc) = scores
                        && sc.len() == 4
                    {
                        kt.end_scores = Some([sc[0], sc[1], sc[2], sc[3]]);
                    } else if let Some(dl) = delta
                        && dl.len() == 4
                    {
                        let acc = kt.acc_deltas.get_or_insert([0; 4]);
                        for i in 0..4 {
                            acc[i] += dl[i];
                        }
                    } else if let Some(st) = state_opt.as_ref() {
                        kt.hora_scores =
                            Some(compute_ryukyoku_fallback_scores(st, reason.as_deref()));
                    }
                }
                idx += 1;
            }
            RawEvent::EndKyoku => {
                if let Some(kt) = kyoku.as_mut() {
                    kt.finalize(&mut bufs, state_opt.as_ref().map(|s| s.scores));
                }
                idx += 1;
            }
            RawEvent::StartGame { .. } | RawEvent::EndGame | RawEvent::Other => {
                idx += 1;
            }
        }
    }

    if let Some(kt) = kyoku.as_mut() {
        kt.finalize(&mut bufs, state_opt.as_ref().map(|s| s.scores));
    }
    if bufs.decisions.is_empty() {
        return Err("game produced zero decisions".to_owned());
    }
    let init_w = game_init_wind
        .or_else(|| state_opt.as_ref().map(|s| s.init_wind))
        .unwrap_or([0, 1, 2, 3]);
    let leftover = state_opt
        .as_ref()
        .map_or(0, |s| i32::from(s.kyotaku) * 1000);
    let award = |mut sc: [i32; 4]| {
        if leftover > 0
            && let Some(top) = ranks_from_scores(sc, init_w).iter().position(|&r| r == 1)
        {
            sc[top] += leftover;
        }
        sc
    };
    let final_scores = if let Some(sc) = meta_final_scores {
        sc
    } else if let Some(kt) = kyoku.as_ref() {
        if let Some(sc) = kt.end_scores {
            sc
        } else if let Some(dl) = kt.acc_deltas {
            award(std::array::from_fn(|i| {
                kt.start_scores[i] + dl[i] - if kt.riichi_accepted[i] { 1000 } else { 0 }
            }))
        } else if let Some(sc) = kt.hora_scores {
            award(sc)
        } else if let Some(st) = state_opt.as_ref() {
            award(st.scores)
        } else {
            return Err("no final scores".to_owned());
        }
    } else {
        return Err("no kyoku".to_owned());
    };
    let ranks = ranks_from_scores(final_scores, init_w);
    let term_ranks4: [u8; 4] = std::array::from_fn(|s| ranks[s].saturating_sub(1).min(3));
    for dec in &mut bufs.decisions {
        dec.term_ranks4 = term_ranks4;
        dec.final_scores4 = final_scores;
    }

    Ok(EncodedGameV72 {
        decisions: bufs.decisions,
        kyoku_idx: bufs.kyoku_idx,
        scores: final_scores,
        ranks,
        names: player_names,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mahjax_wire::{ACTION_WIDTH, KIND_KAKAN, KIND_PON};
    use crate::replay_v71::replay_mjai_jsonl_v71;

    fn assert_tile_conservation(dec: &H3BcV72RawDecision) {
        let p = &dec.r#pub;
        assert_eq!(p.valid, 1);
        assert!(p.seat < 4);
        assert_eq!(
            p.hero_hand_with_red,
            dec.all_hands_with_red[usize::from(p.seat)]
        );
        let mut face_cnt = [0u32; TILE_FACES];
        let mut red_cnt = [0u32; 3];
        let mut total = 0u32;

        for seat in 0..4usize {
            for (t37, &cnt) in dec.all_hands_with_red[seat].iter().enumerate() {
                let c = u32::from(cnt);
                if c == 0 {
                    continue;
                }
                let f = usize::from(tile37_face(t37 as u8));
                face_cnt[f] += c;
                if t37 >= 34 {
                    red_cnt[t37 - 34] += c;
                }
                total += c;
            }
            for r in 0..usize::from(p.river_len[seat]) {
                if (p.river_flags[seat][r] & 4) != 0 {
                    continue;
                }
                let t37 = usize::from(p.river_tile37[seat][r]);
                let f = usize::from(tile37_face(t37 as u8));
                face_cnt[f] += 1;
                if t37 >= 34 {
                    red_cnt[t37 - 34] += 1;
                }
                total += 1;
            }
            for m in 0..usize::from(p.meld_len[seat]) {
                let cnt = match p.meld_kind[seat][m] {
                    4 | 5 => 3usize,
                    6..=8 => 4usize,
                    _ => 0usize,
                };
                for slot in 0..cnt {
                    let f = usize::from(p.meld_faces[seat][m][slot]);
                    face_cnt[f] += 1;
                    if p.meld_red[seat][m][slot] != 0 {
                        let ri = match f {
                            4 => 0,
                            13 => 1,
                            22 => 2,
                            _ => panic!("red flag on non-five face {f}"),
                        };
                        red_cnt[ri] += 1;
                    }
                    total += 1;
                }
            }
        }
        for &dt in p.dora.iter().take(usize::from(p.dora_len)) {
            assert!(
                dt >= 0 && (dt as usize) < TILE_WITH_RED,
                "dora indicator {dt} out of 0..37"
            );
            let t37 = dt as usize;
            face_cnt[usize::from(tile37_face(t37 as u8))] += 1;
            if t37 >= 34 {
                red_cnt[t37 - 34] += 1;
            }
            total += 1;
        }
        assert!(total <= 136, "tile conservation violated: total={total}");
        for (f, &c) in face_cnt.iter().enumerate() {
            assert!(c <= 4, "face {f} count {c} > 4");
        }
        for (ri, &c) in red_cnt.iter().enumerate() {
            assert!(c <= 1, "red5[{ri}] count {c} > 1");
        }
    }

    #[test]
    fn v72_replay_matches_v71_decisions_and_preserves_kakan_pon_history() {
        // Seat 1 Pons black 5m using hand red 5mr + black 5m, then later upgrades to Kakan 5m.
        // Also tests fused Riichi, Chankan flag, kyoku_delta_pts, and term_ranks4.
        let mjai = concat!(
            r#"{"type":"start_game","names":["Alice","Bob","Carol","Dave"]}"#,
            "\n",
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["2m","3m","4m","5m","6m","7m","2p","3p","4p","5s","6s","7s","E"],["5mr","5m","1p","2p","3p","7p","8p","9p","1s","2s","3s","7s","S"],["1m","1m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","N"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"9s"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"5m","tsumogiri":false}"#,
            "\n",
            r#"{"type":"pon","actor":1,"target":0,"pai":"5m","consumed":["5mr","5m"]}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}"#,
            "\n",
            r#"{"type":"tsumo","actor":2,"pai":"W"}"#,
            "\n",
            r#"{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":3,"pai":"C"}"#,
            "\n",
            r#"{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"E"}"#,
            "\n",
            r#"{"type":"reach","actor":0}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"9s","tsumogiri":false}"#,
            "\n",
            r#"{"type":"reach_accepted","actor":0}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"5m"}"#,
            "\n",
            r#"{"type":"kakan","actor":1,"pai":"5m","consumed":["5mr","5m","5m"]}"#,
            "\n",
            r#"{"type":"dora","dora_marker":"9s"}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"5s"}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"5s","tsumogiri":true}"#,
            "\n",
            r#"{"type":"hora","actor":0,"target":1,"pai":"5s","deltas":[8000,-8000,0,0]}"#,
            "\n",
            r#"{"type":"end_kyoku"}"#,
            "\n",
            r#"{"type":"end_game"}"#,
            "\n",
        );

        let g72 = replay_mjai_jsonl_v72(mjai.as_bytes()).expect("v72 replay ok");
        let g71 = replay_mjai_jsonl_v71(mjai.as_bytes(), None).expect("v71 replay ok");

        assert_eq!(g72.decisions.len(), g71.legal_u8.len());
        assert_eq!(g72.scores, g71.scores);
        assert_eq!(g72.ranks, g71.ranks);
        assert_eq!(g72.names, ["Alice", "Bob", "Carol", "Dave"]);

        let mut seen_pon = false;
        let mut seen_kakan = false;
        let mut orig_pon_pos = -1i16;
        let mut seen_fused_riichi = false;

        for (i, dec) in g72.decisions.iter().enumerate() {
            assert_tile_conservation(dec);
            assert_eq!(dec.r#pub.seat, g71.seats_u8[i]);
            assert_eq!(dec.forced, u8::from(g71.legal_u8[i] <= 1));
            assert_eq!(dec.critic_keep, 1);
            assert_eq!(dec.final_scores4, g72.scores);

            let mut sorted_r = dec.term_ranks4;
            sorted_r.sort_unstable();
            assert_eq!(sorted_r, [0, 1, 2, 3]);
            for s in 0..4usize {
                assert_eq!(dec.term_ranks4[s], g72.ranks[s] - 1);
            }

            let off = g71.offsets_u32[i] as usize;
            let cidx = usize::from(g71.chosen_u8[i]);
            let v71_aid = g71.actions_i8[(off + cidx) * ACTION_WIDTH] as u8;
            assert_eq!(dec.chosen_action_id, v71_aid);
            assert!(usize::from(dec.chosen_action_id) < ACTION_COUNT_V71);
            assert_ne!(dec.chosen_action_id, ACTION_RIICHI as u8);
            if dec.chosen_action_id >= ACTION_RIICHI_DISCARD_FIRST as u8 {
                seen_fused_riichi = true;
            }

            if dec.r#pub.meld_len[1] == 1 {
                if dec.r#pub.meld_kind[1][0] == KIND_PON as u8 {
                    seen_pon = true;
                    orig_pon_pos = dec.pon_pos[1][0];
                    assert_eq!(orig_pon_pos, dec.r#pub.meld_call_pos[1][0] as i16);
                    assert!(orig_pon_pos > 0);
                    assert_eq!(dec.pon_has_red[1][0], 1);
                } else if dec.r#pub.meld_kind[1][0] == KIND_KAKAN as u8 {
                    seen_kakan = true;
                    assert_eq!(dec.pon_pos[1][0], orig_pon_pos);
                    assert!(
                        (dec.r#pub.meld_call_pos[1][0] as i16) > dec.pon_pos[1][0],
                        "kakan call_pos must be strictly later than original pon_pos"
                    );
                    assert_eq!(dec.pon_has_red[1][0], 1);
                }
            }
            for p in 0..4usize {
                for m in usize::from(dec.r#pub.meld_len[p])..4usize {
                    assert_eq!(dec.pon_pos[p][m], -1);
                    assert_eq!(dec.pon_has_red[p][m], 0);
                }
            }
        }
        assert!(seen_pon, "must observe Pon before Kakan");
        assert!(seen_kakan, "must observe Kakan upgrade");
        assert!(seen_fused_riichi, "must observe fused Riichi action");

        // Seat 0 won +8000 - 1000 riichi = +7000; Seat 1 dealt in -8000.
        assert_eq!(g72.decisions[0].kyoku_delta_pts, 7000);
        assert_eq!(g72.decisions[1].kyoku_delta_pts, -8000);
    }

    #[test]
    fn v72_black_pon_then_red_kakan_keeps_pon_has_red_zero() {
        // Seat 1 calls Pon on black 5m with two black 5m, then draws red 5mr and upgrades Kakan.
        // `pon_has_red[1][0]` must remain 0 even though `pub.meld_red[1][0][1]` becomes 1.
        let mjai = concat!(
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["2m","3m","4m","5m","6m","7m","2p","3p","4p","5s","6s","7s","E"],["5m","5m","1p","2p","3p","7p","8p","9p","1s","2s","3s","7s","S"],["1m","1m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","N"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"9s"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"5m","tsumogiri":false}"#,
            "\n",
            r#"{"type":"pon","actor":1,"target":0,"pai":"5m","consumed":["5m","5m"]}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}"#,
            "\n",
            r#"{"type":"tsumo","actor":2,"pai":"W"}"#,
            "\n",
            r#"{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":3,"pai":"C"}"#,
            "\n",
            r#"{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"9p"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"9p","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"5mr"}"#,
            "\n",
            r#"{"type":"kakan","actor":1,"pai":"5mr","consumed":["5m","5m","5m"]}"#,
            "\n",
            r#"{"type":"dora","dora_marker":"9s"}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"5s"}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"5s","tsumogiri":true}"#,
            "\n",
            r#"{"type":"ryukyoku","reason":"fanpai"}"#,
            "\n",
            r#"{"type":"end_kyoku"}"#,
            "\n",
            r#"{"type":"end_game"}"#,
            "\n",
        );
        let g = replay_mjai_jsonl_v72(mjai.as_bytes()).expect("replay ok");
        let last = g.decisions.last().expect("non-empty decisions");
        assert_eq!(last.r#pub.meld_kind[1][0], KIND_KAKAN as u8);
        assert_eq!(last.r#pub.meld_red[1][0][1], 1);
        assert_eq!(last.pon_has_red[1][0], 0);
        assert!(last.pon_pos[1][0] > 0);
        assert!((last.r#pub.meld_call_pos[1][0] as i16) > last.pon_pos[1][0]);
    }

    #[test]
    fn v72_chankan_ron_sets_is_chankan_and_preserves_pon_pos() {
        let mjai = concat!(
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"E","tehais":[["1m","2m","3m","4m","5m","6m","1s","2s","3s","7s","7s","5p","6p"],["7p","7p","P","P","P","1p","2p","3p","7m","8m","9m","F","W"],["1m","2m","3m","7m","8m","9m","1p","2p","3p","8p","8p","9p","7p"],["4m","5m","6m","7m","8m","9m","4s","5s","6s","8s","8s","9s","S"]]}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"9p"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"9p","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"W"}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"W","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":2,"pai":"N"}"#,
            "\n",
            r#"{"type":"dahai","actor":2,"pai":"7p","tsumogiri":false}"#,
            "\n",
            r#"{"type":"pon","actor":1,"target":2,"pai":"7p","consumed":["7p","7p"]}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"F","tsumogiri":false}"#,
            "\n",
            r#"{"type":"tsumo","actor":2,"pai":"N"}"#,
            "\n",
            r#"{"type":"dahai","actor":2,"pai":"N","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":3,"pai":"N"}"#,
            "\n",
            r#"{"type":"dahai","actor":3,"pai":"N","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"P"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"P","tsumogiri":true}"#,
            "\n",
            r#"{"type":"kan","actor":1,"target":0,"pai":"P","consumed":["P","P","P"]}"#,
            "\n",
            r#"{"type":"dora","dora_marker":"8s"}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"7p"}"#,
            "\n",
            r#"{"type":"kakan","actor":1,"pai":"7p","consumed":["7p","7p","7p"]}"#,
            "\n",
            r#"{"type":"hora","actor":0,"target":1,"pai":"7p","deltas":[2000,-2000,0,0]}"#,
            "\n",
            r#"{"type":"end_kyoku"}"#,
            "\n",
            r#"{"type":"end_game"}"#,
            "\n",
        );
        let g = replay_mjai_jsonl_v72(mjai.as_bytes()).expect("chankan v72 replay ok");
        let chankan_dec = g.decisions.last().expect("non-empty chankan decisions");
        assert_tile_conservation(chankan_dec);
        assert_eq!(chankan_dec.r#pub.seat, 0);
        assert_eq!(chankan_dec.r#pub.is_chankan, 1);
        assert_eq!(chankan_dec.r#pub.kan_declared, 1);
        assert_eq!(
            chankan_dec.r#pub.dora_len, 1,
            "D1 must stay hidden during Chankan"
        );
        assert_eq!(chankan_dec.chosen_action_id, ACTION_RON as u8);
        assert_eq!(chankan_dec.r#pub.meld_kind[1][0], KIND_KAKAN as u8);
        assert!(chankan_dec.pon_pos[1][0] > 0);
        assert!((chankan_dec.r#pub.meld_call_pos[1][0] as i16) > chankan_dec.pon_pos[1][0]);
        assert_eq!(
            chankan_dec.pon_pos[1][1], -1,
            "Daiminkan slot must have pon_pos == -1"
        );
        assert_eq!(chankan_dec.kyoku_delta_pts, 2000);
    }

    #[test]
    fn v72_real_houou_matches_v71_decisions_and_conserves_tiles() {
        let houou =
            std::path::Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
        if !houou.is_dir() {
            return;
        }
        let mut tested = 0usize;
        let mut total_decs = 0usize;
        let mut total_pons = 0usize;
        let mut total_kakans = 0usize;
        for ent in std::fs::read_dir(houou).unwrap().flatten() {
            let p = ent.path();
            if !p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")) {
                continue;
            }
            let raw = crate::decompress::read_mjai_file(&p).unwrap();
            let Ok(g71) = replay_mjai_jsonl_v71(&raw, None) else {
                continue;
            };
            let g72 = replay_mjai_jsonl_v72(&raw).expect("v72 must replay every valid v71 game");
            assert_eq!(g72.decisions.len(), g71.legal_u8.len());
            assert_eq!(g72.scores, g71.scores);
            assert_eq!(g72.ranks, g71.ranks);
            for (i, dec) in g72.decisions.iter().enumerate() {
                assert_tile_conservation(dec);
                assert_eq!(dec.r#pub.seat, g71.seats_u8[i]);
                assert_eq!(dec.forced, u8::from(g71.legal_u8[i] <= 1));
                let off = g71.offsets_u32[i] as usize;
                let cidx = usize::from(g71.chosen_u8[i]);
                let v71_aid = g71.actions_i8[(off + cidx) * ACTION_WIDTH] as u8;
                assert_eq!(dec.chosen_action_id, v71_aid);
                for seat in 0..4usize {
                    let ml = usize::from(dec.r#pub.meld_len[seat]);
                    for m in 0..4usize {
                        if m < ml && dec.r#pub.meld_kind[seat][m] == KIND_PON as u8 {
                            total_pons += 1;
                            assert_eq!(
                                dec.pon_pos[seat][m],
                                dec.r#pub.meld_call_pos[seat][m] as i16
                            );
                            assert!(dec.pon_pos[seat][m] > 0);
                            assert!(dec.pon_has_red[seat][m] <= 1);
                        } else if m < ml && dec.r#pub.meld_kind[seat][m] == KIND_KAKAN as u8 {
                            total_kakans += 1;
                            assert!(dec.pon_pos[seat][m] > 0);
                            assert!(
                                (dec.r#pub.meld_call_pos[seat][m] as i16) > dec.pon_pos[seat][m]
                            );
                            assert!(dec.pon_has_red[seat][m] <= 1);
                        } else {
                            assert_eq!(dec.pon_pos[seat][m], -1);
                            assert_eq!(dec.pon_has_red[seat][m], 0);
                        }
                    }
                }
            }
            total_decs += g72.decisions.len();
            tested += 1;
            if tested >= 5 {
                break;
            }
        }
        assert!(tested >= 1, "expected >= 1 real Houou game tested");
        assert!(
            total_decs > 500,
            "expected > 500 decisions, got {total_decs}"
        );
        assert!(
            total_pons >= 1,
            "expected >= 1 real Pon in Houou games (kakans={total_kakans})"
        );
    }
}
