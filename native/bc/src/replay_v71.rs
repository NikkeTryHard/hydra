//! Single-step fused-Riichi MJAI replay emitting Hydra3 v7.1 `[39, 64]` BF16 tokens,
//! `[K, 16]` `i8` action descriptors (`0..124`), and exact B1/B2a/B2b/B3 belief targets.

use std::path::Path;

use serde::Deserialize;

use super::grp_eb::KyokuStartState;
use super::mahjax_wire::{
    ACTION_COUNT, ACTION_KYUUSHU, ACTION_PASS, ACTION_RIICHI, ACTION_RON, ACTION_TSUMO,
    ACTION_TSUMOGIRI, ACTION_WIDTH, TILE_FACES, TILE_WITH_RED, WireState, red_tile37_for_face,
    tile37_face,
};
use super::mahjax_wire_v71::{
    ACTION_RIICHI_DISCARD_FIRST, ACTION_RIICHI_TSUMOGIRI, KyokuOutcomeV71, RuleFlagsV71,
    TOKEN_ELEMS_V71, compute_b1_b2_targets, encode_actions_v71, encode_b3_target_v71,
    encode_tokens_v71, expand_legal_v71, prepare_v71,
};
use super::replay::{
    RawEvent, apply_ankan_state, apply_chi_state, apply_dahai_pre_response_state,
    apply_daiminkan_state, apply_dora_event, apply_hora_fallback_score,
    apply_kakan_pre_chankan_state, apply_pon_state, build_response_masks, build_start_kyoku_state,
    claims_open_to_rs, compute_ryukyoku_fallback_scores, draw_legal_mask, next_meld_player_rs,
    parse_tile37, peek_claim_actions, ranks_from_scores, response_legal_mask,
};
use super::shanten_v71::{ShantenTable, shanten_table};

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

pub(crate) struct EncodedGameV71 {
    pub tokens_bf16: Vec<u16>,
    pub actions_i8: Vec<i8>,
    pub offsets_u32: Vec<u32>,
    pub legal_u8: Vec<u8>,
    pub chosen_u8: Vec<u8>,
    pub seats_u8: Vec<u8>,
    pub targets_f32: Vec<f32>,
    pub b1_owner_u8: Vec<u8>,
    pub b2a_tenpai_u8: Vec<u8>,
    pub b2b_waits_u64: Vec<u64>,
    pub b3_delta_f32: Vec<f32>,
    pub b3_outcome_u8: Vec<u8>,
    pub scores: [i32; 4],
    pub ranks: [u8; 4],
    pub names: [String; 4],
    pub kyokus: Vec<KyokuStartState>,
    pub kyoku_idx: Vec<u16>,
}

struct ReplayV71Buffers {
    tokens_bf16: Vec<u16>,
    actions_i8: Vec<i8>,
    offsets_u32: Vec<u32>,
    legal_u8: Vec<u8>,
    chosen_u8: Vec<u8>,
    seats_u8: Vec<u8>,
    kyoku_idx: Vec<u16>,
    current_kyoku_idx: u16,
    b1_owner_u8: Vec<u8>,
    b2a_tenpai_u8: Vec<u8>,
    b2b_waits_u64: Vec<u64>,
    b3_delta_f32: Vec<f32>,
    b3_outcome_u8: Vec<u8>,
}

impl ReplayV71Buffers {
    fn new() -> Self {
        Self {
            tokens_bf16: Vec::with_capacity(512 * TOKEN_ELEMS_V71),
            actions_i8: Vec::with_capacity(5000 * ACTION_WIDTH),
            offsets_u32: Vec::with_capacity(512),
            legal_u8: Vec::with_capacity(512),
            chosen_u8: Vec::with_capacity(512),
            seats_u8: Vec::with_capacity(512),
            kyoku_idx: Vec::with_capacity(512),
            current_kyoku_idx: 0,
            b1_owner_u8: Vec::with_capacity(512 * TILE_FACES),
            b2a_tenpai_u8: Vec::with_capacity(512 * 3),
            b2b_waits_u64: Vec::with_capacity(512 * 3),
            b3_delta_f32: Vec::with_capacity(512),
            b3_outcome_u8: Vec::with_capacity(512),
        }
    }
}

struct KyokuTracker {
    dec_start: usize,
    start_scores: [i32; 4],
    riichi_accepted: [bool; 4],
    winners: [bool; 4],
    losers: [bool; 4],
    any_won: bool,
    end_scores: Option<[i32; 4]>,
    acc_deltas: Option<[i32; 4]>,
    hora_scores: Option<[i32; 4]>,
    finalized: bool,
}

impl KyokuTracker {
    fn new(dec_start: usize, start_scores: [i32; 4]) -> Self {
        Self {
            dec_start,
            start_scores,
            riichi_accepted: [false; 4],
            winners: [false; 4],
            losers: [false; 4],
            any_won: false,
            end_scores: None,
            acc_deltas: None,
            hora_scores: None,
            finalized: false,
        }
    }

    fn finalize(&mut self, bufs: &mut ReplayV71Buffers, fallback_scores: Option<[i32; 4]>) {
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
        for i in self.dec_start..bufs.seats_u8.len() {
            let s = usize::from(bufs.seats_u8[i]);
            let outcome = if self.winners[s] {
                KyokuOutcomeV71::ActorWin
            } else if self.losers[s] {
                KyokuOutcomeV71::ActorDealIn
            } else if self.any_won {
                KyokuOutcomeV71::OtherWin
            } else {
                KyokuOutcomeV71::Draw
            };
            let (d_norm, o_u8) = encode_b3_target_v71(deltas[s], outcome);
            bufs.b3_delta_f32[i] = d_norm;
            bufs.b3_outcome_u8[i] = o_u8;
        }
    }
}

fn emit_decision_v71(
    table: &ShantenTable,
    state: &WireState,
    actor: u8,
    legacy_legal: &[bool; ACTION_COUNT],
    chosen_v71: usize,
    rules: RuleFlagsV71,
    bufs: &mut ReplayV71Buffers,
) -> bool {
    let prep = prepare_v71(table, state, actor, legacy_legal);
    let legal_v71 = expand_legal_v71(state, legacy_legal, &prep.sh);
    let row_off = (bufs.actions_i8.len() / ACTION_WIDTH) as u32;
    let act_start = bufs.actions_i8.len();
    let Some((lcnt, cidx)) =
        encode_actions_v71(state, actor, &legal_v71, chosen_v71, &mut bufs.actions_i8)
    else {
        bufs.actions_i8.truncate(act_start);
        return false;
    };
    let tok_start = bufs.tokens_bf16.len();
    bufs.tokens_bf16.resize(tok_start + TOKEN_ELEMS_V71, 0);
    encode_tokens_v71(
        state,
        actor,
        &legal_v71,
        &prep,
        rules,
        &mut bufs.tokens_bf16[tok_start..],
    );
    let (b1, b2a, b2b) = compute_b1_b2_targets(table, state, actor, &prep.tiles_seen);
    bufs.offsets_u32.push(row_off);
    bufs.legal_u8.push(lcnt as u8);
    bufs.chosen_u8.push(cidx as u8);
    bufs.seats_u8.push(actor);
    bufs.kyoku_idx.push(bufs.current_kyoku_idx);
    bufs.b1_owner_u8.extend_from_slice(&b1);
    bufs.b2a_tenpai_u8.extend_from_slice(&b2a);
    bufs.b2b_waits_u64.extend_from_slice(&b2b);
    bufs.b3_delta_f32.push(0.0);
    bufs.b3_outcome_u8.push(KyokuOutcomeV71::Draw as u8);
    true
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal v7.1 kakan + chankan transition"
)]
fn apply_kakan_v71(
    table: &ShantenTable,
    rules: RuleFlagsV71,
    st: &mut WireState,
    actor: usize,
    t: u8,
    events: &[RawEvent],
    idx: usize,
    bufs: &mut ReplayV71Buffers,
) -> Result<(), String> {
    let face = tile37_face(t);
    let legal = draw_legal_mask(st, actor);
    if !emit_decision_v71(
        table,
        st,
        actor as u8,
        &legal,
        TILE_WITH_RED + usize::from(face),
        rules,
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
        if !emit_decision_v71(table, st, s as u8, &rmask, chosen_resp, rules, bufs) {
            return Err("chankan response not legal".to_owned());
        }
        if chosen_resp == ACTION_PASS && rmask[ACTION_RON] {
            st.furiten_by_pass[s] = true;
        }
    }
    // Bug 1 fix: mutate n_kan / is_after_kan / ippatsu and flush pre-Kakan pending dora
    // ONLY after Chankan resolves with no Ron (matches mjai_serve.rs).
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
fn apply_dahai_after_emit_v71(
    table: &ShantenTable,
    rules: RuleFlagsV71,
    st: &mut WireState,
    actor: usize,
    t: u8,
    actual_tsumogiri: bool,
    was_riichi_decl: bool,
    events: &[RawEvent],
    idx: &mut usize,
    bufs: &mut ReplayV71Buffers,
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
        if !emit_decision_v71(table, st, s as u8, &open_mask, chosen_resp, rules, bufs) {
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

/// Replays one MJAI JSONL payload into v7.1 `[39, 64]` tokens, fused-Riichi descriptors, and B1/B2/B3 targets.
pub(crate) fn replay_mjai_jsonl_v71(
    data: &[u8],
    assets_dir: Option<&Path>,
) -> Result<EncodedGameV71, String> {
    let table = shanten_table(assets_dir)?;
    let rules = RuleFlagsV71::tenhou_hanchan();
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

    let mut bufs = ReplayV71Buffers::new();
    let mut kyokus: Vec<KyokuStartState> = Vec::with_capacity(16);
    let mut state_opt: Option<WireState> = None;
    let mut game_init_wind: Option<[u8; 4]> = None;
    let mut pending_double_riichi = [false; 4];
    let mut kyoku: Option<KyokuTracker> = None;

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
                let k_idx = kyokus.len() as u16;
                kyokus.push(KyokuStartState {
                    grand_kyoku: st.round_index,
                    honba: *honba,
                    kyotaku: *kyoutaku,
                    scores: sc,
                });
                bufs.current_kyoku_idx = k_idx;
                pending_double_riichi = [false; 4];
                kyoku = Some(KyokuTracker::new(bufs.seats_u8.len(), sc));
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
                let chosen_v71 = if (*tsumogiri && legacy_legal[ACTION_TSUMOGIRI])
                    || (st.last_draw == t as i8
                        && !legacy_legal[usize::from(t)]
                        && legacy_legal[ACTION_TSUMOGIRI])
                {
                    ACTION_RIICHI_TSUMOGIRI
                } else {
                    ACTION_RIICHI_DISCARD_FIRST + usize::from(t)
                };
                if !emit_decision_v71(
                    table,
                    st,
                    *actor as u8,
                    &legacy_legal,
                    chosen_v71,
                    rules,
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
                apply_dahai_after_emit_v71(
                    table,
                    rules,
                    st,
                    *actor,
                    t,
                    chosen_v71 == ACTION_RIICHI_TSUMOGIRI,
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
                if !emit_decision_v71(table, st, *actor as u8, &legal, chosen, rules, &mut bufs) {
                    return Err("dahai not legal".to_owned());
                }
                let was_rd = st.riichi_declared[*actor];
                apply_dahai_after_emit_v71(
                    table,
                    rules,
                    st,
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
                apply_pon_state(
                    state_opt.as_mut().ok_or("pon before start_kyoku")?,
                    *actor,
                    *target,
                    pai,
                    consumed,
                )?;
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
                    apply_kakan_v71(table, rules, st, *actor, kt, &events, idx, &mut bufs)?;
                } else {
                    let legal = draw_legal_mask(st, *actor);
                    if !emit_decision_v71(
                        table,
                        st,
                        *actor as u8,
                        &legal,
                        TILE_WITH_RED + f_us,
                        rules,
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
                apply_kakan_v71(
                    table,
                    rules,
                    st,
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
                        if !emit_decision_v71(
                            table,
                            st,
                            *actor as u8,
                            &legal,
                            ACTION_TSUMO,
                            rules,
                            &mut bufs,
                        ) {
                            return Err("tsumo not legal".to_owned());
                        }
                    }
                    if let Some(kt) = kyoku.as_mut() {
                        kt.any_won = true;
                        kt.winners[*actor] = true;
                        if *actor != *target {
                            kt.losers[*target] = true;
                        }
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
                            let _ = emit_decision_v71(
                                table,
                                st,
                                st.current_player,
                                &legal,
                                ACTION_KYUUSHU,
                                rules,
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
    if bufs.legal_u8.is_empty() {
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
    let targets_f32 = bufs
        .seats_u8
        .iter()
        .map(|&s| 2.5 - f32::from(ranks[usize::from(s)]))
        .collect();
    Ok(EncodedGameV71 {
        tokens_bf16: bufs.tokens_bf16,
        actions_i8: bufs.actions_i8,
        offsets_u32: bufs.offsets_u32,
        legal_u8: bufs.legal_u8,
        chosen_u8: bufs.chosen_u8,
        seats_u8: bufs.seats_u8,
        targets_f32,
        b1_owner_u8: bufs.b1_owner_u8,
        b2a_tenpai_u8: bufs.b2a_tenpai_u8,
        b2b_waits_u64: bufs.b2b_waits_u64,
        b3_delta_f32: bufs.b3_delta_f32,
        b3_outcome_u8: bufs.b3_outcome_u8,
        scores: final_scores,
        ranks,
        names: player_names,
        kyokus,
        kyoku_idx: bufs.kyoku_idx,
    })
}

#[cfg(test)]
mod consecutive_kan_v71_tests {
    use super::*;

    fn bf16_to_f32(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    #[test]
    fn early_dora_consecutive_daiminkan_to_kakan_flushes_d1_in_v71() {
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
            "{\"type\":\"dora\",\"dora_marker\":\"8s\"}\n",
            "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"5s\"}\n",
            "{\"type\":\"kakan\",\"actor\":1,\"pai\":\"P\",\"consumed\":[\"P\",\"P\",\"P\"]}\n",
            "{\"type\":\"dora\",\"dora_marker\":\"6p\"}\n",
            "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"5m\"}\n",
            "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"5m\",\"tsumogiri\":true}\n",
            "{\"type\":\"ryukyoku\",\"reason\":\"fanpai\"}\n",
            "{\"type\":\"end_kyoku\"}\n",
            "{\"type\":\"end_game\"}\n"
        );
        let game = replay_mjai_jsonl_v71(mjai.as_bytes(), None)
            .expect("v71 early-dora chained kan replay ok");
        let last_dec = game.legal_u8.len() - 1;
        let last_tok =
            &game.tokens_bf16[last_dec * TOKEN_ELEMS_V71..(last_dec + 1) * TOKEN_ELEMS_V71];
        // Global row 38 col 26 encodes dora_cnt / 5.0: D0 + flushed D1 = 2/5 (D2 still deferred).
        let dora_frac = bf16_to_f32(last_tok[38 * 64 + 26]);
        assert!(
            (dora_frac - 0.4).abs() < 0.01,
            "v71 dora_cnt/5 expected ~0.4 (2 indicators), got {dora_frac}"
        );
    }
}
