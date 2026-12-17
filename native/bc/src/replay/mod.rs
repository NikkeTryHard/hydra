//! Fast MJAI replay into MahJax-wire BC decisions using `riichienv-core` hand evaluation.

mod events;
mod rules;
#[cfg(test)]
mod tests;
mod transitions;

pub(crate) use events::{EncodedGame, RawEvent, parse_tile37};
#[cfg(test)]
pub(crate) use rules::hand34_waits_mask;
pub(crate) use rules::{
    claims_open_to_rs, draw_legal_mask, eval_win, hand34_is_agari_with, next_meld_player_rs,
    ranks_from_scores, remove_tile_flex_five, response_legal_mask, update_discard_furiten,
};
pub(crate) use transitions::{
    apply_ankan_state, apply_chi_state, apply_dahai_pre_response_state, apply_daiminkan_state,
    apply_dora_event, apply_hora_fallback_score, apply_kakan_pre_chankan_state, apply_pon_state,
    build_response_masks, build_start_kyoku_state, compute_ryukyoku_fallback_scores,
    peek_claim_actions,
};

use crate::mahjax_wire::{
    ACTION_COUNT, ACTION_KYUUSHU, ACTION_PASS, ACTION_RIICHI, ACTION_RON, ACTION_TSUMO,
    ACTION_TSUMOGIRI, ACTION_WIDTH, TILE_WITH_RED, TOKEN_ELEMS, WireState, red_tile37_for_face,
    tile37_face,
};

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
    let pre_kakan_pending = st.pending_dora_len;
    apply_kakan_pre_chankan_state(st, actor, t)?;

    // Check chankan ron responders BEFORE mutating n_kan, is_after_kan, or ippatsu
    // (matches mahcu/include/mahcu/rules.hpp:635-750 + draw_rinshan:298-302).
    let mut chankan_ron = [false; 4];
    let mut h = idx + 1;
    while let Some(RawEvent::Hora {
        actor: h_act,
        target: h_tgt,
        ..
    }) = events.get(h)
    {
        if *h_act < 4 && *h_act != *h_tgt {
            chankan_ron[*h_act] = true;
        }
        h += 1;
    }
    let mut any_chankan_ron = false;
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
        meta_final_scores = Some(std::array::from_fn(|i| ps[i].final_score.unwrap_or(0)));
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
                let (st, sc) = build_start_kyoku_state(
                    bakaze,
                    *kyoku,
                    *honba,
                    *kyoutaku,
                    *oya,
                    scores,
                    dora_marker,
                    tehais,
                    &mut game_init_wind,
                )?;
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
                // Own turn resets temporary furiten (non-riichi)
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
                last_round_riichi_accepted[*actor] = true;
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
                if !emit_decision(st, *actor as u8, &legal, chosen, &mut bufs) {
                    return Err("dahai not legal".to_owned());
                }

                let was_riichi_decl = st.riichi_declared[*actor];
                let had_after_kan = apply_dahai_pre_response_state(
                    st,
                    *actor,
                    t,
                    chosen == ACTION_TSUMOGIRI,
                    was_riichi_decl,
                    &events,
                    &mut idx,
                )?;
                // Peek ahead past ReachAccepted / Dora to resolve response claims + implicit passes.
                let mut claim_action_by_seat = peek_claim_actions(&events, idx + 1, t);
                // Match MahCu / MahJax response masks and priority step by step:
                // 1) build per-seat response masks + mark yaku-nashi furiten_by_pass;
                // 2) zero non-Ron calls on suufon renda / suukaikan discards;
                // 3) step claims via next_meld_player / claims_open_to (Ron split from Pon/Chi).
                let mut masks = build_response_masks(st, *actor, t, had_after_kan);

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
                } else {
                    let legal = draw_legal_mask(st, *actor);
                    let chosen = TILE_WITH_RED + f_us;
                    if !emit_decision(st, *actor as u8, &legal, chosen, &mut bufs) {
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
                let t = parse_tile37(pai).ok_or("bad kakan pai")?;
                apply_kakan(st, *actor, t, &events, idx, &mut bufs)?;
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
                        let sc = last_round_hora_scores.get_or_insert(st.scores);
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
                            let _ = emit_decision(
                                st,
                                st.current_player,
                                &legal,
                                ACTION_KYUUSHU,
                                &mut bufs,
                            );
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
                    last_round_hora_scores =
                        Some(compute_ryukyoku_fallback_scores(st, reason.as_deref()));
                }
                idx += 1;
            }
            RawEvent::StartGame { .. }
            | RawEvent::EndKyoku
            | RawEvent::EndGame
            | RawEvent::Other => {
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
    let leftover_kyotaku = state_opt
        .as_ref()
        .map_or(0, |s| i32::from(s.kyotaku) * 1000);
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
            let riichi_sub = if last_round_riichi_accepted[i] {
                1000
            } else {
                0
            };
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

#[cfg(test)]
mod consecutive_kan_tests {
    use super::*;

    #[test]
    fn early_dora_consecutive_daiminkan_to_kakan_flushes_d1_after_chankan() {
        // Early-dora MJAI feed: Kan #1 (daiminkan on 4p) emits dora D1=8s BEFORE rinshan draw,
        // then seat 1 immediately declares Kakan #2 (P) emitting early dora D2=6p.
        // D1=8s (face 25) MUST be flushed into indicator slot 1 once Kakan #2's Chankan window
        // passes, while D2=6p (face 14) stays deferred in slot 2 until the post-Kakan dahai.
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
        let game = replay_mjai_jsonl(mjai.as_bytes()).expect("early-dora chained kan replay ok");
        let last_dec = game.legal.len() - 1;
        let last_tok = &game.tokens_bf16[last_dec * TOKEN_ELEMS..(last_dec + 1) * TOKEN_ELEMS];
        assert_eq!(
            last_tok[25 * 48 + 7],
            16256,
            "D1=8s from Daiminkan #1 must flush on Kakan #2 post-Chankan commit"
        );
        assert_eq!(
            last_tok[14 * 48 + 8],
            0,
            "D2=6p from Kakan #2 must stay deferred until post-Kakan dahai"
        );
    }

    #[test]
    fn early_dora_consecutive_kan_keeps_d1_hidden_during_chankan_ron() {
        // Seat 0 holds 123m 456m 123s 77s 56p (waiting on 4p/7p). Seat 1 Pons 7p from Seat 2,
        // Daiminkans P from Seat 0 (early dora D1=8s), draws 4th 7p on rinshan, and declares
        // Kakan #2 on 7p. During Seat 0's Chankan Ron window, D1=8s must stay hidden.
        let mjai = concat!(
            "{\"type\":\"start_kyoku\",\"bakaze\":\"E\",\"kyoku\":1,\"honba\":0,\"kyoutaku\":0,\"oya\":0,\"scores\":[25000,25000,25000,25000],\"dora_marker\":\"E\",\"tehais\":[[\"1m\",\"2m\",\"3m\",\"4m\",\"5m\",\"6m\",\"1s\",\"2s\",\"3s\",\"7s\",\"7s\",\"5p\",\"6p\"],[\"7p\",\"7p\",\"P\",\"P\",\"P\",\"1p\",\"2p\",\"3p\",\"7m\",\"8m\",\"9m\",\"F\",\"W\"],[\"1m\",\"2m\",\"3m\",\"7m\",\"8m\",\"9m\",\"1p\",\"2p\",\"3p\",\"8p\",\"8p\",\"9p\",\"7p\"],[\"4m\",\"5m\",\"6m\",\"7m\",\"8m\",\"9m\",\"4s\",\"5s\",\"6s\",\"8s\",\"8s\",\"9s\",\"S\"]]}\n",
            "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"9p\"}\n",
            "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"9p\",\"tsumogiri\":true}\n",
            "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"W\"}\n",
            "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"W\",\"tsumogiri\":true}\n",
            "{\"type\":\"tsumo\",\"actor\":2,\"pai\":\"N\"}\n",
            "{\"type\":\"dahai\",\"actor\":2,\"pai\":\"7p\",\"tsumogiri\":false}\n",
            "{\"type\":\"pon\",\"actor\":1,\"target\":2,\"pai\":\"7p\",\"consumed\":[\"7p\",\"7p\"]}\n",
            "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"F\",\"tsumogiri\":false}\n",
            "{\"type\":\"tsumo\",\"actor\":2,\"pai\":\"N\"}\n",
            "{\"type\":\"dahai\",\"actor\":2,\"pai\":\"N\",\"tsumogiri\":true}\n",
            "{\"type\":\"tsumo\",\"actor\":3,\"pai\":\"N\"}\n",
            "{\"type\":\"dahai\",\"actor\":3,\"pai\":\"N\",\"tsumogiri\":true}\n",
            "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"P\"}\n",
            "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"P\",\"tsumogiri\":true}\n",
            "{\"type\":\"kan\",\"actor\":1,\"target\":0,\"pai\":\"P\",\"consumed\":[\"P\",\"P\",\"P\"]}\n",
            "{\"type\":\"dora\",\"dora_marker\":\"8s\"}\n",
            "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"7p\"}\n",
            "{\"type\":\"kakan\",\"actor\":1,\"pai\":\"7p\",\"consumed\":[\"7p\",\"7p\",\"7p\"]}\n",
            "{\"type\":\"hora\",\"actor\":0,\"target\":1,\"pai\":\"7p\",\"deltas\":[2000,-2000,0,0]}\n",
            "{\"type\":\"end_kyoku\"}\n",
            "{\"type\":\"end_game\"}\n"
        );
        let game = replay_mjai_jsonl(mjai.as_bytes()).expect("chankan chained kan replay ok");
        let chankan_dec = game.legal.len() - 1;
        assert_eq!(game.seats[chankan_dec], 0);
        let tok = &game.tokens_bf16[chankan_dec * TOKEN_ELEMS..(chankan_dec + 1) * TOKEN_ELEMS];
        assert_eq!(
            tok[25 * 48 + 7],
            0,
            "D1=8s must stay hidden during Kakan #2 Chankan Ron window"
        );
    }
}
