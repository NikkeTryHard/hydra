use super::EncodedGameV72;
use super::emit::{apply_dahai_after_emit_v72, apply_kakan_v72, emit_decision_v72};
use super::state::{KyokuTrackerV72, ReplayV72Buffers, StartGameNames};

use crate::mahjax_wire::{
    ACTION_KYUUSHU, ACTION_RIICHI, ACTION_TSUMO, ACTION_TSUMOGIRI, TILE_WITH_RED, WireState,
    red_tile37_for_face, tile37_face,
};
use crate::mahjax_wire_v71::{ACTION_RIICHI_DISCARD_FIRST, ACTION_RIICHI_TSUMOGIRI};
use crate::replay::{
    RawEvent, apply_ankan_state, apply_chi_state, apply_daiminkan_state, apply_dora_event,
    apply_hora_fallback_score, apply_pon_state, build_start_kyoku_state,
    compute_ryukyoku_fallback_scores, draw_legal_mask, parse_tile37, ranks_from_scores,
};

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
