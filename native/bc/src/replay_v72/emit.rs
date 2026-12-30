use riichienv_core::agari;
use riichienv_core::types::Hand;

use super::state::{H3BcV72RawDecision, ReplayV72Buffers, snapshot_public_state};
use crate::mahjax_wire::{
    ACTION_COUNT, ACTION_PASS, ACTION_RIICHI, ACTION_RON, ACTION_TSUMOGIRI, TILE_FACES,
    TILE_WITH_RED, WireState, tile37_face,
};
use crate::mahjax_wire_v71::{
    ACTION_COUNT_V71, ACTION_RIICHI_DISCARD_FIRST, ACTION_RIICHI_TSUMOGIRI,
};
use crate::replay::{
    RawEvent, apply_dahai_pre_response_state, apply_kakan_pre_chankan_state, build_response_masks,
    claims_open_to_rs, draw_legal_mask, next_meld_player_rs, peek_claim_actions,
    response_legal_mask,
};

pub(super) fn is_tenpai_after_discard(hand34: &[u8; TILE_FACES], face: usize) -> bool {
    if face >= TILE_FACES || hand34[face] == 0 {
        return false;
    }
    let mut h = Hand::default();
    h.counts.copy_from_slice(hand34);
    h.counts[face] -= 1;
    agari::is_tenpai(&mut h)
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal v7.2 raw decision emitter"
)]
pub(super) fn emit_decision_v72(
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
pub(super) fn apply_kakan_v72(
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
pub(super) fn apply_dahai_after_emit_v72(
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
