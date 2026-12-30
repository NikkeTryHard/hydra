use super::events::RawEvent;
use super::rules::{draw_legal_mask, response_legal_mask};
use super::transitions::apply_kakan_pre_chankan_state;
use crate::mahjax_wire::{
    ACTION_COUNT, ACTION_PASS, ACTION_RON, ACTION_WIDTH, TILE_WITH_RED, TOKEN_ELEMS, WireState,
    tile37_face,
};

pub(super) struct ReplayBuffers {
    pub(super) tokens_bf16: Vec<u16>,
    pub(super) actions_i32: Vec<i32>,
    pub(super) legal: Vec<u16>,
    pub(super) chosen: Vec<u16>,
    pub(super) max_readout_tokens: u8,
    pub(super) seats: Vec<u8>,
}

impl ReplayBuffers {
    pub(super) fn new() -> Self {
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

pub(super) fn emit_decision(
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

pub(super) fn apply_kakan(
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
