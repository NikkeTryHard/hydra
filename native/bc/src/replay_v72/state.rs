use serde::Deserialize;

use crate::mahjax_wire::{ACTION_COUNT, TILE_WITH_RED, WireState};
use crate::mjai_serve::H3MjaiPublicState;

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
pub(super) struct StartGamePlayerName {
    #[serde(default)]
    pub(super) name: Option<String>,
}

#[derive(Deserialize)]
pub(super) struct StartGameNames {
    #[serde(default)]
    pub(super) names: Option<Vec<String>>,
    #[serde(default)]
    pub(super) players: Option<Vec<StartGamePlayerName>>,
}

pub(crate) struct EncodedGameV72 {
    pub decisions: Vec<H3BcV72RawDecision>,
    pub kyoku_idx: Vec<u16>,
    pub scores: [i32; 4],
    pub ranks: [u8; 4],
    pub names: [String; 4],
}

pub(super) struct ReplayV72Buffers {
    pub(super) decisions: Vec<H3BcV72RawDecision>,
    pub(super) kyoku_idx: Vec<u16>,
    pub(super) current_kyoku_idx: u16,
}

impl ReplayV72Buffers {
    pub(super) fn new() -> Self {
        Self {
            decisions: Vec::with_capacity(512),
            kyoku_idx: Vec::with_capacity(512),
            current_kyoku_idx: 0,
        }
    }
}

pub(super) struct KyokuTrackerV72 {
    pub(super) dec_start: usize,
    pub(super) start_scores: [i32; 4],
    pub(super) riichi_accepted: [bool; 4],
    pub(super) end_scores: Option<[i32; 4]>,
    pub(super) acc_deltas: Option<[i32; 4]>,
    pub(super) hora_scores: Option<[i32; 4]>,
    finalized: bool,
}

impl KyokuTrackerV72 {
    pub(super) fn new(dec_start: usize, start_scores: [i32; 4]) -> Self {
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

    pub(super) fn finalize(
        &mut self,
        bufs: &mut ReplayV72Buffers,
        fallback_scores: Option<[i32; 4]>,
    ) {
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

pub(super) fn snapshot_public_state(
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
