use super::protocol::LiveEvent;
use crate::mahjax_wire::{
    ACTION_COUNT, ACTION_RON, KIND_KAKAN, KIND_PON, TILE_FACES, TILE_WITH_RED, WireMeld, WireState,
    is_five_face, tile37_face, tile37_is_red,
};
use crate::mahjax_wire_v71::ACTION_COUNT_V71;
use crate::replay::{parse_tile37, remove_tile_flex_five, response_legal_mask};
use crate::shanten_v71::ShantenTable;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct H3MjaiPublicState {
    pub scores: [i32; 4],
    pub river_pos: [[u16; 24]; 4],
    pub riichi_pos: [u16; 4],
    pub meld_call_pos: [[u16; 4]; 4],
    pub valid: u8,
    pub seat: u8,
    pub round_index: u8,
    pub dealer: u8,
    pub honba: u8,
    pub kyotaku: u8,
    pub live_wall: u8,
    pub dora_len: u8,
    pub dora: [i8; 5],
    pub last_draw: i8,
    pub last_player: i8,
    pub target_tile: i8,
    pub kan_declared: u8,
    pub is_after_kan: u8,
    pub is_chankan: u8,
    pub init_wind: [u8; 4],
    pub seat_wind: [u8; 4],
    pub riichi_declared: [u8; 4],
    pub riichi_accepted: [u8; 4],
    pub double_riichi: [u8; 4],
    pub ippatsu: [u8; 4],
    pub furiten_by_discard: [u8; 4],
    pub furiten_by_pass: [u8; 4],
    pub n_kan: [u8; 4],
    pub hero_hand_with_red: [u8; TILE_WITH_RED],
    pub river_len: [u8; 4],
    pub river_tile37: [[u8; 24]; 4],
    pub river_flags: [[u8; 24]; 4],
    pub meld_len: [u8; 4],
    pub meld_kind: [[u8; 4]; 4],
    pub meld_faces: [[[u8; 4]; 4]; 4],
    pub meld_red: [[[u8; 4]; 4]; 4],
    pub meld_called_slot: [[i8; 4]; 4],
    pub meld_source_abs: [[u8; 4]; 4],
    pub pon_count: [[u8; TILE_FACES]; 4],
    pub legal_mask: [u8; ACTION_COUNT],
}

impl Default for H3MjaiPublicState {
    fn default() -> Self {
        Self {
            scores: [0; 4],
            river_pos: [[0; 24]; 4],
            riichi_pos: [0; 4],
            meld_call_pos: [[0; 4]; 4],
            valid: 0,
            seat: 0,
            round_index: 0,
            dealer: 0,
            honba: 0,
            kyotaku: 0,
            live_wall: 0,
            dora_len: 0,
            dora: [-1; 5],
            last_draw: -1,
            last_player: -1,
            target_tile: -1,
            kan_declared: 0,
            is_after_kan: 0,
            is_chankan: 0,
            init_wind: [0; 4],
            seat_wind: [0; 4],
            riichi_declared: [0; 4],
            riichi_accepted: [0; 4],
            double_riichi: [0; 4],
            ippatsu: [0; 4],
            furiten_by_discard: [0; 4],
            furiten_by_pass: [0; 4],
            n_kan: [0; 4],
            hero_hand_with_red: [0; TILE_WITH_RED],
            river_len: [0; 4],
            river_tile37: [[0; 24]; 4],
            river_flags: [[0; 24]; 4],
            meld_len: [0; 4],
            meld_kind: [[0; 4]; 4],
            meld_faces: [[[0; 4]; 4]; 4],
            meld_red: [[[0; 4]; 4]; 4],
            meld_called_slot: [[-1; 4]; 4],
            meld_source_abs: [[4; 4]; 4],
            pon_count: [[0; TILE_FACES]; 4],
            legal_mask: [0; ACTION_COUNT],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct H3MjaiOorasuMeta {
    pub valid: u8,
    pub is_all_last: u8,
    pub seat: u8,
    pub dealer: u8,
    pub round_num: u8,
    pub kyotaku: u8,
    pub honba: u8,
    pub live_wall: u8,
    pub riichi_accepted: u8,
    pub can_ron: u8,
    pub can_tsumo: u8,
    pub ron_target_seat: u8,
    pub init_wind4: [u8; 4],
    pub scores4: [i32; 4],
    pub ron_pts: i32,
    pub ron_pts_ura1: i32,
    pub tsumo_basic_pts: i32,
    pub tsumo_basic_ura1: i32,
    pub win_han: u8,
    pub win_fu: u8,
    pub win_yakuman: u8,
    pub pad0: u8,
}

pub(super) fn push_meld(
    st: &mut WireState,
    actor: usize,
    m: WireMeld,
    kan: bool,
) -> Result<(), String> {
    let n = st.meld_len[actor];
    if n >= 4 {
        return Err("meld overflow".to_owned());
    }
    let pos = m.call_pos;
    st.melds[actor][n] = m;
    st.meld_len[actor] = n + 1;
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
    if kan {
        st.n_kan[actor] += 1;
        st.is_after_kan = true;
    }
    Ok(())
}

pub(super) struct CallInfo {
    pub(super) src: usize,
    pub(super) called: u8,
    pub(super) cs: Vec<u8>,
    pub(super) exp: u16,
    pub(super) drawn: bool,
    pub(super) pos: u16,
}

pub(super) fn consume_call(
    st: &mut WireState,
    actor: usize,
    focal: usize,
    target: usize,
    pai: &str,
    raw: &[String],
    exp_len: usize,
) -> Result<CallInfo, String> {
    if actor >= 4 || target >= 4 || raw.len() != exp_len {
        return Err("bad call args".to_owned());
    }
    let src = if st.last_player >= 0 && st.last_player as usize != actor {
        st.last_player as usize
    } else {
        target
    };
    let called = parse_tile37(pai).ok_or("bad call pai")?;
    let mut cs = Vec::with_capacity(exp_len);
    for s in raw {
        let t = parse_tile37(s).ok_or("bad consumed tile")?;
        cs.push(if actor == focal {
            remove_tile_flex_five(st, actor, t).ok_or("consumed tile missing")?
        } else {
            t
        });
    }
    let (exp, drawn) = if st.river_len[src] > 0 {
        let last = &mut st.rivers[src][st.river_len[src] - 1];
        last.gray = true;
        (last.history_pos, last.tsumogiri)
    } else {
        (0, false)
    };
    Ok(CallInfo {
        src,
        called,
        cs,
        exp,
        drawn,
        pos: st.next_history_pos(),
    })
}

#[derive(Clone, Copy)]
pub(super) struct PendingResp {
    pub(super) discarder: usize,
    pub(super) tile37: u8,
    pub(super) is_chankan: bool,
    pub(super) can_ron: bool,
    pub(super) had_after_kan: bool,
}

pub(crate) struct EncodedDecision {
    pub tokens_bf16: Vec<u16>,
    pub actions_i8: Vec<i8>,
    pub legal_count: u8,
    pub action_ids: Vec<u8>,
}

pub(crate) struct LiveGame {
    pub(super) player_id: usize,
    pub(super) v71_table: Option<&'static ShantenTable>,
    pub(super) game_init_wind: Option<[u8; 4]>,
    pub(super) state: Option<WireState>,
    pub(super) pending_resp: Option<PendingResp>,
    pub(super) pending_kakan_commit: Option<(usize, usize)>,
    pub(super) pending_double_riichi: [bool; 4],
    pub(super) has_drawn_since_call: [bool; 4],
    pub(super) pending_riichi_discard: Option<(u8, bool)>,
    pub(super) last_legal: [bool; ACTION_COUNT],
    pub(super) last_legal_v71: [bool; ACTION_COUNT_V71],
}

impl LiveGame {
    pub(crate) fn new(
        player_id: u8,
        v71_table: Option<&'static ShantenTable>,
    ) -> Result<Self, String> {
        if player_id >= 4 {
            return Err(format!("invalid player_id {player_id}"));
        }
        Ok(Self {
            player_id: usize::from(player_id),
            v71_table,
            game_init_wind: None,
            state: None,
            pending_resp: None,
            pending_kakan_commit: None,
            pending_double_riichi: [false; 4],
            has_drawn_since_call: [false; 4],
            pending_riichi_discard: None,
            last_legal: [false; ACTION_COUNT],
            last_legal_v71: [false; ACTION_COUNT_V71],
        })
    }

    pub(super) fn settle_pass(&mut self, self_hora: bool, any_hora: bool) {
        if let Some(pr) = self.pending_resp.take()
            && pr.can_ron
            && !self_hora
            && let Some(st) = self.state.as_mut()
        {
            st.furiten_by_pass[self.player_id] = true;
        }
        if let Some((ka, flush_n)) = self.pending_kakan_commit.take()
            && !any_hora
            && let Some(st) = self.state.as_mut()
        {
            st.n_kan[ka] += 1;
            st.is_after_kan = true;
            st.ippatsu = [false; 4];
            let take = flush_n.min(st.pending_dora_len);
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
    }

    pub(super) fn apply_kakan(&mut self, actor: usize, t: u8) -> Result<(), String> {
        let st = self.state.as_mut().ok_or("kakan before start_kyoku")?;
        let face = tile37_face(t);
        // Keep any already-queued early pending_dora hidden during the Chankan window (Tenhou
        // chankan_precedes_pending_kan_dora = true), flushing only pre-Kakan entries once Chankan
        // passes, while promoting unemitted defer_kan_dora for late-dora feeds (RiichiEnv v0.4.12).
        let deferred_flush_n = st.pending_dora_len;
        st.reveal_kan_dora = st.reveal_kan_dora.saturating_add(st.defer_kan_dora);
        st.defer_kan_dora = 1;
        let actual = if actor == self.player_id {
            remove_tile_flex_five(st, actor, t).ok_or("kakan missing")?
        } else {
            t
        };
        let pos = st.next_history_pos();
        for m in &mut st.melds[actor][..st.meld_len[actor]] {
            if m.kind == KIND_PON as u8 && m.faces[0] == face {
                m.kind = KIND_KAKAN as u8;
                m.faces[3] = face;
                m.count = 4;
                m.call_pos = pos;
                if is_five_face(face)
                    && (tile37_is_red(actual) || m.red[0] || m.red[1])
                    && !m.red[0]
                {
                    m.red[1] = true;
                }
                break;
            }
        }
        st.pon_count[actor][usize::from(face)] =
            st.pon_count[actor][usize::from(face)].saturating_sub(1);
        st.last_draw = -1;
        st.last_player = actor as i8;
        st.target_tile = actual as i8;
        st.kan_declared = true;
        st.last_public_pos[actor] = pos;
        st.last_call_pos[actor] = pos;
        self.pending_kakan_commit = Some((actor, deferred_flush_n));
        if actor != self.player_id {
            let rm = response_legal_mask(st, self.player_id, actor, actual, true);
            self.pending_resp = Some(PendingResp {
                discarder: actor,
                tile37: actual,
                is_chankan: true,
                can_ron: rm[ACTION_RON],
                had_after_kan: false,
            });
        }
        Ok(())
    }

    pub(crate) fn feed_events(&mut self, events_json: &str) -> Result<(), String> {
        let t = events_json.trim();
        if t.is_empty() {
            return Ok(());
        }
        if t.starts_with('[') {
            for ev in
                serde_json::from_str::<Vec<LiveEvent>>(t).map_err(|e| format!("mjai array: {e}"))?
            {
                self.apply_event(ev)?;
            }
        } else {
            for l in t.lines().map(str::trim).filter(|l| !l.is_empty()) {
                self.apply_event(serde_json::from_str(l).map_err(|e| format!("mjai line: {e}"))?)?;
            }
        }
        Ok(())
    }
}
