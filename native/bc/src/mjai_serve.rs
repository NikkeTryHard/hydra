//! Zero-leakage stateful live MJAI session adapter for `hydra3 mjai-serve`.
//! Tracks only the focal `player_id`'s private hand plus public table state,
//! accepts `"?"` masked opponent tiles, and matches `replay.rs` bit-for-bit.

use std::path::Path;

use serde::Deserialize;

use super::mahjax_wire::{
    ACTION_CHI_L, ACTION_CHI_R_RED, ACTION_COUNT, ACTION_KYUUSHU, ACTION_OPEN_KAN, ACTION_PASS,
    ACTION_PON, ACTION_PON_RED, ACTION_RIICHI, ACTION_RON, ACTION_TSUMO, ACTION_TSUMOGIRI,
    ACTION_WIDTH, KIND_ANKAN, KIND_CHI, KIND_DAIMINKAN, KIND_KAKAN, KIND_PON, RiverTile,
    TILE_FACES, TILE_WITH_RED, TOKEN_ELEMS, WireMeld, WireState, is_five_face, red_tile37_for_face,
    tile37_face, tile37_is_red,
};
use super::mahjax_wire_v71::{
    ACTION_COUNT_V71, ACTION_RIICHI_DISCARD_FIRST, ACTION_RIICHI_TSUMOGIRI, RuleFlagsV71,
    TOKEN_ELEMS_V71, encode_actions_v71, encode_tokens_v71, expand_legal_v71, prepare_v71,
};
use super::replay::{
    apply_dora_event, draw_legal_mask, eval_win, hand34_is_agari_with, parse_tile37,
    remove_tile_flex_five, response_legal_mask, update_discard_furiten,
};
use super::shanten_v71::{ShantenTable, shanten_table};

const TILE37_STR: [&str; TILE_WITH_RED] = [
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p",
    "8p", "9p", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N", "P", "F",
    "C", "5mr", "5pr", "5sr",
];
const CHI_OFF0: [i8; 6] = [1, 1, -1, -1, -2, -2];
const CHI_OFF1: [i8; 6] = [2, 2, 1, 1, -1, -1];
const CHI_RED: [bool; 6] = [false, true, false, true, false, true];
fn t37_str(t: u8) -> Result<&'static str, String> {
    TILE37_STR
        .get(usize::from(t))
        .copied()
        .ok_or_else(|| format!("invalid tile37: {t}"))
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum LiveEvent {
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
    Tsumo {
        actor: usize,
        pai: String,
    },
    Dahai {
        actor: usize,
        pai: String,
        #[serde(default)]
        tsumogiri: bool,
    },
    Reach {
        actor: usize,
    },
    ReachAccepted {
        actor: usize,
    },
    Chi {
        actor: usize,
        target: usize,
        pai: String,
        consumed: Vec<String>,
    },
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
    Ankan {
        actor: usize,
        consumed: Vec<String>,
    },
    Kakan {
        actor: usize,
        pai: String,
    },
    Dora {
        dora_marker: String,
    },
    Hora {
        actor: usize,
    },
    Ryukyoku,
    EndKyoku,
    EndGame,
    #[serde(other)]
    Other,
}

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

fn basic_pts_han_fu(han: u32, fu: u32) -> i32 {
    if han >= 13 {
        return 8000;
    }
    if han >= 11 {
        return 6000;
    }
    if han >= 8 {
        return 4000;
    }
    if han >= 6 {
        return 3000;
    }
    if han >= 5 {
        return 2000;
    }
    ((fu as i32) * (1i32 << (han.min(4) + 2))).min(2000)
}
fn ceil100(v: i32) -> i32 {
    ((v + 99) / 100) * 100
}

fn push_meld(st: &mut WireState, actor: usize, m: WireMeld, kan: bool) -> Result<(), String> {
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

struct CallInfo {
    src: usize,
    called: u8,
    cs: Vec<u8>,
    exp: u16,
    drawn: bool,
    pos: u16,
}
fn consume_call(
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
struct PendingResp {
    discarder: usize,
    tile37: u8,
    is_chankan: bool,
    can_ron: bool,
    had_after_kan: bool,
}
pub(crate) struct EncodedDecision {
    pub tokens_bf16: Vec<u16>,
    pub actions_i8: Vec<i8>,
    pub legal_count: u8,
    pub action_ids: Vec<u8>,
}
pub(crate) struct LiveGame {
    player_id: usize,
    v71_table: Option<&'static ShantenTable>,
    game_init_wind: Option<[u8; 4]>,
    state: Option<WireState>,
    pending_resp: Option<PendingResp>,
    pending_kakan_commit: Option<(usize, usize)>,
    pending_double_riichi: [bool; 4],
    has_drawn_since_call: [bool; 4],
    pending_riichi_discard: Option<(u8, bool)>,
    last_legal: [bool; ACTION_COUNT],
    last_legal_v71: [bool; ACTION_COUNT_V71],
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
    fn settle_pass(&mut self, self_hora: bool, any_hora: bool) {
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
    fn apply_kakan(&mut self, actor: usize, t: u8) -> Result<(), String> {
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
    fn apply_event(&mut self, ev: LiveEvent) -> Result<(), String> {
        match ev {
            LiveEvent::Dora { dora_marker } => {
                if let Some(st) = self.state.as_mut() {
                    apply_dora_event(st, &dora_marker);
                }
                return Ok(());
            }
            LiveEvent::ReachAccepted { actor } => {
                let st = self
                    .state
                    .as_mut()
                    .ok_or("reach_accepted before start_kyoku")?;
                if actor >= 4 {
                    return Err("bad reach_accepted actor".to_owned());
                }
                st.riichi_declared[actor] = false;
                st.riichi_accepted[actor] = true;
                if self.pending_double_riichi[actor] {
                    st.double_riichi[actor] = true;
                    self.pending_double_riichi[actor] = false;
                }
                st.ippatsu[actor] = true;
                st.scores[actor] -= 1000;
                st.kyotaku = st.kyotaku.saturating_add(1);
                return Ok(());
            }
            LiveEvent::Hora { actor } => {
                self.settle_pass(actor == self.player_id, true);
                return Ok(());
            }
            LiveEvent::Other => return Ok(()),
            _ => {}
        }
        self.settle_pass(false, false);
        self.last_legal = [false; ACTION_COUNT];
        self.last_legal_v71 = [false; ACTION_COUNT_V71];
        match ev {
            LiveEvent::StartKyoku {
                bakaze,
                kyoku,
                honba,
                kyoutaku,
                oya,
                scores,
                dora_marker,
                tehais,
            } => {
                if scores.len() != 4 || tehais.len() != 4 || oya >= 4 {
                    return Err("non-4p start_kyoku".to_owned());
                }
                let rw = match bakaze.as_str() {
                    "E" => 0,
                    "S" => 1,
                    "W" => 2,
                    "N" => 3,
                    _ => 0,
                };
                let d0 = parse_tile37(&dora_marker).ok_or("bad dora_marker")?;
                let iw = *self.game_init_wind.get_or_insert_with(|| {
                    std::array::from_fn(|s| ((s + 4 - usize::from(oya)) % 4) as u8)
                });
                let mut st = WireState::new_round(
                    rw * 4 + kyoku.saturating_sub(1),
                    oya,
                    honba,
                    kyoutaku,
                    [scores[0], scores[1], scores[2], scores[3]],
                    d0,
                    iw,
                );
                let (mut oya14, mut draw14) = (false, None);
                for (seat, hs) in tehais.iter().enumerate() {
                    let is_14 = seat == usize::from(oya) && hs.len() == 14;
                    if !is_14 && hs.len() != 13 {
                        return Err(format!("bad hand len {} for seat {seat}", hs.len()));
                    }
                    oya14 |= is_14;
                    if seat == self.player_id {
                        for ts in &hs[..if is_14 { 13 } else { hs.len() }] {
                            st.add_tile(seat, parse_tile37(ts).ok_or("bad focal tehai")?);
                        }
                        if is_14 {
                            draw14 = Some(parse_tile37(&hs[13]).ok_or("bad focal 14th")?);
                        }
                    }
                }
                if oya14 {
                    if let Some(d) = draw14 {
                        st.add_tile(self.player_id, d);
                        st.last_draw = d as i8;
                    }
                    st.current_player = oya;
                    st.live_wall = st.live_wall.saturating_sub(1);
                }
                self.pending_double_riichi = [false; 4];
                self.has_drawn_since_call = [false; 4];
                if oya14 {
                    self.has_drawn_since_call[usize::from(oya)] = true;
                }
                self.pending_riichi_discard = None;
                self.pending_kakan_commit = None;
                self.state = Some(st);
            }
            LiveEvent::Tsumo { actor, pai } => {
                let st = self.state.as_mut().ok_or("tsumo before start_kyoku")?;
                if actor >= 4 {
                    return Err("bad tsumo actor".to_owned());
                }
                if actor == self.player_id {
                    let t = parse_tile37(&pai).ok_or("bad focal tsumo")?;
                    st.add_tile(actor, t);
                    st.last_draw = t as i8;
                } else {
                    st.last_draw = -1;
                }
                st.current_player = actor as u8;
                st.forbidden_discards[actor] = 0;
                st.kan_declared = false;
                st.live_wall = st.live_wall.saturating_sub(1);
                self.has_drawn_since_call[actor] = true;
                if st.river_len[actor] > 0 {
                    st.is_first_turn = false;
                }
                if !st.riichi_accepted[actor] {
                    st.furiten_by_pass[actor] = false;
                }
            }
            LiveEvent::Reach { actor } => {
                let st = self.state.as_mut().ok_or("reach before start_kyoku")?;
                if actor >= 4 {
                    return Err("bad reach actor".to_owned());
                }
                let pos = st.next_history_pos();
                st.riichi_declared[actor] = true;
                st.riichi_declared_pos[actor] = pos;
                st.last_public_pos[actor] = pos;
                self.pending_double_riichi[actor] =
                    st.is_first_turn && !st.any_calls && st.river_len[actor] == 0;
            }
            LiveEvent::Dahai {
                actor,
                pai,
                tsumogiri,
            } => {
                let st = self.state.as_mut().ok_or("dahai before start_kyoku")?;
                if actor >= 4 {
                    return Err("bad dahai actor".to_owned());
                }
                let (t, was_rd) = (
                    parse_tile37(&pai).ok_or("bad dahai pai")?,
                    st.riichi_declared[actor],
                );
                let actual_tg = if actor == self.player_id {
                    self.pending_riichi_discard = None;
                    let lg = draw_legal_mask(st, actor);
                    let tg = (tsumogiri && lg[ACTION_TSUMOGIRI])
                        || (st.last_draw == t as i8 && !lg[usize::from(t)] && lg[ACTION_TSUMOGIRI]);
                    if !st.remove_tile(actor, t) {
                        return Err("focal dahai tile not in hand".to_owned());
                    }
                    tg
                } else {
                    tsumogiri && self.has_drawn_since_call[actor]
                };
                self.has_drawn_since_call[actor] = false;
                let (pos, rlen) = (st.next_history_pos(), st.river_len[actor]);
                if rlen >= 32 {
                    return Err("river overflow".to_owned());
                }
                st.rivers[actor][rlen] = RiverTile {
                    tile37: t,
                    history_pos: pos,
                    tsumogiri: actual_tg,
                    riichi: was_rd,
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
                if actor == self.player_id {
                    update_discard_furiten(st, actor);
                }
                st.flush_pending_dora();
                if actor != self.player_id {
                    let rm = response_legal_mask(st, self.player_id, actor, t, false);
                    if hand34_is_agari_with(&st.hand34[self.player_id], Some(tile37_face(t)))
                        && !rm[ACTION_RON]
                    {
                        st.furiten_by_pass[self.player_id] = true;
                    }
                    self.pending_resp = Some(PendingResp {
                        discarder: actor,
                        tile37: t,
                        is_chankan: false,
                        can_ron: rm[ACTION_RON],
                        had_after_kan,
                    });
                }
            }
            LiveEvent::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                let st = self.state.as_mut().ok_or("chi before start_kyoku")?;
                let ci = consume_call(st, actor, self.player_id, target, &pai, &consumed, 2)?;
                let mut tri = [
                    (tile37_face(ci.called), tile37_is_red(ci.called), true),
                    (tile37_face(ci.cs[0]), tile37_is_red(ci.cs[0]), false),
                    (tile37_face(ci.cs[1]), tile37_is_red(ci.cs[1]), false),
                ];
                tri.sort_unstable_by_key(|x| x.0);
                let (mut faces, mut red, mut cslot) = ([0u8; 4], [false; 4], 0i8);
                for (i, &(f, r, ic)) in tri.iter().enumerate() {
                    faces[i] = f;
                    red[i] = r;
                    if ic {
                        cslot = i as i8;
                    }
                }
                push_meld(
                    st,
                    actor,
                    WireMeld {
                        kind: KIND_CHI as u8,
                        faces,
                        red,
                        count: 3,
                        called_slot: cslot,
                        source_abs: ci.src as u8,
                        call_pos: ci.pos,
                        called_exposure: ci.exp,
                        called_drawn: ci.drawn,
                    },
                    false,
                )?;
                let (cf, a, b) = (
                    usize::from(tile37_face(ci.called)),
                    usize::from(tile37_face(ci.cs[0])),
                    usize::from(tile37_face(ci.cs[1])),
                );
                let (lo, hi, mut forb) = (a.min(b), a.max(b), 1u64 << cf);
                if lo == cf + 1 && hi == cf + 2 && cf % 9 <= 5 {
                    forb |= 1u64 << (cf + 3);
                } else if cf >= 3 && hi + 1 == cf && lo + 2 == cf && cf % 9 >= 3 {
                    forb |= 1u64 << (cf - 3);
                }
                st.forbidden_discards[actor] = forb;
                self.has_drawn_since_call[actor] = false;
            }
            LiveEvent::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                let st = self.state.as_mut().ok_or("pon before start_kyoku")?;
                let ci = consume_call(st, actor, self.player_id, target, &pai, &consumed, 2)?;
                let (face, mut red) = (tile37_face(ci.called), [false; 4]);
                if tile37_is_red(ci.called) {
                    red[0] = true;
                } else if tile37_is_red(ci.cs[0]) || tile37_is_red(ci.cs[1]) {
                    red[1] = true;
                }
                push_meld(
                    st,
                    actor,
                    WireMeld {
                        kind: KIND_PON as u8,
                        faces: [face, face, face, 0],
                        red,
                        count: 3,
                        called_slot: 0,
                        source_abs: ci.src as u8,
                        call_pos: ci.pos,
                        called_exposure: ci.exp,
                        called_drawn: ci.drawn,
                    },
                    false,
                )?;
                st.pon_count[actor][usize::from(face)] += 1;
                st.forbidden_discards[actor] = 1u64 << face;
                self.has_drawn_since_call[actor] = false;
            }
            LiveEvent::Daiminkan {
                actor,
                target,
                pai,
                consumed,
            } => {
                let st = self.state.as_mut().ok_or("daiminkan before start_kyoku")?;
                let ci = consume_call(st, actor, self.player_id, target, &pai, &consumed, 3)?;
                let (face, mut red) = (tile37_face(ci.called), [false; 4]);
                if tile37_is_red(ci.called) || ci.cs.iter().any(|&c| tile37_is_red(c)) {
                    red[usize::from(!tile37_is_red(ci.called))] = true;
                }
                push_meld(
                    st,
                    actor,
                    WireMeld {
                        kind: KIND_DAIMINKAN as u8,
                        faces: [face; 4],
                        red,
                        count: 4,
                        called_slot: 0,
                        source_abs: ci.src as u8,
                        call_pos: ci.pos,
                        called_exposure: ci.exp,
                        called_drawn: ci.drawn,
                    },
                    true,
                )?;
                st.flush_pending_dora();
                st.defer_kan_dora = st.defer_kan_dora.saturating_add(1);
                self.has_drawn_since_call[actor] = false;
            }
            LiveEvent::Ankan { actor, consumed } => {
                if actor >= 4 || consumed.len() != 4 {
                    return Err("bad ankan".to_owned());
                }
                let face = tile37_face(parse_tile37(&consumed[0]).ok_or("bad ankan tile")?);
                if self
                    .state
                    .as_ref()
                    .ok_or("ankan before start_kyoku")?
                    .pon_count[actor][usize::from(face)]
                    > 0
                {
                    let pon_has_red = self.state.as_ref().is_some_and(|s| {
                        s.melds[actor][..s.meld_len[actor]].iter().any(|m| {
                            m.kind == KIND_PON as u8 && m.faces[0] == face && (m.red[0] || m.red[1])
                        })
                    });
                    let kt = if let Some(rt) = red_tile37_for_face(face)
                        && self.state.as_ref().is_some_and(|s| {
                            actor == self.player_id && s.hand_with_red[actor][usize::from(rt)] > 0
                        }) {
                        rt
                    } else if !pon_has_red
                        && consumed
                            .iter()
                            .any(|s| parse_tile37(s).is_some_and(tile37_is_red))
                    {
                        red_tile37_for_face(face).unwrap_or(face)
                    } else {
                        face
                    };
                    return self.apply_kakan(actor, kt);
                }
                let st = self.state.as_mut().ok_or("ankan before start_kyoku")?;
                let mut any_red = false;
                for s in &consumed {
                    let t = parse_tile37(s).ok_or("bad ankan tile")?;
                    any_red |= tile37_is_red(if actor == self.player_id {
                        remove_tile_flex_five(st, actor, t).ok_or("ankan missing")?
                    } else {
                        t
                    });
                }
                // Check Kokushi-Musou Ankan Chankan BEFORE push_meld(..., true) so n_kan,
                // is_after_kan, and ippatsu are deferred via pending_kakan_commit (matching
                // apply_kakan) and can_ron stays false until encode_current() is actually queried
                // by a host that allows Kokushi Ankan Chankan (preventing false permanent
                // furiten_by_pass against hosts disallowing Kokushi Ankan Chankan).
                let kokushi_chankan = if actor != self.player_id && st.meld_len[self.player_id] == 0
                {
                    const YAOCHUU: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
                    let f_idx = usize::from(face);
                    if YAOCHUU.contains(&f_idx) {
                        let mut h = st.hand34[self.player_id];
                        h[f_idx] = h[f_idx].saturating_add(1);
                        let mut yao_kinds = 0usize;
                        let mut total_yao = 0u8;
                        for &y in &YAOCHUU {
                            if h[y] > 0 {
                                yao_kinds += 1;
                                total_yao = total_yao.saturating_add(h[y]);
                            }
                        }
                        let is_kokushi = yao_kinds == 13 && total_yao == 14;
                        let furiten = st.furiten_by_discard[self.player_id]
                            || st.furiten_by_pass[self.player_id];
                        is_kokushi && !furiten
                    } else {
                        false
                    }
                } else {
                    false
                };
                let pos = st.next_history_pos();
                let ankan_meld = WireMeld {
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
                if kokushi_chankan {
                    let deferred_flush_n = st.pending_dora_len;
                    st.reveal_kan_dora = st.reveal_kan_dora.saturating_add(st.defer_kan_dora);
                    st.defer_kan_dora = 0;
                    let n = st.meld_len[actor];
                    if n >= 4 {
                        return Err("meld overflow".to_owned());
                    }
                    st.melds[actor][n] = ankan_meld;
                    st.meld_len[actor] = n + 1;
                    st.current_player = actor as u8;
                    st.last_draw = -1;
                    st.last_player = actor as i8;
                    st.target_tile = face as i8;
                    st.kan_declared = true;
                    st.last_public_pos[actor] = pos;
                    st.last_call_pos[actor] = pos;
                    st.any_calls = true;
                    st.is_first_turn = false;
                    if !st.riichi_accepted[actor] {
                        st.furiten_by_pass[actor] = false;
                    }
                    self.pending_kakan_commit = Some((actor, deferred_flush_n));
                    self.pending_resp = Some(PendingResp {
                        discarder: actor,
                        tile37: face,
                        is_chankan: true,
                        can_ron: false,
                        had_after_kan: false,
                    });
                } else {
                    st.flush_pending_dora();
                    push_meld(st, actor, ankan_meld, true)?;
                }
            }
            LiveEvent::Kakan { actor, pai } => {
                if actor >= 4 {
                    return Err("bad kakan actor".to_owned());
                }
                self.apply_kakan(actor, parse_tile37(&pai).ok_or("bad kakan pai")?)?;
            }
            LiveEvent::Ryukyoku | LiveEvent::EndKyoku => {
                self.state = None;
                self.pending_riichi_discard = None;
                self.pending_kakan_commit = None;
                self.pending_double_riichi = [false; 4];
                self.has_drawn_since_call = [false; 4];
            }
            LiveEvent::EndGame => {
                self.state = None;
                self.game_init_wind = None;
                self.pending_riichi_discard = None;
                self.pending_kakan_commit = None;
                self.pending_double_riichi = [false; 4];
                self.has_drawn_since_call = [false; 4];
            }
            LiveEvent::Dora { .. }
            | LiveEvent::ReachAccepted { .. }
            | LiveEvent::Hora { .. }
            | LiveEvent::Other => {}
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
    pub(crate) fn encode_current(&mut self) -> Result<EncodedDecision, String> {
        let (me, st) = (
            self.player_id,
            self.state
                .as_mut()
                .ok_or("no active kyoku state to encode")?,
        );
        for s in (0..4).filter(|&s| s != me) {
            debug_assert_eq!(st.hand34[s], [0u8; TILE_FACES]);
            debug_assert_eq!(st.hand_with_red[s], [0u8; TILE_WITH_RED]);
        }

        // v7.1 fused-Riichi Step 2 auto-dahai: return lc==1 with ZERO NN evaluation needed.
        if !st.riichi_declared[me] {
            self.pending_riichi_discard = None;
        }
        if self.v71_table.is_some()
            && st.riichi_declared[me]
            && let Some((t37, is_tg)) = self.pending_riichi_discard
        {
            let forced_act = if is_tg {
                ACTION_TSUMOGIRI
            } else {
                usize::from(t37)
            };
            let mut lv71 = [false; ACTION_COUNT_V71];
            lv71[forced_act] = true;
            let mut actions_i8 = Vec::with_capacity(ACTION_WIDTH);
            let (lcnt, _) = encode_actions_v71(st, me as u8, &lv71, forced_act, &mut actions_i8)
                .ok_or("pending riichi discard encode failed")?;
            self.last_legal_v71 = lv71;
            return Ok(EncodedDecision {
                tokens_bf16: vec![0u16; TOKEN_ELEMS_V71],
                actions_i8,
                legal_count: lcnt as u8,
                action_ids: vec![forced_act as u8],
            });
        }

        let legal = if let Some(mut pr) = self.pending_resp {
            st.current_player = me as u8;
            let mut rm = response_legal_mask(st, me, pr.discarder, pr.tile37, pr.is_chankan);
            let is_four_wind = !pr.is_chankan
                && st.is_first_turn
                && !st.any_calls
                && st.river_len == [1, 1, 1, 1]
                && {
                    let f0 = tile37_face(st.rivers[0][0].tile37);
                    (27..31).contains(&f0)
                        && (1..4).all(|p| tile37_face(st.rivers[p][0].tile37) == f0)
                };
            let is_four_kan = !pr.is_chankan
                && pr.had_after_kan
                && st.total_kans() == 4
                && st.n_kan.iter().filter(|&&k| k > 0).count() >= 2;
            if is_four_wind || is_four_kan {
                for (a, slot) in rm.iter_mut().enumerate() {
                    if a != ACTION_RON {
                        *slot = false;
                    }
                }
            }
            if rm[ACTION_RON] {
                pr.can_ron = true;
                self.pending_resp = Some(pr);
                for (a, slot) in rm.iter_mut().enumerate() {
                    if a != ACTION_RON && a != ACTION_PASS {
                        *slot = false;
                    }
                }
            }
            rm[ACTION_PASS] = true;
            rm
        } else {
            if usize::from(st.current_player) != me {
                return Err(format!("seat {me} != current {}", st.current_player));
            }
            draw_legal_mask(st, me)
        };

        if let Some(table) = self.v71_table {
            let prep = prepare_v71(table, st, me as u8, &legal);
            let lv71 = expand_legal_v71(st, &legal, &prep.sh);
            let first = lv71
                .iter()
                .position(|&v| v)
                .ok_or_else(|| format!("zero v7.1 legal actions for seat {me}"))?;
            let mut tokens_bf16 = vec![0u16; TOKEN_ELEMS_V71];
            let mut actions_i8 = Vec::with_capacity(32 * ACTION_WIDTH);
            encode_tokens_v71(
                st,
                me as u8,
                &lv71,
                &prep,
                RuleFlagsV71::tenhou_hanchan(),
                &mut tokens_bf16,
            );
            let (lcnt, _) = encode_actions_v71(st, me as u8, &lv71, first, &mut actions_i8)
                .ok_or("encode_actions_v71 failed")?;
            self.last_legal_v71 = lv71;
            self.last_legal = legal;
            let action_ids = (0..lcnt)
                .map(|r| actions_i8[r * ACTION_WIDTH] as u8)
                .collect();
            return Ok(EncodedDecision {
                tokens_bf16,
                actions_i8,
                legal_count: lcnt as u8,
                action_ids,
            });
        }

        let first = legal
            .iter()
            .position(|&v| v)
            .ok_or_else(|| format!("zero legal actions for seat {me}"))?;
        let (mut tokens_bf16, mut act_i32) = (
            vec![0u16; TOKEN_ELEMS],
            Vec::with_capacity(24 * ACTION_WIDTH),
        );
        st.encode_tokens(me as u8, &legal, &mut tokens_bf16);
        let (lcnt, _, _) = st
            .encode_actions(me as u8, &legal, first, &mut act_i32)
            .ok_or("encode_actions failed")?;
        self.last_legal = legal;
        Ok(EncodedDecision {
            tokens_bf16,
            actions_i8: act_i32.iter().map(|&v| v as i8).collect(),
            legal_count: lcnt as u8,
            action_ids: (0..lcnt).map(|r| act_i32[r * ACTION_WIDTH] as u8).collect(),
        })
    }
    pub(crate) fn oorasu_meta(&self) -> H3MjaiOorasuMeta {
        let Some(st) = self.state.as_ref() else {
            return H3MjaiOorasuMeta {
                ron_target_seat: 255,
                ..Default::default()
            };
        };
        let me = self.player_id;
        let is_dlr = me == usize::from(st.dealer);
        let can_ron = self.last_legal[ACTION_RON] && self.pending_resp.is_some();
        let can_tsumo = self.last_legal[ACTION_TSUMO] && st.last_draw >= 0;
        let mut out = H3MjaiOorasuMeta {
            valid: 1,
            is_all_last: u8::from(st.round_index >= 7),
            seat: me as u8,
            dealer: st.dealer,
            round_num: st.round_index,
            kyotaku: st.kyotaku,
            honba: st.honba,
            live_wall: st.live_wall,
            riichi_accepted: u8::from(st.riichi_accepted[me]),
            can_ron: u8::from(can_ron),
            can_tsumo: u8::from(can_tsumo),
            ron_target_seat: self.pending_resp.map_or(255, |pr| pr.discarder as u8),
            init_wind4: st.init_wind,
            scores4: st.scores,
            ron_pts: 0,
            ron_pts_ura1: 0,
            tsumo_basic_pts: 0,
            tsumo_basic_ura1: 0,
            win_han: 0,
            win_fu: 0,
            win_yakuman: 0,
            pad0: 0,
        };
        if out.is_all_last == 0 || (!can_ron && !can_tsumo) {
            return out;
        }
        if can_ron && let Some(pr) = self.pending_resp {
            let res = eval_win(st, me, pr.tile37, false, pr.is_chankan, false, &[]);
            if res.is_win {
                let ron0 = res.ron_agari as i32;
                let ron1 = if res.yakuman {
                    ron0
                } else {
                    let b1 = basic_pts_han_fu(res.han + 1, res.fu);
                    ceil100(b1 * if is_dlr { 6 } else { 4 }).max(ron0)
                };
                out.ron_pts = ron0;
                out.ron_pts_ura1 = ron1;
                out.win_han = res.han.min(255) as u8;
                out.win_fu = res.fu.min(255) as u8;
                out.win_yakuman = u8::from(res.yakuman);
            }
        } else if can_tsumo && st.last_draw >= 0 {
            let res = eval_win(st, me, st.last_draw as u8, true, false, true, &[]);
            if res.is_win {
                let b0 = if is_dlr {
                    (res.tsumo_agari_ko as i32) / 2
                } else {
                    (res.tsumo_agari_oya as i32) / 2
                };
                let b1 = if res.yakuman {
                    b0
                } else {
                    basic_pts_han_fu(res.han + 1, res.fu).max(b0)
                };
                out.tsumo_basic_pts = b0;
                out.tsumo_basic_ura1 = b1;
                out.win_han = res.han.min(255) as u8;
                out.win_fu = res.fu.min(255) as u8;
                out.win_yakuman = u8::from(res.yakuman);
            }
        }
        out
    }
    pub(crate) fn public_state(&self) -> H3MjaiPublicState {
        let Some(st) = self.state.as_ref() else {
            return H3MjaiPublicState::default();
        };
        let me = self.player_id;
        let mut out = H3MjaiPublicState {
            scores: st.scores,
            riichi_pos: st.riichi_declared_pos,
            valid: 1,
            seat: me as u8,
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
            is_chankan: u8::from(self.pending_resp.is_some_and(|pr| pr.is_chankan)),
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
        for (a, &v) in self.last_legal.iter().enumerate() {
            out.legal_mask[a] = u8::from(v);
        }
        out
    }
    pub(crate) fn action_to_mjai_json(&mut self, action_id: u8) -> Result<String, String> {
        let act = usize::from(action_id);
        let is_v71 = self.v71_table.is_some();
        let legal_ok = if is_v71 {
            act < ACTION_COUNT_V71 && self.last_legal_v71[act]
        } else {
            act < ACTION_COUNT && self.last_legal[act]
        };
        if !legal_ok {
            return Err(format!(
                "illegal action_id {action_id} for seat {}",
                self.player_id
            ));
        }
        let (me, st) = (
            self.player_id,
            self.state.as_mut().ok_or("no active kyoku state")?,
        );
        if is_v71 && let Some((t37, is_tg)) = self.pending_riichi_discard.take() {
            return Ok(format!(
                r#"{{"type":"dahai","actor":{me},"pai":"{}","tsumogiri":{is_tg}}}"#,
                t37_str(t37)?
            ));
        }
        if is_v71 && act >= ACTION_RIICHI_DISCARD_FIRST {
            let is_tg = act == ACTION_RIICHI_TSUMOGIRI;
            let t37 = if is_tg {
                u8::try_from(st.last_draw).map_err(|_| "no draw for fused riichi tsumogiri")?
            } else {
                (act - ACTION_RIICHI_DISCARD_FIRST) as u8
            };
            self.pending_riichi_discard = Some((t37, is_tg));
            return Ok(format!(r#"{{"type":"reach","actor":{me}}}"#));
        }
        let hand = &st.hand_with_red[me];
        match act {
            ACTION_PASS => {
                if self.last_legal[ACTION_RON] {
                    st.furiten_by_pass[me] = true;
                    if let Some(pr) = self.pending_resp.as_mut() {
                        pr.can_ron = false;
                    }
                }
                Ok(r#"{"type":"none"}"#.to_owned())
            }
            ACTION_KYUUSHU => Ok(r#"{"type":"ryukyoku"}"#.to_owned()),
            ACTION_RIICHI => Ok(format!(r#"{{"type":"reach","actor":{me}}}"#)),
            ACTION_TSUMO => Ok(format!(
                r#"{{"type":"hora","actor":{me},"target":{me},"pai":"{}"}}"#,
                t37_str(u8::try_from(st.last_draw).map_err(|_| "no draw")?)?
            )),
            ACTION_RON => Ok(format!(
                r#"{{"type":"hora","actor":{me},"target":{},"pai":"{}"}}"#,
                u8::try_from(st.last_player).map_err(|_| "no disc")?,
                t37_str(u8::try_from(st.target_tile).map_err(|_| "no tgt")?)?
            )),
            ACTION_TSUMOGIRI => Ok(format!(
                r#"{{"type":"dahai","actor":{me},"pai":"{}","tsumogiri":true}}"#,
                t37_str(u8::try_from(st.last_draw).map_err(|_| "no draw")?)?
            )),
            0..TILE_WITH_RED => Ok(format!(
                r#"{{"type":"dahai","actor":{me},"pai":"{}","tsumogiri":false}}"#,
                t37_str(act as u8)?
            )),
            TILE_WITH_RED..ACTION_TSUMOGIRI => {
                let (face, red_opt) = (
                    (act - TILE_WITH_RED) as u8,
                    red_tile37_for_face((act - TILE_WITH_RED) as u8),
                );
                let blk = t37_str(face)?;
                if st.pon_count[me][usize::from(face)] > 0 {
                    let pt = match red_opt {
                        Some(rt) if hand[usize::from(rt)] > 0 && hand[usize::from(face)] == 0 => rt,
                        _ => face,
                    };
                    let pred = st.melds[me][..st.meld_len[me]]
                        .iter()
                        .find(|m| m.kind == KIND_PON as u8 && m.faces[0] == face)
                        .is_some_and(|m| m.red[0] || m.red[1] || m.red[2]);
                    let c0 = if pred && let Some(rt) = red_opt {
                        t37_str(rt)?
                    } else {
                        blk
                    };
                    Ok(format!(
                        r#"{{"type":"kakan","actor":{me},"pai":"{}","consumed":["{c0}","{blk}","{blk}"]}}"#,
                        t37_str(pt)?
                    ))
                } else {
                    let c0 = if let Some(rt) = red_opt
                        && hand[usize::from(rt)] > 0
                    {
                        t37_str(rt)?
                    } else {
                        blk
                    };
                    Ok(format!(
                        r#"{{"type":"ankan","actor":{me},"consumed":["{c0}","{blk}","{blk}","{blk}"]}}"#
                    ))
                }
            }
            ACTION_PON | ACTION_PON_RED | ACTION_OPEN_KAN | ACTION_CHI_L..=ACTION_CHI_R_RED => {
                let (tgt, tu) = (
                    u8::try_from(st.last_player).map_err(|_| "no disc")?,
                    u8::try_from(st.target_tile).map_err(|_| "no tgt")?,
                );
                let (pai, tf) = (t37_str(tu)?, tile37_face(tu));
                let blk = t37_str(tf)?;
                if act == ACTION_PON || act == ACTION_PON_RED {
                    let c0 = if act == ACTION_PON_RED {
                        t37_str(red_tile37_for_face(tf).ok_or("pon_red non-five")?)?
                    } else {
                        blk
                    };
                    Ok(format!(
                        r#"{{"type":"pon","actor":{me},"target":{tgt},"pai":"{pai}","consumed":["{c0}","{blk}"]}}"#
                    ))
                } else if act == ACTION_OPEN_KAN {
                    let c0 = if let Some(rt) = red_tile37_for_face(tf)
                        && hand[usize::from(rt)] > 0
                    {
                        t37_str(rt)?
                    } else {
                        blk
                    };
                    Ok(format!(
                        r#"{{"type":"daiminkan","actor":{me},"target":{tgt},"pai":"{pai}","consumed":["{c0}","{blk}","{blk}"]}}"#
                    ))
                } else {
                    let s = act - ACTION_CHI_L;
                    let pick = |f: u8| -> Result<&'static str, String> {
                        if CHI_RED[s]
                            && let Some(rt) = red_tile37_for_face(f)
                            && hand[usize::from(rt)] > 0
                        {
                            return t37_str(rt);
                        }
                        t37_str(f)
                    };
                    Ok(format!(
                        r#"{{"type":"chi","actor":{me},"target":{tgt},"pai":"{pai}","consumed":["{}","{}"]}}"#,
                        pick((tf as i8 + CHI_OFF0[s]) as u8)?,
                        pick((tf as i8 + CHI_OFF1[s]) as u8)?
                    ))
                }
            }
            _ => Err(format!("unsupported action_id {action_id}")),
        }
    }
}

pub struct H3MjaiSession {
    slots: Vec<Option<LiveGame>>,
    v71_table: Option<&'static ShantenTable>,
}
impl H3MjaiSession {
    pub(crate) fn new() -> Self {
        Self {
            slots: Vec::new(),
            v71_table: None,
        }
    }
    pub(crate) fn new_v71(assets_dir: Option<&Path>) -> Result<Self, String> {
        Ok(Self {
            slots: Vec::new(),
            v71_table: Some(shanten_table(assets_dir)?),
        })
    }
    pub(crate) fn reset_game(&mut self, slot: usize, pid: u8) -> Result<(), String> {
        if slot >= self.slots.len() {
            self.slots.resize_with(slot + 1, || None);
        }
        self.slots[slot] = Some(LiveGame::new(pid, self.v71_table)?);
        Ok(())
    }
    pub(crate) fn feed(&mut self, slot: usize, evs: &str) -> Result<(), String> {
        let g = self
            .slots
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| format!("slot {slot} uninitialized"))?;
        g.feed_events(evs)
    }
    pub(crate) fn encode(&mut self, slot: usize, evs: &str) -> Result<EncodedDecision, String> {
        let g = self
            .slots
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| format!("slot {slot} uninitialized"))?;
        g.feed_events(evs)?;
        g.encode_current()
    }
    pub(crate) fn format_action(&mut self, slot: usize, act: u8) -> Result<String, String> {
        self.slots
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| format!("slot {slot} uninitialized"))?
            .action_to_mjai_json(act)
    }
    pub(crate) fn oorasu_meta(&self, slot: usize) -> Result<H3MjaiOorasuMeta, String> {
        Ok(self
            .slots
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("slot {slot} uninitialized"))?
            .oorasu_meta())
    }
    pub(crate) fn public_state(&self, slot: usize) -> Result<H3MjaiPublicState, String> {
        Ok(self
            .slots
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("slot {slot} uninitialized"))?
            .public_state())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompress::read_mjai_file;
    use crate::mahjax_wire::ACTION_CHI_M;
    use crate::replay::replay_mjai_jsonl;
    use serde_json::Value;
    use std::path::Path;

    fn mask_ev(ev: &Value, seat: usize) -> Value {
        let mut out = ev.clone();
        if let Some(obj) = out.as_object_mut() {
            match obj.get("type").and_then(Value::as_str) {
                Some("start_kyoku") => {
                    if let Some(arr) = obj.get_mut("tehais").and_then(Value::as_array_mut) {
                        for (_, h) in arr.iter_mut().enumerate().filter(|(p, _)| *p != seat) {
                            if let Some(ts) = h.as_array_mut() {
                                for t in ts {
                                    *t = Value::String("?".to_owned());
                                }
                            }
                        }
                    }
                }
                Some("tsumo") if obj.get("actor").and_then(Value::as_u64) != Some(seat as u64) => {
                    obj.insert("pai".to_owned(), Value::String("?".to_owned()));
                }
                _ => {}
            }
        }
        out
    }
    fn check_replay_equiv(raw: &[u8]) -> usize {
        let ref_g = replay_mjai_jsonl(raw).expect("ref replay ok");
        let vals: Vec<Value> = std::str::from_utf8(raw)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let mut sess = H3MjaiSession::new();
        for s in 0..4usize {
            sess.reset_game(s, s as u8).unwrap();
        }
        let (mut di, mut ao, mut idx) = (0usize, 0usize, 0usize);
        let verify_one = |sess: &mut H3MjaiSession, di: &mut usize, ao: &mut usize| {
            let (seat, lc) = (usize::from(ref_g.seats[*di]), usize::from(ref_g.legal[*di]));
            let enc = sess.encode(seat, "").expect("live encode");
            assert_eq!(
                (usize::from(enc.legal_count), &enc.tokens_bf16[..]),
                (
                    lc,
                    &ref_g.tokens_bf16[*di * TOKEN_ELEMS..(*di + 1) * TOKEN_ELEMS]
                )
            );
            assert_eq!(
                enc.actions_i8,
                ref_g.actions_i32[*ao * ACTION_WIDTH..(*ao + lc) * ACTION_WIDTH]
                    .iter()
                    .map(|&v| v as i8)
                    .collect::<Vec<_>>()
            );
            let json = sess
                .format_action(seat, enc.action_ids[usize::from(ref_g.chosen_index[*di])])
                .expect("fmt");
            assert!(
                serde_json::from_str::<Value>(&json).is_ok(),
                "bad json {json}"
            );
            *ao += lc;
            *di += 1;
        };
        while idx < vals.len() {
            let ty = vals[idx].get("type").and_then(Value::as_str).unwrap_or("");
            let is_draw = matches!(ty, "reach" | "dahai" | "ankan" | "kakan")
                || (ty == "hora" && vals[idx].get("actor") == vals[idx].get("target"))
                || (ty == "ryukyoku"
                    && di < ref_g.legal.len()
                    && usize::from(ref_g.chosen_index[di]) < usize::from(ref_g.legal[di])
                    && ref_g.actions_i32
                        [(ao + usize::from(ref_g.chosen_index[di])) * ACTION_WIDTH]
                        == ACTION_KYUUSHU as i32);
            if is_draw && di < ref_g.legal.len() {
                verify_one(&mut sess, &mut di, &mut ao);
            }
            let mut end = idx + 1;
            if ty == "dahai" {
                while end < vals.len()
                    && vals[end].get("type").and_then(Value::as_str) == Some("dora")
                {
                    end += 1;
                }
            }
            for ev in vals.iter().take(end).skip(idx) {
                for (s, slot) in sess.slots.iter_mut().enumerate().take(4) {
                    slot.as_mut()
                        .unwrap()
                        .feed_events(&mask_ev(ev, s).to_string())
                        .unwrap();
                }
            }
            if ty == "dahai" || ty == "kakan" {
                while di < ref_g.legal.len()
                    && (0..usize::from(ref_g.legal[di]))
                        .any(|r| ref_g.actions_i32[(ao + r) * ACTION_WIDTH] == ACTION_PASS as i32)
                {
                    verify_one(&mut sess, &mut di, &mut ao);
                }
            }
            idx = end;
        }
        assert_eq!(di, ref_g.legal.len());
        di
    }
    #[test]
    fn live_session_zero_leakage_reactions_and_replay_parity() {
        let mjai = concat!(
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"E","tehais":[["1m","2m","3m","4m","5mr","6m","1s","2s","3s","7s","8s","4p","P"],["P","P","P","4p","4p","4p","1p","2p","3p","7m","8m","9m","F"],["1m","2m","3m","7m","8m","9m","1p","2p","3p","7p","8p","9p","E"],["4m","5m","6m","7m","8m","9m","4s","5sr","6s","7s","8s","9s","S"]]}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"9p"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"P","tsumogiri":false}"#,
            "\n",
            r#"{"type":"pon","actor":1,"target":0,"pai":"P","consumed":["P","P"]}"#,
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
            r#"{"type":"tsumo","actor":0,"pai":"W"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"4p","tsumogiri":false}"#,
            "\n",
            r#"{"type":"kan","actor":1,"target":0,"pai":"4p","consumed":["4p","4p","4p"]}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"5s"}"#,
            "\n",
            r#"{"type":"kakan","actor":1,"pai":"P","consumed":["P","P","P"]}"#,
            "\n",
            r#"{"type":"dora","dora_marker":"8s"}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"5m"}"#,
            "\n",
            r#"{"type":"dora","dora_marker":"6p"}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"5m","tsumogiri":true}"#,
            "\n",
            r#"{"type":"ryukyoku","reason":"fanpai"}"#,
            "\n",
            r#"{"type":"end_kyoku"}"#,
            "\n",
            r#"{"type":"end_game"}"#,
            "\n"
        );
        assert!(
            check_replay_equiv(mjai.as_bytes()) >= 8,
            "synthetic replay >= 8 decisions"
        );
        let (mut sm, mut sr) = (H3MjaiSession::new(), H3MjaiSession::new());
        sm.reset_game(0, 1).unwrap();
        sr.reset_game(0, 1).unwrap();
        let raw_ev = r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","1m","1m","2m","3m","4m","5m","6m","7m","8m","9m","E","S"],["4m","5mr","5m","5m","6m","2p","3p","4p","7s","8s","9s","P","P"],["1p","2p","3p","4p","5p","6p","7p","8p","9p","1s","2s","3s","W"],["1s","2s","3s","4s","5s","6s","7s","8s","9s","E","S","W","N"]]},{"type":"tsumo","actor":0,"pai":"5m"},{"type":"dahai","actor":0,"pai":"5m","tsumogiri":true}]"#;
        let arr: Vec<Value> = serde_json::from_str(raw_ev).unwrap();
        let m_ev =
            serde_json::to_string(&arr.iter().map(|v| mask_ev(v, 1)).collect::<Vec<_>>()).unwrap();
        let (e1, e2) = (sm.encode(0, &m_ev).unwrap(), sr.encode(0, raw_ev).unwrap());
        assert_eq!(
            (e1.tokens_bf16, e1.actions_i8),
            (e2.tokens_bf16, e2.actions_i8)
        );
        assert_eq!(
            sm.format_action(0, ACTION_PON_RED as u8).unwrap(),
            r#"{"type":"pon","actor":1,"target":0,"pai":"5m","consumed":["5mr","5m"]}"#
        );
        assert_eq!(
            sm.format_action(0, ACTION_OPEN_KAN as u8).unwrap(),
            r#"{"type":"daiminkan","actor":1,"target":0,"pai":"5m","consumed":["5mr","5m","5m"]}"#
        );
        assert_eq!(
            sm.format_action(0, ACTION_CHI_M as u8).unwrap(),
            r#"{"type":"chi","actor":1,"target":0,"pai":"5m","consumed":["4m","6m"]}"#
        );
        assert_eq!(
            sm.format_action(0, ACTION_PASS as u8).unwrap(),
            r#"{"type":"none"}"#
        );
        assert!(
            sm.format_action(0, ACTION_RIICHI as u8).is_err(),
            "illegal action must error"
        );
        sm.reset_game(1, 0).unwrap();
        sm.encode(1, r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","2m","3m","5mr","5m","5m","1p","2p","3p","7s","8s","9s","E"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},{"type":"tsumo","actor":0,"pai":"5m"}]"#).unwrap();
        assert_eq!(
            sm.format_action(1, (TILE_WITH_RED + 4) as u8).unwrap(),
            r#"{"type":"ankan","actor":0,"consumed":["5mr","5m","5m","5m"]}"#
        );
        assert_eq!(
            sm.format_action(1, ACTION_RIICHI as u8).unwrap(),
            r#"{"type":"reach","actor":0}"#
        );
        sm.encode(1, r#"[{"type":"reach","actor":0}]"#).unwrap();
        assert_eq!(
            sm.format_action(1, ACTION_TSUMOGIRI as u8).unwrap(),
            r#"{"type":"dahai","actor":0,"pai":"5m","tsumogiri":true}"#
        );
        sm.reset_game(2, 0).unwrap();
        sm.encode(2, r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","9m","1p","9p","1s","9s","E","S","W","N","2m","3m","4m"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},{"type":"tsumo","actor":0,"pai":"P"}]"#).unwrap();
        assert_eq!(
            sm.format_action(2, ACTION_KYUUSHU as u8).unwrap(),
            r#"{"type":"ryukyoku"}"#
        );
        let houou = Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
        if houou.is_dir() {
            let mut n_ok = 0usize;
            for ent in std::fs::read_dir(houou).unwrap().flatten() {
                let p = ent.path();
                if !p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")) {
                    continue;
                }
                let raw = read_mjai_file(&p).unwrap();
                if replay_mjai_jsonl(&raw).is_ok() {
                    assert!(check_replay_equiv(&raw) > 50, "real Houou parity");
                    n_ok += 1;
                    if n_ok >= 4 {
                        break;
                    }
                }
            }
            assert!(n_ok >= 1, "expected >= 1 real Houou game tested");
        }
    }

    fn check_replay_equiv_v71(raw: &[u8]) -> (usize, usize) {
        let ref_g = crate::replay_v71::replay_mjai_jsonl_v71(raw, None).expect("ref v71 replay ok");
        let vals: Vec<Value> = std::str::from_utf8(raw)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let mut sess = H3MjaiSession::new_v71(None).expect("v71 session ok");
        for s in 0..4usize {
            sess.reset_game(s, s as u8).unwrap();
        }
        let (mut di, mut ao, mut idx, mut n_fused_riichi) = (0usize, 0usize, 0usize, 0usize);
        let verify_one =
            |sess: &mut H3MjaiSession, di: &mut usize, ao: &mut usize| -> (usize, u8, String) {
                let (seat, lc) = (
                    usize::from(ref_g.seats_u8[*di]),
                    usize::from(ref_g.legal_u8[*di]),
                );
                let enc = sess.encode(seat, "").expect("live v71 encode");
                assert_eq!(
                    usize::from(enc.legal_count),
                    lc,
                    "v71 legal_count mismatch at dec {}",
                    *di
                );
                assert_eq!(
                    &enc.tokens_bf16[..],
                    &ref_g.tokens_bf16[*di * TOKEN_ELEMS_V71..(*di + 1) * TOKEN_ELEMS_V71],
                    "v71 tokens_bf16 mismatch at dec {} (seat {})",
                    *di,
                    seat
                );
                assert_eq!(
                    &enc.actions_i8[..],
                    &ref_g.actions_i8[*ao * ACTION_WIDTH..(*ao + lc) * ACTION_WIDTH],
                    "v71 actions_i8 mismatch at dec {}",
                    *di
                );
                assert!(
                    !enc.action_ids.contains(&(ACTION_RIICHI as u8)),
                    "legacy ACTION_RIICHI (72) must never appear in v7.1 actions"
                );
                let chosen_id = enc.action_ids[usize::from(ref_g.chosen_u8[*di])];
                let json = sess.format_action(seat, chosen_id).expect("fmt v71");
                assert!(
                    serde_json::from_str::<Value>(&json).is_ok(),
                    "bad json {json}"
                );
                *ao += lc;
                *di += 1;
                (seat, chosen_id, json)
            };
        while idx < vals.len() {
            let ty = vals[idx].get("type").and_then(Value::as_str).unwrap_or("");
            if ty == "reach" {
                let (seat, chosen_id, r_json) = verify_one(&mut sess, &mut di, &mut ao);
                assert!(
                    (ACTION_RIICHI_DISCARD_FIRST as u8..=ACTION_RIICHI_TSUMOGIRI as u8)
                        .contains(&chosen_id),
                    "expected fused riichi 87..=124, got {chosen_id}"
                );
                assert_eq!(
                    serde_json::from_str::<Value>(&r_json).unwrap()["type"],
                    "reach"
                );
                n_fused_riichi += 1;
                for (s, slot) in sess.slots.iter_mut().enumerate().take(4) {
                    slot.as_mut()
                        .unwrap()
                        .feed_events(&mask_ev(&vals[idx], s).to_string())
                        .unwrap();
                }
                // Step 2: auto-dahai must return lc == 1 with ZERO NN work and emit exact dahai.
                let enc2 = sess.encode(seat, "").expect("v71 step2 auto-dahai");
                assert_eq!(
                    enc2.legal_count, 1,
                    "step2 riichi discard must have lc == 1"
                );
                let d_json = sess
                    .format_action(seat, enc2.action_ids[0])
                    .expect("fmt step2 dahai");
                let d_val: Value = serde_json::from_str(&d_json).unwrap();
                assert_eq!(d_val["type"], "dahai");
                assert_eq!(d_val["actor"], seat as u64);
                assert_eq!(d_val["pai"], vals[idx + 1]["pai"]);
                idx += 1;
                let mut end = idx + 1;
                while end < vals.len()
                    && vals[end].get("type").and_then(Value::as_str) == Some("dora")
                {
                    end += 1;
                }
                for ev in vals.iter().take(end).skip(idx) {
                    for (s, slot) in sess.slots.iter_mut().enumerate().take(4) {
                        slot.as_mut()
                            .unwrap()
                            .feed_events(&mask_ev(ev, s).to_string())
                            .unwrap();
                    }
                }
                while di < ref_g.legal_u8.len()
                    && (0..usize::from(ref_g.legal_u8[di]))
                        .any(|r| ref_g.actions_i8[(ao + r) * ACTION_WIDTH] == ACTION_PASS as i8)
                {
                    verify_one(&mut sess, &mut di, &mut ao);
                }
                idx = end;
                continue;
            }
            let is_draw = matches!(ty, "dahai" | "ankan" | "kakan")
                || (ty == "hora" && vals[idx].get("actor") == vals[idx].get("target"))
                || (ty == "ryukyoku"
                    && di < ref_g.legal_u8.len()
                    && usize::from(ref_g.chosen_u8[di]) < usize::from(ref_g.legal_u8[di])
                    && ref_g.actions_i8[(ao + usize::from(ref_g.chosen_u8[di])) * ACTION_WIDTH]
                        == ACTION_KYUUSHU as i8);
            if is_draw && di < ref_g.legal_u8.len() {
                verify_one(&mut sess, &mut di, &mut ao);
            }
            let mut end = idx + 1;
            if ty == "dahai" {
                while end < vals.len()
                    && vals[end].get("type").and_then(Value::as_str) == Some("dora")
                {
                    end += 1;
                }
            }
            for ev in vals.iter().take(end).skip(idx) {
                for (s, slot) in sess.slots.iter_mut().enumerate().take(4) {
                    slot.as_mut()
                        .unwrap()
                        .feed_events(&mask_ev(ev, s).to_string())
                        .unwrap();
                }
            }
            if ty == "dahai" || ty == "kakan" {
                while di < ref_g.legal_u8.len()
                    && (0..usize::from(ref_g.legal_u8[di]))
                        .any(|r| ref_g.actions_i8[(ao + r) * ACTION_WIDTH] == ACTION_PASS as i8)
                {
                    verify_one(&mut sess, &mut di, &mut ao);
                }
            }
            idx = end;
        }
        assert_eq!(di, ref_g.legal_u8.len());
        (di, n_fused_riichi)
    }

    #[test]
    fn live_session_v71_zero_leakage_fused_riichi_and_houou_parity() {
        // 1. Zero-leakage invariance in v7.1 [39, 64] tokens & fused actions.
        let mut sm = H3MjaiSession::new_v71(None).expect("v71 session");
        let mut sr = H3MjaiSession::new_v71(None).expect("v71 session");
        sm.reset_game(0, 0).unwrap();
        sr.reset_game(0, 0).unwrap();
        let raw_ev = concat!(
            r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"#,
            r#""scores":[25000,25000,25000,25000],"dora_marker":"1m","#,
            r#""tehais":[["1m","2m","3m","4m","5mr","6m","1p","2p","3p","7s","8s","9s","E"],"#,
            r#"["1s","1s","2s","2s","3s","3s","4s","4s","5s","5s","6s","6s","P"],"#,
            r#"["7m","7m","8m","8m","9m","9m","4p","4p","5p","5p","6p","6p","F"],"#,
            r#"["1p","1p","2p","2p","3p","3p","7p","7p","8p","8p","9p","9p","C"]]},"#,
            r#"{"type":"tsumo","actor":0,"pai":"N"}]"#
        );
        let arr: Vec<Value> = serde_json::from_str(raw_ev).unwrap();
        let masked_ev =
            serde_json::to_string(&arr.iter().map(|v| mask_ev(v, 0)).collect::<Vec<_>>()).unwrap();
        let e_masked = sm.encode(0, &masked_ev).unwrap();
        let e_raw = sr.encode(0, raw_ev).unwrap();
        assert_eq!(e_masked.tokens_bf16.len(), TOKEN_ELEMS_V71);
        assert_eq!(
            e_masked.tokens_bf16, e_raw.tokens_bf16,
            "v7.1 tokens must have zero hidden-hand leakage"
        );
        assert_eq!(
            e_masked.actions_i8, e_raw.actions_i8,
            "v7.1 actions must have zero hidden-hand leakage"
        );
        assert!(
            e_masked
                .action_ids
                .contains(&(ACTION_RIICHI_TSUMOGIRI as u8))
        );
        assert!(
            e_masked
                .action_ids
                .contains(&((ACTION_RIICHI_DISCARD_FIRST + 27) as u8))
        );
        assert!(!e_masked.action_ids.contains(&(ACTION_RIICHI as u8)));

        // 2. Fused Riichi tedashi roundtrip (87 + 27 -> reach -> lc==1 auto-dahai E, tsumogiri:false).
        assert_eq!(
            sm.format_action(0, (ACTION_RIICHI_DISCARD_FIRST + 27) as u8)
                .unwrap(),
            r#"{"type":"reach","actor":0}"#
        );
        let step2 = sm.encode(0, r#"[{"type":"reach","actor":0}]"#).unwrap();
        assert_eq!(step2.legal_count, 1);
        assert_eq!(step2.action_ids, vec![27]);
        assert_eq!(
            sm.format_action(0, 27).unwrap(),
            r#"{"type":"dahai","actor":0,"pai":"E","tsumogiri":false}"#
        );

        // 3. Fused Riichi tsumogiri roundtrip (124 -> reach -> lc==1 auto-dahai N, tsumogiri:true).
        assert_eq!(
            sr.format_action(0, ACTION_RIICHI_TSUMOGIRI as u8).unwrap(),
            r#"{"type":"reach","actor":0}"#
        );
        let step2_tg = sr.encode(0, r#"[{"type":"reach","actor":0}]"#).unwrap();
        assert_eq!(step2_tg.legal_count, 1);
        assert_eq!(step2_tg.action_ids, vec![ACTION_TSUMOGIRI as u8]);
        assert_eq!(
            sr.format_action(0, ACTION_TSUMOGIRI as u8).unwrap(),
            r#"{"type":"dahai","actor":0,"pai":"N","tsumogiri":true}"#
        );

        // 4. Bit-exact parity against replay_v71 on real Tenhou Houou 2025 games!
        let houou = Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
        if houou.is_dir() {
            let mut n_ok = 0usize;
            let mut total_riichi = 0usize;
            for ent in std::fs::read_dir(houou).unwrap().flatten() {
                let p = ent.path();
                if !p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")) {
                    continue;
                }
                let raw = read_mjai_file(&p).unwrap();
                if crate::replay_v71::replay_mjai_jsonl_v71(&raw, None).is_ok() {
                    let (decs, nr) = check_replay_equiv_v71(&raw);
                    assert!(decs > 50, "real Houou v7.1 parity decisions");
                    total_riichi += nr;
                    n_ok += 1;
                    if n_ok >= 3 {
                        break;
                    }
                }
            }
            assert!(n_ok >= 1, "expected >= 1 real Houou game tested in v7.1");
            assert!(
                total_riichi >= 1,
                "expected >= 1 fused Riichi turn tested in real Houou games"
            );
        }
    }

    #[test]
    fn live_session_v71_oorasu_meta_ron_and_tsumo_exact_scores() {
        let mut s = H3MjaiSession::new_v71(None).expect("v71 session");
        s.reset_game(0, 1).unwrap();
        // South 4 (round_index=7), seat 1 non-dealer with open tanyao/pinfu/dora Ron (30fu 2han = 2000).
        let evs = concat!(
            r#"[{"type":"start_kyoku","bakaze":"S","kyoku":4,"honba":1,"kyoutaku":1,"oya":3,"#,
            r#""scores":[31900,28000,20100,20000],"dora_marker":"1m","#,
            r#""tehais":[["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
            r#"["2m","3m","4m","2p","3p","4p","6p","7p","8p","2s","3s","5s","5s"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},"#,
            r#"{"type":"tsumo","actor":0,"pai":"?"},{"type":"dahai","actor":0,"pai":"4s","tsumogiri":true}]"#
        );
        let enc = s.encode(0, evs).unwrap();
        assert!(enc.action_ids.contains(&(ACTION_RON as u8)));
        let m = s.oorasu_meta(0).unwrap();
        assert_eq!(m.valid, 1);
        assert_eq!(m.is_all_last, 1);
        assert_eq!(m.round_num, 7);
        assert_eq!(m.seat, 1);
        assert_eq!(m.dealer, 3);
        assert_eq!(m.honba, 1);
        assert_eq!(m.kyotaku, 1);
        assert_eq!(m.can_ron, 1);
        assert_eq!(m.can_tsumo, 0);
        assert_eq!(m.ron_target_seat, 0);
        // Tanyao (1) + Pinfu (1) + Sanshoku (2) + Dora 2m (1) = 5 han (Mangan) = 8000 pts (excl. honba/kyotaku); +1 ura -> Haneman = 12000!
        assert_eq!(m.ron_pts, 8000);
        assert_eq!(m.ron_pts_ura1, 12000);
        assert_eq!(m.scores4, [31900, 28000, 20100, 20000]);

        // Tsumo exact basic_pts test (after seat 1's first discard so Chihou does not fire):
        // Menzen Tsumo (1) + Tanyao (1) + Pinfu (1) + Sanshoku (2) + Dora 2m (1) = 6 han -> Haneman (basic=3000 -> 3000/6000).
        s.reset_game(1, 1).unwrap();
        let evs_tsumo = concat!(
            r#"[{"type":"start_kyoku","bakaze":"S","kyoku":4,"honba":1,"kyoutaku":0,"oya":3,"#,
            r#""scores":[31900,28000,20100,20000],"dora_marker":"1m","#,
            r#""tehais":[["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
            r#"["2m","3m","4m","2p","3p","4p","6p","7p","8p","2s","3s","5s","5s"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},"#,
            r#"{"type":"tsumo","actor":1,"pai":"9p"},{"type":"dahai","actor":1,"pai":"9p","tsumogiri":true},"#,
            r#"{"type":"tsumo","actor":1,"pai":"4s"}]"#
        );
        let enc_t = s.encode(1, evs_tsumo).unwrap();
        assert!(enc_t.action_ids.contains(&(ACTION_TSUMO as u8)));
        let mt = s.oorasu_meta(1).unwrap();
        assert_eq!(mt.can_tsumo, 1);
        assert_eq!(mt.win_yakuman, 0);
        assert_eq!(mt.tsumo_basic_pts, 3000);
        assert_eq!(mt.tsumo_basic_ura1, 3000);
    }

    #[test]
    fn kokushi_ankan_chankan_defers_kan_mutation_and_avoids_false_furiten() {
        let mut s = H3MjaiSession::new_v71(None).expect("v71 session");
        s.reset_game(0, 0).unwrap();
        // Seat 0 holds 12 distinct yaochuu + pair of 1m (waiting on C for Kokushi) and is in
        // Riichi + Ippatsu; seat 1 declares Ankan on C.
        let setup = concat!(
            r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"#,
            r#""scores":[25000,25000,25000,25000],"dora_marker":"2m","#,
            r#""tehais":[["1m","1m","9m","1p","9p","1s","9s","E","S","W","N","P","F"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},"#,
            r#"{"type":"tsumo","actor":0,"pai":"5m"},"#,
            r#"{"type":"reach","actor":0},"#,
            r#"{"type":"dahai","actor":0,"pai":"5m","tsumogiri":true},"#,
            r#"{"type":"reach_accepted","actor":0},"#,
            r#"{"type":"tsumo","actor":1,"pai":"?"},"#,
            r#"{"type":"ankan","actor":1,"consumed":["C","C","C","C"]}]"#
        );
        s.feed(0, setup).unwrap();
        let pub_pre = s.public_state(0).unwrap();
        assert_eq!(
            pub_pre.n_kan[1], 0,
            "n_kan must defer until Chankan settles"
        );
        assert_eq!(
            pub_pre.is_after_kan, 0,
            "is_after_kan must stay 0 before settle"
        );
        assert_eq!(
            pub_pre.ippatsu[0], 1,
            "ippatsu must stay intact during Chankan window"
        );
        assert_eq!(pub_pre.is_chankan, 1);

        // Case 1: Host disallows Kokushi Ankan Chankan and sends rinshan Tsumo directly without
        // querying encode() -> kan state commits cleanly, and Hero MUST NOT get false furiten!
        s.feed(0, r#"[{"type":"tsumo","actor":1,"pai":"?"}]"#)
            .unwrap();
        let pub_post = s.public_state(0).unwrap();
        assert_eq!(pub_post.n_kan[1], 1);
        assert_eq!(pub_post.is_after_kan, 1);
        assert_eq!(pub_post.ippatsu[0], 0);
        assert_eq!(
            pub_post.furiten_by_pass[0], 0,
            "unprompted host disallowing Kokushi Ankan Chankan must NOT trigger furiten_by_pass"
        );

        // Case 2: Host DOES allow Kokushi Ankan Chankan -> encode() offers Ron + Pass, and
        // passing DOES trigger furiten_by_pass while committing kan state on rinshan Tsumo.
        s.reset_game(1, 0).unwrap();
        let enc = s.encode(1, setup).unwrap();
        assert!(enc.action_ids.contains(&(ACTION_RON as u8)));
        assert!(enc.action_ids.contains(&(ACTION_PASS as u8)));
        let pub_mid = s.public_state(1).unwrap();
        assert_eq!(pub_mid.n_kan[1], 0);
        assert_eq!(pub_mid.is_after_kan, 0);
        assert_eq!(pub_mid.ippatsu[0], 1);
        s.feed(1, r#"[{"type":"tsumo","actor":1,"pai":"?"}]"#)
            .unwrap();
        let pub_pass = s.public_state(1).unwrap();
        assert_eq!(pub_pass.n_kan[1], 1);
        assert_eq!(pub_pass.furiten_by_pass[0], 1);

        // Case 3: Host prompts Hero and Hero Rons -> Hora settles with no furiten & no kan commit.
        s.reset_game(2, 0).unwrap();
        let enc_ron = s.encode(2, setup).unwrap();
        assert!(enc_ron.action_ids.contains(&(ACTION_RON as u8)));
        assert_eq!(
            s.format_action(2, ACTION_RON as u8).unwrap(),
            r#"{"type":"hora","actor":0,"target":1,"pai":"C"}"#
        );
        s.feed(2, r#"[{"type":"hora","actor":0,"target":1,"pai":"C"}]"#)
            .unwrap();
        let pub_ron = s.public_state(2).unwrap();
        assert_eq!(pub_ron.n_kan[1], 0);
        assert_eq!(pub_ron.furiten_by_pass[0], 0);
    }
}
