use std::path::Path;

use super::EncodedDecision;
use super::protocol::LiveEvent;
use super::state::{
    H3MjaiOorasuMeta, H3MjaiPublicState, LiveGame, PendingResp, consume_call, push_meld,
};
use crate::mahjax_wire::{
    ACTION_COUNT, ACTION_RON, ACTION_TSUMOGIRI, KIND_ANKAN, KIND_CHI, KIND_DAIMINKAN, KIND_PON,
    RiverTile, WireMeld, WireState, red_tile37_for_face, tile37_face, tile37_is_red,
};
use crate::mahjax_wire_v71::ACTION_COUNT_V71;
use crate::replay::{
    apply_dora_event, draw_legal_mask, hand34_is_agari_with, parse_tile37, remove_tile_flex_five,
    response_legal_mask, update_discard_furiten,
};
use crate::shanten_v71::{ShantenTable, shanten_table};

impl LiveGame {
    pub(super) fn apply_event(&mut self, ev: LiveEvent) -> Result<(), String> {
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
}

pub struct H3MjaiSession {
    pub(super) slots: Vec<Option<LiveGame>>,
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
