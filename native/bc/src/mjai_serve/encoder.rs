use super::protocol::{CHI_OFF0, CHI_OFF1, CHI_RED, t37_str};
use super::state::{EncodedDecision, H3MjaiOorasuMeta, H3MjaiPublicState, LiveGame};
use crate::mahjax_wire::{
    ACTION_CHI_L, ACTION_CHI_R_RED, ACTION_COUNT, ACTION_KYUUSHU, ACTION_OPEN_KAN, ACTION_PASS,
    ACTION_PON, ACTION_PON_RED, ACTION_RIICHI, ACTION_RON, ACTION_TSUMO, ACTION_TSUMOGIRI,
    ACTION_WIDTH, KIND_PON, TILE_FACES, TILE_WITH_RED, TOKEN_ELEMS, red_tile37_for_face,
    tile37_face,
};
use crate::mahjax_wire_v71::{
    ACTION_COUNT_V71, ACTION_RIICHI_DISCARD_FIRST, ACTION_RIICHI_TSUMOGIRI, RuleFlagsV71,
    TOKEN_ELEMS_V71, encode_actions_v71, encode_tokens_v71, expand_legal_v71, prepare_v71,
};
use crate::replay::{draw_legal_mask, eval_win, response_legal_mask};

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

impl LiveGame {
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
