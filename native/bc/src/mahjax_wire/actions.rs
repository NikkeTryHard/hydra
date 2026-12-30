use super::constants::{CHI_FIRST_OFFSET, CHI_RED_ACTION, CHI_SECOND_OFFSET};
use super::state::WireState;
use super::{
    ACTION_CHI_L, ACTION_CHI_R_RED, ACTION_COUNT, ACTION_KYUUSHU, ACTION_OPEN_KAN, ACTION_PASS,
    ACTION_PON, ACTION_PON_RED, ACTION_RIICHI, ACTION_RON, ACTION_TSUMO, ACTION_TSUMOGIRI,
    KIND_ABORT_NINE_TERMINALS, KIND_ACCEPT_ABORTIVE_DRAW, KIND_ANKAN, KIND_CHI, KIND_DAIMINKAN,
    KIND_DISCARD, KIND_KAKAN, KIND_PASS, KIND_PON, KIND_RIICHI_DISCARD, KIND_RON, KIND_TSUMO,
    KIND_TSUMOGIRI, SOURCE_ABSENT, TILE_FACES, TILE_WITH_RED, TOKEN_COUNT, is_five_face,
    red_tile37_for_face, tile37_face, tile37_is_red,
};

impl WireState {
    /// Encode exact `mahjax_actions.action_descriptors` packed for all legal actions `0..87`.
    /// Also return the number of final encoder tokens referenced by the critic and legal actions.
    pub(crate) fn encode_actions(
        &self,
        actor: u8,
        legal: &[bool; ACTION_COUNT],
        chosen_action: usize,
        out_actions: &mut Vec<i32>,
    ) -> Option<(usize, usize, u8)> {
        if chosen_action >= ACTION_COUNT || !legal[chosen_action] {
            return None;
        }
        let a_us = usize::from(actor);
        let hand = &self.hand_with_red[a_us];
        let riichi_discard_phase = self.riichi_declared[a_us];
        let offered_drawn = if self.last_player >= 0 {
            let src = self.last_player as usize;
            let len = self.river_len[src];
            if len > 0 {
                let last = self.rivers[src][len - 1];
                last.tsumogiri
            } else {
                false
            }
        } else {
            false
        };
        let target_u8 = self.target_tile.max(0) as u8;
        let target_face = if self.target_tile >= 0 {
            i32::from(tile37_face(target_u8))
        } else {
            -1
        };
        let target_red = self.target_tile >= 0 && tile37_is_red(target_u8);
        let last_draw_u8 = self.last_draw.max(0) as u8;

        let own_red = |face: i32| -> bool {
            if !(0..TILE_FACES as i32).contains(&face) {
                return false;
            }
            red_tile37_for_face(face as u8).is_some_and(|rt| hand[usize::from(rt)] > 0)
        };
        let own_black = |face: i32| -> u8 {
            if !(0..TILE_FACES as i32).contains(&face) {
                return 0;
            }
            hand[face as usize]
        };

        let mut legal_count = 0usize;
        let mut chosen_index = None;
        let mut readout = (1u64 << TILE_FACES) | (1u64 << (TOKEN_COUNT - 1)); // actor and match
        for (action, &is_legal) in legal.iter().enumerate() {
            if !is_legal {
                continue;
            }
            if action == chosen_action {
                chosen_index = Some(legal_count);
            }
            legal_count += 1;

            let hand_discard = action < TILE_WITH_RED;
            let tsumogiri = action == ACTION_TSUMOGIRI;
            let self_kan = (TILE_WITH_RED..ACTION_TSUMOGIRI).contains(&action);
            let kan_face = action.saturating_sub(TILE_WITH_RED);
            let riichi = action == ACTION_RIICHI;
            let tsumo = action == ACTION_TSUMO;
            let ron = action == ACTION_RON;
            let pon_action = action == ACTION_PON || action == ACTION_PON_RED;
            let open_kan = action == ACTION_OPEN_KAN;
            let chi = (ACTION_CHI_L..=ACTION_CHI_R_RED).contains(&action);
            let pass_action = action == ACTION_PASS;
            let kyuushu = action == ACTION_KYUUSHU;
            let claim = pon_action || open_kan || chi || ron;

            let has_pon = self_kan && self.pon_count[a_us][kan_face] > 0;
            let kakan = self_kan && has_pon;
            let ankan = self_kan && !has_pon;

            let kind = if hand_discard || tsumogiri {
                if riichi_discard_phase {
                    KIND_RIICHI_DISCARD
                } else if tsumogiri {
                    KIND_TSUMOGIRI
                } else {
                    KIND_DISCARD
                }
            } else if self_kan {
                if has_pon { KIND_KAKAN } else { KIND_ANKAN }
            } else if riichi {
                KIND_RIICHI_DISCARD
            } else if tsumo {
                KIND_TSUMO
            } else if ron {
                KIND_RON
            } else if pon_action {
                KIND_PON
            } else if open_kan {
                KIND_DAIMINKAN
            } else if chi {
                KIND_CHI
            } else if pass_action {
                KIND_PASS
            } else if kyuushu {
                KIND_ABORT_NINE_TERMINALS
            } else {
                KIND_ACCEPT_ABORTIVE_DRAW
            };

            let source = if claim && self.last_player >= 0 {
                ((self.last_player + 4 - i8::try_from(actor).unwrap_or(0)) % 4) as i32
            } else {
                SOURCE_ABSENT
            };

            let (primary_face, primary_red) = if hand_discard {
                (
                    i32::from(tile37_face(action as u8)),
                    tile37_is_red(action as u8),
                )
            } else if tsumogiri || tsumo {
                if self.last_draw >= 0 {
                    (
                        i32::from(tile37_face(last_draw_u8)),
                        tile37_is_red(last_draw_u8),
                    )
                } else {
                    (-1, false)
                }
            } else if kakan {
                let kf = kan_face as i32;
                let kr = is_five_face(kan_face as u8) && own_red(kf) && own_black(kf) == 0;
                (kf, kr)
            } else if claim {
                (target_face, target_red)
            } else {
                (-1, false)
            };

            let mut rem = [-1i32; 4];
            let mut rem_red = [0i32; 4];
            if hand_discard {
                rem[0] = i32::from(tile37_face(action as u8));
                rem_red[0] = i32::from(tile37_is_red(action as u8));
            } else if tsumogiri {
                rem[0] = if self.last_draw >= 0 {
                    i32::from(tile37_face(last_draw_u8))
                } else {
                    -1
                };
                rem_red[0] = i32::from(self.last_draw >= 0 && tile37_is_red(last_draw_u8));
            } else if kakan {
                let kf = kan_face as i32;
                rem[0] = kf;
                rem_red[0] =
                    i32::from(is_five_face(kan_face as u8) && own_red(kf) && own_black(kf) == 0);
            } else if ankan {
                let kf = kan_face as i32;
                rem = [kf, kf, kf, kf];
                rem_red[0] = i32::from(is_five_face(kan_face as u8) && own_red(kf));
            } else if chi {
                let slot = action - ACTION_CHI_L;
                let c0 = target_face + CHI_FIRST_OFFSET[slot];
                let c1 = target_face + CHI_SECOND_OFFSET[slot];
                let use_red = CHI_RED_ACTION[slot];
                rem[0] = c0;
                rem[1] = c1;
                rem_red[0] = i32::from(use_red && own_red(c0));
                rem_red[1] = i32::from(use_red && own_red(c1));
            } else if pon_action {
                rem[0] = target_face;
                rem[1] = target_face;
                rem_red[0] = i32::from(action == ACTION_PON_RED && own_red(target_face));
            } else if open_kan {
                rem[0] = target_face;
                rem[1] = target_face;
                rem[2] = target_face;
                rem_red[0] = i32::from(!target_red && own_red(target_face));
            }

            let claim_drawn = !(ron && self.kan_declared) && offered_drawn;
            let from_draw = tsumogiri || (claim && claim_drawn);
            let declares_riichi = kind == KIND_RIICHI_DISCARD;
            let claim_intent = matches!(kind, KIND_CHI | KIND_PON | KIND_DAIMINKAN | KIND_RON);

            if (0..SOURCE_ABSENT).contains(&source) {
                readout |= 1u64 << (TILE_FACES + source as usize);
            }
            for face in std::iter::once(primary_face).chain(rem) {
                if (0..TILE_FACES as i32).contains(&face) {
                    readout |= 1u64 << face;
                }
            }

            out_actions.extend_from_slice(&[
                action as i32,
                kind,
                source,
                primary_face,
                i32::from(primary_red),
                i32::from(from_draw),
                i32::from(declares_riichi),
                rem[0],
                rem[1],
                rem[2],
                rem[3],
                rem_red[0],
                rem_red[1],
                rem_red[2],
                rem_red[3],
                i32::from(claim_intent),
            ]);
        }
        chosen_index.map(|idx| (legal_count, idx, readout.count_ones() as u8))
    }
}
