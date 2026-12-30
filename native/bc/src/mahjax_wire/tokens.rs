use super::constants::{POSITION_SCALE, SORT_POSITION_BASE};
use super::state::WireState;
use super::{
    ACTION_COUNT, ACTION_RIICHI, ACTION_TSUMO, ACTION_TSUMOGIRI, TILE_FACES, TILE_WITH_RED,
    TOKEN_ELEMS, TOKEN_WIDTH, f32_to_bf16, red_tile37_for_face, tile37_face, tile37_is_red,
};

impl WireState {
    /// Encode exact `mahjax_tokens.actor_tokens` `[39, 48]` straight into BF16 `u16` buffer.
    pub(crate) fn encode_tokens(
        &self,
        actor: u8,
        legal: &[bool; ACTION_COUNT],
        out_bf16: &mut [u16],
    ) {
        debug_assert_eq!(out_bf16.len(), TOKEN_ELEMS);
        let mut buf = [0.0f32; TOKEN_ELEMS];
        let a_us = usize::from(actor);

        let is_discard_node = legal[..TILE_WITH_RED].iter().any(|&x| x) || legal[ACTION_TSUMOGIRI];
        let holds_draw = is_discard_node || legal[ACTION_TSUMO];
        let drawn_present =
            holds_draw && self.last_draw >= 0 && (self.last_draw as usize) < TILE_WITH_RED;
        let drawn_face: i32 = if drawn_present {
            i32::from(tile37_face(self.last_draw as u8))
        } else {
            -1
        };
        let drawn_red = drawn_present && tile37_is_red(self.last_draw as u8);

        // Collect public copy records grouped by tile face (0..34).
        #[derive(Clone, Copy)]
        struct PubRec {
            sort_key: i64,
            origin: u8,
            owner_abs: u8,
            source_abs: u8,
            exposure: u16,
            call_pos: u16,
            red: bool,
            drawn: bool,
            kind: u8,
        }

        let mut pub_recs: [[PubRec; 8]; TILE_FACES] = [[PubRec {
            sort_key: i64::MAX,
            origin: 0,
            owner_abs: 4,
            source_abs: 4,
            exposure: 0,
            call_pos: 0,
            red: false,
            drawn: false,
            kind: 0,
        }; 8]; TILE_FACES];
        let mut pub_len = [0usize; TILE_FACES];
        let mut pub_count = [0u8; TILE_FACES];
        let mut pub_red = [0u8; TILE_FACES];

        let mut push_pub = |face: usize, rec: PubRec| {
            pub_count[face] += 1;
            if rec.red {
                pub_red[face] += 1;
            }
            let len = pub_len[face];
            if len < 8 {
                pub_recs[face][len] = rec;
                pub_len[face] = len + 1;
            }
        };

        let make_key = |exp: u16,
                        call: u16,
                        origin: u8,
                        owner_abs: u8,
                        src_abs: u8,
                        kind: u8,
                        drawn: bool,
                        red: bool|
         -> i64 {
            let mut k = i64::from(exp);
            k = k * SORT_POSITION_BASE + i64::from(call);
            k = k * 6 + i64::from(origin);
            k = k * 5 + i64::from(owner_abs);
            k = k * 5 + i64::from(src_abs);
            k = k * 14 + i64::from(kind);
            k = k * 2 + i64::from(drawn);
            k = k * 2 + i64::from(red);
            k
        };

        // 1. Open (unclaimed) river discards & riichi declaration markers
        let mut riichi_tile_present = [false; TILE_FACES];
        let mut riichi_called = [false; 4];
        for seat in 0..4u8 {
            let s = usize::from(seat);
            for r in &self.rivers[s][..self.river_len[s]] {
                let face = usize::from(tile37_face(r.tile37));
                if r.riichi && face < TILE_FACES {
                    riichi_tile_present[face] = true;
                    if r.gray {
                        riichi_called[s] = true;
                    }
                }
                if r.gray {
                    continue;
                }
                let red = tile37_is_red(r.tile37);
                let kind = if r.riichi {
                    3u8
                } else if r.tsumogiri {
                    2u8
                } else {
                    1u8
                };
                push_pub(
                    face,
                    PubRec {
                        sort_key: make_key(r.history_pos, 0, 3, seat, 4, kind, r.tsumogiri, red),
                        origin: 3,
                        owner_abs: seat,
                        source_abs: 4,
                        exposure: r.history_pos,
                        call_pos: 0,
                        red,
                        drawn: r.tsumogiri,
                        kind,
                    },
                );
            }
        }

        // 2. Public melds
        for seat in 0..4u8 {
            let s = usize::from(seat);
            for m in &self.melds[s][..self.meld_len[s]] {
                for slot in 0..usize::from(m.count) {
                    let face = usize::from(m.faces[slot]);
                    let is_called = m.called_slot >= 0 && slot == (m.called_slot as usize);
                    let exp = if is_called {
                        m.called_exposure
                    } else {
                        m.call_pos
                    };
                    let drawn = is_called && m.called_drawn;
                    let src_abs = if is_called { m.source_abs } else { 4 };
                    let red = m.red[slot];
                    push_pub(
                        face,
                        PubRec {
                            sort_key: make_key(
                                exp, m.call_pos, 4, seat, src_abs, m.kind, drawn, red,
                            ),
                            origin: 4,
                            owner_abs: seat,
                            source_abs: src_abs,
                            exposure: exp,
                            call_pos: m.call_pos,
                            red,
                            drawn,
                            kind: m.kind,
                        },
                    );
                }
            }
        }

        // 3. Revealed dora indicators
        let mut indicator_one_hot = [[false; 5]; TILE_FACES];
        for slot in 0..self.dora_len.min(5) {
            let t = self.dora[slot];
            if t >= 0 {
                let face = usize::from(tile37_face(t as u8));
                let red = tile37_is_red(t as u8);
                let exp = (slot + 1) as u16;
                indicator_one_hot[face][slot] = true;
                push_pub(
                    face,
                    PubRec {
                        sort_key: make_key(exp, 0, 5, 4, 4, 13, false, red),
                        origin: 5,
                        owner_abs: 4,
                        source_abs: 4,
                        exposure: exp,
                        call_pos: 0,
                        red,
                        drawn: false,
                        kind: 13,
                    },
                );
            }
        }

        // Write tile rows 0..34
        for face in 0..TILE_FACES {
            let base = face * TOKEN_WIDTH;
            let h = self.hand34[a_us][face];
            let own_red = red_tile37_for_face(face as u8)
                .is_some_and(|rt| self.hand_with_red[a_us][usize::from(rt)] > 0);
            let is_drawn_face = drawn_present && drawn_face == face as i32;

            buf[base] = f32::from(h);
            buf[base + 1] = f32::from(u8::from(own_red));
            buf[base + 2] = f32::from(u8::from(is_drawn_face));
            buf[base + 3] = f32::from(u8::from(is_drawn_face && drawn_red));
            buf[base + 4] = f32::from(pub_count[face]);
            buf[base + 5] = f32::from(pub_red[face]);
            for slot in 0..5 {
                if indicator_one_hot[face][slot] {
                    buf[base + 6 + slot] = 1.0;
                }
            }

            let h_clamped = usize::from(h.min(4));
            let has_concealed_red = own_red
                && if is_drawn_face {
                    !drawn_red && h_clamped >= 2
                } else {
                    h_clamped >= 1
                };
            let concealed_red_slot = if is_drawn_face {
                h_clamped.saturating_sub(2)
            } else {
                h_clamped.saturating_sub(1)
            };

            // Sort public copies for this face
            let plen = pub_len[face];
            if plen > 1 {
                pub_recs[face][..plen].sort_unstable_by_key(|r| r.sort_key);
            }

            for slot in 0..4 {
                let rbase = base + 11 + slot * 9;
                if slot < h_clamped {
                    let is_drawn_slot = is_drawn_face && slot == h_clamped - 1;
                    let is_red_slot = (is_drawn_slot && own_red && drawn_red)
                        || (has_concealed_red && slot == concealed_red_slot);
                    buf[rbase] = 1.0;
                    buf[rbase + 1] = if is_drawn_slot { 2.0 } else { 1.0 };
                    buf[rbase + 2] = 0.0; // relative self
                    buf[rbase + 3] = 4.0; // source absent
                    buf[rbase + 4] = 0.0;
                    buf[rbase + 5] = 0.0;
                    buf[rbase + 6] = f32::from(u8::from(is_red_slot));
                    buf[rbase + 7] = f32::from(u8::from(is_drawn_slot));
                    buf[rbase + 8] = 0.0;
                } else {
                    let p_idx = slot - h_clamped;
                    if p_idx < plen {
                        let rec = pub_recs[face][p_idx];
                        let owner_rel = if rec.owner_abs < 4 {
                            (rec.owner_abs + 4 - actor) % 4
                        } else {
                            4
                        };
                        let source_rel = if rec.source_abs < 4 {
                            (rec.source_abs + 4 - actor) % 4
                        } else {
                            4
                        };
                        buf[rbase] = 1.0;
                        buf[rbase + 1] = f32::from(rec.origin);
                        buf[rbase + 2] = f32::from(owner_rel);
                        buf[rbase + 3] = f32::from(source_rel);
                        buf[rbase + 4] = if rec.exposure > 0 {
                            f32::from(rec.exposure) / POSITION_SCALE
                        } else {
                            0.0
                        };
                        buf[rbase + 5] = if rec.call_pos > 0 {
                            f32::from(rec.call_pos) / POSITION_SCALE
                        } else {
                            0.0
                        };
                        buf[rbase + 6] = f32::from(u8::from(rec.red));
                        buf[rbase + 7] = f32::from(u8::from(rec.drawn));
                        buf[rbase + 8] = f32::from(rec.kind);
                    }
                }
            }
            buf[base + 47] = f32::from(u8::from(riichi_tile_present[face]));
        }

        // Seat rows 34..38
        let round_wind = (self.round_index / 4) % 4;
        let ranks = self.rank_of_scores();
        let actor_furiten = self.furiten_by_discard[a_us] || self.furiten_by_pass[a_us];
        let furiten_ord: u8 = if actor_furiten {
            if self.riichi_accepted[a_us] { 2 } else { 1 }
        } else {
            0
        };

        for rel in 0..4u8 {
            let abs = (actor + rel) % 4;
            let s = usize::from(abs);
            let base = (TILE_FACES + usize::from(rel)) * TOKEN_WIDTH;
            let riichi_val = if self.riichi_accepted[s] {
                1.0f32
            } else if self.riichi_declared[s] {
                0.5f32
            } else {
                0.0f32
            };
            let pos = |raw: u16| -> f32 {
                if raw > 0 {
                    f32::from(raw) / POSITION_SCALE
                } else {
                    0.0
                }
            };
            buf[base] = 1.0;
            buf[base + 1] = f32::from(rel) / 3.0;
            buf[base + 2] = f32::from(self.seat_wind[s]) / 3.0;
            buf[base + 3] = f32::from(u8::from(self.dealer == abs));
            buf[base + 4] = self.scores[s] as f32 * (1.0f32 / 100_000.0f32);
            buf[base + 5] = f32::from(ranks[s] - 1) / 3.0;
            buf[base + 6] = riichi_val;
            buf[base + 7] = f32::from(u8::from(self.ippatsu[s]));
            buf[base + 8] = self.meld_len[s] as f32 / 4.0;
            buf[base + 9] = pos(self.last_public_pos[s]);
            buf[base + 10] = pos(self.last_discard_pos[s]);
            buf[base + 11] = pos(self.last_call_pos[s]);
            buf[base + 12] = pos(self.riichi_declared_pos[s]);
            buf[base + 13] = f32::from(self.init_wind[s]) / 3.0;
            buf[base + 14] = f32::from(u8::from(self.current_player == abs));
            if rel == 0 {
                buf[base + 15] = f32::from(furiten_ord) / 3.0;
                buf[base + 16] = f32::from(u8::from(legal[ACTION_TSUMO]));
                buf[base + 17] = f32::from(u8::from(legal[ACTION_RIICHI]));
            }
            buf[base + 18] = f32::from((self.dealer + 4 - abs) % 4) / 3.0;
            buf[base + 19] = f32::from((self.seat_wind[s] + 4 - round_wind) % 4) / 3.0;
            buf[base + 20] = f32::from(u8::from(riichi_called[s]));
        }

        // Match row 38
        let mbase = (TILE_FACES + 4) * TOKEN_WIDTH;
        let phase: u8 = if is_discard_node || legal[ACTION_TSUMO] {
            1
        } else if self.kan_declared {
            3
        } else {
            2
        };
        let best = self.scores.iter().copied().max().unwrap_or(0);
        let worst = self.scores.iter().copied().min().unwrap_or(0);
        buf[mbase] = 1.0;
        buf[mbase + 1] = f32::from(round_wind) / 3.0;
        buf[mbase + 2] = f32::from((self.round_index % 4) + 1) / 16.0;
        buf[mbase + 3] = f32::from(self.honba) / 8.0;
        buf[mbase + 4] = f32::from(self.kyotaku) / 4.0;
        buf[mbase + 5] = f32::from((self.dealer + 4 - actor) % 4) / 3.0;
        buf[mbase + 6] = f32::from(self.live_wall) / 70.0;
        buf[mbase + 7] = f32::from(self.total_kans()) / 4.0;
        buf[mbase + 8] = f32::from(phase) / 5.0;
        buf[mbase + 9] = f32::from(u8::from(self.dealer == actor));
        buf[mbase + 10] = f32::from(self.seat_wind[a_us]) / 3.0;
        buf[mbase + 11] = f32::from(self.round_index) / 16.0;
        buf[mbase + 12] = (best - worst) as f32 * (1.0f32 / 100_000.0f32);
        buf[mbase + 13] = self.scores[a_us] as f32 * (1.0f32 / 100_000.0f32);
        buf[mbase + 14] = f32::from(ranks[a_us] - 1) / 3.0;
        buf[mbase + 15] = f32::from((self.current_player + 4 - actor) % 4) / 3.0;

        for (dst, &src) in out_bf16.iter_mut().zip(&buf) {
            *dst = f32_to_bf16(src);
        }
    }
}
