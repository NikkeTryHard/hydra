//! Exact 1:1 Rust port of Hydra3's MahJax token and legal-action wire
//! (`python/hydra3/mahjax_tokens.py` + `python/hydra3/mahjax_actions.py`).
//!
//! Emits BF16 `[39, 48]` actor tokens and dense INT32 `[K, 16]` legal action
//! descriptors directly from stack-allocated hand/river/meld state so BC
//! checkpoints transfer to MahJax PPO with zero wire mismatch.

pub(crate) const TILE_FACES: usize = 34;
pub(crate) const TILE_WITH_RED: usize = 37;
pub(crate) const ACTION_COUNT: usize = 87;
pub(crate) const TOKEN_COUNT: usize = 39;
pub(crate) const TOKEN_WIDTH: usize = 48;
pub(crate) const TOKEN_ELEMS: usize = TOKEN_COUNT * TOKEN_WIDTH;
pub(crate) const ACTION_WIDTH: usize = 16;

pub(crate) const ACTION_TSUMOGIRI: usize = 71;
pub(crate) const ACTION_RIICHI: usize = 72;
pub(crate) const ACTION_TSUMO: usize = 73;
pub(crate) const ACTION_RON: usize = 74;
pub(crate) const ACTION_PON: usize = 75;
pub(crate) const ACTION_PON_RED: usize = 76;
pub(crate) const ACTION_OPEN_KAN: usize = 77;
pub(crate) const ACTION_CHI_L: usize = 78;
pub(crate) const ACTION_CHI_L_RED: usize = 79;
pub(crate) const ACTION_CHI_M: usize = 80;
pub(crate) const ACTION_CHI_M_RED: usize = 81;
pub(crate) const ACTION_CHI_R: usize = 82;
pub(crate) const ACTION_CHI_R_RED: usize = 83;
pub(crate) const ACTION_PASS: usize = 84;
pub(crate) const ACTION_KYUUSHU: usize = 85;

pub(crate) const KIND_PASS: i32 = 0;
pub(crate) const KIND_DISCARD: i32 = 1;
pub(crate) const KIND_TSUMOGIRI: i32 = 2;
pub(crate) const KIND_RIICHI_DISCARD: i32 = 3;
pub(crate) const KIND_CHI: i32 = 4;
pub(crate) const KIND_PON: i32 = 5;
pub(crate) const KIND_DAIMINKAN: i32 = 6;
pub(crate) const KIND_ANKAN: i32 = 7;
pub(crate) const KIND_KAKAN: i32 = 8;
pub(crate) const KIND_RON: i32 = 9;
pub(crate) const KIND_TSUMO: i32 = 10;
pub(crate) const KIND_ABORT_NINE_TERMINALS: i32 = 11;
pub(crate) const KIND_ACCEPT_ABORTIVE_DRAW: i32 = 12;

pub(crate) const SOURCE_ABSENT: i32 = 4;
const POSITION_SCALE: f32 = 201.0;
const SORT_POSITION_BASE: i64 = 202;

const CHI_FIRST_OFFSET: [i32; 6] = [1, 1, -1, -1, -2, -2];
const CHI_SECOND_OFFSET: [i32; 6] = [2, 2, 1, 1, -1, -1];
const CHI_RED_ACTION: [bool; 6] = [false, true, false, true, false, true];

#[inline]
pub(crate) fn tile37_face(tile37: u8) -> u8 {
    match tile37 {
        34 => 4,
        35 => 13,
        36 => 22,
        t => t,
    }
}

#[inline]
pub(crate) fn tile37_is_red(tile37: u8) -> bool {
    (34..37).contains(&tile37)
}

#[inline]
pub(crate) fn is_five_face(face: u8) -> bool {
    face == 4 || face == 13 || face == 22
}

#[inline]
pub(crate) fn red_tile37_for_face(face: u8) -> Option<u8> {
    match face {
        4 => Some(34),
        13 => Some(35),
        22 => Some(36),
        _ => None,
    }
}

#[inline]
pub(crate) fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding = 0x7FFF_u32.wrapping_add((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

#[derive(Clone, Copy, Default)]
pub(crate) struct RiverTile {
    pub tile37: u8,
    pub history_pos: u16,
    pub tsumogiri: bool,
    pub riichi: bool,
    pub gray: bool,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct WireMeld {
    pub kind: u8,             // 4=chi, 5=pon, 6=daiminkan, 7=ankan, 8=kakan
    pub faces: [u8; 4],       // face 0..33 per slot
    pub red: [bool; 4],       // red flag per slot
    pub count: u8,            // 3 or 4
    pub called_slot: i8,      // -1 for ankan, else 0..3
    pub source_abs: u8,       // 0..3 or 4 absent
    pub call_pos: u16,        // history position of call (or kakan upgrade)
    pub called_exposure: u16, // discard history position of called copy
    pub called_drawn: bool,   // whether called discard was tsumogiri
}

#[derive(Clone)]
pub(crate) struct WireState {
    pub hand_with_red: [[u8; TILE_WITH_RED]; 4],
    pub hand34: [[u8; TILE_FACES]; 4],
    pub rivers: [[RiverTile; 32]; 4],
    pub river_len: [usize; 4],
    pub melds: [[WireMeld; 4]; 4],
    pub meld_len: [usize; 4],
    pub pon_count: [[u8; TILE_FACES]; 4],
    pub dora: [i8; 5],
    pub dora_len: usize,
    pub pending_dora: [i8; 5],
    pub pending_dora_len: usize,
    pub defer_kan_dora: u8,
    pub reveal_kan_dora: u8,
    pub scores: [i32; 4],
    pub init_wind: [u8; 4],
    pub seat_wind: [u8; 4],
    pub riichi_declared: [bool; 4],
    pub riichi_accepted: [bool; 4],
    pub double_riichi: [bool; 4],
    pub ippatsu: [bool; 4],
    pub furiten_by_discard: [bool; 4],
    pub furiten_by_pass: [bool; 4],
    pub n_kan: [u8; 4],
    pub last_public_pos: [u16; 4],
    pub last_discard_pos: [u16; 4],
    pub last_call_pos: [u16; 4],
    pub riichi_declared_pos: [u16; 4],
    pub history_pos: u16,
    pub round_index: u8,
    pub dealer: u8,
    pub honba: u8,
    pub kyotaku: u8,
    pub live_wall: u8,
    pub current_player: u8,
    pub last_draw: i8,
    pub last_player: i8,
    pub target_tile: i8,
    pub kan_declared: bool,
    pub is_after_kan: bool,
    pub is_first_turn: bool,
    pub any_calls: bool,
    pub forbidden_discards: [u64; 4], // bitmask over 0..34
}

impl WireState {
    pub(crate) fn new_round(
        round_index: u8,
        dealer: u8,
        honba: u8,
        kyotaku: u8,
        scores: [i32; 4],
        dora0: u8,
        init_wind: [u8; 4],
    ) -> Self {
        let mut seat_wind = [0u8; 4];
        for (seat, wind) in seat_wind.iter_mut().enumerate() {
            *wind = ((seat + 4 - usize::from(dealer)) % 4) as u8;
        }
        let mut dora = [-1i8; 5];
        dora[0] = dora0 as i8;
        Self {
            hand_with_red: [[0; TILE_WITH_RED]; 4],
            hand34: [[0; TILE_FACES]; 4],
            rivers: [[RiverTile::default(); 32]; 4],
            river_len: [0; 4],
            melds: [[WireMeld::default(); 4]; 4],
            meld_len: [0; 4],
            pon_count: [[0; TILE_FACES]; 4],
            dora,
            dora_len: 1,
            pending_dora: [-1; 5],
            pending_dora_len: 0,
            defer_kan_dora: 0,
            reveal_kan_dora: 0,
            scores,
            init_wind,
            seat_wind,
            riichi_declared: [false; 4],
            riichi_accepted: [false; 4],
            double_riichi: [false; 4],
            ippatsu: [false; 4],
            furiten_by_discard: [false; 4],
            furiten_by_pass: [false; 4],
            n_kan: [0; 4],
            last_public_pos: [0; 4],
            last_discard_pos: [0; 4],
            last_call_pos: [0; 4],
            riichi_declared_pos: [0; 4],
            history_pos: 0,
            round_index,
            dealer,
            honba,
            kyotaku,
            live_wall: 70,
            current_player: dealer,
            last_draw: -1,
            last_player: -1,
            target_tile: -1,
            kan_declared: false,
            is_after_kan: false,
            is_first_turn: true,
            any_calls: false,
            forbidden_discards: [0; 4],
        }
    }

    #[inline]
    pub(crate) fn add_tile(&mut self, seat: usize, tile37: u8) {
        self.hand_with_red[seat][usize::from(tile37)] += 1;
        self.hand34[seat][usize::from(tile37_face(tile37))] += 1;
    }

    #[inline]
    pub(crate) fn remove_tile(&mut self, seat: usize, tile37: u8) -> bool {
        let t = usize::from(tile37);
        let f = usize::from(tile37_face(tile37));
        if self.hand_with_red[seat][t] == 0 || self.hand34[seat][f] == 0 {
            return false;
        }
        self.hand_with_red[seat][t] -= 1;
        self.hand34[seat][f] -= 1;
        true
    }

    #[inline]
    pub(crate) fn total_kans(&self) -> u8 {
        self.n_kan[0] + self.n_kan[1] + self.n_kan[2] + self.n_kan[3]
    }

    #[inline]
    pub(crate) fn is_concealed(&self, seat: usize) -> bool {
        self.melds[seat][..self.meld_len[seat]]
            .iter()
            .all(|m| m.kind == KIND_ANKAN as u8)
    }

    #[inline]
    pub(crate) fn flush_pending_dora(&mut self) {
        for idx in 0..self.pending_dora_len {
            let d = self.pending_dora[idx];
            if d >= 0 && self.dora_len < 5 {
                self.dora[self.dora_len] = d;
                self.dora_len += 1;
            }
        }
        self.pending_dora_len = 0;
        self.reveal_kan_dora = self.reveal_kan_dora.saturating_add(self.defer_kan_dora);
        self.defer_kan_dora = 0;
    }

    #[inline]
    pub(crate) fn next_history_pos(&mut self) -> u16 {
        self.history_pos = self.history_pos.saturating_add(1);
        self.history_pos
    }

    #[inline]
    fn rank_of_scores(&self) -> [u8; 4] {
        let mut ranks = [1u8; 4];
        for i in 0..4 {
            let mut better = 0u8;
            for j in 0..4 {
                if self.scores[j] > self.scores[i]
                    || (self.scores[j] == self.scores[i] && self.init_wind[j] < self.init_wind[i])
                {
                    better += 1;
                }
            }
            ranks[i] = better + 1;
        }
        ranks
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_tokens_wraps_round_wind_for_round_index_ge_16() {
        let legal = [false; ACTION_COUNT];
        let mut out_r0 = [0u16; TOKEN_ELEMS];
        let st_r0 = WireState::new_round(0, 0, 0, 0, [25_000; 4], 0, [0, 1, 2, 3]);
        st_r0.encode_tokens(0, &legal, &mut out_r0);

        for round_index in [16u8, 20, 24, 255] {
            let st = WireState::new_round(round_index, 0, 0, 0, [25_000; 4], 0, [0, 1, 2, 3]);
            let mut out = [0u16; TOKEN_ELEMS];
            st.encode_tokens(0, &legal, &mut out);
            let rw = (round_index / 4) % 4;
            let mbase = (TILE_FACES + 4) * TOKEN_WIDTH;
            assert_eq!(
                out[mbase + 1],
                f32_to_bf16(f32::from(rw) / 3.0),
                "round_index={round_index} match round_wind mismatch"
            );
            for (rel, &seat_wind) in st.seat_wind.iter().enumerate() {
                let sbase = (TILE_FACES + rel) * TOKEN_WIDTH;
                let expected = f32_to_bf16(f32::from((seat_wind + 4 - rw) % 4) / 3.0);
                assert_eq!(
                    out[sbase + 19],
                    expected,
                    "round_index={round_index} seat rel={rel} col 19 mismatch"
                );
            }
            if round_index == 16 {
                assert_eq!(out[mbase + 1], out_r0[mbase + 1]);
                for rel in 0..4usize {
                    let sbase = (TILE_FACES + rel) * TOKEN_WIDTH;
                    assert_eq!(out[sbase + 19], out_r0[sbase + 19]);
                }
            }
        }
    }
}
