use super::constants::{KIND_ANKAN, TILE_FACES, TILE_WITH_RED, tile37_face};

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
    pub(super) fn rank_of_scores(&self) -> [u8; 4] {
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
}
