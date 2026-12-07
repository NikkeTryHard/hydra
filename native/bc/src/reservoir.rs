//! Rolling cross-game reservoir shuffle buffer and chunk builder for Hydra3 v7.1 BC streaming.
//!
//! Uses a fixed-index slab + `(active, free)` freelist so random swap-removal is O(1) (4-byte
//! index swap instead of 5 KB token memcpy) and per-slot `Vec<i8>` action buffers are reused in
//! place across refills with zero allocator thrashing once warmed up.

use super::mahjax_wire::{ACTION_WIDTH, TILE_FACES};
use super::mahjax_wire_v71::TOKEN_ELEMS_V71;

pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) const fn new(seed: u64) -> Self {
        Self(seed ^ 0xA076_1D64_78BD_642F)
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub(crate) fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0, "gen_range upper bound must be > 0");
        let u = upper as u64;
        let zone = u64::MAX - (u64::MAX % u);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % u) as usize;
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ReservoirDecisionMeta {
    pub legal_u8: u8,
    pub chosen_u8: u8,
    pub soft_target4: [f32; 4],
    pub final_rank_u8: u8,
    pub actor_weight_f32: f32,
    pub forced_u8: u8,
    pub b1_owner_u8: [u8; TILE_FACES],
    pub b2a_tenpai_u8: [u8; 3],
    pub b2b_waits_u64: [u64; 3],
    pub b3_delta_f32: f32,
    pub b3_outcome_u8: u8,
    #[cfg(test)]
    pub game_id: usize,
}

pub(crate) struct EncodedV71Chunk {
    pub tokens_bf16: Vec<u16>,
    pub actions_i8: Vec<i8>,
    pub offsets_u32: Vec<u32>,
    pub legal_u8: Vec<u8>,
    pub chosen_u8: Vec<u8>,
    pub soft_target4_f32: Vec<f32>,
    pub final_rank_u8: Vec<u8>,
    pub actor_weight_f32: Vec<f32>,
    pub forced_u8: Vec<u8>,
    pub b1_owner_u8: Vec<u8>,
    pub b2a_tenpai_u8: Vec<u8>,
    pub b2b_waits_u64: Vec<u64>,
    pub b3_delta_f32: Vec<f32>,
    pub b3_outcome_u8: Vec<u8>,
    pub games_consumed: usize,
    pub games_skipped: usize,
    pub next_game_cursor: usize,
    pub next_decision_offset: usize,
    #[cfg(test)]
    pub game_ids: Vec<usize>,
}

impl EncodedV71Chunk {
    pub(crate) fn with_capacity(chunk_decisions: usize, max_action_rows: usize) -> Self {
        Self {
            tokens_bf16: Vec::with_capacity(chunk_decisions * TOKEN_ELEMS_V71),
            actions_i8: Vec::with_capacity(max_action_rows * ACTION_WIDTH),
            offsets_u32: Vec::with_capacity(chunk_decisions),
            legal_u8: Vec::with_capacity(chunk_decisions),
            chosen_u8: Vec::with_capacity(chunk_decisions),
            soft_target4_f32: Vec::with_capacity(chunk_decisions * 4),
            final_rank_u8: Vec::with_capacity(chunk_decisions),
            actor_weight_f32: Vec::with_capacity(chunk_decisions),
            forced_u8: Vec::with_capacity(chunk_decisions),
            b1_owner_u8: Vec::with_capacity(chunk_decisions * TILE_FACES),
            b2a_tenpai_u8: Vec::with_capacity(chunk_decisions * 3),
            b2b_waits_u64: Vec::with_capacity(chunk_decisions * 3),
            b3_delta_f32: Vec::with_capacity(chunk_decisions),
            b3_outcome_u8: Vec::with_capacity(chunk_decisions),
            games_consumed: 0,
            games_skipped: 0,
            next_game_cursor: 0,
            next_decision_offset: 0,
            #[cfg(test)]
            game_ids: Vec::with_capacity(chunk_decisions),
        }
    }

    #[inline]
    pub(crate) fn decisions(&self) -> usize {
        self.legal_u8.len()
    }

    #[inline]
    pub(crate) fn action_rows(&self) -> usize {
        self.actions_i8.len() / ACTION_WIDTH
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.legal_u8.is_empty()
    }

    #[inline]
    pub(crate) fn push_decision(
        &mut self,
        tokens: &[u16],
        actions: &[i8],
        meta: &ReservoirDecisionMeta,
    ) {
        debug_assert_eq!(tokens.len(), TOKEN_ELEMS_V71, "token slice must be 2496 u16s");
        debug_assert_eq!(
            actions.len(),
            usize::from(meta.legal_u8) * ACTION_WIDTH,
            "actions slice length must match legal_u8 * 16"
        );
        let row_off = self.action_rows() as u32;
        self.tokens_bf16.extend_from_slice(tokens);
        self.actions_i8.extend_from_slice(actions);
        self.offsets_u32.push(row_off);
        self.legal_u8.push(meta.legal_u8);
        self.chosen_u8.push(meta.chosen_u8);
        self.soft_target4_f32.extend_from_slice(&meta.soft_target4);
        self.final_rank_u8.push(meta.final_rank_u8);
        self.actor_weight_f32.push(meta.actor_weight_f32);
        self.forced_u8.push(meta.forced_u8);
        self.b1_owner_u8.extend_from_slice(&meta.b1_owner_u8);
        self.b2a_tenpai_u8.extend_from_slice(&meta.b2a_tenpai_u8);
        self.b2b_waits_u64.extend_from_slice(&meta.b2b_waits_u64);
        self.b3_delta_f32.push(meta.b3_delta_f32);
        self.b3_outcome_u8.push(meta.b3_outcome_u8);
        #[cfg(test)]
        self.game_ids.push(meta.game_id);
    }
}

pub(crate) struct ReservoirV71 {
    capacity: usize,
    tokens_slab: Vec<u16>,
    actions_slots: Vec<Vec<i8>>,
    meta: Vec<ReservoirDecisionMeta>,
    active: Vec<u32>,
    free: Vec<u32>,
    rng: SplitMix64,
}

impl ReservoirV71 {
    pub(crate) fn new(capacity: usize, seed: u64) -> Self {
        let cap = capacity.max(1);
        let init_slots = cap.min(16_384);
        Self {
            capacity: cap,
            tokens_slab: Vec::with_capacity(init_slots * TOKEN_ELEMS_V71),
            actions_slots: Vec::with_capacity(init_slots),
            meta: Vec::with_capacity(init_slots),
            active: Vec::with_capacity(init_slots),
            free: Vec::with_capacity(init_slots),
            rng: SplitMix64::new(seed),
        }
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.active.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Inserts a single decision into a freed slot (zero realloc) or appends a new slab slot.
    pub(crate) fn push(&mut self, tokens: &[u16], actions: &[i8], meta: ReservoirDecisionMeta) {
        debug_assert_eq!(tokens.len(), TOKEN_ELEMS_V71, "token slice must be 2496 u16s");
        debug_assert_eq!(
            actions.len(),
            usize::from(meta.legal_u8) * ACTION_WIDTH,
            "actions length must match legal_u8 * 16"
        );
        if let Some(slot_u32) = self.free.pop() {
            let slot = slot_u32 as usize;
            let t_base = slot * TOKEN_ELEMS_V71;
            self.tokens_slab[t_base..t_base + TOKEN_ELEMS_V71].copy_from_slice(tokens);
            let act_buf = &mut self.actions_slots[slot];
            act_buf.clear();
            act_buf.extend_from_slice(actions);
            self.meta[slot] = meta;
            self.active.push(slot_u32);
        } else {
            let slot_u32 = self.meta.len() as u32;
            self.tokens_slab.extend_from_slice(tokens);
            let mut act_buf = Vec::with_capacity(actions.len().max(16 * ACTION_WIDTH));
            act_buf.extend_from_slice(actions);
            self.actions_slots.push(act_buf);
            self.meta.push(meta);
            self.active.push(slot_u32);
        }
    }

    /// Uniformly swap-removes up to `chunk_decisions` slots without exceeding `max_action_rows`.
    ///
    /// Any slot whose `legal_u8` would exceed `max_action_rows` is left in `active` for the next
    /// chunk (never silently dropped).
    pub(crate) fn pop_chunk(
        &mut self,
        chunk_decisions: usize,
        max_action_rows: usize,
        games_consumed: usize,
        games_skipped: usize,
        next_game_cursor: usize,
    ) -> Result<EncodedV71Chunk, String> {
        let take_cap = chunk_decisions.min(self.active.len());
        let mut chunk = EncodedV71Chunk::with_capacity(take_cap, max_action_rows.min(take_cap * 16).max(16));
        let mut cur_act_rows = 0usize;

        while chunk.decisions() < chunk_decisions && !self.active.is_empty() {
            let pos = self.rng.gen_range(self.active.len());
            let slot_u32 = self.active[pos];
            let slot = slot_u32 as usize;
            let lc = usize::from(self.meta[slot].legal_u8);
            if cur_act_rows + lc > max_action_rows {
                if chunk.is_empty() {
                    return Err(format!(
                        "single decision requires {lc} action rows, exceeds max_action_rows={max_action_rows}"
                    ));
                }
                break;
            }
            self.active.swap_remove(pos);
            let t_base = slot * TOKEN_ELEMS_V71;
            chunk.push_decision(
                &self.tokens_slab[t_base..t_base + TOKEN_ELEMS_V71],
                &self.actions_slots[slot],
                &self.meta[slot],
            );
            cur_act_rows += lc;
            self.free.push(slot_u32);
        }

        chunk.games_consumed = games_consumed;
        chunk.games_skipped = games_skipped;
        chunk.next_game_cursor = next_game_cursor;
        chunk.next_decision_offset = 0;
        Ok(chunk)
    }
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashSet;

    use super::*;

    fn make_dummy_decision(
        game_id: usize,
        dec_in_game: usize,
        legal: u8,
    ) -> ([u16; TOKEN_ELEMS_V71], Vec<i8>, ReservoirDecisionMeta) {
        let mut toks = [0u16; TOKEN_ELEMS_V71];
        toks[0] = game_id as u16;
        toks[1] = dec_in_game as u16;
        let mut acts = vec![0i8; usize::from(legal) * ACTION_WIDTH];
        for r in 0..usize::from(legal) {
            acts[r * ACTION_WIDTH] = r as i8;
        }
        let meta = ReservoirDecisionMeta {
            legal_u8: legal,
            chosen_u8: 0,
            soft_target4: [0.25; 4],
            final_rank_u8: (game_id % 4) as u8,
            actor_weight_f32: 1.0,
            forced_u8: u8::from(legal == 1),
            b1_owner_u8: [255; TILE_FACES],
            b2a_tenpai_u8: [0; 3],
            b2b_waits_u64: [0; 3],
            b3_delta_f32: 0.0,
            b3_outcome_u8: 3,
            game_id,
        };
        (toks, acts, meta)
    }

    #[test]
    fn reservoir_cross_game_mixing_conservation_and_eof_drain() {
        const GAMES: usize = 250;
        const DECS_PER_GAME: usize = 100;
        const TOTAL_DECS: usize = GAMES * DECS_PER_GAME;
        const RES_CAP: usize = 12_500;
        const CHUNK_DECS: usize = 1024;

        let mut res = ReservoirV71::new(RES_CAP, 0xC0FF_EE42);
        let mut seen = FxHashSet::default();
        let mut adj_total = 0usize;
        let mut adj_distinct = 0usize;
        let mut chunks_emitted = 0usize;

        for g in 0..GAMES {
            for d in 0..DECS_PER_GAME {
                let legal = ((g + d) % 10 + 1) as u8;
                let (toks, acts, meta) = make_dummy_decision(g, d, legal);
                res.push(&toks, &acts, meta);
            }
            while res.len() >= res.capacity() {
                let chunk = res.pop_chunk(CHUNK_DECS, CHUNK_DECS * 16, 1, 0, g + 1).unwrap();
                chunks_emitted += 1;
                assert_eq!(chunk.decisions(), CHUNK_DECS);
                for w in chunk.game_ids.array_windows::<2>() {
                    adj_total += 1;
                    if w[0] != w[1] {
                        adj_distinct += 1;
                    }
                }
                for i in 0..chunk.decisions() {
                    let gid = chunk.tokens_bf16[i * TOKEN_ELEMS_V71];
                    let did = chunk.tokens_bf16[i * TOKEN_ELEMS_V71 + 1];
                    assert!(
                        seen.insert((gid, did)),
                        "duplicate decision emitted: ({gid}, {did})"
                    );
                }
            }
        }

        // Drain remainder at EOF.
        while !res.is_empty() {
            let chunk = res.pop_chunk(CHUNK_DECS, CHUNK_DECS * 16, 0, 0, GAMES).unwrap();
            chunks_emitted += 1;
            for i in 0..chunk.decisions() {
                let gid = chunk.tokens_bf16[i * TOKEN_ELEMS_V71];
                let did = chunk.tokens_bf16[i * TOKEN_ELEMS_V71 + 1];
                assert!(
                    seen.insert((gid, did)),
                    "duplicate decision on EOF drain: ({gid}, {did})"
                );
            }
        }

        assert!(res.is_empty(), "reservoir must be completely drained at EOF");
        assert_eq!(seen.len(), TOTAL_DECS, "exact 1-to-1 decision conservation failed");
        assert!(chunks_emitted >= TOTAL_DECS / CHUNK_DECS);
        let distinct_ratio = adj_distinct as f64 / adj_total as f64;
        assert!(
            distinct_ratio > 0.99,
            "cross-game mixing too low: {distinct_ratio:.4} (expected > 0.99)"
        );
    }

    #[test]
    fn reservoir_respects_tight_max_action_rows_without_dropping() {
        let mut res = ReservoirV71::new(200, 7);
        for d in 0..60usize {
            let legal = ((d % 8) + 3) as u8; // 3..=10 action rows
            let (toks, acts, meta) = make_dummy_decision(d / 5, d % 5, legal);
            res.push(&toks, &acts, meta);
        }

        // Single decision exceeds max_action_rows -> explicit Err (never drop).
        let mut tiny = ReservoirV71::new(4, 1);
        let (toks, acts, meta) = make_dummy_decision(0, 0, 12);
        tiny.push(&toks, &acts, meta);
        assert!(tiny.pop_chunk(4, 5, 0, 0, 1).is_err(), "overflowing single decision must error");

        // Tight cap = 25 rows (< 60 * avg 6.5): must split cleanly into multiple chunks with 0 drops.
        let mut seen = FxHashSet::default();
        let mut n_chunks = 0usize;
        while !res.is_empty() {
            let chunk = res.pop_chunk(60, 25, 0, 0, 12).unwrap();
            n_chunks += 1;
            assert!(chunk.action_rows() <= 25, "chunk exceeded max_action_rows=25");
            assert!(!chunk.is_empty(), "chunk must make progress");
            let mut exp_off = 0u32;
            for i in 0..chunk.decisions() {
                assert_eq!(chunk.offsets_u32[i], exp_off);
                exp_off += u32::from(chunk.legal_u8[i]);
                let key = (
                    chunk.tokens_bf16[i * TOKEN_ELEMS_V71],
                    chunk.tokens_bf16[i * TOKEN_ELEMS_V71 + 1],
                );
                assert!(seen.insert(key), "duplicate key {key:?}");
            }
            assert_eq!(exp_off as usize, chunk.action_rows());
        }
        assert!(n_chunks >= 10, "expected multiple tight chunks, got {n_chunks}");
        assert_eq!(seen.len(), 60, "all 60 decisions must be conserved without drop");
    }
}
