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
    toks[TOKEN_ELEMS_V71 - 1] = ((game_id * 31 + dec_in_game * 17) & 0xFFFF) as u16;
    let mut acts = vec![0i8; usize::from(legal) * ACTION_WIDTH];
    for r in 0..usize::from(legal) {
        acts[r * ACTION_WIDTH] = r as i8;
        acts[r * ACTION_WIDTH + ACTION_WIDTH - 1] = ((game_id + dec_in_game + r) % 127) as i8;
    }
    let p0 = 0.1 + 0.05 * ((game_id % 5) as f32);
    let p1 = 0.2;
    let p2 = 0.3;
    let p3 = 1.0 - p0 - p1 - p2;
    let mut b1 = [255u8; TILE_FACES];
    b1[dec_in_game % TILE_FACES] = (game_id % 4) as u8;
    let meta = ReservoirDecisionMeta {
        legal_u8: legal,
        chosen_u8: (dec_in_game % usize::from(legal)) as u8,
        soft_target4: [p0, p1, p2, p3],
        final_rank_u8: (game_id % 4) as u8,
        actor_weight_f32: 0.5 + 0.25 * ((game_id % 5) as f32),
        forced_u8: u8::from(legal == 1),
        b1_owner_u8: b1,
        b2a_tenpai_u8: [(game_id & 1) as u8, ((dec_in_game >> 1) & 1) as u8, 0],
        b2b_waits_u64: [1u64 << (game_id % 34), 1u64 << (dec_in_game % 34), 0],
        b3_delta_f32: ((game_id as i32 % 11) - 5) as f32 * 0.1,
        b3_outcome_u8: (dec_in_game % 4) as u8,
        game_id,
    };
    (toks, acts, meta)
}

fn make_prepared_game(
    game_id: usize,
    n_decs: usize,
    legal_fn: impl Fn(usize) -> u8,
) -> PreparedGameV71 {
    let mut tokens_bf16 = Vec::with_capacity(n_decs * TOKEN_ELEMS_V71);
    let mut actions_i8 = Vec::new();
    let mut offsets_u32 = Vec::with_capacity(n_decs);
    let mut meta = Vec::with_capacity(n_decs);
    let mut cur_act = 0u32;
    for d in 0..n_decs {
        let lc = legal_fn(d);
        let (toks, acts, m) = make_dummy_decision(game_id, d, lc);
        tokens_bf16.extend_from_slice(&toks);
        actions_i8.extend_from_slice(&acts);
        offsets_u32.push(cur_act);
        cur_act += u32::from(lc);
        meta.push(m);
    }
    PreparedGameV71 {
        tokens_bf16,
        actions_i8,
        offsets_u32,
        meta,
    }
}

fn assert_chunks_bit_identical(a: &EncodedV71Chunk, b: &EncodedV71Chunk, label: &str) {
    assert_eq!(a.decisions(), b.decisions(), "{label}: decisions mismatch");
    assert_eq!(
        a.action_rows(),
        b.action_rows(),
        "{label}: action_rows mismatch"
    );
    assert_eq!(
        a.tokens_bf16, b.tokens_bf16,
        "{label}: tokens_bf16 mismatch"
    );
    assert_eq!(a.actions_i8, b.actions_i8, "{label}: actions_i8 mismatch");
    assert_eq!(
        a.offsets_u32, b.offsets_u32,
        "{label}: offsets_u32 mismatch"
    );
    assert_eq!(a.legal_u8, b.legal_u8, "{label}: legal_u8 mismatch");
    assert_eq!(a.chosen_u8, b.chosen_u8, "{label}: chosen_u8 mismatch");
    assert_eq!(
        a.soft_target4_f32, b.soft_target4_f32,
        "{label}: soft_target4_f32 mismatch"
    );
    assert_eq!(
        a.final_rank_u8, b.final_rank_u8,
        "{label}: final_rank_u8 mismatch"
    );
    assert_eq!(
        a.actor_weight_f32, b.actor_weight_f32,
        "{label}: actor_weight_f32 mismatch"
    );
    assert_eq!(a.forced_u8, b.forced_u8, "{label}: forced_u8 mismatch");
    assert_eq!(
        a.b1_owner_u8, b.b1_owner_u8,
        "{label}: b1_owner_u8 mismatch"
    );
    assert_eq!(
        a.b2a_tenpai_u8, b.b2a_tenpai_u8,
        "{label}: b2a_tenpai_u8 mismatch"
    );
    assert_eq!(
        a.b2b_waits_u64, b.b2b_waits_u64,
        "{label}: b2b_waits_u64 mismatch"
    );
    assert_eq!(
        a.b3_delta_f32, b.b3_delta_f32,
        "{label}: b3_delta_f32 mismatch"
    );
    assert_eq!(
        a.b3_outcome_u8, b.b3_outcome_u8,
        "{label}: b3_outcome_u8 mismatch"
    );
    assert_eq!(a.game_ids, b.game_ids, "{label}: game_ids mismatch");
    assert_eq!(
        a.games_consumed, b.games_consumed,
        "{label}: games_consumed mismatch"
    );
    assert_eq!(
        a.games_skipped, b.games_skipped,
        "{label}: games_skipped mismatch"
    );
    assert_eq!(
        a.next_game_cursor, b.next_game_cursor,
        "{label}: next_game_cursor mismatch"
    );
    assert_eq!(
        a.next_decision_offset, b.next_decision_offset,
        "{label}: next_decision_offset mismatch"
    );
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
            let chunk = res
                .pop_chunk(CHUNK_DECS, CHUNK_DECS * 16, 1, 0, g + 1)
                .unwrap();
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
        let chunk = res
            .pop_chunk(CHUNK_DECS, CHUNK_DECS * 16, 0, 0, GAMES)
            .unwrap();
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

    assert!(
        res.is_empty(),
        "reservoir must be completely drained at EOF"
    );
    assert_eq!(
        seen.len(),
        TOTAL_DECS,
        "exact 1-to-1 decision conservation failed"
    );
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
    assert!(
        tiny.pop_chunk(4, 5, 0, 0, 1).is_err(),
        "overflowing single decision must error"
    );

    // Tight cap = 25 rows (< 60 * avg 6.5): must split cleanly into multiple chunks with 0 drops.
    let mut seen = FxHashSet::default();
    let mut n_chunks = 0usize;
    while !res.is_empty() {
        let chunk = res.pop_chunk(60, 25, 0, 0, 12).unwrap();
        n_chunks += 1;
        assert!(
            chunk.action_rows() <= 25,
            "chunk exceeded max_action_rows=25"
        );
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
    assert!(
        n_chunks >= 10,
        "expected multiple tight chunks, got {n_chunks}"
    );
    assert_eq!(
        seen.len(),
        60,
        "all 60 decisions must be conserved without drop"
    );
}

#[test]
fn reservoir_parallel_push_batch_and_pop_chunk_into_bit_identical_with_overflow_and_tight_rows() {
    // Exercise >= PAR_THRESHOLD (2048) decisions per push_batch and pop_chunk_into across
    // 8 Rayon threads, including overflow slots (`legal_u8 > 16`, up to 34), mid-game
    // `dec_start > 0`, tight `max_action_rows`, and recycled chunk reuse with zero realloc.
    const GAMES: usize = 96;
    const DECS_PER_GAME: usize = 160;
    const RES_CAP: usize = 6_000;
    const CHUNK_DECS: usize = 2_560; // > PAR_THRESHOLD (2048)
    // Tight enough that ~2560 decisions with avg ~9.4 rows hit the row limit early (~2300
    // decisions/chunk) while still exceeding PAR_THRESHOLD (2048) for 8-way parallel gather.
    const TIGHT_ACT_ROWS: usize = 22_000;
    const SEED: u64 = 42;

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();

    let games: Vec<PreparedGameV71> = (0..GAMES)
        .map(|g| {
            make_prepared_game(g, DECS_PER_GAME, |d| {
                // Mix forced (1), typical (2..=16), and overflow (17..=34) legal counts.
                if (g + d).is_multiple_of(19) {
                    (17 + ((g * 7 + d) % 18)) as u8
                } else {
                    (1 + ((g * 3 + d) % 16)) as u8
                }
            })
        })
        .collect();

    let mut seq_res = ReservoirV71::new(RES_CAP, SEED);
    let mut par_res = ReservoirV71::new(RES_CAP, SEED);

    // Pre-sized recycled chunk reused across all parallel pops.
    let mut recycled = EncodedV71Chunk::with_capacity(CHUNK_DECS, TIGHT_ACT_ROWS);
    let initial_tok_ptr = recycled.tokens_bf16.as_ptr();
    let initial_act_ptr = recycled.actions_i8.as_ptr();

    let mut chunk_idx = 0usize;
    let mut overflow_seen = 0usize;
    let mut tight_splits = 0usize;
    let mut seen_keys = FxHashSet::default();

    // Feed in multi-game batches sliced at exact capacity-crossing boundaries (matching Stage B).
    let mut g_cursor = 0usize;
    let mut first_game_dec_start = 13usize; // exercise mid-game dec_start > 0
    while g_cursor < GAMES {
        let mut batch_slices = Vec::new();
        let mut pending_decs = 0usize;
        let start_g = g_cursor;

        while g_cursor < GAMES {
            let dec_start = if first_game_dec_start > 0 {
                let s = first_game_dec_start;
                first_game_dec_start = 0;
                s
            } else {
                0
            };
            let g = &games[g_cursor];
            // Feed sequential reference decision-by-decision.
            for d in dec_start..g.meta.len() {
                let m = g.meta[d];
                let off = g.offsets_u32[d] as usize;
                let lc = usize::from(m.legal_u8);
                seq_res.push(
                    &g.tokens_bf16[d * TOKEN_ELEMS_V71..(d + 1) * TOKEN_ELEMS_V71],
                    &g.actions_i8[off * ACTION_WIDTH..(off + lc) * ACTION_WIDTH],
                    m,
                );
            }
            batch_slices.push(PushGameSlice { game: g, dec_start });
            pending_decs += g.meta.len() - dec_start;
            g_cursor += 1;

            if par_res.len() + pending_decs >= par_res.capacity() {
                break;
            }
        }

        // Push whole run in parallel via `push_batch`.
        par_res.push_batch(&batch_slices, Some(&pool));
        assert_eq!(seq_res.len(), par_res.len());
        assert_eq!(
            seq_res.active, par_res.active,
            "active slot table diverged after batch"
        );

        let consumed = g_cursor - start_g;
        while seq_res.len() >= seq_res.capacity() {
            let seq_chunk = seq_res
                .pop_chunk(CHUNK_DECS, TIGHT_ACT_ROWS, consumed, 0, g_cursor)
                .unwrap();
            par_res
                .pop_chunk_into(
                    &mut recycled,
                    CHUNK_DECS,
                    TIGHT_ACT_ROWS,
                    consumed,
                    0,
                    g_cursor,
                    Some(&pool),
                )
                .unwrap();

            assert_chunks_bit_identical(
                &seq_chunk,
                &recycled,
                &format!("steady chunk {chunk_idx}"),
            );
            assert_eq!(
                recycled.tokens_bf16.as_ptr(),
                initial_tok_ptr,
                "recycled chunk tokens_bf16 must not reallocate"
            );
            assert_eq!(
                recycled.actions_i8.as_ptr(),
                initial_act_ptr,
                "recycled chunk actions_i8 must not reallocate"
            );
            if recycled.decisions() < CHUNK_DECS {
                tight_splits += 1;
            }
            assert!(
                recycled.decisions() >= PAR_THRESHOLD,
                "steady chunk {} had {} decisions (< PAR_THRESHOLD={PAR_THRESHOLD})",
                chunk_idx,
                recycled.decisions()
            );
            for i in 0..recycled.decisions() {
                if usize::from(recycled.legal_u8[i]) > INLINE_ACT_ROWS {
                    overflow_seen += 1;
                }
                let key = (
                    recycled.tokens_bf16[i * TOKEN_ELEMS_V71],
                    recycled.tokens_bf16[i * TOKEN_ELEMS_V71 + 1],
                );
                assert!(seen_keys.insert(key), "duplicate decision {key:?}");
            }
            chunk_idx += 1;
        }
    }

    // EOF drain on both reservoirs.
    while !seq_res.is_empty() {
        let seq_chunk = seq_res
            .pop_chunk(CHUNK_DECS, TIGHT_ACT_ROWS, 0, 0, GAMES)
            .unwrap();
        par_res
            .pop_chunk_into(
                &mut recycled,
                CHUNK_DECS,
                TIGHT_ACT_ROWS,
                0,
                0,
                GAMES,
                Some(&pool),
            )
            .unwrap();
        assert_chunks_bit_identical(&seq_chunk, &recycled, &format!("eof chunk {chunk_idx}"));
        for i in 0..recycled.decisions() {
            if usize::from(recycled.legal_u8[i]) > INLINE_ACT_ROWS {
                overflow_seen += 1;
            }
            let key = (
                recycled.tokens_bf16[i * TOKEN_ELEMS_V71],
                recycled.tokens_bf16[i * TOKEN_ELEMS_V71 + 1],
            );
            assert!(seen_keys.insert(key), "duplicate decision on EOF {key:?}");
        }
        chunk_idx += 1;
    }

    assert!(par_res.is_empty());
    assert!(
        seq_res.overflow_acts.is_empty(),
        "seq overflow_acts leaked entries"
    );
    assert!(
        par_res.overflow_acts.is_empty(),
        "par overflow_acts leaked entries"
    );
    assert_eq!(
        seen_keys.len(),
        GAMES * DECS_PER_GAME - 13,
        "exact 1-to-1 conservation failed"
    );
    assert!(
        overflow_seen > 500,
        "expected >500 overflow (>16) slots exercised, got {overflow_seen}"
    );
    assert!(
        tight_splits >= 1,
        "expected tight max_action_rows early breaks to be exercised"
    );
    assert!(
        chunk_idx >= 5,
        "expected multiple parallel chunks, got {chunk_idx}"
    );
}
