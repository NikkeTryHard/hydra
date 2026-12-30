use super::*;

#[test]
fn c_abi_v71_stream_parallel_pipeline_recycle_and_worker_count_determinism() {
    // Exercises the full Tier-1 loader end-to-end across > 5 chunks of 4096 decisions:
    // - Stage A decoupled decoder -> bounded(3) -> Stage B reservoir thread -> bounded(4),
    // - Parallel `push_batch` & `pop_chunk_into` (>= 2048 decisions),
    // - Parallel `tokens_bf16` copy in `h3_bc_v71_stream_next` (>= 4096 decisions),
    // - Lazy chunk recycling (zero realloc/munmap after chunk 5),
    // - Bit-for-bit determinism between `num_workers = 1` and `num_workers = 4`,
    //   plus `start_decision > 0` mid-game resume and early cancel shutdown.
    let build_synth_game = |game_seed: usize, kyokus: usize| -> String {
        let mut s = String::with_capacity(kyokus * 900);
        for k_i in 0..kyokus {
            let kyoku_num = (k_i % 4) + 1;
            let bakaze = if k_i < 4 { "E" } else { "S" };
            let oya = k_i % 4;
            let base_sc = 25_000i32 + ((game_seed % 7) as i32) * 100 - (k_i as i32) * 100;
            let s0 = base_sc;
            let s1 = 50_000 - base_sc;
            s.push_str(&format!(
                concat!(
                    r#"{{"type":"start_kyoku","bakaze":"{bakaze}","kyoku":{kyoku_num},"honba":0,"kyoutaku":0,"oya":{oya},"scores":[{s0},{s1},25000,25000],"dora_marker":"1m","tehais":[["2m","3m","4m","5mr","6m","7m","2p","3p","4p","5s","6s","7s","E"],["1m","1m","P","P","P","P","1s","2s","3s","7s","8s","9s","S"],["1m","1m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","N"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}}"#,
                    "\n"
                ),
                bakaze = bakaze,
                kyoku_num = kyoku_num,
                oya = oya,
                s0 = s0,
                s1 = s1,
            ));
            s.push_str(concat!(
                r#"{"type":"tsumo","actor":0,"pai":"1m"}"#,
                "\n",
                r#"{"type":"reach","actor":0}"#,
                "\n",
                r#"{"type":"dahai","actor":0,"pai":"1m","tsumogiri":true}"#,
                "\n",
                r#"{"type":"reach_accepted","actor":0}"#,
                "\n",
                r#"{"type":"pon","actor":1,"target":0,"pai":"1m","consumed":["1m","1m"]}"#,
                "\n",
                r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}"#,
                "\n",
                r#"{"type":"tsumo","actor":2,"pai":"W"}"#,
                "\n",
                r#"{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}"#,
                "\n",
                r#"{"type":"tsumo","actor":3,"pai":"C"}"#,
                "\n",
                r#"{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}"#,
                "\n",
                r#"{"type":"tsumo","actor":0,"pai":"9p"}"#,
                "\n",
                r#"{"type":"dahai","actor":0,"pai":"9p","tsumogiri":true}"#,
                "\n",
                r#"{"type":"tsumo","actor":1,"pai":"8p"}"#,
                "\n",
                r#"{"type":"ankan","actor":1,"consumed":["P","P","P","P"]}"#,
                "\n",
                r#"{"type":"dora","dora_marker":"9s"}"#,
                "\n",
                r#"{"type":"tsumo","actor":1,"pai":"E"}"#,
                "\n",
                r#"{"type":"dahai","actor":1,"pai":"E","tsumogiri":true}"#,
                "\n",
                r#"{"type":"hora","actor":0,"target":1,"pai":"E","deltas":[4000,-4000,0,0]}"#,
                "\n",
                r#"{"type":"end_kyoku"}"#,
                "\n",
            ));
        }
        s.push_str("{\"type\":\"end_game\"}\n");
        s
    };

    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tmp")
        .join("hydra3_bc_v71_parallel_pipeline_unit");
    let _ = fs::remove_dir_all(&base);
    let tr_dir = base.join("tenhou-houou-2025");
    let va_dir = base.join("tenhou-houou-2026");
    fs::create_dir_all(&tr_dir).unwrap();
    fs::create_dir_all(&va_dir).unwrap();

    // 160 games * 16 kyokus (~160 decisions/game) ≈ 25,600 decisions -> >= 6 chunks of 4,096!
    const NUM_GAMES: usize = 160;
    let templates: Vec<String> = (0..7).map(|t| build_synth_game(t, 16)).collect();
    for g in 0..NUM_GAMES {
        fs::write(
            tr_dir.join(format!("2025010100gm-00a9-0000-{g:08x}.mjai.json")),
            &templates[g % templates.len()],
        )
        .unwrap();
    }
    // Include one corrupt file to exercise `games_skipped` accounting across Stage A/B.
    fs::write(
        tr_dir.join("2025010100gm-00a9-0000-ffffffff.mjai.json"),
        b"{bad json\n",
    )
    .unwrap();
    fs::write(
        va_dir.join("2026010100gm-00a9-0000-00000001.mjai.json"),
        &templates[0],
    )
    .unwrap();

    let root_c = CString::new(base.to_str().unwrap()).unwrap();
    let allow_c = CString::new("tenhou-houou-2025").unwrap();
    let val_c = CString::new("tenhou-houou-2026").unwrap();
    let mut summary = H3BcManifestSummary {
        train_count: 0,
        val_count: 0,
        total_files: 0,
        skipped_non_mjai: 0,
        dupes_dropped: 0,
    };
    // SAFETY: Valid CString and summary pointers for manifest creation.
    let manifest = unsafe {
        h3_bc_index_corpus_filtered(
            root_c.as_ptr(),
            42,
            0,
            ptr::null(),
            allow_c.as_ptr(),
            val_c.as_ptr(),
            1,
            &mut summary,
        )
    };
    assert!(!manifest.is_null(), "manifest build failed");
    assert_eq!(summary.train_count, NUM_GAMES + 1);

    #[derive(PartialEq, Debug)]
    struct StreamDigest {
        chunk_metas: Vec<(usize, usize, usize, usize, usize, usize)>,
        tok_hash: u64,
        act_hash: u64,
        off_hash: u64,
        leg_hash: u64,
        ch_hash: u64,
        st4_bits_hash: u64,
        b1_hash: u64,
        b2_hash: u64,
        b3_hash: u64,
        total_decisions: usize,
    }

    let fnv1a_bytes = |mut h: u64, bytes: &[u8]| -> u64 {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    };
    let mix_u16s = |mut h: u64, vals: &[u16]| -> u64 {
        let (quads, tail) = vals.as_chunks::<4>();
        for &[a, b, c, d] in quads {
            let w =
                u64::from(a) | (u64::from(b) << 16) | (u64::from(c) << 32) | (u64::from(d) << 48);
            h ^= w;
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(27);
        }
        for &v in tail {
            h ^= u64::from(v);
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(13);
        }
        h
    };

    let drain_digest = |opts: H3BcV71StreamOpts| -> StreamDigest {
        const CAP_DEC: usize = 4096;
        const CAP_ACT: usize = CAP_DEC * 16;
        // SAFETY: Valid manifest and opts pointers.
        let st = unsafe { h3_bc_v71_stream_open(manifest, &opts) };
        // SAFETY: `h3_bc_last_error` returns a valid NUL-terminated thread-local C string.
        assert!(!st.is_null(), "open failed: {:?}", unsafe {
            CStr::from_ptr(h3_bc_last_error())
        });

        let mut toks_buf = vec![0u16; CAP_DEC * TOKEN_ELEMS_V71];
        let mut acts_buf = vec![0i8; CAP_ACT * ACTION_WIDTH];
        let mut offs_buf = vec![0u32; CAP_DEC];
        let mut leg_buf = vec![0u8; CAP_DEC];
        let mut ch_buf = vec![0u8; CAP_DEC];
        let mut st4_buf = vec![0.0f32; CAP_DEC * 4];
        let mut fr_buf = vec![0u8; CAP_DEC];
        let mut aw_buf = vec![0.0f32; CAP_DEC];
        let mut frc_buf = vec![0u8; CAP_DEC];
        let mut b1_buf = vec![0u8; CAP_DEC * TILE_FACES];
        let mut b2a_buf = vec![0u8; CAP_DEC * 3];
        let mut b2b_buf = vec![0u64; CAP_DEC * 3];
        let mut b3d_buf = vec![0.0f32; CAP_DEC];
        let mut b3o_buf = vec![0u8; CAP_DEC];

        let dst = H3BcV71ChunkDst {
            tokens_bf16: toks_buf.as_mut_ptr(),
            tokens_cap_u16: toks_buf.len(),
            actions_i8: acts_buf.as_mut_ptr(),
            actions_cap_i8: acts_buf.len(),
            offsets_u32: offs_buf.as_mut_ptr(),
            offsets_cap: offs_buf.len(),
            legal_u8: leg_buf.as_mut_ptr(),
            legal_cap: leg_buf.len(),
            chosen_u8: ch_buf.as_mut_ptr(),
            chosen_cap: ch_buf.len(),
            soft_target4_f32: st4_buf.as_mut_ptr(),
            soft_target4_cap: st4_buf.len(),
            final_rank_u8: fr_buf.as_mut_ptr(),
            final_rank_cap: fr_buf.len(),
            actor_weight_f32: aw_buf.as_mut_ptr(),
            actor_weight_cap: aw_buf.len(),
            forced_u8: frc_buf.as_mut_ptr(),
            forced_cap: frc_buf.len(),
            b1_owner_u8: b1_buf.as_mut_ptr(),
            b1_owner_cap: b1_buf.len(),
            b2a_tenpai_u8: b2a_buf.as_mut_ptr(),
            b2a_tenpai_cap: b2a_buf.len(),
            b2b_waits_u64: b2b_buf.as_mut_ptr(),
            b2b_waits_cap: b2b_buf.len(),
            b3_delta_f32: b3d_buf.as_mut_ptr(),
            b3_delta_cap: b3d_buf.len(),
            b3_outcome_u8: b3o_buf.as_mut_ptr(),
            b3_outcome_cap: b3o_buf.len(),
        };

        const FNV_INIT: u64 = 0xCBF2_9CE4_8422_2325;
        let mut chunk_metas = Vec::new();
        let mut tok_hash = FNV_INIT;
        let mut act_hash = FNV_INIT;
        let mut off_hash = FNV_INIT;
        let mut leg_hash = FNV_INIT;
        let mut ch_hash = FNV_INIT;
        let mut st4_bits_hash = FNV_INIT;
        let mut b1_hash = FNV_INIT;
        let mut b2_hash = FNV_INIT;
        let mut b3_hash = FNV_INIT;
        let mut total_decisions = 0usize;

        loop {
            let mut meta = H3BcChunkMeta {
                decisions: 0,
                action_rows: 0,
                games_completed: 0,
                games_skipped: 0,
                next_game_cursor: 0,
                next_decision_offset: 0,
                max_readout_tokens: 0,
            };
            // SAFETY: Valid live stream, destination buffers, and meta pointer.
            let rc = unsafe { h3_bc_v71_stream_next(st, &dst, &mut meta) };
            if rc == 0 {
                break;
            }
            assert_eq!(rc, 1, "stream_next failed");
            let n = meta.decisions;
            let a = meta.action_rows;
            total_decisions += n;
            chunk_metas.push((
                n,
                a,
                meta.games_completed,
                meta.games_skipped,
                meta.next_game_cursor,
                meta.next_decision_offset,
            ));
            tok_hash = mix_u16s(tok_hash, &toks_buf[..n * TOKEN_ELEMS_V71]);
            for &v in &acts_buf[..a * ACTION_WIDTH] {
                act_hash = fnv1a_bytes(act_hash, &[v as u8]);
            }
            for &v in &offs_buf[..n] {
                off_hash = fnv1a_bytes(off_hash, &v.to_le_bytes());
            }
            leg_hash = fnv1a_bytes(leg_hash, &leg_buf[..n]);
            ch_hash = fnv1a_bytes(ch_hash, &ch_buf[..n]);
            for &v in &st4_buf[..n * 4] {
                st4_bits_hash = fnv1a_bytes(st4_bits_hash, &v.to_bits().to_le_bytes());
            }
            st4_bits_hash = fnv1a_bytes(st4_bits_hash, &fr_buf[..n]);
            for &v in &aw_buf[..n] {
                st4_bits_hash = fnv1a_bytes(st4_bits_hash, &v.to_bits().to_le_bytes());
            }
            st4_bits_hash = fnv1a_bytes(st4_bits_hash, &frc_buf[..n]);
            b1_hash = fnv1a_bytes(b1_hash, &b1_buf[..n * TILE_FACES]);
            b2_hash = fnv1a_bytes(b2_hash, &b2a_buf[..n * 3]);
            for &v in &b2b_buf[..n * 3] {
                b2_hash = fnv1a_bytes(b2_hash, &v.to_le_bytes());
            }
            for &v in &b3d_buf[..n] {
                b3_hash = fnv1a_bytes(b3_hash, &v.to_bits().to_le_bytes());
            }
            b3_hash = fnv1a_bytes(b3_hash, &b3o_buf[..n]);
        }

        // SAFETY: `st` was created by `h3_bc_v71_stream_open`.
        unsafe { h3_bc_v71_stream_close(st) };

        StreamDigest {
            chunk_metas,
            tok_hash,
            act_hash,
            off_hash,
            leg_hash,
            ch_hash,
            st4_bits_hash,
            b1_hash,
            b2_hash,
            b3_hash,
            total_decisions,
        }
    };

    let opts_w1 = H3BcV71StreamOpts {
        use_val: 0,
        chunk_decisions: 4096,
        max_action_rows: 4096 * 16,
        num_workers: 1,
        start_game: 0,
        start_decision: 0,
        has_shuffle_seed: 1,
        shuffle_seed: 42,
        reservoir_decisions: 6000,
        augment_mode: 2,
        grp_lambda_mc: 0.2,
        assets_dir_or_null: ptr::null(),
        grp_weights_path_or_null: ptr::null(),
        player_weights_path_or_null: ptr::null(),
        actor_weight_min: 0.5,
        actor_weight_max: 2.0,
        critic_subsample_kyoku: 1,
    };
    let mut opts_w4 = opts_w1;
    opts_w4.num_workers = 4;

    let d_w1 = drain_digest(opts_w1);
    let d_w4 = drain_digest(opts_w4);

    assert!(
        d_w4.chunk_metas.len() >= 6,
        "expected >= 6 chunks to exercise chunk recycling, got {}",
        d_w4.chunk_metas.len()
    );
    assert_eq!(
        d_w1, d_w4,
        "num_workers=4 parallel pipeline must match num_workers=1 bit-for-bit"
    );
    let total_games_completed: usize = d_w4.chunk_metas.iter().map(|m| m.2).sum();
    let total_games_skipped: usize = d_w4.chunk_metas.iter().map(|m| m.3).sum();
    assert_eq!(total_games_completed, NUM_GAMES);
    assert_eq!(total_games_skipped, 1);

    // Mid-game resume (`start_decision = 5`) must also match bit-for-bit across worker counts.
    let mut opts_resume_w1 = opts_w1;
    opts_resume_w1.start_game = 1;
    opts_resume_w1.start_decision = 5;
    let mut opts_resume_w4 = opts_resume_w1;
    opts_resume_w4.num_workers = 4;
    assert_eq!(
        drain_digest(opts_resume_w1),
        drain_digest(opts_resume_w4),
        "mid-game resume must stay bit-for-bit deterministic across worker counts"
    );

    // Early cancel + close while Stage A and Stage B are actively running (must never deadlock).
    // SAFETY: Valid manifest and opts pointers.
    unsafe {
        let st_early = h3_bc_v71_stream_open(manifest, &opts_w4);
        assert!(!st_early.is_null());
        h3_bc_v71_stream_cancel(st_early);
        h3_bc_v71_stream_close(st_early);
        h3_bc_manifest_free(manifest);
    }
    let _ = fs::remove_dir_all(&base);
}
