use super::*;

#[test]
fn c_abi_v71_critic_subsample_kyoku_masking_val_and_determinism() {
    // Build a synthetic 4-kyoku MJAI game where every kyoku contains multiple non-forced
    // decisions (`legal_u8 > 1`) plus a post-riichi forced tsumogiri (`legal_u8 == 1`).
    let mut synth = String::new();
    let start_scores = [
        [25000, 25000, 25000, 25000],
        [29000, 21000, 25000, 25000],
        [33000, 17000, 25000, 25000],
        [37000, 13000, 25000, 25000],
    ];
    for (k_i, sc) in start_scores.iter().enumerate() {
        let kyoku_num = k_i + 1;
        let oya = k_i % 4;
        synth.push_str(&format!(
            concat!(
                r#"{{"type":"start_kyoku","bakaze":"E","kyoku":{kyoku_num},"honba":0,"kyoutaku":0,"oya":{oya},"scores":[{s0},{s1},{s2},{s3}],"dora_marker":"1m","tehais":[["2m","3m","4m","5mr","6m","7m","2p","3p","4p","5s","6s","7s","E"],["1m","1m","P","P","P","P","1s","2s","3s","7s","8s","9s","S"],["1m","1m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","N"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}}"#,
                "\n"
            ),
            kyoku_num = kyoku_num,
            oya = oya,
            s0 = sc[0],
            s1 = sc[1],
            s2 = sc[2],
            s3 = sc[3],
        ));
        synth.push_str(concat!(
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
    synth.push_str("{\"type\":\"end_game\"}\n");

    let replayed = replay_mjai_jsonl_v71(synth.as_bytes(), None).expect("synth 4-kyoku replay ok");
    let n_dec = replayed.legal_u8.len();
    assert!(
        n_dec >= 32,
        "expected >= 32 decisions across 4 kyokus, got {n_dec}"
    );
    assert!(
        replayed.legal_u8.contains(&1),
        "expected at least one forced decision (legal_u8 == 1) in synthetic game"
    );
    let mut nonforced_per_kyoku: BTreeMap<u16, usize> = BTreeMap::new();
    for (&k, &lc) in replayed.kyoku_idx.iter().zip(replayed.legal_u8.iter()) {
        if lc > 1 {
            *nonforced_per_kyoku.entry(k).or_insert(0) += 1;
        }
    }
    let expected_active_kyokus = nonforced_per_kyoku.len();
    assert_eq!(
        expected_active_kyokus, 4,
        "expected 4 kyokus with non-forced decisions"
    );
    assert!(
        nonforced_per_kyoku.values().all(|&c| c >= 4),
        "expected >= 4 non-forced decisions per kyoku"
    );

    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tmp")
        .join("hydra3_bc_v71_critic_subsample_unit");
    let _ = fs::remove_dir_all(&base);
    let tr_dir = base.join("tenhou-houou-2025");
    let va_dir = base.join("tenhou-houou-2026");
    fs::create_dir_all(&tr_dir).unwrap();
    fs::create_dir_all(&va_dir).unwrap();
    fs::write(
        tr_dir.join("2025010100gm-00a9-0000-00000001.mjai.json"),
        &synth,
    )
    .unwrap();
    fs::write(
        va_dir.join("2026010100gm-00a9-0000-00000002.mjai.json"),
        &synth,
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
    // SAFETY: All CString pointers and summary out-pointer are valid for this FFI call.
    let manifest = unsafe {
        h3_bc_index_corpus_filtered(
            root_c.as_ptr(),
            77,
            0,
            ptr::null(),
            allow_c.as_ptr(),
            val_c.as_ptr(),
            1,
            &mut summary,
        )
    };
    assert!(!manifest.is_null(), "manifest must not be null");
    assert_eq!(summary.train_count, 1);
    assert_eq!(summary.val_count, 1);

    struct DrainedFull {
        toks: Vec<u16>,
        acts: Vec<i8>,
        leg: Vec<u8>,
        ch: Vec<u8>,
        st4: Vec<f32>,
        fr: Vec<u8>,
        aw: Vec<f32>,
        frc: Vec<u8>,
        b1: Vec<u8>,
        b2a: Vec<u8>,
        b2b: Vec<u64>,
        b3d: Vec<f32>,
        b3o: Vec<u8>,
    }

    let drain = |opts: H3BcV71StreamOpts| -> DrainedFull {
        // SAFETY: `manifest` and `&opts` are valid for this call.
        let st = unsafe { h3_bc_v71_stream_open(manifest, &opts) };
        // SAFETY: `h3_bc_last_error` returns a valid NUL-terminated C string.
        assert!(!st.is_null(), "open failed: {:?}", unsafe {
            CStr::from_ptr(h3_bc_last_error())
        });
        let cap_dec = 256usize;
        let cap_act = cap_dec * 32;
        let mut toks_buf = vec![0u16; cap_dec * TOKEN_ELEMS_V71];
        let mut acts_buf = vec![0i8; cap_act * ACTION_WIDTH];
        let mut offs_buf = vec![0u32; cap_dec];
        let mut leg_buf = vec![0u8; cap_dec];
        let mut ch_buf = vec![0u8; cap_dec];
        let mut st4_buf = vec![0.0f32; cap_dec * 4];
        let mut fr_buf = vec![0u8; cap_dec];
        let mut aw_buf = vec![0.0f32; cap_dec];
        let mut frc_buf = vec![0u8; cap_dec];
        let mut b1_buf = vec![0u8; cap_dec * TILE_FACES];
        let mut b2a_buf = vec![0u8; cap_dec * 3];
        let mut b2b_buf = vec![0u64; cap_dec * 3];
        let mut b3d_buf = vec![0.0f32; cap_dec];
        let mut b3o_buf = vec![0u8; cap_dec];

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

        let mut out = DrainedFull {
            toks: Vec::new(),
            acts: Vec::new(),
            leg: Vec::new(),
            ch: Vec::new(),
            st4: Vec::new(),
            fr: Vec::new(),
            aw: Vec::new(),
            frc: Vec::new(),
            b1: Vec::new(),
            b2a: Vec::new(),
            b2b: Vec::new(),
            b3d: Vec::new(),
            b3o: Vec::new(),
        };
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
            // SAFETY: `st`, `&dst`, and `&mut meta` point to valid live buffers.
            let rc = unsafe { h3_bc_v71_stream_next(st, &dst, &mut meta) };
            if rc == 0 {
                break;
            }
            assert_eq!(rc, 1, "stream_next failed");
            out.toks
                .extend_from_slice(&toks_buf[..meta.decisions * TOKEN_ELEMS_V71]);
            out.acts
                .extend_from_slice(&acts_buf[..meta.action_rows * ACTION_WIDTH]);
            out.leg.extend_from_slice(&leg_buf[..meta.decisions]);
            out.ch.extend_from_slice(&ch_buf[..meta.decisions]);
            out.st4.extend_from_slice(&st4_buf[..meta.decisions * 4]);
            out.fr.extend_from_slice(&fr_buf[..meta.decisions]);
            out.aw.extend_from_slice(&aw_buf[..meta.decisions]);
            out.frc.extend_from_slice(&frc_buf[..meta.decisions]);
            out.b1
                .extend_from_slice(&b1_buf[..meta.decisions * TILE_FACES]);
            out.b2a.extend_from_slice(&b2a_buf[..meta.decisions * 3]);
            out.b2b.extend_from_slice(&b2b_buf[..meta.decisions * 3]);
            out.b3d.extend_from_slice(&b3d_buf[..meta.decisions]);
            out.b3o.extend_from_slice(&b3o_buf[..meta.decisions]);
        }
        // SAFETY: `st` is a live handle returned by `h3_bc_v71_stream_open`.
        unsafe { h3_bc_v71_stream_close(st) };
        out
    };

    let base_opts = H3BcV71StreamOpts {
        use_val: 0,
        chunk_decisions: 128,
        max_action_rows: 128 * 32,
        num_workers: 1,
        start_game: 0,
        start_decision: 0,
        has_shuffle_seed: 1,
        shuffle_seed: 101,
        reservoir_decisions: 0,
        augment_mode: 0,
        grp_lambda_mc: 0.20,
        assets_dir_or_null: ptr::null(),
        grp_weights_path_or_null: ptr::null(),
        player_weights_path_or_null: ptr::null(),
        actor_weight_min: 0.5,
        actor_weight_max: 2.0,
        critic_subsample_kyoku: 0,
    };

    // 1. Baseline vs critic_subsample_kyoku=1 on train stream (use_val=0).
    let d_base = drain(base_opts);
    assert_eq!(d_base.leg.len(), n_dec);
    let mut sub_opts_a = base_opts;
    sub_opts_a.critic_subsample_kyoku = 1;
    let d_sub_a1 = drain(sub_opts_a);

    assert_eq!(d_sub_a1.leg.len(), d_base.leg.len());
    assert_eq!(d_sub_a1.toks, d_base.toks);
    assert_eq!(d_sub_a1.acts, d_base.acts);
    assert_eq!(d_sub_a1.leg, d_base.leg);
    assert_eq!(d_sub_a1.ch, d_base.ch);
    assert_eq!(d_sub_a1.fr, d_base.fr);
    assert_eq!(d_sub_a1.aw, d_base.aw);
    assert_eq!(d_sub_a1.frc, d_base.frc);
    assert_eq!(d_sub_a1.b1, d_base.b1);
    assert_eq!(d_sub_a1.b2a, d_base.b2a);
    assert_eq!(d_sub_a1.b2b, d_base.b2b);
    assert_eq!(d_sub_a1.b3d, d_base.b3d);
    assert_eq!(d_sub_a1.b3o, d_base.b3o);

    let mut valid_count = 0usize;
    let mut active_per_kyoku: BTreeMap<u16, usize> = BTreeMap::new();
    let mut mask_a1 = Vec::with_capacity(n_dec);
    for d in 0..n_dec {
        let t = &d_sub_a1.st4[d * 4..(d + 1) * 4];
        if t[0] >= 0.0 {
            valid_count += 1;
            mask_a1.push(true);
            assert!(
                d_sub_a1.leg[d] > 1,
                "critic-active decision {d} must be non-forced"
            );
            let s: f32 = t.iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "valid soft_target4 sum={s}");
            assert_eq!(t, &d_base.st4[d * 4..(d + 1) * 4]);
            *active_per_kyoku.entry(replayed.kyoku_idx[d]).or_insert(0) += 1;
        } else {
            mask_a1.push(false);
            assert_eq!(t, &[-1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32]);
        }
    }
    assert_eq!(valid_count, expected_active_kyokus);
    assert_eq!(active_per_kyoku.len(), expected_active_kyokus);
    assert!(active_per_kyoku.values().all(|&c| c == 1));

    // 2. Reservoir mode preserves sentinel + exact valid count.
    let mut sub_res_opts = sub_opts_a;
    sub_res_opts.reservoir_decisions = 64;
    let d_res = drain(sub_res_opts);
    assert_eq!(d_res.leg.len(), n_dec);
    let mut res_valid = 0usize;
    for d in 0..n_dec {
        let t = &d_res.st4[d * 4..(d + 1) * 4];
        if t[0] >= 0.0 {
            res_valid += 1;
            assert!(d_res.leg[d] > 1);
            let s: f32 = t.iter().sum();
            assert!((s - 1.0).abs() < 1e-5);
        } else {
            assert_eq!(t, &[-1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32]);
        }
    }
    assert_eq!(res_valid, expected_active_kyokus);

    // 3. Validation stream (use_val=1) NEVER subsamples even when critic_subsample_kyoku=1.
    let mut val_base_opts = base_opts;
    val_base_opts.use_val = 1;
    let d_val_base = drain(val_base_opts);
    let mut val_sub_opts = val_base_opts;
    val_sub_opts.critic_subsample_kyoku = 1;
    let d_val_sub = drain(val_sub_opts);
    assert_eq!(d_val_sub.leg.len(), n_dec);
    assert!(
        d_val_sub.st4.as_chunks::<4>().0.iter().all(|t| {
            let s: f32 = t.iter().sum();
            t[0] >= 0.0 && (s - 1.0).abs() < 1e-5
        }),
        "validation stream must have zero masked critic targets"
    );
    assert_eq!(d_val_sub.st4, d_val_base.st4);

    // 4. Determinism: identical seed => identical mask; different seed => shifted turn selection.
    let d_sub_a2 = drain(sub_opts_a);
    assert_eq!(
        d_sub_a2.st4, d_sub_a1.st4,
        "same seed must produce identical masked positions"
    );

    let mut sub_opts_b = sub_opts_a;
    sub_opts_b.shuffle_seed = 202;
    let d_sub_b = drain(sub_opts_b);
    let mask_b: Vec<bool> = d_sub_b
        .st4
        .as_chunks::<4>()
        .0
        .iter()
        .map(|t| t[0] >= 0.0)
        .collect();
    assert_eq!(
        mask_b.iter().filter(|&&v| v).count(),
        expected_active_kyokus
    );
    assert_ne!(
        mask_b, mask_a1,
        "different seed must shift per-kyoku turn selection"
    );

    // SAFETY: `manifest` was allocated by `h3_bc_index_corpus_filtered`.
    unsafe { h3_bc_manifest_free(manifest) };
    let _ = fs::remove_dir_all(&base);
}
