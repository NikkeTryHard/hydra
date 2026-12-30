use super::*;

#[test]
fn c_abi_v71_stream_end_to_end_reservoir_augment_grp_eb_and_tight_dst() {
    let houou = Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
    if !houou.is_dir() {
        return;
    }
    let mut src_files: Vec<PathBuf> = fs::read_dir(houou)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")))
        .collect();
    src_files.sort();
    let chosen_files: Vec<PathBuf> = src_files.into_iter().take(6).collect();
    assert!(chosen_files.len() >= 4, "need >= 4 Houou 2025 files");

    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tmp")
        .join("hydra3_bc_v71_stream_cabi_unit");
    let _ = fs::remove_dir_all(&base);
    let tr_dir = base.join("tenhou-houou-2025");
    let va_dir = base.join("tenhou-houou-2026");
    fs::create_dir_all(&tr_dir).unwrap();
    fs::create_dir_all(&va_dir).unwrap();

    #[cfg(unix)]
    {
        for (i, src) in chosen_files.iter().enumerate() {
            let dst_dir = if i == 0 { &va_dir } else { &tr_dir };
            let link = dst_dir.join(src.file_name().unwrap());
            std::os::unix::fs::symlink(src, &link).unwrap();
        }
    }
    #[cfg(not(unix))]
    {
        for (i, src) in chosen_files.iter().enumerate() {
            let dst_dir = if i == 0 { &va_dir } else { &tr_dir };
            let dst = dst_dir.join(src.file_name().unwrap());
            fs::copy(src, &dst).unwrap();
        }
    }

    // Write a valid 2-layer H3GRP1 binary (input=7, hidden=8, layers=2, out=24).
    let grp_path = base.join("grp_test.bin");
    {
        let hidden = 8usize;
        let layers = 2usize;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(GRP_MAGIC);
        bytes.extend_from_slice(&(GRP_INPUT_DIM as u32).to_le_bytes());
        bytes.extend_from_slice(&(hidden as u32).to_le_bytes());
        bytes.extend_from_slice(&(layers as u32).to_le_bytes());
        bytes.extend_from_slice(&(GRP_OUT_DIM as u32).to_le_bytes());
        let mut k = 1u32;
        let total_floats = (3 * hidden * GRP_INPUT_DIM + 3 * hidden * hidden + 6 * hidden)
            + (3 * hidden * hidden + 3 * hidden * hidden + 6 * hidden)
            + (GRP_OUT_DIM * hidden + GRP_OUT_DIM);
        for _ in 0..total_floats {
            k = k.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = (((k >> 8) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.25;
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(&grp_path, &bytes).unwrap();
    }

    // Extract a real player name from one of the training games to test EB lookup + clamping.
    let sample_raw = read_mjai_file(&chosen_files[1]).unwrap();
    let sample_game = replay_mjai_jsonl_v71(&sample_raw, None).unwrap();
    let real_name_hi = sample_game.names[0].clone();
    let real_name_lo = sample_game.names[1].clone();
    assert!(
        !real_name_hi.is_empty(),
        "real Houou 2025 game must carry player names"
    );
    assert!(
        sample_game.kyokus.len() >= 4,
        "real Houou game must have >= 4 kyokus"
    );

    let eb_path = base.join("eb_test.tsv");
    fs::write(
        &eb_path,
        format!(
            "# test eb weights\nplayer_name\tweight\tgames\tavg_rank\n{real_name_hi}\t3.50\t800\t2.25\n{real_name_lo}\t0.10\t400\t2.75\n"
        ),
    )
    .unwrap();

    let root_c = CString::new(base.to_str().unwrap()).unwrap();
    let allow_c = CString::new("tenhou-houou-2025").unwrap();
    let val_c = CString::new("tenhou-houou-2026").unwrap();
    let grp_c = CString::new(grp_path.to_str().unwrap()).unwrap();
    let eb_c = CString::new(eb_path.to_str().unwrap()).unwrap();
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
            123,
            0,
            ptr::null(),
            allow_c.as_ptr(),
            val_c.as_ptr(),
            1,
            &mut summary,
        )
    };
    assert!(!manifest.is_null(), "manifest must not be null");
    assert!(summary.train_count >= 3, "expected >= 3 train games");
    assert_eq!(summary.val_count, 1);

    struct DrainedStream {
        toks: Vec<u16>,
        acts: Vec<i8>,
        leg: Vec<u8>,
        ch: Vec<u8>,
        st4: Vec<f32>,
        aw: Vec<f32>,
        chunks: usize,
    }

    let drain_stream = |opts: H3BcV71StreamOpts,
                        dst_max_decs: usize,
                        dst_max_act_rows: usize,
                        nullable_beliefs: bool|
     -> DrainedStream {
        // SAFETY: `manifest` and `&opts` (and its CString pointers) are valid during `open`.
        let st = unsafe { h3_bc_v71_stream_open(manifest, &opts) };
        // SAFETY: `h3_bc_last_error` returns a valid NUL-terminated thread-local string.
        assert!(!st.is_null(), "open failed: {:?}", unsafe {
            CStr::from_ptr(h3_bc_last_error())
        });
        let mut toks_buf = vec![0u16; dst_max_decs * TOKEN_ELEMS_V71];
        let mut acts_buf = vec![0i8; dst_max_act_rows * ACTION_WIDTH];
        let mut offs_buf = vec![0u32; dst_max_decs];
        let mut leg_buf = vec![0u8; dst_max_decs];
        let mut ch_buf = vec![0u8; dst_max_decs];
        let mut st4_buf = vec![0.0f32; dst_max_decs * 4];
        let mut fr_buf = vec![0u8; dst_max_decs];
        let mut aw_buf = vec![0.0f32; dst_max_decs];
        let mut frc_buf = vec![0u8; dst_max_decs];
        let mut b1_buf = vec![0u8; dst_max_decs * TILE_FACES];
        let mut b2a_buf = vec![0u8; dst_max_decs * 3];
        let mut b2b_buf = vec![0u64; dst_max_decs * 3];
        let mut b3d_buf = vec![0.0f32; dst_max_decs];
        let mut b3o_buf = vec![0u8; dst_max_decs];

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
            b1_owner_u8: if nullable_beliefs {
                ptr::null_mut()
            } else {
                b1_buf.as_mut_ptr()
            },
            b1_owner_cap: if nullable_beliefs { 0 } else { b1_buf.len() },
            b2a_tenpai_u8: if nullable_beliefs {
                ptr::null_mut()
            } else {
                b2a_buf.as_mut_ptr()
            },
            b2a_tenpai_cap: if nullable_beliefs { 0 } else { b2a_buf.len() },
            b2b_waits_u64: if nullable_beliefs {
                ptr::null_mut()
            } else {
                b2b_buf.as_mut_ptr()
            },
            b2b_waits_cap: if nullable_beliefs { 0 } else { b2b_buf.len() },
            b3_delta_f32: if nullable_beliefs {
                ptr::null_mut()
            } else {
                b3d_buf.as_mut_ptr()
            },
            b3_delta_cap: if nullable_beliefs { 0 } else { b3d_buf.len() },
            b3_outcome_u8: if nullable_beliefs {
                ptr::null_mut()
            } else {
                b3o_buf.as_mut_ptr()
            },
            b3_outcome_cap: if nullable_beliefs { 0 } else { b3o_buf.len() },
        };

        let mut all_toks = Vec::new();
        let mut all_acts = Vec::new();
        let mut all_leg = Vec::new();
        let mut all_ch = Vec::new();
        let mut all_st4 = Vec::new();
        let mut all_fr = Vec::new();
        let mut all_aw = Vec::new();
        let mut chunks = 0usize;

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
            // SAFETY: `st`, `&dst`, and `&mut meta` point to valid live buffers with matching capacities.
            let rc = unsafe { h3_bc_v71_stream_next(st, &dst, &mut meta) };
            if rc == 0 {
                break;
            }
            // SAFETY: `h3_bc_last_error` returns a valid NUL-terminated thread-local string.
            assert_eq!(rc, 1, "stream_next failed: {:?}", unsafe {
                CStr::from_ptr(h3_bc_last_error())
            });
            chunks += 1;
            assert!(meta.decisions > 0 && meta.decisions <= dst_max_decs);
            assert!(meta.action_rows <= dst_max_act_rows);
            assert_eq!(meta.max_readout_tokens, 39);
            let mut exp_off = 0u32;
            for i in 0..meta.decisions {
                assert_eq!(offs_buf[i], exp_off);
                let lc = leg_buf[i];
                assert!(lc >= 1);
                assert!(ch_buf[i] < lc);
                assert_eq!(frc_buf[i], u8::from(lc == 1));
                assert!(fr_buf[i] <= 3, "final_rank_u8 must be 0..=3");
                let s: f32 = st4_buf[i * 4..(i + 1) * 4].iter().sum();
                assert!((s - 1.0).abs() < 1e-4, "soft_target4 sum={s}");
                exp_off += u32::from(lc);
            }
            assert_eq!(exp_off as usize, meta.action_rows);
            for r in 0..meta.action_rows {
                let aid = acts_buf[r * ACTION_WIDTH] as u8;
                assert_ne!(aid, ACTION_RIICHI as u8);
                assert!(aid < 125);
            }
            if !nullable_beliefs {
                assert!(
                    b1_buf[..meta.decisions * TILE_FACES]
                        .iter()
                        .all(|&v| v <= 3 || v == 255)
                );
                for i in 0..meta.decisions * 3 {
                    assert_eq!(b2a_buf[i] != 0, b2b_buf[i] != 0);
                }
                assert!(
                    b3d_buf[..meta.decisions]
                        .iter()
                        .all(|&v| (-1.0..=1.0).contains(&v))
                );
                assert!(b3o_buf[..meta.decisions].iter().all(|&v| v <= 3));
            }

            all_toks.extend_from_slice(&toks_buf[..meta.decisions * TOKEN_ELEMS_V71]);
            all_acts.extend_from_slice(&acts_buf[..meta.action_rows * ACTION_WIDTH]);
            all_leg.extend_from_slice(&leg_buf[..meta.decisions]);
            all_ch.extend_from_slice(&ch_buf[..meta.decisions]);
            all_st4.extend_from_slice(&st4_buf[..meta.decisions * 4]);
            all_fr.extend_from_slice(&fr_buf[..meta.decisions]);
            all_aw.extend_from_slice(&aw_buf[..meta.decisions]);
        }
        // SAFETY: `st` is a live handle returned by `h3_bc_v71_stream_open`.
        unsafe { h3_bc_v71_stream_close(st) };
        let _ = all_fr;
        DrainedStream {
            toks: all_toks,
            acts: all_acts,
            leg: all_leg,
            ch: all_ch,
            st4: all_st4,
            aw: all_aw,
            chunks,
        }
    };

    let base_opts = H3BcV71StreamOpts {
        use_val: 0,
        chunk_decisions: 512,
        max_action_rows: 512 * 16,
        num_workers: 2,
        start_game: 0,
        start_decision: 0,
        has_shuffle_seed: 1,
        shuffle_seed: 99,
        reservoir_decisions: 0,
        augment_mode: 0,
        grp_lambda_mc: 0.20,
        assets_dir_or_null: ptr::null(),
        grp_weights_path_or_null: grp_c.as_ptr(),
        player_weights_path_or_null: eb_c.as_ptr(),
        actor_weight_min: 0.5,
        actor_weight_max: 2.0,
        critic_subsample_kyoku: 0,
    };

    // 1. Sequential mode (augment=0) with GRP + EB.
    let d0 = drain_stream(base_opts, 512, 512 * 16, false);
    assert!(
        d0.leg.len() >= 1000,
        "expected >= 1000 train decisions, got {}",
        d0.leg.len()
    );
    let soft_count = d0
        .st4
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|t| t.iter().all(|&p| p < 0.999))
        .count();
    assert!(
        soft_count > d0.leg.len() / 2,
        "expected majority soft GRP targets, got {soft_count}"
    );
    assert!(d0.aw.iter().all(|&w| (0.5..=2.0).contains(&w)));
    assert!(
        d0.aw.iter().any(|&w| (w - 2.0).abs() < 1e-6),
        "expected clamped hi weight 2.0"
    );
    assert!(
        d0.aw.iter().any(|&w| (w - 0.5).abs() < 1e-6),
        "expected clamped lo weight 0.5"
    );

    // 2. Deterministic augment_mode=1 must match applying h3_bc_v71_augment_mp_swap_test to mode=0!
    let mut opts_aug1 = base_opts;
    opts_aug1.augment_mode = 1;
    let d1 = drain_stream(opts_aug1, 512, 512 * 16, true);
    assert_eq!(d0.leg, d1.leg);
    assert_eq!(d0.ch, d1.ch);
    let mut tok0_swapped = d0.toks.clone();
    let mut act0_swapped = d0.acts.clone();
    let mut row_cursor = 0usize;
    for (d, &lc_u8) in d0.leg.iter().enumerate() {
        let lc = usize::from(lc_u8);
        // SAFETY: `tok0_swapped` and `act0_swapped` have sufficient writable elements at offsets.
        let rc = unsafe {
            h3_bc_v71_augment_mp_swap_test(
                tok0_swapped.as_mut_ptr().add(d * TOKEN_ELEMS_V71),
                act0_swapped.as_mut_ptr().add(row_cursor * ACTION_WIDTH),
                lc,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        assert_eq!(rc, 0);
        row_cursor += lc;
    }
    assert_eq!(
        tok0_swapped, d1.toks,
        "augment_mode=1 tokens must match C ABI test hook bit-for-bit"
    );
    assert_eq!(
        act0_swapped, d1.acts,
        "augment_mode=1 actions must match C ABI test hook bit-for-bit"
    );

    // 3. Reservoir mode + tight dst.actions_cap_i8 carryover -> exact conservation, 0 drops!
    let mut opts_res = base_opts;
    opts_res.reservoir_decisions = 1024;
    opts_res.augment_mode = 2;
    let dr = drain_stream(opts_res, 512, 400, false);
    assert_eq!(
        dr.leg.len(),
        d0.leg.len(),
        "reservoir + tight dst carryover must conserve 100% of decisions"
    );
    assert!(
        dr.chunks >= 5,
        "tight dst_max_act_rows=400 must trigger carryover splits"
    );

    // 4. Validation mode (use_val=1) ignores reservoir_decisions > 0 and stays deterministic.
    let mut opts_val = base_opts;
    opts_val.use_val = 1;
    opts_val.reservoir_decisions = 2048;
    let dv1 = drain_stream(opts_val, 512, 512 * 16, true);
    let dv2 = drain_stream(opts_val, 512, 512 * 16, true);
    assert!(!dv1.leg.is_empty());
    assert_eq!(dv1.leg, dv2.leg);
    assert_eq!(
        dv1.toks, dv2.toks,
        "use_val=1 must be strictly deterministic"
    );

    // 5. Cancel + close exercises clean early shutdown.
    // SAFETY: `manifest` and `&opts_res` are valid for `open`, `cancel`, and `close`.
    unsafe {
        let st_cancel = h3_bc_v71_stream_open(manifest, &opts_res);
        assert!(!st_cancel.is_null(), "cancel-test open must succeed");
        h3_bc_v71_stream_cancel(st_cancel);
        h3_bc_v71_stream_close(st_cancel);
    }

    // SAFETY: `manifest` was allocated by `h3_bc_index_corpus_filtered`.
    unsafe { h3_bc_manifest_free(manifest) };
    let _ = fs::remove_dir_all(&base);
}
