use std::ffi::{CString, c_int};
use std::fs;
use std::path::PathBuf;
use std::ptr;
use std::thread;

use super::tests::{last_err_string, sample_two_kyoku_mjai, verify_decision_invariants};
use super::*;
use crate::augment::{S3GuardMode, raw_decision_s3_guard_mode};
use crate::ffi::corpus::{
    H3BcManifest, H3BcManifestSummary, h3_bc_index_corpus, h3_bc_manifest_free,
};
use crate::ffi::stream_v7::H3BcChunkMeta;
use crate::mahjax_wire::TILE_WITH_RED;
use crate::replay_v72::H3BcV72RawDecision;

#[test]
fn c_abi_v72_stream_reservoir_carryover_subsample_and_eb_weights() {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tmp")
        .join("hydra3_v72_stream_cabi_unit");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let n_games = 6usize;
    for g in 0..n_games {
        let s0 = 30_000 + (g as i32) * 1000;
        let body = sample_two_kyoku_mjai(
            [s0, 100_000 - s0 - 45_000, 23_000, 22_000],
            ["HiPlayer", "LoPlayer", "MidPlayer", "Unseen"],
        );
        fs::write(base.join(format!("game_{g:04}.mjai.json")), body).unwrap();
    }
    let eb_path = base.join("eb.tsv");
    fs::write(
        &eb_path,
        "player_name\tweight\nHiPlayer\t4.0\nLoPlayer\t0.1\nMidPlayer\t1.25\n",
    )
    .unwrap();

    let root_c = CString::new(base.to_str().unwrap()).unwrap();
    let eb_c = CString::new(eb_path.to_str().unwrap()).unwrap();
    let mut summary = H3BcManifestSummary {
        train_count: 0,
        val_count: 0,
        total_files: 0,
        skipped_non_mjai: 0,
        dupes_dropped: 0,
    };
    // SAFETY: Valid CString and writable summary pointer.
    let manifest = unsafe { h3_bc_index_corpus(root_c.as_ptr(), 77, 0, ptr::null(), &mut summary) };
    assert!(!manifest.is_null());
    assert_eq!(summary.train_count, n_games);

    let drain = |opts: H3BcV72StreamOpts, dst_cap: usize| -> Vec<H3BcV72RawDecision> {
        // SAFETY: `manifest` and `opts` are valid for this call.
        let st = unsafe { h3_bc_v72_stream_open(manifest, &opts) };
        assert!(!st.is_null(), "open failed: {}", last_err_string());
        let mut buf = vec![
            H3BcV72RawDecision {
                r#pub: Default::default(),
                all_hands_with_red: [[0; TILE_WITH_RED]; 4],
                pon_pos: [[-1; 4]; 4],
                pon_has_red: [[0; 4]; 4],
                term_ranks4: [0; 4],
                chosen_action_id: 0,
                forced: 0,
                critic_keep: 0,
                pad0: 0,
                kyoku_delta_pts: 0,
                actor_weight: 0.0,
                final_scores4: [0; 4],
            };
            dst_cap
        ];
        let dst = H3BcV72ChunkDst {
            decisions: buf.as_mut_ptr(),
            decisions_cap: buf.len(),
        };
        let mut out = Vec::new();
        let mut meta = H3BcChunkMeta {
            decisions: 0,
            action_rows: 0,
            games_completed: 0,
            games_skipped: 0,
            next_game_cursor: 0,
            next_decision_offset: 0,
            max_readout_tokens: 0,
        };
        loop {
            // SAFETY: `st`, `dst`, and `meta` are valid.
            let rc = unsafe { h3_bc_v72_stream_next(st, &dst, &mut meta) };
            if rc == 0 {
                break;
            }
            assert_eq!(rc, 1, "stream_next error: {}", last_err_string());
            assert!(meta.decisions > 0 && meta.decisions <= dst_cap);
            out.extend_from_slice(&buf[..meta.decisions]);
        }
        // SAFETY: `st` is a live handle.
        unsafe {
            h3_bc_v72_stream_close(st);
        }
        out
    };

    let base_opts = H3BcV72StreamOpts {
        use_val: 0,
        chunk_decisions: 16,
        num_workers: 2,
        start_game: 0,
        start_decision: 0,
        has_shuffle_seed: 1,
        shuffle_seed: 999,
        reservoir_decisions: 64,
        player_weights_path_or_null: eb_c.as_ptr(),
        actor_weight_min: 0.5,
        actor_weight_max: 2.0,
        critic_subsample_kyoku: 1,
        augment_mode: 0,
    };

    // 1. Determinism & tight carryover parity (dst_cap=5 vs dst_cap=32).
    let run_a = drain(base_opts, 32);
    let run_b = drain(base_opts, 5);
    assert_eq!(run_a.len(), run_b.len());
    assert!(run_a.len() >= n_games * 8);
    for (a, b) in run_a.iter().zip(run_b.iter()) {
        assert_eq!(a.final_scores4, b.final_scores4);
        assert_eq!(a.r#pub.seat, b.r#pub.seat);
        assert_eq!(a.chosen_action_id, b.chosen_action_id);
        assert_eq!(a.critic_keep, b.critic_keep);
        assert_eq!(a.actor_weight, b.actor_weight);
    }

    // 2. Verify reservoir mixed multiple games inside the first 16 decisions.
    let distinct_games_first_chunk: std::collections::BTreeSet<i32> =
        run_a[..16].iter().map(|d| d.final_scores4[0]).collect();
    assert!(
        distinct_games_first_chunk.len() >= 2,
        "reservoir shuffle must interleave games, got {distinct_games_first_chunk:?}"
    );

    // 3. Verify critic_subsample_kyoku kept exactly 1 non-forced turn per kyoku (2 per game).
    let kept_total: usize = run_a.iter().filter(|d| d.critic_keep == 1).count();
    assert_eq!(
        kept_total,
        n_games * 2,
        "expected exactly 1 critic_keep per kyoku ({} total), got {kept_total}",
        n_games * 2
    );
    assert!(
        run_a.iter().all(|d| !(d.forced == 1 && d.critic_keep == 1)),
        "forced turns must never be kept when critic_subsample_kyoku is enabled"
    );

    // 4. Verify EB player weights clamping ([0.5, 2.0]).
    for dec in &run_a {
        verify_decision_invariants(dec);
        let exp_w = match dec.r#pub.seat {
            0 => 2.0f32,
            1 => 0.5f32,
            2 => 1.25f32,
            _ => 1.0f32,
        };
        assert!(
            (dec.actor_weight - exp_w).abs() < 1e-6,
            "seat {} expected weight {exp_w}, got {}",
            dec.r#pub.seat,
            dec.actor_weight
        );
    }

    // 5. Verify sequential mode (reservoir_decisions=0) + start_decision resume parity.
    let seq_opts = H3BcV72StreamOpts {
        reservoir_decisions: 0,
        critic_subsample_kyoku: 0,
        ..base_opts
    };
    let seq_all = drain(seq_opts, 32);
    assert_eq!(seq_all.len(), run_a.len());
    assert!(
        seq_all.iter().all(|d| d.critic_keep == 1),
        "critic_keep must stay 1 when critic_subsample_kyoku == 0"
    );
    let resume_opts = H3BcV72StreamOpts {
        start_game: 0,
        start_decision: 3,
        ..seq_opts
    };
    let seq_resumed = drain(resume_opts, 7);
    assert_eq!(seq_resumed.len(), seq_all.len() - 3);
    for (a, b) in seq_all[3..].iter().zip(seq_resumed.iter()) {
        assert_eq!(a.final_scores4, b.final_scores4);
        assert_eq!(a.r#pub.seat, b.r#pub.seat);
        assert_eq!(a.chosen_action_id, b.chosen_action_id);
    }

    // 6. Verify rapid cancel + close never deadlocks.
    for _ in 0..6 {
        // SAFETY: `manifest` and `base_opts` are valid.
        let st = unsafe { h3_bc_v72_stream_open(manifest, &base_opts) };
        assert!(!st.is_null());
        thread::yield_now();
        // SAFETY: `st` is a live handle.
        unsafe {
            h3_bc_v72_stream_cancel(st);
            h3_bc_v72_stream_close(st);
        }
    }

    // SAFETY: `manifest` is a live handle.
    unsafe {
        h3_bc_manifest_free(manifest);
    }
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn c_abi_v72_stream_augment_modes_and_validation() {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tmp")
        .join("hydra3_v72_stream_augment_unit");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    // Game 0: standard non-green game (< 6 green tiles per seat -> FullS3 allowed in mode 2).
    let g_normal = sample_two_kyoku_mjai([30000, 25000, 23000, 22000], ["A", "B", "C", "D"]);
    // Game 1: seat 0 holds 6 green tiles (2s, 3s, 4s, 6s, 8s, F) -> Ryuuiisou guard forces MpOnly.
    let g_green = concat!(
        r#"{"type":"start_game","names":["A","B","C","D"]}"#,
        "\n",
        r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"2s","tehais":[["2s","3s","4s","6s","8s","F","1m","2m","3m","4m","5m","6m","E"],["1p","2p","3p","4p","5p","6p","7p","8p","9p","1m","2m","3m","S"],["1m","2m","3m","7m","8m","9m","1p","2p","3p","7p","8p","9p","W"],["4m","5m","6m","7m","8m","9m","1s","5s","7s","9s","P","P","N"]]}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"9m"}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"9m","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":1,"pai":"S"}"#,
        "\n",
        r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":true}"#,
        "\n",
        r#"{"type":"ryukyoku","reason":"fanpai","scores":[25000,25000,25000,25000]}"#,
        "\n",
        r#"{"type":"end_kyoku"}"#,
        "\n",
        r#"{"type":"end_game"}"#,
        "\n"
    );
    for g in 0..8usize {
        let body = if g == 0 { g_green } else { g_normal.as_str() };
        fs::write(base.join(format!("aug_{g:04}.mjai.json")), body).unwrap();
    }

    let root_c = CString::new(base.to_str().unwrap()).unwrap();
    let mut summary = H3BcManifestSummary {
        train_count: 0,
        val_count: 0,
        total_files: 0,
        skipped_non_mjai: 0,
        dupes_dropped: 0,
    };
    // SAFETY: Valid CString and writable summary pointer.
    let manifest =
        unsafe { h3_bc_index_corpus(root_c.as_ptr(), 123, 0, ptr::null(), &mut summary) };
    assert!(!manifest.is_null());
    assert_eq!(summary.train_count, 8);

    let drain_stream = |target_manifest: *const H3BcManifest,
                        use_val: c_int,
                        augment_mode: c_int,
                        shuffle_seed: u64|
     -> Vec<H3BcV72RawDecision> {
        let opts = H3BcV72StreamOpts {
            use_val,
            chunk_decisions: 32,
            num_workers: 2,
            start_game: 0,
            start_decision: 0,
            has_shuffle_seed: 0,
            shuffle_seed,
            reservoir_decisions: 0,
            player_weights_path_or_null: ptr::null(),
            actor_weight_min: 1.0,
            actor_weight_max: 1.0,
            critic_subsample_kyoku: 0,
            augment_mode,
        };
        // SAFETY: Valid manifest and opts.
        let st = unsafe { h3_bc_v72_stream_open(target_manifest, &opts) };
        assert!(!st.is_null(), "open failed: {}", last_err_string());
        let mut buf = vec![
            H3BcV72RawDecision {
                r#pub: Default::default(),
                all_hands_with_red: [[0; TILE_WITH_RED]; 4],
                pon_pos: [[-1; 4]; 4],
                pon_has_red: [[0; 4]; 4],
                term_ranks4: [0; 4],
                chosen_action_id: 0,
                forced: 0,
                critic_keep: 0,
                pad0: 0,
                kyoku_delta_pts: 0,
                actor_weight: 0.0,
                final_scores4: [0; 4],
            };
            64
        ];
        let dst = H3BcV72ChunkDst {
            decisions: buf.as_mut_ptr(),
            decisions_cap: buf.len(),
        };
        let mut out = Vec::new();
        let mut meta = H3BcChunkMeta {
            decisions: 0,
            action_rows: 0,
            games_completed: 0,
            games_skipped: 0,
            next_game_cursor: 0,
            next_decision_offset: 0,
            max_readout_tokens: 0,
        };
        loop {
            // SAFETY: Valid stream, dst, and meta.
            let rc = unsafe { h3_bc_v72_stream_next(st, &dst, &mut meta) };
            if rc == 0 {
                break;
            }
            assert_eq!(rc, 1, "next failed: {}", last_err_string());
            out.extend_from_slice(&buf[..meta.decisions]);
        }
        // SAFETY: Live handle.
        unsafe {
            h3_bc_v72_stream_close(st);
        }
        out
    };
    let drain_seq = |augment_mode: c_int, shuffle_seed: u64| -> Vec<H3BcV72RawDecision> {
        drain_stream(manifest, 0, augment_mode, shuffle_seed)
    };

    // 1. Invalid augment_mode values are rejected cleanly.
    for bad_mode in [-1, 3, 99] {
        let bad_opts = H3BcV72StreamOpts {
            use_val: 0,
            chunk_decisions: 16,
            num_workers: 1,
            start_game: 0,
            start_decision: 0,
            has_shuffle_seed: 0,
            shuffle_seed: 0,
            reservoir_decisions: 0,
            player_weights_path_or_null: ptr::null(),
            actor_weight_min: 1.0,
            actor_weight_max: 1.0,
            critic_subsample_kyoku: 0,
            augment_mode: bad_mode,
        };
        // SAFETY: Valid manifest and opts.
        let st = unsafe { h3_bc_v72_stream_open(manifest, &bad_opts) };
        assert!(st.is_null(), "bad augment_mode {bad_mode} must fail");
        assert!(last_err_string().contains("augment_mode"));
    }

    // 2. Mode 0 vs Mode 1 (MpOnly) vs Mode 2 (RyuuiisouGuardedS3).
    let seed = 2026_1226u64;
    let decs_off = drain_seq(0, seed);
    let decs_mp = drain_seq(1, seed);
    let decs_s3 = drain_seq(2, seed);
    assert_eq!(decs_off.len(), decs_mp.len());
    assert_eq!(decs_off.len(), decs_s3.len());

    let mut sou_moved_in_mp = false;
    let mut sou_moved_in_s3 = false;
    let mut green_checked = 0usize;
    for i in 0..decs_off.len() {
        verify_decision_invariants(&decs_off[i]);
        verify_decision_invariants(&decs_mp[i]);
        verify_decision_invariants(&decs_s3[i]);
        // In mode 1 (MpOnly), Souzu counts (18..27 and 36) never change on any decision.
        for s in 0..4usize {
            if decs_mp[i].all_hands_with_red[s][18..27] != decs_off[i].all_hands_with_red[s][18..27]
                || decs_mp[i].all_hands_with_red[s][36] != decs_off[i].all_hands_with_red[s][36]
            {
                sou_moved_in_mp = true;
            }
            if decs_s3[i].all_hands_with_red[s][18..27] != decs_off[i].all_hands_with_red[s][18..27]
            {
                sou_moved_in_s3 = true;
            }
        }
        // Any decision guarded by Ryuuiisou (max_green >= 6) must keep Souzu fixed in mode 2!
        if raw_decision_s3_guard_mode(&decs_off[i]) == S3GuardMode::MpOnly {
            green_checked += 1;
            for s in 0..4usize {
                assert_eq!(
                    decs_s3[i].all_hands_with_red[s][18..27],
                    decs_off[i].all_hands_with_red[s][18..27],
                    "guarded green decision {i} must keep Souzu untouched"
                );
            }
        }
    }
    assert!(!sou_moved_in_mp, "mode 1 (MpOnly) must never move Souzu");
    assert!(
        sou_moved_in_s3,
        "mode 2 (RyuuiisouGuardedS3) must move Souzu on non-green decisions"
    );
    assert!(
        green_checked >= 1,
        "expected >= 1 publicly guarded green decision tested, got {green_checked}"
    );

    // 3. Validation streams (use_val = 1) must NEVER augment even if caller sets augment_mode = 2.
    let mut val_summary = H3BcManifestSummary {
        train_count: 0,
        val_count: 0,
        total_files: 0,
        skipped_non_mjai: 0,
        dupes_dropped: 0,
    };
    // SAFETY: Valid CString and writable summary pointer.
    let val_manifest =
        unsafe { h3_bc_index_corpus(root_c.as_ptr(), 123, 4, ptr::null(), &mut val_summary) };
    assert!(!val_manifest.is_null());
    assert_eq!(val_summary.val_count, 4);
    let val_off = drain_stream(val_manifest, 1, 0, seed);
    let val_aug2 = drain_stream(val_manifest, 1, 2, seed);
    assert!(!val_off.is_empty());
    assert_eq!(val_off.len(), val_aug2.len());
    for (i, (a, b)) in val_off.iter().zip(val_aug2.iter()).enumerate() {
        assert_eq!(a.r#pub.scores, b.r#pub.scores, "val dec {i} scores");
        assert_eq!(
            a.r#pub.river_pos, b.r#pub.river_pos,
            "val dec {i} river_pos"
        );
        assert_eq!(
            a.r#pub.riichi_pos, b.r#pub.riichi_pos,
            "val dec {i} riichi_pos"
        );
        assert_eq!(
            a.r#pub.meld_call_pos, b.r#pub.meld_call_pos,
            "val dec {i} meld_call_pos"
        );
        assert_eq!(a.r#pub.valid, b.r#pub.valid);
        assert_eq!(a.r#pub.seat, b.r#pub.seat);
        assert_eq!(a.r#pub.round_index, b.r#pub.round_index);
        assert_eq!(a.r#pub.dealer, b.r#pub.dealer);
        assert_eq!(a.r#pub.honba, b.r#pub.honba);
        assert_eq!(a.r#pub.kyotaku, b.r#pub.kyotaku);
        assert_eq!(a.r#pub.live_wall, b.r#pub.live_wall);
        assert_eq!(a.r#pub.dora_len, b.r#pub.dora_len);
        assert_eq!(a.r#pub.dora, b.r#pub.dora);
        assert_eq!(a.r#pub.last_draw, b.r#pub.last_draw);
        assert_eq!(a.r#pub.last_player, b.r#pub.last_player);
        assert_eq!(a.r#pub.target_tile, b.r#pub.target_tile);
        assert_eq!(a.r#pub.kan_declared, b.r#pub.kan_declared);
        assert_eq!(a.r#pub.is_after_kan, b.r#pub.is_after_kan);
        assert_eq!(a.r#pub.is_chankan, b.r#pub.is_chankan);
        assert_eq!(a.r#pub.init_wind, b.r#pub.init_wind);
        assert_eq!(a.r#pub.seat_wind, b.r#pub.seat_wind);
        assert_eq!(a.r#pub.riichi_declared, b.r#pub.riichi_declared);
        assert_eq!(a.r#pub.riichi_accepted, b.r#pub.riichi_accepted);
        assert_eq!(a.r#pub.double_riichi, b.r#pub.double_riichi);
        assert_eq!(a.r#pub.ippatsu, b.r#pub.ippatsu);
        assert_eq!(a.r#pub.furiten_by_discard, b.r#pub.furiten_by_discard);
        assert_eq!(a.r#pub.furiten_by_pass, b.r#pub.furiten_by_pass);
        assert_eq!(a.r#pub.n_kan, b.r#pub.n_kan);
        assert_eq!(a.r#pub.hero_hand_with_red, b.r#pub.hero_hand_with_red);
        assert_eq!(a.r#pub.river_len, b.r#pub.river_len);
        assert_eq!(a.r#pub.river_tile37, b.r#pub.river_tile37);
        assert_eq!(a.r#pub.river_flags, b.r#pub.river_flags);
        assert_eq!(a.r#pub.meld_len, b.r#pub.meld_len);
        assert_eq!(a.r#pub.meld_kind, b.r#pub.meld_kind);
        assert_eq!(a.r#pub.meld_faces, b.r#pub.meld_faces);
        assert_eq!(a.r#pub.meld_red, b.r#pub.meld_red);
        assert_eq!(a.r#pub.meld_called_slot, b.r#pub.meld_called_slot);
        assert_eq!(a.r#pub.meld_source_abs, b.r#pub.meld_source_abs);
        assert_eq!(a.r#pub.pon_count, b.r#pub.pon_count);
        assert_eq!(a.r#pub.legal_mask, b.r#pub.legal_mask);
        assert_eq!(a.all_hands_with_red, b.all_hands_with_red);
        assert_eq!(a.pon_pos, b.pon_pos);
        assert_eq!(a.pon_has_red, b.pon_has_red);
        assert_eq!(a.term_ranks4, b.term_ranks4);
        assert_eq!(a.chosen_action_id, b.chosen_action_id);
        assert_eq!(a.forced, b.forced);
        assert_eq!(a.critic_keep, b.critic_keep);
        assert_eq!(a.pad0, b.pad0);
        assert_eq!(a.kyoku_delta_pts, b.kyoku_delta_pts);
        assert_eq!(a.actor_weight.to_bits(), b.actor_weight.to_bits());
        assert_eq!(a.final_scores4, b.final_scores4);
    }

    // SAFETY: Live manifest handles.
    unsafe {
        h3_bc_manifest_free(val_manifest);
        h3_bc_manifest_free(manifest);
    }
    let _ = fs::remove_dir_all(&base);
}
