use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::ptr;

use super::*;
use crate::decompress::read_mjai_file;
use crate::grp_eb::{GRP_INPUT_DIM, GRP_MAGIC, GRP_OUT_DIM};
use crate::mahjax_wire::{
    ACTION_RIICHI, ACTION_TSUMOGIRI, ACTION_WIDTH, KIND_RIICHI_DISCARD, SOURCE_ABSENT, TILE_FACES,
    TOKEN_ELEMS, f32_to_bf16,
};
use crate::mahjax_wire_v71::{
    ACTION_RIICHI_DISCARD_FIRST, ACTION_RIICHI_TSUMOGIRI, RECENCY_STEP_LUT, RECENCY_TURN_LUT,
    TOKEN_ELEMS_V71, TOKEN_WIDTH_V71,
};
use crate::replay_v71::replay_mjai_jsonl_v71;

#[test]
fn c_abi_explicit_val_dirs_never_leaks_2026_into_train_when_val_games_zero() {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tmp")
        .join("hydra3_bc_cabi_val_leak_unit");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(base.join("tenhou-houou-2025")).unwrap();
    fs::create_dir_all(base.join("tenhou-houou-2026")).unwrap();
    File::create(base.join("tenhou-houou-2025/2025010100gm-00a9-0000-aaaaaaaa.mjai.json.zst"))
        .unwrap();
    File::create(base.join("tenhou-houou-2026/2026010100gm-00a9-0000-bbbbbbbb.mjai.json.zst"))
        .unwrap();

    let root_c = CString::new(base.to_str().unwrap()).unwrap();
    let man_path = base.join("val2026.manifest");
    let man_c = CString::new(man_path.to_str().unwrap()).unwrap();
    let allow_c = CString::new("tenhou-houou-2025").unwrap();
    let val_c = CString::new("tenhou-houou-2026").unwrap();

    let mut summary = H3BcManifestSummary {
        train_count: 0,
        val_count: 0,
        total_files: 0,
        skipped_non_mjai: 0,
        dupes_dropped: 0,
    };
    // SAFETY: All CString and out-summary pointers are valid for the duration of the FFI call.
    let m1 = unsafe {
        h3_bc_index_corpus_filtered(
            root_c.as_ptr(),
            17,
            0,
            man_c.as_ptr(),
            allow_c.as_ptr(),
            val_c.as_ptr(),
            1,
            &mut summary,
        )
    };
    assert!(!m1.is_null(), "initial manifest build must succeed");
    assert_eq!(summary.train_count, 1);
    assert_eq!(summary.val_count, 1);
    // SAFETY: `m1` is a live handle returned by `h3_bc_index_corpus_filtered`.
    unsafe {
        assert!((*m1).inner.train_paths.iter().all(|p| !p.contains("2026")));
        assert!((*m1).inner.val_paths.iter().all(|p| p.contains("2026")));
        h3_bc_manifest_free(m1);
    }

    // Reload with identical args (val_games == 0): 0 2026 files in train, 1 in val.
    // SAFETY: All CString and out-summary pointers are valid for the duration of the FFI call.
    let m2 = unsafe {
        h3_bc_index_corpus_filtered(
            root_c.as_ptr(),
            17,
            0,
            man_c.as_ptr(),
            allow_c.as_ptr(),
            val_c.as_ptr(),
            1,
            &mut summary,
        )
    };
    assert!(!m2.is_null(), "matching manifest reload must succeed");
    assert_eq!(summary.train_count, 1);
    assert_eq!(summary.val_count, 1);
    // SAFETY: `m2` is a live handle returned by `h3_bc_index_corpus_filtered`.
    unsafe {
        assert!((*m2).inner.train_paths.iter().all(|p| !p.contains("2026")));
        h3_bc_manifest_free(m2);
    }

    // Reloading with val_dirs omitted (null) MUST fail filter_sig mismatch (never leak 2026!).
    // SAFETY: All CString and out-summary pointers are valid for the duration of the FFI call.
    let m_bad = unsafe {
        h3_bc_index_corpus_filtered(
            root_c.as_ptr(),
            17,
            0,
            man_c.as_ptr(),
            allow_c.as_ptr(),
            ptr::null(),
            1,
            &mut summary,
        )
    };
    assert!(m_bad.is_null(), "mismatched val_dirs must be rejected");
    // SAFETY: `h3_bc_last_error` returns a valid NUL-terminated thread-local C string.
    let err = unsafe {
        CStr::from_ptr(h3_bc_last_error())
            .to_string_lossy()
            .into_owned()
    };
    assert!(err.contains("filter_sig mismatch"), "unexpected err: {err}");

    // Legacy v1 manifest with 2026 in val + val_games == 0 + val_dirs == null MUST NOT leak 2026.
    let v1_path = base.join("v1.manifest");
    fs::write(
        &v1_path,
        "#hydra3.mjai.manifest.v1 2 0 0 1 1\n/x/tenhou-houou-2026/a.mjai.json\n/x/tenhou-houou-2025/b.mjai.json\n",
    )
    .unwrap();
    let v1_c = CString::new(v1_path.to_str().unwrap()).unwrap();
    // SAFETY: All CString and out-summary pointers are valid for the duration of the FFI call.
    let mv1 = unsafe {
        h3_bc_index_corpus_filtered(
            root_c.as_ptr(),
            17,
            0,
            v1_c.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            &mut summary,
        )
    };
    assert!(!mv1.is_null(), "v1 manifest reload must succeed");
    assert_eq!(summary.val_count, 1);
    assert_eq!(summary.train_count, 1);
    // SAFETY: `mv1` is a live handle returned by `h3_bc_index_corpus_filtered`.
    unsafe {
        assert!((*mv1).inner.train_paths.iter().all(|p| !p.contains("2026")));
        h3_bc_manifest_free(mv1);
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn c_abi_mjai_session_roundtrip() {
    let sess = h3_mjai_session_new();
    assert!(!sess.is_null(), "session allocation must succeed");
    // SAFETY: `sess` is a live handle and all stack output buffers meet required capacities.
    unsafe {
        assert_eq!(h3_mjai_session_reset_game(sess, 2, 0), 0);
        let evs = concat!(
            r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"#,
            r#""scores":[25000,25000,25000,25000],"dora_marker":"1m","#,
            r#""tehais":[["1m","2m","3m","4m","5mr","6m","1p","2p","3p","7s","8s","9s","E"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},"#,
            r#"{"type":"tsumo","actor":0,"pai":"E"}]"#
        );
        let mut toks = [0u16; TOKEN_ELEMS];
        let mut acts = [0i8; 64 * ACTION_WIDTH];
        let mut lc = 0u8;
        let mut ids = [0u8; 64];
        let rc = h3_mjai_session_encode(
            sess,
            2,
            evs.as_ptr().cast::<c_char>(),
            evs.len(),
            toks.as_mut_ptr(),
            acts.as_mut_ptr(),
            64,
            &mut lc,
            ids.as_mut_ptr(),
        );
        assert_eq!(
            rc,
            0,
            "encode failed: {:?}",
            CStr::from_ptr(h3_bc_last_error())
        );
        assert!(lc > 0);
        let mut buf = [0u8; 256];
        let mut jlen = 0usize;
        assert_eq!(
            h3_mjai_session_format_action(
                sess,
                2,
                ids[0],
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &mut jlen,
            ),
            0
        );
        let out = std::str::from_utf8(&buf[..jlen]).unwrap();
        assert!(out.contains("\"type\""), "unexpected reaction: {out}");
        // Illegal action ID 84 (PASS) on a draw turn must fail with -1.
        assert_eq!(
            h3_mjai_session_format_action(
                sess,
                2,
                84,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &mut jlen,
            ),
            -1
        );
        h3_mjai_session_free(sess);
    }
}

fn crc32_u16_le(vals: &[u16]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &v in vals {
        for b in v.to_le_bytes() {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
    }
    !crc
}

#[test]
fn v71_wire_lut_descriptors_beliefs_and_c_abi_houou_replay() {
    // 1. Exact Recency LUT verification & canonical checksums (shared with P2-A token_wire_v71.hpp).
    for (i, &v) in RECENCY_STEP_LUT.iter().enumerate() {
        assert_eq!(
            v,
            f32_to_bf16((-0.08_f64 * i as f64).exp() as f32),
            "STEP_LUT[{i}]"
        );
    }
    for (i, &v) in RECENCY_TURN_LUT.iter().enumerate() {
        assert_eq!(
            v,
            f32_to_bf16((-0.15_f64 * i as f64).exp() as f32),
            "TURN_LUT[{i}]"
        );
    }
    assert_eq!(crc32_u16_le(&RECENCY_STEP_LUT), 0x1C8E_9FF5);
    assert_eq!(
        RECENCY_STEP_LUT.iter().map(|&v| u64::from(v)).sum::<u64>(),
        3_677_465
    );
    assert_eq!(RECENCY_STEP_LUT.iter().fold(0u16, |a, &b| a ^ b), 0x070D);
    assert_eq!(crc32_u16_le(&RECENCY_TURN_LUT), 0x7E7C_D969);
    assert_eq!(
        RECENCY_TURN_LUT.iter().map(|&v| u64::from(v)).sum::<u64>(),
        506_220
    );
    assert_eq!(RECENCY_TURN_LUT.iter().fold(0u16, |a, &b| a ^ b), 0x01E8);

    // 2. Synthetic Turn-1 Double Riichi + open terminal Pon (1m) + Ankan (P) + post_riichi_turns + B1/B2/B3.
    let synth = concat!(
        r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["2m","3m","4m","5mr","6m","7m","2p","3p","4p","5s","6s","7s","E"],["1m","1m","P","P","P","P","1s","2s","3s","7s","8s","9s","S"],["1m","1m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","N"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}"#,
        "\n",
        // Seat 0 draws 1m, declares Turn-1 Double Riichi discarding 1m (tsumogiri -> act 124).
        // Seat 1 has 1m 1m so Seat 1 gets a Pon response window BEFORE ReachAccepted!
        r#"{"type":"tsumo","actor":0,"pai":"1m"}"#,
        "\n",
        r#"{"type":"reach","actor":0}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"1m","tsumogiri":true}"#,
        "\n",
        // Seat 1 calls Pon on 1m -> ReachAccepted arrives -> Seat 0's double_riichi promotes!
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
        // Seat 0 draws 9p and tsumogiris -> post_riichi_turns == 0 right before this discard, 1/18 after!
        r#"{"type":"tsumo","actor":0,"pai":"9p"}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"9p","tsumogiri":true}"#,
        "\n",
        // Seat 1 draws 8p, declares Ankan of P -> melds: open Pon(1m) + Ankan(P).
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
        // Seat 0 wins Ron on Seat 1's E!
        r#"{"type":"hora","actor":0,"target":1,"pai":"E","deltas":[12000,-12000,0,0]}"#,
        "\n",
        r#"{"type":"end_kyoku"}"#,
        "\n",
        r#"{"type":"end_game"}"#,
        "\n"
    );
    let g = replay_mjai_jsonl_v71(synth.as_bytes(), None).expect("synth v7.1 replay ok");
    assert!(
        g.legal_u8.len() >= 8,
        "expected >= 8 decisions, got {}",
        g.legal_u8.len()
    );
    // Decision 0: Seat 0 Turn-1 fused Riichi tsumogiri (124) on 1m (face 0, red 0).
    let off0 = g.offsets_u32[0] as usize;
    let lc0 = usize::from(g.legal_u8[0]);
    let c0 = usize::from(g.chosen_u8[0]);
    let row0 = &g.actions_i8[(off0 + c0) * ACTION_WIDTH..(off0 + c0 + 1) * ACTION_WIDTH];
    assert_eq!(
        row0,
        &[
            ACTION_RIICHI_TSUMOGIRI as i8,
            KIND_RIICHI_DISCARD as i8,
            SOURCE_ABSENT as i8,
            0,
            0,
            1,
            1,
            0,
            -1,
            -1,
            -1,
            0,
            0,
            0,
            0,
            0
        ],
        "fused riichi tsumogiri descriptor must match canonical §6 layout"
    );
    // Legacy ACTION_RIICHI (72) must NEVER appear in ANY row.
    for r in 0..(g.actions_i8.len() / ACTION_WIDTH) {
        assert_ne!(g.actions_i8[r * ACTION_WIDTH], ACTION_RIICHI as i8);
    }
    // Check Tile col 0 raw count (5m face=4 has hc=1 -> 1.0 = 0x3F80) and col 1 raw own_red (5mr -> 1.0).
    let t0 = &g.tokens_bf16[0..TOKEN_ELEMS_V71];
    assert_eq!(t0[4 * TOKEN_WIDTH_V71], 0x3F80);
    assert_eq!(t0[4 * TOKEN_WIDTH_V71 + 1], 0x3F80);
    // Decision 1: Seat 1's response to Seat 0's riichi 1m discard (BEFORE ReachAccepted).
    assert_eq!(g.seats_u8[1], 1);
    let t1 = &g.tokens_bf16[TOKEN_ELEMS_V71..2 * TOKEN_ELEMS_V71];
    // Rel seat 3 from seat 1 is seat 0 -> row 34 + 3 = 37: double_riichi (col 28) MUST be 0 before ReachAccepted!
    assert_eq!(
        t1[37 * TOKEN_WIDTH_V71 + 28],
        0,
        "double_riichi must be 0 before ReachAccepted"
    );
    assert_eq!(
        t1[37 * TOKEN_WIDTH_V71 + 27],
        0x3F80,
        "riichi_declared must be 1"
    );
    // Genbutsu for opp seat 0 (rel=3 -> tile col 28 + 2*6 = 40) on face 0 (1m): MUST be 1 even before/after call.
    assert_eq!(t1[40], 0x3F80);
    // Decision 2: Seat 1's post-Pon discard (AFTER ReachAccepted, 1m was called away = gray!).
    assert_eq!(g.seats_u8[2], 1);
    let t2 = &g.tokens_bf16[2 * TOKEN_ELEMS_V71..3 * TOKEN_ELEMS_V71];
    assert_eq!(
        t2[37 * TOKEN_WIDTH_V71 + 28],
        0x3F80,
        "double_riichi must promote after ReachAccepted"
    );
    assert_eq!(
        t2[37 * TOKEN_WIDTH_V71 + 30],
        0x3F80,
        "riichi_tile_called must be 1 after 1m Pon"
    );
    assert_eq!(
        t2[37 * TOKEN_WIDTH_V71 + 39],
        0,
        "post_riichi_turns must be 0 right after riichi discard"
    );
    // Genbutsu for seat 0 on gray/called 1m (face 0, rel=3 -> col 40) MUST still be 1!
    assert_eq!(
        t2[40], 0x3F80,
        "genbutsu must include gray/called riichi discard"
    );
    // Seat 1's open Pon of 1m: col 49 all_tanyao == 0, col 51 single_suit == 1 (1m is manzu!).
    assert_eq!(t2[34 * TOKEN_WIDTH_V71 + 49], 0);
    assert_eq!(t2[34 * TOKEN_WIDTH_V71 + 51], 0x3F80);
    // Find Seat 1's post-Ankan(P) discard decision (after Seat 0's 9p discard).
    let post_ankan_dec = g.seats_u8.len() - 2; // second-to-last is Seat 1's E dahai; last is Seat 0's Ron!
    assert_eq!(g.seats_u8[post_ankan_dec], 1);
    let t_pa =
        &g.tokens_bf16[post_ankan_dec * TOKEN_ELEMS_V71..(post_ankan_dec + 1) * TOKEN_ELEMS_V71];
    assert_eq!(
        t_pa[34 * TOKEN_WIDTH_V71 + 50],
        0x3F80,
        "Ankan of P sets melds_has_yakuhai"
    );
    assert_eq!(
        t_pa[34 * TOKEN_WIDTH_V71 + 51],
        0x3F80,
        "open Pon 1m + Ankan P keeps single_suit == 1"
    );
    assert_eq!(
        t_pa[37 * TOKEN_WIDTH_V71 + 39],
        f32_to_bf16(1.0 / 18.0),
        "post_riichi_turns must be 1/18 after 1 subsequent discard"
    );
    // B1 on post_ankan_dec (actor=1): P (face 31) has all 4 in Seat 1's Ankan -> tiles_seen[31]==4 -> 255!
    assert_eq!(g.b1_owner_u8[post_ankan_dec * TILE_FACES + 31], 255);
    // B2a/B2b on post_ankan_dec (actor=1): rel=3 is Seat 0 (waiting on E, face 27) -> b2a=1, b2b=1<<27!
    assert_eq!(g.b2a_tenpai_u8[post_ankan_dec * 3 + 2], 1);
    assert_eq!(g.b2b_waits_u64[post_ankan_dec * 3 + 2], 1u64 << 27);
    // B3: Seat 0 won (+12000 - 1000 riichi = +11000 -> 11000/24000, outcome=0); Seat 1 dealt in (-12000 -> -0.5, outcome=1).
    assert_eq!(g.b3_outcome_u8[0], 0);
    assert!(
        (g.b3_delta_f32[0] - 11_000.0 / 24_000.0).abs() < 1e-6,
        "unexpected b3 delta[0]={}",
        g.b3_delta_f32[0]
    );
    assert_eq!(g.b3_outcome_u8[1], 1);
    assert!(
        (g.b3_delta_f32[1] - (-12_000.0 / 24_000.0)).abs() < 1e-6,
        "unexpected b3 delta[1]={}",
        g.b3_delta_f32[1]
    );
    assert!(lc0 >= 2, "expected >= 2 legal actions on dec 0, got {lc0}");

    // 3. Real Tenhou Houou 2025 replay through C ABI h3_bc_replay_v71_bytes + h3_bc_replay_v71_free.
    let houou = Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
    if houou.is_dir() {
        let mut tested = 0usize;
        let mut total_fused_riichi = 0usize;
        for ent in fs::read_dir(houou).unwrap().flatten() {
            let p = ent.path();
            if !p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")) {
                continue;
            }
            let raw = fs::read(&p).unwrap();
            let mut res = H3BcReplayV71Result {
                tokens_bf16: ptr::null_mut(),
                tokens_len_u16: 0,
                actions_i8: ptr::null_mut(),
                actions_len_i8: 0,
                offsets_u32: ptr::null_mut(),
                legal_u8: ptr::null_mut(),
                chosen_u8: ptr::null_mut(),
                seats_u8: ptr::null_mut(),
                targets_f32: ptr::null_mut(),
                b1_owner_u8: ptr::null_mut(),
                b2a_tenpai_u8: ptr::null_mut(),
                b2b_waits_u64: ptr::null_mut(),
                b3_delta_f32: ptr::null_mut(),
                b3_outcome_u8: ptr::null_mut(),
                decisions: 0,
                action_rows: 0,
                scores: [0; 4],
                ranks: [0; 4],
            };
            // SAFETY: `raw` points to `raw.len()` valid bytes and `res` is a valid writable struct.
            let rc =
                unsafe { h3_bc_replay_v71_bytes(raw.as_ptr(), raw.len(), ptr::null(), &mut res) };
            if rc != 0 {
                continue;
            }
            // SAFETY: `rc == 0` guarantees all output buffers in `res` are valid until `h3_bc_replay_v71_free`.
            unsafe {
                assert!(
                    res.decisions > 100,
                    "expected >100 decisions, got {}",
                    res.decisions
                );
                assert_eq!(res.tokens_len_u16, res.decisions * TOKEN_ELEMS_V71);
                assert_eq!(res.actions_len_i8, res.action_rows * ACTION_WIDTH);
                let toks = std::slice::from_raw_parts(res.tokens_bf16, res.tokens_len_u16);
                assert!(
                    toks.iter().all(|&b| (b & 0x7F80) != 0x7F80),
                    "no NaN/Inf BF16 tokens"
                );
                let acts = std::slice::from_raw_parts(res.actions_i8, res.actions_len_i8);
                for r in 0..res.action_rows {
                    let aid = acts[r * ACTION_WIDTH] as u8;
                    assert_ne!(aid, ACTION_RIICHI as u8, "72 must never appear in v7.1");
                    assert!(usize::from(aid) < 125, "v7.1 action_id out of range: {aid}");
                    if (ACTION_RIICHI_DISCARD_FIRST as u8..=ACTION_RIICHI_TSUMOGIRI as u8)
                        .contains(&aid)
                    {
                        total_fused_riichi += 1;
                    }
                }
                let b1 = std::slice::from_raw_parts(res.b1_owner_u8, res.decisions * TILE_FACES);
                assert!(
                    b1.iter().all(|&v| v <= 3 || v == 255),
                    "invalid b1 class in Houou replay"
                );
                let b2a = std::slice::from_raw_parts(res.b2a_tenpai_u8, res.decisions * 3);
                let b2b = std::slice::from_raw_parts(res.b2b_waits_u64, res.decisions * 3);
                for (&tp, &wm) in b2a.iter().zip(b2b.iter()) {
                    assert_eq!(tp != 0, wm != 0);
                }
                let b3d = std::slice::from_raw_parts(res.b3_delta_f32, res.decisions);
                let b3o = std::slice::from_raw_parts(res.b3_outcome_u8, res.decisions);
                assert!(
                    b3d.iter().all(|&d| (-1.0..=1.0).contains(&d)),
                    "b3_delta out of [-1, 1]"
                );
                assert!(b3o.iter().all(|&o| o <= 3), "b3_outcome out of 0..=3");
                h3_bc_replay_v71_free(&mut res);
                assert!(res.tokens_bf16.is_null(), "free must null out tokens_bf16");
            }
            tested += 1;
            if tested >= 3 {
                break;
            }
        }
        assert!(
            tested >= 1,
            "expected >= 1 real Houou game replayed via C ABI v7.1"
        );
        assert!(
            total_fused_riichi >= 1,
            "expected fused Riichi actions in real Houou games"
        );
    }

    // 4. C ABI h3_mjai_session_new_v71 fused-Riichi roundtrip.
    // SAFETY: Passing NULL assets_dir uses auto-discovery and returns a heap-allocated session.
    let sess = unsafe { h3_mjai_session_new_v71(ptr::null()) };
    assert!(!sess.is_null(), "h3_mjai_session_new_v71 returned null");
    // SAFETY: `sess` is non-null and valid until `h3_mjai_session_free`; stack buffers meet required sizes.
    unsafe {
        assert_eq!(h3_mjai_session_reset_game(sess, 0, 0), 0);
        let ev1 = concat!(
            r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"#,
            r#""scores":[25000,25000,25000,25000],"dora_marker":"1m","#,
            r#""tehais":[["1m","2m","3m","4m","5mr","6m","1p","2p","3p","7s","8s","9s","E"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
            r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},"#,
            r#"{"type":"tsumo","actor":0,"pai":"N"}]"#
        );
        let mut toks = [0u16; TOKEN_ELEMS_V71];
        let mut acts = [0i8; 64 * ACTION_WIDTH];
        let mut lc = 0u8;
        let mut ids = [0u8; 64];
        assert_eq!(
            h3_mjai_session_encode(
                sess,
                0,
                ev1.as_ptr().cast::<c_char>(),
                ev1.len(),
                toks.as_mut_ptr(),
                acts.as_mut_ptr(),
                64,
                &mut lc,
                ids.as_mut_ptr(),
            ),
            0
        );
        assert!(
            ids[..usize::from(lc)].contains(&(ACTION_RIICHI_TSUMOGIRI as u8)),
            "missing fused riichi 124"
        );
        assert!(
            !ids[..usize::from(lc)].contains(&(ACTION_RIICHI as u8)),
            "legacy 72 must not appear"
        );
        let mut buf = [0u8; 256];
        let mut jlen = 0usize;
        assert_eq!(
            h3_mjai_session_format_action(
                sess,
                0,
                ACTION_RIICHI_TSUMOGIRI as u8,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &mut jlen,
            ),
            0
        );
        assert_eq!(
            std::str::from_utf8(&buf[..jlen]).unwrap(),
            r#"{"type":"reach","actor":0}"#
        );
        let ev2 = r#"[{"type":"reach","actor":0}]"#;
        assert_eq!(
            h3_mjai_session_encode(
                sess,
                0,
                ev2.as_ptr().cast::<c_char>(),
                ev2.len(),
                toks.as_mut_ptr(),
                acts.as_mut_ptr(),
                64,
                &mut lc,
                ids.as_mut_ptr(),
            ),
            0
        );
        assert_eq!(lc, 1, "step2 auto-dahai must return lc == 1");
        assert_eq!(ids[0], ACTION_TSUMOGIRI as u8);
        assert_eq!(
            h3_mjai_session_format_action(
                sess,
                0,
                ids[0],
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &mut jlen,
            ),
            0
        );
        assert_eq!(
            std::str::from_utf8(&buf[..jlen]).unwrap(),
            r#"{"type":"dahai","actor":0,"pai":"N","tsumogiri":true}"#
        );
        h3_mjai_session_free(sess);
    }
}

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
