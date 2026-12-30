use super::*;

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
