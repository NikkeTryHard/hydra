use super::tests::mask_ev;
use super::*;
use crate::decompress::read_mjai_file;
use crate::mahjax_wire::{
    ACTION_KYUUSHU, ACTION_PASS, ACTION_RIICHI, ACTION_RON, ACTION_TSUMO, ACTION_TSUMOGIRI,
    ACTION_WIDTH,
};
use crate::mahjax_wire_v71::{
    ACTION_RIICHI_DISCARD_FIRST, ACTION_RIICHI_TSUMOGIRI, TOKEN_ELEMS_V71,
};
use serde_json::Value;
use std::path::Path;

fn check_replay_equiv_v71(raw: &[u8]) -> (usize, usize) {
    let ref_g = crate::replay_v71::replay_mjai_jsonl_v71(raw, None).expect("ref v71 replay ok");
    let vals: Vec<Value> = std::str::from_utf8(raw)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let mut sess = H3MjaiSession::new_v71(None).expect("v71 session ok");
    for s in 0..4usize {
        sess.reset_game(s, s as u8).unwrap();
    }
    let (mut di, mut ao, mut idx, mut n_fused_riichi) = (0usize, 0usize, 0usize, 0usize);
    let verify_one =
        |sess: &mut H3MjaiSession, di: &mut usize, ao: &mut usize| -> (usize, u8, String) {
            let (seat, lc) = (
                usize::from(ref_g.seats_u8[*di]),
                usize::from(ref_g.legal_u8[*di]),
            );
            let enc = sess.encode(seat, "").expect("live v71 encode");
            assert_eq!(
                usize::from(enc.legal_count),
                lc,
                "v71 legal_count mismatch at dec {}",
                *di
            );
            assert_eq!(
                &enc.tokens_bf16[..],
                &ref_g.tokens_bf16[*di * TOKEN_ELEMS_V71..(*di + 1) * TOKEN_ELEMS_V71],
                "v71 tokens_bf16 mismatch at dec {} (seat {})",
                *di,
                seat
            );
            assert_eq!(
                &enc.actions_i8[..],
                &ref_g.actions_i8[*ao * ACTION_WIDTH..(*ao + lc) * ACTION_WIDTH],
                "v71 actions_i8 mismatch at dec {}",
                *di
            );
            assert!(
                !enc.action_ids.contains(&(ACTION_RIICHI as u8)),
                "legacy ACTION_RIICHI (72) must never appear in v7.1 actions"
            );
            let chosen_id = enc.action_ids[usize::from(ref_g.chosen_u8[*di])];
            let json = sess.format_action(seat, chosen_id).expect("fmt v71");
            assert!(
                serde_json::from_str::<Value>(&json).is_ok(),
                "bad json {json}"
            );
            *ao += lc;
            *di += 1;
            (seat, chosen_id, json)
        };
    while idx < vals.len() {
        let ty = vals[idx].get("type").and_then(Value::as_str).unwrap_or("");
        if ty == "reach" {
            let (seat, chosen_id, r_json) = verify_one(&mut sess, &mut di, &mut ao);
            assert!(
                (ACTION_RIICHI_DISCARD_FIRST as u8..=ACTION_RIICHI_TSUMOGIRI as u8)
                    .contains(&chosen_id),
                "expected fused riichi 87..=124, got {chosen_id}"
            );
            assert_eq!(
                serde_json::from_str::<Value>(&r_json).unwrap()["type"],
                "reach"
            );
            n_fused_riichi += 1;
            for (s, slot) in sess.slots.iter_mut().enumerate().take(4) {
                slot.as_mut()
                    .unwrap()
                    .feed_events(&mask_ev(&vals[idx], s).to_string())
                    .unwrap();
            }
            // Step 2: auto-dahai must return lc == 1 with ZERO NN work and emit exact dahai.
            let enc2 = sess.encode(seat, "").expect("v71 step2 auto-dahai");
            assert_eq!(
                enc2.legal_count, 1,
                "step2 riichi discard must have lc == 1"
            );
            let d_json = sess
                .format_action(seat, enc2.action_ids[0])
                .expect("fmt step2 dahai");
            let d_val: Value = serde_json::from_str(&d_json).unwrap();
            assert_eq!(d_val["type"], "dahai");
            assert_eq!(d_val["actor"], seat as u64);
            assert_eq!(d_val["pai"], vals[idx + 1]["pai"]);
            idx += 1;
            let mut end = idx + 1;
            while end < vals.len() && vals[end].get("type").and_then(Value::as_str) == Some("dora")
            {
                end += 1;
            }
            for ev in vals.iter().take(end).skip(idx) {
                for (s, slot) in sess.slots.iter_mut().enumerate().take(4) {
                    slot.as_mut()
                        .unwrap()
                        .feed_events(&mask_ev(ev, s).to_string())
                        .unwrap();
                }
            }
            while di < ref_g.legal_u8.len()
                && (0..usize::from(ref_g.legal_u8[di]))
                    .any(|r| ref_g.actions_i8[(ao + r) * ACTION_WIDTH] == ACTION_PASS as i8)
            {
                verify_one(&mut sess, &mut di, &mut ao);
            }
            idx = end;
            continue;
        }
        let is_draw = matches!(ty, "dahai" | "ankan" | "kakan")
            || (ty == "hora" && vals[idx].get("actor") == vals[idx].get("target"))
            || (ty == "ryukyoku"
                && di < ref_g.legal_u8.len()
                && usize::from(ref_g.chosen_u8[di]) < usize::from(ref_g.legal_u8[di])
                && ref_g.actions_i8[(ao + usize::from(ref_g.chosen_u8[di])) * ACTION_WIDTH]
                    == ACTION_KYUUSHU as i8);
        if is_draw && di < ref_g.legal_u8.len() {
            verify_one(&mut sess, &mut di, &mut ao);
        }
        let mut end = idx + 1;
        if ty == "dahai" {
            while end < vals.len() && vals[end].get("type").and_then(Value::as_str) == Some("dora")
            {
                end += 1;
            }
        }
        for ev in vals.iter().take(end).skip(idx) {
            for (s, slot) in sess.slots.iter_mut().enumerate().take(4) {
                slot.as_mut()
                    .unwrap()
                    .feed_events(&mask_ev(ev, s).to_string())
                    .unwrap();
            }
        }
        if ty == "dahai" || ty == "kakan" {
            while di < ref_g.legal_u8.len()
                && (0..usize::from(ref_g.legal_u8[di]))
                    .any(|r| ref_g.actions_i8[(ao + r) * ACTION_WIDTH] == ACTION_PASS as i8)
            {
                verify_one(&mut sess, &mut di, &mut ao);
            }
        }
        idx = end;
    }
    assert_eq!(di, ref_g.legal_u8.len());
    (di, n_fused_riichi)
}

#[test]
fn live_session_v71_zero_leakage_fused_riichi_and_houou_parity() {
    // 1. Zero-leakage invariance in v7.1 [39, 64] tokens & fused actions.
    let mut sm = H3MjaiSession::new_v71(None).expect("v71 session");
    let mut sr = H3MjaiSession::new_v71(None).expect("v71 session");
    sm.reset_game(0, 0).unwrap();
    sr.reset_game(0, 0).unwrap();
    let raw_ev = concat!(
        r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"#,
        r#""scores":[25000,25000,25000,25000],"dora_marker":"1m","#,
        r#""tehais":[["1m","2m","3m","4m","5mr","6m","1p","2p","3p","7s","8s","9s","E"],"#,
        r#"["1s","1s","2s","2s","3s","3s","4s","4s","5s","5s","6s","6s","P"],"#,
        r#"["7m","7m","8m","8m","9m","9m","4p","4p","5p","5p","6p","6p","F"],"#,
        r#"["1p","1p","2p","2p","3p","3p","7p","7p","8p","8p","9p","9p","C"]]},"#,
        r#"{"type":"tsumo","actor":0,"pai":"N"}]"#
    );
    let arr: Vec<Value> = serde_json::from_str(raw_ev).unwrap();
    let masked_ev =
        serde_json::to_string(&arr.iter().map(|v| mask_ev(v, 0)).collect::<Vec<_>>()).unwrap();
    let e_masked = sm.encode(0, &masked_ev).unwrap();
    let e_raw = sr.encode(0, raw_ev).unwrap();
    assert_eq!(e_masked.tokens_bf16.len(), TOKEN_ELEMS_V71);
    assert_eq!(
        e_masked.tokens_bf16, e_raw.tokens_bf16,
        "v7.1 tokens must have zero hidden-hand leakage"
    );
    assert_eq!(
        e_masked.actions_i8, e_raw.actions_i8,
        "v7.1 actions must have zero hidden-hand leakage"
    );
    assert!(
        e_masked
            .action_ids
            .contains(&(ACTION_RIICHI_TSUMOGIRI as u8))
    );
    assert!(
        e_masked
            .action_ids
            .contains(&((ACTION_RIICHI_DISCARD_FIRST + 27) as u8))
    );
    assert!(!e_masked.action_ids.contains(&(ACTION_RIICHI as u8)));

    // 2. Fused Riichi tedashi roundtrip (87 + 27 -> reach -> lc==1 auto-dahai E, tsumogiri:false).
    assert_eq!(
        sm.format_action(0, (ACTION_RIICHI_DISCARD_FIRST + 27) as u8)
            .unwrap(),
        r#"{"type":"reach","actor":0}"#
    );
    let step2 = sm.encode(0, r#"[{"type":"reach","actor":0}]"#).unwrap();
    assert_eq!(step2.legal_count, 1);
    assert_eq!(step2.action_ids, vec![27]);
    assert_eq!(
        sm.format_action(0, 27).unwrap(),
        r#"{"type":"dahai","actor":0,"pai":"E","tsumogiri":false}"#
    );

    // 3. Fused Riichi tsumogiri roundtrip (124 -> reach -> lc==1 auto-dahai N, tsumogiri:true).
    assert_eq!(
        sr.format_action(0, ACTION_RIICHI_TSUMOGIRI as u8).unwrap(),
        r#"{"type":"reach","actor":0}"#
    );
    let step2_tg = sr.encode(0, r#"[{"type":"reach","actor":0}]"#).unwrap();
    assert_eq!(step2_tg.legal_count, 1);
    assert_eq!(step2_tg.action_ids, vec![ACTION_TSUMOGIRI as u8]);
    assert_eq!(
        sr.format_action(0, ACTION_TSUMOGIRI as u8).unwrap(),
        r#"{"type":"dahai","actor":0,"pai":"N","tsumogiri":true}"#
    );

    // 4. Bit-exact parity against replay_v71 on real Tenhou Houou 2025 games!
    let houou = Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
    if houou.is_dir() {
        let mut n_ok = 0usize;
        let mut total_riichi = 0usize;
        for ent in std::fs::read_dir(houou).unwrap().flatten() {
            let p = ent.path();
            if !p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")) {
                continue;
            }
            let raw = read_mjai_file(&p).unwrap();
            if crate::replay_v71::replay_mjai_jsonl_v71(&raw, None).is_ok() {
                let (decs, nr) = check_replay_equiv_v71(&raw);
                assert!(decs > 50, "real Houou v7.1 parity decisions");
                total_riichi += nr;
                n_ok += 1;
                if n_ok >= 3 {
                    break;
                }
            }
        }
        assert!(n_ok >= 1, "expected >= 1 real Houou game tested in v7.1");
        assert!(
            total_riichi >= 1,
            "expected >= 1 fused Riichi turn tested in real Houou games"
        );
    }
}

#[test]
fn live_session_v71_oorasu_meta_ron_and_tsumo_exact_scores() {
    let mut s = H3MjaiSession::new_v71(None).expect("v71 session");
    s.reset_game(0, 1).unwrap();
    // South 4 (round_index=7), seat 1 non-dealer with open tanyao/pinfu/dora Ron (30fu 2han = 2000).
    let evs = concat!(
        r#"[{"type":"start_kyoku","bakaze":"S","kyoku":4,"honba":1,"kyoutaku":1,"oya":3,"#,
        r#""scores":[31900,28000,20100,20000],"dora_marker":"1m","#,
        r#""tehais":[["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
        r#"["2m","3m","4m","2p","3p","4p","6p","7p","8p","2s","3s","5s","5s"],"#,
        r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
        r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},"#,
        r#"{"type":"tsumo","actor":0,"pai":"?"},{"type":"dahai","actor":0,"pai":"4s","tsumogiri":true}]"#
    );
    let enc = s.encode(0, evs).unwrap();
    assert!(enc.action_ids.contains(&(ACTION_RON as u8)));
    let m = s.oorasu_meta(0).unwrap();
    assert_eq!(m.valid, 1);
    assert_eq!(m.is_all_last, 1);
    assert_eq!(m.round_num, 7);
    assert_eq!(m.seat, 1);
    assert_eq!(m.dealer, 3);
    assert_eq!(m.honba, 1);
    assert_eq!(m.kyotaku, 1);
    assert_eq!(m.can_ron, 1);
    assert_eq!(m.can_tsumo, 0);
    assert_eq!(m.ron_target_seat, 0);
    // Tanyao (1) + Pinfu (1) + Sanshoku (2) + Dora 2m (1) = 5 han (Mangan) = 8000 pts (excl. honba/kyotaku); +1 ura -> Haneman = 12000!
    assert_eq!(m.ron_pts, 8000);
    assert_eq!(m.ron_pts_ura1, 12000);
    assert_eq!(m.scores4, [31900, 28000, 20100, 20000]);

    // Tsumo exact basic_pts test (after seat 1's first discard so Chihou does not fire):
    // Menzen Tsumo (1) + Tanyao (1) + Pinfu (1) + Sanshoku (2) + Dora 2m (1) = 6 han -> Haneman (basic=3000 -> 3000/6000).
    s.reset_game(1, 1).unwrap();
    let evs_tsumo = concat!(
        r#"[{"type":"start_kyoku","bakaze":"S","kyoku":4,"honba":1,"kyoutaku":0,"oya":3,"#,
        r#""scores":[31900,28000,20100,20000],"dora_marker":"1m","#,
        r#""tehais":[["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
        r#"["2m","3m","4m","2p","3p","4p","6p","7p","8p","2s","3s","5s","5s"],"#,
        r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
        r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},"#,
        r#"{"type":"tsumo","actor":1,"pai":"9p"},{"type":"dahai","actor":1,"pai":"9p","tsumogiri":true},"#,
        r#"{"type":"tsumo","actor":1,"pai":"4s"}]"#
    );
    let enc_t = s.encode(1, evs_tsumo).unwrap();
    assert!(enc_t.action_ids.contains(&(ACTION_TSUMO as u8)));
    let mt = s.oorasu_meta(1).unwrap();
    assert_eq!(mt.can_tsumo, 1);
    assert_eq!(mt.win_yakuman, 0);
    assert_eq!(mt.tsumo_basic_pts, 3000);
    assert_eq!(mt.tsumo_basic_ura1, 3000);
}

#[test]
fn kokushi_ankan_chankan_defers_kan_mutation_and_avoids_false_furiten() {
    let mut s = H3MjaiSession::new_v71(None).expect("v71 session");
    s.reset_game(0, 0).unwrap();
    // Seat 0 holds 12 distinct yaochuu + pair of 1m (waiting on C for Kokushi) and is in
    // Riichi + Ippatsu; seat 1 declares Ankan on C.
    let setup = concat!(
        r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"#,
        r#""scores":[25000,25000,25000,25000],"dora_marker":"2m","#,
        r#""tehais":[["1m","1m","9m","1p","9p","1s","9s","E","S","W","N","P","F"],"#,
        r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
        r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
        r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},"#,
        r#"{"type":"tsumo","actor":0,"pai":"5m"},"#,
        r#"{"type":"reach","actor":0},"#,
        r#"{"type":"dahai","actor":0,"pai":"5m","tsumogiri":true},"#,
        r#"{"type":"reach_accepted","actor":0},"#,
        r#"{"type":"tsumo","actor":1,"pai":"?"},"#,
        r#"{"type":"ankan","actor":1,"consumed":["C","C","C","C"]}]"#
    );
    s.feed(0, setup).unwrap();
    let pub_pre = s.public_state(0).unwrap();
    assert_eq!(
        pub_pre.n_kan[1], 0,
        "n_kan must defer until Chankan settles"
    );
    assert_eq!(
        pub_pre.is_after_kan, 0,
        "is_after_kan must stay 0 before settle"
    );
    assert_eq!(
        pub_pre.ippatsu[0], 1,
        "ippatsu must stay intact during Chankan window"
    );
    assert_eq!(pub_pre.is_chankan, 1);

    // Case 1: Host disallows Kokushi Ankan Chankan and sends rinshan Tsumo directly without
    // querying encode() -> kan state commits cleanly, and Hero MUST NOT get false furiten!
    s.feed(0, r#"[{"type":"tsumo","actor":1,"pai":"?"}]"#)
        .unwrap();
    let pub_post = s.public_state(0).unwrap();
    assert_eq!(pub_post.n_kan[1], 1);
    assert_eq!(pub_post.is_after_kan, 1);
    assert_eq!(pub_post.ippatsu[0], 0);
    assert_eq!(
        pub_post.furiten_by_pass[0], 0,
        "unprompted host disallowing Kokushi Ankan Chankan must NOT trigger furiten_by_pass"
    );

    // Case 2: Host DOES allow Kokushi Ankan Chankan -> encode() offers Ron + Pass, and
    // passing DOES trigger furiten_by_pass while committing kan state on rinshan Tsumo.
    s.reset_game(1, 0).unwrap();
    let enc = s.encode(1, setup).unwrap();
    assert!(enc.action_ids.contains(&(ACTION_RON as u8)));
    assert!(enc.action_ids.contains(&(ACTION_PASS as u8)));
    let pub_mid = s.public_state(1).unwrap();
    assert_eq!(pub_mid.n_kan[1], 0);
    assert_eq!(pub_mid.is_after_kan, 0);
    assert_eq!(pub_mid.ippatsu[0], 1);
    s.feed(1, r#"[{"type":"tsumo","actor":1,"pai":"?"}]"#)
        .unwrap();
    let pub_pass = s.public_state(1).unwrap();
    assert_eq!(pub_pass.n_kan[1], 1);
    assert_eq!(pub_pass.furiten_by_pass[0], 1);

    // Case 3: Host prompts Hero and Hero Rons -> Hora settles with no furiten & no kan commit.
    s.reset_game(2, 0).unwrap();
    let enc_ron = s.encode(2, setup).unwrap();
    assert!(enc_ron.action_ids.contains(&(ACTION_RON as u8)));
    assert_eq!(
        s.format_action(2, ACTION_RON as u8).unwrap(),
        r#"{"type":"hora","actor":0,"target":1,"pai":"C"}"#
    );
    s.feed(2, r#"[{"type":"hora","actor":0,"target":1,"pai":"C"}]"#)
        .unwrap();
    let pub_ron = s.public_state(2).unwrap();
    assert_eq!(pub_ron.n_kan[1], 0);
    assert_eq!(pub_ron.furiten_by_pass[0], 0);
}
