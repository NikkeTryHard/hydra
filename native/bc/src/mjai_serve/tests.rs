use super::*;
use crate::decompress::read_mjai_file;
use crate::mahjax_wire::{
    ACTION_CHI_M, ACTION_KYUUSHU, ACTION_OPEN_KAN, ACTION_PASS, ACTION_PON_RED, ACTION_RIICHI,
    ACTION_TSUMOGIRI, ACTION_WIDTH, TILE_WITH_RED, TOKEN_ELEMS,
};
use crate::replay::replay_mjai_jsonl;
use serde_json::Value;
use std::path::Path;

pub(super) fn mask_ev(ev: &Value, seat: usize) -> Value {
    let mut out = ev.clone();
    if let Some(obj) = out.as_object_mut() {
        match obj.get("type").and_then(Value::as_str) {
            Some("start_kyoku") => {
                if let Some(arr) = obj.get_mut("tehais").and_then(Value::as_array_mut) {
                    for (_, h) in arr.iter_mut().enumerate().filter(|(p, _)| *p != seat) {
                        if let Some(ts) = h.as_array_mut() {
                            for t in ts {
                                *t = Value::String("?".to_owned());
                            }
                        }
                    }
                }
            }
            Some("tsumo") if obj.get("actor").and_then(Value::as_u64) != Some(seat as u64) => {
                obj.insert("pai".to_owned(), Value::String("?".to_owned()));
            }
            _ => {}
        }
    }
    out
}

fn check_replay_equiv(raw: &[u8]) -> usize {
    let ref_g = replay_mjai_jsonl(raw).expect("ref replay ok");
    let vals: Vec<Value> = std::str::from_utf8(raw)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let mut sess = H3MjaiSession::new();
    for s in 0..4usize {
        sess.reset_game(s, s as u8).unwrap();
    }
    let (mut di, mut ao, mut idx) = (0usize, 0usize, 0usize);
    let verify_one = |sess: &mut H3MjaiSession, di: &mut usize, ao: &mut usize| {
        let (seat, lc) = (usize::from(ref_g.seats[*di]), usize::from(ref_g.legal[*di]));
        let enc = sess.encode(seat, "").expect("live encode");
        assert_eq!(
            (usize::from(enc.legal_count), &enc.tokens_bf16[..]),
            (
                lc,
                &ref_g.tokens_bf16[*di * TOKEN_ELEMS..(*di + 1) * TOKEN_ELEMS]
            )
        );
        assert_eq!(
            enc.actions_i8,
            ref_g.actions_i32[*ao * ACTION_WIDTH..(*ao + lc) * ACTION_WIDTH]
                .iter()
                .map(|&v| v as i8)
                .collect::<Vec<_>>()
        );
        let json = sess
            .format_action(seat, enc.action_ids[usize::from(ref_g.chosen_index[*di])])
            .expect("fmt");
        assert!(
            serde_json::from_str::<Value>(&json).is_ok(),
            "bad json {json}"
        );
        *ao += lc;
        *di += 1;
    };
    while idx < vals.len() {
        let ty = vals[idx].get("type").and_then(Value::as_str).unwrap_or("");
        let is_draw = matches!(ty, "reach" | "dahai" | "ankan" | "kakan")
            || (ty == "hora" && vals[idx].get("actor") == vals[idx].get("target"))
            || (ty == "ryukyoku"
                && di < ref_g.legal.len()
                && usize::from(ref_g.chosen_index[di]) < usize::from(ref_g.legal[di])
                && ref_g.actions_i32[(ao + usize::from(ref_g.chosen_index[di])) * ACTION_WIDTH]
                    == ACTION_KYUUSHU as i32);
        if is_draw && di < ref_g.legal.len() {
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
            while di < ref_g.legal.len()
                && (0..usize::from(ref_g.legal[di]))
                    .any(|r| ref_g.actions_i32[(ao + r) * ACTION_WIDTH] == ACTION_PASS as i32)
            {
                verify_one(&mut sess, &mut di, &mut ao);
            }
        }
        idx = end;
    }
    assert_eq!(di, ref_g.legal.len());
    di
}

#[test]
fn live_session_zero_leakage_reactions_and_replay_parity() {
    let mjai = concat!(
        r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"E","tehais":[["1m","2m","3m","4m","5mr","6m","1s","2s","3s","7s","8s","4p","P"],["P","P","P","4p","4p","4p","1p","2p","3p","7m","8m","9m","F"],["1m","2m","3m","7m","8m","9m","1p","2p","3p","7p","8p","9p","E"],["4m","5m","6m","7m","8m","9m","4s","5sr","6s","7s","8s","9s","S"]]}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"9p"}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"P","tsumogiri":false}"#,
        "\n",
        r#"{"type":"pon","actor":1,"target":0,"pai":"P","consumed":["P","P"]}"#,
        "\n",
        r#"{"type":"dahai","actor":1,"pai":"F","tsumogiri":false}"#,
        "\n",
        r#"{"type":"tsumo","actor":2,"pai":"N"}"#,
        "\n",
        r#"{"type":"dahai","actor":2,"pai":"N","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":3,"pai":"N"}"#,
        "\n",
        r#"{"type":"dahai","actor":3,"pai":"N","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"W"}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"4p","tsumogiri":false}"#,
        "\n",
        r#"{"type":"kan","actor":1,"target":0,"pai":"4p","consumed":["4p","4p","4p"]}"#,
        "\n",
        r#"{"type":"tsumo","actor":1,"pai":"5s"}"#,
        "\n",
        r#"{"type":"kakan","actor":1,"pai":"P","consumed":["P","P","P"]}"#,
        "\n",
        r#"{"type":"dora","dora_marker":"8s"}"#,
        "\n",
        r#"{"type":"tsumo","actor":1,"pai":"5m"}"#,
        "\n",
        r#"{"type":"dora","dora_marker":"6p"}"#,
        "\n",
        r#"{"type":"dahai","actor":1,"pai":"5m","tsumogiri":true}"#,
        "\n",
        r#"{"type":"ryukyoku","reason":"fanpai"}"#,
        "\n",
        r#"{"type":"end_kyoku"}"#,
        "\n",
        r#"{"type":"end_game"}"#,
        "\n"
    );
    assert!(
        check_replay_equiv(mjai.as_bytes()) >= 8,
        "synthetic replay >= 8 decisions"
    );
    let (mut sm, mut sr) = (H3MjaiSession::new(), H3MjaiSession::new());
    sm.reset_game(0, 1).unwrap();
    sr.reset_game(0, 1).unwrap();
    let raw_ev = r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","1m","1m","2m","3m","4m","5m","6m","7m","8m","9m","E","S"],["4m","5mr","5m","5m","6m","2p","3p","4p","7s","8s","9s","P","P"],["1p","2p","3p","4p","5p","6p","7p","8p","9p","1s","2s","3s","W"],["1s","2s","3s","4s","5s","6s","7s","8s","9s","E","S","W","N"]]},{"type":"tsumo","actor":0,"pai":"5m"},{"type":"dahai","actor":0,"pai":"5m","tsumogiri":true}]"#;
    let arr: Vec<Value> = serde_json::from_str(raw_ev).unwrap();
    let m_ev =
        serde_json::to_string(&arr.iter().map(|v| mask_ev(v, 1)).collect::<Vec<_>>()).unwrap();
    let (e1, e2) = (sm.encode(0, &m_ev).unwrap(), sr.encode(0, raw_ev).unwrap());
    assert_eq!(
        (e1.tokens_bf16, e1.actions_i8),
        (e2.tokens_bf16, e2.actions_i8)
    );
    assert_eq!(
        sm.format_action(0, ACTION_PON_RED as u8).unwrap(),
        r#"{"type":"pon","actor":1,"target":0,"pai":"5m","consumed":["5mr","5m"]}"#
    );
    assert_eq!(
        sm.format_action(0, ACTION_OPEN_KAN as u8).unwrap(),
        r#"{"type":"daiminkan","actor":1,"target":0,"pai":"5m","consumed":["5mr","5m","5m"]}"#
    );
    assert_eq!(
        sm.format_action(0, ACTION_CHI_M as u8).unwrap(),
        r#"{"type":"chi","actor":1,"target":0,"pai":"5m","consumed":["4m","6m"]}"#
    );
    assert_eq!(
        sm.format_action(0, ACTION_PASS as u8).unwrap(),
        r#"{"type":"none"}"#
    );
    assert!(
        sm.format_action(0, ACTION_RIICHI as u8).is_err(),
        "illegal action must error"
    );
    sm.reset_game(1, 0).unwrap();
    sm.encode(1, r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","2m","3m","5mr","5m","5m","1p","2p","3p","7s","8s","9s","E"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},{"type":"tsumo","actor":0,"pai":"5m"}]"#).unwrap();
    assert_eq!(
        sm.format_action(1, (TILE_WITH_RED + 4) as u8).unwrap(),
        r#"{"type":"ankan","actor":0,"consumed":["5mr","5m","5m","5m"]}"#
    );
    assert_eq!(
        sm.format_action(1, ACTION_RIICHI as u8).unwrap(),
        r#"{"type":"reach","actor":0}"#
    );
    sm.encode(1, r#"[{"type":"reach","actor":0}]"#).unwrap();
    assert_eq!(
        sm.format_action(1, ACTION_TSUMOGIRI as u8).unwrap(),
        r#"{"type":"dahai","actor":0,"pai":"5m","tsumogiri":true}"#
    );
    sm.reset_game(2, 0).unwrap();
    sm.encode(2, r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","9m","1p","9p","1s","9s","E","S","W","N","2m","3m","4m"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},{"type":"tsumo","actor":0,"pai":"P"}]"#).unwrap();
    assert_eq!(
        sm.format_action(2, ACTION_KYUUSHU as u8).unwrap(),
        r#"{"type":"ryukyoku"}"#
    );
    let houou = Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
    if houou.is_dir() {
        let mut n_ok = 0usize;
        for ent in std::fs::read_dir(houou).unwrap().flatten() {
            let p = ent.path();
            if !p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")) {
                continue;
            }
            let raw = read_mjai_file(&p).unwrap();
            if replay_mjai_jsonl(&raw).is_ok() {
                assert!(check_replay_equiv(&raw) > 50, "real Houou parity");
                n_ok += 1;
                if n_ok >= 4 {
                    break;
                }
            }
        }
        assert!(n_ok >= 1, "expected >= 1 real Houou game tested");
    }
}
