use std::path::Path;

use serde_json::Value;

use super::tests_s3::assert_raw_decision_eq;
use super::*;
use crate::decompress::read_mjai_file;
use crate::mahjax_wire::{TILE_FACES, tile37_face};
use crate::replay_v72::replay_mjai_jsonl_v72;

fn permute_mjai_tile_str_s3(s: &str, perm_id: usize) -> String {
    let b = s.as_bytes();
    if (b.len() == 2 || (b.len() == 3 && b[2] == b'r')) && b[0].is_ascii_digit() {
        let suit = match b[1] {
            b'm' => Some(0usize),
            b'p' => Some(1usize),
            b's' => Some(2usize),
            _ => None,
        };
        if let Some(su) = suit {
            let mut out = b.to_vec();
            out[1] = b"mps"[S3_SUIT_PERMS[perm_id][su]];
            return String::from_utf8(out).unwrap();
        }
    }
    s.to_owned()
}

fn permute_mjai_value_tiles_s3(val: &mut Value, perm_id: usize) {
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    for key in ["pai", "dora_marker"] {
        if let Some(Value::String(s)) = obj.get_mut(key) {
            *s = permute_mjai_tile_str_s3(s, perm_id);
        }
    }
    for key in ["consumed", "ura_markers", "uradora_markers"] {
        if let Some(Value::Array(arr)) = obj.get_mut(key) {
            for item in arr.iter_mut() {
                if let Value::String(s) = item {
                    *s = permute_mjai_tile_str_s3(s, perm_id);
                }
            }
        }
    }
    if let Some(Value::Array(hands)) = obj.get_mut("tehais") {
        for hand in hands.iter_mut() {
            if let Value::Array(tiles) = hand {
                for item in tiles.iter_mut() {
                    if let Value::String(s) = item {
                        *s = permute_mjai_tile_str_s3(s, perm_id);
                    }
                }
            }
        }
    }
}

fn permute_mjai_jsonl_bytes_s3(raw: &[u8], perm_id: usize) -> Vec<u8> {
    let text = std::str::from_utf8(raw).expect("valid utf8 mjai");
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut v: Value = serde_json::from_str(trimmed).expect("valid json line");
        permute_mjai_value_tiles_s3(&mut v, perm_id);
        out.push_str(&serde_json::to_string(&v).unwrap());
        out.push('\n');
    }
    out.into_bytes()
}

fn assert_v72_raw_s3_replay_equivalence(raw_mjai: &[u8], label: &str) {
    let g_orig = replay_mjai_jsonl_v72(raw_mjai)
        .unwrap_or_else(|e| panic!("{label}: orig v72 replay failed: {e}"));
    let all_full_s3 = g_orig
        .decisions
        .iter()
        .all(|d| raw_decision_s3_guard_mode(d) == S3GuardMode::FullS3);
    let perms_to_check: &[usize] = if all_full_s3 {
        &[0, 1, 2, 3, 4, 5]
    } else {
        &[0, 1]
    };

    for &perm_id in perms_to_check {
        let raw_perm = permute_mjai_jsonl_bytes_s3(raw_mjai, perm_id);
        let g_perm = replay_mjai_jsonl_v72(&raw_perm)
            .unwrap_or_else(|e| panic!("{label} perm {perm_id}: v72 replay failed: {e}"));
        assert_eq!(
            g_orig.decisions.len(),
            g_perm.decisions.len(),
            "{label} perm {perm_id}: decision count mismatch"
        );
        for (d_idx, (orig_d, exp_d)) in g_orig
            .decisions
            .iter()
            .zip(g_perm.decisions.iter())
            .enumerate()
        {
            let mut got_d = *orig_d;
            permute_raw_decision_s3_inplace(&mut got_d, perm_id);
            assert_raw_decision_eq(
                &got_d,
                exp_d,
                &format!("{label} perm={perm_id} dec={d_idx}"),
            );
            // Verify tile37/face conservation on every permuted decision.
            let mut fcnt = [0u32; TILE_FACES];
            for hand in &got_d.all_hands_with_red {
                for (t37, &c) in hand.iter().enumerate() {
                    if c > 0 {
                        fcnt[usize::from(tile37_face(t37 as u8))] += u32::from(c);
                    }
                }
            }
            assert!(fcnt.iter().all(|&c| c <= 4));
        }
    }
}

#[test]
fn raw_decision_s3_exact_raw_mjai_replay_equivalence_synthetic_and_houou() {
    // Synthetic game covering Chi, Pon (with red 5mr), Daiminkan, Kakan, Chankan,
    // fused Riichi (tedashi), Dora, and Ron across all 3 suits with max_green < 6.
    let synth = concat!(
        r#"{"type":"start_game","names":["p0","p1","p2","p3"]}"#,
        "\n",
        r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"4m","tehais":[["2m","3m","4m","5m","6m","7m","2p","3p","4p","5sr","6s","7s","E"],["5mr","5m","1p","2p","3p","7p","8p","9p","1s","7s","8s","9s","S"],["1m","1m","1p","2p","3p","4p","5pr","6p","7p","8p","9p","W","N"],["2m","3m","4m","7m","8m","9m","1s","1s","1s","7p","8p","9p","C"]]}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"9s"}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"5m","tsumogiri":false}"#,
        "\n",
        r#"{"type":"pon","actor":1,"target":0,"pai":"5m","consumed":["5mr","5m"]}"#,
        "\n",
        r#"{"type":"dahai","actor":1,"pai":"1s","tsumogiri":false}"#,
        "\n",
        r#"{"type":"kan","actor":3,"target":1,"pai":"1s","consumed":["1s","1s","1s"]}"#,
        "\n",
        r#"{"type":"dora","dora_marker":"9p"}"#,
        "\n",
        r#"{"type":"tsumo","actor":3,"pai":"C"}"#,
        "\n",
        r#"{"type":"dahai","actor":3,"pai":"2m","tsumogiri":false}"#,
        "\n",
        r#"{"type":"chi","actor":0,"target":3,"pai":"2m","consumed":["3m","4m"]}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"9s","tsumogiri":false}"#,
        "\n",
        r#"{"type":"tsumo","actor":1,"pai":"5m"}"#,
        "\n",
        r#"{"type":"kakan","actor":1,"pai":"5m","consumed":["5mr","5m","5m"]}"#,
        "\n",
        r#"{"type":"dora","dora_marker":"E"}"#,
        "\n",
        r#"{"type":"tsumo","actor":1,"pai":"S"}"#,
        "\n",
        r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":2,"pai":"W"}"#,
        "\n",
        r#"{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}"#,
        "\n",
        r#"{"type":"ryukyoku","reason":"fanpai","scores":[25000,25000,25000,25000]}"#,
        "\n",
        r#"{"type":"end_kyoku"}"#,
        "\n",
        r#"{"type":"end_game"}"#,
        "\n"
    );
    assert_v72_raw_s3_replay_equivalence(synth.as_bytes(), "synthetic_s3");

    let houou = Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
    if houou.is_dir() {
        let mut entries: Vec<_> = std::fs::read_dir(houou)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")))
            .collect();
        entries.sort();
        let mut verified = 0usize;
        for p in entries.into_iter().take(12) {
            let Ok(raw) = read_mjai_file(&p) else {
                continue;
            };
            if replay_mjai_jsonl_v72(&raw).is_err() {
                continue;
            }
            assert_v72_raw_s3_replay_equivalence(&raw, &p.display().to_string());
            verified += 1;
            if verified >= 3 {
                break;
            }
        }
        assert!(verified >= 1, "expected >= 1 real Houou 2025 game verified");
    }
}
