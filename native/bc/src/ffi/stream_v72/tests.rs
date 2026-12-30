use std::ffi::CStr;
use std::fs;
use std::path::Path;
use std::ptr;

use super::types::{EncodedV72Chunk, PAR_THRESHOLD, PushSliceV72, ReservoirV72};
use super::*;
use crate::ffi::error::h3_bc_last_error;
use crate::mahjax_wire::{ACTION_RIICHI, TILE_FACES, TILE_WITH_RED, tile37_face};
use crate::mahjax_wire_v71::ACTION_COUNT_V71;
use crate::replay_v72::{H3BcV72RawDecision, replay_mjai_jsonl_v72};

pub(super) fn sample_two_kyoku_mjai(scores_k2: [i32; 4], names: [&str; 4]) -> String {
    format!(
        concat!(
            r#"{{"type":"start_game","names":["{}","{}","{}","{}"]}}"#,
            "\n",
            r#"{{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"N","tehais":[["2m","3m","4m","5mr","6m","7m","2p","3p","4p","5s","6s","7s","E"],["1m","1m","P","P","P","P","1s","2s","3s","7s","8s","9s","S"],["8m","9m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","F"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}}"#,
            "\n",
            r#"{{"type":"tsumo","actor":0,"pai":"1m"}}"#,
            "\n",
            r#"{{"type":"reach","actor":0}}"#,
            "\n",
            r#"{{"type":"dahai","actor":0,"pai":"1m","tsumogiri":true}}"#,
            "\n",
            r#"{{"type":"reach_accepted","actor":0}}"#,
            "\n",
            r#"{{"type":"pon","actor":1,"target":0,"pai":"1m","consumed":["1m","1m"]}}"#,
            "\n",
            r#"{{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}}"#,
            "\n",
            r#"{{"type":"tsumo","actor":2,"pai":"W"}}"#,
            "\n",
            r#"{{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}}"#,
            "\n",
            r#"{{"type":"tsumo","actor":3,"pai":"C"}}"#,
            "\n",
            r#"{{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}}"#,
            "\n",
            r#"{{"type":"tsumo","actor":0,"pai":"9p"}}"#,
            "\n",
            r#"{{"type":"dahai","actor":0,"pai":"9p","tsumogiri":true}}"#,
            "\n",
            r#"{{"type":"tsumo","actor":1,"pai":"E"}}"#,
            "\n",
            r#"{{"type":"dahai","actor":1,"pai":"E","tsumogiri":true}}"#,
            "\n",
            r#"{{"type":"hora","actor":0,"target":1,"pai":"E","deltas":[8000,-8000,0,0]}}"#,
            "\n",
            r#"{{"type":"end_kyoku"}}"#,
            "\n",
            r#"{{"type":"start_kyoku","bakaze":"E","kyoku":2,"honba":0,"kyoutaku":0,"oya":1,"scores":[{},{},{},{}],"dora_marker":"2p","tehais":[["1m","2m","3m","4m","5m","6m","1s","2s","3s","7s","8s","9s","E"],["2p","3p","4p","5p","6p","7p","2s","3s","4s","7m","8m","9m","S"],["1m","2m","3m","7m","8m","9m","1p","2p","3p","7p","8p","9p","W"],["4m","5m","6m","7m","8m","9m","4s","5s","6s","7s","8s","9s","N"]]}}"#,
            "\n",
            r#"{{"type":"tsumo","actor":1,"pai":"9p"}}"#,
            "\n",
            r#"{{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}}"#,
            "\n",
            r#"{{"type":"tsumo","actor":2,"pai":"W"}}"#,
            "\n",
            r#"{{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}}"#,
            "\n",
            r#"{{"type":"ryukyoku","reason":"fanpai","scores":[{},{},{},{}]}}"#,
            "\n",
            r#"{{"type":"end_kyoku"}}"#,
            "\n",
            r#"{{"type":"end_game"}}"#,
            "\n"
        ),
        names[0],
        names[1],
        names[2],
        names[3],
        scores_k2[0],
        scores_k2[1],
        scores_k2[2],
        scores_k2[3],
        scores_k2[0],
        scores_k2[1],
        scores_k2[2],
        scores_k2[3],
    )
}

pub(super) fn verify_decision_invariants(dec: &H3BcV72RawDecision) {
    let p = &dec.r#pub;
    assert_eq!(p.valid, 1);
    assert!(p.seat < 4);
    assert_eq!(
        p.hero_hand_with_red,
        dec.all_hands_with_red[usize::from(p.seat)]
    );
    assert!(usize::from(dec.chosen_action_id) < ACTION_COUNT_V71);
    assert_ne!(dec.chosen_action_id, ACTION_RIICHI as u8);
    let mut r = dec.term_ranks4;
    r.sort_unstable();
    assert_eq!(r, [0, 1, 2, 3]);

    let mut face_cnt = [0u32; TILE_FACES];
    let mut total = 0u32;
    for seat in 0..4usize {
        for (t37, &c) in dec.all_hands_with_red[seat].iter().enumerate() {
            if c > 0 {
                face_cnt[usize::from(tile37_face(t37 as u8))] += u32::from(c);
                total += u32::from(c);
            }
        }
        for ri in 0..usize::from(p.river_len[seat]) {
            if (p.river_flags[seat][ri] & 4) == 0 {
                face_cnt[usize::from(tile37_face(p.river_tile37[seat][ri]))] += 1;
                total += 1;
            }
        }
        for mi in 0..usize::from(p.meld_len[seat]) {
            let mc = match p.meld_kind[seat][mi] {
                4 | 5 => 3,
                6..=8 => 4,
                _ => 0,
            };
            for slot in 0..mc {
                face_cnt[usize::from(p.meld_faces[seat][mi][slot])] += 1;
                total += 1;
            }
        }
    }
    for &dt in p.dora.iter().take(usize::from(p.dora_len)) {
        assert!(
            dt >= 0 && (dt as usize) < TILE_WITH_RED,
            "dora indicator {dt} out of 0..37"
        );
        face_cnt[usize::from(tile37_face(dt as u8))] += 1;
        total += 1;
    }
    assert!(total <= 136, "total tiles {total} > 136");
    assert!(face_cnt.iter().all(|&c| c <= 4), "tile face count > 4");
}

pub(super) fn last_err_string() -> String {
    // SAFETY: `h3_bc_last_error` returns a valid NUL-terminated thread-local C string.
    unsafe {
        CStr::from_ptr(h3_bc_last_error())
            .to_string_lossy()
            .into_owned()
    }
}

#[test]
fn c_abi_replay_v72_bytes_synthetic_and_houou() {
    let synth = sample_two_kyoku_mjai([32000, 17000, 26000, 25000], ["A", "B", "C", "D"]);
    let mut res = H3BcReplayV72Result {
        decisions: ptr::null_mut(),
        decisions_len: 0,
        scores: [0; 4],
        ranks: [0; 4],
    };
    // SAFETY: Valid input byte slice and writable `res` out-pointer.
    let rc = unsafe { h3_bc_replay_v72_bytes(synth.as_ptr(), synth.len(), &mut res) };
    assert_eq!(rc, 0, "replay_v72_bytes failed: {}", last_err_string());
    assert!(res.decisions_len >= 8);
    assert_eq!(res.scores, [32000, 17000, 26000, 25000]);
    assert_eq!(res.ranks, [1, 4, 2, 3]);
    // SAFETY: `rc == 0` guarantees `res.decisions` is valid for `res.decisions_len` items.
    unsafe {
        let decs = std::slice::from_raw_parts(res.decisions, res.decisions_len);
        for dec in decs {
            verify_decision_invariants(dec);
            assert_eq!(dec.term_ranks4, [0, 3, 1, 2]);
        }
        h3_bc_replay_v72_free(&mut res);
        assert!(res.decisions.is_null());
        assert_eq!(res.decisions_len, 0);
    }

    // Also validate real Tenhou Houou 2025 compressed games if present on workstation.
    let houou = Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
    if houou.is_dir() {
        let mut tested = 0usize;
        for ent in fs::read_dir(houou).unwrap().flatten() {
            let p = ent.path();
            if !p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")) {
                continue;
            }
            let raw = fs::read(&p).unwrap();
            let mut hr = H3BcReplayV72Result {
                decisions: ptr::null_mut(),
                decisions_len: 0,
                scores: [0; 4],
                ranks: [0; 4],
            };
            // SAFETY: Valid input bytes and writable `hr`.
            let rc = unsafe { h3_bc_replay_v72_bytes(raw.as_ptr(), raw.len(), &mut hr) };
            if rc != 0 {
                continue;
            }
            // SAFETY: `rc == 0` guarantees valid slice until `h3_bc_replay_v72_free`.
            unsafe {
                assert!(hr.decisions_len > 100);
                let decs = std::slice::from_raw_parts(hr.decisions, hr.decisions_len);
                for dec in decs {
                    verify_decision_invariants(dec);
                }
                h3_bc_replay_v72_free(&mut hr);
                assert!(hr.decisions.is_null());
            }
            tested += 1;
            if tested >= 3 {
                break;
            }
        }
        assert!(tested >= 1, "expected >= 1 Houou 2025 game replayed");
    }
}

#[test]
fn reservoir_v72_parallel_scatter_gather_matches_sequential_bit_for_bit() {
    let synth = sample_two_kyoku_mjai([32000, 17000, 26000, 25000], ["A", "B", "C", "D"]);
    let base_game = replay_mjai_jsonl_v72(synth.as_bytes()).expect("base game replay ok");
    let n_copies = 450usize;
    let mut all_games: Vec<Vec<H3BcV72RawDecision>> = Vec::with_capacity(n_copies);
    for g in 0..n_copies {
        let mut decs = base_game.decisions.clone();
        for dec in &mut decs {
            dec.final_scores4[0] = g as i32;
        }
        all_games.push(decs);
    }
    let total_decs: usize = all_games.iter().map(Vec::len).sum();
    assert!(
        total_decs >= PAR_THRESHOLD * 2,
        "need >= {} decisions to trigger parallel scatter/gather, got {total_decs}",
        PAR_THRESHOLD * 2
    );

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("test rayon pool");
    let mut res_seq = ReservoirV72::new(total_decs, 0xCAFE_BABE);
    let mut res_par = ReservoirV72::new(total_decs, 0xCAFE_BABE);
    let slices: Vec<PushSliceV72<'_>> = all_games
        .iter()
        .map(|g| PushSliceV72 { decisions: g })
        .collect();
    res_seq.push_batch(&slices, None);
    res_par.push_batch(&slices, Some(&pool));

    let mut c_seq = EncodedV72Chunk::with_capacity(total_decs);
    let mut c_par = EncodedV72Chunk::with_capacity(total_decs);
    res_seq.pop_chunk_into(&mut c_seq, total_decs, n_copies, 0, n_copies, None);
    res_par.pop_chunk_into(&mut c_par, total_decs, n_copies, 0, n_copies, Some(&pool));

    assert_eq!(c_seq.decisions.len(), total_decs);
    assert_eq!(c_par.decisions.len(), total_decs);
    for (a, b) in c_seq.decisions.iter().zip(c_par.decisions.iter()) {
        assert_eq!(a.final_scores4, b.final_scores4);
        assert_eq!(a.r#pub.seat, b.r#pub.seat);
        assert_eq!(a.chosen_action_id, b.chosen_action_id);
        assert_eq!(a.kyoku_delta_pts, b.kyoku_delta_pts);
    }
}
