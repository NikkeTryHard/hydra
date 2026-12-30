//! Omniscient 4-player MJAI replay emitting raw Hydra3 v7.2 [`H3BcV72RawDecision`]
//! snapshots for GPU-side `wire_version=7` encoding without CPU shanten or v7.1 wire work.

mod decode;
mod emit;
mod state;

pub(crate) use decode::replay_mjai_jsonl_v72;
pub(crate) use state::EncodedGameV72;
pub use state::H3BcV72RawDecision;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mahjax_wire::{
        ACTION_RIICHI, ACTION_RON, ACTION_WIDTH, KIND_KAKAN, KIND_PON, TILE_FACES, TILE_WITH_RED,
        tile37_face,
    };
    use crate::mahjax_wire_v71::{ACTION_COUNT_V71, ACTION_RIICHI_DISCARD_FIRST};
    use crate::replay_v71::replay_mjai_jsonl_v71;

    fn assert_tile_conservation(dec: &H3BcV72RawDecision) {
        let p = &dec.r#pub;
        assert_eq!(p.valid, 1);
        assert!(p.seat < 4);
        assert_eq!(
            p.hero_hand_with_red,
            dec.all_hands_with_red[usize::from(p.seat)]
        );
        let mut face_cnt = [0u32; TILE_FACES];
        let mut red_cnt = [0u32; 3];
        let mut total = 0u32;

        for seat in 0..4usize {
            for (t37, &cnt) in dec.all_hands_with_red[seat].iter().enumerate() {
                let c = u32::from(cnt);
                if c == 0 {
                    continue;
                }
                let f = usize::from(tile37_face(t37 as u8));
                face_cnt[f] += c;
                if t37 >= 34 {
                    red_cnt[t37 - 34] += c;
                }
                total += c;
            }
            for r in 0..usize::from(p.river_len[seat]) {
                if (p.river_flags[seat][r] & 4) != 0 {
                    continue;
                }
                let t37 = usize::from(p.river_tile37[seat][r]);
                let f = usize::from(tile37_face(t37 as u8));
                face_cnt[f] += 1;
                if t37 >= 34 {
                    red_cnt[t37 - 34] += 1;
                }
                total += 1;
            }
            for m in 0..usize::from(p.meld_len[seat]) {
                let cnt = match p.meld_kind[seat][m] {
                    4 | 5 => 3usize,
                    6..=8 => 4usize,
                    _ => 0usize,
                };
                for slot in 0..cnt {
                    let f = usize::from(p.meld_faces[seat][m][slot]);
                    face_cnt[f] += 1;
                    if p.meld_red[seat][m][slot] != 0 {
                        let ri = match f {
                            4 => 0,
                            13 => 1,
                            22 => 2,
                            _ => panic!("red flag on non-five face {f}"),
                        };
                        red_cnt[ri] += 1;
                    }
                    total += 1;
                }
            }
        }
        for &dt in p.dora.iter().take(usize::from(p.dora_len)) {
            assert!(
                dt >= 0 && (dt as usize) < TILE_WITH_RED,
                "dora indicator {dt} out of 0..37"
            );
            let t37 = dt as usize;
            face_cnt[usize::from(tile37_face(t37 as u8))] += 1;
            if t37 >= 34 {
                red_cnt[t37 - 34] += 1;
            }
            total += 1;
        }
        assert!(total <= 136, "tile conservation violated: total={total}");
        for (f, &c) in face_cnt.iter().enumerate() {
            assert!(c <= 4, "face {f} count {c} > 4");
        }
        for (ri, &c) in red_cnt.iter().enumerate() {
            assert!(c <= 1, "red5[{ri}] count {c} > 1");
        }
    }

    #[test]
    fn v72_replay_matches_v71_decisions_and_preserves_kakan_pon_history() {
        // Seat 1 Pons black 5m using hand red 5mr + black 5m, then later upgrades to Kakan 5m.
        // Also tests fused Riichi, Chankan flag, kyoku_delta_pts, and term_ranks4.
        let mjai = concat!(
            r#"{"type":"start_game","names":["Alice","Bob","Carol","Dave"]}"#,
            "\n",
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["2m","3m","4m","5m","6m","7m","2p","3p","4p","5s","6s","7s","E"],["5mr","5m","1p","2p","3p","7p","8p","9p","1s","2s","3s","7s","S"],["1m","1m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","N"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"9s"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"5m","tsumogiri":false}"#,
            "\n",
            r#"{"type":"pon","actor":1,"target":0,"pai":"5m","consumed":["5mr","5m"]}"#,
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
            r#"{"type":"tsumo","actor":0,"pai":"E"}"#,
            "\n",
            r#"{"type":"reach","actor":0}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"9s","tsumogiri":false}"#,
            "\n",
            r#"{"type":"reach_accepted","actor":0}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"5m"}"#,
            "\n",
            r#"{"type":"kakan","actor":1,"pai":"5m","consumed":["5mr","5m","5m"]}"#,
            "\n",
            r#"{"type":"dora","dora_marker":"9s"}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"5s"}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"5s","tsumogiri":true}"#,
            "\n",
            r#"{"type":"hora","actor":0,"target":1,"pai":"5s","deltas":[8000,-8000,0,0]}"#,
            "\n",
            r#"{"type":"end_kyoku"}"#,
            "\n",
            r#"{"type":"end_game"}"#,
            "\n",
        );

        let g72 = replay_mjai_jsonl_v72(mjai.as_bytes()).expect("v72 replay ok");
        let g71 = replay_mjai_jsonl_v71(mjai.as_bytes(), None).expect("v71 replay ok");

        assert_eq!(g72.decisions.len(), g71.legal_u8.len());
        assert_eq!(g72.scores, g71.scores);
        assert_eq!(g72.ranks, g71.ranks);
        assert_eq!(g72.names, ["Alice", "Bob", "Carol", "Dave"]);

        let mut seen_pon = false;
        let mut seen_kakan = false;
        let mut orig_pon_pos = -1i16;
        let mut seen_fused_riichi = false;

        for (i, dec) in g72.decisions.iter().enumerate() {
            assert_tile_conservation(dec);
            assert_eq!(dec.r#pub.seat, g71.seats_u8[i]);
            assert_eq!(dec.forced, u8::from(g71.legal_u8[i] <= 1));
            assert_eq!(dec.critic_keep, 1);
            assert_eq!(dec.final_scores4, g72.scores);

            let mut sorted_r = dec.term_ranks4;
            sorted_r.sort_unstable();
            assert_eq!(sorted_r, [0, 1, 2, 3]);
            for s in 0..4usize {
                assert_eq!(dec.term_ranks4[s], g72.ranks[s] - 1);
            }

            let off = g71.offsets_u32[i] as usize;
            let cidx = usize::from(g71.chosen_u8[i]);
            let v71_aid = g71.actions_i8[(off + cidx) * ACTION_WIDTH] as u8;
            assert_eq!(dec.chosen_action_id, v71_aid);
            assert!(usize::from(dec.chosen_action_id) < ACTION_COUNT_V71);
            assert_ne!(dec.chosen_action_id, ACTION_RIICHI as u8);
            if dec.chosen_action_id >= ACTION_RIICHI_DISCARD_FIRST as u8 {
                seen_fused_riichi = true;
            }

            if dec.r#pub.meld_len[1] == 1 {
                if dec.r#pub.meld_kind[1][0] == KIND_PON as u8 {
                    seen_pon = true;
                    orig_pon_pos = dec.pon_pos[1][0];
                    assert_eq!(orig_pon_pos, dec.r#pub.meld_call_pos[1][0] as i16);
                    assert!(orig_pon_pos > 0);
                    assert_eq!(dec.pon_has_red[1][0], 1);
                } else if dec.r#pub.meld_kind[1][0] == KIND_KAKAN as u8 {
                    seen_kakan = true;
                    assert_eq!(dec.pon_pos[1][0], orig_pon_pos);
                    assert!(
                        (dec.r#pub.meld_call_pos[1][0] as i16) > dec.pon_pos[1][0],
                        "kakan call_pos must be strictly later than original pon_pos"
                    );
                    assert_eq!(dec.pon_has_red[1][0], 1);
                }
            }
            for p in 0..4usize {
                for m in usize::from(dec.r#pub.meld_len[p])..4usize {
                    assert_eq!(dec.pon_pos[p][m], -1);
                    assert_eq!(dec.pon_has_red[p][m], 0);
                }
            }
        }
        assert!(seen_pon, "must observe Pon before Kakan");
        assert!(seen_kakan, "must observe Kakan upgrade");
        assert!(seen_fused_riichi, "must observe fused Riichi action");

        // Seat 0 won +8000 - 1000 riichi = +7000; Seat 1 dealt in -8000.
        assert_eq!(g72.decisions[0].kyoku_delta_pts, 7000);
        assert_eq!(g72.decisions[1].kyoku_delta_pts, -8000);
    }

    #[test]
    fn v72_black_pon_then_red_kakan_keeps_pon_has_red_zero() {
        // Seat 1 calls Pon on black 5m with two black 5m, then draws red 5mr and upgrades Kakan.
        // `pon_has_red[1][0]` must remain 0 even though `pub.meld_red[1][0][1]` becomes 1.
        let mjai = concat!(
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["2m","3m","4m","5m","6m","7m","2p","3p","4p","5s","6s","7s","E"],["5m","5m","1p","2p","3p","7p","8p","9p","1s","2s","3s","7s","S"],["1m","1m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","N"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"9s"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"5m","tsumogiri":false}"#,
            "\n",
            r#"{"type":"pon","actor":1,"target":0,"pai":"5m","consumed":["5m","5m"]}"#,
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
            r#"{"type":"tsumo","actor":1,"pai":"5mr"}"#,
            "\n",
            r#"{"type":"kakan","actor":1,"pai":"5mr","consumed":["5m","5m","5m"]}"#,
            "\n",
            r#"{"type":"dora","dora_marker":"9s"}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"5s"}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"5s","tsumogiri":true}"#,
            "\n",
            r#"{"type":"ryukyoku","reason":"fanpai"}"#,
            "\n",
            r#"{"type":"end_kyoku"}"#,
            "\n",
            r#"{"type":"end_game"}"#,
            "\n",
        );
        let g = replay_mjai_jsonl_v72(mjai.as_bytes()).expect("replay ok");
        let last = g.decisions.last().expect("non-empty decisions");
        assert_eq!(last.r#pub.meld_kind[1][0], KIND_KAKAN as u8);
        assert_eq!(last.r#pub.meld_red[1][0][1], 1);
        assert_eq!(last.pon_has_red[1][0], 0);
        assert!(last.pon_pos[1][0] > 0);
        assert!((last.r#pub.meld_call_pos[1][0] as i16) > last.pon_pos[1][0]);
    }

    #[test]
    fn v72_chankan_ron_sets_is_chankan_and_preserves_pon_pos() {
        let mjai = concat!(
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"E","tehais":[["1m","2m","3m","4m","5m","6m","1s","2s","3s","7s","7s","5p","6p"],["7p","7p","P","P","P","1p","2p","3p","7m","8m","9m","F","W"],["1m","2m","3m","7m","8m","9m","1p","2p","3p","8p","8p","9p","7p"],["4m","5m","6m","7m","8m","9m","4s","5s","6s","8s","8s","9s","S"]]}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"9p"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"9p","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"W"}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"W","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":2,"pai":"N"}"#,
            "\n",
            r#"{"type":"dahai","actor":2,"pai":"7p","tsumogiri":false}"#,
            "\n",
            r#"{"type":"pon","actor":1,"target":2,"pai":"7p","consumed":["7p","7p"]}"#,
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
            r#"{"type":"tsumo","actor":0,"pai":"P"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"P","tsumogiri":true}"#,
            "\n",
            r#"{"type":"kan","actor":1,"target":0,"pai":"P","consumed":["P","P","P"]}"#,
            "\n",
            r#"{"type":"dora","dora_marker":"8s"}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"7p"}"#,
            "\n",
            r#"{"type":"kakan","actor":1,"pai":"7p","consumed":["7p","7p","7p"]}"#,
            "\n",
            r#"{"type":"hora","actor":0,"target":1,"pai":"7p","deltas":[2000,-2000,0,0]}"#,
            "\n",
            r#"{"type":"end_kyoku"}"#,
            "\n",
            r#"{"type":"end_game"}"#,
            "\n",
        );
        let g = replay_mjai_jsonl_v72(mjai.as_bytes()).expect("chankan v72 replay ok");
        let chankan_dec = g.decisions.last().expect("non-empty chankan decisions");
        assert_tile_conservation(chankan_dec);
        assert_eq!(chankan_dec.r#pub.seat, 0);
        assert_eq!(chankan_dec.r#pub.is_chankan, 1);
        assert_eq!(chankan_dec.r#pub.kan_declared, 1);
        assert_eq!(
            chankan_dec.r#pub.dora_len, 1,
            "D1 must stay hidden during Chankan"
        );
        assert_eq!(chankan_dec.chosen_action_id, ACTION_RON as u8);
        assert_eq!(chankan_dec.r#pub.meld_kind[1][0], KIND_KAKAN as u8);
        assert!(chankan_dec.pon_pos[1][0] > 0);
        assert!((chankan_dec.r#pub.meld_call_pos[1][0] as i16) > chankan_dec.pon_pos[1][0]);
        assert_eq!(
            chankan_dec.pon_pos[1][1], -1,
            "Daiminkan slot must have pon_pos == -1"
        );
        assert_eq!(chankan_dec.kyoku_delta_pts, 2000);
    }

    #[test]
    fn v72_real_houou_matches_v71_decisions_and_conserves_tiles() {
        let houou =
            std::path::Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
        if !houou.is_dir() {
            return;
        }
        let mut tested = 0usize;
        let mut total_decs = 0usize;
        let mut total_pons = 0usize;
        let mut total_kakans = 0usize;
        for ent in std::fs::read_dir(houou).unwrap().flatten() {
            let p = ent.path();
            if !p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")) {
                continue;
            }
            let raw = crate::decompress::read_mjai_file(&p).unwrap();
            let Ok(g71) = replay_mjai_jsonl_v71(&raw, None) else {
                continue;
            };
            let g72 = replay_mjai_jsonl_v72(&raw).expect("v72 must replay every valid v71 game");
            assert_eq!(g72.decisions.len(), g71.legal_u8.len());
            assert_eq!(g72.scores, g71.scores);
            assert_eq!(g72.ranks, g71.ranks);
            for (i, dec) in g72.decisions.iter().enumerate() {
                assert_tile_conservation(dec);
                assert_eq!(dec.r#pub.seat, g71.seats_u8[i]);
                assert_eq!(dec.forced, u8::from(g71.legal_u8[i] <= 1));
                let off = g71.offsets_u32[i] as usize;
                let cidx = usize::from(g71.chosen_u8[i]);
                let v71_aid = g71.actions_i8[(off + cidx) * ACTION_WIDTH] as u8;
                assert_eq!(dec.chosen_action_id, v71_aid);
                for seat in 0..4usize {
                    let ml = usize::from(dec.r#pub.meld_len[seat]);
                    for m in 0..4usize {
                        if m < ml && dec.r#pub.meld_kind[seat][m] == KIND_PON as u8 {
                            total_pons += 1;
                            assert_eq!(
                                dec.pon_pos[seat][m],
                                dec.r#pub.meld_call_pos[seat][m] as i16
                            );
                            assert!(dec.pon_pos[seat][m] > 0);
                            assert!(dec.pon_has_red[seat][m] <= 1);
                        } else if m < ml && dec.r#pub.meld_kind[seat][m] == KIND_KAKAN as u8 {
                            total_kakans += 1;
                            assert!(dec.pon_pos[seat][m] > 0);
                            assert!(
                                (dec.r#pub.meld_call_pos[seat][m] as i16) > dec.pon_pos[seat][m]
                            );
                            assert!(dec.pon_has_red[seat][m] <= 1);
                        } else {
                            assert_eq!(dec.pon_pos[seat][m], -1);
                            assert_eq!(dec.pon_has_red[seat][m], 0);
                        }
                    }
                }
            }
            total_decs += g72.decisions.len();
            tested += 1;
            if tested >= 5 {
                break;
            }
        }
        assert!(tested >= 1, "expected >= 1 real Houou game tested");
        assert!(
            total_decs > 500,
            "expected > 500 decisions, got {total_decs}"
        );
        assert!(
            total_pons >= 1,
            "expected >= 1 real Pon in Houou games (kakans={total_kakans})"
        );
    }
}
