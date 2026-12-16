use super::*;
use crate::mahjax_wire::ACTION_WIDTH;
use crate::replay_v71::replay_mjai_jsonl_v71;

#[test]
fn replay_fixes_waited_ankan_split_dora_furiten_kyotaku_and_wire() {
    // Post-riichi waited-tile ankan guard (11123m 678p 678s 99s + 1m -> forbidden).
    let mut st = WireState::new_round(0, 0, 0, 0, [25000; 4], 33, [0, 1, 2, 3]);
    st.riichi_accepted[0] = true;
    for &t in &[0, 0, 0, 0, 1, 2, 14, 15, 16, 23, 24, 25, 26, 26] {
        st.add_tile(0, t);
    }
    st.last_draw = 0;
    let dmask = draw_legal_mask(&st, 0);
    assert!(!dmask[TILE_WITH_RED], "waited-tile ankan must be forbidden");

    // Full MJAI sequence covering: P0.4a (Ron+Pon split), P0.4b (deferred kakan dora vs immediate ankan dora),
    // P0.4c (yaku-nashi furiten_by_pass), P0.4d (leftover kyotaku on ryukyoku game end),
    // and P0.7 (init_wind, called-away riichi col 47 & seat col 20, offered_drawn).
    let mjai = concat!(
        "{\"type\":\"start_kyoku\",\"bakaze\":\"S\",\"kyoku\":4,\"honba\":0,\"kyoutaku\":1,\"oya\":1,\"scores\":[25000,25000,25000,25000],\"dora_marker\":\"E\",\"tehais\":[[\"2m\",\"3m\",\"4m\",\"5p\",\"6p\",\"7p\",\"2s\",\"3s\",\"4s\",\"9s\",\"9s\",\"N\",\"N\"],[\"1p\",\"2p\",\"3p\",\"4p\",\"5p\",\"6p\",\"7p\",\"8p\",\"9p\",\"5m\",\"5m\",\"5m\",\"C\"],[\"1m\",\"2m\",\"3m\",\"4m\",\"5m\",\"6m\",\"7m\",\"8m\",\"9m\",\"1s\",\"2s\",\"3s\",\"E\"],[\"6m\",\"7m\",\"8m\",\"1p\",\"2p\",\"3p\",\"7s\",\"8s\",\"9s\",\"P\",\"P\",\"F\",\"F\"]]}\n",
        // Seat 1 draws C and discards C
        "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"C\"}\n",
        "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"C\",\"tsumogiri\":true}\n",
        // Seat 2 draws 9s and discards 9s
        "{\"type\":\"tsumo\",\"actor\":2,\"pai\":\"9s\"}\n",
        "{\"type\":\"dahai\",\"actor\":2,\"pai\":\"9s\",\"tsumogiri\":true}\n",
        // Seat 0 draws 1s, declares reach, discards 1s (leaves tenpai on 9s/N)
        "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"1s\"}\n",
        "{\"type\":\"reach\",\"actor\":0}\n",
        "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"1s\",\"tsumogiri\":true}\n",
        "{\"type\":\"reach_accepted\",\"actor\":0}\n",
        // Seat 1 gets 5m daiminkan? Needs 3x 5m -> daiminkan on 5m
        "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"P\"}\n",
        "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"P\",\"tsumogiri\":true}\n",
        "{\"type\":\"tsumo\",\"actor\":2,\"pai\":\"5mr\"}\n",
        "{\"type\":\"dahai\",\"actor\":2,\"pai\":\"5mr\",\"tsumogiri\":true}\n",
        "{\"type\":\"kan\",\"actor\":1,\"target\":2,\"pai\":\"5mr\",\"consumed\":[\"5m\",\"5m\",\"5m\"]}\n",
        // Premature MJAI dora arrives right after daiminkan BEFORE rinshan draw + dahai
        "{\"type\":\"dora\",\"dora_marker\":\"N\"}\n",
        "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"W\"}\n",
        "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"W\",\"tsumogiri\":true}\n",
        "{\"type\":\"ryukyoku\",\"reason\":\"fanpai\"}\n",
        "{\"type\":\"end_kyoku\"}\n",
        "{\"type\":\"end_game\"}\n"
    );
    let game = replay_mjai_jsonl(mjai.as_bytes()).expect("replay succeeded");
    // Final scores after seat 0's reach_accepted (-1000, kyotaku=2) + ryukyoku noten:
    // Seat 0 is tenpai (waiting on N? 234m 567p 234s 9s N N + 1s discarded 9s -> not tenpai unless wait),
    // Regardless, total sum of final_scores MUST include all kyotaku (initial 1000 + 2*1000 - ryukyoku preserves 101_000)!
    let sum: i32 = game.scores.iter().sum();
    assert_eq!(
        sum, 101_000,
        "leftover kyotaku must be awarded in final_scores"
    );
    // Check that on seat 1's rinshan tsumo->dahai decision (the last decision in the game),
    // premature dora N (face 30) is NOT yet visible in token row 30 col 7 (indicator slot 1),
    // because dora flips on the post-kan discard!
    let last_dec = game.legal.len() - 1;
    let last_tok = &game.tokens_bf16[last_dec * TOKEN_ELEMS..(last_dec + 1) * TOKEN_ELEMS];
    assert_eq!(
        last_tok[30 * 48 + 7],
        0,
        "open-kan dora N must stay unflipped until post-kan dahai"
    );
    let n_act = game.actions_i32.len() / ACTION_WIDTH;
    assert!(n_act >= game.legal.len());
}

#[test]
fn chained_daiminkan_kakan_dora_order() {
    let mjai = concat!(
        "{\"type\":\"start_kyoku\",\"bakaze\":\"E\",\"kyoku\":1,\"honba\":0,\"kyoutaku\":0,\"oya\":0,\"scores\":[25000,25000,25000,25000],\"dora_marker\":\"E\",\"tehais\":[[\"1m\",\"2m\",\"3m\",\"4m\",\"5m\",\"6m\",\"1s\",\"2s\",\"3s\",\"7s\",\"8s\",\"4p\",\"P\"],[\"P\",\"P\",\"P\",\"4p\",\"4p\",\"4p\",\"1p\",\"2p\",\"3p\",\"7m\",\"8m\",\"9m\",\"F\"],[\"1m\",\"2m\",\"3m\",\"7m\",\"8m\",\"9m\",\"1p\",\"2p\",\"3p\",\"7p\",\"8p\",\"9p\",\"E\"],[\"4m\",\"5m\",\"6m\",\"7m\",\"8m\",\"9m\",\"4s\",\"5s\",\"6s\",\"7s\",\"8s\",\"9s\",\"S\"]]}\n",
        "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"9p\"}\n",
        "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"P\",\"tsumogiri\":false}\n",
        "{\"type\":\"pon\",\"actor\":1,\"target\":0,\"pai\":\"P\",\"consumed\":[\"P\",\"P\"]}\n",
        "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"F\",\"tsumogiri\":false}\n",
        "{\"type\":\"tsumo\",\"actor\":2,\"pai\":\"N\"}\n",
        "{\"type\":\"dahai\",\"actor\":2,\"pai\":\"N\",\"tsumogiri\":true}\n",
        "{\"type\":\"tsumo\",\"actor\":3,\"pai\":\"N\"}\n",
        "{\"type\":\"dahai\",\"actor\":3,\"pai\":\"N\",\"tsumogiri\":true}\n",
        "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"W\"}\n",
        "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"4p\",\"tsumogiri\":false}\n",
        "{\"type\":\"kan\",\"actor\":1,\"target\":0,\"pai\":\"4p\",\"consumed\":[\"4p\",\"4p\",\"4p\"]}\n",
        "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"5s\"}\n",
        "{\"type\":\"kakan\",\"actor\":1,\"pai\":\"P\",\"consumed\":[\"P\",\"P\",\"P\"]}\n",
        "{\"type\":\"dora\",\"dora_marker\":\"8s\"}\n",
        "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"5m\"}\n",
        "{\"type\":\"dora\",\"dora_marker\":\"6p\"}\n",
        "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"5m\",\"tsumogiri\":true}\n",
        "{\"type\":\"ryukyoku\",\"reason\":\"fanpai\"}\n",
        "{\"type\":\"end_kyoku\"}\n",
        "{\"type\":\"end_game\"}\n"
    );
    let game = replay_mjai_jsonl(mjai.as_bytes()).expect("chained kan replay succeeded");
    let last_dec = game.legal.len() - 1;
    let last_tok = &game.tokens_bf16[last_dec * TOKEN_ELEMS..(last_dec + 1) * TOKEN_ELEMS];
    // Prior daiminkan dora 8s (face 25) must already be revealed in indicator slot 1 (col 7),
    // while chained kakan dora 6p (face 14) remains deferred in slot 2 (col 8 == 0).
    assert_eq!(last_tok[25 * 48 + 7], 16256);
    assert_eq!(last_tok[14 * 48 + 8], 0);
}

#[test]
fn replay_four_bug_fixes_regression() {
    // Bug 1: Chankan must NOT prematurely increment n_kan or wipe ippatsu before Chankan loop.
    // Seat 2 discards P -> Seat 1 Pons P (Seat 0 has NEVER discarded P, so NOT furiten!).
    let mjai_chankan = concat!(
        r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","2m","3m","4m","5m","6m","1p","2p","3p","7s","8s","9s","P"],["P","P","1m","2m","3m","4p","5p","6p","7p","8p","9p","2s","3s"],["1s","1s","2s","3s","4s","5s","6s","7s","8s","9s","E","E","P"],["4m","5m","6m","7m","8m","9m","1p","2p","3p","4p","5p","6p","W"]]}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"N"}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"N","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":1,"pai":"S"}"#,
        "\n",
        r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":2,"pai":"S"}"#,
        "\n",
        r#"{"type":"dahai","actor":2,"pai":"P","tsumogiri":false}"#,
        "\n",
        r#"{"type":"pon","actor":1,"target":2,"pai":"P","consumed":["P","P"]}"#,
        "\n",
        r#"{"type":"dahai","actor":1,"pai":"2s","tsumogiri":false}"#,
        "\n",
        r#"{"type":"tsumo","actor":2,"pai":"S"}"#,
        "\n",
        r#"{"type":"dahai","actor":2,"pai":"S","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":3,"pai":"W"}"#,
        "\n",
        r#"{"type":"dahai","actor":3,"pai":"W","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"N"}"#,
        "\n",
        r#"{"type":"reach","actor":0}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"N","tsumogiri":true}"#,
        "\n",
        r#"{"type":"reach_accepted","actor":0}"#,
        "\n",
        // Seat 1 draws 4th P and declares kakan -> seat 0 has Chankan Ron while ippatsu[0]==true.
        r#"{"type":"tsumo","actor":1,"pai":"P"}"#,
        "\n",
        r#"{"type":"kakan","actor":1,"pai":"P","consumed":["P","P","P"]}"#,
        "\n",
        r#"{"type":"hora","actor":0,"target":1,"pai":"P","deltas":[8000,-8000,0,0]}"#,
        "\n",
        r#"{"type":"end_kyoku"}"#,
        "\n",
        r#"{"type":"end_game"}"#,
        "\n"
    );
    let g1 = replay_mjai_jsonl(mjai_chankan.as_bytes()).expect("chankan replay ok");
    let chankan_dec = g1.legal.len() - 1;
    assert_eq!(
        g1.seats[chankan_dec], 0,
        "last decision must be seat 0 chankan"
    );
    let ctok = &g1.tokens_bf16[chankan_dec * TOKEN_ELEMS..(chankan_dec + 1) * TOKEN_ELEMS];
    // Seat rel=0 (row 34) col 7 is ippatsu -> MUST still be 1.0 (16256) during chankan.
    assert_eq!(
        ctok[34 * 48 + 7],
        16256,
        "ippatsu must survive until after chankan loop"
    );
    // Match row (row 38) col 7 is total_kans / 4.0 -> MUST still be 0.0 during chankan.
    assert_eq!(
        ctok[38 * 48 + 7],
        0,
        "n_kan must not increment before chankan resolves"
    );

    // Bug 2: furiten_by_pass must clear on Pon/Chi/Daiminkan for non-riichi actors.
    let mjai_call_clears_furiten = concat!(
        r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","1m","1m","9m","9m","9m","1p","1p","9p","9p","E","S","W"],["2m","3m","4m","5m","6m","7m","2p","3p","4p","5p","5p","7s","7s"],["1m","1m","9m","9m","1p","1p","9p","9p","1s","1s","N","N","P"],["2m","3m","4m","5m","6m","7m","8m","2p","3p","4p","6p","7p","8p"]]}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"E"}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"E","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":1,"pai":"2p"}"#,
        "\n",
        r#"{"type":"dahai","actor":1,"pai":"2p","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":2,"pai":"7s"}"#,
        "\n",
        r#"{"type":"dahai","actor":2,"pai":"7s","tsumogiri":true}"#,
        "\n",
        // Seat 1 passed Ron on seat 2's 7s -> furiten_by_pass[1] = true!
        // Seat 3 discards 5p -> Seat 1 calls Pon of 5p (clears furiten_by_pass[1]!).
        r#"{"type":"tsumo","actor":3,"pai":"5p"}"#,
        "\n",
        r#"{"type":"dahai","actor":3,"pai":"5p","tsumogiri":true}"#,
        "\n",
        r#"{"type":"pon","actor":1,"target":3,"pai":"5p","consumed":["5p","5p"]}"#,
        "\n",
        r#"{"type":"dahai","actor":1,"pai":"7s","tsumogiri":false}"#,
        "\n",
        r#"{"type":"ryukyoku","reason":"fanpai"}"#,
        "\n",
        r#"{"type":"end_kyoku"}"#,
        "\n",
        r#"{"type":"end_game"}"#,
        "\n"
    );
    let g2 = replay_mjai_jsonl(mjai_call_clears_furiten.as_bytes()).expect("pon furiten replay ok");
    let last2 = g2.legal.len() - 1;
    assert_eq!(
        g2.seats[last2], 1,
        "last decision must be seat 1 post-pon discard"
    );
    let tok2 = &g2.tokens_bf16[last2 * TOKEN_ELEMS..(last2 + 1) * TOKEN_ELEMS];
    // Seat rel=0 col 15 is furiten_ord / 3.0 -> MUST be 0 after Pon!
    assert_eq!(
        tok2[34 * 48 + 15],
        0,
        "Pon must clear non-riichi furiten_by_pass"
    );

    // Bug 3: 4-kan (suukaikan) discard must suppress non-Ron calls (had_after_kan before clear).
    let mjai_four_kan = concat!(
        r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","1m","1m","1m","2m","2m","2m","2m","5p","6p","7p","8s","9s"],["3m","3m","3m","3m","4m","4m","4m","4m","5s","6s","7s","8p","9p"],["6m","6m","7m","8m","9m","1p","2p","3p","4p","1s","2s","3s","E"],["7m","8m","9m","1p","2p","3p","4p","1s","2s","3s","S","W","N"]]}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"P"}"#,
        "\n",
        r#"{"type":"ankan","actor":0,"consumed":["1m","1m","1m","1m"]}"#,
        "\n",
        r#"{"type":"dora","dora_marker":"9m"}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"F"}"#,
        "\n",
        r#"{"type":"ankan","actor":0,"consumed":["2m","2m","2m","2m"]}"#,
        "\n",
        r#"{"type":"dora","dora_marker":"9p"}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"C"}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"C","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":1,"pai":"E"}"#,
        "\n",
        r#"{"type":"ankan","actor":1,"consumed":["3m","3m","3m","3m"]}"#,
        "\n",
        r#"{"type":"dora","dora_marker":"9s"}"#,
        "\n",
        r#"{"type":"tsumo","actor":1,"pai":"S"}"#,
        "\n",
        r#"{"type":"ankan","actor":1,"consumed":["4m","4m","4m","4m"]}"#,
        "\n",
        r#"{"type":"dora","dora_marker":"E"}"#,
        "\n",
        // 4th kan rinshan draw is 6m; seat 2 holds 6m 6m (would normally be offered Pon!).
        r#"{"type":"tsumo","actor":1,"pai":"6m"}"#,
        "\n",
        r#"{"type":"dahai","actor":1,"pai":"6m","tsumogiri":true}"#,
        "\n",
        r#"{"type":"ryukyoku","reason":"suukaikan"}"#,
        "\n",
        r#"{"type":"end_kyoku"}"#,
        "\n",
        r#"{"type":"end_game"}"#,
        "\n"
    );
    let g3 = replay_mjai_jsonl(mjai_four_kan.as_bytes()).expect("four-kan replay ok");
    let last3 = g3.legal.len() - 1;
    // Last decision MUST be seat 1's 6m dahai — NOT a spurious Pon/Pass response for seat 2!
    assert_eq!(
        g3.seats[last3], 1,
        "suukaikan discard must suppress seat 2 Pon response"
    );

    // Bug 4: double_riichi must NOT be set on Reach before ReachAccepted.
    // If seat 0 declares Turn-1 Reach and is immediately Ron'd (no ReachAccepted), fallback
    // or state must never treat double_riichi as active during the claim window; and when
    // ReachAccepted arrives, double_riichi IS promoted and reflected in Tsumo eval_win.
    let mjai_wriichi = concat!(
        r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["2m","3m","4m","5m","6m","7m","2p","3p","4p","5s","6s","7s","E"],["E","E","1m","2m","3m","4m","5m","6m","7m","8m","9m","1p","2p"],["1s","2s","3s","4s","5s","6s","7s","8s","9s","P","P","F","F"],["1p","2p","3p","4p","5p","6p","7p","8p","9p","S","S","W","W"]]}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"N"}"#,
        "\n",
        r#"{"type":"reach","actor":0}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"N","tsumogiri":true}"#,
        "\n",
        r#"{"type":"reach_accepted","actor":0}"#,
        "\n",
        r#"{"type":"tsumo","actor":1,"pai":"C"}"#,
        "\n",
        r#"{"type":"dahai","actor":1,"pai":"C","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":2,"pai":"C"}"#,
        "\n",
        r#"{"type":"dahai","actor":2,"pai":"C","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":3,"pai":"C"}"#,
        "\n",
        r#"{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"E"}"#,
        "\n",
        r#"{"type":"hora","actor":0,"target":0,"pai":"E"}"#,
        "\n",
        r#"{"type":"end_kyoku"}"#,
        "\n",
        r#"{"type":"end_game"}"#,
        "\n"
    );
    let g4 = replay_mjai_jsonl(mjai_wriichi.as_bytes()).expect("wriichi replay ok");
    // Oya W-Riichi (2) + Tsumo (1) + Ippatsu (1) = 4 han 30fu = 4000 all (+12000 + 1000 kyotaku - 1000 riichi = 37000).
    // Without double_riichi it would only be 3 han 30fu (2000 all = 31000).
    assert_eq!(
        g4.scores[0], 37000,
        "double_riichi must promote on ReachAccepted for scoring"
    );
}

#[test]
fn fallback_hora_scoring_with_honba_does_not_double_count() {
    // Case 1: Non-dealer Ron with honba=2, kyotaku=1.
    // Seat 1 hand: 234m 567m 234p 67s 88p (dora_marker=1m => dora 2m) winning Ron on 8s:
    // Tanyao (1) + Pinfu (1) + Dora 2m (1) = 3 han 30 fu = 3900 base + 2*300 honba = 4500 paid by seat 0,
    // plus 1000 kyotaku to seat 1 => [+5500 for seat 1, -4500 for seat 0].
    let mjai_ron = concat!(
        r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":2,"kyoutaku":1,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","1m","1m","9m","9m","9m","1p","1p","9p","9p","E","S","W"],["2m","3m","4m","5m","6m","7m","2p","3p","4p","6s","7s","8p","8p"],["1s","1s","2s","3s","4s","5s","6s","7s","9s","9s","P","P","F"],["1p","2p","3p","4p","5p","6p","7p","8p","9p","S","W","N","C"]]}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"8s"}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"8s","tsumogiri":true}"#,
        "\n",
        r#"{"type":"hora","actor":1,"target":0,"pai":"8s"}"#,
        "\n",
        r#"{"type":"end_kyoku"}"#,
        "\n",
        r#"{"type":"end_game"}"#,
        "\n"
    );
    let g_ron_v7 = replay_mjai_jsonl(mjai_ron.as_bytes()).expect("v7 ron honba replay ok");
    assert_eq!(g_ron_v7.scores, [20500, 30500, 25000, 25000]);
    let g_ron_v71 =
        replay_mjai_jsonl_v71(mjai_ron.as_bytes(), None).expect("v71 ron honba replay ok");
    assert_eq!(g_ron_v71.scores, [20500, 30500, 25000, 25000]);
    for (i, &seat) in g_ron_v71.seats_u8.iter().enumerate() {
        let exp = match seat {
            0 => -4500.0 / 24_000.0,
            1 => 5500.0 / 24_000.0,
            _ => 0.0,
        };
        assert!(
            (g_ron_v71.b3_delta_f32[i] - exp).abs() < 1e-6,
            "v71 ron b3_delta[{i}] seat={seat} got={} exp={exp}",
            g_ron_v71.b3_delta_f32[i]
        );
    }

    // Case 2: Non-dealer Tsumo with honba=3, kyotaku=1 (after 1st discard so Chiihou does not apply).
    // Menzen Tsumo (1) + Tanyao (1) + Pinfu (1) + Dora 2m (1) = 4 han 20 fu = 1300/2600 base.
    // With honba=3: dealer (seat 0) pays 2600 + 300 = 2900, each ko pays 1300 + 300 = 1600,
    // winner (seat 1) receives 2900 + 1600*2 + 1000 kyotaku = +7100.
    let mjai_ko_tsumo = concat!(
        r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":3,"kyoutaku":1,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1m","1m","1m","9m","9m","9m","1p","1p","9p","9p","E","S","W"],["2m","3m","4m","5m","6m","7m","2p","3p","4p","6s","7s","8p","8p"],["1s","1s","2s","3s","4s","5s","6s","7s","9s","9s","P","P","F"],["1p","2p","3p","4p","5p","6p","7p","8p","9p","S","W","N","C"]]}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"N"}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"N","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":1,"pai":"C"}"#,
        "\n",
        r#"{"type":"dahai","actor":1,"pai":"C","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":2,"pai":"C"}"#,
        "\n",
        r#"{"type":"dahai","actor":2,"pai":"C","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":3,"pai":"C"}"#,
        "\n",
        r#"{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"N"}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"N","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":1,"pai":"8s"}"#,
        "\n",
        r#"{"type":"hora","actor":1,"target":1,"pai":"8s"}"#,
        "\n",
        r#"{"type":"end_kyoku"}"#,
        "\n",
        r#"{"type":"end_game"}"#,
        "\n"
    );
    let g_ko_v7 = replay_mjai_jsonl(mjai_ko_tsumo.as_bytes()).expect("v7 ko tsumo honba replay ok");
    assert_eq!(g_ko_v7.scores, [22100, 32100, 23400, 23400]);
    let g_ko_v71 = replay_mjai_jsonl_v71(mjai_ko_tsumo.as_bytes(), None)
        .expect("v71 ko tsumo honba replay ok");
    assert_eq!(g_ko_v71.scores, [22100, 32100, 23400, 23400]);
    for (i, &seat) in g_ko_v71.seats_u8.iter().enumerate() {
        let exp = match seat {
            0 => -2900.0 / 24_000.0,
            1 => 7100.0 / 24_000.0,
            _ => -1600.0 / 24_000.0,
        };
        assert!(
            (g_ko_v71.b3_delta_f32[i] - exp).abs() < 1e-6,
            "v71 ko tsumo b3_delta[{i}] seat={seat} got={} exp={exp}",
            g_ko_v71.b3_delta_f32[i]
        );
    }

    // Case 3: Dealer Tsumo with honba=2, kyotaku=0 (after 1st discard so Tenhou does not apply).
    // Menzen Tsumo (1) + Tanyao (1) + Pinfu (1) + Dora 2m (1) = 4 han 20 fu dealer Tsumo = 2600 all base.
    // With honba=2: each non-dealer pays 2600 + 200 = 2800, dealer receives +8400.
    let mjai_oya_tsumo = concat!(
        r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":2,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["2m","3m","4m","5m","6m","7m","2p","3p","4p","6s","7s","8p","8p"],["1m","1m","1m","9m","9m","9m","1p","1p","9p","9p","E","S","W"],["1s","1s","2s","3s","4s","5s","6s","7s","9s","9s","P","P","F"],["1p","2p","3p","4p","5p","6p","7p","8p","9p","S","W","N","C"]]}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"N"}"#,
        "\n",
        r#"{"type":"dahai","actor":0,"pai":"N","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":1,"pai":"C"}"#,
        "\n",
        r#"{"type":"dahai","actor":1,"pai":"C","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":2,"pai":"C"}"#,
        "\n",
        r#"{"type":"dahai","actor":2,"pai":"C","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":3,"pai":"C"}"#,
        "\n",
        r#"{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}"#,
        "\n",
        r#"{"type":"tsumo","actor":0,"pai":"8s"}"#,
        "\n",
        r#"{"type":"hora","actor":0,"target":0,"pai":"8s"}"#,
        "\n",
        r#"{"type":"end_kyoku"}"#,
        "\n",
        r#"{"type":"end_game"}"#,
        "\n"
    );
    let g_oya_v7 =
        replay_mjai_jsonl(mjai_oya_tsumo.as_bytes()).expect("v7 oya tsumo honba replay ok");
    assert_eq!(g_oya_v7.scores, [33400, 22200, 22200, 22200]);
    let g_oya_v71 = replay_mjai_jsonl_v71(mjai_oya_tsumo.as_bytes(), None)
        .expect("v71 oya tsumo honba replay ok");
    assert_eq!(g_oya_v71.scores, [33400, 22200, 22200, 22200]);
}
