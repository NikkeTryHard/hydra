use super::*;
use crate::mahjax_wire::TOKEN_ELEMS;

#[test]
fn early_dora_consecutive_daiminkan_to_kakan_flushes_d1_after_chankan() {
    // Early-dora MJAI feed: Kan #1 (daiminkan on 4p) emits dora D1=8s BEFORE rinshan draw,
    // then seat 1 immediately declares Kakan #2 (P) emitting early dora D2=6p.
    // D1=8s (face 25) MUST be flushed into indicator slot 1 once Kakan #2's Chankan window
    // passes, while D2=6p (face 14) stays deferred in slot 2 until the post-Kakan dahai.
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
        "{\"type\":\"dora\",\"dora_marker\":\"8s\"}\n",
        "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"5s\"}\n",
        "{\"type\":\"kakan\",\"actor\":1,\"pai\":\"P\",\"consumed\":[\"P\",\"P\",\"P\"]}\n",
        "{\"type\":\"dora\",\"dora_marker\":\"6p\"}\n",
        "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"5m\"}\n",
        "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"5m\",\"tsumogiri\":true}\n",
        "{\"type\":\"ryukyoku\",\"reason\":\"fanpai\"}\n",
        "{\"type\":\"end_kyoku\"}\n",
        "{\"type\":\"end_game\"}\n"
    );
    let game = replay_mjai_jsonl(mjai.as_bytes()).expect("early-dora chained kan replay ok");
    let last_dec = game.legal.len() - 1;
    let last_tok = &game.tokens_bf16[last_dec * TOKEN_ELEMS..(last_dec + 1) * TOKEN_ELEMS];
    assert_eq!(
        last_tok[25 * 48 + 7],
        16256,
        "D1=8s from Daiminkan #1 must flush on Kakan #2 post-Chankan commit"
    );
    assert_eq!(
        last_tok[14 * 48 + 8],
        0,
        "D2=6p from Kakan #2 must stay deferred until post-Kakan dahai"
    );
}

#[test]
fn early_dora_consecutive_kan_keeps_d1_hidden_during_chankan_ron() {
    // Seat 0 holds 123m 456m 123s 77s 56p (waiting on 4p/7p). Seat 1 Pons 7p from Seat 2,
    // Daiminkans P from Seat 0 (early dora D1=8s), draws 4th 7p on rinshan, and declares
    // Kakan #2 on 7p. During Seat 0's Chankan Ron window, D1=8s must stay hidden.
    let mjai = concat!(
        "{\"type\":\"start_kyoku\",\"bakaze\":\"E\",\"kyoku\":1,\"honba\":0,\"kyoutaku\":0,\"oya\":0,\"scores\":[25000,25000,25000,25000],\"dora_marker\":\"E\",\"tehais\":[[\"1m\",\"2m\",\"3m\",\"4m\",\"5m\",\"6m\",\"1s\",\"2s\",\"3s\",\"7s\",\"7s\",\"5p\",\"6p\"],[\"7p\",\"7p\",\"P\",\"P\",\"P\",\"1p\",\"2p\",\"3p\",\"7m\",\"8m\",\"9m\",\"F\",\"W\"],[\"1m\",\"2m\",\"3m\",\"7m\",\"8m\",\"9m\",\"1p\",\"2p\",\"3p\",\"8p\",\"8p\",\"9p\",\"7p\"],[\"4m\",\"5m\",\"6m\",\"7m\",\"8m\",\"9m\",\"4s\",\"5s\",\"6s\",\"8s\",\"8s\",\"9s\",\"S\"]]}\n",
        "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"9p\"}\n",
        "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"9p\",\"tsumogiri\":true}\n",
        "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"W\"}\n",
        "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"W\",\"tsumogiri\":true}\n",
        "{\"type\":\"tsumo\",\"actor\":2,\"pai\":\"N\"}\n",
        "{\"type\":\"dahai\",\"actor\":2,\"pai\":\"7p\",\"tsumogiri\":false}\n",
        "{\"type\":\"pon\",\"actor\":1,\"target\":2,\"pai\":\"7p\",\"consumed\":[\"7p\",\"7p\"]}\n",
        "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"F\",\"tsumogiri\":false}\n",
        "{\"type\":\"tsumo\",\"actor\":2,\"pai\":\"N\"}\n",
        "{\"type\":\"dahai\",\"actor\":2,\"pai\":\"N\",\"tsumogiri\":true}\n",
        "{\"type\":\"tsumo\",\"actor\":3,\"pai\":\"N\"}\n",
        "{\"type\":\"dahai\",\"actor\":3,\"pai\":\"N\",\"tsumogiri\":true}\n",
        "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"P\"}\n",
        "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"P\",\"tsumogiri\":true}\n",
        "{\"type\":\"kan\",\"actor\":1,\"target\":0,\"pai\":\"P\",\"consumed\":[\"P\",\"P\",\"P\"]}\n",
        "{\"type\":\"dora\",\"dora_marker\":\"8s\"}\n",
        "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"7p\"}\n",
        "{\"type\":\"kakan\",\"actor\":1,\"pai\":\"7p\",\"consumed\":[\"7p\",\"7p\",\"7p\"]}\n",
        "{\"type\":\"hora\",\"actor\":0,\"target\":1,\"pai\":\"7p\",\"deltas\":[2000,-2000,0,0]}\n",
        "{\"type\":\"end_kyoku\"}\n",
        "{\"type\":\"end_game\"}\n"
    );
    let game = replay_mjai_jsonl(mjai.as_bytes()).expect("chankan chained kan replay ok");
    let chankan_dec = game.legal.len() - 1;
    assert_eq!(game.seats[chankan_dec], 0);
    let tok = &game.tokens_bf16[chankan_dec * TOKEN_ELEMS..(chankan_dec + 1) * TOKEN_ELEMS];
    assert_eq!(
        tok[25 * 48 + 7],
        0,
        "D1=8s must stay hidden during Kakan #2 Chankan Ron window"
    );
}
