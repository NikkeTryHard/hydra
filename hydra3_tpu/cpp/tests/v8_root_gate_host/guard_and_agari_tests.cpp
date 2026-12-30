#include "tests/v8_root_gate_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_root_gate_host {

bool test_1_negative_guards() {
    RootGateInputs in{};
    RootGateConfig cfg{};
    OutputStore st;
    st.init(4, 4);
    RootGateOutputs out = st.view();

    // B == 0 succeeds cleanly.
    in.B = 0;
    gate_and_build_shortlists_batch(in, cfg, out, 1);
    if (out.n_hard != 0 || out.n_forced != 0 || out.n_injected != 0) {
        std::fprintf(stderr, "FAIL[TEST 1]: B=0 non-zero counts\n");
        return false;
    }

    in.B = -1;
    if (!expect_throws<std::invalid_argument>(
            [&]() {
                gate_and_build_shortlists_batch(in, cfg, out, 1);
            },
            "B < 0"
        )) {
        return false;
    }

    in.B = 1;
    if (!expect_throws<std::invalid_argument>(
            [&]() {
                gate_and_build_shortlists_batch(in, cfg, out, 1);
            },
            "null logits/desc/lc with B > 0"
        )) {
        return false;
    }

    std::vector<float> lg(kRootGateMaxActions, 0.0F);
    std::vector<std::int8_t> db(kRootGateMaxActions * kRootGateDescStride, 0);
    std::vector<std::int32_t> lc = {2};
    in.logits = lg.data();
    in.desc_bk = db.data();
    in.legal_counts = lc.data();

    RootGateConfig bad_m0 = cfg;
    bad_m0.shortlist_m = 0;
    RootGateConfig bad_m33 = cfg;
    bad_m33.shortlist_m = 33;
    RootGateConfig bad_fl = cfg;
    bad_fl.prior_kl_floor = 0.5;
    RootGateConfig bad_nan = cfg;
    bad_nan.prior_kl_floor = std::numeric_limits<double>::quiet_NaN();

    if (!expect_throws<std::invalid_argument>(
            [&]() {
                gate_and_build_shortlists_batch(in, bad_m0, out, 1);
            },
            "shortlist_m=0"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                gate_and_build_shortlists_batch(in, bad_m33, out, 1);
            },
            "shortlist_m=33"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                gate_and_build_shortlists_batch(in, bad_fl, out, 1);
            },
            "prior_kl_floor > 0"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                gate_and_build_shortlists_batch(in, bad_nan, out, 1);
            },
            "prior_kl_floor NaN"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                gate_and_build_shortlists_batch(in, cfg, out, -1);
            },
            "num_threads < 0"
        )) {
        return false;
    }
    std::printf("[TEST 1] Negative bounds & null-pointer guards OK\n");
    return true;
}

bool test_2_agari_and_twin_and_red5() {
    // 6 roots:
    //   b=0: CertTop Ron (slot 1, lower logit) overrides discard (slot 0, higher logit), not hard
    //   b=1: CertBottom Tsumo (slot 0, logit 9.0) suppressed -> slot 1 (discard 2m) chosen, 1 eff
    //   b=2: CertBottom Ron (still_4th_ends=1) with hero_riichi=1 -> NOT suppressed (slot 0 Ron)
    //   b=3: Same-tile (DISCARD 5m, TSUMOGIRI 5m) twin collapse -> 1 effective candidate, merged
    //   b=4: collapse_red5_dominated (5m black slot 1 + 0m red slot 0 in dama; 5p black slot 3 +
    //        0p red slot 2 in Riichi) -> both red5s collapsed via logaddexp into black5s
    //   b=5: Same red5 setup as b=4, but Oorasu sub-30k (col 97 = 1.0) -> red5 NOT collapsed
    constexpr int kB = 6;
    std::vector<float> lg(static_cast<std::size_t>(kB) * kRootGateMaxActions, 0.0F);
    std::vector<std::int8_t> db(
        static_cast<std::size_t>(kB) * kRootGateMaxActions * kRootGateDescStride,
        0
    );
    std::vector<std::int32_t> lc = {2, 2, 2, 2, 4, 4};
    std::vector<std::uint16_t> tok(static_cast<std::size_t>(kB) * kRootGateTokStride, 0U);

    // b=0: CertTop Ron at slot 1 vs Discard at slot 0.
    set_desc(db, 0, 0, kKindDiscard, 1);
    set_desc(db, 0, 1, kKindRon, -1);
    lg[0 * 32 + 0] = 5.0F;
    lg[0 * 32 + 1] = 1.0F;
    set_tok(tok, 0, kTokMatchRow, kTokMatchColCertTop, 1.0F);

    // b=1: CertBottom Tsumo at slot 0 suppressed -> slot 1 discard wins (eff_cnt=1 -> not hard).
    set_desc(db, 1, 0, kKindTsumo, -1);
    set_desc(db, 1, 1, kKindDiscard, 2);
    lg[1 * 32 + 0] = 9.0F;
    lg[1 * 32 + 1] = 0.5F;
    set_tok(tok, 1, kTokMatchRow, kTokMatchColCertBottom, 1.0F);

    // b=2: still_4th_ends=1 on Ron, but hero_riichi=1 -> NOT suppressed -> slot 0 Ron wins;
    // margin = 0.2 < 2.0 -> hard turn with {Ron, Pass}!
    set_desc(db, 2, 0, kKindRon, -1);
    set_desc(db, 2, 1, 0, -1);  // Pass
    lg[2 * 32 + 0] = 2.0F;
    lg[2 * 32 + 1] = 1.8F;
    set_tok(tok, 2, kTokMatchRow, kTokMatchColStill4thEnds, 1.0F);
    set_tok(tok, 2, kTokHeroSeatRow, kTokSeatColRiichi, 1.0F);

    // b=3: Exact same-tile twin (slot 0 DISCARD 5m lg=1.0, slot 1 TSUMOGIRI 5m lg=1.0 tie ->
    // smaller index 0 wins, eff_cnt=1 -> not hard).
    set_desc(db, 3, 0, kKindDiscard, 4, 0, 0);
    set_desc(db, 3, 1, kKindTsumogiri, 4, 0, 1);
    lg[3 * 32 + 0] = 1.0F;
    lg[3 * 32 + 1] = 1.0F;

    // b=4: Red-5 dominated in dama (0m slot 0 lg=3.0, 5m slot 1 lg=2.0) and Riichi
    // (0p slot 2 lg=2.5, 5p slot 3 lg=1.5). Collapsing merges 0->1 and 2->3.
    set_desc(db, 4, 0, kKindDiscard, 4, 1, 0);
    set_desc(db, 4, 1, kKindDiscard, 4, 0, 0);
    set_desc(db, 4, 2, kKindRiichiDiscard, 13, 1, 0);
    set_desc(db, 4, 3, kKindRiichiDiscard, 13, 0, 0);
    lg[4 * 32 + 0] = 3.0F;
    lg[4 * 32 + 1] = 2.0F;
    lg[4 * 32 + 2] = 2.5F;
    lg[4 * 32 + 3] = 1.5F;

    // b=5: Identical to b=4 but Oorasu sub-30k -> skip red5 collapse -> slot 0 stays chosen!
    for (int s = 0; s < 4; ++s) {
        std::memcpy(
            db.data() + 5U * 32U * 16U + static_cast<std::size_t>(s) * 16U,
            db.data() + 4U * 32U * 16U + static_cast<std::size_t>(s) * 16U,
            16U
        );
        lg[5 * 32 + s] = lg[4 * 32 + s];
    }
    set_tok(tok, 5, kTokMatchRow, kTokMatchColOorasuSub30k, 1.0F);

    RootGateInputs in{};
    in.logits = lg.data();
    in.desc_bk = db.data();
    in.legal_counts = lc.data();
    in.tok_pub_128 = tok.data();
    in.B = kB;

    RootGateConfig cfg{};
    cfg.margin_thr = 2.0F;
    cfg.shortlist_m = 4;
    cfg.agari_certified = true;
    cfg.collapse_red5_dominated = true;

    OutputStore st;
    st.init(kB, cfg.shortlist_m);
    RootGateOutputs out = st.view();
    gate_and_build_shortlists_batch(in, cfg, out, 1);

    if (out.chosen[0] != 1 || out.chosen[1] != 1 || out.chosen[2] != 0 || out.chosen[3] != 0 ||
        out.chosen[4] != 1 || out.chosen[5] != 0) {
        std::fprintf(
            stderr,
            "FAIL[TEST 2]: chosen=(%d,%d,%d,%d,%d,%d) expected=(1,1,0,0,1,0)\n",
            out.chosen[0],
            out.chosen[1],
            out.chosen[2],
            out.chosen[3],
            out.chosen[4],
            out.chosen[5]
        );
        return false;
    }
    if (out.n_hard != 3 || out.hard_slots[0] != 2 || out.hard_slots[1] != 4 ||
        out.hard_slots[2] != 5) {
        std::fprintf(
            stderr,
            "FAIL[TEST 2]: n_hard=%d hard_slots=(%d,%d,%d) expected 3:(2,4,5)\n",
            out.n_hard,
            out.hard_slots[0],
            out.hard_slots[1],
            out.hard_slots[2]
        );
        return false;
    }
    // Check b=4 merged log_pis against exact logaddexp(3.0, 2.0) vs logaddexp(2.5, 1.5).
    const double l1 = static_cast<double>(static_cast<float>(logaddexp_f64(3.0, 2.0)));
    const double l3 = static_cast<double>(static_cast<float>(logaddexp_f64(2.5, 1.5)));
    const double lz4 = logaddexp_f64(l1, l3);
    if (out.cand_cnt[1] != 2 || out.cands[1 * 4 + 0] != 1 || out.cands[1 * 4 + 1] != 3 ||
        !near(out.log_pis[1 * 4 + 0], l1 - lz4, 1.0e-6) ||
        !near(out.log_pis[1 * 4 + 1], l3 - lz4, 1.0e-6)) {
        std::fprintf(stderr, "FAIL[TEST 2]: red5 collapsed shortlist/log_pis mismatch on b=4\n");
        return false;
    }
    // Check b=5 kept all 4 candidates and sl_faces deduplicated (4, 13, -1, -1).
    if (out.cand_cnt[2] != 4 || out.sl_faces[2 * 4 + 0] != 4 || out.sl_faces[2 * 4 + 1] != 13 ||
        out.sl_faces[2 * 4 + 2] != -1 || out.sl_faces[2 * 4 + 3] != -1) {
        std::fprintf(stderr, "FAIL[TEST 2]: b=5 sub30k bypass or sl_faces dedup mismatch\n");
        return false;
    }
    std::printf("[TEST 2] AgariOrder.CERTIFIED + twin collapse + red5 dominance OK\n");
    return true;
}

}  // namespace hydra3_tpu_tests::v8_root_gate_host
