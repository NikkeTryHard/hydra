#include "tests/v8_root_gate_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_root_gate_host {

bool test_4_determinism_1t_vs_4t() {
    constexpr int kB = 256;
    constexpr int kM = 4;
    std::vector<float> lg(static_cast<std::size_t>(kB) * kRootGateMaxActions, 0.0F);
    std::vector<std::int8_t> db(
        static_cast<std::size_t>(kB) * kRootGateMaxActions * kRootGateDescStride,
        0
    );
    std::vector<std::int32_t> lc(static_cast<std::size_t>(kB), 0);
    std::vector<std::uint16_t> tok(static_cast<std::size_t>(kB) * kRootGateTokStride, 0U);
    std::vector<float> b2d(static_cast<std::size_t>(kB) * 3U * 34U, 0.0F);

    auto rng = [](std::uint64_t& s) noexcept -> std::uint64_t {
        s += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = s;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    };
    std::uint64_t seed = 0x1484C0DEULL;
    for (int b = 0; b < kB; ++b) {
        const int n_leg = (b % 9 == 0) ? 1 : (2 + static_cast<int>(rng(seed) % 12U));
        lc[static_cast<std::size_t>(b)] = n_leg;
        for (int k = 0; k < n_leg; ++k) {
            const int kd = (k == 0 && (b % 7 == 0))
                ? kKindRiichiDiscard
                : ((k == 1 && (b % 5 == 0)) ? kKindTsumogiri : kKindDiscard);
            const int face = (k < 2 && (b % 5 == 0)) ? 4 : static_cast<int>(rng(seed) % 34U);
            const int red =
                (face == 4 || face == 13 || face == 22) ? static_cast<int>(rng(seed) & 1U) : 0;
            const int fd = (kd == kKindTsumogiri) ? 1 : 0;
            set_desc(db, b, k, kd, face, red, fd);
            const float u = static_cast<float>(rng(seed) >> 40U) * (1.0F / 16777216.0F);
            lg[static_cast<std::size_t>(b) * 32U + static_cast<std::size_t>(k)] = u * 4.0F - 1.0F;
        }
        if ((b & 3) == 0) {
            set_tok(tok, b, kTokOppSeatRow0 + (b % 3), kTokSeatColRiichi, 1.0F);
        }
        if ((b % 11) == 0) {
            set_tok(tok, b, kTokMatchRow, kTokMatchColIsOorasu, 1.0F);
        }
        set_tok(tok, b, kTokHeroSeatRow, kTokSeatColInitWind0 + (b & 3), 1.0F);
        for (int o = 0; o < 3; ++o) {
            for (int f = 0; f < 34; ++f) {
                if ((rng(seed) & 7U) == 0U) {
                    set_tok(tok, b, f, kGenbColA[static_cast<std::size_t>(o)], 1.0F);
                }
                b2d[static_cast<std::size_t>(b) * 102U + static_cast<std::size_t>(o) * 34U +
                    static_cast<std::size_t>(f)] =
                    static_cast<float>(rng(seed) >> 40U) * (0.5F / 16777216.0F);
            }
        }
    }

    RootGateInputs in{};
    in.logits = lg.data();
    in.desc_bk = db.data();
    in.legal_counts = lc.data();
    in.tok_pub_128 = tok.data();
    in.b2_danger = b2d.data();
    in.B = kB;

    RootGateConfig cfg{};
    cfg.margin_thr = 2.0F;
    cfg.threat_margin_thr = 2.5F;
    cfg.shortlist_m = kM;
    cfg.min_prior = 0.01F;
    cfg.prior_kl_floor = -3.0;
    cfg.agari_certified = true;
    cfg.collapse_red5_dominated = true;
    cfg.inject_safe_shortlist = true;
    cfg.stratify_defensive = true;
    cfg.oorasu_4th_kl_guard = true;

    OutputStore s1;
    OutputStore s4;
    s1.init(kB, kM);
    s4.init(kB, kM);
    RootGateOutputs o1 = s1.view();
    RootGateOutputs o4 = s4.view();
    gate_and_build_shortlists_batch(in, cfg, o1, 1);
    gate_and_build_shortlists_batch(in, cfg, o4, 4);

    if (o1.n_hard != o4.n_hard || o1.n_forced != o4.n_forced || o1.n_injected != o4.n_injected ||
        o1.n_hard <= 0 || s1.chosen != s4.chosen) {
        std::fprintf(
            stderr,
            "FAIL[TEST 4]: count/chosen mismatch 1T(%d,%d,%d) vs 4T(%d,%d,%d)\n",
            o1.n_hard,
            o1.n_forced,
            o1.n_injected,
            o4.n_hard,
            o4.n_forced,
            o4.n_injected
        );
        return false;
    }
    const auto nh = static_cast<std::size_t>(o1.n_hard);
    for (std::size_t h = 1U; h < nh; ++h) {
        if (s1.hard_slots[h] <= s1.hard_slots[h - 1U]) {
            std::fprintf(stderr, "FAIL[TEST 4]: hard_slots not strictly ascending\n");
            return false;
        }
    }
    if (std::memcmp(s1.hard_slots.data(), s4.hard_slots.data(), nh * sizeof(std::int32_t)) != 0 ||
        std::memcmp(s1.cand_cnt.data(), s4.cand_cnt.data(), nh * sizeof(std::int32_t)) != 0 ||
        std::memcmp(s1.cands.data(), s4.cands.data(), nh * kM * sizeof(std::int32_t)) != 0 ||
        std::memcmp(s1.log_pis.data(), s4.log_pis.data(), nh * kM * sizeof(double)) != 0 ||
        std::memcmp(s1.genbutsu_hard.data(), s4.genbutsu_hard.data(), nh * 3U * 34U) != 0 ||
        std::memcmp(s1.cand_tile_mask.data(), s4.cand_tile_mask.data(), nh * 34U * sizeof(float)) !=
            0 ||
        std::memcmp(s1.sl_faces.data(), s4.sl_faces.data(), nh * kM * sizeof(std::int32_t)) != 0 ||
        std::memcmp(s1.sl_has_non_discard.data(), s4.sl_has_non_discard.data(), nh) != 0 ||
        std::memcmp(s1.is_s4w_hard.data(), s4.is_s4w_hard.data(), nh) != 0 ||
        std::memcmp(s1.hero_seats.data(), s4.hero_seats.data(), nh * sizeof(std::int32_t)) != 0) {
        std::fprintf(stderr, "FAIL[TEST 4]: 1T vs 4T bit mismatch across hard outputs\n");
        return false;
    }
    std::printf(
        "[TEST 4] 1T == 4T bit-exact determinism OK (B=%d, n_hard=%d, n_forced=%d, n_inj=%d)\n",
        kB,
        o1.n_hard,
        o1.n_forced,
        o1.n_injected
    );
    return true;
}

bool test_5_extra_edge_cases() {
    // Edge cases:
    //   b=0: Haitei Ron with still_4th_ends=1 -> NOT suppressed (wins slot 0).
    //   b=1: All legal actions are CertBottom (lc=2, both Tsumo/Ron CB) -> NOT suppressed!
    //   b=2: Riichi twin collapse (slot 0 RIICHI_DISCARD from_draw=0 lg=1.5 vs slot 1
    //        RIICHI_DISCARD from_draw=1 lg=2.5 -> slot 1 wins, slot 0 dup, merged=logaddexp).
    //   b=3: 4th-copy orphan (face 0 = 1m) with opp_mc=0 and n_orph4=1 -> Kokushi ALIVE -> NOT
    //        zero-risk, so Tier-1 safe injection falls back to face 5 (middle-suit dead-kabe
    //        4th copy: seen4 on 5m, 4m, 6m -> seq_dead & !orphan => 0%-risk!) replacing slot m-1!
    //   b=4: Priority opponent injection: opp 1 is dealer Riichi, opp 2 is non-dealer Riichi;
    //        no common safe tile -> Tier-2 picks opp 1's safe tile (dealer priority) over opp 2!
    constexpr int kB = 5;
    std::vector<float> lg(static_cast<std::size_t>(kB) * kRootGateMaxActions, 0.0F);
    std::vector<std::int8_t> db(
        static_cast<std::size_t>(kB) * kRootGateMaxActions * kRootGateDescStride,
        0
    );
    std::vector<std::int32_t> lc = {2, 2, 3, 4, 4};
    std::vector<std::uint16_t> tok(static_cast<std::size_t>(kB) * kRootGateTokStride, 0U);

    // b=0: Haitei Ron CB bypass.
    set_desc(db, 0, 0, kKindRon, -1);
    set_desc(db, 0, 1, 0, -1);
    lg[0 * 32 + 0] = 5.0F;
    lg[0 * 32 + 1] = 0.0F;
    set_tok(tok, 0, kTokMatchRow, kTokMatchColStill4thEnds, 1.0F);
    set_tok(tok, 0, kTokMatchRow, kTokMatchColIsHaitei, 1.0F);

    // b=1: Both legal actions are raw_cb -> any_non_cb=false -> neither suppressed!
    set_desc(db, 1, 0, kKindTsumo, -1);
    set_desc(db, 1, 1, kKindRon, -1);
    lg[1 * 32 + 0] = 4.0F;
    lg[1 * 32 + 1] = 1.0F;
    set_tok(tok, 1, kTokMatchRow, kTokMatchColCertBottom, 1.0F);
    set_tok(tok, 1, kTokMatchRow, kTokMatchColStill4thEnds, 1.0F);

    // b=2: Riichi twin collapse (slot 0 tedashi 1.5, slot 1 tsumogiri 2.5 -> slot 1 wins, merges
    // slot 0 -> logaddexp(2.5, 1.5) = 2.81326; slot 2 discard 7m lg=2.4 -> margin=0.413 < 2.0!).
    set_desc(db, 2, 0, kKindRiichiDiscard, 6, 0, 0);
    set_desc(db, 2, 1, kKindRiichiDiscard, 6, 0, 1);
    set_desc(db, 2, 2, kKindDiscard, 7, 0, 0);
    lg[2 * 32 + 0] = 1.5F;
    lg[2 * 32 + 1] = 2.5F;
    lg[2 * 32 + 2] = 2.4F;

    // b=3: Kokushi-alive orphan (face 0, seen4=1, opp_mc=0, n_orph4=1 -> NOT 0%-risk) vs
    // non-orphan dead-kabe (face 4=5m, seen4 on 3m,4m,5m,6m -> seq_dead => 0%-risk!).
    // Top-2 shortlist = {slot 0 (lg=3.0), slot 1 (lg=2.8)} (shortlist_m=2); slot 2 is face 0
    // (orphan, NOT 0%-risk, lg=-1.0); slot 3 is face 4 (dead-kabe 0%-risk, lg=-4.0) -> slot 3
    // MUST replace slot 1!
    set_desc(db, 3, 0, kKindDiscard, 10);
    set_desc(db, 3, 1, kKindDiscard, 11);
    set_desc(db, 3, 2, kKindDiscard, 0);
    set_desc(db, 3, 3, kKindDiscard, 4);
    lg[3 * 32 + 0] = 3.0F;
    lg[3 * 32 + 1] = 2.8F;
    lg[3 * 32 + 2] = -1.0F;
    lg[3 * 32 + 3] = -4.0F;
    set_tok(tok, 3, kTokOppSeatRow0 + 0, kTokSeatColRiichi, 1.0F);
    set_tok(tok, 3, 0, kTokTileColSeen4, 1.0F);  // only 1 orphan seen4 & opp_mc=0 -> Kokushi alive!
    set_tok(tok, 3, 3, kTokTileColSeen4, 1.0F);  // 4m seen4
    set_tok(tok, 3, 4, kTokTileColSeen4, 1.0F);  // 5m seen4
    set_tok(tok, 3, 5, kTokTileColSeen4, 1.0F);  // 6m seen4 -> l/m/r all dead for 5m!

    // b=4: Two Riichi opps: opp 1 (dealer) and opp 2 (non-dealer). No common safe tile.
    // Slot 2 safe vs opp 2 (lg=-1.0), Slot 3 safe vs opp 1 dealer (lg=-3.0).
    // Tier-2 MUST inject Slot 3 (dealer priority beats non-dealer even with lower logit)!
    set_desc(db, 4, 0, kKindDiscard, 10);
    set_desc(db, 4, 1, kKindDiscard, 11);
    set_desc(db, 4, 2, kKindDiscard, 20);
    set_desc(db, 4, 3, kKindDiscard, 21);
    lg[4 * 32 + 0] = 3.0F;
    lg[4 * 32 + 1] = 2.8F;
    lg[4 * 32 + 2] = -1.0F;
    lg[4 * 32 + 3] = -3.0F;
    set_tok(tok, 4, kTokOppSeatRow0 + 1, kTokSeatColRiichi, 1.0F);
    set_tok(tok, 4, kTokOppSeatRow0 + 1, kTokSeatColIsDealer, 1.0F);
    set_tok(tok, 4, kTokOppSeatRow0 + 2, kTokSeatColRiichi, 1.0F);
    set_tok(tok, 4, 20, kGenbColA[2], 1.0F);  // safe vs non-dealer opp 2
    set_tok(tok, 4, 21, kGenbColA[1], 1.0F);  // safe vs dealer opp 1

    RootGateInputs in{};
    in.logits = lg.data();
    in.desc_bk = db.data();
    in.legal_counts = lc.data();
    in.tok_pub_128 = tok.data();
    in.B = kB;

    RootGateConfig cfg{};
    cfg.margin_thr = 2.0F;
    cfg.shortlist_m = 2;
    cfg.min_prior = 0.05F;
    cfg.agari_certified = true;
    cfg.inject_safe_shortlist = true;

    OutputStore st;
    st.init(kB, cfg.shortlist_m);
    RootGateOutputs out = st.view();
    gate_and_build_shortlists_batch(in, cfg, out, 1);

    if (out.chosen[0] != 0 || out.chosen[1] != 0 || out.chosen[2] != 1) {
        std::fprintf(
            stderr,
            "FAIL[TEST 5]: chosen=(%d,%d,%d) expected=(0,0,1)\n",
            out.chosen[0],
            out.chosen[1],
            out.chosen[2]
        );
        return false;
    }
    if (out.n_hard != 3 || out.hard_slots[0] != 2 || out.hard_slots[1] != 3 ||
        out.hard_slots[2] != 4 || out.n_injected != 2) {
        std::fprintf(
            stderr,
            "FAIL[TEST 5]: n_hard=%d n_inj=%d slots=(%d,%d,%d)\n",
            out.n_hard,
            out.n_injected,
            out.hard_slots[0],
            out.hard_slots[1],
            out.hard_slots[2]
        );
        return false;
    }
    // b=2 (h=0): cands=(1, 2), slot 0 twin collapsed.
    if (out.cands[0 * 2 + 0] != 1 || out.cands[0 * 2 + 1] != 2) {
        std::fprintf(stderr, "FAIL[TEST 5]: b=2 Riichi twin collapse mismatch\n");
        return false;
    }
    // b=3 (h=1): slot 3 (dead-kabe 5m) replaced slot 1 (slot 0 preserved, Kokushi-alive 1m skipped).
    if (out.cands[1 * 2 + 0] != 0 || out.cands[1 * 2 + 1] != 3) {
        std::fprintf(
            stderr,
            "FAIL[TEST 5]: b=3 Kokushi-alive vs dead-kabe inject mismatch (%d,%d)\n",
            out.cands[1 * 2 + 0],
            out.cands[1 * 2 + 1]
        );
        return false;
    }
    // b=4 (h=2): slot 3 (dealer opp 1 safe) replaced slot 1.
    if (out.cands[2 * 2 + 0] != 0 || out.cands[2 * 2 + 1] != 3) {
        std::fprintf(
            stderr,
            "FAIL[TEST 5]: b=4 Tier-2 dealer priority inject mismatch (%d,%d)\n",
            out.cands[2 * 2 + 0],
            out.cands[2 * 2 + 1]
        );
        return false;
    }
    std::printf("[TEST 5] Haitei/all-CB/Riichi-twin/Kokushi-alive/Tier-2 dealer priority OK\n");
    return true;
}

bool test_6_nonfinite_logits_guard() {
    // Regression test for non-finite logits (NaN at slot 0, -inf at slot 3):
    //   b=0: lg = {NaN, 2.0F, 1.0F, -inf}, margin_thr = 0.0F -> slot 1 chosen, hard shortlist
    //        = {1, 2} with finite log_pis, deterministic across 1T vs 2T.
    //   b=1: CertTop with two winning actions {Ron NaN, Tsumo 1.5F} -> finite slot 1 chosen.
    constexpr int kB = 2;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    std::vector<float> lg(static_cast<std::size_t>(kB) * kRootGateMaxActions, 0.0F);
    std::vector<std::int8_t> db(
        static_cast<std::size_t>(kB) * kRootGateMaxActions * kRootGateDescStride,
        0
    );
    std::vector<std::int32_t> lc = {4, 2};
    std::vector<std::uint16_t> tok(static_cast<std::size_t>(kB) * kRootGateTokStride, 0U);

    // b=0: {NaN, 2.0F, 1.0F, -inf}
    set_desc(db, 0, 0, kKindDiscard, 1);
    set_desc(db, 0, 1, kKindDiscard, 2);
    set_desc(db, 0, 2, kKindDiscard, 3);
    set_desc(db, 0, 3, kKindDiscard, 4);
    lg[0 * 32 + 0] = qnan;
    lg[0 * 32 + 1] = 2.0F;
    lg[0 * 32 + 2] = 1.0F;
    lg[0 * 32 + 3] = ninf;

    // b=1: CertTop with slot 0 Ron = NaN, slot 1 Tsumo = 1.5F -> slot 1 must win.
    set_desc(db, 1, 0, kKindRon, -1);
    set_desc(db, 1, 1, kKindTsumo, -1);
    lg[1 * 32 + 0] = qnan;
    lg[1 * 32 + 1] = 1.5F;
    set_tok(tok, 1, kTokMatchRow, kTokMatchColCertTop, 1.0F);

    RootGateInputs in{};
    in.logits = lg.data();
    in.desc_bk = db.data();
    in.legal_counts = lc.data();
    in.tok_pub_128 = tok.data();
    in.B = kB;

    RootGateConfig cfg{};
    cfg.margin_thr = 0.0F;
    cfg.shortlist_m = 4;
    cfg.min_prior = 0.01F;
    cfg.agari_certified = true;

    OutputStore s1;
    OutputStore s2;
    s1.init(kB, cfg.shortlist_m);
    s2.init(kB, cfg.shortlist_m);
    RootGateOutputs o1 = s1.view();
    RootGateOutputs o2 = s2.view();
    gate_and_build_shortlists_batch(in, cfg, o1, 1);
    gate_and_build_shortlists_batch(in, cfg, o2, 2);

    const double lz = logaddexp_f64(2.0, 1.0);
    if (o1.chosen[0] != 1 || o1.chosen[1] != 1 || o1.n_hard != 1 || o1.hard_slots[0] != 0 ||
        o1.cand_cnt[0] != 2 || o1.cands[0] != 1 || o1.cands[1] != 2 ||
        !std::isfinite(o1.log_pis[0]) || !std::isfinite(o1.log_pis[1]) ||
        !near(o1.log_pis[0], 2.0 - lz, 1.0e-6) || !near(o1.log_pis[1], 1.0 - lz, 1.0e-6)) {
        std::fprintf(
            stderr,
            "FAIL[TEST 6]: NaN/ninf gate mismatch chosen=(%d,%d) n_hard=%d cnt=%d "
            "cands=(%d,%d) lps=(%.6f,%.6f)\n",
            o1.chosen[0],
            o1.chosen[1],
            o1.n_hard,
            o1.cand_cnt[0],
            o1.cands[0],
            o1.cands[1],
            o1.log_pis[0],
            o1.log_pis[1]
        );
        return false;
    }
    if (o1.n_hard != o2.n_hard || s1.chosen != s2.chosen || s1.cands != s2.cands ||
        s1.log_pis != s2.log_pis) {
        std::fprintf(stderr, "FAIL[TEST 6]: non-finite 1T vs 2T determinism mismatch\n");
        return false;
    }

    // Also exercise build_shortlist_row directly with raw NaN/-inf in rm.eff_logits.
    RowMeta rm{};
    rm.lc = 4;
    rm.eff_logits[0] = qnan;
    rm.eff_logits[1] = 2.0F;
    rm.eff_logits[2] = 1.0F;
    rm.eff_logits[3] = ninf;
    std::int32_t sl_slots[kRootGateMaxActions]{};
    double sl_lps[kRootGateMaxActions]{};
    double out_lz = 0.0;
    const int n_ch = build_shortlist_row(rm, 4, 0.01, 0.98, nullptr, out_lz, sl_slots, sl_lps);
    if (n_ch != 2 || sl_slots[0] != 1 || sl_slots[1] != 2 || !std::isfinite(out_lz) ||
        !std::isfinite(sl_lps[0]) || !std::isfinite(sl_lps[1]) ||
        !near(sl_lps[0], 2.0 - lz, 1.0e-6) || !near(sl_lps[1], 1.0 - lz, 1.0e-6)) {
        std::fprintf(stderr, "FAIL[TEST 6]: direct build_shortlist_row NaN/-inf guard failed\n");
        return false;
    }
    std::printf("[TEST 6] Non-finite (NaN/-inf) logits & CertTop & strict-weak-order guard OK\n");
    return true;
}

}  // namespace hydra3_tpu_tests::v8_root_gate_host
