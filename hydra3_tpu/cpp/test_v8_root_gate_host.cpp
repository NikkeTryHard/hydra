// Standalone CPU verification suite for Wave-148H C++23 v8_root_gate_batch.hpp:
//   1. Negative bounds & null-pointer guards.
//   2. AgariOrder.CERTIFIED (CertTop priority, CertBottom Tsumo/Ron suppression, Riichi/Haitei
//      Ron bypass, all-CB non-suppression fallback).
//   3. Exact same-tile (DISCARD, TSUMOGIRI) and (RIICHI_TEDASHI, RIICHI_TSUMOGIRI) twin collapse
//      via logaddexp + tie-breaking.
//   4. collapse_red5_dominated (separate dama vs Riichi groups, Oorasu sub-30k bypass).
//   5. Threat detection + hard_gate_threat_only + hard_gate_exclude_calm_hero_rc +
//      hard_gate_b2_danger_thr (including NaN/+Inf/-Inf sanitization) + threat_margin_thr.
//   6. Zero-risk Kokushi guard (4th-copy dead-kabe vs orphan guard: opp_mc > 0.125 or >=2
//      seen-4 orphans) + defensive stratification (Pass-1 pure-fold dedup + Pass-2 backfill).
//   7. Safe-shortlist injection: Tier-1 universal 0%-risk, Tier-2 priority fallback, Tier-3
//      b2_danger argmin (+1e-4 threshold, never replaces slot 0, appends vs replaces m-1).
//   8. prior_kl_floor + oorasu_4th_kl_guard (S4/West 4th-place non-sub30k skip) +
//      sl_faces dedup + cand_tile_mask top-2 + sl_has_non_discard + hero_seats fallback.
//   9. 1T == 4T bit-exact determinism across B=256 randomized mixed-feature cohort.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "v8_root_gate_batch.hpp"

using namespace hydra3::tpu::v8;
using namespace hydra3::tpu::v8::root_gate_detail;

namespace {

std::uint16_t f32_to_bf16(float v) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(v);
    return static_cast<std::uint16_t>(u >> 16U);
}

void set_tok(std::vector<std::uint16_t>& tok, int b, int row, int col, float val) noexcept {
    tok[static_cast<std::size_t>(b) * kRootGateTokStride +
        static_cast<std::size_t>(row) * kRootGateTokCols + static_cast<std::size_t>(col)] =
        f32_to_bf16(val);
}

void set_desc(
    std::vector<std::int8_t>& desc,
    int b,
    int slot,
    int kind,
    int face,
    int red = 0,
    int from_draw = 0
) noexcept {
    std::int8_t* p = desc.data() +
        static_cast<std::size_t>(b) * kRootGateMaxActions * kRootGateDescStride +
        static_cast<std::size_t>(slot) * kRootGateDescStride;
    p[kDescColKind] = static_cast<std::int8_t>(kind);
    p[kDescColPrimaryFace] = static_cast<std::int8_t>(face);
    p[kDescColPrimaryRed] = static_cast<std::int8_t>(red);
    p[kDescColFromDraw] = static_cast<std::int8_t>(from_draw);
}

struct OutputStore {
    int B = 0;
    int m = 4;
    std::vector<std::int32_t> chosen;
    std::vector<std::int32_t> hard_slots;
    std::vector<std::int32_t> cands;
    std::vector<std::int32_t> cand_cnt;
    std::vector<double> log_pis;
    std::vector<std::uint8_t> genbutsu_hard;
    std::vector<float> cand_tile_mask;
    std::vector<std::int32_t> sl_faces;
    std::vector<std::uint8_t> sl_has_non_discard;
    std::vector<std::uint8_t> is_s4w_hard;
    std::vector<std::int32_t> hero_seats;

    void init(int b_sz, int shortlist_m) {
        B = b_sz;
        m = shortlist_m;
        const auto bu = static_cast<std::size_t>(std::max(1, b_sz));
        const auto mu = static_cast<std::size_t>(shortlist_m);
        chosen.assign(bu, -1);
        hard_slots.assign(bu, -1);
        cands.assign(bu * mu, -9);
        cand_cnt.assign(bu, -1);
        log_pis.assign(bu * mu, -999.0);
        genbutsu_hard.assign(bu * 3U * 34U, 0xAAU);
        cand_tile_mask.assign(bu * 34U, -1.0F);
        sl_faces.assign(bu * mu, -9);
        sl_has_non_discard.assign(bu, 0xAAU);
        is_s4w_hard.assign(bu, 0xAAU);
        hero_seats.assign(bu, -9);
    }

    RootGateOutputs view() noexcept {
        RootGateOutputs o{};
        o.chosen = chosen.data();
        o.hard_slots = hard_slots.data();
        o.cands = cands.data();
        o.cand_cnt = cand_cnt.data();
        o.log_pis = log_pis.data();
        o.genbutsu_hard = genbutsu_hard.data();
        o.cand_tile_mask = cand_tile_mask.data();
        o.sl_faces = sl_faces.data();
        o.sl_has_non_discard = sl_has_non_discard.data();
        o.is_s4w_hard = is_s4w_hard.data();
        o.hero_seats = hero_seats.data();
        return o;
    }
};

template <typename Ex, typename Fn>
bool expect_throws(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const Ex&) {
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s threw wrong exception: %s\n", label, e.what());
        return false;
    }
    std::fprintf(stderr, "FAIL: %s did not throw\n", label);
    return false;
}

bool near(double a, double b, double eps = 1.0e-6) noexcept {
    return std::abs(a - b) <= eps;
}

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

bool test_3_threat_gate_zero_risk_stratify_and_inject() {
    // 5 roots testing threat gating, calm hero_rc exclusion, b2_danger threshold, Kokushi
    // 4th-copy zero-risk, defensive stratification (pure-fold dedup + backfill), and all 3
    // safe-shortlist injection tiers + Oorasu 4th-place KL guard!
    constexpr int kB = 5;
    std::vector<float> lg(static_cast<std::size_t>(kB) * kRootGateMaxActions, 0.0F);
    std::vector<std::int8_t> db(
        static_cast<std::size_t>(kB) * kRootGateMaxActions * kRootGateDescStride,
        0
    );
    std::vector<std::int32_t> lc = {3, 3, 5, 3, 3};
    std::vector<std::uint16_t> tok(static_cast<std::size_t>(kB) * kRootGateTokStride, 0U);
    std::vector<float> b2d(static_cast<std::size_t>(kB) * 3U * 34U, 0.0F);

    // b=0: Calm Hero Riichi discard (no opp threat, no S4W, b2_danger max = 0.05 < 0.25) ->
    // excluded when hard_gate_threat_only=true && hard_gate_exclude_calm_hero_rc=true.
    set_desc(db, 0, 0, kKindRiichiDiscard, 1);
    set_desc(db, 0, 1, kKindDiscard, 2);
    set_desc(db, 0, 2, kKindDiscard, 3);
    lg[0 * 32 + 0] = 2.0F;
    lg[0 * 32 + 1] = 1.9F;
    lg[0 * 32 + 2] = 0.5F;
    b2d[0 * 102 + 1] = 0.05F;
    b2d[0 * 102 + 2] = std::numeric_limits<float>::quiet_NaN();  // NaN -> 0.0F

    // b=1: Calm non-threat turn EXCEPT b2_danger >= 0.25 -> admitted by b2_danger_thr!
    // Also set S4W=0, hero init_wind=2 (col 10 = 1.0), mixed discard+Pon -> sl_has_non_discard=1.
    set_desc(db, 1, 0, kKindDiscard, 5);
    set_desc(db, 1, 1, kKindPon, 5);
    set_desc(db, 1, 2, kKindDiscard, 6);
    lg[1 * 32 + 0] = 2.0F;
    lg[1 * 32 + 1] = 1.8F;
    lg[1 * 32 + 2] = -5.0F;
    b2d[1 * 102 + 5] = 0.30F;
    set_tok(tok, 1, kTokHeroSeatRow, kTokSeatColInitWind0 + 2, 1.0F);

    // b=2: Opp 0 in Riichi. Defensive stratification + Tier-1 safe injection via Kokushi-guarded
    // 4th-copy honor (face 27 seen4=1, opp_mc=0.25 > 0.125 so Kokushi dead => 0%-risk!).
    // Slots: 0=face 27 (pure fold: 0%-risk & !min_d_sh, lg=3.0),
    //        1=face 28 (pure fold: genb & !min_d_sh, lg=2.9 -> DEFERRED by stratify!),
    //        2=face 29 (pure fold: genb & !min_d_sh, lg=2.8 -> DEFERRED by stratify!),
    //        3=face 3 (push: !0%-risk, min_d_sh=1, lg=2.7 -> KEPT in Pass 1!),
    //        4=face 4 (push, lg=2.6 -> KEPT in Pass 1!).
    set_desc(db, 2, 0, kKindDiscard, 27);
    set_desc(db, 2, 1, kKindDiscard, 28);
    set_desc(db, 2, 2, kKindDiscard, 29);
    set_desc(db, 2, 3, kKindDiscard, 3);
    set_desc(db, 2, 4, kKindDiscard, 4);
    lg[2 * 32 + 0] = 3.0F;
    lg[2 * 32 + 1] = 2.9F;
    lg[2 * 32 + 2] = 2.8F;
    lg[2 * 32 + 3] = 2.7F;
    lg[2 * 32 + 4] = 2.6F;
    set_tok(tok, 2, kTokOppSeatRow0 + 0, kTokSeatColRiichi, 1.0F);
    set_tok(tok, 2, kTokOppSeatRow0 + 0, kTokSeatColMeldCount, 0.25F);
    set_tok(tok, 2, 27, kTokTileColSeen4, 1.0F);  // 4th copy orphan, Kokushi dead via opp_mc=0.25
    set_tok(tok, 2, 28, kGenbColA[0], 1.0F);
    set_tok(tok, 2, 29, kGenbColB[0], 1.0F);
    set_tok(tok, 2, 3, kTokTileColIsMinDSh, 1.0F);
    set_tok(tok, 2, 4, kTokTileColIsMinDSh, 1.0F);

    // b=3: Opp 1 in Riichi; 0 zero-risk tiles -> Tier-3 b2_danger injection!
    // Slot 0 (face 10, lg=3.0, b2d=0.40) and Slot 1 (face 11, lg=2.5, b2d=0.35) are top-2;
    // Slot 2 (face 12, lg=-5.0 < min_prior, b2d=0.02) MUST be injected replacing/appending!
    set_desc(db, 3, 0, kKindDiscard, 10);
    set_desc(db, 3, 1, kKindDiscard, 11);
    set_desc(db, 3, 2, kKindDiscard, 12);
    lg[3 * 32 + 0] = 3.0F;
    lg[3 * 32 + 1] = 2.5F;
    lg[3 * 32 + 2] = -5.0F;
    set_tok(tok, 3, kTokOppSeatRow0 + 1, kTokSeatColRiichi, 1.0F);
    b2d[3 * 102 + 1 * 34 + 10] = 0.40F;
    b2d[3 * 102 + 1 * 34 + 11] = 0.35F;
    b2d[3 * 102 + 1 * 34 + 12] = 0.02F;

    // b=4: South-4 4th-place non-sub30k must-push turn with prior_kl_floor=-2.0 and
    // oorasu_4th_kl_guard=true: raw log_pi diff (-3.5) MUST NOT be floored to -2.0!
    set_desc(db, 4, 0, kKindDiscard, 15);
    set_desc(db, 4, 1, kKindDiscard, 16);
    set_desc(db, 4, 2, kKindDiscard, 17);
    lg[4 * 32 + 0] = 3.5F;
    lg[4 * 32 + 1] = 2.5F;  // margin = 1.0 < 2.0, cum_top2 = 0.978 < 0.98
    lg[4 * 32 + 2] = 0.0F;  // pi = 0.0216 > 0.01 -> shortlisted, rel = -3.5!
    set_tok(tok, 4, kTokMatchRow, kTokMatchColIsOorasu, 1.0F);
    set_tok(tok, 4, kTokHeroSeatRow, kTokSeatColRank4th, 1.0F);
    set_tok(tok, 4, kTokHeroSeatRow, kTokSeatColIsDealer + 3, 1.0F);  // seat_wind fallback = 3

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
    cfg.hard_gate_threat_only = true;
    cfg.hard_gate_exclude_calm_hero_rc = true;
    cfg.hard_gate_b2_danger_thr = 0.25F;
    cfg.shortlist_m = 3;
    cfg.min_prior = 0.01F;
    cfg.inject_safe_shortlist = true;
    cfg.stratify_defensive = true;
    cfg.prior_kl_floor = -2.0;
    cfg.oorasu_4th_kl_guard = true;

    OutputStore st;
    st.init(kB, cfg.shortlist_m);
    RootGateOutputs out = st.view();
    gate_and_build_shortlists_batch(in, cfg, out, 1);

    // Expect b=0 excluded; hard_slots = (1, 2, 3, 4), n_injected == 1 (only b=3).
    if (out.n_hard != 4 || out.hard_slots[0] != 1 || out.hard_slots[1] != 2 ||
        out.hard_slots[2] != 3 || out.hard_slots[3] != 4 || out.n_injected != 1) {
        std::fprintf(
            stderr,
            "FAIL[TEST 3]: n_hard=%d n_inj=%d slots=(%d,%d,%d,%d)\n",
            out.n_hard,
            out.n_injected,
            out.hard_slots[0],
            out.hard_slots[1],
            out.hard_slots[2],
            out.hard_slots[3]
        );
        return false;
    }
    // Check b=1 (h=0): hero_seat=2, sl_has_non_discard=1, top-2 cand_tile_mask has ONLY face 5.
    if (out.hero_seats[0] != 2 || out.sl_has_non_discard[0] != 1U || out.is_s4w_hard[0] != 0U ||
        out.cand_tile_mask[0 * 34 + 5] != 1.0F || out.cand_tile_mask[0 * 34 + 6] != 0.0F) {
        std::fprintf(stderr, "FAIL[TEST 3]: b=1 metadata mismatch\n");
        return false;
    }
    // Check b=2 (h=1): stratify kept slot 0 (pure fold), skipped slots 1 & 2, kept push slots 3 & 4!
    if (out.cand_cnt[1] != 3 || out.cands[1 * 3 + 0] != 0 || out.cands[1 * 3 + 1] != 3 ||
        out.cands[1 * 3 + 2] != 4) {
        std::fprintf(
            stderr,
            "FAIL[TEST 3]: b=2 stratify mismatch cnt=%d cands=(%d,%d,%d)\n",
            out.cand_cnt[1],
            out.cands[1 * 3 + 0],
            out.cands[1 * 3 + 1],
            out.cands[1 * 3 + 2]
        );
        return false;
    }
    // Check b=3 (h=2): Tier-3 injected slot 2 (lowest b2_danger=0.02) and prior_kl_floor=-2.0 clamped
    // its relative log_pi to exactly -2.0!
    if (out.cand_cnt[2] != 3 || out.cands[2 * 3 + 0] != 0 || out.cands[2 * 3 + 1] != 1 ||
        out.cands[2 * 3 + 2] != 2 || !near(out.log_pis[2 * 3 + 2], -2.0, 1.0e-9)) {
        std::fprintf(
            stderr,
            "FAIL[TEST 3]: b=3 Tier-3 inject or KL floor mismatch cands=(%d,%d,%d) lp2=%.6f\n",
            out.cands[2 * 3 + 0],
            out.cands[2 * 3 + 1],
            out.cands[2 * 3 + 2],
            out.log_pis[2 * 3 + 2]
        );
        return false;
    }
    // Check b=4 (h=3): is_s4w=1, hero_seat=3 (seat_wind fallback), and oorasu_4th_kl_guard
    // preserved raw rel=-3.5 (NOT floored to -2.0)!
    if (out.is_s4w_hard[3] != 1U || out.hero_seats[3] != 3 || out.cand_cnt[3] != 3 ||
        !near(out.log_pis[3 * 3 + 2], -3.5, 1.0e-6)) {
        std::fprintf(
            stderr,
            "FAIL[TEST 3]: b=4 Oorasu 4th KL guard mismatch s4w=%u seat=%d lp2=%.6f\n",
            static_cast<unsigned>(out.is_s4w_hard[3]),
            out.hero_seats[3],
            out.log_pis[3 * 3 + 2]
        );
        return false;
    }

    // Re-check b=0 with hard_gate_exclude_calm_hero_rc=false -> b=0 MUST be admitted!
    RootGateConfig cfg_incl = cfg;
    cfg_incl.hard_gate_exclude_calm_hero_rc = false;
    OutputStore st2;
    st2.init(kB, cfg_incl.shortlist_m);
    RootGateOutputs out2 = st2.view();
    gate_and_build_shortlists_batch(in, cfg_incl, out2, 1);
    if (out2.n_hard != 5 || out2.hard_slots[0] != 0) {
        std::fprintf(
            stderr,
            "FAIL[TEST 3]: calm hero_rc inclusion check failed (n_hard=%d)\n",
            out2.n_hard
        );
        return false;
    }

    std::printf(
        "[TEST 3] Threat/calm/b2 gating + Kokushi zero-risk + stratify + Tier-3 inject + "
        "Oorasu 4th KL guard OK\n"
    );
    return true;
}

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

}  // namespace

int main() try {
    if (!test_1_negative_guards() || !test_2_agari_and_twin_and_red5() ||
        !test_3_threat_gate_zero_risk_stratify_and_inject() || !test_4_determinism_1t_vs_4t() ||
        !test_5_extra_edge_cases() || !test_6_nonfinite_logits_guard()) {
        return 1;
    }
    std::printf("ALL V8 ROOT GATE HOST TESTS PASSED\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FATAL EXCEPTION: %s\n", e.what());
    return 1;
}
