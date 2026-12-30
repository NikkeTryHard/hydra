#include "tests/v8_root_gate_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_root_gate_host {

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

}  // namespace hydra3_tpu_tests::v8_root_gate_host
