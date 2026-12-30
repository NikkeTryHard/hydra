#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_h3grp2_mlp_standalone_parity(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
) {
    (void)tables_dir;
    (void)pool;
    (void)B;
    (void)ref_pub;
    (void)ref_priv;
    return [&]() -> int {
        // 27. Standalone hydra3::vgrp::H3Grp2Mlp: 91,772B ABI round-trip, AVX-512 forward,
        //     Layer-0 terminal, Oorasu cliff Jacobian, and per-seat active A4 u4 pricing
        {
            std::vector<float> flat(hydra3::vgrp::kPayloadFloats, 0.0F);
            for (std::size_t i = 0U; i < flat.size(); ++i) {
                const float x = static_cast<float>((static_cast<int>(i * 73U + 19U) % 201) - 100);
                flat[i] = x * 0.0005F;
            }
            hydra3::vgrp::H3Grp2Mlp mlp;
            mlp.set_flat_weights(flat.data(), flat.size());
            const auto raw_bytes = mlp.save_bytes();
            if (raw_bytes.size() != hydra3::vgrp::kTotalBytes || raw_bytes.size() != 91772U ||
                std::memcmp(raw_bytes.data(), hydra3::vgrp::kMagic, 8U) != 0) {
                std::fprintf(stderr, "FAIL: TEST 27 H3Grp2Mlp binary header/size mismatch!\n");
                return 1;
            }
            hydra3::vgrp::H3Grp2Mlp mlp2;
            mlp2.load_bytes(raw_bytes.data(), raw_bytes.size());
            if (!mlp2.is_loaded()) {
                std::fprintf(stderr, "FAIL: TEST 27 H3Grp2Mlp load_bytes failed!\n");
                return 1;
            }

            const i32 sc_mid[4] = {28000, 26000, 24000, 22000};
            const u8 iw[4] = {0U, 1U, 2U, 3U};
            const hydra3::vgrp::RuleParams rp{};
            const auto res_mid = mlp2.eval_post_kyoku(
                sc_mid,
                iw,
                0,
                2,
                false,
                0,
                0,
                hydra3::vgrp::kDefaultPayoffPl120,
                rp
            );
            if (res_mid.ended) {
                std::fprintf(stderr, "FAIL: TEST 27 East-3 unexpectedly marked ended!\n");
                return 1;
            }
            for (int p = 0; p < 4; ++p) {
                float rsum = 0.0F;
                float csum = 0.0F;
                for (int r = 0; r < 4; ++r) {
                    rsum += res_mid.probs[p][r];
                    csum += res_mid.probs[r][p];
                }
                if (std::fabs(rsum - 1.0F) > 1.0e-5F || std::fabs(csum - 1.0F) > 1.0e-5F) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 27 doubly-stochastic check failed (rsum=%.6f csum=%.6f)\n",
                        static_cast<double>(rsum),
                        static_cast<double>(csum)
                    );
                    return 1;
                }
            }

            // Oorasu South-4 cliff vs safe blowout Jacobian sensitivity
            const i32 sc_cliff[4] = {31000, 29000, 20500, 19500};
            const i32 sc_safe[4] = {65000, 15000, 10000, 10000};
            float v_cliff[4] = {};
            float dv_cliff[4] = {};
            float v_safe[4] = {};
            float dv_safe[4] = {};
            mlp2.eval_vgrp_u4_and_jacobian(
                7,
                0,
                0,
                sc_cliff,
                hydra3::vgrp::kDefaultPayoffPl120,
                v_cliff,
                dv_cliff,
                iw,
                3,
                rp
            );
            mlp2.eval_vgrp_u4_and_jacobian(
                7,
                0,
                0,
                sc_safe,
                hydra3::vgrp::kDefaultPayoffPl120,
                v_safe,
                dv_safe,
                iw,
                3,
                rp
            );
            for (int s = 0; s < 4; ++s) {
                if (!std::isfinite(v_cliff[s]) || !std::isfinite(dv_cliff[s]) ||
                    !std::isfinite(v_safe[s]) || !std::isfinite(dv_safe[s]) || dv_cliff[s] < 0.0F ||
                    dv_safe[s] < 0.0F) {
                    std::fprintf(stderr, "FAIL: TEST 27 non-finite/negative Jacobian!\n");
                    return 1;
                }
            }
            if (!(dv_cliff[0] > dv_safe[0] + 1.0e-6F)) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 27 Oorasu cliff seat-0 dv (%.6e) must exceed safe blowout (%.6e)\n",
                    static_cast<double>(dv_cliff[0]),
                    static_cast<double>(dv_safe[0])
                );
                return 1;
            }

            // Per-seat active A4 u4 payoff pricing (Arena vs Avoid-4th on identical scores)
            const i32 sc_eq[4] = {25000, 25000, 25000, 25000};
            const float u4_mix[4][4] = {
                {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
                {0.0F, 0.0F, 0.0F, -1.0F},
                {1.0F, 0.0F, 0.0F, 0.0F},
                {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
            };
            float v_mix[4] = {};
            float dv_mix[4] = {};
            mlp2.eval_vgrp_u4_per_seat_and_jacobian(
                0,
                0,
                0,
                sc_eq,
                u4_mix,
                v_mix,
                dv_mix,
                iw,
                0,
                rp
            );
            if (!(v_mix[1] < -0.05F && v_mix[2] > 0.05F &&
                  std::fabs(v_mix[0] - v_mix[1]) > 0.10F)) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 27 per-seat A4 u4 pricing failed (v=%.4f, %.4f, %.4f, %.4f)\n",
                    static_cast<double>(v_mix[0]),
                    static_cast<double>(v_mix[1]),
                    static_cast<double>(v_mix[2]),
                    static_cast<double>(v_mix[3])
                );
                return 1;
            }
            std::printf(
                "[TEST 27] Standalone H3Grp2Mlp OK (91,772B ABI, doubly-stochastic, Oorasu cliff "
                "dv=%.2e vs safe=%.2e, per-seat A4 u4 v=[%.3f,%.3f,%.3f,%.3f])\n",
                static_cast<double>(dv_cliff[0]),
                static_cast<double>(dv_safe[0]),
                static_cast<double>(v_mix[0]),
                static_cast<double>(v_mix[1]),
                static_cast<double>(v_mix[2]),
                static_cast<double>(v_mix[3])
            );
        }
        return 0;
    }() == 0;
}

bool test_vr3_imag_deal_anti_disjointness(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
) {
    (void)tables_dir;
    (void)pool;
    (void)B;
    (void)ref_pub;
    (void)ref_priv;
    return [&]() -> int {
        // 28. VR-3 ImagDeal-Anti M=8: bit-exact 0-overlap physical disjointness between paired
        //     (2j, 2j+1) starting hands + dora indicators (53 + 2 vs 53 + 2), valid 136-tile multiset,
        //     and per_seat_queues=1 preservation
        {
            constexpr int B_ANTI = 64;
            MahCuTpuPool
                anti_pool(tables_dir, B_ANTI, 1, 4, 20261222ULL, 0, 16, true, 1, true, false);
            anti_pool.set_imag_deal_anti(true);
            if (!anti_pool.imag_deal_anti()) {
                std::fprintf(stderr, "FAIL: TEST 28 set_imag_deal_anti getter mismatch!\n");
                return 1;
            }
            anti_pool.reset_cohort(0, false, true);
            anti_pool.clear_imag_deals();
            std::vector<i32> acts_anti(B_ANTI, 0);
            const auto& bfa_i = anti_pool.buffers(0);
            for (int step = 0; step < 220 && anti_pool.imag_deal_snap_count() < 16; ++step) {
                for (int g = 0; g < B_ANTI; ++g) {
                    const int lc = bfa_i.legal_counts.ptr[g];
                    acts_anti[g] = (lc > 0) ? bfa_i.cand_action_id_bk.ptr[g * 32 + (step % lc)] : 0;
                }
                anti_pool.step_and_encode(0, acts_anti.data(), false, true, true, false, false);
                anti_pool.capture_imag_deals(0, step);
            }
            const auto& ib =
                anti_pool.materialize_captured_imag_deals(8, 0xA171C0DEULL, true, true);
            if (ib.n_kyoku < 8 || ib.n_imag != ib.n_kyoku * 9) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 28 captured kyoku=%d n_imag=%d invalid!\n",
                    ib.n_kyoku,
                    ib.n_imag
                );
                return 1;
            }

            auto check_anti_pair = [&](const State& sa, const State& sb) -> bool {
                // 1) Exact 136-tile multiset conservation on both deals
                for (const State* sp : {&sa, &sb}) {
                    int c37[kTileTypesWithRed] = {};
                    int c34[kTileTypes] = {};
                    int tot = 0;
                    for (int p = 0; p < kPlayers; ++p) {
                        int ph = 0;
                        for (int t = 0; t < kTileTypesWithRed; ++t) {
                            const int c = static_cast<int>(sp->players.hand_with_red[p][t]);
                            if (c < 0) {
                                return false;
                            }
                            c37[t] += c;
                            c34[to_tile_type(t)] += c;
                            ph += c;
                        }
                        if (ph != ((p == static_cast<int>(sp->round.dealer)) ? 14 : 13)) {
                            return false;
                        }
                        tot += ph;
                    }
                    const int hi_ix = (sp->round.per_seat_queues != 0U) ? kFirstDrawIndex
                                                                        : sp->round.next_deck_ix;
                    for (int ix = 0; ix <= hi_ix; ++ix) {
                        const int t = static_cast<int>(sp->round.deck[ix]);
                        if (sp->round.per_seat_queues != 0U &&
                            t == static_cast<int>(kDrawnDeckSentinel)) {
                            continue;
                        }
                        if (t < 0 || t >= kTileTypesWithRed) {
                            return false;
                        }
                        ++c37[t];
                        ++c34[to_tile_type(t)];
                        ++tot;
                    }
                    if (tot != kPhysicalTiles || c37[34] != 1 || c37[35] != 1 || c37[36] != 1 ||
                        c37[4] != 3 || c37[13] != 3 || c37[22] != 3) {
                        return false;
                    }
                    for (int f = 0; f < kTileTypes; ++f) {
                        if (c34[f] != 4) {
                            return false;
                        }
                    }
                }
                // 2) Bit-exact 0-overlap physical disjointness:
                //    sb's {ura(8), dora(9)} U hands+dealer_draw([83..135]) MUST equal
                //    sa's deck[{76, 77} U [15..67]], which is strictly disjoint from sa's
                //    {8, 9} U [83..135] (53 + 2 vs 53 + 2 = 110 <= 136)!
                if (sb.round.dora_indicators[0] != sa.round.deck[77] ||
                    sb.round.ura_dora_indicators[0] != sa.round.deck[76] ||
                    sa.round.dora_indicators[0] != sb.round.deck[77] ||
                    sa.round.ura_dora_indicators[0] != sb.round.deck[76]) {
                    return false;
                }
                int hands_b[kTileTypesWithRed] = {};
                int slice_a[kTileTypesWithRed] = {};
                int hands_a[kTileTypesWithRed] = {};
                int slice_b[kTileTypesWithRed] = {};
                for (int p = 0; p < kPlayers; ++p) {
                    for (int t = 0; t < kTileTypesWithRed; ++t) {
                        hands_a[t] += static_cast<int>(sa.players.hand_with_red[p][t]);
                        hands_b[t] += static_cast<int>(sb.players.hand_with_red[p][t]);
                    }
                }
                for (int ix = 15; ix <= 67; ++ix) {
                    ++slice_a[static_cast<int>(sa.round.deck[ix])];
                    ++slice_b[static_cast<int>(sb.round.deck[ix])];
                }
                if (std::memcmp(hands_b, slice_a, sizeof(hands_b)) != 0 ||
                    std::memcmp(hands_a, slice_b, sizeof(hands_a)) != 0) {
                    return false;
                }
                // Combined 55+55 opening multiset must never exceed 136-tile physical capacity
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    int ca = hands_a[t] + ((sa.round.dora_indicators[0] == t) ? 1 : 0) +
                        ((sa.round.ura_dora_indicators[0] == t) ? 1 : 0);
                    int cb = hands_b[t] + ((sb.round.dora_indicators[0] == t) ? 1 : 0) +
                        ((sb.round.ura_dora_indicators[0] == t) ? 1 : 0);
                    const int cap = (t >= 34) ? 1 : ((t == 4 || t == 13 || t == 22) ? 3 : 4);
                    if (ca + cb > cap) {
                        return false;
                    }
                }
                return true;
            };

            int pairs_checked = 0;
            for (int k = 0; k < ib.n_kyoku; ++k) {
                const int base = k * 9;
                for (int j = 0; j < 4; ++j) {
                    const State& sa = ib.states[static_cast<std::size_t>(base + 1 + 2 * j)];
                    const State& sb = ib.states[static_cast<std::size_t>(base + 1 + 2 * j + 1)];
                    if (!check_anti_pair(sa, sb)) {
                        std::fprintf(
                            stderr,
                            "FAIL: TEST 28 antithetic pair check failed (k=%d, j=%d)!\n",
                            k,
                            j
                        );
                        return 1;
                    }
                    ++pairs_checked;
                }
            }

            // Also verify per_seat_queues=1 preservation under 68-swap antithetic reshuffle
            State ps_real = ib.states[0];
            ps_real.round.per_seat_queues = 1U;
            State ps_a{};
            State ps_b{};
            vr2_detail::reshuffle_opening_deal_state(
                anti_pool.tables(),
                anti_pool.rules(),
                ps_real,
                0x51525354ULL,
                7ULL,
                0,
                1U,
                ps_a,
                true
            );
            vr2_detail::reshuffle_opening_deal_state(
                anti_pool.tables(),
                anti_pool.rules(),
                ps_real,
                0x51525354ULL,
                7ULL,
                0,
                2U,
                ps_b,
                true
            );
            const int ps_d = static_cast<int>(ps_real.round.dealer) & 3;
            if (ps_a.round.per_seat_queues != 1U || ps_b.round.per_seat_queues != 1U ||
                ps_a.round.deck[kFirstDrawIndex] != static_cast<i8>(kDrawnDeckSentinel) ||
                ps_b.round.deck[kFirstDrawIndex] != static_cast<i8>(kDrawnDeckSentinel) ||
                ps_a.round.seat_draw_cnt[ps_d] != 1U || ps_b.round.seat_draw_cnt[ps_d] != 1U ||
                !check_anti_pair(ps_a, ps_b)) {
                std::fprintf(stderr, "FAIL: TEST 28 per_seat_queues=1 antithetic check failed!\n");
                return 1;
            }
            std::printf(
                "[TEST 28] VR-3 ImagDeal-Anti M=8 OK (kyokus=%d pairs=%d bit-exact 0-overlap "
                "53+2 vs 53+2 disjointness + per_seat_queues=1 preserved!)\n",
                ib.n_kyoku,
                pairs_checked
            );
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
