#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_stage2b_zero_abi_slots_parity(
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
        // 24. Stage 2B+ (wire_version=6, zero-ABI free slots): 100% bit-exact 39x128 CPU vs TPU host
        //     parity across seeded claim nodes, tenpai discard nodes, and South-4 Ryukyoku nodes.
        {
            auto set_hand24 = [](State& s, int p, const std::vector<int>& tiles37) {
                std::memset(s.players.hand[p], 0, sizeof(s.players.hand[p]));
                std::memset(s.players.hand_with_red[p], 0, sizeof(s.players.hand_with_red[p]));
                for (int t : tiles37) {
                    ++s.players.hand_with_red[p][t];
                    ++s.players.hand[p][to_tile_type(t)];
                }
            };
            auto check_parity24 = [&](const State& s,
                                      bool pub_view,
                                      std::vector<u16>& out_tpu,
                                      const char* tag) -> bool {
                std::vector<u16> out_ref(static_cast<std::size_t>(kTokenFloatsV72), 0U);
                out_tpu.assign(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
                encode_actor_tokens_v72(
                    pool.tables(),
                    s,
                    pool.rules(),
                    pool.meta(),
                    pub_view,
                    out_ref.data()
                );
                encode_actor_tokens_v72_fast(
                    pool.tables(),
                    s,
                    pool.rules(),
                    pool.meta(),
                    pub_view,
                    out_tpu.data()
                );
                int mismatches = 0;
                for (int i = 0; i < kTpuTokenFloatsV72; ++i) {
                    if (out_ref[static_cast<std::size_t>(i)] !=
                        out_tpu[static_cast<std::size_t>(i)]) {
                        if (mismatches < 4) {
                            std::fprintf(
                                stderr,
                                "FAIL: TEST 24 (%s) mismatch r=%d c=%d ref=0x%04x tpu=0x%04x\n",
                                tag,
                                i / kTpuTokenWidthV72,
                                i % kTpuTokenWidthV72,
                                static_cast<unsigned int>(out_ref[static_cast<std::size_t>(i)]),
                                static_cast<unsigned int>(out_tpu[static_cast<std::size_t>(i)])
                            );
                        }
                        ++mismatches;
                    }
                }
                if (mismatches > 0) {
                    return false;
                }
                if (pub_view) {
                    for (int r = 0; r < kTpuTokenCountV72; ++r) {
                        for (int c = 112; c < kTpuTokenWidthV72; ++c) {
                            if (out_tpu[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)] !=
                                0U) {
                                std::fprintf(
                                    stderr,
                                    "FAIL: TEST 24 (%s) public_view non-zero r=%d c=%d\n",
                                    tag,
                                    r,
                                    c
                                );
                                return false;
                            }
                        }
                    }
                }
                return true;
            };
            auto at24 = [](const std::vector<u16>& tok, int r, int c) -> float {
                return v72_detail::bf16_bits_to_float(
                    tok[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)]
                );
            };

            // 24a. Seeded rollout parity across 48 games hitting real Pon/Chi claims, tenpai, South-4.
            std::mt19937 rng24(20261218U);
            int claim_nodes_seen = 0;
            int tenpai_nodes_seen = 0;
            int ryuk_s4_nodes_seen = 0;
            const EngineConfig ecfg24{};
            for (int g = 0; g < 48; ++g) {
                u8 deck_order[kPhysicalTiles];
                for (int i = 0; i < kPhysicalTiles; ++i) {
                    deck_order[i] = static_cast<u8>(i);
                }
                std::shuffle(deck_order, deck_order + kPhysicalTiles, rng24);
                PreparedRound prep{};
                prepare_round_assets(pool.tables(), pool.rules(), deck_order, prep);
                State st{};
                reset_with_dealer(pool.tables(), st, g & 3, prep, ecfg24);
                st.round.round = static_cast<i8>((g % 3 == 0) ? 7 : (g % 8));
                st.round.round_limit = 7;
                st.round.honba = g % 3;
                st.round.kyotaku = static_cast<i8>(g % 2);
                for (int p = 0; p < kPlayers; ++p) {
                    st.round.score[p] = 220 + ((g * 29 + p * 53) % 160);
                }
                const int max_steps = 40 + (g % 45);
                for (int s = 0; s < max_steps && !st.terminated && !st.round.terminated_round;
                     ++s) {
                    const bool is_claim = (st.legal_action_mask[kActionPon] != 0U) ||
                        (st.legal_action_mask[kActionPonRed] != 0U) ||
                        (st.legal_action_mask[kActionChiL] != 0U) ||
                        (st.legal_action_mask[kActionChiLRed] != 0U) ||
                        (st.legal_action_mask[kActionChiM] != 0U) ||
                        (st.legal_action_mask[kActionChiMRed] != 0U) ||
                        (st.legal_action_mask[kActionChiR] != 0U) ||
                        (st.legal_action_mask[kActionChiRRed] != 0U);
                    const bool sample_step = is_claim || (s == max_steps - 1) || ((s % 13) == 0);
                    if (sample_step) {
                        std::vector<u16> tok;
                        if (!check_parity24(st, false, tok, "24a-rollout")) {
                            return 1;
                        }
                        if (is_claim) {
                            ++claim_nodes_seen;
                            std::vector<u16> tok_pub;
                            if (!check_parity24(st, true, tok_pub, "24a-claim-pub")) {
                                return 1;
                            }
                        }
                        if (st.round.round >= 7) {
                            ++ryuk_s4_nodes_seen;
                        }
                        for (int f = 0; f < kTileTypes; ++f) {
                            if (at24(tok, f, 121) > 0.0F) {
                                ++tenpai_nodes_seen;
                                break;
                            }
                        }
                    }
                    std::vector<int> leg;
                    for (int a = 0; a < kMaxActions; ++a) {
                        if (st.legal_action_mask[a] != 0U) {
                            leg.push_back(a);
                        }
                    }
                    if (leg.empty()) {
                        break;
                    }
                    int chosen = leg[rng24() % leg.size()];
                    if (is_claim && (g & 1) == 0 && st.legal_action_mask[kActionPass] != 0U) {
                        chosen = kActionPass;
                    }
                    step(pool.tables(), st, chosen, prep, ecfg24);
                }
            }
            if (claim_nodes_seen == 0 || ryuk_s4_nodes_seen == 0) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 24a insufficient node coverage (claims=%d tenpai=%d s4=%d)\n",
                    claim_nodes_seen,
                    tenpai_nodes_seen,
                    ryuk_s4_nodes_seen
                );
                return 1;
            }

            // 24b. Explicit deterministic claim + tenpai + South-4 Ryukyoku sanity & bit-exact parity.
            {
                State sc{};
                reset_state(sc);
                sc.current_player = 0;
                sc.round.dealer = 3;
                sc.round.round = 7;
                sc.round.round_limit = 7;
                sc.round.last_player = 3;
                sc.round.target = 1;  // 2m
                sc.round.dora_indicators[0] = 27;
                sc.round.score[0] = 360;  // Safe 1st -> noten_locks_1st_ends == 1.0!
                sc.round.score[1] = 310;
                sc.round.score[2] = 200;
                sc.round.score[3] = 130;  // Dealer in South-4 -> opp2 renchan risk == 1.0!
                set_hand24(sc, 0, {2, 3, 4, 10, 11, 12, 13, 14, 20, 21, 23, 24, 24});
                sc.players.river[3][0] = river_pack_discard(1, false, false);
                sc.players.discard_counts[3] = 1;
                sc.legal_action_mask[kActionChiL] = 1;
                sc.legal_action_mask[kActionPass] = 1;
                std::vector<u16> tok;
                std::vector<u16> tok_pub;
                if (!check_parity24(sc, false, tok, "24b-chi-ryuk") ||
                    !check_parity24(sc, true, tok_pub, "24b-chi-ryuk-pub")) {
                    return 1;
                }
                if (at24(tok, 38, 125) != 1.0F || at24(tok, 37, 114) != 1.0F ||
                    std::fabs(at24(tok, 34, 121) - 0.6F) > 1e-2F || at24(tok, 4, 124) != 0.0F) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 24b deterministic Stage 2B+ values mismatch!\n"
                    );
                    return 1;
                }
            }

            std::printf(
                "[TEST 24] Stage 2B+ Zero-ABI 39x128 Parity OK (claims=%d tenpai=%d s4=%d, "
                "0 mismatches, public_view 112..127 strictly zero)!\n",
                claim_nodes_seen,
                tenpai_nodes_seen,
                ryuk_s4_nodes_seen
            );
        }
        return 0;
    }() == 0;
}

bool test_encode_belief_false_skip_parity(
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
        // 33. ADR-V8-SEPARATE-PERF-KERNELS Phase-2A: encode_belief=false skips b1/b2 target scanning
        // while keeping tok_pub, tok_ext, cand_feat, priv_extra, events, event_lens, cand_desc,
        // legal_counts, rewards, dones, and AIVAT 0-byte bit-exact across wire_version 6 and 7.
        {
            constexpr int B33 = 64;
            constexpr int kSteps33 = 40;
            int total_mm33 = 0;
            int total_b_nonzero33 = 0;
            int total_a_b1_nonzero33 = 0;
            const std::vector<u8> zero_b1_all(static_cast<std::size_t>(B33) * 4U * 37U, 0U);
            const std::vector<u64> zero_b2_all(static_cast<std::size_t>(B33) * 3U, 0ULL);

            for (const int wv : {kWireVersionV72, kWireVersionV73}) {
                const u64 seed33 = 20261226ULL + static_cast<u64>(wv) * 97ULL;
                const bool fact_a33 = (wv >= kWireVersionV73);
                MahCuTpuPool
                    pool_a(tables_dir, B33, 1, 4, seed33, 0, 16, fact_a33, 1, true, true, wv);
                MahCuTpuPool
                    pool_b(tables_dir, B33, 1, 4, seed33, 0, 16, fact_a33, 1, true, true, wv);
                pool_a.reset_cohort(0, true, false, true);
                pool_b.reset_cohort(0, true, false, false);
                pool_b.init_raw_k_staging(4, 1);

                std::mt19937_64 rng33(0xB1B20000ULL ^ static_cast<u64>(wv));
                std::vector<i32> acts33(static_cast<std::size_t>(B33), 0);
                const std::size_t bu33 = static_cast<std::size_t>(B33);
                const std::size_t evu33 = static_cast<std::size_t>(pool_a.max_events());
                const std::size_t aivat_bytes33 =
                    bu33 * 4U * static_cast<std::size_t>(kAivatChannels) * sizeof(float);

                auto check_parity = [&](int stp) {
                    const auto& ba = pool_a.buffers(0);
                    const auto& bb = pool_b.buffers(0);
                    if (std::memcmp(
                            ba.tok_pub.ptr,
                            bb.tok_pub.ptr,
                            bu33 * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                        ) != 0) {
                        ++total_mm33;
                    }
                    if (wv >= kWireVersionV73) {
                        if (std::memcmp(
                                ba.tok_ext.ptr,
                                bb.tok_ext.ptr,
                                bu33 * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                            ) != 0 ||
                            std::memcmp(
                                ba.cand_feat.ptr,
                                bb.cand_feat.ptr,
                                bu33 * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                            ) != 0) {
                            ++total_mm33;
                        }
                    }
                    if (std::memcmp(
                            ba.priv_extra.ptr,
                            bb.priv_extra.ptr,
                            bu33 *
                                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                                sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            ba.events_u32.ptr,
                            bb.events_u32.ptr,
                            bu33 * evu33 * sizeof(u32)
                        ) != 0 ||
                        std::memcmp(ba.event_lens.ptr, bb.event_lens.ptr, bu33 * sizeof(i32)) !=
                            0 ||
                        std::memcmp(ba.desc_bk.ptr, bb.desc_bk.ptr, bu33 * 32U * 16U) != 0 ||
                        std::memcmp(
                            ba.cand_action_id_bk.ptr,
                            bb.cand_action_id_bk.ptr,
                            bu33 * 32U * sizeof(i32)
                        ) != 0 ||
                        ba.actual_tc != bb.actual_tc ||
                        (ba.actual_tc > 0 &&
                         std::memcmp(
                             ba.desc_compact.ptr,
                             bb.desc_compact.ptr,
                             static_cast<std::size_t>(ba.actual_tc) * 16U
                         ) != 0) ||
                        std::memcmp(ba.legal_counts.ptr, bb.legal_counts.ptr, bu33 * sizeof(i32)) !=
                            0 ||
                        std::memcmp(ba.rewards4.ptr, bb.rewards4.ptr, bu33 * 4U * sizeof(float)) !=
                            0 ||
                        std::memcmp(ba.ds4_pts.ptr, bb.ds4_pts.ptr, bu33 * 4U * sizeof(float)) !=
                            0 ||
                        std::memcmp(ba.scores4.ptr, bb.scores4.ptr, bu33 * 4U * sizeof(i32)) != 0 ||
                        std::memcmp(ba.term_rank4.ptr, bb.term_rank4.ptr, bu33 * 4U * sizeof(i8)) !=
                            0 ||
                        std::memcmp(ba.term_done.ptr, bb.term_done.ptr, bu33) != 0 ||
                        std::memcmp(ba.kyoku_done.ptr, bb.kyoku_done.ptr, bu33) != 0 ||
                        std::memcmp(ba.is_terminated.ptr, bb.is_terminated.ptr, bu33) != 0 ||
                        std::memcmp(
                            ba.aivat_step_delta.ptr,
                            bb.aivat_step_delta.ptr,
                            aivat_bytes33
                        ) != 0 ||
                        std::memcmp(
                            ba.aivat_kyoku_ch20.ptr,
                            bb.aivat_kyoku_ch20.ptr,
                            aivat_bytes33
                        ) != 0) {
                        ++total_mm33;
                    }
                    if (std::memcmp(bb.b1_cd1_u8.ptr, zero_b1_all.data(), bu33 * 4U * 37U) != 0 ||
                        std::memcmp(
                            bb.b2_wait_u64.ptr,
                            zero_b2_all.data(),
                            bu33 * 3U * sizeof(u64)
                        ) != 0 ||
                        std::memcmp(
                            bb.b2_danger_u64.ptr,
                            zero_b2_all.data(),
                            bu33 * 3U * sizeof(u64)
                        ) != 0) {
                        ++total_b_nonzero33;
                    }
                    if (std::memcmp(ba.b1_cd1_u8.ptr, zero_b1_all.data(), bu33 * 4U * 37U) != 0) {
                        ++total_a_b1_nonzero33;
                    }
                    if (stp < 4) {
                        pool_b.stage_raw_tick(0, 0, stp, 4);
                    }
                };

                check_parity(0);
                for (int stp = 0; stp < kSteps33; ++stp) {
                    const auto& ba = pool_a.buffers(0);
                    for (int g = 0; g < B33; ++g) {
                        const int lc = std::min(ba.legal_counts.ptr[g], 32);
                        const int pick =
                            (lc > 0) ? static_cast<int>(rng33() % static_cast<u64>(lc)) : 0;
                        acts33[static_cast<std::size_t>(g)] =
                            (lc > 0) ? ba.cand_action_id_bk.ptr[g * 32 + pick] : 0;
                    }
                    pool_a.step_and_encode(0, acts33.data(), true, true, false, false, true, true);
                    pool_b.step_and_encode(0, acts33.data(), true, true, false, false, true, false);
                    check_parity(stp + 1);
                }

                // Also verify encode_priv_only(..., encode_belief=false) matches priv_extra bit-exact
                // while leaving b1/b2 untouched.
                const std::size_t priv_bytes33 = bu33 *
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                    sizeof(u16);
                std::memset(pool_a.buffers(0).priv_extra.ptr, 0xFF, priv_bytes33);
                std::memset(pool_b.buffers(0).priv_extra.ptr, 0xFF, priv_bytes33);
                pool_a.encode_priv_only(0, true);
                pool_b.encode_priv_only(0, false);
                if (std::memcmp(
                        pool_a.buffers(0).priv_extra.ptr,
                        pool_b.buffers(0).priv_extra.ptr,
                        priv_bytes33
                    ) != 0) {
                    ++total_mm33;
                }
                if (std::memcmp(
                        pool_b.buffers(0).b1_cd1_u8.ptr,
                        zero_b1_all.data(),
                        bu33 * 4U * 37U
                    ) != 0 ||
                    std::memcmp(
                        pool_b.buffers(0).b2_wait_u64.ptr,
                        zero_b2_all.data(),
                        bu33 * 3U * sizeof(u64)
                    ) != 0 ||
                    std::memcmp(
                        pool_b.buffers(0).b2_danger_u64.ptr,
                        zero_b2_all.data(),
                        bu33 * 3U * sizeof(u64)
                    ) != 0) {
                    ++total_b_nonzero33;
                }
            }

            std::printf(
                "[TEST 33] encode_belief=false bit-exact parity (v6+v7, B=%d, %d steps): "
                "mismatches=%d b_belief_nonzero=%d a_b1_nonzero_checks=%d\n",
                B33,
                kSteps33,
                total_mm33,
                total_b_nonzero33,
                total_a_b1_nonzero33
            );
            if (total_mm33 != 0 || total_b_nonzero33 != 0 ||
                total_a_b1_nonzero33 < 2 * (kSteps33 + 1)) {
                std::fprintf(stderr, "FAIL: TEST 33 encode_belief=false parity check failed!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
