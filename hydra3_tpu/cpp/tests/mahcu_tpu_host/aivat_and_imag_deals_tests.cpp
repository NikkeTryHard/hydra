#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_vr2_aivat_20channels_and_ura_kan(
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
        // 15. VR-2 20-channel AIVAT: zero overhead when disabled, finiteness, zero-mean martingale
        //     check, exact telescoping step==kyoku conservation, and synthetic Ura-Dora DP check
        {
            // 15a. Disabled path allocates zero AIVAT slabs
            if (pool.enable_aivat_vr2() || pool.buffers(0).aivat_step_delta.ptr != nullptr ||
                pool.buffers(0).aivat_kyoku_ch20.ptr != nullptr) {
                std::fprintf(stderr, "FAIL: TEST 15a default pool allocated AIVAT buffers!\n");
                return 1;
            }

            // 15b. Enabled pool over 256 games x 900 steps (~230k decisions, >2,500 kyokus, >150 hanchans)
            constexpr int BA = 256;
            constexpr int kStepsA = 900;
            MahCuTpuPool av_pool(tables_dir, BA, 2, 8, 31415926ULL, 0, 16, true, 1, true, true);
            if (!av_pool.enable_aivat_vr2() || av_pool.buffers(0).aivat_step_delta.ptr == nullptr ||
                av_pool.buffers(0).aivat_kyoku_ch20.ptr == nullptr) {
                std::fprintf(stderr, "FAIL: TEST 15b enable_aivat_vr2 pool missing AIVAT slabs!\n");
                return 1;
            }
            av_pool.reset_cohort(0, false, true);
            const auto& bfa = av_pool.buffers(0);

            std::vector<double> hanchan_step_sum(
                static_cast<std::size_t>(BA) * 4U * static_cast<std::size_t>(kAivatChannels),
                0.0
            );
            std::vector<double> hanchan_kyoku_sum(
                static_cast<std::size_t>(BA) * 4U * static_cast<std::size_t>(kAivatChannels),
                0.0
            );
            double ch_sum[kAivatChannels] = {};
            double ch_sq[kAivatChannels] = {};
            u64 ch_n_samples = 0;
            int nonfinite = 0;
            int non_kd_dirty = 0;
            int tele_mismatches = 0;
            int kyokus_done = 0;
            int hanchans_done = 0;

            std::vector<i32> aacts(BA, 0);
            for (int step = 0; step < kStepsA; ++step) {
                for (int g = 0; g < BA; ++g) {
                    const State& s = av_pool.state(0, g);
                    // Always take Tsumo/Ron/Riichi when legal so ura/tsumo/forced-DI channels fire richly
                    int act = -1;
                    if (s.legal_action_mask[kActionTsumo] != 0U) {
                        act = kActionTsumo;
                    } else if (s.legal_action_mask[kActionRon] != 0U) {
                        act = kActionRon;
                    } else if (s.legal_action_mask[kActionRiichi] != 0U) {
                        const int lc = bfa.legal_counts.ptr[g];
                        for (int i = 0; i < lc; ++i) {
                            const i32 cand = bfa.cand_action_id_bk.ptr[g * 32 + i];
                            if (is_fused_riichi_action(cand)) {
                                act = cand;
                                break;
                            }
                        }
                    }
                    if (act < 0) {
                        const int lc = bfa.legal_counts.ptr[g];
                        act = (lc > 0) ? bfa.cand_action_id_bk.ptr[g * 32 + ((step + g) % lc)] : 0;
                    }
                    aacts[g] = act;
                }
                av_pool.step_and_encode(0, aacts.data(), false, true, true, false, true);

                for (int g = 0; g < BA; ++g) {
                    const bool kd = bfa.kyoku_done.ptr[g] != 0U;
                    const bool td = bfa.term_done.ptr[g] != 0U;
                    if (kd) {
                        ++kyokus_done;
                    }
                    const std::size_t base =
                        static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kAivatChannels);
                    for (int seat = 0; seat < 4; ++seat) {
                        for (int c = 0; c < kAivatChannels; ++c) {
                            const std::size_t idx = base +
                                static_cast<std::size_t>(seat) * kAivatChannels +
                                static_cast<std::size_t>(c);
                            const float sv = bfa.aivat_step_delta.ptr[idx];
                            const float kv = bfa.aivat_kyoku_ch20.ptr[idx];
                            if (!std::isfinite(sv) || !std::isfinite(kv)) {
                                ++nonfinite;
                            }
                            if (!kd && kv != 0.0F) {
                                ++non_kd_dirty;
                            }
                            hanchan_step_sum[idx] += static_cast<double>(sv);
                            hanchan_kyoku_sum[idx] += static_cast<double>(kv);
                            if (kd) {
                                ch_sum[c] += static_cast<double>(kv);
                                ch_sq[c] += static_cast<double>(kv) * static_cast<double>(kv);
                            }
                        }
                        if (kd) {
                            ++ch_n_samples;
                        }
                    }
                    if (td) {
                        ++hanchans_done;
                        for (int seat = 0; seat < 4; ++seat) {
                            for (int c = 0; c < kAivatChannels; ++c) {
                                const std::size_t idx = base +
                                    static_cast<std::size_t>(seat) * kAivatChannels +
                                    static_cast<std::size_t>(c);
                                if (std::fabs(hanchan_step_sum[idx] - hanchan_kyoku_sum[idx]) >
                                    1e-3) {
                                    ++tele_mismatches;
                                }
                                hanchan_step_sum[idx] = 0.0;
                                hanchan_kyoku_sum[idx] = 0.0;
                            }
                        }
                    }
                }
            }

            int active_channels = 0;
            double max_abs_z = 0.0;
            int worst_ch = -1;
            for (int c = 0; c < kAivatChannels; ++c) {
                const double n = static_cast<double>(ch_n_samples);
                const double mean = (n > 0.0) ? (ch_sum[c] / n) : 0.0;
                const double var = (n > 1.0) ? std::max(0.0, ch_sq[c] / n - mean * mean) : 0.0;
                if (var > 1e-12) {
                    ++active_channels;
                    const double se = std::sqrt(var / n);
                    const double z = std::fabs(mean) / se;
                    if (z > max_abs_z) {
                        max_abs_z = z;
                        worst_ch = c;
                    }
                }
            }

            // 15c. Synthetic exact Ura-Dora DP test: riichi tsumo with 4 copies of a dora face
            //      gives strictly non-zero E[U] - U(obs) across Ura7d/UraMr/UraPl
            State us{};
            reset_state(us);
            us.current_player = 0;
            us.round.dealer = 0;
            us.round.round = 4;
            us.round.dora_indicators[0] = 0;  // 1m indicator
            us.round.ura_dora_indicators[0] = 1;  // 2m ura indicator -> 3m (face 2) is ura dora!
            us.players.riichi[0] = true;
            us.players.is_hand_concealed[0] = true;
            us.players.hand[0][2] = 3;  // three 3m -> 3 ura hits on observed ura!
            us.players.hand[0][5] = 3;
            us.players.hand[0][6] = 3;
            us.players.hand[0][7] = 3;
            us.players.hand[0][8] = 2;
            for (int f = 0; f < kTileTypes; ++f) {
                us.players.hand_with_red[0][f] = us.players.hand[0][f];
            }
            us.round.last_draw = 8;
            us.players.fan[0][kWinCurrentTile] = 6;  // 3 base fan + 3 observed ura
            us.players.fu[0][kWinCurrentTile] = 40;
            us.legal_action_mask[kActionTsumo] = 1U;
            AivatLaneState uav[4]{};
            vr2_detail::sync_aivat_lane_state(us, 1U, uav);
            vr2_detail::aivat_pre_action_ura_4p(us, 1U, kActionTsumo, uav);
            // Seat 0 got +3 lucky ura hits -> E[U] - U(obs) MUST be strictly negative for seat 0!
            const bool ura_sign_ok = (uav[0].accum[kAivatUra7d] < -0.5F) &&
                (uav[0].accum[kAivatUraPl] < -0.005F) && (uav[1].accum[kAivatUra7d] > 0.1F);

            // 15d. Synthetic Forced-DI (ch 12/13/14) + Kan-Dora (ch 17) exact sign check
            State fd{};
            reset_state(fd);
            fd.current_player = 0;  // seat 0 in riichi just drew seat 1's winning tile 1m (face 0)!
            fd.round.dealer = 0;
            fd.round.round = 4;
            fd.round.next_deck_ix = 40;
            fd.round.last_deck_ix = 14;
            fd.round.dora_indicators[0] = 3;  // 4m indicator -> 5m dora
            fd.round.dora_indicators[1] = 27;  // East kan-dora -> South (face 28) is kan-dora!
            fd.round.n_kan_doras = 1;
            fd.round.last_draw = 0;  // 1m
            fd.round.target = -1;
            fd.round.draw_next = false;
            fd.players.riichi[0] = true;
            fd.players.is_hand_concealed[0] = true;
            fd.players.hand[0][0] = 1;  // drawn 1m
            fd.players.hand[0][28] = 3;  // three South -> lucky kan-dora hit for seat 0!
            fd.players.hand[0][10] = 3;
            fd.players.hand[0][11] = 3;
            fd.players.hand[0][12] = 3;
            fd.players.hand[0][14] = 1;
            for (int f = 0; f < kTileTypes; ++f) {
                fd.players.hand_with_red[0][f] = fd.players.hand[0][f];
            }
            // Seat 1 is in riichi waiting on 1m (face 0) for a valid hand
            fd.players.riichi[1] = true;
            fd.players.is_hand_concealed[1] = true;
            fd.players.hand[1][0] = 1;
            fd.players.hand[1][1] = 3;
            fd.players.hand[1][2] = 3;
            fd.players.hand[1][3] = 3;
            fd.players.hand[1][4] = 3;
            for (int f = 0; f < kTileTypes; ++f) {
                fd.players.hand_with_red[1][f] = fd.players.hand[1][f];
            }
            fd.players.can_win[1][0] = true;
            AivatLaneState fav[4]{};
            vr2_detail::sync_aivat_lane_state(fd, 1U, fav);
            // Roll back last_n_kan_doras=0 and last_draw_key so both kan-dora and draw fire!
            for (int seat = 0; seat < 4; ++seat) {
                fav[seat].last_n_kan_doras = 0U;
                fav[seat].last_draw_key = 0xFFFFFFFFU;
            }
            vr2_detail::aivat_observe_post_step_4p(av_pool.tables(), fd, 1U, fav);
            // Seat 0 drew seat 1's winning tile while in riichi -> unlucky for seat 0 (+), lucky for seat 1 (-),
            // and non-zero for bystanders (seat 2/3, OppForcedToOther); kan-dora 3x South is lucky for seat 0 (-)!
            const bool fdi_kan_ok = (fav[0].accum[kAivatOwnForcedDi] > 1.0F) &&
                (fav[1].accum[kAivatOppForcedToSelf] < -1.0F) &&
                (std::fabs(fav[2].accum[kAivatOppForcedToOther]) > 0.1F) &&
                (fav[0].accum[kAivatKanDora] < -0.5F);

            std::printf(
                "[TEST 15] VR-2 20ch AIVAT: kyokus=%d hanchans=%d active=%d/20 max|z|=%.2f(ch%d) "
                "nf=%d nonkd=%d tele_mm=%d ura_dp_ok=%d fdi_kan_ok=%d\n",
                kyokus_done,
                hanchans_done,
                active_channels,
                max_abs_z,
                worst_ch,
                nonfinite,
                non_kd_dirty,
                tele_mismatches,
                ura_sign_ok ? 1 : 0,
                fdi_kan_ok ? 1 : 0
            );
            if (nonfinite != 0 || non_kd_dirty != 0 || tele_mismatches != 0 || hanchans_done == 0 ||
                active_channels < 16 || max_abs_z > 4.5 || !ura_sign_ok || !fdi_kan_ok) {
                std::fprintf(stderr, "FAIL: TEST 15 VR-2 20-channel AIVAT verification failed!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

bool test_vr2_imag_deals_and_capture(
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
        // 16. VR-2 materialize_imag_deals + capture_imag_deals + materialize_captured_imag_deals:
        //     exact 136-tile conservation, exact pre-deal match preservation, and bit-exact PrivQ wire
        {
            constexpr int BI = 128;
            MahCuTpuPool im_pool(tables_dir, BI, 2, 8, 99112233ULL, 0, 16, true, 1, true, true);
            im_pool.reset_cohort(0, true, true);
            im_pool.reset_cohort(1, true, true);
            im_pool.clear_imag_deals();

            int total_cap = 0;
            int immediate_n_imag = 0;
            int conservation_errs = 0;
            int context_errs = 0;
            int wire_errs = 0;
            int dup_deal_errs = 0;
            std::vector<u16> ref_ipub(kTokenFloatsV72);
            std::vector<u16> ref_ipriv(kTokenCountV72 * kPrivTokenWidthV72);
            const int cmp_pub = std::min(kTokenWidthV72, kTpuTokenWidthV72);
            const int cmp_ext = std::min(kPrivExtraColsV72, kTpuPrivExtraColsV72);

            auto verify_imag_batch =
                [&](const ImagDealBatch& ib, int expected_m, bool expected_real) -> bool {
                const int stride = expected_m + (expected_real ? 1 : 0);
                if (ib.n_imag != ib.n_kyoku * stride) {
                    return false;
                }
                for (int row = 0; row < ib.n_imag; ++row) {
                    const State& st = ib.states[static_cast<std::size_t>(row)];
                    // 1) Exact 136-tile conservation across 4 hands + remaining wall/dead-wall
                    int cnt37[kTileTypesWithRed] = {};
                    int cnt34[kTileTypes] = {};
                    int total_tiles = 0;
                    for (int p = 0; p < kPlayers; ++p) {
                        int p_sum = 0;
                        for (int f = 0; f < kTileTypesWithRed; ++f) {
                            const int c = static_cast<int>(st.players.hand_with_red[p][f]);
                            if (c < 0) {
                                ++conservation_errs;
                            }
                            cnt37[f] += c;
                            cnt34[to_tile_type(f)] += c;
                            p_sum += c;
                        }
                        const int exp_hand = (p == static_cast<int>(st.round.dealer)) ? 14 : 13;
                        if (p_sum != exp_hand) {
                            ++conservation_errs;
                        }
                        total_tiles += p_sum;
                    }
                    const int hi_ix =
                        (st.round.per_seat_queues != 0U) ? kFirstDrawIndex : st.round.next_deck_ix;
                    for (int ix = 0; ix <= hi_ix; ++ix) {
                        const int t = static_cast<int>(st.round.deck[ix]);
                        if (st.round.per_seat_queues != 0U &&
                            t == static_cast<int>(kDrawnDeckSentinel)) {
                            continue;
                        }
                        if (t < 0 || t >= kTileTypesWithRed) {
                            ++conservation_errs;
                            continue;
                        }
                        ++cnt37[t];
                        ++cnt34[to_tile_type(t)];
                        ++total_tiles;
                    }
                    if (total_tiles != kPhysicalTiles || cnt37[34] != 1 || cnt37[35] != 1 ||
                        cnt37[36] != 1 || cnt37[4] != 3 || cnt37[13] != 3 || cnt37[22] != 3) {
                        ++conservation_errs;
                    }
                    for (int f = 0; f < kTileTypes; ++f) {
                        if (cnt34[f] != 4) {
                            ++conservation_errs;
                        }
                    }
                    if (static_cast<int>(st.current_player) != ib.seat_ids.ptr[row] ||
                        static_cast<int>(st.round.dealer) != ib.seat_ids.ptr[row] ||
                        ib.event_lens.ptr[row] != 1) {
                        ++context_errs;
                    }

                    // 2) Bit-exact wire parity vs reference token_wire_v72 (Fact-A) + pad128 zero check
                    if (row < 32) {
                        encode_actor_tokens_v72(
                            im_pool.tables(),
                            st,
                            im_pool.rules(),
                            im_pool.meta(),
                            false,
                            ref_ipub.data()
                        );
                        encode_priv_tokens_v72(
                            im_pool.tables(),
                            st,
                            im_pool.rules(),
                            im_pool.meta(),
                            ref_ipriv.data()
                        );
                        const std::size_t ru = static_cast<std::size_t>(row);
                        const u16* gp =
                            ib.tok_pub_u16.ptr + ru * static_cast<std::size_t>(kTpuTokenFloatsV72);
                        const u16* gp128 = ib.tok_pub_pad128_u16.ptr + ru * 39U * 128U;
                        const u16* ge = ib.priv_extra_u16.ptr +
                            ru * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
                        for (int r = 0; r < 39; ++r) {
                            if (std::memcmp(
                                    gp + static_cast<std::size_t>(r) * kTpuTokenWidthV72,
                                    ref_ipub.data() + static_cast<std::size_t>(r) * kTokenWidthV72,
                                    static_cast<std::size_t>(cmp_pub) * sizeof(u16)
                                ) != 0 ||
                                std::memcmp(
                                    gp128 + static_cast<std::size_t>(r) * 128U,
                                    gp + static_cast<std::size_t>(r) * kTpuTokenWidthV72,
                                    static_cast<std::size_t>(kTpuTokenWidthV72) * sizeof(u16)
                                ) != 0 ||
                                std::memcmp(
                                    ge + static_cast<std::size_t>(r) * kTpuPrivExtraColsV72,
                                    ref_ipriv.data() +
                                        static_cast<std::size_t>(r) * kPrivTokenWidthV72 +
                                        kTokenWidthV72,
                                    static_cast<std::size_t>(cmp_ext) * sizeof(u16)
                                ) != 0) {
                                ++wire_errs;
                                break;
                            }
                        }
                    }
                }
                // Verify distinct reshuffles within each kyoku group & identical pre-deal match fields
                for (int k = 0; k < ib.n_kyoku; ++k) {
                    const int r0 = k * stride;
                    const State& s0 = ib.states[static_cast<std::size_t>(r0)];
                    for (int d = 1; d < stride; ++d) {
                        const State& sd_st = ib.states[static_cast<std::size_t>(r0 + d)];
                        if (std::memcmp(
                                s0.round.score,
                                sd_st.round.score,
                                sizeof(s0.round.score)
                            ) != 0 ||
                            std::memcmp(
                                s0.round.init_wind,
                                sd_st.round.init_wind,
                                sizeof(s0.round.init_wind)
                            ) != 0 ||
                            std::memcmp(
                                s0.round.seat_wind,
                                sd_st.round.seat_wind,
                                sizeof(s0.round.seat_wind)
                            ) != 0 ||
                            s0.round.round != sd_st.round.round ||
                            s0.round.dealer != sd_st.round.dealer ||
                            s0.round.honba != sd_st.round.honba ||
                            s0.round.kyotaku != sd_st.round.kyotaku) {
                            ++context_errs;
                        }
                        if (std::memcmp(s0.round.deck, sd_st.round.deck, sizeof(s0.round.deck)) ==
                            0) {
                            ++dup_deal_errs;
                        }
                    }
                }
                return true;
            };

            std::vector<i32> iacts(BI, 0);
            for (int step = 0; step < 260; ++step) {
                const int c = step & 1;
                const auto& bfi = im_pool.buffers(c);
                for (int g = 0; g < BI; ++g) {
                    const int lc = bfi.legal_counts.ptr[g];
                    iacts[g] = (lc > 0) ? bfi.cand_action_id_bk.ptr[g * 32 + (step % lc)] : 0;
                }
                im_pool.step_and_encode(c, iacts.data(), false, true, true, false, true);
                const int cap = im_pool.capture_imag_deals(c, step);
                total_cap += cap;
                if (cap > 0 && immediate_n_imag == 0) {
                    auto imm =
                        im_pool.materialize_imag_deals(c, 4, 0xCAFE1234ULL, false, true, true);
                    immediate_n_imag = imm->n_imag;
                    if (!verify_imag_batch(*imm, 4, false)) {
                        std::fprintf(stderr, "FAIL: TEST 16 immediate batch shape mismatch!\n");
                        return 1;
                    }
                }
            }
            const auto& cap_batch =
                im_pool.materialize_captured_imag_deals(4, 0xBEEF5678ULL, true, true);
            if (!verify_imag_batch(cap_batch, 4, true)) {
                std::fprintf(stderr, "FAIL: TEST 16 captured batch shape mismatch!\n");
                return 1;
            }
            std::printf(
                "[TEST 16] VR-2 materialize_imag_deals OK: imm_n=%d cap_kyoku=%d cap_rows=%d | "
                "cons_err=%d ctx_err=%d wire_err=%d dup_err=%d\n",
                immediate_n_imag,
                total_cap,
                cap_batch.n_imag,
                conservation_errs,
                context_errs,
                wire_errs,
                dup_deal_errs
            );
            if (immediate_n_imag <= 0 || total_cap < 32 || cap_batch.n_imag != total_cap * 5 ||
                conservation_errs != 0 || context_errs != 0 || wire_errs != 0 ||
                dup_deal_errs != 0) {
                std::fprintf(stderr, "FAIL: TEST 16 materialize_imag_deals verification failed!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
