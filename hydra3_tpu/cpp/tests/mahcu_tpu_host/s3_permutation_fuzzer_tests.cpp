#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_s3_permutation_equivariance_fuzzer(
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
        const auto& tables = pool.tables();
        const RuleConfig rules = pool.rules();
        V72EncodeMeta meta_fa = pool.meta();
        meta_fa.privq_factorization_a = true;

        // Build 4 deterministic synthetic stress states + harvest 192 live states.
        std::vector<State> s3_states;

        // (1) Tied Pon tenpai discards 1m(0) vs 1p(9) -> multi-hot col 123 & tok_ext[:, 15]
        State syn_pon_tie{};
        init_syn_claim(syn_pon_tie, 31, 1, 27, kActionPon);
        make_syn_hand(syn_pon_tie, 0, {31, 31, 27, 27, 27, 29, 29, 29, 24, 25, 26, 0, 9});
        s3_states.push_back(syn_pon_tie);

        // (2) Tied Chi-L tenpai discards 9p(17) vs 9s(26) -> multi-hot col 124 & tok_ext[:, 15]
        State syn_chi_tie{};
        init_syn_claim(syn_chi_tie, 0, 3, 27, kActionChiL);
        make_syn_hand(syn_chi_tie, 0, {1, 2, 31, 31, 31, 27, 27, 27, 29, 29, 29, 17, 26});
        s3_states.push_back(syn_chi_tie);

        // (3) Dora-in-one-suit Pon tie: 1m(0) is dora (ind 9m=8), 1p(9) non-dora -> MUST keep 1m
        State syn_dora_tie{};
        init_syn_claim(syn_dora_tie, 31, 1, 8, kActionPon);
        make_syn_hand(syn_dora_tie, 0, {31, 31, 27, 27, 27, 29, 29, 29, 24, 25, 26, 0, 9});
        s3_states.push_back(syn_dora_tie);

        // (4) Omote-dora vs red-5 1-shanten tie: 0m(34) aka vs 5p(13) dora (ind 4p=12) -> tie-avg c6/c7
        State syn_dora_aka_tie{};
        init_syn_claim(syn_dora_aka_tie, 31, 1, 12, kActionPon);
        make_syn_hand(syn_dora_aka_tie, 0, {31, 31, 27, 27, 27, 28, 28, 29, 29, 30, 30, 34, 13});
        s3_states.push_back(syn_dora_aka_tie);

        // (5) 3-way tied non-tenpai Pon discards 1m(0), 1p(9), 1s(18)
        State syn_pon_3tie{};
        init_syn_claim(syn_pon_3tie, 31, 1, 27, kActionPon);
        make_syn_hand(syn_pon_3tie, 0, {31, 31, 27, 27, 27, 29, 29, 29, 30, 30, 0, 9, 18});
        s3_states.push_back(syn_pon_3tie);

        harvest_s3_live_states(tables_dir, s3_states);

        static constexpr int kS3Perms6[6][3] = {
            {0, 1, 2},
            {1, 0, 2},
            {0, 2, 1},
            {2, 1, 0},
            {1, 2, 0},
            {2, 0, 1},
        };
        const u16 bf1_s3 = token_wire_detail::float_to_bfloat16_bits(1.0F);
        int s3_pub_errs = 0;
        int s3_ext_errs = 0;
        int s3_cf_errs = 0;
        int s3_ev_errs = 0;
        int s3_priv_errs = 0;
        int ref_pub_errs = 0;
        int ref_ext_errs = 0;
        int ref_cf_errs = 0;
        int s3_checked = 0;

        auto enc_s3 = [&](const State& s,
                          std::vector<u16>& tok,
                          std::vector<u16>& ext,
                          std::vector<u16>& ext_nc,
                          std::vector<u16>& cf,
                          std::vector<i8>& dbk,
                          int& lc,
                          std::vector<u32>& ev_u32,
                          int& ev_len,
                          std::vector<u16>& priv,
                          ShantenOutV71& sh_out) {
            tok.assign(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            ext.assign(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
            ext_nc.assign(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
            cf.assign(static_cast<std::size_t>(kTpuCandFeatFloatsV73), 0U);
            dbk.assign(32U * 16U, 0);
            ev_u32.assign(static_cast<std::size_t>(kMaxEventsV73), 0U);
            priv.assign(static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72), 0U);
            V72SharedForV73 sh_v73{};
            encode_actor_tokens_v72_fast(
                tables,
                s,
                rules,
                meta_fa,
                false,
                tok.data(),
                &sh_out,
                &sh_v73
            );
            PublicEventV72 ev96[kMaxEventsV73];
            ev_len = encode_public_events_v73(s, ev96);
            std::memcpy(ev_u32.data(), ev96, static_cast<std::size_t>(kMaxEventsV73) * sizeof(u32));
            i8 d_tmp[kNumActionsV71 * 16];
            const int raw_lc =
                encode_action_descriptors_v71(s, sh_out.riichi_tenpai_mask, nullptr, d_tmp);
            lc = std::min(std::max(raw_lc, 0), 32);
            if (lc > 0) {
                std::memcpy(dbk.data(), d_tmp, static_cast<std::size_t>(lc) * 16U);
            }
            encode_v73_ext_and_cand_feat(
                tables,
                s,
                rules,
                meta_fa,
                sh_out,
                dbk.data(),
                lc,
                ev_len,
                false,
                ext.data(),
                cf.data(),
                &sh_v73
            );
            encode_v73_ext_and_cand_feat(
                tables,
                s,
                rules,
                meta_fa,
                sh_out,
                nullptr,
                0,
                ev_len,
                false,
                ext_nc.data(),
                nullptr,
                &sh_v73
            );
            encode_priv_extra_v72(tables, s, priv.data(), nullptr, nullptr, nullptr, &rules, true);
        };

        for (std::size_t si = 0; si < s3_states.size(); ++si) {
            const State& st = s3_states[si];
            std::vector<u16> tok0, ext0, ext0_nc, cf0, priv0;
            std::vector<i8> dbk0;
            std::vector<u32> ev0;
            int lc0 = 0;
            int evl0 = 0;
            ShantenOutV71 sh0{};
            enc_s3(st, tok0, ext0, ext0_nc, cf0, dbk0, lc0, ev0, evl0, priv0, sh0);

            // Synthetic tie/dora semantics assertions on states 0..4
            if (si == 0U) {
                if (tok0[0 * kTpuTokenWidthV72 + 123] != bf1_s3 ||
                    tok0[9 * kTpuTokenWidthV72 + 123] != bf1_s3 ||
                    ext0[0 * kTpuTokExtColsV73 + 15] == 0U ||
                    ext0[0 * kTpuTokExtColsV73 + 15] != ext0[9 * kTpuTokExtColsV73 + 15]) {
                    std::fprintf(stderr, "FAIL: TEST 32 syn_pon_tie multi-hot check failed!\n");
                    return 1;
                }
            } else if (si == 1U) {
                if (tok0[17 * kTpuTokenWidthV72 + 124] != bf1_s3 ||
                    tok0[26 * kTpuTokenWidthV72 + 124] != bf1_s3 ||
                    ext0[17 * kTpuTokExtColsV73 + 15] == 0U ||
                    ext0[17 * kTpuTokExtColsV73 + 15] != ext0[26 * kTpuTokExtColsV73 + 15]) {
                    std::fprintf(stderr, "FAIL: TEST 32 syn_chi_tie multi-hot check failed!\n");
                    return 1;
                }
            } else if (si == 2U) {
                // Dora 1m(0) MUST be kept -> 1p(9) discarded exclusively -> col 15 set only on 9.
                if (ext0[9 * kTpuTokExtColsV73 + 15] == 0U ||
                    ext0[0 * kTpuTokExtColsV73 + 15] != 0U) {
                    std::fprintf(stderr, "FAIL: TEST 32 syn_dora_tie failed to keep dora 1m!\n");
                    return 1;
                }
            } else if (si == 3U) {
                // 0m(34 -> face 4) vs 5p(13) dora/aka tie -> BOTH marked in tok_ext[:, 15].
                if (ext0[4 * kTpuTokExtColsV73 + 15] == 0U ||
                    ext0[4 * kTpuTokExtColsV73 + 15] != ext0[13 * kTpuTokExtColsV73 + 15]) {
                    std::fprintf(stderr, "FAIL: TEST 32 syn_dora_aka_tie check failed!\n");
                    return 1;
                }
            } else if (si == 4U) {
                // 3-way tie on 1m(0), 1p(9), 1s(18).
                if (tok0[0 * kTpuTokenWidthV72 + 123] != bf1_s3 ||
                    tok0[9 * kTpuTokenWidthV72 + 123] != bf1_s3 ||
                    tok0[18 * kTpuTokenWidthV72 + 123] != bf1_s3 ||
                    ext0[0 * kTpuTokExtColsV73 + 15] == 0U ||
                    ext0[0 * kTpuTokExtColsV73 + 15] != ext0[9 * kTpuTokExtColsV73 + 15] ||
                    ext0[0 * kTpuTokExtColsV73 + 15] != ext0[18 * kTpuTokExtColsV73 + 15]) {
                    std::fprintf(stderr, "FAIL: TEST 32 syn_pon_3tie check failed!\n");
                    return 1;
                }
            }

            // (A) TPU <-> Reference parity: tok_pub (cols 0..127) and tok_ext[0..33, 7..14] clamped!
            std::vector<u16> tok_ref(static_cast<std::size_t>(kTokenFloatsV72), 0U);
            encode_actor_tokens_v72(tables, st, rules, meta_fa, false, tok_ref.data());
            if (tok0 != tok_ref) {
                ++ref_pub_errs;
            }
            if (st.round.target < 0 && !st.round.kan_declared) {
                const int actor = static_cast<int>(st.current_player) & 3;
                const int actor_mc = static_cast<int>(st.players.meld_counts[actor]);
                const bool actor_conc = (st.players.is_hand_concealed[actor] != 0);
                const int rw = (static_cast<int>(st.round.round) / 4) & 3;
                const int sw = static_cast<int>(st.round.seat_wind[actor]) & 3;
                i8 h37[kTileTypesWithRed];
                std::memcpy(h37, st.players.hand_with_red[actor], kTileTypesWithRed);
                i8 om_dora[kTileTypes] = {};
                i8 ind[kMaxDoraIndicators];
                i8 ura[kMaxDoraIndicators];
                dora_indicators_for_state(st, ind, ura);
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    if (ind[d] >= 0 && ind[d] < kTileTypesWithRed) {
                        ++om_dora[v72_detail::dora_next_face(to_tile_type(ind[d]))];
                    }
                }
                int live_cnt[kTileTypes];
                {
                    int seen34[kTileTypes] = {};
                    for (int f = 0; f < kTileTypes; ++f) {
                        seen34[f] += static_cast<int>(st.players.hand[actor][f]);
                    }
                    for (int d = 0; d < kMaxDoraIndicators; ++d) {
                        if (ind[d] >= 0 && ind[d] < kTileTypesWithRed) {
                            ++seen34[to_tile_type(ind[d])];
                        }
                    }
                    for (int p = 0; p < kPlayers; ++p) {
                        const int dc = std::min<int>(
                            static_cast<int>(st.players.discard_counts[p]),
                            kMaxRiverTiles
                        );
                        for (int s = 0; s < dc; ++s) {
                            const u16 e = st.players.river[p][s];
                            if (e != kEmptyRiver && !river_is_called_away(e)) {
                                const int t = river_tile(e);
                                if (t >= 0 && t < kTileTypesWithRed) {
                                    ++seen34[to_tile_type(t)];
                                }
                            }
                        }
                        v72_detail::v72_add_melds_face34(
                            st.players.melds[p],
                            static_cast<int>(st.players.meld_counts[p]),
                            seen34
                        );
                    }
                    for (int f = 0; f < kTileTypes; ++f) {
                        live_cnt[f] = std::max(0, 4 - seen34[f]);
                    }
                }
                const auto ms_ref = v73_detail::summarize_melds_v73(
                    st.players.melds[actor],
                    actor_mc,
                    rw,
                    sw,
                    om_dora,
                    rules.use_red_fives
                );
                const int hdora =
                    v73_detail::count_hand_omote_dora(h37, om_dora) + ms_ref.meld_omote_dora;
                const int haka =
                    v73_detail::count_hand_aka(h37, rules.use_red_fives) + ms_ref.meld_aka;
                auto d4_bf = [](int dist) -> u16 {
                    return token_wire_detail::float_to_bfloat16_bits(
                        v72_clamp_f32(static_cast<float>(4 - dist) * 0.25F, 0.0F, 1.0F)
                    );
                };
                for (int f = 0; f < kTileTypes; ++f) {
                    if (stage2b_detail::h37_face_cnt(h37, f) <= 0) {
                        continue;
                    }
                    const int rm_idx = (is_five_type(f) && h37[f] <= 0) ? to_red(f) : f;
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                    YakuDist16V73 yd_ref = compute_yaku_dist16_v73(
                        h37,
                        st.players.melds[actor],
                        actor_mc,
                        actor_conc,
                        live_cnt,
                        rw,
                        sw
                    );
                    clamp_yaku_dist_to_shanten_v73(
                        yd_ref,
                        tables,
                        h37,
                        st.players.melds[actor],
                        actor_mc,
                        std::max(0, static_cast<int>(sh0.d_min[f]))
                    );
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
                    const int d_hon = std::min(
                        static_cast<int>(yd_ref.honitsu),
                        static_cast<int>(yd_ref.chinitsu)
                    );
                    const int d_ss =
                        std::min(static_cast<int>(yd_ref.sanshoku), static_cast<int>(yd_ref.ittsu));
                    const int d_ch = std::min(
                        static_cast<int>(yd_ref.chanta),
                        std::min(
                            static_cast<int>(yd_ref.junchan),
                            static_cast<int>(yd_ref.honroutou)
                        )
                    );
                    const int d_pf =
                        std::min(static_cast<int>(yd_ref.pinfu), static_cast<int>(yd_ref.iipeikou));
                    const int est_h = std::max(0, hdora - static_cast<int>(om_dora[f])) +
                        std::max(0, haka - ((rules.use_red_fives && is_red_tile(rm_idx)) ? 1 : 0)) +
                        best_likely_yaku_han_v73(yd_ref, actor_conc);
                    const u16 exp8[8] = {
                        d4_bf(static_cast<int>(yd_ref.tanyao)),
                        d4_bf(d_hon),
                        d4_bf(static_cast<int>(yd_ref.toitoi)),
                        d4_bf(d_ss),
                        d4_bf(d_ch),
                        actor_conc ? d4_bf(d_pf) : static_cast<u16>(0U),
                        token_wire_detail::float_to_bfloat16_bits(open_yaku_readiness_v73(yd_ref)),
                        token_wire_detail::float_to_bfloat16_bits(
                            v72_clamp_f32(static_cast<float>(est_h) * 0.125F, 0.0F, 1.5F)
                        ),
                    };
                    const u16* got_c =
                        ext0.data() + static_cast<std::size_t>(f * kTpuTokExtColsV73 + 7);
                    const u16* got_nc =
                        ext0_nc.data() + static_cast<std::size_t>(f * kTpuTokExtColsV73 + 7);
                    if (std::memcmp(got_c, exp8, sizeof(exp8)) != 0 ||
                        std::memcmp(got_nc, exp8, sizeof(exp8)) != 0) {
                        ++ref_ext_errs;
                    }
                }
            }

            // (B) Raw-state 6-perm S_3 equivariance (skipping Ryuuiisou-restricted states).
            if (!v72_s3_full_perm_allowed(st)) {
                continue;
            }
            ++s3_checked;
            std::vector<u16> tok0_san = tok0;
            sanitize_s3_tok_pub(tok0_san);

            for (int pi = 1; pi < 6; ++pi) {
                const State st_p = perm_state_full(st, kS3Perms6[pi]);
                std::vector<u16> tok_p, ext_p, ext_p_nc, cf_p, priv_p;
                std::vector<i8> dbk_p;
                std::vector<u32> ev_p;
                int lc_p = 0;
                int evl_p = 0;
                ShantenOutV71 sh_p{};
                enc_s3(st_p, tok_p, ext_p, ext_p_nc, cf_p, dbk_p, lc_p, ev_p, evl_p, priv_p, sh_p);
                sanitize_s3_tok_pub(tok_p);

                for (int r = 0; r < kTpuTokenCountV72; ++r) {
                    const int pr = (r < 27) ? p_face(r, kS3Perms6[pi]) : r;
                    if (std::memcmp(
                            tok0_san.data() + static_cast<std::size_t>(r * kTpuTokenWidthV72),
                            tok_p.data() + static_cast<std::size_t>(pr * kTpuTokenWidthV72),
                            static_cast<std::size_t>(kTpuTokenWidthV72) * sizeof(u16)
                        ) != 0) {
                        ++s3_pub_errs;
                    }
                    if (std::memcmp(
                            ext0.data() + static_cast<std::size_t>(r * kTpuTokExtColsV73),
                            ext_p.data() + static_cast<std::size_t>(pr * kTpuTokExtColsV73),
                            static_cast<std::size_t>(kTpuTokExtColsV73) * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            ext0_nc.data() + static_cast<std::size_t>(r * kTpuTokExtColsV73),
                            ext_p_nc.data() + static_cast<std::size_t>(pr * kTpuTokExtColsV73),
                            static_cast<std::size_t>(kTpuTokExtColsV73) * sizeof(u16)
                        ) != 0) {
                        ++s3_ext_errs;
                    }
                    if (std::memcmp(
                            priv0.data() + static_cast<std::size_t>(r * kTpuPrivExtraColsV72),
                            priv_p.data() + static_cast<std::size_t>(pr * kTpuPrivExtraColsV72),
                            static_cast<std::size_t>(kTpuPrivExtraColsV72) * sizeof(u16)
                        ) != 0) {
                        ++s3_priv_errs;
                    }
                }
                if (evl0 != evl_p) {
                    ++s3_ev_errs;
                } else {
                    for (int ei = 0; ei < evl0; ++ei) {
                        if (perm_pub_event(ev0[static_cast<std::size_t>(ei)], kS3Perms6[pi]) !=
                            ev_p[static_cast<std::size_t>(ei)]) {
                            ++s3_ev_errs;
                        }
                    }
                }
                if (lc0 != lc_p) {
                    ++s3_cf_errs;
                } else {
                    for (int k0 = 0; k0 < lc0; ++k0) {
                        const int aid0 = static_cast<int>(dbk0[static_cast<std::size_t>(k0 * 16)]);
                        const int want_aid = p_act(aid0, kS3Perms6[pi]);
                        int kp = -1;
                        for (int j = 0; j < lc_p; ++j) {
                            if (static_cast<int>(dbk_p[static_cast<std::size_t>(j * 16)]) ==
                                want_aid) {
                                kp = j;
                                break;
                            }
                        }
                        if (kp < 0 ||
                            std::memcmp(
                                cf0.data() + static_cast<std::size_t>(k0 * kTpuCandFeatColsV73),
                                cf_p.data() + static_cast<std::size_t>(kp * kTpuCandFeatColsV73),
                                static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(u16)
                            ) != 0) {
                            ++s3_cf_errs;
                        }
                    }
                }
            }
        }

        // Also check TPU cand_feat vs reference compute_v73_cand_feat_for_action on synthetic ties.
        for (std::size_t si = 0; si < 5U; ++si) {
            const State& st = s3_states[si];
            std::vector<u16> tok0, ext0, ext0_nc, cf0, priv0;
            std::vector<i8> dbk0;
            std::vector<u32> ev0;
            int lc0 = 0;
            int evl0 = 0;
            ShantenOutV71 sh0{};
            enc_s3(st, tok0, ext0, ext0_nc, cf0, dbk0, lc0, ev0, evl0, priv0, sh0);
            const int actor = static_cast<int>(st.current_player) & 3;
            const int actor_mc = static_cast<int>(st.players.meld_counts[actor]);
            const int rw = (static_cast<int>(st.round.round) / 4) & 3;
            const int sw = static_cast<int>(st.round.seat_wind[actor]) & 3;
            i8 h37[kTileTypesWithRed];
            std::memcpy(h37, st.players.hand_with_red[actor], kTileTypesWithRed);
            u16 m_scr[kMaxMelds];
            for (int m = 0; m < kMaxMelds; ++m) {
                m_scr[m] = (m < actor_mc) ? st.players.melds[actor][m] : kEmptyMeld;
            }
            i8 om_dora[kTileTypes] = {};
            i8 ind[kMaxDoraIndicators];
            i8 ura[kMaxDoraIndicators];
            dora_indicators_for_state(st, ind, ura);
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                if (ind[d] >= 0 && ind[d] < kTileTypesWithRed) {
                    ++om_dora[v72_detail::dora_next_face(to_tile_type(ind[d]))];
                }
            }
            int live_cnt[kTileTypes];
            int seen34[kTileTypes] = {};
            for (int f = 0; f < kTileTypes; ++f) {
                seen34[f] += static_cast<int>(st.players.hand[actor][f]);
            }
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                if (ind[d] >= 0 && ind[d] < kTileTypesWithRed) {
                    ++seen34[to_tile_type(ind[d])];
                }
            }
            for (int p = 0; p < kPlayers; ++p) {
                const int dc =
                    std::min<int>(static_cast<int>(st.players.discard_counts[p]), kMaxRiverTiles);
                for (int s = 0; s < dc; ++s) {
                    const u16 e = st.players.river[p][s];
                    if (e != kEmptyRiver && !river_is_called_away(e)) {
                        const int t = river_tile(e);
                        if (t >= 0 && t < kTileTypesWithRed) {
                            ++seen34[to_tile_type(t)];
                        }
                    }
                }
            }
            int unseen_tot = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                live_cnt[f] = std::max(0, 4 - seen34[f]);
                unseen_tot += live_cnt[f];
            }
            const int wall_rem = clamp_int(
                static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) +
                    1,
                0,
                70
            );
            CandFeatV73Ctx cf_ctx{};
            for (int p = 0; p < kPlayers; ++p) {
                cf_ctx.sctx.scores_pts[p] = static_cast<std::int32_t>(st.round.score[p]) * 100;
                cf_ctx.sctx.init_wind[p] = static_cast<std::uint8_t>(st.round.init_wind[p] & 3);
            }
            cf_ctx.sctx.actor = actor;
            cf_ctx.sctx.dealer = static_cast<int>(st.round.dealer) & 3;
            cf_ctx.sctx.round_num = static_cast<int>(st.round.round);
            cf_ctx.sctx.honba = static_cast<int>(st.round.honba);
            cf_ctx.sctx.kyotaku = static_cast<int>(st.round.kyotaku);
            cf_ctx.sctx.live_wall = wall_rem;
            cf_ctx.sctx.unseen_total = std::max(1, unseen_tot);
            cf_ctx.sctx.cert_rules = agari_cert_rules_from_rule_config(
                rules,
                static_cast<int>(st.round.round_limit),
                kTargetScore * 100
            );
            cf_ctx.round_wind = rw;
            cf_ctx.seat_wind = sw;
            cf_ctx.actor_mc = actor_mc;
            cf_ctx.actor_concealed = (st.players.is_hand_concealed[actor] != 0);
            cf_ctx.actor_riichi = (st.players.riichi[actor] != 0);
            cf_ctx.use_red_fives = rules.use_red_fives;
            cf_ctx.single_double_yakuman = rules.enable_single_double_yakuman;
            cf_ctx.base_sh = static_cast<int>(sh0.full_sh);
            cf_ctx.base_uk = static_cast<int>(sh0.max_best_ukeire);
            cf_ctx.target = static_cast<int>(st.round.target);
            cf_ctx.last_player = static_cast<int>(st.round.last_player);
            cf_ctx.last_draw = static_cast<int>(st.round.last_draw);
            cf_ctx.hero_draws_left = std::max(1, (wall_rem + 3) / 4);
            RyukyokuV72In ry_in{};
            for (int p = 0; p < kPlayers; ++p) {
                ry_in.scores_pts[p] = cf_ctx.sctx.scores_pts[p];
                ry_in.init_wind[p] = cf_ctx.sctx.init_wind[p];
            }
            ry_in.actor = actor;
            ry_in.dealer = cf_ctx.sctx.dealer;
            ry_in.round_num = cf_ctx.sctx.round_num;
            ry_in.cert_rules = cf_ctx.sctx.cert_rules;
            cf_ctx.ryukyoku = compute_v72_ryukyoku_swing(ry_in);
            const float zero_danger[kTileTypes] = {};
            for (int k = 0; k < lc0; ++k) {
                const i8* row = dbk0.data() + static_cast<std::size_t>(k * 16);
                const CandFeatV73Out r_cfo = compute_v73_cand_feat_for_action(
                    tables,
                    cf_ctx,
                    static_cast<int>(row[0]),
                    static_cast<int>(row[1]),
                    static_cast<int>(row[3]),
                    static_cast<int>(row[4]),
                    h37,
                    st.players.melds[actor],
                    m_scr,
                    live_cnt,
                    om_dora,
                    zero_danger,
                    sh0,
                    nullptr,
                    nullptr,
                    nullptr
                );
                const float r_cols[16] = {
                    r_cfo.c0_shanten,
                    r_cfo.c1_d_sh,
                    r_cfo.c2_ukeire,
                    r_cfo.c3_d_uk,
                    r_cfo.c4_yaku_ready_all,
                    r_cfo.c5_han_min,
                    r_cfo.c6_dora,
                    r_cfo.c7_aka,
                    r_cfo.c8_exp_win_pts,
                    r_cfo.c9_waits,
                    r_cfo.c10_furiten,
                    r_cfo.c11_best_disc_safety,
                    r_cfo.c12_menzen_kept,
                    r_cfo.c13_reversal_tier,
                    r_cfo.c14_red5_call,
                    r_cfo.c15_signed_dama_vs_rii_ev,
                };
                for (int c = 0; c < 16; ++c) {
                    const u16 exp_b = token_wire_detail::float_to_bfloat16_bits(r_cols[c]);
                    if (cf0[static_cast<std::size_t>(k * 16 + c)] != exp_b) {
                        ++ref_cf_errs;
                    }
                }
            }
        }

        std::printf(
            "[TEST 32] Gate(c) S_3 6-Perm & TPU<->Ref Parity OK: checked=%d pub=%d ext=%d "
            "cf=%d ev=%d priv=%d ref_pub=%d ref_ext=%d ref_cf=%d\n",
            s3_checked,
            s3_pub_errs,
            s3_ext_errs,
            s3_cf_errs,
            s3_ev_errs,
            s3_priv_errs,
            ref_pub_errs,
            ref_ext_errs,
            ref_cf_errs
        );
        if (s3_checked < 128 || s3_pub_errs != 0 || s3_ext_errs != 0 || s3_cf_errs != 0 ||
            s3_ev_errs != 0 || s3_priv_errs != 0 || ref_pub_errs != 0 || ref_ext_errs != 0 ||
            ref_cf_errs != 0) {
            std::fprintf(stderr, "FAIL: TEST 32 Gate(c) S_3 equivariance / ref parity failed!\n");
            return 1;
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
