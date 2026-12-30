#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_s3_suit_equivariance_flush_d1(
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
        // 26. S_3 suit-equivariance of v7.3 tok_ext flush_d1 (col 5) for tied & non-tied honor melds
        {
            auto set_hand26 = [](State& s, int p, const std::vector<int>& tiles37) {
                std::memset(s.players.hand[p], 0, sizeof(s.players.hand[p]));
                std::memset(s.players.hand_with_red[p], 0, sizeof(s.players.hand_with_red[p]));
                for (int t : tiles37) {
                    ++s.players.hand_with_red[p][t];
                    ++s.players.hand[p][to_tile_type(t)];
                }
            };
            auto perm_face34 = [](int f, const int perm[3]) -> int {
                return (f >= 0 && f < 27) ? (perm[f / 9] * 9 + (f % 9)) : f;
            };
            auto perm_tile37 = [](int t, const int perm[3]) -> int {
                if (t >= 0 && t < 27) {
                    return perm[t / 9] * 9 + (t % 9);
                }
                if (t >= 34 && t <= 36) {
                    return 34 + perm[t - 34];
                }
                return t;
            };
            auto permute_state_suits = [&](const State& src, const int perm[3]) -> State {
                State dst = src;
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    if (src.round.dora_indicators[d] >= 0) {
                        dst.round.dora_indicators[d] =
                            static_cast<i8>(perm_tile37(src.round.dora_indicators[d], perm));
                    }
                }
                for (int p = 0; p < kPlayers; ++p) {
                    std::memset(dst.players.hand[p], 0, sizeof(dst.players.hand[p]));
                    std::memset(
                        dst.players.hand_with_red[p],
                        0,
                        sizeof(dst.players.hand_with_red[p])
                    );
                    for (int f = 0; f < kTileTypes; ++f) {
                        dst.players.hand[p][perm_face34(f, perm)] = src.players.hand[p][f];
                    }
                    for (int t = 0; t < kTileTypesWithRed; ++t) {
                        dst.players.hand_with_red[p][perm_tile37(t, perm)] =
                            src.players.hand_with_red[p][t];
                    }
                    const int dc = static_cast<int>(src.players.discard_counts[p]);
                    for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
                        const u16 rv = src.players.river[p][s];
                        const int rt = river_tile(rv);
                        if (rt >= 0) {
                            dst.players.river[p][s] = static_cast<u16>(
                                (rv & static_cast<u16>(~kRiverTileMask)) |
                                (static_cast<u16>(perm_tile37(rt, perm)) & kRiverTileMask)
                            );
                        }
                    }
                    const int mc = static_cast<int>(src.players.meld_counts[p]);
                    for (int m = 0; m < mc && m < kMaxMelds; ++m) {
                        const u16 mw = src.players.melds[p][m];
                        if (!meld_is_empty(mw)) {
                            int act = meld_action(mw);
                            if (is_self_kan_action(act)) {
                                act =
                                    kTileTypesWithRed + perm_face34(act - kTileTypesWithRed, perm);
                            }
                            dst.players.melds[p][m] = meld_make(
                                act,
                                perm_tile37(meld_target_tile(mw), perm),
                                meld_src(mw)
                            );
                        }
                    }
                }
                std::memset(dst.legal_action_mask, 0, sizeof(dst.legal_action_mask));
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    if (src.legal_action_mask[t] != 0U) {
                        dst.legal_action_mask[perm_tile37(t, perm)] = src.legal_action_mask[t];
                    }
                }
                return dst;
            };
            auto encode_ext26 = [&](const State& s, bool pub_view, std::vector<u16>& out_ext) {
                std::vector<u16> tok128(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
                out_ext.assign(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
                std::vector<u16> cf(static_cast<std::size_t>(kTpuCandFeatFloatsV73), 0U);
                std::vector<i8> desc_bk(32U * 16U, 0);
                ShantenOutV71 sh{};
                encode_actor_tokens_v72_fast(
                    pool.tables(),
                    s,
                    pool.rules(),
                    pool.meta(),
                    pub_view,
                    tok128.data(),
                    &sh
                );
                PublicEventV72 ev96[kMaxEventsV73];
                const int ev_len = encode_public_events_v73(s, ev96);
                i8 d_tmp[kNumActionsV71 * 16];
                const int raw_lc =
                    encode_action_descriptors_v71(s, sh.riichi_tenpai_mask, nullptr, d_tmp);
                const int lc = std::min(std::max(raw_lc, 0), 32);
                if (lc > 0) {
                    std::memcpy(desc_bk.data(), d_tmp, static_cast<std::size_t>(lc) * 16U);
                }
                encode_v73_ext_and_cand_feat(
                    pool.tables(),
                    s,
                    pool.rules(),
                    pool.meta(),
                    sh,
                    desc_bk.data(),
                    lc,
                    ev_len,
                    pub_view,
                    out_ext.data(),
                    cf.data()
                );
            };
            auto ext_at26 = [](const std::vector<u16>& ext, int r, int c) -> float {
                return v72_detail::bf16_bits_to_float(
                    ext[static_cast<std::size_t>(r * kTpuTokExtColsV73 + c)]
                );
            };
            auto verify_s3_equiv =
                [&](const State& base_st, bool pub_view, const char* label) -> bool {
                static constexpr int kPerms[6][3] = {
                    {0, 1, 2},
                    {1, 0, 2},
                    {0, 2, 1},
                    {2, 1, 0},
                    {1, 2, 0},
                    {2, 0, 1},
                };
                std::vector<u16> ext_base;
                encode_ext26(base_st, pub_view, ext_base);
                for (int pi = 1; pi < 6; ++pi) {
                    const State ps = permute_state_suits(base_st, kPerms[pi]);
                    std::vector<u16> ext_p;
                    encode_ext26(ps, pub_view, ext_p);
                    for (int f = 0; f < kTileTypes; ++f) {
                        const int pf = perm_face34(f, kPerms[pi]);
                        for (int c = 0; c < kTpuTokExtColsV73; ++c) {
                            const float v_base = ext_at26(ext_base, f, c);
                            const float v_perm = ext_at26(ext_p, pf, c);
                            if (v_base != v_perm) {
                                std::fprintf(
                                    stderr,
                                    "FAIL: TEST 26 S_3 equivariance %s (pub=%d perm=%d f=%d->%d "
                                    "c=%d base=%.6f perm=%.6f)\n",
                                    label,
                                    pub_view ? 1 : 0,
                                    pi,
                                    f,
                                    pf,
                                    c,
                                    static_cast<double>(v_base),
                                    static_cast<double>(v_perm)
                                );
                                return false;
                            }
                        }
                    }
                    for (int r = kTileTypes; r < kTpuTokenCountV72; ++r) {
                        for (int c = 0; c < kTpuTokExtColsV73; ++c) {
                            const float v_base = ext_at26(ext_base, r, c);
                            const float v_perm = ext_at26(ext_p, r, c);
                            if (v_base != v_perm) {
                                std::fprintf(
                                    stderr,
                                    "FAIL: TEST 26 S_3 seat/match invariance %s (pub=%d perm=%d "
                                    "r=%d c=%d base=%.6f perm=%.6f)\n",
                                    label,
                                    pub_view ? 1 : 0,
                                    pi,
                                    r,
                                    c,
                                    static_cast<double>(v_base),
                                    static_cast<double>(v_perm)
                                );
                                return false;
                            }
                        }
                    }
                }
                return true;
            };

            const std::vector<int> hero_tiles = {0, 1, 2, 4, 5, 11, 12, 13, 19, 20, 21, 27, 27, 30};
            auto init_base26 = [&](State& st) {
                reset_state(st);
                st.current_player = 0;
                st.round.dealer = 0;
                st.round.dora_indicators[0] = 27;  // East -> South dora (suit-neutral)
                st.round.next_deck_ix = kDeadWallTiles + 40;
                set_hand26(st, 0, hero_tiles);
                for (int t : hero_tiles) {
                    st.legal_action_mask[t] = 1;
                }
            };

            // 26a. Honor meld (Pon Haku) + tied min suited discards (0 Man, 0 Pin, 4 Sou):
            //      other_suit_ratio = 4/4 >= 0.65 -> flush_s == true; BOTH Man & Pin get flush_d1 > 0
            //      with exact equality and full 6-perm S_3 equivariance (0.0F diff).
            State st_tie{};
            init_base26(st_tie);
            st_tie.players.melds[1][0] = meld_make(kActionPon, 31, 0);  // Pon Haku
            st_tie.players.meld_counts[1] = 1;
            st_tie.players.is_hand_concealed[1] = false;
            const int sou_discs[4] = {18, 20, 24, 26};  // 1s, 3s, 7s, 9s
            for (int s = 0; s < 4; ++s) {
                st_tie.players.river[1][s] = river_pack_discard(sou_discs[s], false, false);
            }
            st_tie.players.discard_counts[1] = 4;

            std::vector<u16> ext_tie;
            encode_ext26(st_tie, false, ext_tie);
            if (ext_at26(ext_tie, 35, 7) != 1.0F || ext_at26(ext_tie, 4, 5) <= 0.0F ||
                ext_at26(ext_tie, 4, 5) != ext_at26(ext_tie, 13, 5) ||
                ext_at26(ext_tie, 22, 5) != 0.0F || ext_at26(ext_tie, 32, 5) <= 0.0F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 26a tied honor-meld flush_d1 failed (sig=%.1f 5m=%.4f 5p=%.4f "
                    "5s=%.4f hatsu=%.4f)\n",
                    static_cast<double>(ext_at26(ext_tie, 35, 7)),
                    static_cast<double>(ext_at26(ext_tie, 4, 5)),
                    static_cast<double>(ext_at26(ext_tie, 13, 5)),
                    static_cast<double>(ext_at26(ext_tie, 22, 5)),
                    static_cast<double>(ext_at26(ext_tie, 32, 5))
                );
                return 1;
            }
            for (int r = 0; r < 9; ++r) {
                if (ext_at26(ext_tie, r, 5) <= 0.0F ||
                    ext_at26(ext_tie, r, 5) != ext_at26(ext_tie, 9 + r, 5) ||
                    ext_at26(ext_tie, 18 + r, 5) != 0.0F) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 26a rank %d tied Man/Pin/Sou flush_d1 failed "
                        "(%.4f/%.4f/%.4f)\n",
                        r,
                        static_cast<double>(ext_at26(ext_tie, r, 5)),
                        static_cast<double>(ext_at26(ext_tie, 9 + r, 5)),
                        static_cast<double>(ext_at26(ext_tie, 18 + r, 5))
                    );
                    return 1;
                }
            }
            if (!verify_s3_equiv(st_tie, false, "26a-tied-honor") ||
                !verify_s3_equiv(st_tie, true, "26a-tied-honor")) {
                return 1;
            }

            // 26a2. 3-way tie: 2 honor melds (Pon Haku + Pon Hatsu), 0 discards -> ALL 3 suits equal > 0.
            State st_tie3{};
            init_base26(st_tie3);
            st_tie3.players.melds[1][0] = meld_make(kActionPon, 31, 0);
            st_tie3.players.melds[1][1] = meld_make(kActionPon, 32, 0);
            st_tie3.players.meld_counts[1] = 2;
            st_tie3.players.is_hand_concealed[1] = false;
            std::vector<u16> ext_tie3;
            encode_ext26(st_tie3, false, ext_tie3);
            if (ext_at26(ext_tie3, 35, 7) != 1.0F || ext_at26(ext_tie3, 4, 5) <= 0.0F ||
                ext_at26(ext_tie3, 4, 5) != ext_at26(ext_tie3, 13, 5) ||
                ext_at26(ext_tie3, 4, 5) != ext_at26(ext_tie3, 22, 5)) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 26a2 3-way tied honor-meld flush_d1 failed (5m=%.4f 5p=%.4f "
                    "5s=%.4f)\n",
                    static_cast<double>(ext_at26(ext_tie3, 4, 5)),
                    static_cast<double>(ext_at26(ext_tie3, 13, 5)),
                    static_cast<double>(ext_at26(ext_tie3, 22, 5))
                );
                return 1;
            }

            // 26b. Strictly unique minimum suit (0 Pin, 2 Man, 4 Sou): ONLY Pin (+ honors) gets > 0.
            State st_uniq{};
            init_base26(st_uniq);
            st_uniq.players.melds[1][0] = meld_make(kActionPon, 31, 0);  // Pon Haku
            st_uniq.players.meld_counts[1] = 1;
            st_uniq.players.is_hand_concealed[1] = false;
            const int uniq_discs[6] = {0, 8, 18, 20, 24, 26};  // 2 Man, 0 Pin, 4 Sou
            for (int s = 0; s < 6; ++s) {
                st_uniq.players.river[1][s] = river_pack_discard(uniq_discs[s], false, false);
            }
            st_uniq.players.discard_counts[1] = 6;

            std::vector<u16> ext_uniq;
            encode_ext26(st_uniq, false, ext_uniq);
            if (ext_at26(ext_uniq, 35, 7) != 1.0F || ext_at26(ext_uniq, 32, 5) <= 0.0F) {
                std::fprintf(stderr, "FAIL: TEST 26b unique-min flush_s / honor check failed!\n");
                return 1;
            }
            for (int r = 0; r < 9; ++r) {
                if (ext_at26(ext_uniq, r, 5) != 0.0F || ext_at26(ext_uniq, 9 + r, 5) <= 0.0F ||
                    ext_at26(ext_uniq, 18 + r, 5) != 0.0F) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 26b rank %d unique-min Pin flush_d1 failed (m=%.4f p=%.4f "
                        "s=%.4f)\n",
                        r,
                        static_cast<double>(ext_at26(ext_uniq, r, 5)),
                        static_cast<double>(ext_at26(ext_uniq, 9 + r, 5)),
                        static_cast<double>(ext_at26(ext_uniq, 18 + r, 5))
                    );
                    return 1;
                }
            }
            if (!verify_s3_equiv(st_uniq, false, "26b-unique-min")) {
                return 1;
            }

            // 26c. Suited 1-meld (Pon 5p, n_suits == 1, no honor meld): ONLY Pin gets flush_d1 == 1.0.
            State st_1s{};
            init_base26(st_1s);
            st_1s.players.melds[1][0] = meld_make(kActionPon, 13, 0);  // Pon 5p
            st_1s.players.meld_counts[1] = 1;
            st_1s.players.is_hand_concealed[1] = false;
            for (int s = 0; s < 4; ++s) {
                st_1s.players.river[1][s] = river_pack_discard(sou_discs[s], false, false);
            }
            st_1s.players.discard_counts[1] = 4;

            std::vector<u16> ext_1s;
            encode_ext26(st_1s, false, ext_1s);
            for (int r = 0; r < 9; ++r) {
                if (ext_at26(ext_1s, r, 5) != 0.0F || ext_at26(ext_1s, 9 + r, 5) != 1.0F ||
                    ext_at26(ext_1s, 18 + r, 5) != 0.0F) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 26c rank %d suited 1-meld flush_d1 failed (m=%.4f p=%.4f "
                        "s=%.4f)\n",
                        r,
                        static_cast<double>(ext_at26(ext_1s, r, 5)),
                        static_cast<double>(ext_at26(ext_1s, 9 + r, 5)),
                        static_cast<double>(ext_at26(ext_1s, 18 + r, 5))
                    );
                    return 1;
                }
            }
            if (ext_at26(ext_1s, 32, 5) != 0.0F ||
                !verify_s3_equiv(st_1s, false, "26c-suited-1meld")) {
                std::fprintf(stderr, "FAIL: TEST 26c suited 1-meld honor/S_3 check failed!\n");
                return 1;
            }

            std::printf(
                "[TEST 26] S_3 suit-equivariance tok_ext flush_d1 OK (2-way & 3-way tied honor "
                "melds "
                "+ all 6 S_3 perms 0.0F diff + unique-min non-tied + suited 1-meld "
                "non-regression)!\n"
            );
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
