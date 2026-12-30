#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool verify_wave9_last_discard_batch_encode(const std::string& tables_dir) {
    // Part 24b & 24c: Batched SafeBayes encoder parity (include_last_disc=false) and full
    // threat-filtered last-discard encoding across K=64 worlds on both wire v6 (v72) and v7 (v73).
    {
        BeliefSearchPool sp_v6(tables_dir, 64, 4, RuleConfig::tenhou_houou(), kWireVersionV72);
        BeliefSearchPool sp_v7(tables_dir, 64, 4, RuleConfig::tenhou_houou(), kWireVersionV73);
        constexpr int G = 5;
        constexpr int K = 64;
        std::array<State, G> roots{};
        std::array<std::array<RiichiSnapSlot, 4>, G> snaps{};
        std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
        std::vector<u8> wv(static_cast<std::size_t>(G * K), 1U);

        auto init_base_state = [](State& st) {
            reset_state(st);
            st.current_player = 0;
            st.round.dealer = 0;
            st.round.round = 1;
            st.round.dora_indicators[0] = 27;
            st.round.last_deck_ix = kDeadWallTiles;
            st.round.next_deck_ix = kDeadWallTiles + 20;
            for (int p = 0; p < kPlayers; ++p) {
                st.round.seat_wind[p] = static_cast<i8>(p);
                st.players.riichi[p] = false;
                st.players.riichi_declared[p] = false;
            }
        };

        // g = 0: 2-meld open discard (opp=1, rel_o=1, mc=2, tsumogiri 27=East, low turn dc=4).
        {
            State pre{};
            init_base_state(pre);
            pre.players.melds[1][0] = meld_make(kActionPon, 31, 1);
            pre.players.melds[1][1] = meld_make(kActionPon, 32, 2);
            pre.players.meld_counts[1] = 2;
            pre.players.is_hand_concealed[1] = false;
            const int r0[3] = {0, 8, 9};
            for (int i = 0; i < 3; ++i) {
                pre.players.river[1][i] = river_pack_discard(r0[i], false, false);
            }
            pre.players.discard_counts[1] = 3;

            State cur = pre;
            cur.players.river[1][3] = river_pack_discard(27, true, false);
            cur.players.discard_counts[1] = 4;
            roots[0] = cur;

            snaps[0][1].state = pre;
            scrub_riichi_snap_state(snaps[0][1].state, 1, 27, true);
            snaps[0][1].valid = hydra3::tpu::kSnapLastDiscard;
            snaps[0][1].d_tile37 = 27U;
            snaps[0][1].is_tsumogiri = 1U;
            snaps[0][1].pad = 0U;

            for (int k = 0; k < K; ++k) {
                u8* dst = worlds.data() + static_cast<std::size_t>(0 * K + k) * 148U + 0U * 37U;
                const int h7[7] = {1, 2, 3, 12, (k % 2 == 0) ? 13 : 35, 14, 18 + (k % 9)};
                for (int t : h7) {
                    ++dst[t];
                }
            }
        }

        // g = 1: Post-Pon last_draw==-1 discard (opp=2, rel_o=2, mc=1, Pon of 5m=4, disc 27=East).
        // Every world holds black 5m (4) or red 5m (34) so kuikae MUST forbid both 4 and 34!
        {
            State pre{};
            init_base_state(pre);
            pre.players.melds[2][0] = meld_make(kActionPon, 4, 1);
            pre.players.meld_counts[2] = 1;
            pre.players.is_hand_concealed[2] = false;
            pre.players.river[2][0] = river_pack_discard(0, false, false);
            pre.players.river[2][1] = river_pack_discard(8, false, false);
            pre.players.discard_counts[2] = 2;
            pre.round.last_draw = -1;
            pre.round.action_history[0][0] = 2;
            pre.round.action_history[1][0] = kActionPon;
            pre.round.action_history[2][0] = -1;
            pre.round.round_step = 1;

            State cur = pre;
            cur.players.river[2][2] = river_pack_discard(27, false, false);
            cur.players.discard_counts[2] = 3;
            roots[1] = cur;

            snaps[1][2].state = pre;
            scrub_riichi_snap_state(snaps[1][2].state, 2, 27, false);
            snaps[1][2].valid = hydra3::tpu::kSnapLastDiscard;
            snaps[1][2].d_tile37 = 27U;
            snaps[1][2].is_tsumogiri = 0U;
            snaps[1][2].pad = hydra3::tpu::kSnapFlagAfterCall;

            for (int k = 0; k < K; ++k) {
                u8* dst = worlds.data() + static_cast<std::size_t>(1 * K + k) * 148U + 1U * 37U;
                const int h10[10] =
                    {0, 1, 2, 12, 13, 14, 24, 25, (k % 2 == 0) ? 4 : 34, 18 + (k % 6)};
                for (int t : h10) {
                    ++dst[t];
                }
            }
        }

        // g = 2: Late concealed tedashi dama push (opp=1, rel_o=1, mc=0, dc=8 >= 8, disc 8=9m).
        {
            State pre{};
            init_base_state(pre);
            pre.players.meld_counts[1] = 0;
            pre.players.is_hand_concealed[1] = true;
            const int r7[7] = {0, 9, 17, 18, 26, 27, 28};
            for (int i = 0; i < 7; ++i) {
                pre.players.river[1][i] = river_pack_discard(r7[i], false, false);
            }
            pre.players.discard_counts[1] = 7;

            State cur = pre;
            cur.players.river[1][7] = river_pack_discard(8, false, false);
            cur.players.discard_counts[1] = 8;
            roots[2] = cur;

            snaps[2][1].state = pre;
            scrub_riichi_snap_state(snaps[2][1].state, 1, 8, false);
            snaps[2][1].valid = hydra3::tpu::kSnapLastDiscard;
            snaps[2][1].d_tile37 = 8U;
            snaps[2][1].is_tsumogiri = 0U;
            snaps[2][1].pad = 0U;

            for (int k = 0; k < K; ++k) {
                u8* dst = worlds.data() + static_cast<std::size_t>(2 * K + k) * 148U + 0U * 37U;
                const int h13[13] =
                    {1, 2, 3, 10, 11, 12, 19, 20, 21, 31, 31, 13 + (k % 4), 22 + ((k / 4) % 4)};
                for (int t : h13) {
                    ++dst[t];
                }
            }
        }

        // g = 3: Filtered-out calm opponents:
        //   opp=1: early concealed tedashi (dc=7 < 8)
        //   opp=2: late concealed tsumogiri (dc=12, tg=1)
        //   opp=3: 1-meld tsumogiri (mc=1, tg=1)
        {
            State cur{};
            init_base_state(cur);
            cur.players.discard_counts[1] = 7;
            cur.players.discard_counts[2] = 12;
            cur.players.melds[3][0] = meld_make(kActionPon, 31, 1);
            cur.players.meld_counts[3] = 1;
            cur.players.is_hand_concealed[3] = false;
            cur.players.discard_counts[3] = 10;
            roots[3] = cur;

            for (int opp = 1; opp <= 3; ++opp) {
                snaps[3][static_cast<std::size_t>(opp)].state = cur;
                const bool tg = (opp != 1);
                scrub_riichi_snap_state(snaps[3][static_cast<std::size_t>(opp)].state, opp, 27, tg);
                snaps[3][static_cast<std::size_t>(opp)].valid = hydra3::tpu::kSnapLastDiscard;
                snaps[3][static_cast<std::size_t>(opp)].d_tile37 = 27U;
                snaps[3][static_cast<std::size_t>(opp)].is_tsumogiri = tg ? 1U : 0U;
                snaps[3][static_cast<std::size_t>(opp)].pad = 0U;
            }
        }

        // g = 4: Post-Chi last_draw==-1 suji-kuikae via action_history fallback (pad==0U!):
        //   opp=3 (rel_o=3, mc=1, kActionChiL on 3=4m -> forbids 3=4m AND 6=7m, disc 27=East).
        {
            State pre{};
            init_base_state(pre);
            pre.players.melds[3][0] = meld_make(kActionChiL, 3, 3);
            pre.players.meld_counts[3] = 1;
            pre.players.is_hand_concealed[3] = false;
            pre.players.river[3][0] = river_pack_discard(0, false, false);
            pre.players.discard_counts[3] = 1;
            pre.round.last_draw = -1;
            pre.round.action_history[0][0] = 3;
            pre.round.action_history[1][0] = kActionChiL;
            pre.round.action_history[2][0] = -1;
            pre.round.round_step = 1;

            State cur = pre;
            cur.players.river[3][1] = river_pack_discard(27, false, false);
            cur.players.discard_counts[3] = 2;
            roots[4] = cur;

            snaps[4][3].state = pre;
            scrub_riichi_snap_state(snaps[4][3].state, 3, 27, false);
            snaps[4][3].valid = hydra3::tpu::kSnapLastDiscard;
            snaps[4][3].d_tile37 = 27U;
            snaps[4][3].is_tsumogiri = 0U;
            snaps[4][3].pad = 0U;  // Exercises action_history post-call fallback!

            for (int k = 0; k < K; ++k) {
                u8* dst = worlds.data() + static_cast<std::size_t>(4 * K + k) * 148U + 2U * 37U;
                const int h10[10] = {0, 1, 2, 3, 6, 12, 13, 14, 24, 18 + (k % 6)};
                for (int t : h10) {
                    ++dst[t];
                }
            }
        }

        // Part 24b: include_last_disc=false strictly ignores valid==2U (0-byte backward parity).
        {
            const auto off_res = encode_safebayes_riichi_batch(
                sp_v6,
                roots.data(),
                G,
                reinterpret_cast<const u8*>(snaps.data()),
                worlds.data(),
                wv.data(),
                K,
                0x24B001ULL,
                false,
                8
            );
            if (off_res.n_items != 0) {
                std::fprintf(
                    stderr,
                    "FAIL[24b]: include_last_disc=false emitted n_items=%d on valid==2U only\n",
                    off_res.n_items
                );
                return false;
            }
            for (int g = 0; g < G; ++g) {
                if (off_res.has_riichi_mask.ptr[g] != 0U) {
                    std::fprintf(
                        stderr,
                        "FAIL[24b]: has_riichi_mask[%d]=%u with include_last_disc=false\n",
                        g,
                        static_cast<unsigned>(off_res.has_riichi_mask.ptr[g])
                    );
                    return false;
                }
            }

            // Mixed Riichi (valid==1U on opp=2) + non-Riichi (valid==2U on opp=1): bit-exact
            // 0-byte parity between snaps_with_v2 and snaps_without_v2 when include_last_disc=false.
            State mix_root = roots[0];
            mix_root.players.riichi[2] = true;
            mix_root.players.meld_counts[2] = 0;
            mix_root.players.is_hand_concealed[2] = true;
            mix_root.players.river[2][0] = river_pack_discard(4, false, true);
            mix_root.players.discard_counts[2] = 1;
            std::array<RiichiSnapSlot, 4> mix_with = snaps[0];
            State pre_r{};
            init_base_state(pre_r);
            mix_with[2].state = pre_r;
            scrub_riichi_snap_state(mix_with[2].state, 2, 4, false);
            mix_with[2].valid = hydra3::tpu::kSnapRiichi;
            mix_with[2].d_tile37 = 4U;
            mix_with[2].is_tsumogiri = 0U;
            auto mix_no_v2 = mix_with;
            mix_no_v2[1] = RiichiSnapSlot{};

            std::vector<u8> w_mix(static_cast<std::size_t>(K) * 148U, 0U);
            const int ha[13] = {0, 1, 2, 12, 13, 14, 15, 16, 28, 28, 28, 26, 26};
            for (int k = 0; k < K; ++k) {
                u8* z1 = w_mix.data() + static_cast<std::size_t>(k) * 148U + 1U * 37U;
                for (int t : ha) {
                    ++z1[t];
                }
            }
            const auto r_with = encode_safebayes_riichi_batch(
                sp_v6,
                &mix_root,
                1,
                reinterpret_cast<const u8*>(mix_with.data()),
                w_mix.data(),
                wv.data(),
                K,
                0x24B002ULL,
                false,
                8
            );
            const auto r_without = encode_safebayes_riichi_batch(
                sp_v6,
                &mix_root,
                1,
                reinterpret_cast<const u8*>(mix_no_v2.data()),
                w_mix.data(),
                wv.data(),
                K,
                0x24B002ULL,
                false,
                8
            );
            if (r_with.n_items != K || r_without.n_items != K ||
                r_with.has_riichi_mask.ptr[0] != 2U || r_without.has_riichi_mask.ptr[0] != 2U ||
                std::memcmp(
                    r_with.tok_pad128_u16.ptr,
                    r_without.tok_pad128_u16.ptr,
                    r_with.tok_pad128_u16.count * sizeof(u16)
                ) != 0 ||
                std::memcmp(
                    r_with.events_u32.ptr,
                    r_without.events_u32.ptr,
                    r_with.events_u32.count * sizeof(u32)
                ) != 0 ||
                std::memcmp(r_with.desc_bk.ptr, r_without.desc_bk.ptr, r_with.desc_bk.count) != 0 ||
                std::memcmp(
                    r_with.target_c_idx.ptr,
                    r_without.target_c_idx.ptr,
                    r_with.target_c_idx.count * sizeof(i32)
                ) != 0 ||
                std::memcmp(
                    r_with.post_tR_furiten_pen.ptr,
                    r_without.post_tR_furiten_pen.ptr,
                    r_with.post_tR_furiten_pen.count * sizeof(float)
                ) != 0) {
                std::fprintf(stderr, "FAIL[24b]: include_last_disc=false broke 0-byte parity\n");
                return false;
            }
        }

        // Part 24c: include_last_disc=true encodes g in {0, 1, 2, 4} (4 * 64 = 256 items) and
        // skips g == 3 on both wire v6 (v72) and wire v7 (v73).
        auto verify_last_disc_batch = [&](BeliefSearchPool& sp_cur, const char* tag) -> bool {
            const auto res = encode_safebayes_riichi_batch(
                sp_cur,
                roots.data(),
                G,
                reinterpret_cast<const u8*>(snaps.data()),
                worlds.data(),
                wv.data(),
                K,
                0x24C001ULL,
                true,
                8
            );
            if (res.n_items != 4 * K || res.has_riichi_mask.ptr[0] != 1U ||
                res.has_riichi_mask.ptr[1] != 2U || res.has_riichi_mask.ptr[2] != 1U ||
                res.has_riichi_mask.ptr[3] != 0U || res.has_riichi_mask.ptr[4] != 4U) {
                std::fprintf(
                    stderr,
                    "FAIL[24c-%s]: n_items=%d masks=[%u,%u,%u,%u,%u]\n",
                    tag,
                    res.n_items,
                    static_cast<unsigned>(res.has_riichi_mask.ptr[0]),
                    static_cast<unsigned>(res.has_riichi_mask.ptr[1]),
                    static_cast<unsigned>(res.has_riichi_mask.ptr[2]),
                    static_cast<unsigned>(res.has_riichi_mask.ptr[3]),
                    static_cast<unsigned>(res.has_riichi_mask.ptr[4])
                );
                return false;
            }
            std::array<int, G> g_cnt{};
            for (int idx = 0; idx < res.n_items; ++idx) {
                const auto iu = static_cast<std::size_t>(idx);
                const int g = res.item_g.ptr[iu];
                const int ci = res.target_c_idx.ptr[iu];
                const int lc = res.legal_counts.ptr[iu];
                if (g < 0 || g >= G || g == 3 || ci < 0 || ci >= lc) {
                    std::fprintf(
                        stderr,
                        "FAIL[24c-%s]: idx=%d g=%d ci=%d lc=%d\n",
                        tag,
                        idx,
                        g,
                        ci,
                        lc
                    );
                    return false;
                }
                ++g_cnt[static_cast<std::size_t>(g)];
                const i8* db = res.desc_bk.ptr + iu * 32U * 16U;
                const int got_act =
                    static_cast<int>(static_cast<u8>(db[static_cast<std::size_t>(ci) * 16U]));
                int exp_act = -1;
                if (g == 0) {
                    exp_act = kActionTsumogiri;
                } else if (g == 1 || g == 4) {
                    exp_act = 27;
                } else if (g == 2) {
                    exp_act = 8;
                }
                if (got_act != exp_act || is_fused_riichi_action(got_act)) {
                    std::fprintf(
                        stderr,
                        "FAIL[24c-%s]: g=%d idx=%d got_act=%d exp=%d\n",
                        tag,
                        g,
                        idx,
                        got_act,
                        exp_act
                    );
                    return false;
                }
                if (g == 1 || g == 4) {
                    for (int c = 0; c < lc; ++c) {
                        const int a = static_cast<int>(
                            static_cast<u8>(db[static_cast<std::size_t>(c) * 16U])
                        );
                        if (a == kActionTsumogiri || a == kActionTsumo ||
                            is_fused_riichi_action(a)) {
                            std::fprintf(
                                stderr,
                                "FAIL[24c-%s]: post-call g=%d allowed illegal act=%d\n",
                                tag,
                                g,
                                a
                            );
                            return false;
                        }
                        if (g == 1 && (a == 4 || a == 34)) {
                            std::fprintf(
                                stderr,
                                "FAIL[24c-%s]: post-Pon g=1 leaked kuikae tile=%d\n",
                                tag,
                                a
                            );
                            return false;
                        }
                        if (g == 4 && (a == 3 || a == 6)) {
                            std::fprintf(
                                stderr,
                                "FAIL[24c-%s]: post-Chi g=4 leaked suji-kuikae tile=%d\n",
                                tag,
                                a
                            );
                            return false;
                        }
                    }
                }
            }
            if (g_cnt[0] != K || g_cnt[1] != K || g_cnt[2] != K || g_cnt[3] != 0 || g_cnt[4] != K) {
                std::fprintf(stderr, "FAIL[24c-%s]: per-game item counts mismatch\n", tag);
                return false;
            }
            for (int gk = 0; gk < G * K; ++gk) {
                if (!approx(res.post_tR_furiten_pen.ptr[gk], 0.0F)) {
                    std::fprintf(
                        stderr,
                        "FAIL[24c-%s]: non-Riichi game got nonzero post_tR_furiten_pen=%.2f\n",
                        tag,
                        res.post_tR_furiten_pen.ptr[gk]
                    );
                    return false;
                }
            }
            if (sp_cur.wire_version() >= kWireVersionV73) {
                if (res.tok_ext_u16.count !=
                        static_cast<std::size_t>(res.n_items) *
                            static_cast<std::size_t>(kTpuTokExtFloatsV73) ||
                    res.cand_feat_u16.count !=
                        static_cast<std::size_t>(res.n_items) *
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73)) {
                    std::fprintf(stderr, "FAIL[24c-%s]: v73 ext/cand_feat size mismatch\n", tag);
                    return false;
                }
            }
            return true;
        };

        if (!verify_last_disc_batch(sp_v6, "v72") || !verify_last_disc_batch(sp_v7, "v73")) {
            return false;
        }

        // Verify last_disc_min_turn=9 excludes g=2 (dc=8 < 9) cleanly.
        const auto res_min9 = encode_safebayes_riichi_batch(
            sp_v6,
            roots.data(),
            G,
            reinterpret_cast<const u8*>(snaps.data()),
            worlds.data(),
            wv.data(),
            K,
            0x24C009ULL,
            true,
            9
        );
        if (res_min9.n_items != 3 * K || res_min9.has_riichi_mask.ptr[2] != 0U) {
            std::fprintf(
                stderr,
                "FAIL[24c]: last_disc_min_turn=9 did not filter dc=8 (n=%d mask2=%u)\n",
                res_min9.n_items,
                static_cast<unsigned>(res_min9.has_riichi_mask.ptr[2])
            );
            return false;
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
