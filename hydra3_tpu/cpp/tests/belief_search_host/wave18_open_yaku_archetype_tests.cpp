#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool verify_wave18_open_yaku_archetypes(
    const std::string& tables_dir,
    BeliefSearchPool& sp,
    const Tables& tb,
    const RuleConfig& rules,
    std::vector<State>& arch_states,
    int& total_checked,
    int& con_red5_hits,
    int& con_5m_hands,
    int& raw_red5_hits
) {
    (void)tables_dir;
    static constexpr i8 kZeroDora[kTileTypes] = {};

    // Part 28a: 10-template open-hand + Dama constructive tenpai across 7 archetypes:
    //   0: mc=1 exposed Yakuhai (Haku Pon, Case 0 guaranteed_yaku)
    //   1: mc=1 open Tanyao (234m Chi)
    //   2: mc=2 Honitsu/Chinitsu (123m Chi + 555m Pon)
    //   3: mc=2 Toitoi (111p Pon + 999s Pon)
    //   4: mc=2 mixed-suit 123m + 567p (HiddenYakuhai / Atodzuke / Ittsuu / Sanshoku)
    //   5: mc=4 naked tanki rc_o=1 (4 Tanyao Chis: 234m + 345p + 456s + 678m)
    //   6: mc=0 concealed Dama (rc_o=13, is_concealed=true, riichi=false)
    struct ArchSpec {
        const char* name = nullptr;
        int n_melds = 0;
        u16 melds[4] = {};
        bool expect_guaranteed = false;
    };

    const ArchSpec archs[7] = {
        {"mc1-yakuhai",
         1,
         {meld_make(kActionPon, 31, 1), kEmptyMeld, kEmptyMeld, kEmptyMeld},
         true},
        {"mc1-tanyao",
         1,
         {meld_make(kActionChiL, 1, 3), kEmptyMeld, kEmptyMeld, kEmptyMeld},
         false},
        {"mc2-flush",
         2,
         {meld_make(kActionChiL, 0, 3), meld_make(kActionPon, 4, 1), kEmptyMeld, kEmptyMeld},
         false},
        {"mc2-toitoi",
         2,
         {meld_make(kActionPon, 9, 1), meld_make(kActionPon, 26, 2), kEmptyMeld, kEmptyMeld},
         false},
        {"mc2-mixed",
         2,
         {meld_make(kActionChiL, 0, 3), meld_make(kActionChiL, 13, 3), kEmptyMeld, kEmptyMeld},
         false},
        {"mc4-tanki",
         4,
         {meld_make(kActionChiL, 1, 3),
          meld_make(kActionChiL, 11, 3),
          meld_make(kActionChiL, 21, 3),
          meld_make(kActionChiL, 5, 3)},
         false},
        {"mc0-dama", 0, {kEmptyMeld, kEmptyMeld, kEmptyMeld, kEmptyMeld}, false},
    };

    const int hero13[13] = {2, 6, 7, 11, 15, 16, 20, 24, 25, 27, 28, 29, 30};

    std::vector<float> b1_arch(7U * 148U, 0.25F);

    std::vector<float> b2_arch(7U * 102U, 0.0F);

    for (int a = 0; a < 7; ++a) {
        State st{};
        reset_state(st);
        st.current_player = 0;
        st.round.round = 0;
        for (int p = 0; p < 4; ++p) {
            st.round.seat_wind[p] = static_cast<i8>(p);
        }
        st.round.dora_indicators[0] = 30;
        for (int t : hero13) {
            ++st.players.hand_with_red[0][t];
            ++st.players.hand[0][to_tile_type(t)];
        }
        st.players.meld_counts[1] = static_cast<i8>(archs[a].n_melds);
        st.players.is_hand_concealed[1] = (archs[a].n_melds == 0);
        for (int mi = 0; mi < archs[a].n_melds; ++mi) {
            st.players.melds[1][mi] = archs[a].melds[mi];
        }
        // Single river discard (8p = face 16) on Opp 0 to actively verify 0% furiten.
        st.players.river[1][0] = river_pack_discard(16, false, false);
        st.players.discard_counts[1] = 1;
        arch_states[static_cast<std::size_t>(a)] = st;

        // NWM B2 row summing to 1.0F on Opp 0 so every world exercises constructive tenpai.
        float* b2_row0 = b2_arch.data() + static_cast<std::size_t>(a) * 102U;
        for (int f = 0; f < 34; ++f) {
            b2_row0[f] = 1.0F / 34.0F;
        }
    }

    constexpr int K_arch = 64;

    for (int a = 0; a < 7; ++a) {
        const State& st = arch_states[static_cast<std::size_t>(a)];
        belief_detail::BeliefGameMeta meta{};
        belief_detail::build_belief_game_meta(st, rules, nullptr, nullptr, meta);
        if (meta.opp_yaku[0].guaranteed_yaku != archs[a].expect_guaranteed) {
            std::fprintf(
                stderr,
                "FAIL[28a-%s]: guaranteed_yaku=%d expected=%d\n",
                archs[a].name,
                meta.opp_yaku[0].guaranteed_yaku ? 1 : 0,
                archs[a].expect_guaranteed ? 1 : 0
            );
            return false;
        }
        const float* b1_g = b1_arch.data() + static_cast<std::size_t>(a) * 148U;
        const float* b2_g = b2_arch.data() + static_cast<std::size_t>(a) * 102U;
        for (int kw = 0; kw < K_arch; ++kw) {
            u8 w4[4][37] = {};
            i8 sw3[3] = {-1, -1, -1};
            belief_detail::sample_one_conserved_world_raw(
                meta,
                b1_g,
                b2_g,
                0x28A0001ULL + static_cast<u64>(a) * 97ULL,
                kw,
                false,
                1.0F,
                0.0F,
                w4,
                sw3,
                &tb,
                true,
                true,
                &st,
                &rules
            );
            if (!belief_detail::check_world_conserved(w4, meta.unseen_37, meta.zone_sz)) {
                std::fprintf(stderr, "FAIL[28a-%s]: conservation kw=%d\n", archs[a].name, kw);
                return false;
            }
            const u64 cw = belief_detail::seat_tenpai_mask(tb, w4[0]);
            if (cw == 0ULL) {
                std::fprintf(stderr, "FAIL[28a-%s]: not tenpai kw=%d\n", archs[a].name, kw);
                return false;
            }
            if ((cw & meta.genb[0]) != 0ULL) {
                std::fprintf(
                    stderr,
                    "FAIL[28a-%s]: furiten wait cw=0x%llx genb=0x%llx kw=%d\n",
                    archs[a].name,
                    static_cast<unsigned long long>(cw),
                    static_cast<unsigned long long>(meta.genb[0]),
                    kw
                );
                return false;
            }
            i8 h37[kTileTypesWithRed] = {};
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                h37[t] = static_cast<i8>(w4[0][t]);
            }
            bool has_legal_yaku = false;
            for (u64 wm = cw; wm != 0ULL; wm &= wm - 1ULL) {
                const int wf = std::countr_zero(wm);
                if (belief_detail::eval_seat_yaku(tb, rules, st, 1, h37, wf, true, kZeroDora)
                        .has_yaku) {
                    has_legal_yaku = true;
                    break;
                }
            }
            if (!has_legal_yaku) {
                std::fprintf(
                    stderr,
                    "FAIL[28a-%s]: no legal MahCu yaku kw=%d\n",
                    archs[a].name,
                    kw
                );
                return false;
            }
            ++total_checked;
        }
    }

    // Batch API end-to-end check on all 7 archetypes with constructive_tenpai=true & b2_is_nwm=true.
    {
        SampleWorldsBatchOpts opts_b{};
        opts_b.seed = 0x28B0001ULL;
        opts_b.defensive_count = 0;
        opts_b.constructive_tenpai = true;
        opts_b.b2_is_nwm = true;
        const SampleWorldsBatchResult res_b = sample_conserved_worlds_b1_b2_batch(
            sp,
            arch_states.data(),
            7,
            b1_arch.data(),
            b2_arch.data(),
            16,
            opts_b
        );
        for (int g = 0; g < 7; ++g) {
            int exp_u[37];
            int exp_z[4];
            for (int t = 0; t < 37; ++t) {
                exp_u[t] = res_b.unseen_37.ptr[g * 37 + t];
            }
            for (int z = 0; z < 4; ++z) {
                exp_z[z] = res_b.zone_sz.ptr[g * 4 + z];
            }
            for (int k = 0; k < 16; ++k) {
                u8 w4[4][37];
                std::memcpy(
                    w4,
                    res_b.worlds_4x37.ptr + static_cast<std::size_t>(g * 16 + k) * 148U,
                    148U
                );
                if (!belief_detail::check_world_conserved(w4, exp_u, exp_z) ||
                    belief_detail::seat_tenpai_mask(tb, w4[0]) == 0ULL) {
                    std::fprintf(stderr, "FAIL[28a-batch]: g=%d k=%d\n", g, k);
                    return false;
                }
            }
        }
    }

    {
        int ru_base[37] = {};
        for (int f = 0; f < 34; ++f) {
            ru_base[f] = 3;
        }
        ru_base[4] = 3;
        ru_base[34] = 1;
        ru_base[13] = 3;
        ru_base[35] = 1;
        ru_base[22] = 3;
        ru_base[36] = 1;
        float wb1_r[37];
        std::fill_n(wb1_r, 37, 1.0F);
        wb1_r[34] = 100.0F;  // 100x higher B1 weight on red 5m than black 5m.
        float wp_u[34];
        std::fill_n(wp_u, 34, 1.0F / 34.0F);
        belief_detail::ConstructiveFilter flt_5m{};
        flt_5m.forced_cnt[3] = 1U;
        flt_5m.forced_cnt[4] = 1U;
        flt_5m.forced_cnt[5] = 1U;
        u64 rng = 0x28C12345ULL;
        for (int i = 0; i < 200; ++i) {
            int ru_loc[37];
            std::memcpy(ru_loc, ru_base, sizeof(ru_loc));
            u8 w_o[37] = {};
            int wf = -1;
            if (belief_detail::sample_constructive_tenpai_hand(
                    &tb,
                    13,
                    0ULL,
                    wb1_r,
                    wp_u,
                    ru_loc,
                    w_o,
                    rng,
                    wf,
                    flt_5m
                )) {
                if (w_o[4] + w_o[34] > 0U) {
                    ++con_5m_hands;
                    if (w_o[34] > 0U) {
                        ++con_red5_hits;
                    }
                }
            }
        }
        if (con_5m_hands < 180 || con_red5_hits * 10 < con_5m_hands * 8) {
            std::fprintf(
                stderr,
                "FAIL[28b-con]: red 5m B1 weighting too weak (%d/%d)\n",
                con_red5_hits,
                con_5m_hands
            );
            return false;
        }
    }

    {
        belief_detail::BeliefGameMeta meta_r5{};
        meta_r5.unseen_37[4] = 3;
        meta_r5.unseen_37[34] = 1;
        meta_r5.unseen_37[0] = 4;
        meta_r5.zone_sz[0] = 1;
        meta_r5.zone_sz[1] = 0;
        meta_r5.zone_sz[2] = 0;
        meta_r5.zone_sz[3] = 7;
        meta_r5.riichi_mask = 1;
        float b1_r5[4 * 37];
        std::fill_n(b1_r5, 4 * 37, 0.01F);
        b1_r5[34] = 1.0F;  // 100x higher than b1_r5[4] = 0.01F.
        float b2_r5[3 * 34] = {};
        b2_r5[4] = 1.0F;
        for (int kw = 0; kw < 200; ++kw) {
            u8 w4[4][37] = {};
            belief_detail::sample_one_conserved_world_raw(
                meta_r5,
                b1_r5,
                b2_r5,
                0x28D777ULL,
                kw,
                false,
                1.0F,
                0.0F,
                w4,
                nullptr,
                &tb,
                false,
                true
            );
            if (!belief_detail::check_world_conserved(w4, meta_r5.unseen_37, meta_r5.zone_sz)) {
                std::fprintf(stderr, "FAIL[28b-raw]: conservation kw=%d\n", kw);
                return false;
            }
            if (w4[0][34] == 1U) {
                ++raw_red5_hits;
            }
        }
        if (raw_red5_hits < 170) {
            std::fprintf(
                stderr,
                "FAIL[28b-raw]: take_f red 5m B1 weighting too weak (%d/200)\n",
                raw_red5_hits
            );
            return false;
        }
    }

    // Part 28c: 0-byte legacy parity when constructive_tenpai == false.
    {
        for (int a = 0; a < 7; ++a) {
            const State& st = arch_states[static_cast<std::size_t>(a)];
            belief_detail::BeliefGameMeta meta{};
            belief_detail::build_belief_game_meta(st, rules, nullptr, nullptr, meta);
            const float* b2_g = b2_arch.data() + static_cast<std::size_t>(a) * 102U;
            for (int kw = 0; kw < 16; ++kw) {
                u8 w_null[4][37] = {};
                u8 w_root[4][37] = {};
                belief_detail::sample_one_conserved_world_raw(
                    meta,
                    nullptr,
                    b2_g,
                    0x28E555ULL + static_cast<u64>(a),
                    kw,
                    false,
                    1.0F,
                    0.0F,
                    w_null,
                    nullptr,
                    &tb,
                    false,
                    false,
                    nullptr,
                    nullptr
                );
                belief_detail::sample_one_conserved_world_raw(
                    meta,
                    nullptr,
                    b2_g,
                    0x28E555ULL + static_cast<u64>(a),
                    kw,
                    false,
                    1.0F,
                    0.0F,
                    w_root,
                    nullptr,
                    &tb,
                    false,
                    false,
                    &st,
                    &rules
                );
                if (std::memcmp(w_null, w_root, sizeof(w_null)) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[28c]: constructive_tenpai=false parity drift arch=%d kw=%d\n",
                        a,
                        kw
                    );
                    return false;
                }
            }
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
