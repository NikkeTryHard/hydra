#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_wave7_constructive_tenpai_gumbel_and_temp_furiten(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 64, 4);

    const Tables& tb = sp.tables();

    const RuleConfig& rules = sp.rules();

    // Part 23a: Constructive direct tenpai sampling on live Riichi states.
    // Advance real games preferring fused Riichi discards so we collect G=4 genuine Riichi roots.
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 20262301ULL, 0, 16, true);

    pool.reset_cohort(0, false, true);

    std::vector<State> live_roots;

    std::vector<i32> step_acts(32, 0);

    for (int step = 0; step < 260 && live_roots.size() < 4U; ++step) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const State& st = pool.state(0, g);
            if (!st.terminated && st.round.target < 0 && live_roots.size() < 4U) {
                const int hero = static_cast<int>(st.current_player) & 3;
                bool has_opp_riichi = false;
                for (int o = 1; o <= 3; ++o) {
                    if (st.players.riichi[(hero + o) & 3]) {
                        has_opp_riichi = true;
                        break;
                    }
                }
                if (has_opp_riichi) {
                    bool dup = false;
                    for (const State& prev : live_roots) {
                        if (prev.step_count == st.step_count &&
                            prev.current_player == st.current_player &&
                            prev.round.next_deck_ix == st.round.next_deck_ix) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        live_roots.push_back(st);
                    }
                }
            }
            const int lc = bf.legal_counts.ptr[g];
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            i32 pick = (lc > 0) ? aids[(step + g) % lc] : 0;
            int pass_a = -1;
            bool forced = false;
            for (int c = 0; c < lc && c < 32; ++c) {
                if (is_fused_riichi_action(aids[c])) {
                    pick = aids[c];
                    forced = true;
                    break;
                }
                if (aids[c] == kActionPass) {
                    pass_a = aids[c];
                }
            }
            if (!forced && pass_a >= 0) {
                pick = pass_a;
                forced = true;
            }
            if (!forced && lc > 0) {
                const int p = static_cast<int>(st.current_player) & 3;
                int best_sh = 99;
                for (int c = 0; c < lc && c < 32; ++c) {
                    const int a = aids[c];
                    const int dt = (a == kActionTsumogiri) ? static_cast<int>(st.round.last_draw)
                                                           : (is_discard_action(a) ? a : -1);
                    if (dt < 0 || dt >= kTileTypesWithRed) {
                        continue;
                    }
                    i32 h34[kTileTypes];
                    for (int f = 0; f < kTileTypes; ++f) {
                        h34[f] = static_cast<i32>(st.players.hand[p][f]);
                    }
                    const int face = to_tile_type(dt);
                    if (h34[face] <= 0) {
                        continue;
                    }
                    --h34[face];
                    const int sh = shanten_normal(tb, h34);
                    if (sh < best_sh) {
                        best_sh = sh;
                        pick = a;
                    }
                }
            }
            step_acts[static_cast<std::size_t>(g)] = pick;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    if (live_roots.empty()) {
        std::fprintf(stderr, "FAIL[23a]: failed to collect live Riichi states\n");
        return false;
    }

    const int G = static_cast<int>(live_roots.size());

    constexpr int K = 64;

    std::vector<float> b1_g(static_cast<std::size_t>(G) * 148U, 0.25F);

    std::vector<float> b2_g(static_cast<std::size_t>(G) * 102U, 0.03F);

    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        for (int t = 0; t < 148; ++t) {
            b1_g[gu * 148U + static_cast<std::size_t>(t)] =
                0.15F + 0.08F * static_cast<float>((t * 3 + g) % 9);
        }
        for (int o = 0; o < 3; ++o) {
            float* row = b2_g.data() + gu * 102U + static_cast<std::size_t>(o) * 34U;
            for (int f = 0; f < 34; ++f) {
                row[f] = 0.02F + 0.04F * static_cast<float>((f * 5 + o * 7 + g) % 8);
            }
        }
    }

    SampleWorldsBatchOpts opts_leg{};

    opts_leg.seed = 0x23A0001ULL;

    opts_leg.defensive_count = 8;

    opts_leg.constructive_tenpai = false;

    const SampleWorldsBatchResult res_leg = sample_conserved_worlds_b1_b2_batch(
        sp,
        live_roots.data(),
        G,
        b1_g.data(),
        b2_g.data(),
        K,
        opts_leg
    );

    SampleWorldsBatchOpts opts_con = opts_leg;

    opts_con.constructive_tenpai = true;

    const SampleWorldsBatchResult res_con = sample_conserved_worlds_b1_b2_batch(
        sp,
        live_roots.data(),
        G,
        b1_g.data(),
        b2_g.data(),
        K,
        opts_con
    );

    const double total_gk = static_cast<double>(G * K);

    const double con_raw_tenpai_rate =
        1.0 - static_cast<double>(res_con.raw_riichi_invalid) / total_gk;

    const double leg_raw_tenpai_rate =
        1.0 - static_cast<double>(res_leg.raw_riichi_invalid) / total_gk;

    if (con_raw_tenpai_rate < 0.95 || res_con.raw_riichi_invalid >= res_leg.raw_riichi_invalid) {
        std::fprintf(
            stderr,
            "FAIL[23a]: constructive raw tenpai rate too low (con=%.3f inv=%lld vs leg=%.3f "
            "inv=%lld)\n",
            con_raw_tenpai_rate,
            static_cast<long long>(res_con.raw_riichi_invalid),
            leg_raw_tenpai_rate,
            static_cast<long long>(res_leg.raw_riichi_invalid)
        );
        return false;
    }

    // Verify 100% conservation across all G*K batch worlds + direct raw constructive checks
    // (before repair) for 0 furiten violations and genuine wait diversity on live_roots[0].
    for (int g = 0; g < G; ++g) {
        int exp_u[37];
        int exp_z[4];
        for (int t = 0; t < 37; ++t) {
            exp_u[t] = res_con.unseen_37.ptr[g * 37 + t];
        }
        for (int z = 0; z < 4; ++z) {
            exp_z[z] = res_con.zone_sz.ptr[g * 4 + z];
        }
        for (int k = 0; k < K; ++k) {
            u8 w4[4][37];
            std::memcpy(
                w4,
                res_con.worlds_4x37.ptr + static_cast<std::size_t>(g * K + k) * 148U,
                148U
            );
            if (!belief_detail::check_world_conserved(w4, exp_u, exp_z)) {
                std::fprintf(
                    stderr,
                    "FAIL[23a]: constructive batch conservation g=%d k=%d\n",
                    g,
                    k
                );
                return false;
            }
        }
    }

    belief_detail::BeliefGameMeta meta0{};

    belief_detail::build_belief_game_meta(live_roots[0], rules, nullptr, b1_g.data(), meta0);

    int r_seat = -1;

    for (int o = 0; o < 3; ++o) {
        if (((meta0.riichi_mask >> o) & 1) != 0) {
            r_seat = o;
            break;
        }
    }

    if (r_seat < 0) {
        std::fprintf(stderr, "FAIL[23a]: live_roots[0] has no Riichi opponent\n");
        return false;
    }

    int raw_tenpai_cnt = 0;

    int raw_furiten_cnt = 0;

    int wait_face_hits[34] = {};

    int wait_total_hits = 0;

    for (int kw = 0; kw < K; ++kw) {
        u8 w4[4][37] = {};
        i8 sw3[3] = {-1, -1, -1};
        belief_detail::sample_one_conserved_world_raw(
            meta0,
            b1_g.data(),
            b2_g.data(),
            0x23A1234ULL,
            kw,
            kw >= K - 8,
            1.0F / 1.35F,
            0.0F,
            w4,
            sw3,
            &tb,
            true
        );
        if (!belief_detail::check_world_conserved(w4, meta0.unseen_37, meta0.zone_sz)) {
            std::fprintf(stderr, "FAIL[23a]: direct raw constructive conservation kw=%d\n", kw);
            return false;
        }
        const u64 cw = belief_detail::seat_tenpai_mask(tb, w4[r_seat]);
        if (cw != 0ULL) {
            ++raw_tenpai_cnt;
            if ((cw & meta0.genb[r_seat]) != 0ULL) {
                ++raw_furiten_cnt;
            }
            for (u64 wm = cw; wm != 0ULL; wm &= wm - 1ULL) {
                ++wait_face_hits[std::countr_zero(wm)];
                ++wait_total_hits;
            }
        }
    }

    int unique_con_waits = 0;

    double con_entropy = 0.0;

    for (int f = 0; f < 34; ++f) {
        if (wait_face_hits[f] > 0) {
            ++unique_con_waits;
            const double p =
                static_cast<double>(wait_face_hits[f]) / static_cast<double>(wait_total_hits);
            con_entropy -= p * std::log(p);
        }
    }

    if (raw_tenpai_cnt < 61 || raw_furiten_cnt != 0 || unique_con_waits < 4 || con_entropy < 1.0) {
        std::fprintf(
            stderr,
            "FAIL[23a]: direct raw constructive check failed (tenpai=%d/%d furiten=%d "
            "uniq_waits=%d H=%.3f)\n",
            raw_tenpai_cnt,
            K,
            raw_furiten_cnt,
            unique_con_waits,
            con_entropy
        );
        return false;
    }

    // Verify single-state API sample_conserved_worlds_b1_b2(..., constructive_tenpai=true).
    const SampledWorldsResult sw_single = sample_conserved_worlds_b1_b2(
        tb,
        live_roots[0],
        b1_g.data(),
        b2_g.data(),
        K,
        0x23A999ULL,
        1.35F,
        8,
        rules,
        true,
        0.0F,
        true
    );

    if (!check_conservation_and_riichi(tb, live_roots[0], sw_single)) {
        std::fprintf(stderr, "FAIL[23a]: single-state constructive conservation/riichi failed\n");
        return false;
    }
    if (!verify_wave7_gumbel_and_temporary_furiten(tb, rules, K)) {
        return false;
    }

    std::printf(
        "[TEST 23] Wave-7 constructive tenpai (raw=%.1f%% vs legacy=%.1f%%, 0 furiten, "
        "uniq_waits=%d, H=%.2f) + Gumbel repair diversity + non-Riichi same-cycle temp furiten "
        "OK\n",
        100.0 * con_raw_tenpai_rate,
        100.0 * leg_raw_tenpai_rate,
        unique_con_waits,
        con_entropy
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
