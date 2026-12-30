#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool verify_wave18_wave24_speed_kernels(
    BeliefSearchPool& sp,
    const Tables& tb,
    const RuleConfig& rules,
    const std::vector<State>& arch_states,
    int& parity_worlds_checked,
    int& non_riichi_cmask_hits
) {
    (void)sp;
    {
        int ru_w[37] = {};
        int tot_w = 0;
        for (int t = 0; t < 34; ++t) {
            ru_w[t] = (t % 5);
            tot_w += ru_w[t];
        }
        ru_w[34] = 1;
        ru_w[35] = 0;
        ru_w[36] = 1;
        tot_w += 2;
        const int rc_wall[4] = {0, 0, 0, tot_w};
        float w_adv[4][37] = {};
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                w_adv[z][t] = 0.25F;
            }
        }
        w_adv[3][0] = 0.0F;
        w_adv[3][1] = std::numeric_limits<float>::quiet_NaN();
        w_adv[3][2] = std::numeric_limits<float>::infinity();
        w_adv[3][3] = -std::numeric_limits<float>::infinity();
        w_adv[3][4] = -1.0F;
        w_adv[3][34] = 1.0e-20F;
        float q_wall[4][37] = {};
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                q_wall[z][t] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        belief_detail::sinkhorn_6_4x37(ru_w, rc_wall, w_adv, q_wall);
        float wall_rsum = 0.0F;
        for (int t = 0; t < 37; ++t) {
            float csum = 0.0F;
            for (int z = 0; z < 4; ++z) {
                if (!std::isfinite(q_wall[z][t])) {
                    std::fprintf(stderr, "FAIL[28e-sk]: non-finite q[%d][%d]\n", z, t);
                    return false;
                }
                if (z < 3 && q_wall[z][t] != 0.0F) {
                    std::fprintf(
                        stderr,
                        "FAIL[28e-sk]: expected q[%d][%d]==0, got %.6f\n",
                        z,
                        t,
                        q_wall[z][t]
                    );
                    return false;
                }
                csum += q_wall[z][t];
            }
            const float exp_t = static_cast<float>(ru_w[t]);
            if (q_wall[3][t] != exp_t || csum != exp_t) {
                std::fprintf(
                    stderr,
                    "FAIL[28e-sk]: wall alloc mismatch t=%d q3=%.6f csum=%.6f exp=%.6f\n",
                    t,
                    q_wall[3][t],
                    csum,
                    exp_t
                );
                return false;
            }
            wall_rsum += q_wall[3][t];
        }
        if (wall_rsum != static_cast<float>(rc_wall[3])) {
            std::fprintf(stderr, "FAIL[28e-sk]: wall row sum=%.6f exp=%d\n", wall_rsum, rc_wall[3]);
            return false;
        }

        const int rc_zero[4] = {0, 0, 0, 0};
        float q_zero[4][37] = {};
        q_zero[3][1] = std::numeric_limits<float>::quiet_NaN();
        belief_detail::sinkhorn_6_4x37(ru_w, rc_zero, w_adv, q_zero);
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                if (!std::isfinite(q_zero[z][t]) || q_zero[z][t] != 0.0F) {
                    std::fprintf(stderr, "FAIL[28e-sk-zero]: expected 0 at (%d,%d)\n", z, t);
                    return false;
                }
            }
        }

        belief_detail::BeliefGameMeta meta_wall{};
        std::memcpy(meta_wall.unseen_37, ru_w, sizeof(ru_w));
        meta_wall.zone_sz[3] = tot_w;
        u8 w4_wall[4][37] = {};
        belief_detail::sample_one_conserved_world_raw(
            meta_wall,
            nullptr,
            nullptr,
            0x28E1001ULL,
            0,
            false,
            1.0F,
            0.0F,
            w4_wall
        );
        for (int t = 0; t < 37; ++t) {
            if (w4_wall[0][t] != 0U || w4_wall[1][t] != 0U || w4_wall[2][t] != 0U ||
                static_cast<int>(w4_wall[3][t]) != ru_w[t]) {
                std::fprintf(stderr, "FAIL[28e-raw-wall]: mismatch t=%d\n", t);
                return false;
            }
        }

        // Build 8 states (7 archetypes + 1 mixed Riichi + 2 open non-Riichi seats) with
        // non-uniform B1 (including distinct red-5 vs black-5 weights) and active B2 on all 3 opps.
        std::vector<State> parity_states = arch_states;
        State st_mix = arch_states[1];
        st_mix.players.riichi[2] = true;
        st_mix.players.is_hand_concealed[2] = true;
        st_mix.players.river[2][0] = river_pack_discard(27, false, true);
        st_mix.players.discard_counts[2] = 1;
        st_mix.players.meld_counts[3] = 2;
        st_mix.players.is_hand_concealed[3] = false;
        st_mix.players.melds[3][0] = meld_make(kActionChiL, 9, 3);
        st_mix.players.melds[3][1] = meld_make(kActionChiL, 23, 3);
        st_mix.players.river[3][0] = river_pack_discard(33, false, false);
        st_mix.players.discard_counts[3] = 1;
        parity_states.push_back(st_mix);

        float b1_var[4 * 37] = {};
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                b1_var[z * 37 + t] = 0.05F + 0.02F * static_cast<float>((z * 11 + t * 7 + 3) % 19);
            }
            b1_var[z * 37 + 34] = 0.72F + 0.05F * static_cast<float>(z);
            b1_var[z * 37 + 35] = 0.11F + 0.04F * static_cast<float>(z);
            b1_var[z * 37 + 36] = 0.53F + 0.03F * static_cast<float>(z);
        }
        float b2_nwm_var[3 * 34] = {};
        float b2_leg_var[3 * 34] = {};
        for (int o = 0; o < 3; ++o) {
            float s = 0.0F;
            for (int f = 0; f < 34; ++f) {
                const float v = 0.05F + 0.03F * static_cast<float>((o * 13 + f * 5 + 1) % 17);
                b2_nwm_var[o * 34 + f] = v;
                b2_leg_var[o * 34 + f] = std::min(0.85F, v * 0.9F);
                s += v;
            }
            const float target_mass = (o == 0) ? 0.98F : ((o == 1) ? 0.65F : 0.80F);
            for (int f = 0; f < 34; ++f) {
                b2_nwm_var[o * 34 + f] *= (target_mass / s);
            }
        }

        struct ParityRegime {
            bool is_def = false;
            float def_inv_t = 1.0F;
            bool b2_is_nwm = true;
            float bias = 0.0F;
            bool constructive = true;
        };

        const ParityRegime regimes[4] = {
            {false, 1.0F, true, 0.0F, true},
            {false, 1.0F, false, -1.25F, true},
            {true, 1.0F / 1.35F, true, 0.0F, true},
            {false, 1.0F, false, -0.85F, false},
        };

        for (std::size_t si = 0U; si < parity_states.size(); ++si) {
            const State& st = parity_states[si];
            belief_detail::BeliefGameMeta meta_ref{};
            belief_detail::build_belief_game_meta(st, rules, nullptr, nullptr, meta_ref);
            if (meta_ref.has_hoisted_b2_cal || meta_ref.has_hoisted_log_b1) {
                std::fprintf(stderr, "FAIL[28e-meta]: bare meta unexpectedly hoisted\n");
                return false;
            }
            for (int ri = 0; ri < 4; ++ri) {
                const ParityRegime& reg = regimes[ri];
                const float* b2_ptr = reg.b2_is_nwm ? b2_nwm_var : b2_leg_var;
                belief_detail::BeliefGameMeta meta_fast = meta_ref;
                belief_detail::hoist_belief_game_meta_caches(
                    meta_fast,
                    b1_var,
                    b2_ptr,
                    reg.bias,
                    reg.b2_is_nwm
                );
                if (!meta_fast.has_hoisted_b2_cal || !meta_fast.has_hoisted_log_b1) {
                    std::fprintf(stderr, "FAIL[28e-hoist]: hoist flags not set\n");
                    return false;
                }
                const u64 seed =
                    0x28E2000ULL + static_cast<u64>(si) * 131ULL + static_cast<u64>(ri) * 17ULL;
                const u8 rmask_u8 = static_cast<u8>(meta_fast.riichi_mask & 7);
                for (int kw = 0; kw < 8; ++kw) {
                    u8 w_ref[4][37] = {};
                    i8 sw_ref[3] = {-1, -1, -1};
                    belief_detail::sample_one_conserved_world_raw(
                        meta_ref,
                        b1_var,
                        b2_ptr,
                        seed,
                        kw,
                        reg.is_def,
                        reg.def_inv_t,
                        reg.bias,
                        w_ref,
                        sw_ref,
                        &tb,
                        reg.constructive,
                        reg.b2_is_nwm,
                        &st,
                        &rules
                    );
                    const bool valid_ref = belief_detail::repair_riichi_world_swar(
                        tb,
                        w_ref,
                        meta_ref.riichi_mask,
                        meta_ref.genb,
                        seed,
                        kw,
                        b1_var,
                        b2_ptr,
                        0.35F,
                        0.65F,
                        reg.bias,
                        reg.b2_is_nwm
                    );
                    belief_detail::refine_non_riichi_shanten_swar(
                        tb,
                        w_ref,
                        meta_ref,
                        b1_var,
                        b2_ptr,
                        seed,
                        kw,
                        reg.is_def,
                        reg.bias,
                        &st,
                        &rules,
                        reg.b2_is_nwm,
                        0U
                    );

                    u8 w_fast[4][37] = {};
                    i8 sw_fast[3] = {-1, -1, -1};
                    u8 cmask = 0U;
                    belief_detail::sample_one_conserved_world_raw(
                        meta_fast,
                        b1_var,
                        b2_ptr,
                        seed,
                        kw,
                        reg.is_def,
                        reg.def_inv_t,
                        reg.bias,
                        w_fast,
                        sw_fast,
                        &tb,
                        reg.constructive,
                        reg.b2_is_nwm,
                        &st,
                        &rules,
                        &cmask
                    );
                    const bool all_r_con = (rmask_u8 == 0U) || ((cmask & rmask_u8) == rmask_u8);
                    bool valid_fast = true;
                    if (!all_r_con) {
                        u8 mutated_mask = 0U;
                        valid_fast = belief_detail::repair_riichi_world_swar(
                            tb,
                            w_fast,
                            meta_fast.riichi_mask,
                            meta_fast.genb,
                            seed,
                            kw,
                            b1_var,
                            b2_ptr,
                            0.35F,
                            0.65F,
                            reg.bias,
                            reg.b2_is_nwm,
                            &mutated_mask
                        );
                        cmask &= static_cast<u8>(~mutated_mask);
                    }
                    if ((cmask & static_cast<u8>(~rmask_u8 & 7U)) != 0U) {
                        ++non_riichi_cmask_hits;
                    }
                    belief_detail::refine_non_riichi_shanten_swar(
                        tb,
                        w_fast,
                        meta_fast,
                        b1_var,
                        b2_ptr,
                        seed,
                        kw,
                        reg.is_def,
                        reg.bias,
                        &st,
                        &rules,
                        reg.b2_is_nwm,
                        cmask
                    );
                    if (valid_ref != valid_fast || std::memcmp(w_ref, w_fast, sizeof(w_ref)) != 0 ||
                        std::memcmp(sw_ref, sw_fast, sizeof(sw_ref)) != 0 ||
                        !belief_detail::check_world_conserved(
                            w_fast,
                            meta_fast.unseen_37,
                            meta_fast.zone_sz
                        )) {
                        std::fprintf(
                            stderr,
                            "FAIL[28e-parity]: 0-byte mismatch si=%zu ri=%d kw=%d "
                            "valid=(%d,%d) cmask=0x%x\n",
                            si,
                            ri,
                            kw,
                            valid_ref ? 1 : 0,
                            valid_fast ? 1 : 0,
                            static_cast<unsigned>(cmask)
                        );
                        return false;
                    }
                    ++parity_worlds_checked;
                }
            }
        }
        if (non_riichi_cmask_hits <= 0) {
            std::fprintf(stderr, "FAIL[28e-cmask]: non-Riichi constructed_mask never fired\n");
            return false;
        }

        // Verify repair_riichi_world_swar reports dp==1 non-Riichi opponent mutation so
        // constructed_mask clears any touched opponent before refine_non_riichi_shanten_swar.
        u8 w_dp1[4][37] = {};
        for (int f = 0; f < 9; ++f) {
            w_dp1[0][f] = 1U;
        }
        w_dp1[0][9] = 2U;
        w_dp1[0][12] = 1U;
        w_dp1[0][24] = 1U;  // 1-shanten: 123m 456m 789m 11p 4p 7s
        w_dp1[1][12] = 1U;  // donor 4p in non-Riichi seat 1
        w_dp1[1][28] = 3U;
        w_dp1[1][29] = 3U;
        w_dp1[1][30] = 3U;
        w_dp1[1][31] = 3U;
        w_dp1[3][27] = 1U;  // wall holds only useless East so dp==0 cannot reach tenpai
        const u64 zero_gb[3] = {0ULL, 0ULL, 0ULL};
        u8 dp1_mutated = 0U;
        if (!belief_detail::repair_riichi_world_swar(
                tb,
                w_dp1,
                1,
                zero_gb,
                0x28E3000ULL,
                0,
                nullptr,
                nullptr,
                0.35F,
                0.65F,
                0.0F,
                false,
                &dp1_mutated
            ) ||
            (dp1_mutated & (1U << 1U)) == 0U) {
            std::fprintf(
                stderr,
                "FAIL[28e-dp1]: expected dp==1 repair to flag seat 1 mutation (mask=0x%x)\n",
                static_cast<unsigned>(dp1_mutated)
            );
            return false;
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
