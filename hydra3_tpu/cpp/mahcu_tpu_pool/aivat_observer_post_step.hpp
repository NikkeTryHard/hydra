#pragma once

namespace hydra3::tpu_host {
using namespace mahcu;

namespace vr2_detail {

inline void AivatObservePostStepState::run_phase_c() noexcept {
    // C) VR-3 AIVAT-28 O(37) analytical draw channels (ch 16..26): Red-5, shanten-neutral
    //    dora/ukeire/wait-width upgrades, and defensive genbutsu/suji replenishment vs Riichi.
    base_d_red5 = 0.0F;
    base_d_dora_keep = 0.0F;
    base_d_ukeire = 0.0F;
    base_d_wait_w = 0.0F;
    base_d_safe = 0.0F;
    base_d_suji = 0.0F;
    if (do_v28) {
        // C1. Red-5 (0m/0p/0s) draw luck (strictly zero-mean over exact 37-tile U_k!)
        if (use_red) {
            const int r_unseen =
                static_cast<int>(u37[34]) + static_cast<int>(u37[35]) + static_cast<int>(u37[36]);
            const bool obs_is_red = (last_draw >= kTileTypes);
            if (r_unseen > 0 || obs_is_red) {
                base_d_red5 = (static_cast<float>(r_unseen) * inv_n - (obs_is_red ? 1.0F : 0.0F)) *
                    actor_val_w_all;
            }
        }

        // C2. Shanten-neutral omote dora draw (sh1 == sh0)
        const u64 sh_neutral_mask =
            (sh0 >= 1) ? (unseen_or_obs_mask & ~imp_mask) : (unseen_or_obs_mask & ~actor_cw);
        {
            float exp_dk = 0.0F;
            float obs_dk = 0.0F;
            u64 dm = sh_neutral_mask;
            while (dm != 0ULL) {
                const int f = std::countr_zero(dm);
                dm &= dm - 1ULL;
                const int om = static_cast<int>(omote_dora34[f]);
                if (om <= 0) {
                    continue;
                }
                const float w = static_cast<float>(om);
                const int uc = u_face[f];
                if (uc > 0) {
                    exp_dk += (static_cast<float>(uc) * inv_n) * w;
                }
                if (f == obs_f) {
                    obs_dk += w;
                }
            }
            base_d_dora_keep = (exp_dk - obs_dk) * actor_val_w_all;
        }

        // C3. Shanten-neutral ukeire / shape connectivity upgrade (sh0 >= 1 && sh1 == sh0)
        if (sh0 >= 1) {
            float exp_uk = 0.0F;
            float obs_uk = 0.0F;
            u64 um = sh_cand_mask & ~imp_mask;
            while (um != 0ULL) {
                const int f = std::countr_zero(um);
                um &= um - 1ULL;
                float sc = 0.0F;
                if (f < 27) {
                    const int r = f % 9;
                    if (r >= 1 && pre_hand34[f - 1] > 0) {
                        const int ext =
                            ((r >= 2) ? u_face[f - 2] : 0) + ((r <= 7) ? u_face[f + 1] : 0);
                        sc += static_cast<float>(ext) * ((r >= 2 && r <= 7) ? 0.12F : 0.05F);
                    }
                    if (r <= 7 && pre_hand34[f + 1] > 0) {
                        const int ext =
                            ((r >= 1) ? u_face[f - 1] : 0) + ((r <= 6) ? u_face[f + 2] : 0);
                        sc += static_cast<float>(ext) * ((r >= 1 && r <= 6) ? 0.12F : 0.05F);
                    }
                    if (r >= 2 && pre_hand34[f - 2] > 0 && pre_hand34[f - 1] == 0) {
                        sc += static_cast<float>(u_face[f - 1]) * 0.06F;
                    }
                    if (r <= 6 && pre_hand34[f + 2] > 0 && pre_hand34[f + 1] == 0) {
                        sc += static_cast<float>(u_face[f + 1]) * 0.06F;
                    }
                    if (pre_hand34[f] == 1 || pre_hand34[f] == 2) {
                        const int rem_c = u_face[f] - 1;
                        if (rem_c > 0) {
                            sc += static_cast<float>(rem_c) * 0.08F;
                        }
                    }
                    if (sc > 2.5F) {
                        sc = 2.5F;
                    }
                } else if (pre_hand34[f] == 1 || pre_hand34[f] == 2) {
                    const int rem_c = u_face[f] - 1;
                    if (rem_c > 0) {
                        const bool is_yk = (f >= 31) || (f == pw_tile) || (f == sw_tile);
                        sc = static_cast<float>(rem_c) * (is_yk ? 0.25F : 0.10F);
                    }
                }
                if (sc <= 0.0F) {
                    continue;
                }
                const int uc = u_face[f];
                if (uc > 0) {
                    exp_uk += (static_cast<float>(uc) * inv_n) * sc;
                }
                if (f == obs_f) {
                    obs_uk += sc;
                }
            }
            base_d_ukeire = (exp_uk - obs_uk) * actor_val_w_all;
        }

        // C4. Tenpai wait-width upgrade on non-winning draw (sh0 == 0 && !actor_rii)
        if (sh0 == 0 && !actor_rii) {
            int base_waits = 0;
            u64 cw_scan = actor_cw;
            while (cw_scan != 0ULL) {
                const int w = std::countr_zero(cw_scan);
                cw_scan &= cw_scan - 1ULL;
                base_waits += u_face[w];
            }
            float exp_ww = 0.0F;
            float obs_ww = 0.0F;
            u64 wm = unseen_or_obs_mask & ~actor_cw;
            while (wm != 0ULL) {
                const int f = std::countr_zero(wm);
                wm &= wm - 1ULL;
                if (static_cast<int>(pre_hand34[f]) >= 4) {
                    continue;
                }
                const int best_w =
                    compute_tenpai_best_wait_width_cpu(tables, pre_hand34, amc, u_face, f);
                const int gain = best_w - base_waits;
                if (gain <= 0) {
                    continue;
                }
                const float phi = static_cast<float>(gain) * 0.25F;
                const int uc = u_face[f];
                if (uc > 0) {
                    exp_ww += (static_cast<float>(uc) * inv_n) * phi;
                }
                if (f == obs_f) {
                    obs_ww += phi;
                }
            }
            base_d_wait_w = (exp_ww - obs_ww) * actor_val_w_all;
        }

        // C5. Defensive genbutsu & suji/dead-honor replenishment against active Riichi opponents
        if (!actor_rii) {
            u32 rii_opp_bits = 0U;
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                if (s.players.riichi[op]) {
                    rii_opp_bits |= (1U << static_cast<u32>(o));
                }
            }
            if (rii_opp_bits != 0U) {
                u64 genb_local[3] = {};
                const u64* genb = genbutsu_opp3;
                if (genb == nullptr) {
                    compute_opp_genbutsu_masks_cpu(s, actor, genb_local);
                    genb = genb_local;
                }
                u64 genb_all = (1ULL << 34U) - 1ULL;
                for (int o = 0; o < 3; ++o) {
                    if (((rii_opp_bits >> static_cast<u32>(o)) & 1U) != 0U) {
                        genb_all &= genb[o];
                    }
                }
                int n_genb_in_hand = 0;
                for (int f = 0; f < kTileTypes; ++f) {
                    if (pre_hand34[f] > 0 && ((genb_all >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                        n_genb_in_hand += static_cast<int>(pre_hand34[f]);
                    }
                }
                const float inv_safe_denom = 1.0F / (1.0F + static_cast<float>(n_genb_in_hand));
                float exp_sf = 0.0F;
                float obs_sf = 0.0F;
                float exp_sj = 0.0F;
                float obs_sj = 0.0F;
                u64 sm = unseen_or_obs_mask;
                while (sm != 0ULL) {
                    const int f = std::countr_zero(sm);
                    sm &= sm - 1ULL;
                    const u64 fbit = 1ULL << static_cast<u32>(f);
                    const int uc = u_face[f];
                    if ((genb_all & fbit) != 0ULL) {
                        if (uc > 0) {
                            exp_sf += static_cast<float>(uc) * inv_n;
                        }
                        if (f == obs_f) {
                            obs_sf += 1.0F;
                        }
                    } else {
                        bool semi_safe = false;
                        if (f >= 27) {
                            // Dead/1-copy-left honor in pre-draw unseen pool (u_face[f] <= 1 -> >=3 seen)
                            semi_safe = (u_face[f] <= 1);
                        } else {
                            semi_safe = true;
                            for (int o = 0; o < 3; ++o) {
                                if (((rii_opp_bits >> static_cast<u32>(o)) & 1U) != 0U) {
                                    if (((genb[o] & fbit) == 0ULL) &&
                                        !is_suji_to_mask(genb[o], f)) {
                                        semi_safe = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (semi_safe) {
                            if (uc > 0) {
                                exp_sj += static_cast<float>(uc) * inv_n;
                            }
                            if (f == obs_f) {
                                obs_sj += 1.0F;
                            }
                        }
                    }
                }
                base_d_safe = (exp_sf - obs_sf) * inv_safe_denom;
                base_d_suji = (exp_sj - obs_sj) * inv_safe_denom;
            }
        }
    }
}

inline void AivatObservePostStepState::run_finalize() noexcept {
    const float base_d_imp = (exp_imp - obs_imp) * actor_val_w;
    for (int hero = 0; hero < kPlayers; ++hero) {
        const float d_ts7 = exp_ts7[hero] - obs_ts7[hero];
        const float d_tsm = exp_tsm[hero] - obs_tsm[hero];
        const float d_imp = base_d_imp * lev[hero];
        if (sh0 == 0) {
            if (actor == hero) {
                av4[hero].accum[kAivatOwnTsumo7d] += d_ts7;
                av4[hero].accum[kAivatOwnTsumoMr] += d_tsm;
            } else {
                av4[hero].accum[kAivatOppTsumo7d] += d_ts7;
                av4[hero].accum[kAivatOppTsumoMr] += d_tsm;
            }
        } else if (actor == hero) {
            if (sh0 == 1) {
                av4[hero].accum[kAivatOwnImp1] += d_imp;
            } else if (sh0 == 2) {
                av4[hero].accum[kAivatOwnImp2] += d_imp;
            } else {
                av4[hero].accum[kAivatOwnImp3] += d_imp;
            }
        } else {
            if (sh0 == 1) {
                av4[hero].accum[kAivatOppImp1] += d_imp;
            } else if (sh0 == 2) {
                av4[hero].accum[kAivatOppImp2] += d_imp;
            }
        }
        if (actor_rii) {
            av4[hero].accum[kAivatOwnForcedDi] += (exp_fdi_s[hero] - obs_fdi_s[hero]);
            av4[hero].accum[kAivatOppForcedToSelf] += (exp_fdi_h[hero] - obs_fdi_h[hero]);
            av4[hero].accum[kAivatOppForcedToOther] += (exp_fdi_o[hero] - obs_fdi_o[hero]);
        } else if (actor == hero) {
            av4[hero].accum[kAivatOwnDrawnDanger] += (exp_dng[hero] - obs_dng[hero]);
        } else {
            av4[hero].accum[kAivatOppDrawnChance] += (exp_dng[hero] - obs_dng[hero]);
        }
        if (do_v28) {
            const float lh = lev_vgrp[hero];
            const float d_imp28 = base_d_imp * lh;
            if (sh0 == 0) {
                const float d_ts28 = exp_ts_v28[hero] - obs_ts_v28[hero];
                if (actor == hero) {
                    v28_delta[hero][kAivat28OwnTsumoUtil] += d_ts28;
                } else {
                    v28_delta[hero][kAivat28OppTsumoUtil] += d_ts28;
                }
            } else if (actor == hero) {
                if (sh0 == 1) {
                    v28_delta[hero][kAivat28OwnImp1] += d_imp28;
                } else if (sh0 == 2) {
                    v28_delta[hero][kAivat28OwnImp2] += d_imp28;
                } else {
                    v28_delta[hero][kAivat28OwnImp3] += d_imp28;
                }
            } else {
                if (sh0 == 1) {
                    v28_delta[hero][kAivat28OppImp1] += d_imp28;
                } else if (sh0 == 2) {
                    v28_delta[hero][kAivat28OppImp2] += d_imp28;
                }
            }
            if (actor_rii) {
                v28_delta[hero][kAivat28OwnForcedDi] += (exp_fdi_s_v28[hero] - obs_fdi_s_v28[hero]);
                v28_delta[hero][kAivat28OppForcedToSelf] +=
                    (exp_fdi_h_v28[hero] - obs_fdi_h_v28[hero]);
                v28_delta[hero][kAivat28OppForcedToOther] +=
                    (exp_fdi_o_v28[hero] - obs_fdi_o_v28[hero]);
            } else if (actor == hero) {
                v28_delta[hero][kAivat28OwnDrawnDanger] += (exp_dng_v28[hero] - obs_dng_v28[hero]);
            } else {
                v28_delta[hero][kAivat28OppDrawnChance] += (exp_dng_v28[hero] - obs_dng_v28[hero]);
            }
            if (actor == hero) {
                v28_delta[hero][kAivat28OwnRed5] += base_d_red5 * lh;
                v28_delta[hero][kAivat28OwnDoraKeep] += base_d_dora_keep * lh;
                v28_delta[hero][kAivat28OwnUkeireImp] += base_d_ukeire * lh;
                v28_delta[hero][kAivat28OwnWaitWidth] += base_d_wait_w * lh;
                v28_delta[hero][kAivat28OwnSafeDraw] += base_d_safe * lh;
                v28_delta[hero][kAivat28OwnSujiSafeDraw] += base_d_suji * lh;
            } else {
                v28_delta[hero][kAivat28OppRed5] += base_d_red5 * lh;
                v28_delta[hero][kAivat28OppDoraKeep] += base_d_dora_keep * lh;
                v28_delta[hero][kAivat28OppUkeireImp] += base_d_ukeire * lh;
                v28_delta[hero][kAivat28OppWaitWidth] += base_d_wait_w * lh;
                v28_delta[hero][kAivat28OppSafeDraw] += base_d_safe * lh;
            }
        }
        av4[hero].last_draw_key = draw_key;
    }
}

// Exact 1:1 CPU port of mahcu/cuda/aivat_kernels.cu::aivat_observe_post_step_kernel across all 4 seats,
// extended with optional VR-3 AIVAT-28 (v28_cfg + v28_delta) and exact 37-tile DrawCV-37 emission
// (out_u37_opt) sharing one single hand/river/meld/shanten/yaku pass.
// Legacy av4[0..3].accum[0..19] stays 100% bit-identical when v28_delta == nullptr.
// Returns true iff av4[0..3].accum or v28_delta was updated.
inline bool aivat_observe_post_step_4p(
    const Tables& tables,
    const State& s,
    u32 deal,
    AivatLaneState av4[4],
    AivatScoreUtilCache* util_cache = nullptr,
    const ShantenOutV71* post_sh = nullptr,
    const AivatV28Config* v28_cfg = nullptr,
    float (*v28_delta)[kAivat28Channels] = nullptr,
    const u64* genbutsu_opp3 = nullptr,
    u8* out_u37_opt = nullptr,
    bool* out_u37_filled = nullptr
) noexcept {
    if (out_u37_filled != nullptr) {
        *out_u37_filled = false;
    }
    if (s.terminated) {
        return false;
    }
    AivatObservePostStepState st{
        tables,
        s,
        deal,
        av4,
        util_cache,
        post_sh,
        v28_cfg,
        v28_delta,
        genbutsu_opp3,
        out_u37_opt,
        out_u37_filled
    };
    st.init_event();
    if (!st.new_kyoku && !st.new_kan_dora && !st.is_new_draw) {
        return false;
    }
    st.init_cache();
    st.run_kyoku();
    if (!st.new_kan_dora && !st.is_new_draw) {
        return st.wrote_any;
    }
    if (!st.run_visibility()) {
        return st.wrote_any;
    }
    if (!st.prepare()) {
        return st.wrote_any;
    }
    st.run_phase_a();
    st.run_phase_b();
    st.run_phase_c();
    st.run_finalize();
    return true;
}

}  // namespace vr2_detail
}  // namespace hydra3::tpu_host
