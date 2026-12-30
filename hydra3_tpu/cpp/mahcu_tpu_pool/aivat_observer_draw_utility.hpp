#pragma once

namespace hydra3::tpu_host {
using namespace mahcu;

namespace vr2_detail {

inline void AivatObservePostStepState::compute_base_dp() noexcept {
    for (int r = 0; r < 9; ++r) {
        const int p5 = pow5(r);
        base_c[0] += static_cast<int>(pre_hand34[r]) * p5;
        base_c[1] += static_cast<int>(pre_hand34[9 + r]) * p5;
        base_c[2] += static_cast<int>(pre_hand34[18 + r]) * p5;
    }
    for (int h = 0; h < 7; ++h) {
        base_c[3] += static_cast<int>(pre_hand34[27 + h]) * pow5(h + 2);
    }
    d0 = unpack_dp32_cpu(shanten_word(tables, base_c[0]));
    d1 = unpack_dp32_cpu(shanten_word(tables, base_c[1]));
    d2 = unpack_dp32_cpu(shanten_word(tables, base_c[2]));
    d3 = unpack_dp32_cpu(shanten_word(tables, base_c[3]));
    m01 = merge_dp32_cpu(d0, d1);
    m23 = merge_dp32_cpu(d2, d3);
    dp_ready = true;
}

inline void AivatObservePostStepState::compute_pairs_meta() noexcept {
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = static_cast<int>(pre_hand34[f]);
        if (c > 0) {
            ++base_kinds;
            if (c >= 2) {
                ++base_pairs;
            }
            if (is_orphan_tile(f)) {
                ++base_okinds;
                if (c >= 2) {
                    ++base_opairs;
                }
            }
        }
    }
    pairs_ready = true;
}

inline void AivatObservePostStepState::run_phase_a() noexcept {
    // A) Value/dora/wait-quality shanten improvement for sh0 >= 1 (hoisted 3-suit other_dp + fused combine!)
    if (sh0 >= 1) {
        if (!dp_ready) {
            compute_base_dp();
        }
        if (amc == 0 && !pairs_ready) {
            compute_pairs_meta();
        }

        // Pre-draw hand-value metadata of actor (G^- measurable)
        int actor_dora_pre = static_cast<int>(pre_hand37[34]) + static_cast<int>(pre_hand37[35]) +
            static_cast<int>(pre_hand37[36]);
        u32 actor_meld_flags = 0U;
        u8 actor_meld_f[kTileTypes] = {};
        for (int m = 0; m < amc && m < kMaxMelds; ++m) {
            const u16 mw = s.players.melds[actor][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            if (meld_contains_red(mw)) {
                ++actor_dora_pre;
            }
            const int tgt = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = tgt - chi_index(meld_action(mw));
                for (int k = 0; k < 3; ++k) {
                    if (lo + k >= 0 && lo + k < kTileTypes) {
                        ++actor_meld_f[lo + k];
                    }
                }
                if (sh0 == 1) {
                    actor_meld_flags |= (1U << static_cast<u32>(lo / 9));
                    if ((lo % 9) == 0 || (lo % 9) == 6) {
                        actor_meld_flags |= 8U;
                    }
                }
            } else if (tgt < 27) {
                if (tgt >= 0) {
                    actor_meld_f[tgt] =
                        static_cast<u8>(actor_meld_f[tgt] + (meld_is_kan(mw) ? 4U : 3U));
                }
                if (sh0 == 1) {
                    actor_meld_flags |= (1U << static_cast<u32>(tgt / 9));
                    if ((tgt % 9) == 0 || (tgt % 9) == 8) {
                        actor_meld_flags |= 8U;
                    }
                }
            } else {
                if (tgt < kTileTypes) {
                    actor_meld_f[tgt] =
                        static_cast<u8>(actor_meld_f[tgt] + (meld_is_kan(mw) ? 4U : 3U));
                }
                if (sh0 == 1) {
                    actor_meld_flags |= 8U;
                    if (tgt >= 31 || tgt == pw_tile || tgt == sw_tile) {
                        actor_meld_flags |= 16U;
                    }
                }
            }
        }
        for (int d = 0; d < n_dora; ++d) {
            const int di = static_cast<int>(s.round.dora_indicators[d]);
            if (di >= 0 && di < kTileTypesWithRed) {
                const int df = dora_next_face(to_tile_type(di));
                const int actor_df = static_cast<int>(s.players.hand[actor][df]) +
                    static_cast<int>(actor_meld_f[df]) - ((df == obs_f) ? 1 : 0);
                actor_dora_pre += (actor_df > 0) ? actor_df : 0;
            }
        }

        actor_val_w = (1.0F + 0.25F * std::fmin(4.0F, static_cast<float>(actor_dora_pre)) +
                       (actor_closed ? 0.30F : 0.0F)) *
            ((actor == oya) ? 1.35F : 1.0F) * wall_w;

        // Build candidate face bitmask (unseen or obs AND pre_hand34[f] < 4)
        u64 m_scan = unseen_or_obs_mask;
        while (m_scan != 0ULL) {
            const int f = std::countr_zero(m_scan);
            m_scan &= m_scan - 1ULL;
            if (static_cast<int>(pre_hand34[f]) < 4) {
                sh_cand_mask |= (1ULL << static_cast<u32>(f));
            }
        }

        if (sh_cand_mask != 0ULL) {
            // Hoist chiitoi / kokushi exact 1-tile improvement bitmask (only non-zero if tied with sh0)
            u64 special_imp_mask = 0ULL;
            if (amc == 0) {
                const int dp0 = 6 - base_pairs + ((base_kinds < 7) ? (7 - base_kinds) : 0);
                const int dor0 = 13 - base_okinds - ((base_opairs > 0) ? 1 : 0);
                const bool chk_ch = (dp0 == sh0);
                const bool chk_ko = (dor0 == sh0);
                if (chk_ch || chk_ko) {
                    const bool need_kinds = (base_kinds < 7);
                    const bool no_opairs = (base_opairs == 0);
                    u64 sm = sh_cand_mask;
                    while (sm != 0ULL) {
                        const int f = std::countr_zero(sm);
                        sm &= sm - 1ULL;
                        const int old_c = static_cast<int>(pre_hand34[f]);
                        if ((chk_ch && (old_c == 1 || (old_c == 0 && need_kinds))) ||
                            (chk_ko && is_orphan_tile(f) &&
                             (old_c == 0 || (old_c == 1 && no_opairs)))) {
                            special_imp_mask |= (1ULL << static_cast<u32>(f));
                        }
                    }
                }
            }

            // Hoist sh0 == 1 weight invariants outside the 34-tile loop
            bool base_has_th = false;
            bool base_no_honors = false;
            bool base_yk = false;
            u32 base_sm = 0U;
            u64 yk_pair_mask = 0ULL;
            if (sh0 == 1) {
                int base_honors = 0;
                int base_terms = 0;
                int suit_cnt[3] = {};
                for (int f = 0; f < kTileTypes; ++f) {
                    const int c = static_cast<int>(pre_hand34[f]);
                    if (c > 0) {
                        if (f < 27) {
                            suit_cnt[f / 9] += c;
                            const int r = f % 9;
                            if (r == 0 || r == 8) {
                                base_terms += c;
                            }
                        } else {
                            base_honors += c;
                        }
                    }
                }
                base_has_th =
                    ((actor_meld_flags & 8U) != 0U) || (base_honors > 0) || (base_terms > 0);
                base_no_honors = (base_honors == 0) && ((actor_meld_flags & 8U) == 0U);
                base_sm = (actor_meld_flags & 7U) | ((suit_cnt[0] > 0) ? 1U : 0U) |
                    ((suit_cnt[1] > 0) ? 2U : 0U) | ((suit_cnt[2] > 0) ? 4U : 0U);
                base_yk = ((actor_meld_flags & 16U) != 0U) || (pre_hand34[31] >= 3) ||
                    (pre_hand34[32] >= 3) || (pre_hand34[33] >= 3) || (pre_hand34[pw_tile] >= 3) ||
                    (pre_hand34[sw_tile] >= 3);
                if (!base_yk) {
                    if (pre_hand34[31] == 2) {
                        yk_pair_mask |= (1ULL << 31U);
                    }
                    if (pre_hand34[32] == 2) {
                        yk_pair_mask |= (1ULL << 32U);
                    }
                    if (pre_hand34[33] == 2) {
                        yk_pair_mask |= (1ULL << 33U);
                    }
                    if (pre_hand34[pw_tile] == 2) {
                        yk_pair_mask |= (1ULL << static_cast<u32>(pw_tile));
                    }
                    if (pre_hand34[sw_tile] == 2) {
                        yk_pair_mask |= (1ULL << static_cast<u32>(sw_tile));
                    }
                }
            }

            // Precompute complementary 3-suit merges once per active suit (4 merges max vs 30+!)
            u32 other_o0[4][5] = {};
            u32 other_o1[4][5] = {};
            if ((sh_cand_mask & kSuitFaceMask[0]) != 0ULL) {
                unpack_dp32_arrays(merge_dp32_cpu(d1, m23), other_o0[0], other_o1[0]);
            }
            if ((sh_cand_mask & kSuitFaceMask[1]) != 0ULL) {
                unpack_dp32_arrays(merge_dp32_cpu(d0, m23), other_o0[1], other_o1[1]);
            }
            if ((sh_cand_mask & kSuitFaceMask[2]) != 0ULL) {
                unpack_dp32_arrays(merge_dp32_cpu(m01, d3), other_o0[2], other_o1[2]);
            }
            if ((sh_cand_mask & kSuitFaceMask[3]) != 0ULL) {
                unpack_dp32_arrays(merge_dp32_cpu(m01, d2), other_o0[3], other_o1[3]);
            }

            const AivatShantenImpCtx imp_ctx{
                &tables,
                base_c,
                other_o0,
                other_o1,
                u_face,
                omote_dora34,
                sh_cand_mask,
                special_imp_mask,
                yk_pair_mask,
                base_sm,
                sh0,
                obs_f,
                inv_n,
                base_has_th,
                base_no_honors,
                base_yk,
            };
            u64* imp_ptr = do_v28 ? &imp_mask : nullptr;
            switch (tsets) {
                case 0:
                    eval_shanten_imp_loop_t<0>(imp_ctx, exp_imp, obs_imp, imp_ptr);
                    break;
                case 1:
                    eval_shanten_imp_loop_t<1>(imp_ctx, exp_imp, obs_imp, imp_ptr);
                    break;
                case 2:
                    eval_shanten_imp_loop_t<2>(imp_ctx, exp_imp, obs_imp, imp_ptr);
                    break;
                case 3:
                    eval_shanten_imp_loop_t<3>(imp_ctx, exp_imp, obs_imp, imp_ptr);
                    break;
                default:
                    eval_shanten_imp_loop_t<4>(imp_ctx, exp_imp, obs_imp, imp_ptr);
                    break;
            }
        }
    }

    actor_val_w_all = (sh0 >= 1)
        ? actor_val_w
        : ((1.0F + (actor_closed ? 0.30F : 0.0F)) * ((actor == oya) ? 1.35F : 1.0F) * wall_w);
}

}  // namespace vr2_detail
}  // namespace hydra3::tpu_host
