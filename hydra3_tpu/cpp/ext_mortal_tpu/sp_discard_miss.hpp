#pragma once

namespace hydra3::tpu_ext {
namespace detail {
inline void sp_eval_discard_miss(
    SpCpuCtx& ctx,
    const SpHandKey& hk,
    int sh,
    int depth,
    SpTurnOut& out,
    const SpParentStep* pstep
) noexcept {
    const u32 hm = hk.hm;
    const u32 hp = hk.hp;
    const u32 hs = hk.hs;
    const u32 hz = hk.hz;
    const u32 dk = hk.dk;
    const u32 h0 = hk.h0;
    const int T = ctx.T;
    const int t_min = ctx.root_sh - sh;
    const u32 kind_sh = (1U << 4U) | static_cast<u32>(sh);
    const bool do_cache = ctx.use_cache && (depth >= 2);
    float* const out_tp = out.tp;
    float* const out_wp = out.wp;
    float* const out_ev = out.ev;

    ShantenBase6 sb;
    const u32 suit_words[4] = {
        hm & 0x07FFFFFFU,
        hp & 0x07FFFFFFU,
        hs & 0x07FFFFFFU,
        hz & 0x001FFFFFU,
    };
    u8 keep_f[34];
    u8 keep_c[34];
    u32 keep_w[34];
    int n_keep = 0;

    if (sh == 0) {
        if (pstep != nullptr) {
            shanten_base_step_header_from_parent(
                *pstep->parent_sb,
                pstep->changed_f,
                pstep->changed_old_c,
                pstep->changed_delta,
                pstep->changed_row_w,
                ctx.len_div3,
                sb
            );
        } else {
            shanten_base_init_header(*ctx.tables, hm, hp, hs, hz, ctx.len_div3, sb);
        }

        const u32 c0 = hm >> 27U;
        const u32 c1 = hp >> 27U;
        const u32 c2 = hs >> 27U;
        const u32 c3 = swar_honor_sum(hz);
        if (c0 + c1 + c2 + c3 == static_cast<u32>(3 * ctx.len_div3 + 2)) {
            u8 std_mode[4] = {0U, 0U, 0U, 0U};
            u8 std_k[4] = {0U, 0U, 0U, 0U};
            const u32 k_arr[4] = {c0 / 3U, c1 / 3U, c2 / 3U, c3 / 3U};
            const u32 m0 = c0 - 3U * k_arr[0];
            const u32 m1 = c1 - 3U * k_arr[1];
            const u32 m2 = c2 - 3U * k_arr[2];
            const u32 m3 = c3 - 3U * k_arr[3];
            const u32 mask1 = ((m0 == 1U) ? 1U : 0U) | ((m1 == 1U) ? 2U : 0U) |
                ((m2 == 1U) ? 4U : 0U) | ((m3 == 1U) ? 8U : 0U);
            const u32 mask2 = ((m0 == 2U) ? 1U : 0U) | ((m1 == 2U) ? 2U : 0U) |
                ((m2 == 2U) ? 4U : 0U) | ((m3 == 2U) ? 8U : 0U);
            const int n1 = std::popcount(mask1);
            const int n2 = std::popcount(mask2);
            if (n1 == 2 && n2 == 0) {
                const int sA = std::countr_zero(mask1);
                const int sB = std::countr_zero(mask1 & (mask1 - 1U));
                bool zeros_ok = true;
                for (int g = 0; g < 4; ++g) {
                    if (g != sA && g != sB && !sh_d0_is_zero(sb.row_w[g], k_arr[g])) {
                        zeros_ok = false;
                        break;
                    }
                }
                if (zeros_ok) {
                    if (sh_d1_is_one(sb.row_w[sB], k_arr[sB])) {
                        std_mode[sA] = 1U;
                        std_k[sA] = static_cast<u8>(k_arr[sA]);
                    }
                    if (sh_d1_is_one(sb.row_w[sA], k_arr[sA])) {
                        std_mode[sB] = 1U;
                        std_k[sB] = static_cast<u8>(k_arr[sB]);
                    }
                }
            } else if (n1 == 1 && n2 == 2) {
                const int s1 = std::countr_zero(mask1);
                const int sA = std::countr_zero(mask2);
                const int sB = std::countr_zero(mask2 & (mask2 - 1U));
                const int g0 = 6 - s1 - sA - sB;
                if (sh_d0_is_zero(sb.row_w[g0], k_arr[g0]) &&
                    ((sh_d1_is_zero(sb.row_w[sA], k_arr[sA]) &&
                      sh_d0_is_one(sb.row_w[sB], k_arr[sB] + 1U)) ||
                     (sh_d1_is_zero(sb.row_w[sB], k_arr[sB]) &&
                      sh_d0_is_one(sb.row_w[sA], k_arr[sA] + 1U)))) {
                    std_mode[s1] = 1U;
                    std_k[s1] = static_cast<u8>(k_arr[s1]);
                }
            } else if (n1 == 0 && n2 == 1) {
                const int s2 = std::countr_zero(mask2);
                u32 bad_g_mask = 0U;
                for (int g = 0; g < 4; ++g) {
                    if (g != s2 && !sh_d0_is_zero(sb.row_w[g], k_arr[g])) {
                        bad_g_mask |= (1U << static_cast<u32>(g));
                    }
                }
                const int n_bad_g = std::popcount(bad_g_mask);
                if (n_bad_g == 0) {
                    std_mode[s2] = 2U;
                    std_k[s2] = static_cast<u8>(k_arr[s2]);
                }
                if (n_bad_g <= 1 && k_arr[s2] < 4U) {
                    const bool s2_d1_0 = sh_d1_is_zero(sb.row_w[s2], k_arr[s2]);
                    const bool s2_d0_1 = sh_d0_is_one(sb.row_w[s2], k_arr[s2] + 1U);
                    const u8 g_mode =
                        (s2_d1_0 && s2_d0_1) ? 5U : (s2_d1_0 ? 3U : (s2_d0_1 ? 4U : 0U));
                    if (g_mode != 0U) {
                        for (int g = 0; g < 4; ++g) {
                            if (g != s2 && k_arr[g] > 0U &&
                                (n_bad_g == 0 ||
                                 ((bad_g_mask >> static_cast<u32>(g)) & 1U) != 0U)) {
                                std_mode[g] = g_mode;
                                std_k[g] = static_cast<u8>(k_arr[g]);
                            }
                        }
                    }
                }
            }

            const bool need_chiitoi_disc0 =
                (ctx.len_div3 == 4) && (sb.base_pairs >= 6U) && (sb.base_kinds >= 7U);
            const bool need_kokushi_disc0 = (ctx.len_div3 == 4) && (sb.base_okinds >= 12U);
            const bool koku_non_o_ok = need_kokushi_disc0 &&
                (sb.base_okinds == 13U || (sb.base_okinds == 12U && sb.base_opairs > 0U));

            u8 cand_f[34];
            u8 cand_c[34];
            u8 cand_suit[34];
            u8 cand_forced[34];
            int cand_code[34];
            int n_cand = 0;
            constexpr u32 kSuitLsb = 0x01249249U;

            for (int s = 0; s < 4; ++s) {
                const u8 smode = std_mode[s];
                if (smode == 0U && !need_chiitoi_disc0 && !need_kokushi_disc0) {
                    continue;
                }
                const u32 w = suit_words[s];
                const int base_f = s * 9;
                const int base_code = sb.code[s];
                u32 nz = (w | (w >> 1U) | (w >> 2U)) & kSuitLsb;
                while (nz != 0U) {
                    const u32 bit = static_cast<u32>(std::countr_zero(nz));
                    nz &= (nz - 1U);
                    const int r = static_cast<int>((bit * 11U) >> 5U);
                    const int c = static_cast<int>((w >> bit) & 7U);
                    const int cur_f = base_f + r;
                    bool forced = false;
                    if (need_chiitoi_disc0) {
                        const int new_p = static_cast<int>(sb.base_pairs) - ((c == 2) ? 1 : 0);
                        const int new_k = static_cast<int>(sb.base_kinds) - ((c == 1) ? 1 : 0);
                        if (new_p == 6 && new_k >= 7) {
                            forced = true;
                        }
                    }
                    if (!forced && need_kokushi_disc0) {
                        if (kFaceIsOrphan[static_cast<std::size_t>(cur_f)] != 0U) {
                            const int new_ok =
                                static_cast<int>(sb.base_okinds) - ((c == 1) ? 1 : 0);
                            const int new_op =
                                static_cast<int>(sb.base_opairs) - ((c == 2) ? 1 : 0);
                            if (new_ok + ((new_op > 0) ? 1 : 0) == 13) {
                                forced = true;
                            }
                        } else if (koku_non_o_ok) {
                            forced = true;
                        }
                    }
                    if (!forced && smode == 0U) {
                        continue;
                    }
                    const int new_code =
                        base_code - kFaceGroupDelta[static_cast<std::size_t>(cur_f)];
                    cand_f[n_cand] = static_cast<u8>(cur_f);
                    cand_c[n_cand] = static_cast<u8>(c);
                    cand_suit[n_cand] = static_cast<u8>(s);
                    cand_forced[n_cand] = forced ? 1U : 0U;
                    cand_code[n_cand] = new_code;
                    __builtin_prefetch(&ctx.tables->shanten[new_code], 0, 1);
                    ++n_cand;
                }
            }

            for (int i = 0; i < n_cand; ++i) {
                const u32 new_w = ctx.tables->shanten[cand_code[i]];
                if (cand_forced[i] == 0U) {
                    const int s = static_cast<int>(cand_suit[i]);
                    const u32 k = static_cast<u32>(std_k[s]);
                    bool ok = false;
                    switch (std_mode[s]) {
                        case 1U:
                            ok = sh_d0_is_zero(new_w, k);
                            break;
                        case 2U:
                            ok = sh_d1_is_one(new_w, k);
                            break;
                        case 3U:
                            ok = sh_d0_is_one(new_w, k);
                            break;
                        case 4U:
                            ok = sh_d1_is_zero(new_w, k - 1U);
                            break;
                        default:
                            ok = sh_d0_is_one(new_w, k) || sh_d1_is_zero(new_w, k - 1U);
                            break;
                    }
                    if (!ok) {
                        continue;
                    }
                }
                keep_f[n_keep] = cand_f[i];
                keep_c[n_keep] = cand_c[i];
                keep_w[n_keep] = new_w;
                ++n_keep;
            }
        } else {
            shanten_base_finish_excl_from_words(sb);
            constexpr u32 kSuitLsb = 0x01249249U;
            for (int s = 0; s < 4; ++s) {
                const u32 w = suit_words[s];
                const int base_f = s * 9;
                const int base_code = sb.code[s];
                u32 nz = (w | (w >> 1U) | (w >> 2U)) & kSuitLsb;
                while (nz != 0U) {
                    const u32 bit = static_cast<u32>(std::countr_zero(nz));
                    nz &= (nz - 1U);
                    const int r = static_cast<int>((bit * 11U) >> 5U);
                    const int c = static_cast<int>((w >> bit) & 7U);
                    const int cur_f = base_f + r;
                    const u32 new_w =
                        ctx.tables
                            ->shanten[base_code - kFaceGroupDelta[static_cast<std::size_t>(cur_f)]];
                    if (shanten_inc_1tile_from_word(sb, cur_f, c, -1, ctx.len_div3, new_w) == 0) {
                        keep_f[n_keep] = static_cast<u8>(cur_f);
                        keep_c[n_keep] = static_cast<u8>(c);
                        keep_w[n_keep] = new_w;
                        ++n_keep;
                    }
                }
            }
        }
    } else {
        if (pstep != nullptr) {
            shanten_base_step_from_parent(
                *pstep->parent_sb,
                pstep->changed_f,
                pstep->changed_old_c,
                pstep->changed_delta,
                pstep->changed_row_w,
                ctx.len_div3,
                sb
            );
        } else {
            shanten_base_init(*ctx.tables, hm, hp, hs, hz, ctx.len_div3, sb);
        }

        const int base_chiitoi = (ctx.len_div3 == 4)
            ? (6 - static_cast<int>(sb.base_pairs) +
               ((sb.base_kinds < 7U) ? (7 - static_cast<int>(sb.base_kinds)) : 0))
            : 99;
        const int base_kokushi = (ctx.len_div3 == 4)
            ? (13 - static_cast<int>(sb.base_okinds) - ((sb.base_opairs > 0U) ? 1 : 0))
            : 99;
        const bool may_chiitoi = (base_chiitoi == sh);
        const bool may_kokushi = (base_kokushi == sh);
        const bool std_possible =
            (!may_chiitoi && !may_kokushi) || (shanten_std_from_sb_halves(sb) <= sh);

        u8 cand_f[34];
        u8 cand_c[34];
        u8 cand_forced[34];
        int cand_code[34];
        int suit_end[4];
        int n_cand = 0;
        constexpr u32 kSuitLsb = 0x01249249U;
        for (int s = 0; s < 4; ++s) {
            const u32 w = suit_words[s];
            const int base_f = s * 9;
            const int base_code = sb.code[s];
            u32 nz = (w | (w >> 1U) | (w >> 2U)) & kSuitLsb;
            while (nz != 0U) {
                const u32 bit = static_cast<u32>(std::countr_zero(nz));
                nz &= (nz - 1U);
                const int r = static_cast<int>((bit * 11U) >> 5U);
                const int c = static_cast<int>((w >> bit) & 7U);
                const int cur_f = base_f + r;
                bool forced = false;
                if (may_chiitoi && (c >= 3 || (c == 1 && sb.base_kinds > 7U))) {
                    forced = true;
                } else if (
                    may_kokushi &&
                    ((kFaceIsOrphan[static_cast<std::size_t>(cur_f)] == 0U) || c >= 3 ||
                     (c == 2 && sb.base_opairs > 1U))
                ) {
                    forced = true;
                }
                if (!forced && !std_possible) {
                    continue;
                }
                const int new_code = base_code - kFaceGroupDelta[static_cast<std::size_t>(cur_f)];
                cand_f[n_cand] = static_cast<u8>(cur_f);
                cand_c[n_cand] = static_cast<u8>(c);
                cand_forced[n_cand] = forced ? 1U : 0U;
                cand_code[n_cand] = new_code;
                __builtin_prefetch(&ctx.tables->shanten[new_code], 0, 1);
                ++n_cand;
            }
            suit_end[s] = n_cand;
        }

        const u32* const sh_tbl = ctx.tables->shanten;
#if HYDRA3_MORTAL_SIMD_X86
        const __m128i target_v = _mm_set1_epi8(static_cast<char>(sh + 1));
#else
        const int target_v = sh + 1;
#endif
        if (!may_chiitoi && !may_kokushi) {
#if defined(__AVX2__)
            const __m256i target2 = _mm256_set1_epi8(static_cast<char>(sh + 1));
            const __m256i zero2 = _mm256_setzero_si256();
#endif
            int i = 0;
            for (int s = 0; s < 4; ++s) {
                const int end = suit_end[s];
                if (i >= end) {
                    continue;
                }
#if defined(__AVX2__)
                const __m128i excl_s = sb.excl_comb[s];
                const __m256i excl2 = _mm256_broadcastsi128_si256(excl_s);
                for (; i + 1 < end; i += 2) {
                    const u32 w0 = sh_tbl[cand_code[i]];
                    const u32 w1 = sh_tbl[cand_code[i + 1]];
                    const u32 mask2 = combine_sh_dp_le_avx2_pair(
                        unpack_sh_row_sse(w0),
                        unpack_sh_row_sse(w1),
                        excl2,
                        target2,
                        zero2
                    );
                    if ((mask2 & 0xFFFFU) != 0U) {
                        keep_f[n_keep] = cand_f[i];
                        keep_c[n_keep] = cand_c[i];
                        keep_w[n_keep] = w0;
                        ++n_keep;
                    }
                    if ((mask2 >> 16U) != 0U) {
                        keep_f[n_keep] = cand_f[i + 1];
                        keep_c[n_keep] = cand_c[i + 1];
                        keep_w[n_keep] = w1;
                        ++n_keep;
                    }
                }
                if (i < end) {
                    const u32 w0 = sh_tbl[cand_code[i]];
                    if (combine_sh_dp_le_sse(unpack_sh_row_sse(w0), excl_s, target_v)) {
                        keep_f[n_keep] = cand_f[i];
                        keep_c[n_keep] = cand_c[i];
                        keep_w[n_keep] = w0;
                        ++n_keep;
                    }
                    ++i;
                }
#else
                for (; i < end; ++i) {
                    const u32 new_w = sh_tbl[cand_code[i]];
                    if (!shanten_std_le_target_fast(sb, s, new_w, target_v)) {
                        continue;
                    }
                    keep_f[n_keep] = cand_f[i];
                    keep_c[n_keep] = cand_c[i];
                    keep_w[n_keep] = new_w;
                    ++n_keep;
                }
#endif
            }
        } else {
            int i = 0;
            for (int s = 0; s < 4; ++s) {
                const int end = suit_end[s];
                for (; i < end; ++i) {
                    const u32 new_w = sh_tbl[cand_code[i]];
                    if (cand_forced[i] == 0U &&
                        !shanten_std_le_target_fast(sb, s, new_w, target_v)) {
                        continue;
                    }
                    keep_f[n_keep] = cand_f[i];
                    keep_c[n_keep] = cand_c[i];
                    keep_w[n_keep] = new_w;
                    ++n_keep;
                }
            }
        }
    }

    const int ch_depth = depth + 1;
    const u32 ch_kind_sh = static_cast<u32>(sh);
    const bool ch_do_cache = ctx.use_cache && (ch_depth >= 2);

    if (n_keep == 0) {
        for (int t = t_min; t < T; ++t) {
            out_tp[t] = 0.0F;
            out_wp[t] = 0.0F;
            out_ev[t] = 0.0F;
        }
    } else if (n_keep == 1) {
        const int cur_f = static_cast<int>(keep_f[0]);
        const int c = static_cast<int>(keep_c[0]);
        const int suit5 = (cur_f == 4) ? 0 : ((cur_f == 13) ? 1 : ((cur_f == 22) ? 2 : -1));
        int t37 = cur_f;
        if (suit5 >= 0 && c == 1 && (((hz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
            t37 = 34 + suit5;
        }
        u32 nhm = hm;
        u32 nhp = hp;
        u32 nhs = hs;
        u32 nhz = hz;
        swar_sub_t37(nhm, nhp, nhs, nhz, t37);
        const u32 ch_h0 = ch_do_cache ? hash_sp_key(nhm, nhp, nhs, nhz, dk, ch_kind_sh) : 0U;
        const bool hit = ch_do_cache &&
            ctx.cache->lookup_h(
                ch_h0,
                nhm,
                nhp,
                nhs,
                nhz,
                dk,
                ch_kind_sh,
                sh,
                t_min,
                T,
                out_tp,
                out_wp,
                out_ev
            );
        if (!hit) {
            const SpHandKey chk{nhm, nhp, nhs, nhz, dk, ch_h0};
            const SpParentStep step{&sb, cur_f, c, -1, keep_w[0]};
            sp_eval_draw_miss(ctx, chk, sh, ch_depth, out, &step);
        }
        for (int t = t_min; t < T; ++t) {
            if (out_ev[t] < 0.0F) {
                out_ev[t] = 0.0F;
            }
        }
    } else {
        const int len = T - t_min;
        std::int64_t best_key[kMortalMaxSpTurns];
        {
            const int cur_f = static_cast<int>(keep_f[0]);
            const int c = static_cast<int>(keep_c[0]);
            const int suit5 = (cur_f == 4) ? 0 : ((cur_f == 13) ? 1 : ((cur_f == 22) ? 2 : -1));
            int t37 = cur_f;
            if (suit5 >= 0 && c == 1 && (((hz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
                t37 = 34 + suit5;
            }
            u32 nhm = hm;
            u32 nhp = hp;
            u32 nhs = hs;
            u32 nhz = hz;
            swar_sub_t37(nhm, nhp, nhs, nhz, t37);
            const u32 ch_h0 = ch_do_cache ? hash_sp_key(nhm, nhp, nhs, nhz, dk, ch_kind_sh) : 0U;
            const bool hit = ch_do_cache &&
                ctx.cache->lookup_h(
                    ch_h0,
                    nhm,
                    nhp,
                    nhs,
                    nhz,
                    dk,
                    ch_kind_sh,
                    sh,
                    t_min,
                    T,
                    out_tp,
                    out_wp,
                    out_ev
                );
            if (!hit) {
                const SpHandKey chk{nhm, nhp, nhs, nhz, dk, ch_h0};
                const SpParentStep step{&sb, cur_f, c, -1, keep_w[0]};
                sp_eval_draw_miss(ctx, chk, sh, ch_depth, out, &step);
            }
            const std::int64_t pri0 =
                static_cast<std::int64_t>(kDiscardPriKey[static_cast<std::size_t>(t37)]);
            for (int t = t_min; t < T; ++t) {
                const float ce = (out_ev[t] < 0.0F) ? 0.0F : out_ev[t];
                out_ev[t] = ce;
                best_key[t] = (static_cast<std::int64_t>(static_cast<int>(ce)) << 16) | pri0;
            }
        }

        SpTurnOut c_out;
        for (int i = 1; i < n_keep; ++i) {
            const int cur_f = static_cast<int>(keep_f[i]);
            const int c = static_cast<int>(keep_c[i]);
            const int suit5 = (cur_f == 4) ? 0 : ((cur_f == 13) ? 1 : ((cur_f == 22) ? 2 : -1));
            int t37 = cur_f;
            if (suit5 >= 0 && c == 1 && (((hz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
                t37 = 34 + suit5;
            }
            u32 nhm = hm;
            u32 nhp = hp;
            u32 nhs = hs;
            u32 nhz = hz;
            swar_sub_t37(nhm, nhp, nhs, nhz, t37);
            const u32 ch_h0 = ch_do_cache ? hash_sp_key(nhm, nhp, nhs, nhz, dk, ch_kind_sh) : 0U;
            const float* hit_ptr = ch_do_cache
                ? ctx.cache->lookup_ptr_h(ch_h0, nhm, nhp, nhs, nhz, dk, ch_kind_sh)
                : nullptr;
            const std::int64_t pri_new =
                static_cast<std::int64_t>(kDiscardPriKey[static_cast<std::size_t>(t37)]);

            if (hit_ptr != nullptr) {
                if (sh > 0) {
                    const float* h_tp = hit_ptr;
                    const float* h_wp = hit_ptr + len;
                    const float* h_ev = h_wp + len;
                    for (int k = 0; k < len; ++k) {
                        const int t = t_min + k;
                        const float ce = (h_ev[k] < 0.0F) ? 0.0F : h_ev[k];
                        const std::int64_t kn =
                            (static_cast<std::int64_t>(static_cast<int>(ce)) << 16) | pri_new;
                        const bool better = (kn > best_key[t]);
                        best_key[t] = better ? kn : best_key[t];
                        out_tp[t] = better ? h_tp[k] : out_tp[t];
                        out_wp[t] = better ? h_wp[k] : out_wp[t];
                        out_ev[t] = better ? ce : out_ev[t];
                    }
                } else {
                    const float* h_wp = hit_ptr;
                    const float* h_ev = hit_ptr + len;
                    for (int k = 0; k < len; ++k) {
                        const int t = t_min + k;
                        const float ce = (h_ev[k] < 0.0F) ? 0.0F : h_ev[k];
                        const std::int64_t kn =
                            (static_cast<std::int64_t>(static_cast<int>(ce)) << 16) | pri_new;
                        const bool better = (kn > best_key[t]);
                        best_key[t] = better ? kn : best_key[t];
                        out_wp[t] = better ? h_wp[k] : out_wp[t];
                        out_ev[t] = better ? ce : out_ev[t];
                    }
                }
            } else {
                const SpHandKey chk{nhm, nhp, nhs, nhz, dk, ch_h0};
                const SpParentStep step{&sb, cur_f, c, -1, keep_w[i]};
                sp_eval_draw_miss(ctx, chk, sh, ch_depth, c_out, &step);
                if (sh > 0) {
                    for (int t = t_min; t < T; ++t) {
                        const float ce = (c_out.ev[t] < 0.0F) ? 0.0F : c_out.ev[t];
                        const std::int64_t kn =
                            (static_cast<std::int64_t>(static_cast<int>(ce)) << 16) | pri_new;
                        const bool better = (kn > best_key[t]);
                        best_key[t] = better ? kn : best_key[t];
                        out_tp[t] = better ? c_out.tp[t] : out_tp[t];
                        out_wp[t] = better ? c_out.wp[t] : out_wp[t];
                        out_ev[t] = better ? ce : out_ev[t];
                    }
                } else {
                    for (int t = t_min; t < T; ++t) {
                        const float ce = (c_out.ev[t] < 0.0F) ? 0.0F : c_out.ev[t];
                        const std::int64_t kn =
                            (static_cast<std::int64_t>(static_cast<int>(ce)) << 16) | pri_new;
                        const bool better = (kn > best_key[t]);
                        best_key[t] = better ? kn : best_key[t];
                        out_wp[t] = better ? c_out.wp[t] : out_wp[t];
                        out_ev[t] = better ? ce : out_ev[t];
                    }
                }
            }
        }
    }

    if (do_cache) {
        ctx.cache->store_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev);
    }
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
