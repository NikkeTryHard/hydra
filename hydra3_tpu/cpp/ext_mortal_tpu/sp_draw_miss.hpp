#pragma once

namespace hydra3::tpu_ext {
namespace detail {
inline void sp_eval_draw_miss_tail(
    SpCpuCtx& ctx,
    const SpHandKey& hk,
    int sh,
    int depth,
    int T,
    int t_min,
    u32 kind_sh,
    const ShantenBase6& sb,
    const u8* item_t37,
    const u8* item_cnt,
    const u8* item_old_c,
    const u32* item_row_w,
    int n_items,
    int sum_req,
    SpTurnOut& out,
    bool do_cache
) noexcept {
    const u32 hm = hk.hm;
    const u32 hp = hk.hp;
    const u32 hs = hk.hs;
    const u32 hz = hk.hz;
    const u32 dk = hk.dk;
    const u32 h0 = hk.h0;
    float* const out_tp = out.tp;
    float* const out_wp = out.wp;
    float* const out_ev = out.ev;
    const int sreq_c = (sum_req < 124) ? sum_req : 123;
    const float* m_row = get_not_tsumo_row(ctx, sreq_c);
    float g_tp[kMortalMaxSpTurns] = {};
    float g_wp[kMortalMaxSpTurns] = {};
    float g_ev[kMortalMaxSpTurns] = {};
    SpTurnOut c_out;

    const int ch_sh = sh - 1;
    const int ch_depth = depth + 1;
    const int ch_t_min = ctx.root_sh - ch_sh;
    const int ch_len = T - ch_t_min;
    const u32 ch_kind_sh = (1U << 4U) | static_cast<u32>(ch_sh);
    const bool ch_do_cache = ctx.use_cache && (ch_depth >= 2);

    for (int i = 0; i < n_items; ++i) {
        const int t37 = static_cast<int>(item_t37[i]);
        u32 nhm = hm;
        u32 nhp = hp;
        u32 nhs = hs;
        u32 nhz = hz;
        swar_add_t37(nhm, nhp, nhs, nhz, t37);
        const u32 ndk = insert_drawn_sorted(dk, static_cast<u8>(t37));
        const u32 ch_h0 = ch_do_cache ? hash_sp_key(nhm, nhp, nhs, nhz, ndk, ch_kind_sh) : 0U;
        const float* hit_ptr = ch_do_cache
            ? ctx.cache->lookup_ptr_h(ch_h0, nhm, nhp, nhs, nhz, ndk, ch_kind_sh)
            : nullptr;

        const int cnt = static_cast<int>(item_cnt[i]);
        const float* tp_row = ctx.tsumo_p[cnt - 1];
        if (hit_ptr != nullptr) {
            if (sh == 1) {
                const float* h_wp = hit_ptr;
                const float* h_ev = hit_ptr + ch_len;
                for (int t = t_min; t < T; ++t) {
                    const float m = m_row[t];
                    if (m <= 0.0F) {
                        break;
                    }
                    const float w = tp_row[t] * m;
                    g_tp[t] += w;
                    if (t + 1 < T) {
                        const int k = t - t_min;
                        g_wp[t] += w * h_wp[k];
                        g_ev[t] += w * h_ev[k];
                    }
                }
            } else {
                const float* h_tp = hit_ptr;
                const float* h_wp = hit_ptr + ch_len;
                const float* h_ev = h_wp + ch_len;
                for (int t = t_min; t < T; ++t) {
                    const float m = m_row[t];
                    if (m <= 0.0F) {
                        break;
                    }
                    const float w = tp_row[t] * m;
                    if (t + 1 < T) {
                        const int k = t - t_min;
                        g_tp[t] += w * h_tp[k];
                        g_wp[t] += w * h_wp[k];
                        g_ev[t] += w * h_ev[k];
                    }
                }
            }
        } else {
            const int f = to_tile_type(t37);
            const u8 prev_wf = ctx.cur_wall[f];
            const u8 prev_aka = ctx.cur_aka_wall;
            if (prev_wf > 0U) {
                ctx.cur_wall[f] = static_cast<u8>(prev_wf - 1U);
            }
            if (t37 >= 34) {
                ctx.cur_aka_wall &= static_cast<u8>(~(1U << static_cast<u32>(t37 - 34)));
            }
            const SpHandKey chk{nhm, nhp, nhs, nhz, ndk, ch_h0};
            const SpParentStep step{&sb, f, static_cast<int>(item_old_c[i]), 1, item_row_w[i]};
            sp_eval_discard_miss(ctx, chk, ch_sh, ch_depth, c_out, &step);
            ctx.cur_wall[f] = prev_wf;
            ctx.cur_aka_wall = prev_aka;

            for (int t = t_min; t < T; ++t) {
                const float m = m_row[t];
                if (m <= 0.0F) {
                    break;
                }
                const float w = tp_row[t] * m;
                const bool has_next = (t + 1 < T);
                if (sh == 1) {
                    g_tp[t] += w;
                } else if (has_next) {
                    g_tp[t] += w * c_out.tp[t + 1];
                }
                if (has_next) {
                    g_wp[t] += w * c_out.wp[t + 1];
                    g_ev[t] += w * c_out.ev[t + 1];
                }
            }
        }
    }

    float s_tp = 0.0F;
    float s_wp = 0.0F;
    float s_ev = 0.0F;
    for (int t = T - 1; t >= t_min; --t) {
        s_tp += g_tp[t];
        s_wp += g_wp[t];
        s_ev += g_ev[t];
        const float m = m_row[t];
        if (m > 0.0F) {
            const float inv_m = 1.0F / m;
            out_tp[t] = s_tp * inv_m;
            out_wp[t] = s_wp * inv_m;
            out_ev[t] = s_ev * inv_m;
        } else {
            out_tp[t] = 0.0F;
            out_wp[t] = 0.0F;
            out_ev[t] = 0.0F;
        }
    }

    if (do_cache) {
        ctx.cache->store_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev);
    }
}

inline void sp_eval_draw_miss(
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
    const u32 kind_sh = static_cast<u32>(sh);
    const bool do_cache = ctx.use_cache && (depth >= 2);
    float* const out_tp = out.tp;
    float* const out_wp = out.wp;
    float* const out_ev = out.ev;

    ShantenBase6 sb;
    const u32 hand_words[4] = {hm, hp, hs, hz};
    const int target_sh = sh - 1;
    u8 item_t37[37];
    u8 item_cnt[37];
    u8 item_old_c[37];
    u32 item_row_w[37];
    int n_items = 0;
    int sum_req = 0;
    u64 rmask = 0ULL;

    if (sh == 0) {
        sp_eval_draw_miss_sh0(ctx, hk, sh, depth, out, pstep);
        return;
    }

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
    const bool can_chiitoi_c0 = may_chiitoi && (sb.base_kinds < 7U);
    const bool can_kokushi_c0 = may_kokushi;
    const bool std_possible =
        (!may_chiitoi && !may_kokushi) || (shanten_std_from_sb_halves(sb) <= sh);

    u8 cand_f[34];
    u8 cand_c[34];
    u8 cand_wcnt[34];
    u8 cand_forced[34];
    int cand_code[34];
    int suit_end[4];
    int n_cand = 0;

#if HYDRA3_MORTAL_SIMD_X86
    const __m128i target_v = _mm_set1_epi8(static_cast<char>(target_sh + 1));
    const __m128i ones_v = _mm_set1_epi8(1);
#else
    const int target_v = target_sh + 1;
#endif

    // A closed quad (c == 4) blocks pairing/melding the 4th copy under the 4-copy cap,
    // so any isolated c == 0 face in any suit can improve standard shanten (e.g. tanki proto-pair).
    const bool has_quad = ((((hm | hp | hs) & 0x04924924U) | (hz & 0x00124924U)) != 0U);

    for (int s = 0; s < 4; ++s) {
        const u32 w = hand_words[s];
        const int base_f = s * 9;
        const int base_code = sb.code[s];
        bool std_suit_ok = std_possible;
        bool tight_no_2 = false;
#if HYDRA3_MORTAL_SIMD_X86
        if (std_suit_ok) {
            const __m128i cur_s = unpack_sh_row_sse(sb.row_w[s]);
            const __m128i d_lb = _mm_subs_epu8(cur_s, ones_v);
            if (!combine_sh_dp_le_sse(d_lb, sb.excl_comb[s], target_v)) {
                std_suit_ok = false;
            } else if (s < 3 && !has_quad) {
#if defined(__SSE4_1__)
                const __m128i d_ge2 =
                    _mm_blendv_epi8(_mm_set1_epi8(127), d_lb, _mm_cmpgt_epi8(cur_s, ones_v));
                tight_no_2 = !combine_sh_dp_le_sse(d_ge2, sb.excl_comb[s], target_v);
#endif
            }
        }
#endif
        if (!std_suit_ok && !may_chiitoi && !may_kokushi) {
            suit_end[s] = n_cand;
            continue;
        }
        u32 active = 0U;
        if (s < 3) {
            constexpr u32 kSuitLsb = 0x01249249U;
            if (can_chiitoi_c0) {
                active = kSuitLsb;
            } else {
                if (std_suit_ok) {
                    if (has_quad) {
                        active = kSuitLsb;
                    } else {
                        const u32 nz = (w | (w >> 1U) | (w >> 2U)) & kSuitLsb;
                        active = tight_no_2
                            ? ((nz | (nz << 3U) | (nz >> 3U)) & kSuitLsb)
                            : ((nz | (nz << 3U) | (nz << 6U) | (nz >> 3U) | (nz >> 6U)) & kSuitLsb);
                    }
                }
                if (may_chiitoi) {
                    active |= (w & ~(w >> 1U) & ~(w >> 2U)) & kSuitLsb;
                }
                if (can_kokushi_c0) {
                    active |= 0x01000001U;
                }
            }
        } else {
            constexpr u32 kHonorLsb = 0x00049249U;
            if (can_chiitoi_c0 || can_kokushi_c0 || (std_suit_ok && has_quad)) {
                active = kHonorLsb;
            } else if (std_suit_ok) {
                active = (w ^ (w >> 1U)) & kHonorLsb;
            } else if (may_chiitoi) {
                active = (w & ~(w >> 1U) & ~(w >> 2U)) & kHonorLsb;
            }
        }
        while (active != 0U) {
            const u32 bit = static_cast<u32>(std::countr_zero(active));
            active &= (active - 1U);
            const int r = static_cast<int>((bit * 11U) >> 5U);
            const int c = static_cast<int>((w >> bit) & 7U);
            const int f = base_f + r;
            const int w_cnt = static_cast<int>(ctx.cur_wall[f]);
            if (w_cnt <= 0 || c >= 4) {
                continue;
            }
            bool forced = false;
            if (may_chiitoi && (c == 1 || (c == 0 && can_chiitoi_c0))) {
                forced = true;
            } else if (
                may_kokushi && kFaceIsOrphan[static_cast<std::size_t>(f)] != 0U &&
                (c == 0 || (c == 1 && sb.base_opairs == 0U))
            ) {
                forced = true;
            }
            if (!forced && !std_suit_ok) {
                continue;
            }
            const int new_code = base_code + kFaceGroupDelta[static_cast<std::size_t>(f)];
            cand_f[n_cand] = static_cast<u8>(f);
            cand_c[n_cand] = static_cast<u8>(c);
            cand_wcnt[n_cand] = static_cast<u8>(w_cnt);
            cand_forced[n_cand] = forced ? 1U : 0U;
            cand_code[n_cand] = new_code;
            __builtin_prefetch(&ctx.tables->shanten[new_code], 0, 1);
            ++n_cand;
        }
        suit_end[s] = n_cand;
    }

    const u32* const sh_tbl = ctx.tables->shanten;
    if (!may_chiitoi && !may_kokushi) {
#if defined(__AVX2__)
        const __m256i target2 = _mm256_set1_epi8(static_cast<char>(target_sh + 1));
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
                    sp_push_draw_item(
                        ctx.cur_aka_wall,
                        static_cast<int>(cand_f[i]),
                        static_cast<int>(cand_c[i]),
                        static_cast<int>(cand_wcnt[i]),
                        w0,
                        rmask,
                        sum_req,
                        item_t37,
                        item_cnt,
                        item_old_c,
                        item_row_w,
                        n_items
                    );
                }
                if ((mask2 >> 16U) != 0U) {
                    sp_push_draw_item(
                        ctx.cur_aka_wall,
                        static_cast<int>(cand_f[i + 1]),
                        static_cast<int>(cand_c[i + 1]),
                        static_cast<int>(cand_wcnt[i + 1]),
                        w1,
                        rmask,
                        sum_req,
                        item_t37,
                        item_cnt,
                        item_old_c,
                        item_row_w,
                        n_items
                    );
                }
            }
            if (i < end) {
                const u32 w0 = sh_tbl[cand_code[i]];
                if (combine_sh_dp_le_sse(unpack_sh_row_sse(w0), excl_s, target_v)) {
                    sp_push_draw_item(
                        ctx.cur_aka_wall,
                        static_cast<int>(cand_f[i]),
                        static_cast<int>(cand_c[i]),
                        static_cast<int>(cand_wcnt[i]),
                        w0,
                        rmask,
                        sum_req,
                        item_t37,
                        item_cnt,
                        item_old_c,
                        item_row_w,
                        n_items
                    );
                }
                ++i;
            }
#else
            for (; i < end; ++i) {
                const u32 new_w = sh_tbl[cand_code[i]];
                if (!shanten_std_le_target_fast(sb, s, new_w, target_v)) {
                    continue;
                }
                sp_push_draw_item(
                    ctx.cur_aka_wall,
                    static_cast<int>(cand_f[i]),
                    static_cast<int>(cand_c[i]),
                    static_cast<int>(cand_wcnt[i]),
                    new_w,
                    rmask,
                    sum_req,
                    item_t37,
                    item_cnt,
                    item_old_c,
                    item_row_w,
                    n_items
                );
            }
#endif
        }
    } else {
        int i = 0;
        for (int s = 0; s < 4; ++s) {
            const int end = suit_end[s];
            for (; i < end; ++i) {
                const u32 new_w = sh_tbl[cand_code[i]];
                if (cand_forced[i] == 0U && !shanten_std_le_target_fast(sb, s, new_w, target_v)) {
                    continue;
                }
                sp_push_draw_item(
                    ctx.cur_aka_wall,
                    static_cast<int>(cand_f[i]),
                    static_cast<int>(cand_c[i]),
                    static_cast<int>(cand_wcnt[i]),
                    new_w,
                    rmask,
                    sum_req,
                    item_t37,
                    item_cnt,
                    item_old_c,
                    item_row_w,
                    n_items
                );
            }
        }
    }
    if (depth == 0) {
        ctx.root_rmask = rmask;
        ctx.root_rcnt = sum_req;
    }

    if (n_items <= 0) {
        for (int t = t_min; t < T; ++t) {
            out_tp[t] = 0.0F;
            out_wp[t] = 0.0F;
            out_ev[t] = 0.0F;
        }
        if (do_cache) {
            ctx.cache
                ->store_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev);
        }
        return;
    }

    if (sh == 1 && T == ctx.root_sh) {
        const int t_last = T - 1;
        out_tp[t_last] = 0.0F;
        out_wp[t_last] = 0.0F;
        out_ev[t_last] = 0.0F;
        const int sreq_c = (sum_req < 124) ? sum_req : 123;
        const float* m_row = get_not_tsumo_row(ctx, sreq_c);
        const float m = m_row[t_last];
        if (m > 0.0F) {
            const float inv_m = 1.0F / m;
            float acc_tp = 0.0F;
            for (int i = 0; i < n_items; ++i) {
                const int cnt = static_cast<int>(item_cnt[i]);
                acc_tp += (ctx.tsumo_p[cnt - 1][t_last] * m) * inv_m;
            }
            out_tp[t_last] = acc_tp;
        }
        if (do_cache) {
            ctx.cache
                ->store_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev);
        }
        return;
    }

    sp_eval_draw_miss_tail(
        ctx,
        hk,
        sh,
        depth,
        T,
        t_min,
        kind_sh,
        sb,
        item_t37,
        item_cnt,
        item_old_c,
        item_row_w,
        n_items,
        sum_req,
        out,
        do_cache
    );
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
