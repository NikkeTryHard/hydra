#pragma once

namespace hydra3::tpu_ext {
namespace detail {

struct SpTurnOut {
    float tp[kMortalMaxSpTurns] = {};
    float wp[kMortalMaxSpTurns] = {};
    float ev[kMortalMaxSpTurns] = {};
};

struct SpHandKey {
    u32 hm = 0U;
    u32 hp = 0U;
    u32 hs = 0U;
    u32 hz = 0U;
    u32 dk = 0U;
    u32 h0 = 0U;
};

struct SpParentStep {
    const ShantenBase6* parent_sb = nullptr;
    int changed_f = -1;
    int changed_old_c = 0;
    int changed_delta = 0;
    u32 changed_row_w = 0U;
};

struct SpCpuCtx {
    const ExtractedState* e = nullptr;
    const Tables* tables = nullptr;
    MortalThreadCache* cache = nullptr;
    SpMeldInfo meld_info{};
    const float (*tsumo_p)[kMortalMaxSpTurns] = nullptr;
    float (*not_tsumo_p)[kMortalMaxSpTurns] = nullptr;
    u64 not_tsumo_ready[2] = {0ULL, 0ULL};
    u64 root_rmask = 0ULL;
    int root_rcnt = 0;
    u8* cur_wall = nullptr;
    const i8* dora34 = nullptr;
    u8 cur_aka_wall = 0U;
    int n_left = 0;
    int T = 0;
    int root_sh = 0;
    int len_div3 = 0;
    int prev_w = 0;
    int seat_w = 0;
    bool calc_haitei = false;
    bool assume_riichi = false;
    bool calc_w_riichi = false;
    bool is_oya = false;
    bool use_cache = false;
};

// Bit-exact lazy row generator for not_tsumo_p[sreq_c][0..T-1] (eliminates ~90% of FP divisions).
inline const float* get_not_tsumo_row(SpCpuCtx& ctx, int sreq_c) noexcept {
    const int wi = sreq_c >> 6;
    const u64 bit = 1ULL << static_cast<u32>(sreq_c & 63);
    float* row = ctx.not_tsumo_p[sreq_c];
    if ((ctx.not_tsumo_ready[wi] & bit) == 0ULL) {
        ctx.not_tsumo_ready[wi] |= bit;
        float acc = 1.0F;
        row[0] = 1.0F;
        const int n_left = ctx.n_left;
        const int T = ctx.T;
        for (int j = 0; j + 1 < T; ++j) {
            const int num = n_left - sreq_c - j;
            const int den = n_left - j;
            if (num > 0 && den > 0) {
                acc *= static_cast<float>(num) / static_cast<float>(den);
                row[j + 1] = acc;
            } else {
                acc = 0.0F;
                row[j + 1] = 0.0F;
            }
        }
    }
    return row;
}

struct LeafUraBase {
    int hand_dora = 0;
    int red_fan = 0;
    int tot_w = 0;
    int n1 = 0;
    int n2 = 0;
    int n3 = 0;
    int n4 = 0;
};

inline bool compute_leaf_scores(
    const SpCpuCtx& ctx,
    const ShantenBase6& sb,
    const LeafUraBase& ub,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    int win_t37,
    float out_sc4[4]
) noexcept {
    const int wf = to_tile_type(win_t37);
    const int c_old = swar_cnt(hm, hp, hs, hz, wf);
    u32 wm = hm;
    u32 wp = hp;
    u32 ws = hs;
    u32 wz = hz;
    swar_add_t37(wm, wp, ws, wz, win_t37);

    const YakuValue yv = sp_leaf_yaku_tsumo(
        *ctx.tables,
        ctx.meld_info,
        sb,
        ctx.dora34,
        wm,
        wp,
        ws,
        wz,
        win_t37,
        wf,
        ctx.prev_w,
        ctx.seat_w,
        ctx.assume_riichi,
        ub.hand_dora,
        ub.red_fan
    );
    if (!yv.has_yaku) {
        return false;
    }
    if (yv.fu == 0) {
        const float ypts =
            static_cast<float>((ctx.is_oya ? 48000 : 32000) * ((yv.fan > 0) ? yv.fan : 1));
        out_sc4[0] = ypts;
        out_sc4[1] = ypts;
        out_sc4[2] = ypts;
        out_sc4[3] = ypts;
        return true;
    }

    const int fu = yv.fu;
    const int han = yv.fan;
    const int fu_idx = (fu == 25) ? 15 : ((fu >= 20 && fu <= 160) ? (((fu - 20) * 205) >> 11) : -1);

    if (ctx.assume_riichi && ctx.e->n_dora_ind == 1U) {
        const int dec_wf = (ctx.cur_wall[wf] > 0U) ? 1 : 0;
        const int tot_w = ub.tot_w - dec_wf;
        int n_arr[5] = {0, ub.n1, ub.n2, ub.n3, ub.n4};
        const int wc_pf = static_cast<int>(ctx.cur_wall[dora_prev(wf)]);
        if (c_old >= 1 && c_old <= 4) {
            n_arr[c_old] -= wc_pf;
        }
        const int c_new = c_old + 1;
        if (c_new >= 1 && c_new <= 4) {
            n_arr[c_new] += wc_pf;
        }
        if (dec_wf != 0) {
            const int c_nxt = swar_cnt(hm, hp, hs, hz, dora_next(wf));
            if (c_nxt >= 1 && c_nxt <= 4) {
                --n_arr[c_nxt];
            }
        }
        const int n1 = n_arr[1];
        const int n2 = n_arr[2];
        const int n3 = n_arr[3];
        const int n4 = n_arr[4];
        const int sum_ind = n1 + n2 + n3 + n4;
        const int n0 = (tot_w > sum_ind) ? (tot_w - sum_ind) : 0;
        const float inv_w = (tot_w > 0) ? (1.0F / static_cast<float>(tot_w)) : 0.0F;
        const float p0 = static_cast<float>(n0) * inv_w;
        const float p1 = static_cast<float>(n1) * inv_w;
        const float p2 = static_cast<float>(n2) * inv_w;
        const float p3 = static_cast<float>(n3) * inv_w;
        const float p4 = static_cast<float>(n4) * inv_w;
        for (int i = 0; i < 4; ++i) {
            float ev = 0.0F;
            if (n0 > 0) {
                ev += p0 * tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i);
            }
            if (n1 > 0) {
                ev += p1 * tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i + 1);
            }
            if (n2 > 0) {
                ev += p2 * tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i + 2);
            }
            if (n3 > 0) {
                ev += p3 * tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i + 3);
            }
            if (n4 > 0) {
                ev += p4 * tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i + 4);
            }
            out_sc4[i] = ev;
        }
    } else if (ctx.assume_riichi && ctx.e->n_dora_ind > 1U) {
        const int row = (ctx.e->n_dora_ind <= 5U) ? (static_cast<int>(ctx.e->n_dora_ind) - 1) : 4;
        for (int i = 0; i < 4; ++i) {
            float ev = 0.0F;
            for (int j = 0; j < 13; ++j) {
                const float p = kUradoraProb[row][j];
                if (p > 0.0F) {
                    ev += p * tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i + j);
                }
            }
            out_sc4[i] = ev;
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            out_sc4[i] = tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i);
        }
    }
    return true;
}

inline void sp_eval_discard_miss(
    SpCpuCtx& ctx,
    const SpHandKey& hk,
    int sh,
    int depth,
    SpTurnOut& out,
    const SpParentStep* pstep
) noexcept;

inline void sp_eval_draw_miss(
    SpCpuCtx& ctx,
    const SpHandKey& hk,
    int sh,
    int depth,
    SpTurnOut& out,
    const SpParentStep* pstep
) noexcept;

HYDRA3_MORTAL_ALWAYS_INLINE void sp_push_draw_item(
    u8 cur_aka_wall,
    int f,
    int c,
    int w_cnt,
    u32 new_w,
    u64& rmask,
    int& sum_req,
    u8* item_t37,
    u8* item_cnt,
    u8* item_old_c,
    u32* item_row_w,
    int& n_items
) noexcept {
    rmask |= (1ULL << static_cast<u32>(f));
    sum_req += w_cnt;
    const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
    if (suit5 >= 0 && ((cur_aka_wall >> static_cast<u32>(suit5)) & 1U) != 0U) {
        if (w_cnt >= 2) {
            item_t37[n_items] = static_cast<u8>(f);
            item_cnt[n_items] = static_cast<u8>(w_cnt - 1);
            item_old_c[n_items] = static_cast<u8>(c);
            item_row_w[n_items] = new_w;
            ++n_items;
        }
        item_t37[n_items] = static_cast<u8>(34 + suit5);
        item_cnt[n_items] = 1U;
        item_old_c[n_items] = static_cast<u8>(c);
        item_row_w[n_items] = new_w;
        ++n_items;
    } else {
        item_t37[n_items] = static_cast<u8>(f);
        item_cnt[n_items] = static_cast<u8>(w_cnt);
        item_old_c[n_items] = static_cast<u8>(c);
        item_row_w[n_items] = new_w;
        ++n_items;
    }
}

inline void sp_eval_draw_leaf(
    SpCpuCtx& ctx,
    const ShantenBase6& sb,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    const u8* item_t37,
    const u8* item_cnt,
    int n_items,
    int sum_req,
    int t_min,
    float out_wp[kMortalMaxSpTurns],
    float out_ev[kMortalMaxSpTurns]
) noexcept {
    const int T = ctx.T;
    for (int t = t_min; t < T; ++t) {
        out_wp[t] = 0.0F;
        out_ev[t] = 0.0F;
    }
    if (n_items <= 0) {
        return;
    }

    const bool ar = ctx.assume_riichi;
    const bool wr = ctx.calc_w_riichi;
    const bool ht = ctx.calc_haitei;
    const bool do_ura1 = ar && (ctx.e->n_dora_ind == 1U);

    LeafUraBase ub{};
    const u32 suit_words[4] = {
        hm & 0x07FFFFFFU,
        hp & 0x07FFFFFFU,
        hs & 0x07FFFFFFU,
        hz & 0x001FFFFFU,
    };
    int n_arr[5] = {};
    constexpr u32 kSuitLsb = 0x01249249U;
    for (int s = 0; s < 4; ++s) {
        const u32 w = suit_words[s];
        const int base_f = s * 9;
        u32 nz = (w | (w >> 1U) | (w >> 2U)) & kSuitLsb;
        while (nz != 0U) {
            const u32 bit = static_cast<u32>(std::countr_zero(nz));
            nz &= (nz - 1U);
            const int r = static_cast<int>((bit * 11U) >> 5U);
            const int c = static_cast<int>((w >> bit) & 7U);
            const int cur_f = base_f + r;
            ub.hand_dora += c * static_cast<int>(ctx.dora34[cur_f]);
            if (do_ura1 && c <= 4) {
                n_arr[c] += static_cast<int>(ctx.cur_wall[dora_prev(cur_f)]);
            }
        }
    }
    if (do_ura1) {
        ub.n1 = n_arr[1];
        ub.n2 = n_arr[2];
        ub.n3 = n_arr[3];
        ub.n4 = n_arr[4];
        ub.tot_w = ctx.n_left - ctx.root_sh;
    }
    ub.red_fan = static_cast<int>((hz >> 21U) & 1U) + static_cast<int>((hz >> 22U) & 1U) +
        static_cast<int>((hz >> 23U) & 1U) + static_cast<int>(ctx.meld_info.meld_red_fan);

    const int sreq_c = (sum_req < 124) ? sum_req : 123;
    const float* m_row = get_not_tsumo_row(ctx, sreq_c);
    float tot_w[kMortalMaxSpTurns] = {};
    float tot_ev[kMortalMaxSpTurns] = {};
    float tot_ipp[kMortalMaxSpTurns] = {};
    float tot_wr_s0 = 0.0F;
    float tot_wr_d0 = 0.0F;

    for (int i = 0; i < n_items; ++i) {
        float sc[4] = {};
        if (!compute_leaf_scores(ctx, sb, ub, hm, hp, hs, hz, static_cast<int>(item_t37[i]), sc)) {
            continue;
        }
        const float* tp_row = ctx.tsumo_p[static_cast<int>(item_cnt[i]) - 1];
        for (int t = t_min; t < T; ++t) {
            const float m = m_row[t];
            if (m <= 0.0F) {
                break;
            }
            const float w = tp_row[t] * m;
            const int ht_l = (ht && t == T - 1) ? 1 : 0;
            tot_w[t] += w;
            tot_ev[t] += w * sc[ht_l];
            if (ar && wr && t_min == 0) {
                tot_wr_s0 += w * sc[1 + ht_l];
                if (t == 0) {
                    tot_wr_d0 += w * (sc[2 + ht_l] - sc[1 + ht_l]);
                } else {
                    tot_ipp[t] += w * (sc[1 + ht_l] - sc[ht_l]);
                }
            } else if (ar) {
                tot_ipp[t] += w * (sc[1 + ht_l] - sc[ht_l]);
            }
        }
    }

    float s_wp = 0.0F;
    float s_ev = 0.0F;
    for (int t = T - 1; t >= t_min; --t) {
        s_wp += tot_w[t];
        s_ev += tot_ev[t];
        const float m = m_row[t];
        if (m > 0.0F) {
            const float inv_m = 1.0F / m;
            out_wp[t] = s_wp * inv_m;
            if (ar && wr && t == 0) {
                out_ev[0] = (tot_wr_s0 + tot_wr_d0) * inv_m;
            } else if (ar) {
                out_ev[t] = (s_ev + tot_ipp[t]) * inv_m;
            } else {
                out_ev[t] = s_ev * inv_m;
            }
        }
    }
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
