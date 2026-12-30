#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "mortal_sp_search.cuh"

namespace hydra3::ext::mortal_detail {
namespace {

__device__ __forceinline__ void populate_discard_frame(
    const MortalExtractedState& e,
    const Tables& tables,
    SpWorkerSmem& sm,
    SpFrame& fr,
    int lane
) noexcept {
    const int len_div3 = static_cast<int>(e.len_div3);
    const int cur_sh = static_cast<int>(fr.sh);
    mortal_shanten_base_init_warp(tables, fr.hm, fr.hp, fr.hs, fr.hz, len_div3, lane, sm.sh_base);
    bool keep0 = false;
    const int c0 = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, lane);
    if (c0 > 0) {
        keep0 = (mortal_shanten_inc_1tile(tables, sm.sh_base, lane, c0, -1, len_div3) == cur_sh);
    }
    const u32 mask_lo = __ballot_sync(kFullMask, keep0);
    bool keep1 = false;
    if (lane < 2) {
        const int c1 = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, 32 + lane);
        if (c1 > 0) {
            keep1 =
                (mortal_shanten_inc_1tile(tables, sm.sh_base, 32 + lane, c1, -1, len_div3) ==
                 cur_sh);
        }
    }
    const u32 mask_hi = __ballot_sync(kFullMask, keep1) & 3U;

    if (lane < kMaxSpTurns) {
        fr.tp[lane] = 0.0F;
        fr.wp[lane] = 0.0F;
        fr.ev[lane] = -1.0F;
        fr.best_t37[lane] = 0xFFU;
    }
    if (lane == 0) {
        int n = 0;
        u64 km = static_cast<u64>(mask_lo) | (static_cast<u64>(mask_hi) << 32U);
        while (km != 0ULL) {
            const int f = __ffsll(static_cast<long long>(km)) - 1;
            km &= (km - 1ULL);
            const int cnt = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, f);
            const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
            int t37 = f;
            if (suit5 >= 0 && cnt == 1 && (((fr.hz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
                t37 = 34 + suit5;
            }
            fr.item_t37[n++] = static_cast<u8>(t37);
        }
        fr.n_items = static_cast<u8>(n);
        fr.idx = 0U;
    }
    __syncwarp();
}

// O(1) memory-load + 5-step warp suffix scan replacing O(T^2) inner loop!
__device__ __forceinline__ void accum_draw_child(
    const SpSlotState& ss,
    const SpWorkerSmem& sm,
    SpFrame& dst,
    int cnt,
    int T,
    int lane
) noexcept {
    float m = 0.0F;
    float g_tp = 0.0F;
    float g_wp = 0.0F;
    float g_ev = 0.0F;
    if (lane < T) {
        m = ss.not_tsumo_p[dst.sum_req][lane];
        if (m > 0.0F) {
            const float w = ss.tsumo_p[cnt - 1][lane] * m;
            const bool has_next = (lane + 1 < T);
            if (dst.sh == 1U) {
                g_tp = w;
            } else if (has_next) {
                g_tp = w * sm.child_tp[lane + 1];
            }
            if (has_next) {
                g_wp = w * sm.child_wp[lane + 1];
                g_ev = w * sm.child_ev[lane + 1];
            }
        }
    }
    g_tp = warp_suffix_sum(g_tp, lane, T);
    g_wp = warp_suffix_sum(g_wp, lane, T);
    g_ev = warp_suffix_sum(g_ev, lane, T);
    if (lane < T && m > 0.0F) {
        const float inv_m = 1.0F / m;
        dst.tp[lane] += g_tp * inv_m;
        dst.wp[lane] += g_wp * inv_m;
        dst.ev[lane] += g_ev * inv_m;
    }
    __syncwarp();
}

template <typename CachePolicy>
__device__ __forceinline__ void eval_draw_iterative(
    const MortalExtractedState& e,
    const Tables& tables,
    const SpSlotState& ss,
    SpWorkerSmem& sm,
    const CachePolicy& cache,
    u32 init_hm,
    u32 init_hp,
    u32 init_hs,
    u32 init_hz,
    u32 init_dk,
    u8 start_kind,
    int start_sh,
    int lane
) noexcept {
    const int T = static_cast<int>(sm.T);
    const bool use_cache = (start_sh >= 1 || start_kind != 0U);
    int sp = 0;
    if (lane == 0) {
        SpFrame& r = sm.stack[0];
        r.hm = init_hm;
        r.hp = init_hp;
        r.hs = init_hs;
        r.hz = init_hz;
        r.drawn_key = init_dk;
        r.kind = start_kind;
        r.sh = static_cast<u8>(start_sh);
    }
    __syncwarp();
    if (start_kind == 0U) {
        populate_draw_frame(e, tables, sm, sm.stack[0], lane);
    } else {
        populate_discard_frame(e, tables, sm, sm.stack[0], lane);
    }

    while (sp >= 0) {
        SpFrame& fr = sm.stack[sp];
        if (fr.idx >= fr.n_items) {
            // Cache all sub-frames (sp > 0, including sh == 0 DRAW(0)/DISCARD(0)).
            // Root frame sp == 0 (root DRAW(sh) or unique depth-1 (d_i, t_1) DISCARD(2)) is
            // mathematically never queried by any other task, so skipping sp == 0 avoids useless
            // cache writes and keeps load factor lower.
            if (use_cache && sp > 0) {
                cache.store(fr, T, lane);
            }
            if (lane < kMaxSpTurns) {
                sm.child_tp[lane] = fr.tp[lane];
                sm.child_wp[lane] = fr.wp[lane];
                sm.child_ev[lane] = (fr.ev[lane] < 0.0F) ? 0.0F : fr.ev[lane];
            }
            __syncwarp();
            --sp;
            if (sp < 0)
                break;

            SpFrame& par = sm.stack[sp];
            const int item_i = static_cast<int>(par.idx) - 1;
            if (par.kind == 0U) {
                accum_draw_child(ss, sm, par, static_cast<int>(par.item_cnt[item_i]), T, lane);
            } else {
                const int t37 = static_cast<int>(par.item_t37[item_i]);
                if (lane < T) {
                    const int new_v = static_cast<int>(sm.child_ev[lane]);
                    const int cur_v =
                        (par.best_t37[lane] == 0xFFU) ? -1 : static_cast<int>(par.ev[lane]);
                    bool better = (par.best_t37[lane] == 0xFFU) || (new_v > cur_v);
                    if (!better && new_v == cur_v) {
                        better = mortal_discard_priority_key(t37) >
                            mortal_discard_priority_key(static_cast<int>(par.best_t37[lane]));
                    }
                    if (better) {
                        par.best_t37[lane] = static_cast<u8>(t37);
                        par.tp[lane] = sm.child_tp[lane];
                        par.wp[lane] = sm.child_wp[lane];
                        par.ev[lane] = sm.child_ev[lane];
                    }
                }
                __syncwarp();
            }
            continue;
        }

        if (fr.kind == 0U && fr.sh == 0U) {
            // Warp-parallel DRAW(0) winning-tile yaku_evaluate across lanes 0..n_items-1,
            // accumulated in exact ascending item order (bit-exact parity with serial CPU)!
            const int n_items = static_cast<int>(fr.n_items);
            const bool ar = (sm.assume_riichi != 0U);
            const bool wr = (sm.calc_w_riichi != 0U);
            const bool ht = (sm.calc_haitei != 0U);
            const int ht_l = (ht && lane == T - 1) ? 1 : 0;
            float m = 0.0F;
            if (lane < T) {
                m = ss.not_tsumo_p[fr.sum_req][lane];
            }
            const float inv_m = (lane < T && m > 0.0F) ? (1.0F / m) : 0.0F;
            for (int base_i = 0; base_i < n_items; base_i += 32) {
                const int idx_i = base_i + lane;
                bool valid = false;
                if (idx_i < n_items) {
                    const int wt37 = static_cast<int>(fr.item_t37[idx_i]);
                    valid = compute_leaf_scores_lane(
                        e,
                        tables,
                        sm,
                        fr.hm,
                        fr.hp,
                        fr.hs,
                        fr.hz,
                        wt37,
                        sm.leaf_sc[lane]
                    );
                }
                u32 vmask = __ballot_sync(kFullMask, valid);
                __syncwarp();
                while (vmask != 0U) {
                    const int k = __ffs(static_cast<int>(vmask)) - 1;
                    vmask &= (vmask - 1U);
                    const int cnt = static_cast<int>(fr.item_cnt[base_i + k]);
                    const float* sc = sm.leaf_sc[k];
                    float w = 0.0F;
                    float g_ev = 0.0F;
                    if (lane < T && m > 0.0F) {
                        w = ss.tsumo_p[cnt - 1][lane] * m;
                        g_ev = w * sc[ht_l];
                    }
                    const float s_wp = warp_suffix_sum(w, lane, T);
                    float s_ev = warp_suffix_sum(g_ev, lane, T);
                    if (ar && wr) {
                        const float g_ev_wr = (lane < T && m > 0.0F) ? (w * sc[1 + ht_l]) : 0.0F;
                        const float s_ev_wr = warp_suffix_sum(g_ev_wr, lane, T);
                        if (lane == 0) {
                            s_ev = s_ev_wr + w * (sc[2 + ht_l] - sc[1 + ht_l]);
                        } else if (lane < T && m > 0.0F) {
                            s_ev += w * (sc[1 + ht_l] - sc[ht_l]);
                        }
                    } else if (ar && lane < T && m > 0.0F) {
                        s_ev += w * (sc[1 + ht_l] - sc[ht_l]);
                    }
                    if (lane < T && m > 0.0F) {
                        fr.wp[lane] += s_wp * inv_m;
                        fr.ev[lane] += s_ev * inv_m;
                    }
                }
                __syncwarp();
            }
            __syncwarp();
            if (lane == 0) {
                fr.idx = fr.n_items;
            }
            __syncwarp();
            continue;
        }

        const int cur_i = static_cast<int>(fr.idx);
        const int t37 = static_cast<int>(fr.item_t37[cur_i]);
        __syncwarp();
        if (lane == 0) {
            fr.idx = static_cast<u8>(cur_i + 1);
        }
        __syncwarp();

        if (fr.kind == 0U) {
            // Non-leaf DRAW(sh > 0): lookup DISCARD(sh - 1), INCLUDING sh - 1 == 0!
            u32 nhm = fr.hm, nhp = fr.hp, nhs = fr.hs, nhz = fr.hz;
            mortal_swar_add_t37(nhm, nhp, nhs, nhz, t37);
            const u32 ndk = insert_drawn_sorted(fr.drawn_key, static_cast<u8>(t37));
            const u8 nsh = static_cast<u8>(fr.sh - 1U);
            if (use_cache && cache.lookup(nhm, nhp, nhs, nhz, ndk, 1U, nsh, T, lane, sm)) {
                accum_draw_child(ss, sm, fr, static_cast<int>(fr.item_cnt[cur_i]), T, lane);
            } else {
                ++sp;
                if (lane == 0) {
                    SpFrame& ch = sm.stack[sp];
                    ch.hm = nhm;
                    ch.hp = nhp;
                    ch.hs = nhs;
                    ch.hz = nhz;
                    ch.drawn_key = ndk;
                    ch.kind = 1U;
                    ch.sh = nsh;
                }
                __syncwarp();
                populate_discard_frame(e, tables, sm, sm.stack[sp], lane);
            }
        } else {
            // DISCARD(sh): lookup DRAW(sh), INCLUDING sh == 0!
            u32 nhm = fr.hm, nhp = fr.hp, nhs = fr.hs, nhz = fr.hz;
            mortal_swar_sub_t37(nhm, nhp, nhs, nhz, t37);
            if (use_cache &&
                cache.lookup(nhm, nhp, nhs, nhz, fr.drawn_key, 0U, fr.sh, T, lane, sm)) {
                if (lane < T) {
                    const int new_v = static_cast<int>(sm.child_ev[lane]);
                    const int cur_v =
                        (fr.best_t37[lane] == 0xFFU) ? -1 : static_cast<int>(fr.ev[lane]);
                    bool better = (fr.best_t37[lane] == 0xFFU) || (new_v > cur_v);
                    if (!better && new_v == cur_v) {
                        better = mortal_discard_priority_key(t37) >
                            mortal_discard_priority_key(static_cast<int>(fr.best_t37[lane]));
                    }
                    if (better) {
                        fr.best_t37[lane] = static_cast<u8>(t37);
                        fr.tp[lane] = sm.child_tp[lane];
                        fr.wp[lane] = sm.child_wp[lane];
                        fr.ev[lane] = sm.child_ev[lane];
                    }
                }
                __syncwarp();
            } else {
                ++sp;
                if (lane == 0) {
                    SpFrame& ch = sm.stack[sp];
                    ch.hm = nhm;
                    ch.hp = nhp;
                    ch.hs = nhs;
                    ch.hz = nhz;
                    ch.drawn_key = fr.drawn_key;
                    ch.kind = 0U;
                    ch.sh = fr.sh;
                }
                __syncwarp();
                populate_draw_frame(e, tables, sm, sm.stack[sp], lane);
            }
        }
    }
}

__device__ __forceinline__ bool cand_better(
    const SpCandSummary& a,
    const SpCandSummary& b
) noexcept {
    if (a.ev[0] != b.ev[0])
        return a.ev[0] > b.ev[0];
    if (a.wp[0] != b.wp[0])
        return a.wp[0] > b.wp[0];
    if (a.tp[0] != b.tp[0])
        return a.tp[0] > b.tp[0];
    if (a.shanten_down != b.shanten_down)
        return a.shanten_down < b.shanten_down;
    if (a.n_req_tiles != b.n_req_tiles)
        return a.n_req_tiles > b.n_req_tiles;
    return mortal_discard_priority_key(static_cast<int>(a.t37)) >
        mortal_discard_priority_key(static_cast<int>(b.t37));
}

__device__ __forceinline__ bool cand_better_ukeire(
    const SpCandSummary& a,
    const SpCandSummary& b
) noexcept {
    if (a.shanten_down != b.shanten_down)
        return a.shanten_down < b.shanten_down;
    if (a.n_req_tiles != b.n_req_tiles)
        return a.n_req_tiles > b.n_req_tiles;
    return mortal_discard_priority_key(static_cast<int>(a.t37)) >
        mortal_discard_priority_key(static_cast<int>(b.t37));
}

}  // namespace
}  // namespace hydra3::ext::mortal_detail
