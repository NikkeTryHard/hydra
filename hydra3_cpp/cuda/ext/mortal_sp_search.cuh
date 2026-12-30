#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "mortal_sp_hopper_frames.cuh"

namespace hydra3::ext::mortal_detail {
namespace {

__device__ __forceinline__ void eval_draw_iterative_hopper(
    const MortalExtractedState& e,
    const Tables& tables,
    const SpSlotState& ss,
    SpWorkerSmemHopper& sm,
    SpCacheKey* cache_keys,
    SpCacheVal* cache_vals,
    u32 slot_u32,
    u32 launch_gen,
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
    const int root_sh = static_cast<int>(sm.root_sh);
    const bool use_cache = (start_sh >= 1 || start_kind != 0U);
    // For start_kind==0 (LO root DRAW(sh)), sp==1 is DISCARD(sh-1) with 0.000% hit rate
    // (unique root discard + unique draw); skip caching sp==1 to cut cache pollution & traffic!
    const int min_cache_sp = (start_kind == 0U) ? 2 : 1;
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
        populate_draw_frame_hopper(e, tables, sm, sm.stack[0], lane);
    } else {
        // start_kind == 1U is always HI depth-1 DISCARD(2); sh == 0 is impossible here.
        populate_discard_frame_hopper<false>(e, tables, sm, sm.stack[0], lane);
    }

    while (sp >= 0) {
        SpFrame& fr = sm.stack[sp];
        if (fr.idx >= fr.n_items) {
            if (use_cache && sp >= min_cache_sp) {
                const u32 tag =
                    (slot_u32 << 8U) | (static_cast<u32>(fr.kind) << 4U) | static_cast<u32>(fr.sh);
                sp_cache_store_hopper(
                    cache_keys,
                    cache_vals,
                    kHopperSubCacheMask,
                    fr,
                    tag,
                    launch_gen,
                    T,
                    lane
                );
            }
            if (lane < kMaxSpTurns) {
                sm.child_tp[lane] = fr.tp[lane];
                sm.child_wp[lane] = fr.wp[lane];
                sm.child_ev[lane] = (fr.ev[lane] < 0.0F) ? 0.0F : fr.ev[lane];
            }
            __syncwarp();
            --sp;
            if (sp < 0) {
                break;
            }

            SpFrame& par = sm.stack[sp];
            const int item_i = static_cast<int>(par.idx) - 1;
            if (par.kind == 0U) {
                accum_draw_child_hopper(
                    ss,
                    sm,
                    par,
                    static_cast<int>(par.item_cnt[item_i]),
                    T,
                    lane
                );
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

        // Exact T == root_sh pruning at DRAW(1): only turn t_last = T - 1 is reachable, so
        // has_next = (t_last + 1 < T) is false -> DISCARD(0)/DRAW(0) children are never read!
        if (fr.kind == 0U && fr.sh == 1U && T == root_sh) {
            const int t_last = T - 1;
            if (lane == t_last) {
                const float m = ss.not_tsumo_p[fr.sum_req][t_last];
                if (m > 0.0F) {
                    const float inv_m = 1.0F / m;
                    float acc_tp = 0.0F;
                    const int n_items = static_cast<int>(fr.n_items);
                    for (int i = 0; i < n_items; ++i) {
                        const int cnt = static_cast<int>(fr.item_cnt[i]);
                        const float w = ss.tsumo_p[cnt - 1][t_last] * m;
                        acc_tp += w * inv_m;
                    }
                    fr.tp[t_last] = acc_tp;
                }
            }
            __syncwarp();
            if (lane == 0) {
                fr.idx = fr.n_items;
            }
            __syncwarp();
            continue;
        }

        if (fr.kind == 0U && fr.sh == 0U) {
            const int n_items = static_cast<int>(fr.n_items);
            if (n_items > 0) {
                const bool ar = (sm.assume_riichi != 0U);
                const bool wr = (sm.calc_w_riichi != 0U);
                const bool ht = (sm.calc_haitei != 0U);
                const bool do_ura1 = ar && (e.n_dora_ind == 1U);
                const int ht_l = (ht && lane == T - 1) ? 1 : 0;

                // Warp-parallel precomputation of base 13-tile hand dora + uradora wall counts!
                int dora_acc = 0;
                int tot_w_acc = 0;
                int n1_acc = 0;
                int n2_acc = 0;
                int n3_acc = 0;
                int n4_acc = 0;
                auto accum_base_face = [&](int f) {
                    const int c = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, f);
                    dora_acc += c * static_cast<int>(sm.dora34[f]);
                    if (do_ura1) {
                        tot_w_acc += static_cast<int>(sm.cur_wall[f]);
                        if (c > 0 && c <= 4) {
                            const int wc = static_cast<int>(sm.cur_wall[mortal_dora_prev(f)]);
                            if (c == 1) {
                                n1_acc += wc;
                            } else if (c == 2) {
                                n2_acc += wc;
                            } else if (c == 3) {
                                n3_acc += wc;
                            } else {
                                n4_acc += wc;
                            }
                        }
                    }
                };
                accum_base_face(lane);
                if (lane < 2) {
                    accum_base_face(32 + lane);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dora_acc += __shfl_xor_sync(kFullMask, dora_acc, off);
                    if (do_ura1) {
                        tot_w_acc += __shfl_xor_sync(kFullMask, tot_w_acc, off);
                        n1_acc += __shfl_xor_sync(kFullMask, n1_acc, off);
                        n2_acc += __shfl_xor_sync(kFullMask, n2_acc, off);
                        n3_acc += __shfl_xor_sync(kFullMask, n3_acc, off);
                        n4_acc += __shfl_xor_sync(kFullMask, n4_acc, off);
                    }
                }
                const int base_red_fan = static_cast<int>((fr.hz >> 21U) & 1U) +
                    static_cast<int>((fr.hz >> 22U) & 1U) + static_cast<int>((fr.hz >> 23U) & 1U) +
                    static_cast<int>(sm.meld_info.meld_red_fan);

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
                        valid = compute_leaf_scores_lane_hopper(
                            e,
                            tables,
                            sm,
                            fr.hm,
                            fr.hp,
                            fr.hs,
                            fr.hz,
                            wt37,
                            dora_acc,
                            base_red_fan,
                            tot_w_acc,
                            n1_acc,
                            n2_acc,
                            n3_acc,
                            n4_acc,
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
                            const float g_ev_wr =
                                (lane < T && m > 0.0F) ? (w * sc[1 + ht_l]) : 0.0F;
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
            u32 nhm = fr.hm;
            u32 nhp = fr.hp;
            u32 nhs = fr.hs;
            u32 nhz = fr.hz;
            mortal_swar_add_t37(nhm, nhp, nhs, nhz, t37);
            const u32 ndk = insert_drawn_sorted(fr.drawn_key, static_cast<u8>(t37));
            const u8 nsh = static_cast<u8>(fr.sh - 1U);
            const u32 tag = (slot_u32 << 8U) | (1U << 4U) | static_cast<u32>(nsh);
            if (use_cache && (sp + 1) >= min_cache_sp &&
                sp_cache_lookup_hopper(
                    cache_keys,
                    cache_vals,
                    kHopperSubCacheMask,
                    nhm,
                    nhp,
                    nhs,
                    nhz,
                    ndk,
                    tag,
                    nsh,
                    launch_gen,
                    T,
                    lane,
                    sm
                )) {
                accum_draw_child_hopper(ss, sm, fr, static_cast<int>(fr.item_cnt[cur_i]), T, lane);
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
                populate_discard_frame_hopper(e, tables, sm, sm.stack[sp], lane);
            }
        } else {
            u32 nhm = fr.hm;
            u32 nhp = fr.hp;
            u32 nhs = fr.hs;
            u32 nhz = fr.hz;
            mortal_swar_sub_t37(nhm, nhp, nhs, nhz, t37);
            const u32 tag = (slot_u32 << 8U) | static_cast<u32>(fr.sh);
            if (use_cache && (sp + 1) >= min_cache_sp &&
                sp_cache_lookup_hopper(
                    cache_keys,
                    cache_vals,
                    kHopperSubCacheMask,
                    nhm,
                    nhp,
                    nhs,
                    nhz,
                    fr.drawn_key,
                    tag,
                    fr.sh,
                    launch_gen,
                    T,
                    lane,
                    sm
                )) {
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
                populate_draw_frame_hopper(e, tables, sm, sm.stack[sp], lane);
            }
        }
    }
}

struct GlobalSpCachePolicy {
    SpCacheKey* keys;
    SpCacheVal* vals;
    u32 cache_mask;
    u32 slot_u32;
    u32 launch_gen;

    __device__ __forceinline__ bool lookup(
        u32 hm,
        u32 hp,
        u32 hs,
        u32 hz,
        u32 dk,
        u8 kind,
        u8 sh,
        int T,
        int lane,
        SpWorkerSmem& sm
    ) const noexcept {
        const u32 tag = (slot_u32 << 8U) | (static_cast<u32>(kind) << 4U) | static_cast<u32>(sh);
        return sp_cache_lookup(
            keys,
            vals,
            cache_mask,
            hm,
            hp,
            hs,
            hz,
            dk,
            tag,
            launch_gen,
            T,
            lane,
            sm
        );
    }

    __device__ __forceinline__ void store(const SpFrame& fr, int T, int lane) const noexcept {
        const u32 tag =
            (slot_u32 << 8U) | (static_cast<u32>(fr.kind) << 4U) | static_cast<u32>(fr.sh);
        sp_cache_store(keys, vals, cache_mask, fr, tag, launch_gen, T, lane);
    }
};

__device__ __forceinline__ void populate_draw_frame(
    const MortalExtractedState& e,
    const Tables& tables,
    SpWorkerSmem& sm,
    SpFrame& fr,
    int lane
) noexcept {
    rebuild_wall_from_drawn_warp(sm, fr.drawn_key, lane);
    const int len_div3 = static_cast<int>(e.len_div3);
    const int target_sh = static_cast<int>(fr.sh) - 1;
    mortal_shanten_base_init_warp(tables, fr.hm, fr.hp, fr.hs, fr.hz, len_div3, lane, sm.sh_base);
    bool imp0 = false;
    if (sm.cur_wall[lane] > 0U) {
        const int c0 = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, lane);
        if (c0 < 4) {
            imp0 =
                (mortal_shanten_inc_1tile(tables, sm.sh_base, lane, c0, 1, len_div3) == target_sh);
        }
    }
    const u32 mask_lo = __ballot_sync(kFullMask, imp0);
    bool imp1 = false;
    if (lane < 2 && sm.cur_wall[32 + lane] > 0U) {
        const int c1 = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, 32 + lane);
        if (c1 < 4) {
            imp1 =
                (mortal_shanten_inc_1tile(tables, sm.sh_base, 32 + lane, c1, 1, len_div3) ==
                 target_sh);
        }
    }
    const u32 mask_hi = __ballot_sync(kFullMask, imp1) & 3U;

    if (lane < kMaxSpTurns) {
        fr.tp[lane] = 0.0F;
        fr.wp[lane] = 0.0F;
        fr.ev[lane] = 0.0F;
    }
    // For DRAW(0) leaf frames, populate sm.h37[0..36] ONCE in warp-parallel!
    if (fr.sh == 0U) {
        sm.h37[lane] = static_cast<i8>(mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, lane));
        if (lane < 2) {
            sm.h37[32 + lane] =
                static_cast<i8>(mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, 32 + lane));
        }
        __syncwarp();
    }
    if (lane == 0) {
        if (fr.sh == 0U) {
            const int r0 = static_cast<int>((fr.hz >> 21U) & 1U);
            const int r1 = static_cast<int>((fr.hz >> 22U) & 1U);
            const int r2 = static_cast<int>((fr.hz >> 23U) & 1U);
            sm.h37[34] = static_cast<i8>(r0);
            sm.h37[35] = static_cast<i8>(r1);
            sm.h37[36] = static_cast<i8>(r2);
            sm.h37[4] = static_cast<i8>(sm.h37[4] - r0);
            sm.h37[13] = static_cast<i8>(sm.h37[13] - r1);
            sm.h37[22] = static_cast<i8>(sm.h37[22] - r2);
        }
        int n = 0;
        int sreq = 0;
        u64 im = static_cast<u64>(mask_lo) | (static_cast<u64>(mask_hi) << 32U);
        while (im != 0ULL) {
            const int f = __ffsll(static_cast<long long>(im)) - 1;
            im &= (im - 1ULL);
            const int cnt = static_cast<int>(sm.cur_wall[f]);
            sreq += cnt;
            const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
            if (suit5 >= 0 && ((sm.cur_aka_wall >> static_cast<u32>(suit5)) & 1U) != 0U) {
                if (cnt >= 2) {
                    fr.item_t37[n] = static_cast<u8>(f);
                    fr.item_cnt[n] = static_cast<u8>(cnt - 1);
                    ++n;
                }
                fr.item_t37[n] = static_cast<u8>(34 + suit5);
                fr.item_cnt[n] = 1U;
                ++n;
            } else {
                fr.item_t37[n] = static_cast<u8>(f);
                fr.item_cnt[n] = static_cast<u8>(cnt);
                ++n;
            }
        }
        fr.n_items = static_cast<u8>(n);
        fr.sum_req = static_cast<u8>(sreq);
        fr.idx = 0U;
    }
    __syncwarp();
}
}  // namespace
}  // namespace hydra3::ext::mortal_detail
