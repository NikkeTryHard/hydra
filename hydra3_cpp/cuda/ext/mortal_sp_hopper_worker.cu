#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "mortal_sp_args.cuh"
#include "mortal_sp_cache.cuh"
#include "mortal_sp_common.cuh"
#include "mortal_sp_decide.cuh"
#include "mortal_sp_hopper_frames.cuh"
#include "mortal_sp_hopper_math.cuh"
#include "mortal_sp_search.cuh"

namespace hydra3::ext::mortal_detail {
namespace {

// Hopper Stage 2B (unified HI + LO persistent work-stealing kernel, <=128 regs, STACK: 0!):
// Launched with 4 warps/SM default (528 warps on GH200 -> ~22% SM regfile, leaving ~78% free for
// concurrent Hydra v7.2 WGMMA graphs) while retaining __launch_bounds__(32, 16) register discipline.
__global__ void __launch_bounds__(32, 16) mortal_sp_hopper_unified_worker_kernel(
    SpHopperUnifiedWorkerArgs a
) {
    const u32 ntot = *a.d_wave_total;
    if (ntot == 0U || blockIdx.x >= ntot) {
        return;
    }

    const u32 hi_grp = *a.d_hi_group_slots;
    const int lane = static_cast<int>(threadIdx.x);
    __shared__ SpWorkerSmemHopper sm;
    int cached_slot = -1;

    while (true) {
        u32 bid = 0U;
        if (lane == 0) {
            bid = atomicAdd(a.d_work_cursor, 1U);
        }
        bid = __shfl_sync(kFullMask, bid, 0);
        if (bid >= ntot) {
            break;
        }

        const u32 packed = a.wave_task_idx[bid];
        const bool is_hi = (packed & 0x80000000U) != 0U;
        int w_hi = 0;
        int t_idx = 0;
        int ci = 0;
        int slot = 0;
        u32 sub_id = 0U;
        SpTask tk{};
        if (is_hi) {
            w_hi = static_cast<int>((packed >> 12U) & 0x7FFFFU);
            t_idx = static_cast<int>(packed & 0xFFFU);
            slot = static_cast<int>(a.hi_slots[w_hi]);
            sub_id = (hi_grp == static_cast<u32>(kHopperHiGroupSlots))
                ? (static_cast<u32>(w_hi) >> 2U)
                : (static_cast<u32>(w_hi) / hi_grp);
            tk = a.tasks_hi
                     [static_cast<std::size_t>(slot) * kMaxHiTasksPerSlot +
                      static_cast<std::size_t>(t_idx)];
        } else {
            sub_id = (packed >> 20U) & 0x7FFU;
            slot = static_cast<int>((packed >> 4U) & 0xFFFFU);
            ci = static_cast<int>(packed & 0xFU);
            tk = a.tasks_lo
                     [static_cast<std::size_t>(slot) * kMaxCandsPerSlot +
                      static_cast<std::size_t>(ci)];
        }
        const MortalExtractedState& e = a.ext[slot];
        SpSlotState& ss = a.slots[slot];

        if (slot != cached_slot) {
            sm.init_wall[lane] = ss.init_wall[lane];
            sm.dora34[lane] = ss.dora34[lane];
            if (lane < 2) {
                sm.init_wall[32 + lane] = ss.init_wall[32 + lane];
                sm.dora34[32 + lane] = ss.dora34[32 + lane];
            }
            __syncwarp();
            if (lane == 0) {
                sm.init_aka_wall = ss.init_aka_wall;
                sm.T = ss.T;
                sm.calc_haitei = ss.calc_haitei;
                sm.assume_riichi = ss.assume_riichi;
                sm.calc_w_riichi = ss.calc_w_riichi;
                sm.is_oya = ss.is_oya;
                sm.root_sh = ss.cur_sh;
                const int mc = static_cast<int>((ss.cur_hz >> 24U) & 7U);
                compute_meld_info_lane0(e, sm.dora34, mc, sm.meld_info);
            }
            cached_slot = slot;
            __syncwarp();
        }

        const int T = static_cast<int>(sm.T);
        SpCacheKey* const sub_keys =
            a.cache_keys + static_cast<std::size_t>(sub_id) * kHopperSubCacheSlots;
        SpCacheVal* const sub_vals =
            a.cache_vals + static_cast<std::size_t>(sub_id) * kHopperSubCacheSlots;
        eval_draw_iterative_hopper(
            e,
            a.tables,
            ss,
            sm,
            sub_keys,
            sub_vals,
            static_cast<u32>(slot),
            a.launch_gen,
            tk.dm,
            tk.dp,
            tk.ds,
            tk.dz,
            is_hi ? tk.drawn_key : 0xFFFFFFFFU,
            is_hi ? 1U : 0U,
            is_hi ? 2 : static_cast<int>(tk.sh),
            lane
        );

        if (is_hi) {
            const int cnt = static_cast<int>(tk.draw_cnt);
            const int sreq = static_cast<int>(tk.sum_req);
            float m = 0.0F;
            float g_tp = 0.0F;
            float g_wp = 0.0F;
            float g_ev = 0.0F;
            if (lane < T) {
                m = ss.not_tsumo_p[sreq][lane];
                if (m > 0.0F && lane + 1 < T) {
                    const float w = ss.tsumo_p[cnt - 1][lane] * m;
                    g_tp = w * sm.child_tp[lane + 1];
                    g_wp = w * sm.child_wp[lane + 1];
                    g_ev = w * sm.child_ev[lane + 1];
                }
            }
            g_tp = warp_suffix_sum(g_tp, lane, T);
            g_wp = warp_suffix_sum(g_wp, lane, T);
            g_ev = warp_suffix_sum(g_ev, lane, T);
            SpCacheVal& dst = a.wave_res
                                  [static_cast<std::size_t>(w_hi) * kMaxHiTasksPerSlot +
                                   static_cast<std::size_t>(t_idx)];
            if (lane < T) {
                const float inv_m = (m > 0.0F) ? (1.0F / m) : 0.0F;
                dst.tp[lane] = g_tp * inv_m;
                dst.wp[lane] = g_wp * inv_m;
                dst.ev[lane] = g_ev * inv_m;
            }
        } else {
            const int cur_sh = static_cast<int>(tk.sh);
            if (lane < T) {
                ss.cands[ci].tp[lane] = (cur_sh == 0) ? 1.0F : sm.child_tp[lane];
                ss.cands[ci].wp[lane] = sm.child_wp[lane];
                ss.cands[ci].ev[lane] = sm.child_ev[lane];
            }
        }
        __syncwarp();
    }
}

// Hopper Stage 2C (cur_sh == 3): zero-sync grid-stride deterministic ascending-f reduction.
__global__ void __launch_bounds__(32, 8) mortal_sp_hopper_hi_reduce_kernel(SpHopperHiReduceArgs a) {
    const int n_hi = static_cast<int>(*a.d_cnt_hi_slots);
    if (n_hi <= 0) {
        return;
    }
    const int total_blks = n_hi * kMaxCandsPerSlot;
    const int lane = static_cast<int>(threadIdx.x);
    for (int blk = static_cast<int>(blockIdx.x); blk < total_blks;
         blk += static_cast<int>(gridDim.x)) {
        const int w_hi = blk / kMaxCandsPerSlot;
        const int ci = blk - w_hi * kMaxCandsPerSlot;
        const int slot = static_cast<int>(a.hi_slots[w_hi]);
        SpSlotState& ss = a.slots[slot];
        if (ci >= static_cast<int>(ss.n_cands)) {
            continue;
        }
        const int T = static_cast<int>(ss.T);
        if (lane >= T) {
            continue;
        }
        const int beg = static_cast<int>(ss.cand_task_off[ci]);
        const int end = static_cast<int>(ss.cand_task_off[ci + 1]);
        const SpCacheVal* base = a.wave_res + static_cast<std::size_t>(w_hi) * kMaxHiTasksPerSlot;
        float s_tp = 0.0F;
        float s_wp = 0.0F;
        float s_ev = 0.0F;
        for (int k = beg; k < end; ++k) {
            s_tp += base[k].tp[lane];
            s_wp += base[k].wp[lane];
            s_ev += base[k].ev[lane];
        }
        ss.cands[ci].tp[lane] = s_tp;
        ss.cands[ci].wp[lane] = s_wp;
        ss.cands[ci].ev[lane] = s_ev;
    }
}

// Stage 3 (1 warp/lane): sort root candidates and write channels 889..1011 into obs_nchw!
__global__ void __launch_bounds__(32, 8) mortal_sp_write_obs_kernel(SpWriteObsArgs a) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= a.active_count)
        return;
    const SpSlotState& ss = a.slots[slot];
    if (ss.active_sp == 0U || ss.n_cands == 0U)
        return;
    const int lane = static_cast<int>(threadIdx.x);
    const int nc = static_cast<int>(ss.n_cands);
    const int cur_sh = static_cast<int>(ss.cur_sh);
    const int T = static_cast<int>(ss.T);
    const bool can_disc_orig = (ss.can_disc_orig != 0U);

    float* obs =
        a.obs_nchw + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kInCh * kLen);
    auto fill_ch = [&](int ch, float v) {
        float* row = obs + static_cast<std::size_t>(ch) * kLen;
        row[lane] = v;
        if (lane < 2)
            row[32 + lane] = v;
    };

    int best_ev_i = 0;
    int best_uk_i = 0;
    if (lane == 0) {
        for (int i = 1; i < nc; ++i) {
            if (cand_better(ss.cands[i], ss.cands[best_ev_i]))
                best_ev_i = i;
            if (cand_better_ukeire(ss.cands[i], ss.cands[best_uk_i]))
                best_uk_i = i;
        }
    }
    best_ev_i = __shfl_sync(kFullMask, best_ev_i, 0);
    best_uk_i = __shfl_sync(kFullMask, best_uk_i, 0);

    const float max_ev = (cur_sh <= 3) ? ss.cands[best_ev_i].ev[0] : 0.0F;
    const float max_tp0 = (cur_sh <= 3) ? ss.cands[best_ev_i].tp[0] : 0.0F;
    if (max_ev > 0.0F) {
        fill_ch(889, fminf(max_ev, 100000.0F) * 1.0e-5F);
        fill_ch(890, fminf(max_ev, 30000.0F) / 30000.0F);
    }

    if (can_disc_orig) {
        for (int ci = 0; ci < nc; ++ci) {
            const int df = to_tile_type(static_cast<int>(ss.cands[ci].t37));
            const int req_ch = (ss.cands[ci].shanten_down == 0U) ? (891 + df) : (925 + df);
            const u64 rm = ss.cands[ci].req_face_mask;
            if (((rm >> static_cast<u32>(lane)) & 1ULL) != 0ULL) {
                obs[static_cast<std::size_t>(req_ch) * kLen + static_cast<std::size_t>(lane)] =
                    1.0F;
            }
            if (lane < 2 && (((rm >> static_cast<u32>(32 + lane)) & 1ULL) != 0ULL)) {
                obs[static_cast<std::size_t>(req_ch) * kLen + static_cast<std::size_t>(32 + lane)] =
                    1.0F;
            }
        }
        if (lane == 0) {
            const int best_df = to_tile_type(static_cast<int>(ss.cands[best_uk_i].t37));
            obs[static_cast<std::size_t>(959) * kLen + static_cast<std::size_t>(best_df)] = 1.0F;
        }
    } else {
        const u64 rm = ss.cands[0].req_face_mask;
        if (((rm >> static_cast<u32>(lane)) & 1ULL) != 0ULL) {
            obs[static_cast<std::size_t>(960) * kLen + static_cast<std::size_t>(lane)] = 1.0F;
        }
        if (lane < 2 && (((rm >> static_cast<u32>(32 + lane)) & 1ULL) != 0ULL)) {
            obs[static_cast<std::size_t>(960) * kLen + static_cast<std::size_t>(32 + lane)] = 1.0F;
        }
    }

    if (cur_sh <= 3 && max_tp0 > 0.0F) {
        const float ev_scale = (max_ev < 1.0F) ? 0.0F : (1.0F / max_ev);
        if (can_disc_orig) {
            for (int ci = 0; ci < nc; ++ci) {
                const int df = to_tile_type(static_cast<int>(ss.cands[ci].t37));
                if (lane < T && ss.cands[ci].tp[lane] > 0.0F) {
                    obs[static_cast<std::size_t>(961 + lane) * kLen +
                        static_cast<std::size_t>(df)] =
                        fminf(fmaxf(ss.cands[ci].tp[lane], 0.0F), 1.0F);
                    obs[static_cast<std::size_t>(978 + lane) * kLen +
                        static_cast<std::size_t>(df)] =
                        fminf(fmaxf(ss.cands[ci].wp[lane], 0.0F), 1.0F);
                    obs[static_cast<std::size_t>(995 + lane) * kLen +
                        static_cast<std::size_t>(df)] =
                        fminf(fmaxf(ss.cands[ci].ev[lane], 0.0F) * ev_scale, 1.0F);
                }
            }
        } else {
            for (int t = 0; t < T; ++t) {
                if (ss.cands[0].tp[t] <= 0.0F)
                    break;
                fill_ch(961 + t, fminf(fmaxf(ss.cands[0].tp[t], 0.0F), 1.0F));
                fill_ch(978 + t, fminf(fmaxf(ss.cands[0].wp[t], 0.0F), 1.0F));
                fill_ch(995 + t, fminf(fmaxf(ss.cands[0].ev[t], 0.0F) * ev_scale, 1.0F));
            }
        }
    }
}

}  // namespace

void launch_mortal_sp_hopper_unified_worker(
    const SpHopperUnifiedWorkerArgs& a,
    unsigned int workers,
    cudaStream_t stream
) {
    mortal_sp_hopper_unified_worker_kernel<<<workers, 32U, 0U, stream>>>(a);
}

void launch_mortal_sp_hopper_hi_reduce(
    const SpHopperHiReduceArgs& a,
    unsigned int grid,
    cudaStream_t stream
) {
    mortal_sp_hopper_hi_reduce_kernel<<<grid, 32U, 0U, stream>>>(a);
}

void launch_mortal_sp_write_obs(const SpWriteObsArgs& a, unsigned int grid, cudaStream_t stream) {
    mortal_sp_write_obs_kernel<<<grid, 32U, 0U, stream>>>(a);
}

}  // namespace hydra3::ext::mortal_detail
