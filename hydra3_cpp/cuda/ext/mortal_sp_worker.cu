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

// Stage 2B: L2-resident micro-wave persistent warps (ZERO __threadfence(), ZERO FP32 atomicAdd!)
__global__ void __launch_bounds__(32, 12) mortal_sp_worker_kernel(SpWorkerArgs a) {
    const int lane = static_cast<int>(threadIdx.x);
    const u32 ntot = *a.d_wave_total;
    if (ntot == 0U)
        return;

    __shared__ SpWorkerSmem sm;
    int cached_slot = -1;

    while (true) {
        u32 bid = 0U;
        if (lane == 0) {
            bid = atomicAdd(a.d_work_cursor, 1U);
        }
        bid = __shfl_sync(kFullMask, bid, 0);
        if (bid >= ntot)
            break;

        const u32 packed = a.wave_task_idx[bid];
        const int w_local = static_cast<int>(packed >> 12U);
        const int t_idx = static_cast<int>(packed & 0xFFFU);
        const int slot = static_cast<int>(a.wave_slots[a.wave_begin + w_local]);
        const SpTask tk = (a.is_hi_wave != 0)
            ? a.tasks_hi[static_cast<std::size_t>(slot) * kMaxHiTasksPerSlot + t_idx]
            : a.tasks_lo[static_cast<std::size_t>(slot) * kMaxCandsPerSlot + t_idx];
        const int ci = static_cast<int>(tk.cand_idx);
        const MortalExtractedState& e = a.ext[slot];
        SpSlotState& ss = a.slots[slot];

        if (slot != cached_slot) {
            sm.init_wall[lane] = ss.init_wall[lane];
            sm.dora34[lane] = ss.dora34[lane];
            if (lane < 2) {
                sm.init_wall[32 + lane] = ss.init_wall[32 + lane];
                sm.dora34[32 + lane] = ss.dora34[32 + lane];
            }
            if (lane == 0) {
                sm.init_aka_wall = ss.init_aka_wall;
                sm.T = ss.T;
                sm.calc_haitei = ss.calc_haitei;
                sm.assume_riichi = ss.assume_riichi;
                sm.calc_w_riichi = ss.calc_w_riichi;
                sm.is_oya = ss.is_oya;
            }
            cached_slot = slot;
            __syncwarp();
        }

        const int T = static_cast<int>(sm.T);
        const bool is_d2 = (a.is_hi_wave != 0);
        const GlobalSpCachePolicy
            cache{a.cache_keys, a.cache_vals, a.cache_mask, static_cast<u32>(slot), a.launch_gen};
        eval_draw_iterative(
            e,
            a.tables,
            ss,
            sm,
            cache,
            tk.dm,
            tk.dp,
            tk.ds,
            tk.dz,
            is_d2 ? tk.drawn_key : 0xFFFFFFFFU,
            is_d2 ? 1U : 0U,
            is_d2 ? 2 : static_cast<int>(tk.sh),
            lane
        );
        if (!is_d2) {
            const int cur_sh = static_cast<int>(tk.sh);
            if (lane < T) {
                ss.cands[ci].tp[lane] = (cur_sh == 0) ? 1.0F : sm.child_tp[lane];
                ss.cands[ci].wp[lane] = sm.child_wp[lane];
                ss.cands[ci].ev[lane] = sm.child_ev[lane];
            }
        } else {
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
            SpCacheVal& dst =
                a.wave_res[static_cast<std::size_t>(w_local) * kMaxHiTasksPerSlot + t_idx];
            if (lane < T) {
                const float inv_m = (m > 0.0F) ? (1.0F / m) : 0.0F;
                dst.tp[lane] = g_tp * inv_m;
                dst.wp[lane] = g_wp * inv_m;
                dst.ev[lane] = g_ev * inv_m;
            }
        }
        __syncwarp();
    }
}

// Stage 2C (cur_sh == 3): 100% deterministic ascending-f reduction into ss.cands[ci] (Fix 0.3!).
__global__ void __launch_bounds__(32, 8) mortal_sp_hi_reduce_kernel(SpHiReduceArgs a) {
    const int blk = static_cast<int>(blockIdx.x);
    const int w_local = blk / kMaxCandsPerSlot;
    const int ci = blk - w_local * kMaxCandsPerSlot;
    if (w_local >= a.wave_count) {
        return;
    }
    const int slot = static_cast<int>(a.hi_slots[a.wave_begin + w_local]);
    SpSlotState& ss = a.slots[slot];
    if (ci >= static_cast<int>(ss.n_cands)) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x);
    const int T = static_cast<int>(ss.T);
    if (lane >= T) {
        return;
    }
    const int beg = static_cast<int>(ss.cand_task_off[ci]);
    const int end = static_cast<int>(ss.cand_task_off[ci + 1]);
    const SpCacheVal* base = a.wave_res + static_cast<std::size_t>(w_local) * kMaxHiTasksPerSlot;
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

}  // namespace

void launch_mortal_sp_worker(const SpWorkerArgs& a, unsigned int workers, cudaStream_t stream) {
    mortal_sp_worker_kernel<<<workers, 32U, 0U, stream>>>(a);
}

void launch_mortal_sp_hi_reduce(const SpHiReduceArgs& a, unsigned int grid, cudaStream_t stream) {
    mortal_sp_hi_reduce_kernel<<<grid, 32U, 0U, stream>>>(a);
}

}  // namespace hydra3::ext::mortal_detail
