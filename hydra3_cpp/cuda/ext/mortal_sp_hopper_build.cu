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

// Hopper Stage 2A (8 warps, zero host sync): builds a single unified HI+LO worklist with
// dynamic zero-wrap sub-table budgeting and seed-first cold-cache herd elimination:
// - Tier A0: HI (cur_sh==3) t_idx==0 seed wave (1 warp/HI-slot, zero herd!).
// - Tier B0: LO cur_sh==2 ci==0 seed wave (1 warp/sh2-slot warms each 64-slot 14.75 MiB sub-table).
// - Tier C1: LO cur_sh==1 ci==0 seed wave.
// - Tier C2: LO cur_sh==0 all candidates (zero cache traffic, overlaps A0/B0/C1 warming).
// - Tier A1: HI cur_sh==3 remaining cand-0 depth-1 draws (t_idx in [1, a1_end)), k-major across
//   256-slot chunks (finishes full ci==0 DP cache population with <=2-4 warps/slot).
// - Tier C3: LO cur_sh==1 ci==1..13 (hits warm sh1 sub-tables, buffers A1->A2 drain).
// - Tier A2: HI cur_sh==3 remaining tasks (ci>=1, t_idx>=a1_end) in L2-hot hi_grp groups.
// - Tier D:  LO cur_sh==2 ci==1..13 in L2-hot sh2_grp groups (smooths final warp drain).
__global__ void __launch_bounds__(256, 1) mortal_sp_hopper_build_unified_kernel(
    SpHopperBuildUnifiedArgs a
) {
    static_assert(kBuildHiChunkSlots <= 32, "single u32 ballot covers kBuildHiChunkSlots");
    static_assert(kHopperSh2GroupSlots <= 256, "single 256-thread chunk covers nominal sh2 group");
    static_assert(kHopperMaxSubTables <= 2048U, "11-bit LO sub_id covers kHopperMaxSubTables");
    static_assert(kMaxCandsPerSlot <= 16, "4-bit LO cand_idx covers kMaxCandsPerSlot");
    static_assert(kMaxHiTasksPerSlot <= 4096, "12-bit HI t_idx covers kMaxHiTasksPerSlot");
    static_assert(kBuildSegs <= 32, "single warp scans kBuildSegs");

    const int n_hi = static_cast<int>(*a.d_cnt_hi_slots);
    const int n_sh2 = static_cast<int>(*a.d_cnt_lo_sh2_slots);
    const int n_sh1 = static_cast<int>(*a.d_cnt_lo_sh1_slots);
    const int n_sh0 = static_cast<int>(*a.d_cnt_lo_sh0_slots);
    const int tid = static_cast<int>(threadIdx.x);
    if (n_hi <= 0 && n_sh2 <= 0 && n_sh1 <= 0 && n_sh0 <= 0) {
        if (tid == 0) {
            *a.d_wave_total = 0U;
            *a.d_work_cursor = 0U;
            *a.d_hi_group_slots = static_cast<u32>(kHopperHiGroupSlots);
        }
        return;
    }

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const u32 lane_lt_mask = (1U << static_cast<u32>(lane)) - 1U;

    // Dynamic zero-wrap sub-table budgeting across the 3 cached tiers (HI, sh2, sh1).
    // allocate() guarantees n_sub >= (# non-empty cached tiers) for every max_batch in [1, 65535],
    // so hi_budget + sh2_budget + sh1_budget <= n_sub holds with zero modulo wrap-around!
    const u32 n_sub = (a.num_sub_tables > 0U) ? a.num_sub_tables : 1U;
    const u32 want_hi =
        (n_hi > 0) ? static_cast<u32>((n_hi + kHopperHiGroupSlots - 1) / kHopperHiGroupSlots) : 0U;
    const u32 want_sh2 = (n_sh2 > 0)
        ? static_cast<u32>((n_sh2 + kHopperSh2GroupSlots - 1) / kHopperSh2GroupSlots)
        : 0U;
    const u32 want_sh1 = (n_sh1 > 0)
        ? static_cast<u32>((n_sh1 + kHopperSh1GroupSlots - 1) / kHopperSh1GroupSlots)
        : 0U;

    u32 hi_budget = want_hi;
    u32 sh2_budget = want_sh2;
    u32 sh1_budget = want_sh1;
    if (want_hi + want_sh2 + want_sh1 > n_sub) {
        const u32 min_hi = (n_hi > 0) ? 1U : 0U;
        const u32 min_sh2 = (n_sh2 > 0) ? 1U : 0U;
        const u32 min_sh1 = (n_sh1 > 0) ? 1U : 0U;

        const u32 sh1_cap = (n_sub >= min_hi + min_sh2) ? (n_sub - min_hi - min_sh2) : 0U;
        const u32 sh1_target = (n_sub / 16U > min_sh1) ? (n_sub / 16U) : min_sh1;
        sh1_budget = (want_sh1 < sh1_target) ? want_sh1 : sh1_target;
        if (sh1_budget > sh1_cap) {
            sh1_budget = sh1_cap;
        }

        const u32 rem_after_sh1 = n_sub - sh1_budget;
        const u32 sh2_cap = (rem_after_sh1 >= min_hi) ? (rem_after_sh1 - min_hi) : 0U;
        const u32 sh2_target = (n_hi > 0)
            ? ((rem_after_sh1 / 4U > min_sh2) ? (rem_after_sh1 / 4U) : min_sh2)
            : sh2_cap;
        sh2_budget = (want_sh2 < sh2_target) ? want_sh2 : sh2_target;
        if (sh2_budget > sh2_cap) {
            sh2_budget = sh2_cap;
        }

        const u32 rem_for_hi = n_sub - sh1_budget - sh2_budget;
        hi_budget = (want_hi < rem_for_hi) ? want_hi : rem_for_hi;
        u32 spare = n_sub - hi_budget - sh2_budget - sh1_budget;
        if (spare > 0U && sh2_budget < want_sh2) {
            const u32 add2 = (want_sh2 - sh2_budget < spare) ? (want_sh2 - sh2_budget) : spare;
            sh2_budget += add2;
            spare -= add2;
        }
        if (spare > 0U && sh1_budget < want_sh1) {
            const u32 add1 = (want_sh1 - sh1_budget < spare) ? (want_sh1 - sh1_budget) : spare;
            sh1_budget += add1;
        }
    }

    const int hi_b = (hi_budget > 0U) ? static_cast<int>(hi_budget) : 1;
    const int sh2_b = (sh2_budget > 0U) ? static_cast<int>(sh2_budget) : 1;
    const int sh1_b = (sh1_budget > 0U) ? static_cast<int>(sh1_budget) : 1;
    const int hi_grp_dyn = (n_hi > 0) ? ((n_hi + hi_b - 1) / hi_b) : kHopperHiGroupSlots;
    const int sh2_grp_dyn = (n_sh2 > 0) ? ((n_sh2 + sh2_b - 1) / sh2_b) : kHopperSh2GroupSlots;
    const int sh1_grp_dyn = (n_sh1 > 0) ? ((n_sh1 + sh1_b - 1) / sh1_b) : kHopperSh1GroupSlots;
    const int hi_grp = (hi_grp_dyn > kHopperHiGroupSlots) ? hi_grp_dyn : kHopperHiGroupSlots;
    const int sh2_grp = (sh2_grp_dyn > kHopperSh2GroupSlots) ? sh2_grp_dyn : kHopperSh2GroupSlots;
    const int sh1_grp = (sh1_grp_dyn > kHopperSh1GroupSlots) ? sh1_grp_dyn : kHopperSh1GroupSlots;
    const u32 sh2_sub_base = hi_budget;
    const u32 sh1_sub_base = hi_budget + sh2_budget;

    __shared__ u16 s_off[kBuildHiChunkSlots][kMaxCandsPerSlot + 1];
    __shared__ u8 s_nc[kBuildHiChunkSlots];
    __shared__ u8 s_a1_end[kBuildHiChunkSlots];
    __shared__ u32 s_m0[kBuildPairs];
    __shared__ u32 s_cnt[kBuildPairs];
    __shared__ u32 s_poff[kBuildPairs + 1];
    __shared__ u32 s_warp_tot[kBuildSegs];
    __shared__ u16 s_lo_slot[256];
    __shared__ u8 s_lo_nc[256];
    __shared__ u32 s_lo_wcnt[8];
    __shared__ u32 s_lo_tot;
    __shared__ int s_max_nc;
    __shared__ int s_max_k;
    __shared__ int s_max_a1;

    u32 out_base = 0U;

    // Tier A0: HI cur_sh == 3 seed wave (t_idx == 0 for every HI slot -> 1 warp/slot, zero herd!).
    for (int i = tid; i < n_hi; i += 256) {
        a.wave_task_idx[out_base + static_cast<u32>(i)] =
            0x80000000U | (static_cast<u32>(i) << 12U);
    }
    out_base += static_cast<u32>(n_hi);

    // Tier B0: LO cur_sh == 2 seed wave (ci == 0 only -> 1 warp/slot warms sh2 sub-tables).
    for (int i = tid; i < n_sh2; i += 256) {
        const u32 slot = static_cast<u32>(a.lo_sh2_slots[i]);
        const u32 sub_id = sh2_sub_base + static_cast<u32>(i / sh2_grp);
        a.wave_task_idx[out_base + static_cast<u32>(i)] = (sub_id << 20U) | (slot << 4U);
    }
    out_base += static_cast<u32>(n_sh2);

    // Tier C1: LO cur_sh == 1 seed wave (ci == 0 only).
    for (int i = tid; i < n_sh1; i += 256) {
        const u32 slot = static_cast<u32>(a.lo_sh1_slots[i]);
        const u32 sub_id = sh1_sub_base + static_cast<u32>(i / sh1_grp);
        a.wave_task_idx[out_base + static_cast<u32>(i)] = (sub_id << 20U) | (slot << 4U);
    }
    out_base += static_cast<u32>(n_sh1);
    __syncthreads();

    auto emit_lo_cands = [&](const u16* arr,
                             int n_slots,
                             int ci_beg,
                             int ci_end,
                             int chunk_sz,
                             u32 sub_base,
                             int grp_sz,
                             bool use_sub) {
        for (int g0 = 0; g0 < n_slots; g0 += chunk_sz) {
            const int rem = n_slots - g0;
            const int gw = (rem < chunk_sz) ? rem : chunk_sz;
            if (tid < gw) {
                const u16 s = arr[g0 + tid];
                s_lo_slot[tid] = s;
                s_lo_nc[tid] = a.slots[s].n_cands;
            }
            __syncthreads();
            for (int ci = ci_beg; ci < ci_end; ++ci) {
                const bool has = (tid < gw) && (ci < static_cast<int>(s_lo_nc[tid]));
                const u32 wm = __ballot_sync(kFullMask, has);
                if (lane == 0) {
                    s_lo_wcnt[wid] = static_cast<u32>(__popc(wm));
                }
                __syncthreads();
                if (wid == 0) {
                    const u32 wc = (lane < 8) ? s_lo_wcnt[lane] : 0U;
                    const u32 inc = warp_inclusive_scan_u32(wc, lane);
                    if (lane < 8) {
                        s_lo_wcnt[lane] = inc - wc;
                    }
                    if (lane == 7) {
                        s_lo_tot = inc;
                    }
                }
                __syncthreads();
                if (has) {
                    const u32 pos =
                        out_base + s_lo_wcnt[wid] + static_cast<u32>(__popc(wm & lane_lt_mask));
                    const u32 sub_id =
                        use_sub ? (sub_base + static_cast<u32>((g0 + tid) / grp_sz)) : 0U;
                    a.wave_task_idx[pos] = (sub_id << 20U) |
                        (static_cast<u32>(s_lo_slot[tid]) << 4U) | static_cast<u32>(ci);
                }
                out_base += s_lo_tot;
                __syncthreads();
            }
        }
    };

    // Tier C2: LO cur_sh == 0, all candidates (zero cache traffic, overlaps A0/B0/C1 warming!).
    emit_lo_cands(a.lo_sh0_slots, n_sh0, 0, kMaxCandsPerSlot, 256, 0U, 1, false);

    // Tier A1: HI cur_sh == 3 remaining cand-0 depth-1 draws (t_idx in [1, a1_end)), k-major
    // across 256-slot chunks (finishes full ci==0 DP cache warming without cand-level herd!).
    for (int g0 = 0; g0 < n_hi; g0 += 256) {
        const int rem = n_hi - g0;
        const int gw = (rem < 256) ? rem : 256;
        int my_a1 = 1;
        if (tid < gw) {
            const int slot = static_cast<int>(a.hi_slots[g0 + tid]);
            const u16 off1 = a.slots[slot].cand_task_off[1];
            my_a1 = (off1 > 0U) ? static_cast<int>(off1) : 1;
            s_lo_nc[tid] = static_cast<u8>(my_a1);
        }
        int wmax = my_a1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int o = __shfl_xor_sync(kFullMask, wmax, off);
            if (o > wmax) {
                wmax = o;
            }
        }
        if (lane == 0) {
            s_lo_wcnt[wid] = static_cast<u32>(wmax);
        }
        __syncthreads();
        if (wid == 0) {
            int bmax = (lane < 8) ? static_cast<int>(s_lo_wcnt[lane]) : 1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const int o = __shfl_xor_sync(kFullMask, bmax, off);
                if (o > bmax) {
                    bmax = o;
                }
            }
            if (lane == 0) {
                s_max_a1 = bmax;
            }
        }
        __syncthreads();

        const int max_a1 = s_max_a1;
        for (int t = 1; t < max_a1; ++t) {
            const bool has = (tid < gw) && (t < static_cast<int>(s_lo_nc[tid]));
            const u32 wm = __ballot_sync(kFullMask, has);
            if (lane == 0) {
                s_lo_wcnt[wid] = static_cast<u32>(__popc(wm));
            }
            __syncthreads();
            if (wid == 0) {
                const u32 wc = (lane < 8) ? s_lo_wcnt[lane] : 0U;
                const u32 inc = warp_inclusive_scan_u32(wc, lane);
                if (lane < 8) {
                    s_lo_wcnt[lane] = inc - wc;
                }
                if (lane == 7) {
                    s_lo_tot = inc;
                }
            }
            __syncthreads();
            if (has) {
                const u32 pos =
                    out_base + s_lo_wcnt[wid] + static_cast<u32>(__popc(wm & lane_lt_mask));
                a.wave_task_idx[pos] =
                    0x80000000U | (static_cast<u32>(g0 + tid) << 12U) | static_cast<u32>(t);
            }
            out_base += s_lo_tot;
            __syncthreads();
        }
    }

    // Tier C3: LO cur_sh == 1, cand 1..13 (hits warm sh1 sub-tables, buffers A1->A2 transition).
    emit_lo_cands(a.lo_sh1_slots, n_sh1, 1, kMaxCandsPerSlot, 256, sh1_sub_base, sh1_grp, true);

    // Tier A2: HI cur_sh == 3 remaining tasks (ci >= 1, t_idx >= a1_end) in L2-hot hi_grp groups.
    for (int g_beg = 0; g_beg < n_hi; g_beg += hi_grp) {
        const int g_end = (g_beg + hi_grp < n_hi) ? (g_beg + hi_grp) : n_hi;
        for (int c_beg = g_beg; c_beg < g_end; c_beg += kBuildHiChunkSlots) {
            const int rem = g_end - c_beg;
            const int gw = (rem < kBuildHiChunkSlots) ? rem : kBuildHiChunkSlots;
            if (tid < gw) {
                const int slot = static_cast<int>(a.hi_slots[c_beg + tid]);
                s_nc[tid] = a.slots[slot].n_cands;
            }
            if (tid == 0) {
                s_max_nc = 0;
                s_max_k = 0;
            }
            __syncthreads();

            const int n_off_elems = gw * (kMaxCandsPerSlot + 1);
            for (int idx = tid; idx < n_off_elems; idx += 256) {
                const int wl = idx / (kMaxCandsPerSlot + 1);
                const int c = idx - wl * (kMaxCandsPerSlot + 1);
                if (c <= static_cast<int>(s_nc[wl])) {
                    const int slot = static_cast<int>(a.hi_slots[c_beg + wl]);
                    s_off[wl][c] = a.slots[slot].cand_task_off[c];
                } else {
                    s_off[wl][c] = 0U;
                }
            }
            __syncthreads();

            int local_max_nc = 0;
            int local_max_k = 0;
            if (tid < gw) {
                const int nc = static_cast<int>(s_nc[tid]);
                const u16 off1 = s_off[tid][1];
                s_a1_end[tid] = (off1 > 0U) ? static_cast<u8>(off1) : static_cast<u8>(1U);
                local_max_nc = nc;
                for (int c = 1; c < nc; ++c) {
                    const int d =
                        static_cast<int>(s_off[tid][c + 1]) - static_cast<int>(s_off[tid][c]);
                    if (d > local_max_k) {
                        local_max_k = d;
                    }
                }
            }
            if (wid == 0) {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const int o_nc = __shfl_xor_sync(kFullMask, local_max_nc, off);
                    const int o_k = __shfl_xor_sync(kFullMask, local_max_k, off);
                    if (o_nc > local_max_nc) {
                        local_max_nc = o_nc;
                    }
                    if (o_k > local_max_k) {
                        local_max_k = o_k;
                    }
                }
                if (lane == 0) {
                    s_max_nc = local_max_nc;
                    s_max_k = (local_max_k > kBuildMaxK) ? kBuildMaxK : local_max_k;
                }
            }
            __syncthreads();

            const int max_nc = s_max_nc;
            const int max_k = s_max_k;
            const int n_ci = (max_nc > 1) ? (max_nc - 1) : 0;
            const int n_pairs = n_ci * max_k;
            if (n_pairs <= 0) {
                __syncthreads();
                continue;
            }
            const int n_segs = (n_pairs + 31) / 32;

            for (int p = wid; p < n_pairs; p += 8) {
                const int ci = 1 + (p / max_k);
                const int k = p - (ci - 1) * max_k;
                bool has_t = false;
                if (lane < gw && ci < static_cast<int>(s_nc[lane])) {
                    const int beg_c = static_cast<int>(s_off[lane][ci]);
                    const int cnt = static_cast<int>(s_off[lane][ci + 1]) - beg_c;
                    has_t = (k < cnt) && ((beg_c + k) >= static_cast<int>(s_a1_end[lane]));
                }
                const u32 m0 = __ballot_sync(kFullMask, has_t);
                if (lane == 0) {
                    s_m0[p] = m0;
                    s_cnt[p] = static_cast<u32>(__popc(m0));
                }
            }
            __syncthreads();

            for (int seg = wid; seg < n_segs; seg += 8) {
                const int idx = seg * 32 + lane;
                const u32 c = (idx < n_pairs) ? s_cnt[idx] : 0U;
                const u32 inc = warp_inclusive_scan_u32(c, lane);
                if (idx < n_pairs) {
                    s_poff[idx] = inc - c;
                }
                if (lane == 31) {
                    s_warp_tot[seg] = inc;
                }
            }
            __syncthreads();

            if (wid == 0) {
                const u32 t = (lane < n_segs) ? s_warp_tot[lane] : 0U;
                const u32 inc = warp_inclusive_scan_u32(t, lane);
                if (lane < n_segs) {
                    s_warp_tot[lane] = inc - t;
                }
                if (lane == n_segs - 1) {
                    s_poff[n_pairs] = inc;
                }
            }
            __syncthreads();

            for (int idx = tid; idx < n_pairs; idx += 256) {
                s_poff[idx] += s_warp_tot[idx >> 5];
            }
            __syncthreads();

            for (int p = wid; p < n_pairs; p += 8) {
                if (s_cnt[p] == 0U) {
                    continue;
                }
                const int ci = 1 + (p / max_k);
                const int k = p - (ci - 1) * max_k;
                const u32 base = out_base + s_poff[p];
                const u32 m0 = s_m0[p];
                if (((m0 >> static_cast<u32>(lane)) & 1U) != 0U) {
                    const u32 pos = base + static_cast<u32>(__popc(m0 & lane_lt_mask));
                    const u32 t_idx = static_cast<u32>(s_off[lane][ci]) + static_cast<u32>(k);
                    a.wave_task_idx[pos] =
                        0x80000000U | (static_cast<u32>(c_beg + lane) << 12U) | t_idx;
                }
            }
            out_base += s_poff[n_pairs];
            __syncthreads();
        }
    }

    // Tier D: LO cur_sh == 2, cand 1..13 in L2-hot sh2_grp groups (hits warm sh2 sub-tables!).
    const int sh2_chunk = (sh2_grp < 256) ? sh2_grp : 256;
    emit_lo_cands(
        a.lo_sh2_slots,
        n_sh2,
        1,
        kMaxCandsPerSlot,
        sh2_chunk,
        sh2_sub_base,
        sh2_grp,
        true
    );

    if (tid == 0) {
        *a.d_wave_total = out_base;
        *a.d_work_cursor = 0U;
        *a.d_hi_group_slots = static_cast<u32>(hi_grp);
    }
}

}  // namespace

void launch_mortal_sp_hopper_build_unified(const SpHopperBuildUnifiedArgs& a, cudaStream_t stream) {
    mortal_sp_hopper_build_unified_kernel<<<1U, 256U, 0U, stream>>>(a);
}

}  // namespace hydra3::ext::mortal_detail
