#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "ext/mortal_v4_common.cuh"
#include "mahcu/common.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/yaku.hpp"

namespace hydra3::ext::mortal_detail {

using namespace mahcu;

constexpr u32 kFullMask = 0xFFFFFFFFU;
// Compact 128K-slot L2-resident cache (~30.9 MB < 48 MB RTX 5070 L2) for non-Hopper GPUs:
// bumped by launch_gen per micro-wave -> ZERO cudaMemset, ZERO overflow, ZERO HBM thrashing!
constexpr std::size_t kL2SpCacheSlots = 1ULL << 17U;
constexpr int kMaxCandsPerSlot = 14;
constexpr int kMaxHiTasksPerSlot =
    kMaxCandsPerSlot * 37;  // exact upper bound for depth-1 DRAW(3) split
constexpr int kHiMicroWaveSlots = 12;  // <=12 cur_sh==3 slots/wave (~35-45% L2 load factor)
constexpr int kLoMicroWaveSlots = 96;  // <=96 cur_sh<=2 slots/wave (~25-35% L2 load factor)
constexpr unsigned int kHiWorkersPerSm = 6U;  // caps concurrent warps/slot (kills thundering herd)
constexpr unsigned int kLoWorkersPerSm = 12U;  // full SM saturation on independent cur_sh<=2 tasks

// Hopper / datacenter (sm_90a, 132 SMs, 50 MB L2, 96 GB HBM3e) L2-resident unified schedule:
// - Cache is segmented into up to 96 independent 64K-entry (14.75 MiB = 15.47 MB) L2-resident
//   sub-tables (1.38 GiB max out of 96 GB HBM3e) so 1-3 active sub-tables stay inside GH200's
//   50 MB L2 while giving 16,384 entries/slot for HI (4 slots/sub-table), 1,024/slot for sh==2
//   (64 slots/sub-table), and 256/slot for sh==1 (256 slots/sub-table).
// - Dynamic per-tier sub-table budgeting guarantees strictly disjoint sub_id ranges with zero
//   modulo wrap-around collision for any batch size B <= 65535 and any shanten mix.
// - Seed-first worklist (A0 HI t_idx=0 -> B0 sh2 ci=0 -> C1 sh1 ci=0 -> C2 sh0 all -> A1 HI
//   cand-0 k>=1 -> C3 sh1 ci>=1 -> A2 HI ci>=1 L2-hot groups -> D sh2 ci>=1 L2-hot groups)
//   eliminates cold-cache thundering herds while keeping active L2 span <= 1-2 sub-tables.
// - Default 16 persistent warps/SM (2,112 warps on GH200; live sweep 3803141: 4->78.2, 8->89.5,
//   12->92.3, 16->93.2 g/s) maximizes shanten-LUT latency hiding (override:
//   HYDRA3_MORTAL_HOPPER_WORKERS_PER_SM).
constexpr std::size_t kHopperSubCacheSlots = 1ULL << 16U;
constexpr u32 kHopperSubCacheMask = static_cast<u32>(kHopperSubCacheSlots - 1ULL);
constexpr std::size_t kHopperMaxSubTables = 96U;
constexpr int kHopperHiGroupSlots = 4;
constexpr int kHopperSh2GroupSlots = 64;
constexpr int kHopperSh1GroupSlots = 256;
constexpr int kBuildHiChunkSlots = 32;
constexpr int kBuildMaxK = 37;
constexpr int kBuildPairs = kMaxCandsPerSlot * kBuildMaxK;
constexpr int kBuildSegs = (kBuildPairs + 31) / 32;
constexpr unsigned int kHopperUnifiedWorkersPerSm = 16U;

// Exact mortal_point_calc(is_oya, fu, han).tsumo_total LUTs (584 B total in __constant__ memory).

struct alignas(16) SpCacheKey {
    u32 hm;
    u32 hp;
    u32 hs;
    u32 hz;
    u32 drawn_key;
    u32 slot_kind_sh;  // (slot << 8) | (kind << 4) | sh
    u32 pub_gen;  // (launch_gen << 1) = claimed/writing, ((launch_gen << 1) | 1) = published
    u32 pad0;
};

struct alignas(4) SpMeldInfo {
    u32 meld_chow;
    u32 meld_pung;
    u32 meld_flags;
    u8 meld_hz_triplets;
    u8 n_kan;
    u8 n_closed_kan;
    u8 meld_fu_total;
    u8 meld_red_fan;
    u8 meld_dora_fan;
    u8 mc;
    u8 pad0;
};

constexpr u32 kMeldConcealed = 1U << 0U;
constexpr u32 kMeldHasOutside = 1U << 1U;
constexpr u32 kMeldHasTanyao = 1U << 2U;
constexpr u32 kMeldHasHonor = 1U << 3U;
constexpr u32 kMeldHasTerminal = 1U << 4U;
constexpr u32 kMeldSuited0 = 1U << 5U;
constexpr u32 kMeldSuited1 = 1U << 6U;
constexpr u32 kMeldSuited2 = 1U << 7U;
constexpr u32 kMeldAllGreen = 1U << 8U;

struct SpCacheVal {
    float tp[kMaxSpTurns];
    float wp[kMaxSpTurns];
    float ev[kMaxSpTurns];
};

struct SpFrame {
    u32 hm, hp, hs, hz;
    u32 drawn_key;
    u8 kind;  // 0 = DRAW, 1 = DISCARD
    u8 sh;
    u8 idx;
    u8 n_items;
    u8 sum_req;
    u8 pad0, pad1, pad2;
    u8 item_t37[37];
    u8 item_cnt[37];
    u8 best_t37[kMaxSpTurns];
    float tp[kMaxSpTurns];
    float wp[kMaxSpTurns];
    float ev[kMaxSpTurns];
};

struct SpCandSummary {
    u8 t37;
    u8 shanten_down;
    u8 n_req_tiles;
    u8 pad0;
    u64 req_face_mask;
    float tp[kMaxSpTurns];
    float wp[kMaxSpTurns];
    float ev[kMaxSpTurns];
};

// Per-active-slot state in global memory (~12.4 KB/slot -> L2-resident across all 14 root cands!)
struct SpSlotState {
    float tsumo_p[4][kMaxSpTurns];
    float not_tsumo_p[124][kMaxSpTurns];
    u8 init_wall[34];
    i8 dora34[34];
    u8 init_aka_wall;
    u8 n_left;
    u8 T;
    u8 calc_haitei;
    u8 assume_riichi;
    u8 calc_w_riichi;
    u8 is_oya;
    u8 active_sp;  // 1 if write_obs should emit channels 889..1011
    u8 can_disc_orig;
    u8 sp_can_disc;
    u8 cur_sh;
    u8 n_cands;
    u16 n_hi_tasks;
    u16 cand_task_off[kMaxCandsPerSlot + 1];
    u32 cur_hm, cur_hp, cur_hs, cur_hz;
    SpCandSummary cands[kMaxCandsPerSlot];
};

struct alignas(16) SpTask {
    u16 slot;
    u8 cand_idx;
    u8 sh;
    u8 task_kind;  // 0 = root DRAW(sh) (sh<=2); 1 = depth-1 DISCARD(2) child of DRAW(3)
    u8 draw_cnt;
    u8 sum_req;
    u8 pad0;
    u32 dm, dp, ds, dz;
    u32 drawn_key;
};

// Lean worker SMEM (~3.1 KB/block -> high occupancy on both sm_90a and sm_120!)
struct SpWorkerSmem {
    SpFrame stack[7];
    MortalShantenBase sh_base;
    i8 h37[37];
    i8 dora34[34];
    u8 init_wall[34];
    u8 cur_wall[34];
    u8 init_aka_wall;
    u8 cur_aka_wall;
    u8 T;
    u8 calc_haitei;
    u8 assume_riichi;
    u8 calc_w_riichi;
    u8 is_oya;
    u8 pad0;
    float leaf_sc[32][4];
    float child_tp[kMaxSpTurns];
    float child_wp[kMaxSpTurns];
    float child_ev[kMaxSpTurns];
};

// Lean Hopper worker SMEM (~3.1 KB/block -> >=16 warps/SM on sm_90a, no h37 array needed!).
struct SpWorkerSmemHopper {
    SpFrame stack[7];
    MortalShantenBaseHopper sh_base;
    SpMeldInfo meld_info;
    i8 dora34[34];
    u8 init_wall[34];
    u8 cur_wall[34];
    u8 init_aka_wall;
    u8 cur_aka_wall;
    u8 T;
    u8 calc_haitei;
    u8 assume_riichi;
    u8 calc_w_riichi;
    u8 is_oya;
    u8 root_sh;
    float leaf_sc[32][4];
    float child_tp[kMaxSpTurns];
    float child_wp[kMaxSpTurns];
    float child_ev[kMaxSpTurns];
};

namespace {

// LoLut: [is_oya][fu_idx][han-1] for han in 1..4 (fu_idx 0..14 = fu 20..160 step 10; 15 = fu 25).
// HiLut: [is_oya][han-5] for han in 5..13+ (mangan through kazoe yakuman, independent of fu).
__device__ __constant__ float kTsumoPtsLoLut[2][16][4] = {
    {
        {800.0F, 1500.0F, 2700.0F, 5200.0F},
        {1100.0F, 2000.0F, 4000.0F, 7900.0F},
        {1500.0F, 2700.0F, 5200.0F, 8000.0F},
        {1600.0F, 3200.0F, 6400.0F, 8000.0F},
        {2000.0F, 4000.0F, 7900.0F, 8000.0F},
        {2400.0F, 4700.0F, 8000.0F, 8000.0F},
        {2700.0F, 5200.0F, 8000.0F, 8000.0F},
        {3100.0F, 5900.0F, 8000.0F, 8000.0F},
        {3200.0F, 6400.0F, 8000.0F, 8000.0F},
        {3600.0F, 7200.0F, 8000.0F, 8000.0F},
        {4000.0F, 7900.0F, 8000.0F, 8000.0F},
        {4300.0F, 8000.0F, 8000.0F, 8000.0F},
        {4700.0F, 8000.0F, 8000.0F, 8000.0F},
        {4800.0F, 8000.0F, 8000.0F, 8000.0F},
        {5200.0F, 8000.0F, 8000.0F, 8000.0F},
        {800.0F, 1600.0F, 3200.0F, 6400.0F},
    },
    {
        {1200.0F, 2100.0F, 3900.0F, 7800.0F},
        {1500.0F, 3000.0F, 6000.0F, 11700.0F},
        {2100.0F, 3900.0F, 7800.0F, 12000.0F},
        {2400.0F, 4800.0F, 9600.0F, 12000.0F},
        {3000.0F, 6000.0F, 11700.0F, 12000.0F},
        {3600.0F, 6900.0F, 12000.0F, 12000.0F},
        {3900.0F, 7800.0F, 12000.0F, 12000.0F},
        {4500.0F, 8700.0F, 12000.0F, 12000.0F},
        {4800.0F, 9600.0F, 12000.0F, 12000.0F},
        {5400.0F, 10800.0F, 12000.0F, 12000.0F},
        {6000.0F, 11700.0F, 12000.0F, 12000.0F},
        {6300.0F, 12000.0F, 12000.0F, 12000.0F},
        {6900.0F, 12000.0F, 12000.0F, 12000.0F},
        {7200.0F, 12000.0F, 12000.0F, 12000.0F},
        {7800.0F, 12000.0F, 12000.0F, 12000.0F},
        {1200.0F, 2400.0F, 4800.0F, 9600.0F},
    },
};

__device__ __constant__ float kTsumoPtsHiLut[2][9] = {
    {8000.0F, 12000.0F, 12000.0F, 16000.0F, 16000.0F, 16000.0F, 24000.0F, 24000.0F, 32000.0F},
    {12000.0F, 18000.0F, 18000.0F, 24000.0F, 24000.0F, 24000.0F, 36000.0F, 36000.0F, 48000.0F},
};

__device__ __constant__ float kUradoraProb[5][13] = {
    {0.639485F, 0.327801F, 0.0327134F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F},
    {0.406736F,
     0.42281F,
     0.147966F,
     0.021674F,
     0.0008142F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F},
    {0.257516F,
     0.406819F,
     0.246851F,
     0.0757724F,
     0.0122266F,
     0.0008004F,
     1.43e-5F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F},
    {0.162199F,
     0.346513F,
     0.301539F,
     0.142396F,
     0.0401276F,
     0.0066491F,
     0.0005575F,
     1.85e-5F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F},
    {0.101768F,
     0.275319F,
     0.313742F,
     0.20189F,
     0.081774F,
     0.0215394F,
     0.0035918F,
     0.0003607F,
     1.52e-5F,
     3.0e-7F,
     0.0F,
     0.0F,
     0.0F},
};

__device__ __forceinline__ u32 ld_acquire_u32(const u32* ptr) noexcept {
    u32 val = 0U;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ u32 ld_relaxed_u32(const u32* ptr) noexcept {
    u32 val = 0U;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_release_u32(u32* ptr, u32 val) noexcept {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

// 5-instruction warp suffix sum: returns sum_{j=lane}^{T-1} v_j (requires v == 0 for lane >= T).
__device__ __forceinline__ float warp_suffix_sum(float v, int lane, int T) noexcept {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float up = __shfl_down_sync(kFullMask, v, off);
        if (lane + off < T) {
            v += up;
        }
    }
    return v;
}

__device__ __forceinline__ u32 warp_inclusive_scan_u32(u32 v, int lane) noexcept {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const u32 up = __shfl_up_sync(kFullMask, v, static_cast<unsigned int>(off));
        if (lane >= off) {
            v += up;
        }
    }
    return v;
}

// Branchless 4-scalar sorting network (zero stack!) inserting t37 into sorted 3-byte key.
__device__ __forceinline__ u32 insert_drawn_sorted(u32 key, u8 t37) noexcept {
    u8 a0 = static_cast<u8>(key & 0xFFU);
    u8 a1 = static_cast<u8>((key >> 8U) & 0xFFU);
    u8 a2 = static_cast<u8>((key >> 16U) & 0xFFU);
    u8 a3 = t37;
    auto cswap = [](u8& x, u8& y) {
        if (y < x) {
            const u8 t = x;
            x = y;
            y = t;
        }
    };
    cswap(a2, a3);
    cswap(a1, a2);
    cswap(a0, a1);
    return static_cast<u32>(a0) | (static_cast<u32>(a1) << 8U) | (static_cast<u32>(a2) << 16U) |
        0xFF000000U;
}

__device__ __forceinline__ u32
hash_sp_key(u32 hm, u32 hp, u32 hs, u32 hz, u32 dk, u32 tag) noexcept {
    u32 h = hm * 2654435761U;
    h ^= hp * 2246822519U;
    h = (h << 13U) | (h >> 19U);
    h ^= hs * 3266489917U;
    h ^= hz * 668265263U;
    h = (h << 15U) | (h >> 17U);
    h ^= dk * 374761393U;
    h ^= tag * 1640531527U;
    h ^= (h >> 16U);
    return h;
}

__device__ __forceinline__ void rebuild_wall_from_drawn_warp(
    SpWorkerSmem& sm,
    u32 dk,
    int lane
) noexcept {
    sm.cur_wall[lane] = sm.init_wall[lane];
    if (lane < 2) {
        sm.cur_wall[32 + lane] = sm.init_wall[32 + lane];
    }
    __syncwarp();
    if (lane == 0) {
        u8 aka_out = sm.init_aka_wall;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const u8 t = static_cast<u8>((dk >> static_cast<u32>(i * 8)) & 0xFFU);
            if (t == 0xFFU)
                break;
            const int f = to_tile_type(static_cast<int>(t));
            if (sm.cur_wall[f] > 0U)
                --sm.cur_wall[f];
            if (t >= 34U) {
                aka_out &= static_cast<u8>(~(1U << static_cast<u32>(t - 34U)));
            }
        }
        sm.cur_aka_wall = aka_out;
    }
    __syncwarp();
}

// Warp-safe, read-only leaf yaku + uradora scorer (no sm.cur_wall mutation -> 32-lane parallel!).
__device__ __forceinline__ bool compute_leaf_scores_lane(
    const MortalExtractedState& e,
    const Tables& tables,
    const SpWorkerSmem& sm,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    int win_t37,
    float* out_sc4
) noexcept {
    const int mc = static_cast<int>((hz >> 24U) & 7U);
    const bool assume_r = (sm.assume_riichi != 0U);
    const bool is_oya = (sm.is_oya != 0U);
    const YakuValue yv = yaku_evaluate(
        tables,
        sm.h37,
        e.melds,
        mc,
        win_t37,
        assume_r,
        false,
        static_cast<int>(e.bakaze) - 27,
        static_cast<int>(e.jikaze) - 27,
        sm.dora34,
        true,
        nullptr,
        false
    );
    if (!yv.has_yaku) {
        return false;
    }
    if (yv.fu == 0) {
        const float ypts = static_cast<float>(
            mortal_point_from_base(is_oya, 8000 * ((yv.fan > 0) ? yv.fan : 1)).tsumo_total
        );
        out_sc4[0] = ypts;
        out_sc4[1] = ypts;
        out_sc4[2] = ypts;
        out_sc4[3] = ypts;
        return true;
    }
    const int fu = yv.fu;
    const int han = yv.fan;
    if (assume_r && e.n_dora_ind == 1U) {
        const int wf = to_tile_type(win_t37);
        u32 wm = hm, wp = hp, ws = hs, wz = hz;
        mortal_swar_add_t37(wm, wp, ws, wz, win_t37);
        int n1 = 0, n2 = 0, n3 = 0, n4 = 0;
        int tot_w = 0;
        for (int f = 0; f < 34; ++f) {
            const int w_cur =
                static_cast<int>(sm.cur_wall[f]) - ((f == wf && sm.cur_wall[f] > 0U) ? 1 : 0);
            tot_w += w_cur;
            const int c = mortal_swar_cnt(wm, wp, ws, wz, f);
            if (c > 0 && c <= 4) {
                const int pf = mortal_dora_prev(f);
                const int wc = static_cast<int>(sm.cur_wall[pf]) -
                    ((pf == wf && sm.cur_wall[pf] > 0U) ? 1 : 0);
                if (c == 1)
                    n1 += wc;
                else if (c == 2)
                    n2 += wc;
                else if (c == 3)
                    n3 += wc;
                else
                    n4 += wc;
            }
        }
        const int sum_ind = n1 + n2 + n3 + n4;
        const int n0 = (tot_w > sum_ind) ? (tot_w - sum_ind) : 0;
        const float inv_w = (tot_w > 0) ? (1.0F / static_cast<float>(tot_w)) : 0.0F;
        for (int i = 0; i < 4; ++i) {
            float ev = 0.0F;
            if (n0 > 0)
                ev += (static_cast<float>(n0) * inv_w) *
                    static_cast<float>(mortal_point_calc(is_oya, fu, han + i).tsumo_total);
            if (n1 > 0)
                ev += (static_cast<float>(n1) * inv_w) *
                    static_cast<float>(mortal_point_calc(is_oya, fu, han + i + 1).tsumo_total);
            if (n2 > 0)
                ev += (static_cast<float>(n2) * inv_w) *
                    static_cast<float>(mortal_point_calc(is_oya, fu, han + i + 2).tsumo_total);
            if (n3 > 0)
                ev += (static_cast<float>(n3) * inv_w) *
                    static_cast<float>(mortal_point_calc(is_oya, fu, han + i + 3).tsumo_total);
            if (n4 > 0)
                ev += (static_cast<float>(n4) * inv_w) *
                    static_cast<float>(mortal_point_calc(is_oya, fu, han + i + 4).tsumo_total);
            out_sc4[i] = ev;
        }
    } else if (assume_r && e.n_dora_ind > 1U) {
        const int row = (e.n_dora_ind <= 5U) ? (static_cast<int>(e.n_dora_ind) - 1) : 4;
        for (int i = 0; i < 4; ++i) {
            float ev = 0.0F;
            for (int j = 0; j < 13; ++j) {
                const float p = kUradoraProb[row][j];
                if (p > 0.0F) {
                    ev += p *
                        static_cast<float>(mortal_point_calc(is_oya, fu, han + i + j).tsumo_total);
                }
            }
            out_sc4[i] = ev;
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            out_sc4[i] = static_cast<float>(mortal_point_calc(is_oya, fu, han + i).tsumo_total);
        }
    }
    return true;
}

}  // namespace
}  // namespace hydra3::ext::mortal_detail
