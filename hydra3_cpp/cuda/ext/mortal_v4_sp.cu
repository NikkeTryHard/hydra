// 100% GPU candidate-parallel, lock-free cached, zero-spill (STACK: 0) Mortal v4 SPTable
// calculator matching libriichi::algo::sp::SPCalculator (calc_tegawari=false,
// calc_shanten_down=false) and emitting observation channels 889..1011.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "ext/mortal_v4_common.cuh"

namespace hydra3::ext::mortal_detail {

namespace {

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

// 2-tier L1-line (4-way first -> 12-way fallback) lock-free lookup into shared SoA cache.
// Probes pub_gen with ld.relaxed.gpu (zero L1 invalidation on misses) and establishes formal
// release-acquire ordering via a single ld.acquire.gpu on win_lane + bar.cta.sync (blockDim == 32),
// avoiding 17x duplicate acquire loads on every cache hit.
__device__ __forceinline__ bool sp_cache_lookup(
    const SpCacheKey* keys,
    const SpCacheVal* vals,
    u32 cache_mask,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    u32 dk,
    u32 slot_kind_sh,
    u32 launch_gen,
    int T,
    int lane,
    SpWorkerSmem& sm
) noexcept {
    const u32 h0 = hash_sp_key(hm, hp, hs, hz, dk, slot_kind_sh);
    const u32 busy_gen = launch_gen << 1U;
    const u32 ready_gen = busy_gen | 1U;
    bool hit = false;
    bool empty = false;
    int probe_idx = 0;
    if (lane < 4) {
        probe_idx = static_cast<int>((h0 + static_cast<u32>(lane)) & cache_mask);
        const u32 pg = ld_relaxed_u32(&keys[probe_idx].pub_gen);
        if (pg == ready_gen) {
            (void)ld_acquire_u32(&keys[probe_idx].pub_gen);
            const SpCacheKey& k = keys[probe_idx];
            hit =
                (k.slot_kind_sh == slot_kind_sh && k.hm == hm && k.hp == hp && k.hs == hs &&
                 k.hz == hz && k.drawn_key == dk);
        } else if (pg < busy_gen) {
            empty = true;
        }
    }
    u32 hmask = __ballot_sync(kFullMask, hit);
    if (hmask == 0U) {
        if (__ballot_sync(kFullMask, empty) != 0U) {
            return false;
        }
        if (lane < 12) {
            probe_idx = static_cast<int>((h0 + static_cast<u32>(lane + 4)) & cache_mask);
            const u32 pg = ld_relaxed_u32(&keys[probe_idx].pub_gen);
            if (pg == ready_gen) {
                (void)ld_acquire_u32(&keys[probe_idx].pub_gen);
                const SpCacheKey& k = keys[probe_idx];
                hit =
                    (k.slot_kind_sh == slot_kind_sh && k.hm == hm && k.hp == hp && k.hs == hs &&
                     k.hz == hz && k.drawn_key == dk);
            }
        }
        hmask = __ballot_sync(kFullMask, hit);
        if (hmask == 0U) {
            return false;
        }
    }
    const int win_lane = __ffs(static_cast<int>(hmask)) - 1;
    const int found_idx = __shfl_sync(kFullMask, probe_idx, win_lane);
    // win_lane already executed ld.acquire.gpu on keys[found_idx].pub_gen == ready_gen;
    // __syncthreads() (bar.cta.sync on 1-warp CTA) transitively orders all lanes' payload loads.
    __syncthreads();
    if (lane < T) {
        const SpCacheVal& src = vals[found_idx];
        sm.child_tp[lane] = src.tp[lane];
        sm.child_wp[lane] = src.wp[lane];
        sm.child_ev[lane] = src.ev[lane];
    }
    __syncwarp();
    return true;
}

// Lock-free write-once-per-launch publication into shared SoA cache with warp-parallel coalesced
// payload writes (3 warp stores instead of 51 serial lane-0 stores).
// Uses __syncthreads() (bar.cta.sync on 1-warp CTA) before lane-0 st.release.gpu so all lanes'
// global writes are formally ordered before ready_gen publication under the PTX memory model.
__device__ __forceinline__ void sp_cache_store(
    SpCacheKey* keys,
    SpCacheVal* vals,
    u32 cache_mask,
    const SpFrame& fr,
    u32 slot_kind_sh,
    u32 launch_gen,
    int T,
    int lane
) noexcept {
    const u32 busy_gen = launch_gen << 1U;
    const u32 ready_gen = busy_gen | 1U;
    int claimed_idx = -1;
    if (lane == 0) {
        const u32 h0 = hash_sp_key(fr.hm, fr.hp, fr.hs, fr.hz, fr.drawn_key, slot_kind_sh);
        for (int p = 0; p < 16; ++p) {
            const int idx = static_cast<int>((h0 + static_cast<u32>(p)) & cache_mask);
            const u32 pg = ld_relaxed_u32(&keys[idx].pub_gen);
            if (pg == ready_gen) {
                (void)ld_acquire_u32(&keys[idx].pub_gen);
                if (keys[idx].slot_kind_sh == slot_kind_sh && keys[idx].hm == fr.hm &&
                    keys[idx].hp == fr.hp && keys[idx].hs == fr.hs && keys[idx].hz == fr.hz &&
                    keys[idx].drawn_key == fr.drawn_key) {
                    break;
                }
            }
            if (pg < busy_gen) {
                if (atomicCAS(&keys[idx].pub_gen, pg, busy_gen) == pg) {
                    keys[idx].hm = fr.hm;
                    keys[idx].hp = fr.hp;
                    keys[idx].hs = fr.hs;
                    keys[idx].hz = fr.hz;
                    keys[idx].drawn_key = fr.drawn_key;
                    keys[idx].slot_kind_sh = slot_kind_sh;
                    claimed_idx = idx;
                    break;
                }
            }
        }
    }
    claimed_idx = __shfl_sync(kFullMask, claimed_idx, 0);
    if (claimed_idx >= 0) {
        if (lane < T) {
            SpCacheVal& dst = vals[claimed_idx];
            dst.tp[lane] = fr.tp[lane];
            dst.wp[lane] = fr.wp[lane];
            dst.ev[lane] = fr.ev[lane];
        }
        __syncthreads();
        if (lane == 0) {
            st_release_u32(&keys[claimed_idx].pub_gen, ready_gen);
        }
    }
    __syncwarp();
}

// Hopper-isolated fast 128B-cache-line-aligned lookup & 16-lane parallel store.
// Skips tp[lane] global loads/stores for sh == 0 (never read by DRAW(1), cutting 33% of traffic).
__device__ __forceinline__ bool sp_cache_lookup_hopper(
    const SpCacheKey* keys,
    const SpCacheVal* vals,
    u32 cache_mask,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    u32 dk,
    u32 slot_kind_sh,
    u8 sh,
    u32 launch_gen,
    int T,
    int lane,
    SpWorkerSmemHopper& sm
) noexcept {
    const u32 h0 = hash_sp_key(hm, hp, hs, hz, dk, slot_kind_sh) & ~3U;
    const u32 busy_gen = launch_gen << 1U;
    const u32 ready_gen = busy_gen | 1U;
    bool hit = false;
    bool empty = false;
    int probe_idx = 0;
    if (lane < 4) {
        probe_idx = static_cast<int>((h0 + static_cast<u32>(lane)) & cache_mask);
        const u32 pg = ld_relaxed_u32(&keys[probe_idx].pub_gen);
        if (pg == ready_gen) {
            (void)ld_acquire_u32(&keys[probe_idx].pub_gen);
            const SpCacheKey& k = keys[probe_idx];
            hit =
                (k.slot_kind_sh == slot_kind_sh && k.hm == hm && k.hp == hp && k.hs == hs &&
                 k.hz == hz && k.drawn_key == dk);
        } else if (pg < busy_gen) {
            empty = true;
        }
    }
    u32 hmask = __ballot_sync(kFullMask, hit);
    if (hmask == 0U) {
        if (__ballot_sync(kFullMask, empty) != 0U) {
            return false;
        }
        if (lane < 12) {
            probe_idx = static_cast<int>((h0 + static_cast<u32>(lane + 4)) & cache_mask);
            const u32 pg = ld_relaxed_u32(&keys[probe_idx].pub_gen);
            if (pg == ready_gen) {
                (void)ld_acquire_u32(&keys[probe_idx].pub_gen);
                const SpCacheKey& k = keys[probe_idx];
                hit =
                    (k.slot_kind_sh == slot_kind_sh && k.hm == hm && k.hp == hp && k.hs == hs &&
                     k.hz == hz && k.drawn_key == dk);
            }
        }
        hmask = __ballot_sync(kFullMask, hit);
        if (hmask == 0U) {
            return false;
        }
    }
    const int win_lane = __ffs(static_cast<int>(hmask)) - 1;
    const int found_idx = __shfl_sync(kFullMask, probe_idx, win_lane);
    __syncthreads();
    if (lane < T) {
        const SpCacheVal& src = vals[found_idx];
        sm.child_tp[lane] = (sh > 0U) ? src.tp[lane] : 0.0F;
        sm.child_wp[lane] = src.wp[lane];
        sm.child_ev[lane] = src.ev[lane];
    }
    __syncwarp();
    return true;
}

__device__ __forceinline__ void sp_cache_store_hopper(
    SpCacheKey* keys,
    SpCacheVal* vals,
    u32 cache_mask,
    const SpFrame& fr,
    u32 slot_kind_sh,
    u32 launch_gen,
    int T,
    int lane
) noexcept {
    const u32 h0 = hash_sp_key(fr.hm, fr.hp, fr.hs, fr.hz, fr.drawn_key, slot_kind_sh) & ~3U;
    const u32 busy_gen = launch_gen << 1U;
    const u32 ready_gen = busy_gen | 1U;
    int probe_idx = 0;
    u32 pg = 0U;
    bool dup = false;
    bool empty = false;
    if (lane < 16) {
        probe_idx = static_cast<int>((h0 + static_cast<u32>(lane)) & cache_mask);
        pg = ld_relaxed_u32(&keys[probe_idx].pub_gen);
        if (pg == ready_gen) {
            (void)ld_acquire_u32(&keys[probe_idx].pub_gen);
            const SpCacheKey& k = keys[probe_idx];
            dup =
                (k.slot_kind_sh == slot_kind_sh && k.hm == fr.hm && k.hp == fr.hp &&
                 k.hs == fr.hs && k.hz == fr.hz && k.drawn_key == fr.drawn_key);
        } else if (pg < busy_gen) {
            empty = true;
        }
    }
    if (__ballot_sync(kFullMask, dup) != 0U) {
        return;
    }
    u32 emask = __ballot_sync(kFullMask, empty);
    int claimed_idx = -1;
    while (emask != 0U) {
        const int cand_lane = __ffs(static_cast<int>(emask)) - 1;
        emask &= (emask - 1U);
        bool won = false;
        if (lane == cand_lane) {
            if (atomicCAS(&keys[probe_idx].pub_gen, pg, busy_gen) == pg) {
                SpCacheKey& dst_k = keys[probe_idx];
                dst_k.hm = fr.hm;
                dst_k.hp = fr.hp;
                dst_k.hs = fr.hs;
                dst_k.hz = fr.hz;
                dst_k.drawn_key = fr.drawn_key;
                dst_k.slot_kind_sh = slot_kind_sh;
                won = true;
            }
        }
        if (__any_sync(kFullMask, won)) {
            claimed_idx = __shfl_sync(kFullMask, probe_idx, cand_lane);
            break;
        }
    }
    if (claimed_idx >= 0) {
        if (lane < T) {
            SpCacheVal& dst = vals[claimed_idx];
            if (fr.sh > 0U) {
                dst.tp[lane] = fr.tp[lane];
            }
            dst.wp[lane] = fr.wp[lane];
            dst.ev[lane] = fr.ev[lane];
        }
        __syncthreads();
        if (lane == 0) {
            st_release_u32(&keys[claimed_idx].pub_gen, ready_gen);
        }
    }
    __syncwarp();
}

__device__ __forceinline__ void compute_meld_info_lane0(
    const MortalExtractedState& e,
    const i8* dora34,
    int mc,
    SpMeldInfo& out
) noexcept {
    u32 meld_chow = 0U;
    u32 meld_pung = 0U;
    u32 meld_flags = kMeldConcealed | kMeldHasOutside | kMeldAllGreen;
    u8 hz_trips = 0U;
    int n_kan = 0;
    int n_closed_kan = 0;
    int meld_fu_total = 0;
    int meld_red_fan = 0;
    int meld_dora_fan = 0;

    for (int slot = 0; slot < mc && slot < kMaxMelds; ++slot) {
        if (meld_contains_red(e.melds[slot])) {
            ++meld_red_fan;
        }
    }

    auto add_face = [&](int f, int amt) {
        meld_dora_fan += amt * static_cast<int>(dora34[f]);
        if (f >= 27) {
            meld_flags |= kMeldHasHonor;
            if (amt >= 3) {
                hz_trips |= static_cast<u8>(1U << static_cast<u32>(f - 27));
            }
            if (f != 32) {
                meld_flags &= ~kMeldAllGreen;
            }
        } else {
            meld_flags |= (kMeldSuited0 << static_cast<u32>(f / 9));
            const int r = f % 9;
            if (r == 0 || r == 8) {
                meld_flags |= kMeldHasTerminal;
            } else {
                meld_flags |= kMeldHasTanyao;
            }
            if (!is_all_green_tile(f)) {
                meld_flags &= ~kMeldAllGreen;
            }
        }
    };

    for (int slot = 0; slot < kMaxMelds; ++slot) {
        const u16 m = e.melds[slot];
        if (meld_is_empty(m)) {
            continue;
        }
        if (!meld_is_closed_kan(m)) {
            meld_flags &= ~kMeldConcealed;
        }
        if (!meld_has_outside(m)) {
            meld_flags &= ~kMeldHasOutside;
        }
        n_kan += meld_is_kan(m) ? 1 : 0;
        n_closed_kan += meld_is_closed_kan(m) ? 1 : 0;
        meld_fu_total += meld_fu(m);
        const int target = meld_target_type(m);
        if (meld_is_chi(m)) {
            const int start = clamp_int(target - chi_index(meld_action(m)), 0, 31);
            meld_chow |= 1U << static_cast<u32>(start);
            add_face(start, 1);
            add_face(start + 1, 1);
            add_face(start + 2, 1);
        } else {
            if ((meld_is_pon(m) || meld_is_kan(m)) && target < 27) {
                meld_pung |= 1U << static_cast<u32>(target);
            }
            const int amt = (meld_is_pon(m) ? 3 : 0) + (meld_is_kan(m) ? 4 : 0);
            if (amt > 0) {
                add_face(target, amt);
            }
        }
    }

    out.meld_chow = meld_chow;
    out.meld_pung = meld_pung;
    out.meld_flags = meld_flags;
    out.meld_hz_triplets = hz_trips;
    out.n_kan = static_cast<u8>(n_kan);
    out.n_closed_kan = static_cast<u8>(n_closed_kan);
    out.meld_fu_total = static_cast<u8>(meld_fu_total);
    out.meld_red_fan = static_cast<u8>(meld_red_fan);
    out.meld_dora_fan = static_cast<u8>(meld_dora_fan);
    out.mc = static_cast<u8>(mc);
    out.pad0 = 0U;
}

__device__ __forceinline__ float mortal_tsumo_pts_fast(
    bool is_oya,
    int fu_idx,
    int fu,
    int han
) noexcept {
    const int oya = is_oya ? 1 : 0;
    if (han >= 5) {
        const int hi = (han >= 13) ? 8 : (han - 5);
        return kTsumoPtsHiLut[oya][hi];
    }
    if (fu_idx >= 0) {
        const int li = (han <= 1) ? 0 : (han - 1);
        return kTsumoPtsLoLut[oya][fu_idx][li];
    }
    return static_cast<float>(mortal_point_calc(is_oya, fu, han).tsumo_total);
}

// 100% bit-exact SWAR-native tsumo yaku evaluator for Hopper SP leaves matching mahcu::yaku_evaluate
// (is_ron=false, use_red_fives=true, enable_single_double_yakuman=false) across ALL 52 yaku
// including all 13 yakuman, chiitoitsu, kokushi, and multi-yakuman stacking.
// Uses sm.sh_base.code[0..2] (zero suit-code loops), precomputed SpMeldInfo (zero meld loops),
// precomputed base_hand_dora (zero 34-face dora loops), and 1-pattern register reuse (STACK: 0!).
__device__ __forceinline__ YakuValue sp_leaf_yaku_tsumo_hopper(
    const Tables& tables,
    const SpWorkerSmemHopper& sm,
    u32 wm,
    u32 wp,
    u32 ws,
    u32 wz,
    int win_t37,
    int wf,
    int prev_w,
    int seat_w,
    bool assume_r,
    int base_hand_dora,
    int base_red_fan
) noexcept {
    const SpMeldInfo& mi = sm.meld_info;
    const bool is_hand_concealed = (mi.meld_flags & kMeldConcealed) != 0U;
    const bool meld_outside = (mi.meld_flags & kMeldHasOutside) != 0U;

    const u32 h_ge3 = ((wz & (wz >> 1U)) | (wz >> 2U)) & 0x00049249U;
    const u32 h_eq2 = (~wz & (wz >> 1U) & ~(wz >> 2U)) & 0x00049249U;
    const u32 h_eq3 = (wz & (wz >> 1U) & ~(wz >> 2U)) & 0x00049249U;
    const u32 flat_h_ge3 = mahcu::swar::pack7_step3(h_ge3) | static_cast<u32>(mi.meld_hz_triplets);
    const u32 flat_h_ge2 = mahcu::swar::pack7_step3(((wz >> 1U) | (wz >> 2U)) & 0x00049249U) |
        static_cast<u32>(mi.meld_hz_triplets);

    const int four_winds = __popc(flat_h_ge3 & 0x0FU);
    const int three_dragons = __popc((flat_h_ge3 >> 4U) & 0x07U);

    const u32 suited_or = wm | wp | ws;
    const bool has_tanyao =
        ((mi.meld_flags & kMeldHasTanyao) != 0U) || ((suited_or & 0x00FFFFF8U) != 0U);
    const bool has_honor = ((mi.meld_flags & kMeldHasHonor) != 0U) || ((wz & 0x001FFFFFU) != 0U);
    const bool suited0 = ((mi.meld_flags & kMeldSuited0) != 0U) || ((wm & 0x07FFFFFFU) != 0U);
    const bool suited1 = ((mi.meld_flags & kMeldSuited1) != 0U) || ((wp & 0x07FFFFFFU) != 0U);
    const bool suited2 = ((mi.meld_flags & kMeldSuited2) != 0U) || ((ws & 0x07FFFFFFU) != 0U);
    const int flush_suits = (suited0 ? 1 : 0) + (suited1 ? 1 : 0) + (suited2 ? 1 : 0);
    const bool is_flush = (flush_suits == 1);
    const bool has_suited = (flush_suits > 0);
    const bool has_outside_in_flatten =
        ((mi.meld_flags & kMeldHasTerminal) != 0U) || ((suited_or & 0x07000007U) != 0U);
    const bool is_all_green = ((mi.meld_flags & kMeldAllGreen) != 0U) &&
        ((wm & 0x07FFFFFFU) == 0U) && ((wp & 0x07FFFFFFU) == 0U) && ((ws & 0x071C7007U) == 0U) &&
        ((wz & 0x001C7FFFU) == 0U);

    const int c_seat = static_cast<int>((wz >> static_cast<u32>(seat_w * 3)) & 7U);
    const int c_prev = static_cast<int>((wz >> static_cast<u32>(prev_w * 3)) & 7U);
    const bool is_pinfu_base = is_hand_concealed && (mi.mc == 0U) && (wf < 27) &&
        ((h_ge3 & 0x00000249U) == 0U) && (c_seat == 0) && (c_prev == 0) &&
        ((wz & 0x001FF000U) == 0U);

    const int concealed_honor_pungs = __popc(h_ge3) + static_cast<int>(mi.n_closed_kan);
    const bool seat_pair = (c_seat == 2);
    const bool prev_pair = (c_prev == 2);
    const int wind_pair_fu =
        (seat_w == prev_w && seat_pair) ? 4 : ((seat_pair ? 2 : 0) + (prev_pair ? 2 : 0));
    const bool any_dragon_pair = (h_eq2 & 0x00049000U) != 0U;
    int fu_base = 2 + static_cast<int>(mi.meld_fu_total) + wind_pair_fu +
        (any_dragon_pair ? 2 : 0) + 8 * __popc(h_eq3);
    if (wf >= 27 && ((wz >> static_cast<u32>((wf - 27) * 3)) & 7U) == 2U) {
        fu_base += 2;
    }

    const int code0 = sm.sh_base.code[0] + ((wf < 9) ? pow5(wf) : 0);
    const int code1 = sm.sh_base.code[1] + ((wf >= 9 && wf < 18) ? pow5(wf - 9) : 0);
    const int code2 = sm.sh_base.code[2] + ((wf >= 18 && wf < 27) ? pow5(wf - 18) : 0);
    const int wf_suit = (wf < 27) ? (wf / 9) : -1;
    const int wf_pos = (wf < 27) ? (wf - wf_suit * 9) : 0;

    int best_key = -1;
    int best_p_fan = 0;
    bool best_p_has_yaku = false;
    bool best_p_ryan = false;
    int fu_best = 20;
    bool four_pungs = false;
    bool any_nine_gates = false;

#pragma unroll 1
    for (int pat = 0; pat < 3; ++pat) {
        bool ps_pinfu = is_pinfu_base;
        bool ps_outside = meld_outside;
        int ps_dc = 0;
        u32 ps_chow = mi.meld_chow;
        u32 ps_pung = mi.meld_pung;
        int ps_cpung = concealed_honor_pungs;
        bool ps_ng = false;
        int ps_fu = fu_base;

#pragma unroll 1
        for (int suit = 0; suit < 3; ++suit) {
            const int scode = (suit == 0) ? code0 : ((suit == 1) ? code1 : code2);
            const u32 entry = mahcu::swar::table_ldg(
                tables.yaku + static_cast<std::size_t>(scode) * 3U + static_cast<std::size_t>(pat)
            );
            const int head = static_cast<int>(entry & 0xFU);
            const int chow = static_cast<int>((entry >> 4U) & 0x7FU);
            const int pung = static_cast<int>((entry >> 11U) & 0x1FFU);
            const int n_pung = static_cast<int>((entry >> 20U) & 0x7U);
            const int n_dc = static_cast<int>((entry >> 23U) & 0x3U);
            const int out_c = static_cast<int>((entry >> 25U) & 0x1U);
            const int ng_c = static_cast<int>(entry >> 26U);

            const bool in_range = (suit == wf_suit);
            const int open_end = ((chow ^ (chow & 1)) << 2) | (chow ^ (chow & 0x40));
            ps_pinfu = ps_pinfu && (!in_range || (((open_end >> wf_pos) & 1) == 1)) && (pung == 0);
            ps_outside = ps_outside && (out_c == 1);
            ps_dc += n_dc;
            ps_chow |= static_cast<u32>(chow) << static_cast<u32>(9 * suit);
            ps_pung |= static_cast<u32>(pung) << static_cast<u32>(9 * suit);
            ps_cpung += n_pung;
            ps_ng = ps_ng || (ng_c == 1);

            const int outside_pung = pung & 0x101;
            const int n_outside_pung = (outside_pung & 1) + ((outside_pung >> 8) & 1);
            const bool strong = in_range &&
                (((((1 << head) | ((chow & 1) << 2) | (chow & 0x40) | (chow << 1)) >> wf_pos) &
                  1) == 1);
            ps_fu += 4 * n_pung + 4 * n_outside_pung + (strong ? 2 : 0);
        }

        if (ps_pinfu) {
            ps_fu = 0;
        }
        ps_fu += 20;
        if (!is_hand_concealed && ps_fu == 20) {
            ps_fu += 10;
        }

        four_pungs = four_pungs || (ps_cpung == 4);
        any_nine_gates = any_nine_gates || ps_ng;

        int p_fan = 0;
        bool p_has_yaku = false;
        const bool p_ryan = (ps_dc == 2);
        if (ps_pinfu) {
            p_fan += is_hand_concealed ? 1 : 0;
            p_has_yaku = true;
        }
        if (is_hand_concealed && ps_dc == 1) {
            p_fan += 1;
            p_has_yaku = true;
        }
        if (p_ryan) {
            p_fan += is_hand_concealed ? 3 : 0;
            p_has_yaku = true;
        }
        if (ps_outside && has_honor && has_tanyao) {
            p_fan += is_hand_concealed ? 2 : 1;
            p_has_yaku = true;
        }
        if (ps_outside && !has_honor) {
            p_fan += is_hand_concealed ? 3 : 2;
            p_has_yaku = true;
        }
        if (((ps_chow & 0x49U) == 0x49U) || (((ps_chow >> 9U) & 0x49U) == 0x49U) ||
            (((ps_chow >> 18U) & 0x49U) == 0x49U)) {
            p_fan += is_hand_concealed ? 2 : 1;
            p_has_yaku = true;
        }
        if ((ps_chow & (ps_chow >> 9U) & (ps_chow >> 18U) & 0xFFU) != 0U) {
            p_fan += is_hand_concealed ? 2 : 1;
            p_has_yaku = true;
        }
        if ((ps_pung & (ps_pung >> 9U) & (ps_pung >> 18U) & 0x1FFU) != 0U) {
            p_fan += 2;
            p_has_yaku = true;
        }
        if (ps_chow == 0U) {
            p_fan += 2;
            p_has_yaku = true;
        }
        if (ps_cpung == 3) {
            p_fan += 2;
            p_has_yaku = true;
        }
        if (mi.n_kan == 3U) {
            p_fan += 2;
            p_has_yaku = true;
        }

        const int key = p_fan * 200 + ps_fu;
        if (pat == 0 || key > best_key) {
            best_key = key;
            best_p_fan = p_fan;
            best_p_has_yaku = p_has_yaku;
            best_p_ryan = p_ryan;
            fu_best = ps_fu;
        }
    }
    const int rem10 = fu_best % 10;
    if (rem10 != 0) {
        fu_best += 10 - rem10;
    }

    if (!best_p_ryan && mi.mc == 0U) {
        const u32 p_m = (~wm & (wm >> 1U) & ~(wm >> 2U)) & 0x01249249U;
        const u32 p_p = (~wp & (wp >> 1U) & ~(wp >> 2U)) & 0x01249249U;
        const u32 p_s = (~ws & (ws >> 1U) & ~(ws >> 2U)) & 0x01249249U;
        const int hand_pairs = __popc(p_m | (p_p << 1U) | (p_s << 2U)) + __popc(h_eq2);
        if (hand_pairs == 7) {
            best_p_fan = 2;
            best_p_has_yaku = true;
            fu_best = 25;
        }
    }

    // All 13 yakuman checks (enable_single_double_yakuman=false -> double_ym == 1, is_ron=false).
    if (three_dragons == 3 || four_pungs || !has_suited || is_all_green || !has_tanyao ||
        any_nine_gates || four_winds >= 3 || mi.n_kan == 4U) {
        int ym = 0;
        if (three_dragons == 3) {
            ++ym;
        }
        if (four_pungs) {
            const int wtc = mortal_swar_cnt(wm, wp, ws, wz, wf);
            if (wtc >= 3) {
                ++ym;
            }
            if (wtc == 2) {
                ++ym;
            }
        }
        if (!has_suited) {
            ++ym;
        }
        if (is_all_green) {
            ++ym;
        }
        if (!has_tanyao && !has_honor) {
            ++ym;
        }
        if (any_nine_gates) {
            ++ym;
        }
        if (!has_tanyao) {
            const bool all_o = ((wm & 7U) != 0U) && (((wm >> 24U) & 7U) != 0U) &&
                ((wp & 7U) != 0U) && (((wp >> 24U) & 7U) != 0U) && ((ws & 7U) != 0U) &&
                (((ws >> 24U) & 7U) != 0U) &&
                (((wz | (wz >> 1U) | (wz >> 2U)) & 0x00049249U) == 0x00049249U);
            if (all_o) {
                ++ym;
            }
        }
        if (four_winds == 4) {
            ++ym;
        }
        if (four_winds == 3 && ((flat_h_ge2 & 0x0FU) == 0x0FU)) {
            ++ym;
        }
        if (mi.n_kan == 4U) {
            ++ym;
        }
        if (ym > 0) {
            return {true, ym, 0};
        }
    }

    int h_fan = 0;
    bool h_has_yaku = false;
    if (!has_honor && !has_outside_in_flatten) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (is_flush && has_honor) {
        h_fan += is_hand_concealed ? 3 : 2;
        h_has_yaku = true;
    }
    if (is_flush && !has_honor) {
        h_fan += is_hand_concealed ? 6 : 5;
        h_has_yaku = true;
    }
    if (!has_tanyao) {
        h_fan += 2;
        h_has_yaku = true;
    }
    if ((flat_h_ge3 & 0x10U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if ((flat_h_ge3 & 0x20U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if ((flat_h_ge3 & 0x40U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (((flat_h_ge2 & 0x70U) == 0x70U) && (three_dragons >= 2)) {
        h_fan += 2;
        h_has_yaku = true;
    }
    if (is_hand_concealed) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (assume_r) {
        h_fan += is_hand_concealed ? 1 : 0;
        h_has_yaku = true;
    }
    if (((flat_h_ge3 >> static_cast<u32>(prev_w)) & 1U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (((flat_h_ge3 >> static_cast<u32>(seat_w)) & 1U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }

    const bool has_yaku = best_p_has_yaku || h_has_yaku;
    const int fan_dora =
        base_hand_dora + static_cast<int>(sm.dora34[wf]) + static_cast<int>(mi.meld_dora_fan);
    const int red_fan = base_red_fan + ((win_t37 >= 34) ? 1 : 0);
    return {has_yaku, best_p_fan + h_fan + fan_dora + red_fan, fu_best};
}

// Hopper-isolated fast leaf scorer: O(1) uradora delta from warp-precomputed base + __constant__
// kTsumoPtsLut (zero ceil100 divisions, zero 34-face scalar loops, 100% bit-exact FP32!).
__device__ __forceinline__ bool compute_leaf_scores_lane_hopper(
    const MortalExtractedState& e,
    const Tables& tables,
    const SpWorkerSmemHopper& sm,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    int win_t37,
    int base_hand_dora,
    int base_red_fan,
    int base_tot_w,
    int base_n1,
    int base_n2,
    int base_n3,
    int base_n4,
    float* out_sc4
) noexcept {
    const int wf = to_tile_type(win_t37);
    const int c_old = mortal_swar_cnt(hm, hp, hs, hz, wf);
    u32 wm = hm;
    u32 wp = hp;
    u32 ws = hs;
    u32 wz = hz;
    mortal_swar_add_t37(wm, wp, ws, wz, win_t37);

    const bool assume_r = (sm.assume_riichi != 0U);
    const bool is_oya = (sm.is_oya != 0U);
    const YakuValue yv = sp_leaf_yaku_tsumo_hopper(
        tables,
        sm,
        wm,
        wp,
        ws,
        wz,
        win_t37,
        wf,
        static_cast<int>(e.bakaze) - 27,
        static_cast<int>(e.jikaze) - 27,
        assume_r,
        base_hand_dora,
        base_red_fan
    );
    if (!yv.has_yaku) {
        return false;
    }
    if (yv.fu == 0) {
        const float ypts =
            static_cast<float>((is_oya ? 48000 : 32000) * ((yv.fan > 0) ? yv.fan : 1));
        out_sc4[0] = ypts;
        out_sc4[1] = ypts;
        out_sc4[2] = ypts;
        out_sc4[3] = ypts;
        return true;
    }
    const int fu = yv.fu;
    const int han = yv.fan;
    const int fu_idx = (fu == 25) ? 15 : ((fu >= 20 && fu <= 160) ? (((fu - 20) * 205) >> 11) : -1);

    if (assume_r && e.n_dora_ind == 1U) {
        const int dec_wf = (sm.cur_wall[wf] > 0U) ? 1 : 0;
        const int tot_w = base_tot_w - dec_wf;
        int n1 = base_n1;
        int n2 = base_n2;
        int n3 = base_n3;
        int n4 = base_n4;
        const int wc_pf = static_cast<int>(sm.cur_wall[mortal_dora_prev(wf)]);
        if (c_old == 1) {
            n1 -= wc_pf;
        } else if (c_old == 2) {
            n2 -= wc_pf;
        } else if (c_old == 3) {
            n3 -= wc_pf;
        } else if (c_old == 4) {
            n4 -= wc_pf;
        }
        const int c_new = c_old + 1;
        if (c_new == 1) {
            n1 += wc_pf;
        } else if (c_new == 2) {
            n2 += wc_pf;
        } else if (c_new == 3) {
            n3 += wc_pf;
        } else if (c_new == 4) {
            n4 += wc_pf;
        }
        if (dec_wf != 0) {
            const int c_nxt = mortal_swar_cnt(hm, hp, hs, hz, mortal_dora_next(wf));
            if (c_nxt == 1) {
                --n1;
            } else if (c_nxt == 2) {
                --n2;
            } else if (c_nxt == 3) {
                --n3;
            } else if (c_nxt == 4) {
                --n4;
            }
        }
        const int sum_ind = n1 + n2 + n3 + n4;
        const int n0 = (tot_w > sum_ind) ? (tot_w - sum_ind) : 0;
        const float inv_w = (tot_w > 0) ? (1.0F / static_cast<float>(tot_w)) : 0.0F;
        const float p0 = static_cast<float>(n0) * inv_w;
        const float p1 = static_cast<float>(n1) * inv_w;
        const float p2 = static_cast<float>(n2) * inv_w;
        const float p3 = static_cast<float>(n3) * inv_w;
        const float p4 = static_cast<float>(n4) * inv_w;
#pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            float ev = 0.0F;
            if (n0 > 0) {
                ev += p0 * mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i);
            }
            if (n1 > 0) {
                ev += p1 * mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i + 1);
            }
            if (n2 > 0) {
                ev += p2 * mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i + 2);
            }
            if (n3 > 0) {
                ev += p3 * mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i + 3);
            }
            if (n4 > 0) {
                ev += p4 * mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i + 4);
            }
            out_sc4[i] = ev;
        }
    } else if (assume_r && e.n_dora_ind > 1U) {
        const int row = (e.n_dora_ind <= 5U) ? (static_cast<int>(e.n_dora_ind) - 1) : 4;
#pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            float ev = 0.0F;
            for (int j = 0; j < 13; ++j) {
                const float p = kUradoraProb[row][j];
                if (p > 0.0F) {
                    ev += p * mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i + j);
                }
            }
            out_sc4[i] = ev;
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            out_sc4[i] = mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i);
        }
    }
    return true;
}

__device__ __forceinline__ void rebuild_wall_from_drawn_warp_hopper(
    SpWorkerSmemHopper& sm,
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
            if (t == 0xFFU) {
                break;
            }
            const int f = to_tile_type(static_cast<int>(t));
            if (sm.cur_wall[f] > 0U) {
                --sm.cur_wall[f];
            }
            if (t >= 34U) {
                aka_out &= static_cast<u8>(~(1U << static_cast<u32>(t - 34U)));
            }
        }
        sm.cur_aka_wall = aka_out;
    }
    __syncwarp();
}

__device__ __forceinline__ u32 mortal_swar_honor_sum_hopper(u32 hz) noexcept {
    const u32 z0 = hz & 0x001FFFFFU;
    const u32 z1 = (z0 & 0x001C71C7U) + ((z0 >> 3U) & 0x000071C7U);
    const u32 z2 = (z1 + (z1 >> 6U)) & 0x0003F03FU;
    return (z2 + (z2 >> 12U)) & 0x3FU;
}

__device__ __forceinline__ bool mortal_sh_d0_is_zero(u32 w, u32 k) noexcept {
    return (w & ((1U << (2U * k)) - 1U)) == 0U;
}

__device__ __forceinline__ bool mortal_sh_d1_is_zero(u32 w, u32 k) noexcept {
    return (w & (((1U << (2U * (k + 1U))) - 1U) << 8U)) == 0U;
}

__device__ __forceinline__ bool mortal_sh_d0_is_one(u32 w, u32 k) noexcept {
    const u32 x = w & ((1U << (2U * k)) - 1U);
    return ((x & 0xAAU) == 0U) && (x != 0U) && ((x & (x - 1U)) == 0U);
}

__device__ __forceinline__ bool mortal_sh_d1_is_one(u32 w, u32 k) noexcept {
    const u32 x = (w >> 8U) & ((1U << (2U * (k + 1U))) - 1U);
    return ((x & 0x2AAU) == 0U) && (x != 0U) && ((x & (x - 1U)) == 0U);
}

__device__ __forceinline__ void populate_draw_frame_hopper(
    const MortalExtractedState& e,
    const Tables& tables,
    SpWorkerSmemHopper& sm,
    SpFrame& fr,
    int lane
) noexcept {
    rebuild_wall_from_drawn_warp_hopper(sm, fr.drawn_key, lane);
    const int len_div3 = static_cast<int>(e.len_div3);
    const int w0 = static_cast<int>(sm.cur_wall[lane]);
    const int w1 = (lane < 2) ? static_cast<int>(sm.cur_wall[32 + lane]) : 0;
    bool imp0 = false;
    bool imp1 = false;

    const u32 sc0 = fr.hm >> 27U;
    const u32 sc1 = fr.hp >> 27U;
    const u32 sc2 = fr.hs >> 27U;
    const u32 sc3 = mortal_swar_honor_sum_hopper(fr.hz);

    // Exact mod-3 sh==0 tenpai fast path (bit-exact with CPU ext_mortal_tpu.hpp): skips Phase 1/2
    // excl-suit DP merges and restricts shanten table loads to mod-3 winning suits & active tiles.
    if (fr.sh == 0U && len_div3 >= 0 && len_div3 <= 4 &&
        (sc0 + sc1 + sc2 + sc3 == static_cast<u32>(3 * len_div3 + 1))) {
        int my_code = 0;
        u32 my_w = 0U;
        if (lane < 4) {
            if (lane == 0) {
                my_code = mortal_suit_code9(fr.hm);
            } else if (lane == 1) {
                my_code = mortal_suit_code9(fr.hp);
            } else if (lane == 2) {
                my_code = mortal_suit_code9(fr.hs);
            } else {
                my_code = mortal_honor_code7(fr.hz);
            }
            // Required by sp_leaf_yaku_tsumo_hopper (reads sm.sh_base.code[0..2]).
            sm.sh_base.code[lane] = my_code;
            my_w = mahcu::swar::table_ldg(tables.shanten + my_code);
        }
        const u32 sw0 = __shfl_sync(kFullMask, my_w, 0);
        const u32 sw1 = __shfl_sync(kFullMask, my_w, 1);
        const u32 sw2 = __shfl_sync(kFullMask, my_w, 2);
        const u32 sw3 = __shfl_sync(kFullMask, my_w, 3);
        const int s0 = (lane < 9) ? 0 : ((lane < 18) ? 1 : ((lane < 27) ? 2 : 3));
        const int code_s0 = __shfl_sync(kFullMask, my_code, s0);
        const int code_3 = __shfl_sync(kFullMask, my_code, 3);

        const u32 k0 = sc0 / 3U;
        const u32 k1 = sc1 / 3U;
        const u32 k2 = sc2 / 3U;
        const u32 k3 = sc3 / 3U;
        const u32 m0 = sc0 - 3U * k0;
        const u32 m1 = sc1 - 3U * k1;
        const u32 m2 = sc2 - 3U * k2;
        const u32 m3 = sc3 - 3U * k3;
        const u32 mask1 = ((m0 == 1U) ? 1U : 0U) | ((m1 == 1U) ? 2U : 0U) | ((m2 == 1U) ? 4U : 0U) |
            ((m3 == 1U) ? 8U : 0U);
        const u32 mask2 = ((m0 == 2U) ? 1U : 0U) | ((m1 == 2U) ? 2U : 0U) | ((m2 == 2U) ? 4U : 0U) |
            ((m3 == 2U) ? 8U : 0U);
        const int n1 = __popc(mask1);
        const int n2 = __popc(mask2);
        const u32 d0_zero_mask = (mortal_sh_d0_is_zero(sw0, k0) ? 1U : 0U) |
            (mortal_sh_d0_is_zero(sw1, k1) ? 2U : 0U) | (mortal_sh_d0_is_zero(sw2, k2) ? 4U : 0U) |
            (mortal_sh_d0_is_zero(sw3, k3) ? 8U : 0U);

        u32 std_win_suit_mask = 0U;
        const bool is_case_a = (n1 == 1 && n2 == 0);
        if (is_case_a) {
            if ((d0_zero_mask | mask1) == 0xFU) {
                std_win_suit_mask = mask1;
            }
        } else if (n1 == 0 && n2 == 2 && (d0_zero_mask | mask2) == 0xFU) {
            const int sA = __ffs(static_cast<int>(mask2)) - 1;
            const int sB = __ffs(static_cast<int>(mask2 & (mask2 - 1U))) - 1;
            const u32 wA = (sA == 0) ? sw0 : ((sA == 1) ? sw1 : ((sA == 2) ? sw2 : sw3));
            const u32 wB = (sB == 0) ? sw0 : ((sB == 1) ? sw1 : ((sB == 2) ? sw2 : sw3));
            const u32 kA = (sA == 0) ? k0 : ((sA == 1) ? k1 : ((sA == 2) ? k2 : k3));
            const u32 kB = (sB == 0) ? k0 : ((sB == 1) ? k1 : ((sB == 2) ? k2 : k3));
            if (mortal_sh_d1_is_zero(wB, kB)) {
                std_win_suit_mask |= (1U << static_cast<u32>(sA));
            }
            if (mortal_sh_d1_is_zero(wA, kA)) {
                std_win_suit_mask |= (1U << static_cast<u32>(sB));
            }
        }

        const int c0 = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, lane);
        const int c1 = (lane < 2) ? mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, 32 + lane) : 0;

        bool chiitoi_tenpai = false;
        bool koku13 = false;
        bool koku12 = false;
        if (len_div3 == 4) {
            const bool is_o0 = mortal_is_orphan_face(lane);
            int pairs = __popc(__ballot_sync(kFullMask, c0 >= 2));
            int kinds = __popc(__ballot_sync(kFullMask, c0 > 0));
            int opairs = __popc(__ballot_sync(kFullMask, is_o0 && c0 >= 2));
            int okinds = __popc(__ballot_sync(kFullMask, is_o0 && c0 > 0));
            const int c32 = static_cast<int>((fr.hz >> 15U) & 7U);
            const int c33 = static_cast<int>((fr.hz >> 18U) & 7U);
            pairs += ((c32 >= 2) ? 1 : 0) + ((c33 >= 2) ? 1 : 0);
            kinds += ((c32 > 0) ? 1 : 0) + ((c33 > 0) ? 1 : 0);
            opairs += ((c32 >= 2) ? 1 : 0) + ((c33 >= 2) ? 1 : 0);
            okinds += ((c32 > 0) ? 1 : 0) + ((c33 > 0) ? 1 : 0);
            chiitoi_tenpai = (pairs == 6 && kinds >= 7);
            koku13 = (okinds == 13);
            koku12 = (okinds == 12 && opairs > 0);
        }

        if (w0 > 0 && c0 < 4) {
            const bool is_o0 = mortal_is_orphan_face(lane);
            if ((chiitoi_tenpai && c0 == 1) || (is_o0 && (koku13 || (koku12 && c0 == 0)))) {
                imp0 = true;
            } else if (((std_win_suit_mask >> static_cast<u32>(s0)) & 1U) != 0U) {
                bool cand_ok = false;
                if (s0 < 3) {
                    const u32 hw = (s0 == 0) ? fr.hm : ((s0 == 1) ? fr.hp : fr.hs);
                    const int r0 = lane - s0 * 9;
                    const u32 nz = (hw | (hw >> 1U) | (hw >> 2U)) & 0x01249249U;
                    const u32 act = (nz | (nz << 3U) | (nz >> 3U)) & 0x01249249U;
                    cand_ok = (((act >> static_cast<u32>(r0 * 3)) & 1U) != 0U);
                } else {
                    cand_ok = (c0 == 1 || c0 == 2);
                }
                if (cand_ok) {
                    const u32 ks = (s0 == 0) ? k0 : ((s0 == 1) ? k1 : ((s0 == 2) ? k2 : k3));
                    const u32 win_mask = ((1U << (2U * (ks + 1U))) - 1U) << (is_case_a ? 8U : 0U);
                    const int new_code = code_s0 + mahcu::v71_detail::shanten_group_delta(lane);
                    const u32 new_w = mahcu::swar::table_ldg(tables.shanten + new_code);
                    imp0 = ((new_w & win_mask) == 0U);
                }
            }
        }
        if (lane < 2 && w1 > 0 && c1 < 4) {
            if ((chiitoi_tenpai && c1 == 1) || koku13 || (koku12 && c1 == 0)) {
                imp1 = true;
            } else if ((std_win_suit_mask & 8U) != 0U && (c1 == 1 || c1 == 2)) {
                const u32 win_mask = ((1U << (2U * (k3 + 1U))) - 1U) << (is_case_a ? 8U : 0U);
                const int new_code = code_3 + mahcu::v71_detail::shanten_group_delta(32 + lane);
                const u32 new_w = mahcu::swar::table_ldg(tables.shanten + new_code);
                imp1 = ((new_w & win_mask) == 0U);
            }
        }
        __syncwarp();
    } else {
        const int target_sh = static_cast<int>(fr.sh) - 1;
        mortal_shanten_base_init_warp_hopper(
            tables,
            fr.hm,
            fr.hp,
            fr.hs,
            fr.hz,
            len_div3,
            lane,
            sm.sh_base
        );
        if (w0 > 0) {
            const int c0 = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, lane);
            if (c0 < 4) {
                imp0 =
                    (mortal_shanten_inc_1tile_hopper(tables, sm.sh_base, lane, c0, 1, len_div3) ==
                     target_sh);
            }
        }
        if (lane < 2 && w1 > 0) {
            const int c1 = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, 32 + lane);
            if (c1 < 4) {
                imp1 =
                    (mortal_shanten_inc_1tile_hopper(
                         tables,
                         sm.sh_base,
                         32 + lane,
                         c1,
                         1,
                         len_div3
                     ) == target_sh);
            }
        }
    }
    const u32 mask_hi = __ballot_sync(kFullMask, imp1) & 3U;

    if (lane < kMaxSpTurns) {
        fr.tp[lane] = 0.0F;
        fr.wp[lane] = 0.0F;
        fr.ev[lane] = 0.0F;
    }

    // 32-lane warp-parallel item_t37/item_cnt compaction in exact ascending tile order!
    const int suit5 = (lane == 4) ? 0 : ((lane == 13) ? 1 : ((lane == 22) ? 2 : -1));
    const bool aka_here =
        (suit5 >= 0) && (((sm.cur_aka_wall >> static_cast<u32>(suit5)) & 1U) != 0U);
    const u32 emit0 = imp0 ? ((aka_here && w0 >= 2) ? 2U : 1U) : 0U;
    const u32 inc_n = warp_inclusive_scan_u32(emit0, lane);
    const u32 pos0 = inc_n - emit0;
    if (imp0) {
        if (aka_here) {
            if (w0 >= 2) {
                fr.item_t37[pos0] = static_cast<u8>(lane);
                fr.item_cnt[pos0] = static_cast<u8>(w0 - 1);
                fr.item_t37[pos0 + 1U] = static_cast<u8>(34 + suit5);
                fr.item_cnt[pos0 + 1U] = 1U;
            } else {
                fr.item_t37[pos0] = static_cast<u8>(34 + suit5);
                fr.item_cnt[pos0] = 1U;
            }
        } else {
            fr.item_t37[pos0] = static_cast<u8>(lane);
            fr.item_cnt[pos0] = static_cast<u8>(w0);
        }
    }
    const u32 base_hi = __shfl_sync(kFullMask, inc_n, 31);
    if (lane < 2 && imp1) {
        const u32 pos1 = base_hi + ((lane == 1 && (mask_hi & 1U) != 0U) ? 1U : 0U);
        fr.item_t37[pos1] = static_cast<u8>(32 + lane);
        fr.item_cnt[pos1] = static_cast<u8>(w1);
    }

    int sreq = (imp0 ? w0 : 0) + ((lane < 2 && imp1) ? w1 : 0);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sreq += __shfl_xor_sync(kFullMask, sreq, off);
    }
    if (lane == 0) {
        fr.n_items = static_cast<u8>(base_hi + static_cast<u32>(__popc(mask_hi)));
        fr.sum_req = static_cast<u8>(sreq);
        fr.idx = 0U;
    }
    __syncwarp();
}

template <bool kAllowSh0Fast = true>
__device__ __forceinline__ void populate_discard_frame_hopper(
    const MortalExtractedState& e,
    const Tables& tables,
    SpWorkerSmemHopper& sm,
    SpFrame& fr,
    int lane
) noexcept {
    const int len_div3 = static_cast<int>(e.len_div3);
    const int cur_sh = static_cast<int>(fr.sh);
    const int c0 = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, lane);
    const int c1 = (lane < 2) ? mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, 32 + lane) : 0;
    bool keep0 = false;
    bool keep1 = false;

    bool fast_done = false;
    // Exact mod-3 sh==0 discard fast path (bit-exact with CPU ext_mortal_tpu.hpp): skips Phase 1/2
    // excl-suit DP merges and tests only mod-3 tenpai-preserving suits (+ chiitoi/kokushi).
    if constexpr (kAllowSh0Fast) {
        const u32 sc0 = fr.hm >> 27U;
        const u32 sc1 = fr.hp >> 27U;
        const u32 sc2 = fr.hs >> 27U;
        const u32 sc3 = mortal_swar_honor_sum_hopper(fr.hz);
        if (cur_sh == 0 && len_div3 >= 0 && len_div3 <= 4 &&
            (sc0 + sc1 + sc2 + sc3 == static_cast<u32>(3 * len_div3 + 2))) {
            int my_code = 0;
            u32 my_w = 0U;
            if (lane < 4) {
                if (lane == 0) {
                    my_code = mortal_suit_code9(fr.hm);
                } else if (lane == 1) {
                    my_code = mortal_suit_code9(fr.hp);
                } else if (lane == 2) {
                    my_code = mortal_suit_code9(fr.hs);
                } else {
                    my_code = mortal_honor_code7(fr.hz);
                }
                my_w = mahcu::swar::table_ldg(tables.shanten + my_code);
            }
            const u32 sw0 = __shfl_sync(kFullMask, my_w, 0);
            const u32 sw1 = __shfl_sync(kFullMask, my_w, 1);
            const u32 sw2 = __shfl_sync(kFullMask, my_w, 2);
            const u32 sw3 = __shfl_sync(kFullMask, my_w, 3);
            const int s0 = (lane < 9) ? 0 : ((lane < 18) ? 1 : ((lane < 27) ? 2 : 3));
            const int code_s0 = __shfl_sync(kFullMask, my_code, s0);
            const int code_3 = __shfl_sync(kFullMask, my_code, 3);

            const u32 k0 = sc0 / 3U;
            const u32 k1 = sc1 / 3U;
            const u32 k2 = sc2 / 3U;
            const u32 k3 = sc3 / 3U;
            const u32 m0 = sc0 - 3U * k0;
            const u32 m1 = sc1 - 3U * k1;
            const u32 m2 = sc2 - 3U * k2;
            const u32 m3 = sc3 - 3U * k3;
            const u32 mask1 = ((m0 == 1U) ? 1U : 0U) | ((m1 == 1U) ? 2U : 0U) |
                ((m2 == 1U) ? 4U : 0U) | ((m3 == 1U) ? 8U : 0U);
            const u32 mask2 = ((m0 == 2U) ? 1U : 0U) | ((m1 == 2U) ? 2U : 0U) |
                ((m2 == 2U) ? 4U : 0U) | ((m3 == 2U) ? 8U : 0U);
            const int n1 = __popc(mask1);
            const int n2 = __popc(mask2);
            const u32 d0_zero_mask = (mortal_sh_d0_is_zero(sw0, k0) ? 1U : 0U) |
                (mortal_sh_d0_is_zero(sw1, k1) ? 2U : 0U) |
                (mortal_sh_d0_is_zero(sw2, k2) ? 4U : 0U) |
                (mortal_sh_d0_is_zero(sw3, k3) ? 8U : 0U);

            u32 std_mode_packed = 0U;
            if (n1 == 2 && n2 == 0) {
                if ((d0_zero_mask | mask1) == 0xFU) {
                    const int sA = __ffs(static_cast<int>(mask1)) - 1;
                    const int sB = __ffs(static_cast<int>(mask1 & (mask1 - 1U))) - 1;
                    const u32 wA = (sA == 0) ? sw0 : ((sA == 1) ? sw1 : ((sA == 2) ? sw2 : sw3));
                    const u32 wB = (sB == 0) ? sw0 : ((sB == 1) ? sw1 : ((sB == 2) ? sw2 : sw3));
                    const u32 kA = (sA == 0) ? k0 : ((sA == 1) ? k1 : ((sA == 2) ? k2 : k3));
                    const u32 kB = (sB == 0) ? k0 : ((sB == 1) ? k1 : ((sB == 2) ? k2 : k3));
                    if (mortal_sh_d1_is_one(wB, kB)) {
                        std_mode_packed |= (1U << static_cast<u32>(sA * 4));
                    }
                    if (mortal_sh_d1_is_one(wA, kA)) {
                        std_mode_packed |= (1U << static_cast<u32>(sB * 4));
                    }
                }
            } else if (n1 == 1 && n2 == 2) {
                if ((d0_zero_mask | mask1 | mask2) == 0xFU) {
                    const int s1 = __ffs(static_cast<int>(mask1)) - 1;
                    const int sA = __ffs(static_cast<int>(mask2)) - 1;
                    const int sB = __ffs(static_cast<int>(mask2 & (mask2 - 1U))) - 1;
                    const u32 wA = (sA == 0) ? sw0 : ((sA == 1) ? sw1 : ((sA == 2) ? sw2 : sw3));
                    const u32 wB = (sB == 0) ? sw0 : ((sB == 1) ? sw1 : ((sB == 2) ? sw2 : sw3));
                    const u32 kA = (sA == 0) ? k0 : ((sA == 1) ? k1 : ((sA == 2) ? k2 : k3));
                    const u32 kB = (sB == 0) ? k0 : ((sB == 1) ? k1 : ((sB == 2) ? k2 : k3));
                    if ((mortal_sh_d1_is_zero(wA, kA) && mortal_sh_d0_is_one(wB, kB + 1U)) ||
                        (mortal_sh_d1_is_zero(wB, kB) && mortal_sh_d0_is_one(wA, kA + 1U))) {
                        std_mode_packed |= (1U << static_cast<u32>(s1 * 4));
                    }
                }
            } else if (n1 == 0 && n2 == 1) {
                const int s2 = __ffs(static_cast<int>(mask2)) - 1;
                const u32 bad_g_mask = (~d0_zero_mask) & (~mask2) & 0xFU;
                const int n_bad_g = __popc(bad_g_mask);
                if (n_bad_g == 0) {
                    std_mode_packed |= (2U << static_cast<u32>(s2 * 4));
                }
                const u32 k_s2 = (s2 == 0) ? k0 : ((s2 == 1) ? k1 : ((s2 == 2) ? k2 : k3));
                if (n_bad_g <= 1 && k_s2 < 4U) {
                    const u32 w_s2 = (s2 == 0) ? sw0 : ((s2 == 1) ? sw1 : ((s2 == 2) ? sw2 : sw3));
                    const bool s2_d1_0 = mortal_sh_d1_is_zero(w_s2, k_s2);
                    const bool s2_d0_1 = mortal_sh_d0_is_one(w_s2, k_s2 + 1U);
                    const u32 g_mode =
                        (s2_d1_0 && s2_d0_1) ? 5U : (s2_d1_0 ? 3U : (s2_d0_1 ? 4U : 0U));
                    if (g_mode != 0U) {
                        const u32 k_gt0 = ((k0 > 0U) ? 1U : 0U) | ((k1 > 0U) ? 2U : 0U) |
                            ((k2 > 0U) ? 4U : 0U) | ((k3 > 0U) ? 8U : 0U);
                        const u32 elig = ((n_bad_g == 0) ? ((~mask2) & 0xFU) : bad_g_mask) & k_gt0;
                        if ((elig & 1U) != 0U) {
                            std_mode_packed |= g_mode;
                        }
                        if ((elig & 2U) != 0U) {
                            std_mode_packed |= (g_mode << 4U);
                        }
                        if ((elig & 4U) != 0U) {
                            std_mode_packed |= (g_mode << 8U);
                        }
                        if ((elig & 8U) != 0U) {
                            std_mode_packed |= (g_mode << 12U);
                        }
                    }
                }
            }

            int base_pairs = 0;
            int base_kinds = 0;
            int base_opairs = 0;
            int base_okinds = 0;
            bool need_chiitoi = false;
            bool need_koku = false;
            bool koku_non_o_ok = false;
            if (len_div3 == 4) {
                const bool is_o0 = mortal_is_orphan_face(lane);
                base_pairs = __popc(__ballot_sync(kFullMask, c0 >= 2));
                base_kinds = __popc(__ballot_sync(kFullMask, c0 > 0));
                base_opairs = __popc(__ballot_sync(kFullMask, is_o0 && c0 >= 2));
                base_okinds = __popc(__ballot_sync(kFullMask, is_o0 && c0 > 0));
                const int c32 = static_cast<int>((fr.hz >> 15U) & 7U);
                const int c33 = static_cast<int>((fr.hz >> 18U) & 7U);
                base_pairs += ((c32 >= 2) ? 1 : 0) + ((c33 >= 2) ? 1 : 0);
                base_kinds += ((c32 > 0) ? 1 : 0) + ((c33 > 0) ? 1 : 0);
                base_opairs += ((c32 >= 2) ? 1 : 0) + ((c33 >= 2) ? 1 : 0);
                base_okinds += ((c32 > 0) ? 1 : 0) + ((c33 > 0) ? 1 : 0);
                need_chiitoi = (base_pairs >= 6 && base_kinds >= 7);
                need_koku = (base_okinds >= 12);
                koku_non_o_ok =
                    need_koku && (base_okinds == 13 || (base_okinds == 12 && base_opairs > 0));
            }

            auto check_disc0 = [&](int f, int s, int c, int code_s, u32 ks) noexcept -> bool {
                if (need_chiitoi) {
                    const int new_p = base_pairs - ((c == 2) ? 1 : 0);
                    const int new_k = base_kinds - ((c == 1) ? 1 : 0);
                    if (new_p == 6 && new_k >= 7) {
                        return true;
                    }
                }
                if (need_koku) {
                    if (mortal_is_orphan_face(f)) {
                        const int new_ok = base_okinds - ((c == 1) ? 1 : 0);
                        const int new_op = base_opairs - ((c == 2) ? 1 : 0);
                        if (new_ok + ((new_op > 0) ? 1 : 0) == 13) {
                            return true;
                        }
                    } else if (koku_non_o_ok) {
                        return true;
                    }
                }
                const u32 smode = (std_mode_packed >> static_cast<u32>(s * 4)) & 0xFU;
                if (smode == 0U) {
                    return false;
                }
                const int new_code = code_s - mahcu::v71_detail::shanten_group_delta(f);
                const u32 new_w = mahcu::swar::table_ldg(tables.shanten + new_code);
                if (smode == 1U) {
                    return mortal_sh_d0_is_zero(new_w, ks);
                }
                if (smode == 2U) {
                    return mortal_sh_d1_is_one(new_w, ks);
                }
                if (smode == 3U) {
                    return mortal_sh_d0_is_one(new_w, ks);
                }
                if (smode == 4U) {
                    return mortal_sh_d1_is_zero(new_w, ks - 1U);
                }
                return mortal_sh_d0_is_one(new_w, ks) || mortal_sh_d1_is_zero(new_w, ks - 1U);
            };

            if (c0 > 0) {
                const u32 ks0 = (s0 == 0) ? k0 : ((s0 == 1) ? k1 : ((s0 == 2) ? k2 : k3));
                keep0 = check_disc0(lane, s0, c0, code_s0, ks0);
            }
            if (lane < 2 && c1 > 0) {
                keep1 = check_disc0(32 + lane, 3, c1, code_3, k3);
            }
            fast_done = true;
        }
    }
    if (!fast_done) {
        mortal_shanten_base_init_warp_hopper(
            tables,
            fr.hm,
            fr.hp,
            fr.hs,
            fr.hz,
            len_div3,
            lane,
            sm.sh_base
        );
        if (c0 > 0) {
            keep0 =
                (mortal_shanten_inc_1tile_hopper(tables, sm.sh_base, lane, c0, -1, len_div3) ==
                 cur_sh);
        }
        if (lane < 2 && c1 > 0) {
            keep1 =
                (mortal_shanten_inc_1tile_hopper(tables, sm.sh_base, 32 + lane, c1, -1, len_div3) ==
                 cur_sh);
        }
    }
    const u32 mask_lo = __ballot_sync(kFullMask, keep0);
    const u32 mask_hi = __ballot_sync(kFullMask, keep1) & 3U;

    if (lane < kMaxSpTurns) {
        fr.tp[lane] = 0.0F;
        fr.wp[lane] = 0.0F;
        fr.ev[lane] = -1.0F;
        fr.best_t37[lane] = 0xFFU;
    }

    // 32-lane warp-parallel compaction in exact ascending tile order!
    const u32 lt_mask = (1U << static_cast<u32>(lane)) - 1U;
    if (keep0) {
        const int pos = __popc(mask_lo & lt_mask);
        const int suit5 = (lane == 4) ? 0 : ((lane == 13) ? 1 : ((lane == 22) ? 2 : -1));
        int t37 = lane;
        if (suit5 >= 0 && c0 == 1 && (((fr.hz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
            t37 = 34 + suit5;
        }
        fr.item_t37[pos] = static_cast<u8>(t37);
    }
    const int base_hi = __popc(mask_lo);
    if (lane < 2 && keep1) {
        const int pos = base_hi + ((lane == 1 && (mask_hi & 1U) != 0U) ? 1 : 0);
        fr.item_t37[pos] = static_cast<u8>(32 + lane);
    }
    if (lane == 0) {
        fr.n_items = static_cast<u8>(base_hi + __popc(mask_hi));
        fr.idx = 0U;
    }
    __syncwarp();
}

__device__ __forceinline__ void accum_draw_child_hopper(
    const SpSlotState& ss,
    const SpWorkerSmemHopper& sm,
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

struct SpPrepArgs {
    const MortalExtractedState* ext;
    Tables tables;
    SpSlotState* slots;
    SpTask* tasks_hi;
    u16* hi_slots;
    u32* d_cnt_hi_slots;
    SpTask* tasks_lo;
    u16* lo_slots;
    u32* d_cnt_lo_slots;
    u16* lo_sh2_slots;
    u32* d_cnt_lo_sh2_slots;
    u16* lo_sh1_slots;
    u32* d_cnt_lo_sh1_slots;
    float* obs_nchw;
    int active_count;
};

struct SpBuildWaveArgs {
    const SpSlotState* slots;
    const u16* wave_slots;
    u32* wave_task_idx;
    u32* d_wave_total;
    u32* d_work_cursor;
    int wave_begin;
    int wave_count;
    int is_hi_wave;
};

struct SpHopperBuildUnifiedArgs {
    const SpSlotState* slots;
    const u16* hi_slots;
    const u32* d_cnt_hi_slots;
    const u16* lo_sh2_slots;
    const u32* d_cnt_lo_sh2_slots;
    const u16* lo_sh1_slots;
    const u32* d_cnt_lo_sh1_slots;
    const u16* lo_sh0_slots;
    const u32* d_cnt_lo_sh0_slots;
    u32* wave_task_idx;
    u32* d_wave_total;
    u32* d_work_cursor;
    u32* d_hi_group_slots;
    u32 num_sub_tables;
};

struct SpWorkerArgs {
    const MortalExtractedState* ext;
    Tables tables;
    SpSlotState* slots;
    const SpTask* tasks_hi;
    const SpTask* tasks_lo;
    const u16* wave_slots;
    const u32* wave_task_idx;
    const u32* d_wave_total;
    u32* d_work_cursor;
    SpCacheVal* wave_res;
    SpCacheKey* cache_keys;
    SpCacheVal* cache_vals;
    u32 cache_mask;
    u32 launch_gen;
    int wave_begin;
    int is_hi_wave;
};

struct SpHopperUnifiedWorkerArgs {
    const MortalExtractedState* ext;
    Tables tables;
    SpSlotState* slots;
    const SpTask* tasks_hi;
    const SpTask* tasks_lo;
    const u16* hi_slots;
    const u32* wave_task_idx;
    const u32* d_wave_total;
    u32* d_work_cursor;
    SpCacheVal* wave_res;
    SpCacheKey* cache_keys;
    SpCacheVal* cache_vals;
    const u32* d_hi_group_slots;
    u32 launch_gen;
};

struct SpHopperHiReduceArgs {
    SpSlotState* slots;
    const u16* hi_slots;
    const u32* d_cnt_hi_slots;
    const SpCacheVal* wave_res;
};

struct SpHiReduceArgs {
    SpSlotState* slots;
    const u16* hi_slots;
    const SpCacheVal* wave_res;
    int wave_begin;
    int wave_count;
};

struct SpWriteObsArgs {
    const MortalExtractedState* ext;
    const SpSlotState* slots;
    float* obs_nchw;
    int active_count;
};

// Stage 1 (1 warp/lane): fallback, probability tables, root candidates, ukeire, & per-slot task
// emission (zero FP32 atomics, 1-suit incremental shanten)!
__global__ void __launch_bounds__(32, 8) mortal_sp_prep_kernel(SpPrepArgs a) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= a.active_count)
        return;
    const int lane = static_cast<int>(threadIdx.x);
    const MortalExtractedState& e = a.ext[slot];
    SpSlotState& ss = a.slots[slot];
    if (lane == 0) {
        ss.active_sp = 0U;
        ss.n_cands = 0U;
        ss.n_hi_tasks = 0U;
        ss.cand_task_off[0] = 0U;
    }
    if ((e.flags3 & (kMf3QuickBypass | kMf3NonDecision)) != 0U)
        return;

    float* obs =
        a.obs_nchw + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kInCh * kLen);
    auto fill_ch = [&](int ch, float v) {
        float* row = obs + static_cast<std::size_t>(ch) * kLen;
        row[lane] = v;
        if (lane < 2)
            row[32 + lane] = v;
    };

    const bool can_disc_orig = (e.flags & kMfCanDiscard) != 0U;
    int tsumos_left = 0;
    bool calc_haitei = false;
    if (can_disc_orig) {
        tsumos_left = static_cast<int>(e.tiles_left) / 4;
        calc_haitei = (static_cast<int>(e.tiles_left) % 4 == 0);
    } else {
        const int off = 4 - static_cast<int>(e.target_rel);
        const int rem =
            (static_cast<int>(e.tiles_left) > off) ? (static_cast<int>(e.tiles_left) - off) : 0;
        tsumos_left = rem / 4;
        calc_haitei = (rem % 4 == 0);
    }
    if (tsumos_left > kMaxSpTurns)
        tsumos_left = kMaxSpTurns;

    __shared__ i8 s_h37[37];
    __shared__ i8 s_dora34[34];

    if (e.tiles_left < 4U || e.real_time_shanten < 0 || tsumos_left < 1) {
        float fallback_ev = 0.0F;
        if (lane == 0 && ((e.flags & (kMfCanTsumo | kMfCanRon)) != 0U)) {
            const bool is_ron = ((e.flags & kMfCanRon) != 0U) && ((e.flags & kMfCanTsumo) == 0U);
            const bool is_oya = (e.oya_rel == 0U);
            if (!is_ron && ((e.flags3 & kMf3FirstTurnTenhou) != 0U)) {
                const MortalPoint mp = mortal_point_from_base(is_oya, 8000);
                fallback_ev = static_cast<float>(mp.tsumo_total);
            } else {
                const int wt = is_ron ? static_cast<int>(e.last_kawa_tile)
                                      : static_cast<int>(e.last_self_tsumo);
                u32 hm = e.hm, hp = e.hp, hs = e.hs, hz = e.hz;
                if (!is_ron && wt >= 0) {
                    mortal_swar_sub_t37(hm, hp, hs, hz, wt);
                }
                for (int f = 0; f < 34; ++f) {
                    s_h37[f] = static_cast<i8>(mortal_swar_cnt(hm, hp, hs, hz, f));
                    s_dora34[f] = static_cast<i8>(e.dora_factor[f]);
                }
                const int r0 = static_cast<int>((hz >> 21U) & 1U);
                const int r1 = static_cast<int>((hz >> 22U) & 1U);
                const int r2 = static_cast<int>((hz >> 23U) & 1U);
                s_h37[34] = static_cast<i8>(r0);
                s_h37[35] = static_cast<i8>(r1);
                s_h37[36] = static_cast<i8>(r2);
                s_h37[4] = static_cast<i8>(s_h37[4] - r0);
                s_h37[13] = static_cast<i8>(s_h37[13] - r1);
                s_h37[22] = static_cast<i8>(s_h37[22] - r2);
                const YakuValue yv = yaku_evaluate(
                    a.tables,
                    s_h37,
                    e.melds,
                    static_cast<int>((hz >> 24U) & 7U),
                    wt,
                    (e.flags2 & kMf2RiichiAcc) != 0U,
                    is_ron,
                    static_cast<int>(e.bakaze) - 27,
                    static_cast<int>(e.jikaze) - 27,
                    s_dora34,
                    true,
                    nullptr,
                    false
                );
                const bool is_yak = (yv.has_yaku && yv.fu == 0);
                int sit_fan = 0;
                if (!is_yak && yv.fu > 0) {
                    if ((e.flags2 & kMf2IsIppatsu) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U)
                        ++sit_fan;
                    if ((e.flags2 & kMf2CanWRiichi) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U)
                        ++sit_fan;
                    if (is_ron) {
                        if ((e.flags3 & kMf3RobbingKan) != 0U)
                            ++sit_fan;
                        else if ((e.flags2 & kMf2IsHaitei) != 0U)
                            ++sit_fan;
                    } else {
                        if ((e.flags2 & kMf2CanAfterKan) != 0U)
                            ++sit_fan;
                        else if ((e.flags2 & kMf2IsHaitei) != 0U)
                            ++sit_fan;
                    }
                }
                if (yv.has_yaku || sit_fan > 0) {
                    const int fan = yv.fan + sit_fan;
                    const MortalPoint mp = is_yak
                        ? mortal_point_from_base(is_oya, 8000 * ((fan > 0) ? fan : 1))
                        : mortal_point_calc(is_oya, yv.fu, (fan > 0) ? fan : 1);
                    fallback_ev = static_cast<float>(mp.tsumo_total);
                }
            }
        }
        fallback_ev = __shfl_sync(kFullMask, fallback_ev, 0);
        if (fallback_ev > 0.0F) {
            fill_ch(889, fminf(fallback_ev, 100000.0F) * 1.0e-5F);
            fill_ch(890, fminf(fallback_ev, 30000.0F) / 30000.0F);
        }
        return;
    }

    const bool rii_disc_rewrite = can_disc_orig && ((e.flags2 & kMf2RiichiAcc) != 0U);
    const bool sp_can_disc = can_disc_orig && !rii_disc_rewrite;
    const int cur_sh = static_cast<int>(e.real_time_shanten);
    const int len_div3 = static_cast<int>(e.len_div3);

    __shared__ u8 s_init_wall[34];
    __shared__ MortalShantenBase s_shbase;
    const int w0 = (e.tiles_seen[lane] < 4U) ? (4 - static_cast<int>(e.tiles_seen[lane])) : 0;
    s_init_wall[lane] = static_cast<u8>(w0);
    ss.init_wall[lane] = static_cast<u8>(w0);
    ss.dora34[lane] = static_cast<i8>(e.dora_factor[lane]);
    int w1 = 0;
    if (lane < 2) {
        const int f2 = 32 + lane;
        w1 = (e.tiles_seen[f2] < 4U) ? (4 - static_cast<int>(e.tiles_seen[f2])) : 0;
        s_init_wall[f2] = static_cast<u8>(w1);
        ss.init_wall[f2] = static_cast<u8>(w1);
        ss.dora34[f2] = static_cast<i8>(e.dora_factor[f2]);
    }
    int n_left = w0 + w1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        n_left += __shfl_xor_sync(kFullMask, n_left, off);
    }
    if (lane == 0) {
        u32 hm = e.hm, hp = e.hp, hs = e.hs, hz = e.hz;
        if (rii_disc_rewrite && e.last_self_tsumo >= 0) {
            mortal_swar_sub_t37(hm, hp, hs, hz, static_cast<int>(e.last_self_tsumo));
        }
        ss.cur_hm = hm;
        ss.cur_hp = hp;
        ss.cur_hs = hs;
        ss.cur_hz = hz;
        ss.init_aka_wall = static_cast<u8>((~e.akas_seen_mask) & 7U);
        ss.n_left = static_cast<u8>(n_left);
        ss.T = static_cast<u8>(tsumos_left);
        ss.calc_haitei = calc_haitei ? 1U : 0U;
        ss.is_oya = (e.oya_rel == 0U) ? 1U : 0U;
        const bool pref_r = (e.scores_rel[0] >= 1000);
        ss.assume_riichi = (((e.flags2 & kMf2IsMenzen) != 0U) && pref_r) ? 1U : 0U;
        ss.calc_w_riichi = (sp_can_disc && ((e.flags2 & kMf2CanWRiichi) != 0U)) ? 1U : 0U;
        ss.can_disc_orig = can_disc_orig ? 1U : 0U;
        ss.sp_can_disc = sp_can_disc ? 1U : 0U;
        ss.cur_sh = static_cast<u8>(cur_sh);
    }
    __syncwarp();
    if (n_left <= 0)
        return;

    const int T = tsumos_left;
    if (lane < T) {
        const float denom = static_cast<float>(n_left - lane);
        for (int c = 1; c <= 4; ++c) {
            ss.tsumo_p[c - 1][lane] = (denom > 0.0F) ? (static_cast<float>(c) / denom) : 0.0F;
        }
    }
    for (int k = lane; k <= n_left && k < 124; k += 32) {
        float acc = 1.0F;
        ss.not_tsumo_p[k][0] = 1.0F;
        for (int j = 0; j + 1 < T; ++j) {
            const int num = n_left - k - j;
            const int den = n_left - j;
            if (num > 0 && den > 0) {
                acc *= static_cast<float>(num) / static_cast<float>(den);
                ss.not_tsumo_p[k][j + 1] = acc;
            } else {
                acc = 0.0F;
                ss.not_tsumo_p[k][j + 1] = 0.0F;
            }
        }
    }
    __syncwarp();

    auto compute_req =
        [&](u32 hm, u32 hp, u32 hs, u32 hz, int sh_base, u64& mask_out, int& cnt_out) {
            mortal_shanten_base_init_warp(a.tables, hm, hp, hs, hz, len_div3, lane, s_shbase);
            bool ok0 = false;
            int c0 = 0;
            if (s_init_wall[lane] > 0U) {
                const int hc0 = mortal_swar_cnt(hm, hp, hs, hz, lane);
                if (hc0 < 4 &&
                    mortal_shanten_inc_1tile(a.tables, s_shbase, lane, hc0, 1, len_div3) <
                        sh_base) {
                    ok0 = true;
                    c0 = static_cast<int>(s_init_wall[lane]);
                }
            }
            const u32 mlo = __ballot_sync(kFullMask, ok0);
            bool ok1 = false;
            int c1 = 0;
            if (lane < 2 && s_init_wall[32 + lane] > 0U) {
                const int hc1 = mortal_swar_cnt(hm, hp, hs, hz, 32 + lane);
                if (hc1 < 4 &&
                    mortal_shanten_inc_1tile(a.tables, s_shbase, 32 + lane, hc1, 1, len_div3) <
                        sh_base) {
                    ok1 = true;
                    c1 = static_cast<int>(s_init_wall[32 + lane]);
                }
            }
            const u32 mhi = __ballot_sync(kFullMask, ok1) & 3U;
            int tot_c = c0 + c1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tot_c += __shfl_xor_sync(kFullMask, tot_c, off);
            }
            mask_out = static_cast<u64>(mlo) | (static_cast<u64>(mhi) << 32U);
            cnt_out = tot_c;
        };

    const u32 cur_hm = ss.cur_hm;
    const u32 cur_hp = ss.cur_hp;
    const u32 cur_hs = ss.cur_hs;
    const u32 cur_hz = ss.cur_hz;
    SpTask* const slot_tasks_hi = a.tasks_hi + static_cast<std::size_t>(slot) * kMaxHiTasksPerSlot;
    SpTask* const slot_tasks_lo = a.tasks_lo + static_cast<std::size_t>(slot) * kMaxCandsPerSlot;
    int local_hi_t = 0;

    auto emit_cand_tasks_lane0 = [&](int ci, u32 dm, u32 dp, u32 ds, u32 dz, u64 rmask, int rcnt) {
        if (cur_sh > 3)
            return;
        if (cur_sh < 3) {
            if (cur_sh == 2 && a.lo_sh2_slots != nullptr && T < 2) {
                return;
            }
            SpTask& tk = slot_tasks_lo[ci];
            tk.slot = static_cast<u16>(slot);
            tk.cand_idx = static_cast<u8>(ci);
            tk.sh = static_cast<u8>(cur_sh);
            tk.task_kind = 0U;
            tk.draw_cnt = 0U;
            tk.sum_req = static_cast<u8>(rcnt);
            tk.pad0 = 0U;
            tk.dm = dm;
            tk.dp = dp;
            tk.ds = ds;
            tk.dz = dz;
            tk.drawn_key = 0xFFFFFFFFU;
            return;
        }
        if (a.lo_sh2_slots != nullptr && T < 3) {
            return;
        }
        // Depth-1 split for cur_sh == 3 into per-slot ascending-f array (zero FP32 atomicAdd!).
        ss.cand_task_off[ci] = static_cast<u16>(local_hi_t);
        const u8 init_aka = ss.init_aka_wall;
        auto push_d2 = [&](int t37, int cnt) {
            if (local_hi_t >= kMaxHiTasksPerSlot) {
                return;
            }
            u32 nhm = dm, nhp = dp, nhs = ds, nhz = dz;
            mortal_swar_add_t37(nhm, nhp, nhs, nhz, t37);
            SpTask& tk = slot_tasks_hi[local_hi_t++];
            tk.slot = static_cast<u16>(slot);
            tk.cand_idx = static_cast<u8>(ci);
            tk.sh = 2U;
            tk.task_kind = 1U;
            tk.draw_cnt = static_cast<u8>(cnt);
            tk.sum_req = static_cast<u8>(rcnt);
            tk.pad0 = 0U;
            tk.dm = nhm;
            tk.dp = nhp;
            tk.ds = nhs;
            tk.dz = nhz;
            tk.drawn_key = insert_drawn_sorted(0xFFFFFFFFU, static_cast<u8>(t37));
        };
        for (int f = 0; f < 34; ++f) {
            if (((rmask >> static_cast<u32>(f)) & 1ULL) == 0ULL)
                continue;
            const int cnt = static_cast<int>(s_init_wall[f]);
            if (cnt <= 0)
                continue;
            const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
            if (suit5 >= 0 && ((init_aka >> static_cast<u32>(suit5)) & 1U) != 0U) {
                if (cnt >= 2) {
                    push_d2(f, cnt - 1);
                }
                push_d2(34 + suit5, 1);
            } else {
                push_d2(f, cnt);
            }
        }
        ss.cand_task_off[ci + 1] = static_cast<u16>(local_hi_t);
    };

    int nc = 0;
    if (sp_can_disc) {
        mortal_shanten_base_init_warp(
            a.tables,
            cur_hm,
            cur_hp,
            cur_hs,
            cur_hz,
            len_div3,
            lane,
            s_shbase
        );
        auto eval_cand_face = [&](int f, bool& ok_out, bool& sd_out) {
            ok_out = false;
            sd_out = false;
            const int cnt = mortal_swar_cnt(cur_hm, cur_hp, cur_hs, cur_hz, f);
            if (cnt <= 0) {
                return;
            }
            const int sh_a = mortal_shanten_inc_1tile(a.tables, s_shbase, f, cnt, -1, len_div3);
            const bool sdown = (sh_a > cur_sh);
            if (cur_sh <= 3 && sdown) {
                return;
            }
            ok_out = true;
            sd_out = sdown;
        };
        bool ok0 = false;
        bool sd0 = false;
        eval_cand_face(lane, ok0, sd0);
        const u32 ok_lo = __ballot_sync(kFullMask, ok0);
        const u32 sd_lo = __ballot_sync(kFullMask, sd0);
        bool ok1 = false;
        bool sd1 = false;
        if (lane < 2) {
            eval_cand_face(32 + lane, ok1, sd1);
        }
        const u32 ok_hi = __ballot_sync(kFullMask, ok1) & 3U;
        const u32 sd_hi = __ballot_sync(kFullMask, sd1) & 3U;
        if (lane == 0) {
            u64 ok_mask = static_cast<u64>(ok_lo) | (static_cast<u64>(ok_hi) << 32U);
            const u64 sd_mask = static_cast<u64>(sd_lo) | (static_cast<u64>(sd_hi) << 32U);
            while (ok_mask != 0ULL && nc < kMaxCandsPerSlot) {
                const int f = __ffsll(static_cast<long long>(ok_mask)) - 1;
                ok_mask &= (ok_mask - 1ULL);
                const int cnt = mortal_swar_cnt(cur_hm, cur_hp, cur_hs, cur_hz, f);
                const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
                int t37 = f;
                if (suit5 >= 0 && cnt == 1 &&
                    (((cur_hz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
                    t37 = 34 + suit5;
                }
                SpCandSummary& cs = ss.cands[nc];
                cs.t37 = static_cast<u8>(t37);
                cs.shanten_down = (((sd_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) ? 1U : 0U;
                cs.n_req_tiles = 0U;
                cs.req_face_mask = 0ULL;
                ++nc;
            }
            ss.n_cands = static_cast<u8>(nc);
        }
        nc = __shfl_sync(kFullMask, nc, 0);
        for (int ci = 0; ci < nc; ++ci) {
            if (lane < kMaxSpTurns) {
                ss.cands[ci].tp[lane] = 0.0F;
                ss.cands[ci].wp[lane] = 0.0F;
                ss.cands[ci].ev[lane] = 0.0F;
            }
            const int t37 = static_cast<int>(ss.cands[ci].t37);
            u32 dm = cur_hm, dp = cur_hp, ds = cur_hs, dz = cur_hz;
            mortal_swar_sub_t37(dm, dp, ds, dz, t37);
            const int sh_a = cur_sh + static_cast<int>(ss.cands[ci].shanten_down);
            u64 rmask = 0ULL;
            int rcnt = 0;
            compute_req(dm, dp, ds, dz, sh_a, rmask, rcnt);
            if (lane == 0) {
                ss.cands[ci].req_face_mask = rmask;
                ss.cands[ci].n_req_tiles = static_cast<u8>(rcnt);
                emit_cand_tasks_lane0(ci, dm, dp, ds, dz, rmask, rcnt);
            }
            __syncwarp();
        }
    } else {
        nc = 1;
        if (lane == 0) {
            SpCandSummary& cs = ss.cands[0];
            cs.t37 = rii_disc_rewrite ? static_cast<u8>(e.last_self_tsumo) : 37U;
            cs.shanten_down = 0U;
            cs.n_req_tiles = 0U;
            cs.req_face_mask = 0ULL;
            ss.n_cands = 1U;
        }
        if (lane < kMaxSpTurns) {
            ss.cands[0].tp[lane] = 0.0F;
            ss.cands[0].wp[lane] = 0.0F;
            ss.cands[0].ev[lane] = 0.0F;
        }
        __syncwarp();
        u64 rmask = 0ULL;
        int rcnt = 0;
        compute_req(cur_hm, cur_hp, cur_hs, cur_hz, cur_sh, rmask, rcnt);
        if (lane == 0) {
            ss.cands[0].req_face_mask = rmask;
            ss.cands[0].n_req_tiles = static_cast<u8>(rcnt);
            emit_cand_tasks_lane0(0, cur_hm, cur_hp, cur_hs, cur_hz, rmask, rcnt);
        }
        __syncwarp();
    }
    if (lane == 0 && nc > 0) {
        ss.active_sp = 1U;
        if (cur_sh < 3) {
            if (cur_sh == 2 && a.lo_sh2_slots != nullptr) {
                if (T >= 2) {
                    const u32 pos = atomicAdd(a.d_cnt_lo_sh2_slots, 1U);
                    a.lo_sh2_slots[pos] = static_cast<u16>(slot);
                }
            } else if (cur_sh == 1 && a.lo_sh1_slots != nullptr) {
                const u32 pos = atomicAdd(a.d_cnt_lo_sh1_slots, 1U);
                a.lo_sh1_slots[pos] = static_cast<u16>(slot);
            } else {
                const u32 pos = atomicAdd(a.d_cnt_lo_slots, 1U);
                a.lo_slots[pos] = static_cast<u16>(slot);
            }
        } else if (cur_sh == 3 && local_hi_t > 0) {
            if (a.lo_sh2_slots == nullptr || T >= 3) {
                ss.n_hi_tasks = static_cast<u16>(local_hi_t);
                const u32 pos = atomicAdd(a.d_cnt_hi_slots, 1U);
                a.hi_slots[pos] = static_cast<u16>(slot);
            }
        }
    }
}

// Stage 2A (1 warp): builds cand-major round-robin work list for a micro-wave of slots so cand 0
// warms the L2-resident 128K cache for cand 1..13 (eliminates multi-candidate thundering herd!).
__global__ void __launch_bounds__(32, 1) mortal_sp_build_wave_kernel(SpBuildWaveArgs a) {
    const int lane = static_cast<int>(threadIdx.x);
    u32 tot = 0U;
    for (int ci = 0; ci < kMaxCandsPerSlot; ++ci) {
        for (int w = 0; w < a.wave_count; ++w) {
            const int slot = static_cast<int>(a.wave_slots[a.wave_begin + w]);
            const SpSlotState& ss = a.slots[slot];
            if (ci >= static_cast<int>(ss.n_cands)) {
                continue;
            }
            if (a.is_hi_wave != 0) {
                const int beg = static_cast<int>(ss.cand_task_off[ci]);
                const int end = static_cast<int>(ss.cand_task_off[ci + 1]);
                const int cnt = end - beg;
                for (int k = lane; k < cnt; k += 32) {
                    a.wave_task_idx[tot + static_cast<u32>(k)] =
                        (static_cast<u32>(w) << 12U) | static_cast<u32>(beg + k);
                }
                tot += static_cast<u32>(cnt);
            } else {
                if (lane == 0) {
                    a.wave_task_idx[tot] = (static_cast<u32>(w) << 12U) | static_cast<u32>(ci);
                }
                ++tot;
            }
        }
    }
    if (lane == 0) {
        *a.d_wave_total = tot;
        *a.d_work_cursor = 0U;
    }
}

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

struct MortalSpWorkspace {
    SpCacheKey* d_cache_keys = nullptr;
    SpCacheVal* d_cache_vals = nullptr;
    SpSlotState* d_slots = nullptr;
    SpTask* d_tasks_hi = nullptr;
    SpTask* d_tasks_lo = nullptr;
    u16* d_hi_slots = nullptr;
    u16* d_lo_slots = nullptr;
    u16* d_lo_sh2_slots = nullptr;
    u16* d_lo_sh1_slots = nullptr;
    SpCacheVal* d_wave_res = nullptr;
    u32* d_wave_task_idx = nullptr;
    // [0]=n_hi, [1]=n_lo(sh==0 on Hopper), [2]=wave_total, [3]=work_cursor,
    // [4]=n_lo_sh2 (Hopper), [5]=n_lo_sh1 (Hopper), [6]=hi_group_slots (Hopper)
    u32* d_cnts = nullptr;
    u32* h_cnts = nullptr;  // pinned [2], non-Hopper only
    u32 host_launch_gen = 0U;
    std::size_t cache_slots = kL2SpCacheSlots;
    std::size_t num_sub_tables = 1U;
    u32 cache_mask = static_cast<u32>(kL2SpCacheSlots - 1ULL);
    unsigned int sm_count_u = 48U;
    unsigned int hi_workers = 48U * kHiWorkersPerSm;
    unsigned int lo_workers = 48U * kLoWorkersPerSm;
    unsigned int unified_workers = 48U * kHopperUnifiedWorkersPerSm;
    bool is_hopper = false;
    int max_b = 0;

    MortalSpWorkspace() = default;
    MortalSpWorkspace(const MortalSpWorkspace&) = delete;
    MortalSpWorkspace& operator=(const MortalSpWorkspace&) = delete;

    void allocate(int max_batch) {
        if (max_batch <= 0 || max_batch > 65535) {
            throw std::invalid_argument(
                "MortalSpWorkspace: max_batch must be in [1, 65535], got " +
                std::to_string(max_batch)
            );
        }
        max_b = max_batch;
        int dev = 0;
        int sm_count = 48;
        int cc_major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) !=
                cudaSuccess) {
                (void)cudaGetLastError();
                sm_count = 48;
            }
            if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) !=
                cudaSuccess) {
                (void)cudaGetLastError();
                cc_major = 0;
            }
        } else {
            (void)cudaGetLastError();
        }
        sm_count_u = static_cast<unsigned int>(sm_count > 0 ? sm_count : 48);
        is_hopper = (cc_major == 9);

        const std::size_t b = static_cast<std::size_t>(max_b);
        auto mal = [](auto*& p, std::size_t n, bool zero) {
            const std::size_t bytes = n * sizeof(*p);
            if (cudaMalloc(&p, bytes) != cudaSuccess) {
                throw std::runtime_error("MortalSpWorkspace: cudaMalloc failed");
            }
            if (zero && cudaMemset(p, 0, bytes) != cudaSuccess) {
                throw std::runtime_error("MortalSpWorkspace: cudaMemset failed");
            }
        };

        if (is_hopper) {
            // Guarantees num_sub_tables >= (# active cached tiers) for every max_batch in
            // [1, 65535], and full 96 sub-tables (1.38 GiB on 96 GB GH200) for B >= 377.
            const std::size_t hi_grp_sz = static_cast<std::size_t>(kHopperHiGroupSlots);
            const std::size_t want_subs =
                std::min<std::size_t>(b, (b + hi_grp_sz - 1U) / hi_grp_sz + 2U);
            num_sub_tables =
                std::min<std::size_t>(kHopperMaxSubTables, std::max<std::size_t>(1U, want_subs));
            cache_slots = num_sub_tables * kHopperSubCacheSlots;
            cache_mask = kHopperSubCacheMask;
            unsigned int hopper_wps = kHopperUnifiedWorkersPerSm;
            if (const char* env_wps = std::getenv("HYDRA3_MORTAL_HOPPER_WORKERS_PER_SM");
                env_wps != nullptr && env_wps[0] != '\0') {
                char* end = nullptr;
                const long parsed = std::strtol(env_wps, &end, 10);
                if (end != env_wps && *end == '\0' && parsed >= 1L && parsed <= 32L) {
                    hopper_wps = static_cast<unsigned int>(parsed);
                }
            }
            unified_workers = sm_count_u * hopper_wps;

            mal(d_cache_keys, cache_slots, true);
            mal(d_cache_vals, cache_slots, false);
            mal(d_slots, b, false);
            mal(d_tasks_hi, b * kMaxHiTasksPerSlot, false);
            mal(d_tasks_lo, b * kMaxCandsPerSlot, false);
            mal(d_hi_slots, b, false);
            mal(d_lo_slots, b, false);
            mal(d_lo_sh2_slots, b, false);
            mal(d_lo_sh1_slots, b, false);
            mal(d_wave_res, b * kMaxHiTasksPerSlot, false);
            mal(d_wave_task_idx, b * kMaxHiTasksPerSlot, false);
            mal(d_cnts, 7U, true);
            h_cnts = nullptr;
        } else {
            hi_workers = sm_count_u * kHiWorkersPerSm;
            lo_workers = sm_count_u * kLoWorkersPerSm;
            cache_slots = kL2SpCacheSlots;
            num_sub_tables = 1U;
            cache_mask = static_cast<u32>(cache_slots - 1ULL);

            const std::size_t max_wave_tasks = static_cast<std::size_t>(std::max(
                kHiMicroWaveSlots * kMaxHiTasksPerSlot,
                kLoMicroWaveSlots * kMaxCandsPerSlot
            ));
            mal(d_cache_keys, cache_slots, true);
            mal(d_cache_vals, cache_slots, false);
            mal(d_slots, b, false);
            mal(d_tasks_hi, b * kMaxHiTasksPerSlot, false);
            mal(d_tasks_lo, b * kMaxCandsPerSlot, false);
            mal(d_hi_slots, b, false);
            mal(d_lo_slots, b, false);
            mal(d_wave_res,
                static_cast<std::size_t>(kHiMicroWaveSlots) * kMaxHiTasksPerSlot,
                false);
            mal(d_wave_task_idx, max_wave_tasks, false);
            mal(d_cnts, 4U, true);
            if (cudaMallocHost(&h_cnts, 2U * sizeof(u32)) != cudaSuccess) {
                throw std::runtime_error("MortalSpWorkspace: cudaMallocHost failed");
            }
            h_cnts[0] = 0U;
            h_cnts[1] = 0U;
        }
        host_launch_gen = 0U;
    }

    ~MortalSpWorkspace() {
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(d_cache_keys);
        fr(d_cache_vals);
        fr(d_slots);
        fr(d_tasks_hi);
        fr(d_tasks_lo);
        fr(d_hi_slots);
        fr(d_lo_slots);
        fr(d_lo_sh2_slots);
        fr(d_lo_sh1_slots);
        fr(d_wave_res);
        fr(d_wave_task_idx);
        fr(d_cnts);
        if (h_cnts != nullptr) {
            (void)cudaFreeHost(h_cnts);
            h_cnts = nullptr;
        }
    }
};

MortalSpWorkspace* create_mortal_sp_workspace(int max_batch) {
    auto* ws = new MortalSpWorkspace();
    try {
        ws->allocate(max_batch);
    } catch (...) {
        delete ws;
        throw;
    }
    return ws;
}

void destroy_mortal_sp_workspace(MortalSpWorkspace* ws) {
    delete ws;
}

void launch_mortal_sp_tables(
    const MortalExtractedState* d_ext,
    const mahcu::Tables& tables,
    int active_count,
    MortalSpWorkspace& sp_ws,
    float* d_obs_nchw,
    cudaStream_t stream
) {
    if (active_count <= 0)
        return;
    if (active_count > sp_ws.max_b) {
        throw std::invalid_argument("launch_mortal_sp_tables: active_count > max_batch");
    }
    auto ck_sp = [](cudaError_t err, const char* msg) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
        }
    };
    auto bump_gen = [&]() {
        ++sp_ws.host_launch_gen;
        if (sp_ws.host_launch_gen >= 0x7FFFFFF0U) {
            ck_sp(
                cudaMemsetAsync(
                    sp_ws.d_cache_keys,
                    0,
                    sp_ws.cache_slots * sizeof(SpCacheKey),
                    stream
                ),
                "mortal sp zero cache keys"
            );
            sp_ws.host_launch_gen = 1U;
        }
    };

    if (sp_ws.is_hopper) {
        ck_sp(
            cudaMemsetAsync(sp_ws.d_cnts, 0, 7U * sizeof(u32), stream),
            "mortal sp zero hopper cnts"
        );
        mortal_sp_prep_kernel<<<static_cast<unsigned int>(active_count), 32U, 0U, stream>>>(
            {d_ext,
             tables,
             sp_ws.d_slots,
             sp_ws.d_tasks_hi,
             sp_ws.d_hi_slots,
             sp_ws.d_cnts,
             sp_ws.d_tasks_lo,
             sp_ws.d_lo_slots,
             sp_ws.d_cnts + 1,
             sp_ws.d_lo_sh2_slots,
             sp_ws.d_cnts + 4,
             sp_ws.d_lo_sh1_slots,
             sp_ws.d_cnts + 5,
             d_obs_nchw,
             active_count}
        );
        ck_sp(cudaGetLastError(), "mortal sp prep launch");

        bump_gen();

        mortal_sp_hopper_build_unified_kernel<<<1U, 256U, 0U, stream>>>(
            {sp_ws.d_slots,
             sp_ws.d_hi_slots,
             sp_ws.d_cnts,
             sp_ws.d_lo_sh2_slots,
             sp_ws.d_cnts + 4,
             sp_ws.d_lo_sh1_slots,
             sp_ws.d_cnts + 5,
             sp_ws.d_lo_slots,
             sp_ws.d_cnts + 1,
             sp_ws.d_wave_task_idx,
             sp_ws.d_cnts + 2,
             sp_ws.d_cnts + 3,
             sp_ws.d_cnts + 6,
             static_cast<u32>(sp_ws.num_sub_tables)}
        );
        ck_sp(cudaGetLastError(), "mortal sp hopper build unified");

        mortal_sp_hopper_unified_worker_kernel<<<sp_ws.unified_workers, 32U, 0U, stream>>>(
            {d_ext,
             tables,
             sp_ws.d_slots,
             sp_ws.d_tasks_hi,
             sp_ws.d_tasks_lo,
             sp_ws.d_hi_slots,
             sp_ws.d_wave_task_idx,
             sp_ws.d_cnts + 2,
             sp_ws.d_cnts + 3,
             sp_ws.d_wave_res,
             sp_ws.d_cache_keys,
             sp_ws.d_cache_vals,
             sp_ws.d_cnts + 6,
             sp_ws.host_launch_gen}
        );
        ck_sp(cudaGetLastError(), "mortal sp hopper unified worker");

        const unsigned int max_red_blks =
            static_cast<unsigned int>(active_count) * static_cast<unsigned int>(kMaxCandsPerSlot);
        const unsigned int red_grid = std::min(max_red_blks, sp_ws.sm_count_u * 16U);
        mortal_sp_hopper_hi_reduce_kernel<<<red_grid, 32U, 0U, stream>>>(
            {sp_ws.d_slots, sp_ws.d_hi_slots, sp_ws.d_cnts, sp_ws.d_wave_res}
        );
        ck_sp(cudaGetLastError(), "mortal sp hopper hi reduce");

        mortal_sp_write_obs_kernel<<<static_cast<unsigned int>(active_count), 32U, 0U, stream>>>(
            {d_ext, sp_ws.d_slots, d_obs_nchw, active_count}
        );
        ck_sp(cudaGetLastError(), "mortal sp write obs");
        return;
    }

    ck_sp(cudaMemsetAsync(sp_ws.d_cnts, 0, 2U * sizeof(u32), stream), "mortal sp zero cnts");
    mortal_sp_prep_kernel<<<static_cast<unsigned int>(active_count), 32U, 0U, stream>>>(
        {d_ext,
         tables,
         sp_ws.d_slots,
         sp_ws.d_tasks_hi,
         sp_ws.d_hi_slots,
         sp_ws.d_cnts,
         sp_ws.d_tasks_lo,
         sp_ws.d_lo_slots,
         sp_ws.d_cnts + 1,
         nullptr,
         nullptr,
         nullptr,
         nullptr,
         d_obs_nchw,
         active_count}
    );
    ck_sp(cudaGetLastError(), "mortal sp prep launch");
    ck_sp(
        cudaMemcpyAsync(
            sp_ws.h_cnts,
            sp_ws.d_cnts,
            2U * sizeof(u32),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "mortal sp d2h cnts"
    );
    ck_sp(cudaStreamSynchronize(stream), "mortal sp sync cnts");
    const int n_hi = static_cast<int>(sp_ws.h_cnts[0]);
    const int n_lo = static_cast<int>(sp_ws.h_cnts[1]);
    if (n_hi < 0 || n_hi > active_count || n_lo < 0 || n_lo > active_count) {
        throw std::runtime_error(
            "launch_mortal_sp_tables: invalid slot counts n_hi=" + std::to_string(n_hi) +
            " n_lo=" + std::to_string(n_lo) + " active_count=" + std::to_string(active_count)
        );
    }

    // Micro-wave cur_sh == 3 slots (<=12 slots/wave, L2-resident 128K cache, zero overflow!).
    for (int w0 = 0; w0 < n_hi; w0 += kHiMicroWaveSlots) {
        const int nw = std::min(kHiMicroWaveSlots, n_hi - w0);
        bump_gen();
        mortal_sp_build_wave_kernel<<<1U, 32U, 0U, stream>>>(
            {sp_ws.d_slots,
             sp_ws.d_hi_slots,
             sp_ws.d_wave_task_idx,
             sp_ws.d_cnts + 2,
             sp_ws.d_cnts + 3,
             w0,
             nw,
             1}
        );
        ck_sp(cudaGetLastError(), "mortal sp build hi wave");
        mortal_sp_worker_kernel<<<sp_ws.hi_workers, 32U, 0U, stream>>>(
            {d_ext,
             tables,
             sp_ws.d_slots,
             sp_ws.d_tasks_hi,
             sp_ws.d_tasks_lo,
             sp_ws.d_hi_slots,
             sp_ws.d_wave_task_idx,
             sp_ws.d_cnts + 2,
             sp_ws.d_cnts + 3,
             sp_ws.d_wave_res,
             sp_ws.d_cache_keys,
             sp_ws.d_cache_vals,
             sp_ws.cache_mask,
             sp_ws.host_launch_gen,
             w0,
             1}
        );
        ck_sp(cudaGetLastError(), "mortal sp worker hi wave");
        mortal_sp_hi_reduce_kernel<<<
            static_cast<unsigned int>(nw * kMaxCandsPerSlot),
            32U,
            0U,
            stream>>>({sp_ws.d_slots, sp_ws.d_hi_slots, sp_ws.d_wave_res, w0, nw});
        ck_sp(cudaGetLastError(), "mortal sp hi reduce");
    }

    // Micro-wave cur_sh <= 2 slots (<=96 slots/wave, L2-resident 128K cache, zero overflow!).
    for (int w0 = 0; w0 < n_lo; w0 += kLoMicroWaveSlots) {
        const int nw = std::min(kLoMicroWaveSlots, n_lo - w0);
        bump_gen();
        mortal_sp_build_wave_kernel<<<1U, 32U, 0U, stream>>>(
            {sp_ws.d_slots,
             sp_ws.d_lo_slots,
             sp_ws.d_wave_task_idx,
             sp_ws.d_cnts + 2,
             sp_ws.d_cnts + 3,
             w0,
             nw,
             0}
        );
        ck_sp(cudaGetLastError(), "mortal sp build lo wave");
        mortal_sp_worker_kernel<<<sp_ws.lo_workers, 32U, 0U, stream>>>(
            {d_ext,
             tables,
             sp_ws.d_slots,
             sp_ws.d_tasks_hi,
             sp_ws.d_tasks_lo,
             sp_ws.d_lo_slots,
             sp_ws.d_wave_task_idx,
             sp_ws.d_cnts + 2,
             sp_ws.d_cnts + 3,
             nullptr,
             sp_ws.d_cache_keys,
             sp_ws.d_cache_vals,
             sp_ws.cache_mask,
             sp_ws.host_launch_gen,
             w0,
             0}
        );
        ck_sp(cudaGetLastError(), "mortal sp worker lo wave");
    }

    mortal_sp_write_obs_kernel<<<static_cast<unsigned int>(active_count), 32U, 0U, stream>>>(
        {d_ext, sp_ws.d_slots, d_obs_nchw, active_count}
    );
    ck_sp(cudaGetLastError(), "mortal sp write obs");
}

}  // namespace hydra3::ext::mortal_detail
