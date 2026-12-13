// 100% GPU candidate-parallel, lock-free cached, zero-spill (STACK: 0) Mortal v4 SPTable
// calculator matching libriichi::algo::sp::SPCalculator (calc_tegawari=false,
// calc_shanten_down=false) and emitting observation channels 889..1011.
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "ext/mortal_v4_common.cuh"

namespace hydra3::ext::mortal_detail {

namespace {

using namespace mahcu;

constexpr u32 kFullMask = 0xFFFFFFFFU;
constexpr std::size_t kGlobalSpCacheSlots = 1ULL << 20U;  // 1,048,576 shared slots (~247 MB fixed)
constexpr u32 kGlobalSpCacheMask = static_cast<u32>(kGlobalSpCacheSlots - 1ULL);
constexpr int kMaxCandsPerSlot = 14;
constexpr int kMaxHiTasksPerSlot =
    kMaxCandsPerSlot * 37;  // exact upper bound for depth-1 DRAW(3) split
constexpr unsigned int kSpPersistentWorkers =
    576U;  // exact 1.00 full wave (48 SMs x 12) on RTX 5070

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

// Lean worker SMEM (~2.6 KB/block -> 100% theoretical occupancy on sm_120!)
struct SpWorkerSmem {
    SpFrame stack[7];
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
    float leaf_scores[4];
    int leaf_valid;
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

__device__ __forceinline__ void compute_leaf_scores_lane0(
    const MortalExtractedState& e,
    const Tables& tables,
    SpWorkerSmem& sm,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    int win_t37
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
        sm.leaf_valid = 0;
        return;
    }
    sm.leaf_valid = 1;
    if (yv.fu == 0) {
        const float ypts = static_cast<float>(
            mortal_point_from_base(is_oya, 8000 * ((yv.fan > 0) ? yv.fan : 1)).tsumo_total
        );
        sm.leaf_scores[0] = ypts;
        sm.leaf_scores[1] = ypts;
        sm.leaf_scores[2] = ypts;
        sm.leaf_scores[3] = ypts;
        return;
    }
    const int fu = yv.fu;
    const int han = yv.fan;
    if (assume_r && e.n_dora_ind == 1U) {
        u32 wm = hm, wp = hp, ws = hs, wz = hz;
        mortal_swar_add_t37(wm, wp, ws, wz, win_t37);
        int n1 = 0, n2 = 0, n3 = 0, n4 = 0;
        int tot_w = 0;
        for (int f = 0; f < 34; ++f) {
            tot_w += static_cast<int>(sm.cur_wall[f]);
            const int c = mortal_swar_cnt(wm, wp, ws, wz, f);
            if (c > 0 && c <= 4) {
                const int wc = static_cast<int>(sm.cur_wall[mortal_dora_prev(f)]);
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
            sm.leaf_scores[i] = ev;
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
            sm.leaf_scores[i] = ev;
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            sm.leaf_scores[i] =
                static_cast<float>(mortal_point_calc(is_oya, fu, han + i).tsumo_total);
        }
    }
}

// 2-tier L1-line (4-way first -> 12-way fallback) lock-free lookup into 1M-slot SoA cache!
// Probes pub_gen with ld.relaxed.gpu (zero CCTL.IVALL on misses!) and establishes formal
// release-acquire ordering via ld.acquire.gpu ONLY on confirmed ready_gen entries!
__device__ __forceinline__ bool sp_cache_lookup(
    const SpCacheKey* keys,
    const SpCacheVal* vals,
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
        probe_idx = static_cast<int>((h0 + static_cast<u32>(lane)) & kGlobalSpCacheMask);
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
            probe_idx = static_cast<int>((h0 + static_cast<u32>(lane + 4)) & kGlobalSpCacheMask);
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
    if (lane < T) {
        (void)ld_acquire_u32(&keys[found_idx].pub_gen);
        sm.child_tp[lane] = vals[found_idx].tp[lane];
        sm.child_wp[lane] = vals[found_idx].wp[lane];
        sm.child_ev[lane] = vals[found_idx].ev[lane];
    }
    __syncwarp();
    return true;
}

// Lock-free write-once-per-launch publication into the unified 1M-slot SoA cache!
// Lane 0 claims slot via CAS (probing with ld.relaxed.gpu -> zero CCTL.IVALL on misses),
// all T lanes write vals in parallel (coalesced 1-transaction store!), __threadfence(),
// then lane 0 publishes ready_gen via st.release.gpu!
__device__ __forceinline__ void sp_cache_store(
    SpCacheKey* keys,
    SpCacheVal* vals,
    const SpFrame& fr,
    u32 slot_kind_sh,
    u32 launch_gen,
    int T,
    int lane
) noexcept {
    int claimed_idx = -1;
    const u32 busy_gen = launch_gen << 1U;
    const u32 ready_gen = busy_gen | 1U;
    if (lane == 0) {
        const u32 h0 = hash_sp_key(fr.hm, fr.hp, fr.hs, fr.hz, fr.drawn_key, slot_kind_sh);
        for (int p = 0; p < 16; ++p) {
            const int idx = static_cast<int>((h0 + static_cast<u32>(p)) & kGlobalSpCacheMask);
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
    if (claimed_idx < 0) {
        return;
    }
    if (lane < T) {
        vals[claimed_idx].tp[lane] = fr.tp[lane];
        vals[claimed_idx].wp[lane] = fr.wp[lane];
        vals[claimed_idx].ev[lane] = fr.ev[lane];
    }
    __threadfence();
    __syncwarp();
    if (lane == 0) {
        st_release_u32(&keys[claimed_idx].pub_gen, ready_gen);
    }
    __syncwarp();
}

__device__ __forceinline__ void populate_draw_frame(
    const MortalExtractedState& e,
    const Tables& tables,
    SpWorkerSmem& sm,
    SpFrame& fr,
    int lane
) noexcept {
    rebuild_wall_from_drawn_warp(sm, fr.drawn_key, lane);
    bool imp0 = false;
    if (sm.cur_wall[lane] > 0U) {
        u32 tm = fr.hm, tp = fr.hp, ts = fr.hs, tz = fr.hz;
        mortal_swar_add(tm, tp, ts, tz, lane, 1);
        imp0 =
            (mortal_shanten_swar(tables, tm, tp, ts, tz, static_cast<int>(e.len_div3)) ==
             static_cast<int>(fr.sh) - 1);
    }
    const u32 mask_lo = __ballot_sync(kFullMask, imp0);
    bool imp1 = false;
    if (lane < 2 && sm.cur_wall[32 + lane] > 0U) {
        u32 tm = fr.hm, tp = fr.hp, ts = fr.hs, tz = fr.hz;
        mortal_swar_add(tm, tp, ts, tz, 32 + lane, 1);
        imp1 =
            (mortal_shanten_swar(tables, tm, tp, ts, tz, static_cast<int>(e.len_div3)) ==
             static_cast<int>(fr.sh) - 1);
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
    SpWorkerSmem& /*sm*/,
    SpFrame& fr,
    int lane
) noexcept {
    bool keep0 = false;
    if (mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, lane) > 0) {
        u32 tm = fr.hm, tp = fr.hp, ts = fr.hs, tz = fr.hz;
        mortal_swar_add(tm, tp, ts, tz, lane, -1);
        keep0 =
            (mortal_shanten_swar(tables, tm, tp, ts, tz, static_cast<int>(e.len_div3)) ==
             static_cast<int>(fr.sh));
    }
    const u32 mask_lo = __ballot_sync(kFullMask, keep0);
    bool keep1 = false;
    if (lane < 2 && mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, 32 + lane) > 0) {
        u32 tm = fr.hm, tp = fr.hp, ts = fr.hs, tz = fr.hz;
        mortal_swar_add(tm, tp, ts, tz, 32 + lane, -1);
        keep1 =
            (mortal_shanten_swar(tables, tm, tp, ts, tz, static_cast<int>(e.len_div3)) ==
             static_cast<int>(fr.sh));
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

__device__ __forceinline__ void eval_draw_iterative(
    const MortalExtractedState& e,
    const Tables& tables,
    const SpSlotState& ss,
    SpWorkerSmem& sm,
    SpCacheKey* keys,
    SpCacheVal* vals,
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
            // Cache ALL sub-frames (including sh == 0 DRAW(0)/DISCARD(0) and depth-1 DISCARD(2)!)
            if (use_cache && (sp > 0 || start_kind != 0U)) {
                const u32 tag = (slot_u32 << 8U) | (static_cast<u32>(fr.kind) << 4U) | fr.sh;
                sp_cache_store(keys, vals, fr, tag, launch_gen, T, lane);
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

        const int cur_i = static_cast<int>(fr.idx);
        const int t37 = static_cast<int>(fr.item_t37[cur_i]);
        if (lane == 0) {
            fr.idx = static_cast<u8>(cur_i + 1);
        }
        __syncwarp();

        if (fr.kind == 0U && fr.sh == 0U) {
            if (lane == 0) {
                // sm.cur_wall and sm.h37 are ALREADY populated by populate_draw_frame (leaf frame!)
                const int wf = to_tile_type(t37);
                const u8 prev_wc = sm.cur_wall[wf];
                if (prev_wc > 0U)
                    sm.cur_wall[wf] = static_cast<u8>(prev_wc - 1U);
                compute_leaf_scores_lane0(e, tables, sm, fr.hm, fr.hp, fr.hs, fr.hz, t37);
                sm.cur_wall[wf] = prev_wc;
            }
            __syncwarp();
            if (sm.leaf_valid != 0) {
                const int cnt = static_cast<int>(fr.item_cnt[cur_i]);
                const bool ar = (sm.assume_riichi != 0U);
                const bool wr = (sm.calc_w_riichi != 0U);
                const bool ht = (sm.calc_haitei != 0U);
                const int ht_l = (ht && lane == T - 1) ? 1 : 0;
                float m = 0.0F;
                float w = 0.0F;
                float g_ev = 0.0F;
                if (lane < T) {
                    m = ss.not_tsumo_p[fr.sum_req][lane];
                    if (m > 0.0F) {
                        w = ss.tsumo_p[cnt - 1][lane] * m;
                        g_ev = w * sm.leaf_scores[ht_l];
                    }
                }
                const float s_wp = warp_suffix_sum(w, lane, T);
                float s_ev = warp_suffix_sum(g_ev, lane, T);
                if (ar && wr) {
                    const float g_ev_wr =
                        (lane < T && m > 0.0F) ? (w * sm.leaf_scores[1 + ht_l]) : 0.0F;
                    const float s_ev_wr = warp_suffix_sum(g_ev_wr, lane, T);
                    if (lane == 0) {
                        s_ev = s_ev_wr + w * (sm.leaf_scores[2 + ht_l] - sm.leaf_scores[1 + ht_l]);
                    } else if (lane < T && m > 0.0F) {
                        s_ev += w * (sm.leaf_scores[1 + ht_l] - sm.leaf_scores[ht_l]);
                    }
                } else if (ar && lane < T && m > 0.0F) {
                    s_ev += w * (sm.leaf_scores[1 + ht_l] - sm.leaf_scores[ht_l]);
                }
                if (lane < T && m > 0.0F) {
                    const float inv_m = 1.0F / m;
                    fr.wp[lane] += s_wp * inv_m;
                    fr.ev[lane] += s_ev * inv_m;
                }
            }
            __syncwarp();
        } else if (fr.kind == 0U) {
            // Non-leaf DRAW(sh > 0): lookup DISCARD(sh - 1), INCLUDING sh - 1 == 0!
            u32 nhm = fr.hm, nhp = fr.hp, nhs = fr.hs, nhz = fr.hz;
            mortal_swar_add_t37(nhm, nhp, nhs, nhz, t37);
            const u32 ndk = insert_drawn_sorted(fr.drawn_key, static_cast<u8>(t37));
            const u8 nsh = static_cast<u8>(fr.sh - 1U);
            const u32 tag = (slot_u32 << 8U) | (1U << 4U) | nsh;
            if (use_cache &&
                sp_cache_lookup(
                    keys,
                    vals,
                    nhm,
                    nhp,
                    nhs,
                    nhz,
                    ndk,
                    tag,
                    launch_gen,
                    T,
                    lane,
                    sm
                )) {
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
            const u32 tag = (slot_u32 << 8U) | (0U << 4U) | fr.sh;
            if (use_cache &&
                sp_cache_lookup(
                    keys,
                    vals,
                    nhm,
                    nhp,
                    nhs,
                    nhz,
                    fr.drawn_key,
                    tag,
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
    u32* d_cnt_hi;
    SpTask* tasks_lo;
    u32* d_cnt_lo;
    float* obs_nchw;
    int active_count;
};

struct SpWorkerArgs {
    const MortalExtractedState* ext;
    Tables tables;
    SpSlotState* slots;
    const SpTask* tasks_hi;
    const u32* d_cnt_hi;
    const SpTask* tasks_lo;
    const u32* d_cnt_lo;
    u32* d_work_cursor;
    SpCacheKey* cache_keys;
    SpCacheVal* cache_vals;
    u32 launch_gen;
};

struct SpWriteObsArgs {
    const MortalExtractedState* ext;
    const SpSlotState* slots;
    float* obs_nchw;
    int active_count;
};

// Stage 1 (1 warp/lane): fallback, probability tables, root candidates, ukeire, & task emission!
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
            const int wt =
                is_ron ? static_cast<int>(e.last_kawa_tile) : static_cast<int>(e.last_self_tsumo);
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
            if (yv.has_yaku) {
                const bool is_oya = (e.oya_rel == 0U);
                int fan = yv.fan;
                if (yv.fu > 0) {
                    if ((e.flags2 & kMf2IsIppatsu) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U)
                        ++fan;
                    if ((e.flags2 & kMf2CanWRiichi) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U)
                        ++fan;
                    if (is_ron) {
                        if ((e.flags3 & kMf3RobbingKan) != 0U)
                            ++fan;
                        else if ((e.flags2 & kMf2IsHaitei) != 0U)
                            ++fan;
                    } else {
                        if ((e.flags2 & kMf2CanAfterKan) != 0U)
                            ++fan;
                        else if ((e.flags2 & kMf2IsHaitei) != 0U)
                            ++fan;
                    }
                }
                const MortalPoint mp = (yv.fu == 0)
                    ? mortal_point_from_base(is_oya, 8000 * ((fan > 0) ? fan : 1))
                    : mortal_point_calc(is_oya, yv.fu, (fan > 0) ? fan : 1);
                fallback_ev = static_cast<float>(mp.tsumo_total);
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

    __shared__ u8 s_init_wall[34];
    int n_left = 0;
    if (lane == 0) {
        u32 hm = e.hm, hp = e.hp, hs = e.hs, hz = e.hz;
        if (rii_disc_rewrite && e.last_self_tsumo >= 0) {
            mortal_swar_sub_t37(hm, hp, hs, hz, static_cast<int>(e.last_self_tsumo));
        }
        ss.cur_hm = hm;
        ss.cur_hp = hp;
        ss.cur_hs = hs;
        ss.cur_hz = hz;
        for (int f = 0; f < 34; ++f) {
            const int w = (e.tiles_seen[f] < 4U) ? (4 - static_cast<int>(e.tiles_seen[f])) : 0;
            s_init_wall[f] = static_cast<u8>(w);
            ss.init_wall[f] = static_cast<u8>(w);
            n_left += w;
            ss.dora34[f] = static_cast<i8>(e.dora_factor[f]);
        }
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
    n_left = __shfl_sync(kFullMask, n_left, 0);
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
            bool ok0 = false;
            int c0 = 0;
            if (s_init_wall[lane] > 0U) {
                u32 tm = hm, tp = hp, ts = hs, tz = hz;
                mortal_swar_add(tm, tp, ts, tz, lane, 1);
                if (mortal_shanten_swar(a.tables, tm, tp, ts, tz, static_cast<int>(e.len_div3)) <
                    sh_base) {
                    ok0 = true;
                    c0 = static_cast<int>(s_init_wall[lane]);
                }
            }
            const u32 mlo = __ballot_sync(kFullMask, ok0);
            bool ok1 = false;
            int c1 = 0;
            if (lane < 2 && s_init_wall[32 + lane] > 0U) {
                u32 tm = hm, tp = hp, ts = hs, tz = hz;
                mortal_swar_add(tm, tp, ts, tz, 32 + lane, 1);
                if (mortal_shanten_swar(a.tables, tm, tp, ts, tz, static_cast<int>(e.len_div3)) <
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

    auto emit_cand_tasks_lane0 = [&](int ci, u32 dm, u32 dp, u32 ds, u32 dz, u64 rmask, int rcnt) {
        if (cur_sh > 3)
            return;
        if (cur_sh < 3) {
            const u32 tidx = atomicAdd(a.d_cnt_lo, 1U);
            SpTask& tk = a.tasks_lo[tidx];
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
        // Depth-1 split for cur_sh == 3: emit each improving draw of DRAW(3) as an independent
        // DISCARD(2) task naturally interleaved across all SMs, folded into cands[ci] via atomicAdd!
        const u8 init_aka = ss.init_aka_wall;
        auto push_d2 = [&](int t37, int cnt) {
            u32 nhm = dm, nhp = dp, nhs = ds, nhz = dz;
            mortal_swar_add_t37(nhm, nhp, nhs, nhz, t37);
            const u32 tidx = atomicAdd(a.d_cnt_hi, 1U);
            SpTask& tk = a.tasks_hi[tidx];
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
    };

    int nc = 0;
    if (sp_can_disc) {
        if (lane == 0) {
            for (int f = 0; f < 34 && nc < kMaxCandsPerSlot; ++f) {
                const int cnt = mortal_swar_cnt(cur_hm, cur_hp, cur_hs, cur_hz, f);
                if (cnt <= 0)
                    continue;
                u32 dm = cur_hm, dp = cur_hp, ds = cur_hs, dz = cur_hz;
                const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
                int t37 = f;
                if (suit5 >= 0 && cnt == 1 && (((dz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
                    t37 = 34 + suit5;
                }
                mortal_swar_sub_t37(dm, dp, ds, dz, t37);
                const int sh_a =
                    mortal_shanten_swar(a.tables, dm, dp, ds, dz, static_cast<int>(e.len_div3));
                const bool sdown = (sh_a > cur_sh);
                if (cur_sh <= 3 && sdown)
                    continue;
                SpCandSummary& cs = ss.cands[nc];
                cs.t37 = static_cast<u8>(t37);
                cs.shanten_down = sdown ? 1U : 0U;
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
    }
}

// Stage 2: Persistent global work-stealing warps across ALL SMs (depth-1 DISCARD(2) tasks FIRST!)
__global__ void __launch_bounds__(32, 12) mortal_sp_worker_kernel(SpWorkerArgs a) {
    const int lane = static_cast<int>(threadIdx.x);
    const u32 nhi = *a.d_cnt_hi;
    const u32 nlo = *a.d_cnt_lo;
    const u32 ntot = nhi + nlo;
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

        const SpTask tk = (bid < nhi) ? a.tasks_hi[bid] : a.tasks_lo[bid - nhi];
        const int slot = static_cast<int>(tk.slot);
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
        const bool is_d2 = (tk.task_kind != 0U);
        bool need_solve = true;
        if (is_d2) {
            const u32 d2_tag = (static_cast<u32>(slot) << 8U) | (1U << 4U) | 2U;
            need_solve = !sp_cache_lookup(
                a.cache_keys,
                a.cache_vals,
                tk.dm,
                tk.dp,
                tk.ds,
                tk.dz,
                tk.drawn_key,
                d2_tag,
                a.launch_gen,
                T,
                lane,
                sm
            );
        }
        if (need_solve) {
            eval_draw_iterative(
                e,
                a.tables,
                ss,
                sm,
                a.cache_keys,
                a.cache_vals,
                static_cast<u32>(slot),
                a.launch_gen,
                tk.dm,
                tk.dp,
                tk.ds,
                tk.dz,
                is_d2 ? tk.drawn_key : 0xFFFFFFFFU,
                is_d2 ? 1U : 0U,
                is_d2 ? 2 : static_cast<int>(tk.sh),
                lane
            );
        }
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
            if (lane < T && m > 0.0F) {
                const float inv_m = 1.0F / m;
                atomicAdd(&ss.cands[ci].tp[lane], g_tp * inv_m);
                atomicAdd(&ss.cands[ci].wp[lane], g_wp * inv_m);
                atomicAdd(&ss.cands[ci].ev[lane], g_ev * inv_m);
            }
        }
        __syncwarp();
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
    u32* d_cnts = nullptr;  // [3]: cnt_hi, cnt_lo, work_cursor
    u32 host_launch_gen = 0U;
    int max_b = 0;

    void allocate(int max_batch) {
        max_b = max_batch;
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
        mal(d_cache_keys, kGlobalSpCacheSlots, true);
        mal(d_cache_vals, kGlobalSpCacheSlots, false);
        mal(d_slots, b, false);
        mal(d_tasks_hi, b * kMaxHiTasksPerSlot, false);
        mal(d_tasks_lo, b * kMaxCandsPerSlot, false);
        mal(d_cnts, 3U, true);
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
        fr(d_cnts);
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
    ++sp_ws.host_launch_gen;
    if (sp_ws.host_launch_gen >= 0x7FFFFFF0U) {
        (void)cudaMemsetAsync(
            sp_ws.d_cache_keys,
            0,
            kGlobalSpCacheSlots * sizeof(SpCacheKey),
            stream
        );
        sp_ws.host_launch_gen = 1U;
    }
    (void)cudaMemsetAsync(sp_ws.d_cnts, 0, 3U * sizeof(u32), stream);
    mortal_sp_prep_kernel<<<static_cast<unsigned int>(active_count), 32U, 0U, stream>>>(
        {d_ext,
         tables,
         sp_ws.d_slots,
         sp_ws.d_tasks_hi,
         sp_ws.d_cnts,
         sp_ws.d_tasks_lo,
         sp_ws.d_cnts + 1,
         d_obs_nchw,
         active_count}
    );
    mortal_sp_worker_kernel<<<kSpPersistentWorkers, 32U, 0U, stream>>>(
        {d_ext,
         tables,
         sp_ws.d_slots,
         sp_ws.d_tasks_hi,
         sp_ws.d_cnts,
         sp_ws.d_tasks_lo,
         sp_ws.d_cnts + 1,
         sp_ws.d_cnts + 2,
         sp_ws.d_cache_keys,
         sp_ws.d_cache_vals,
         sp_ws.host_launch_gen}
    );
    mortal_sp_write_obs_kernel<<<static_cast<unsigned int>(active_count), 32U, 0U, stream>>>(
        {d_ext, sp_ws.d_slots, d_obs_nchw, active_count}
    );
}

}  // namespace hydra3::ext::mortal_detail
