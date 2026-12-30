#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "mortal_sp_common.cuh"

namespace hydra3::ext::mortal_detail {
namespace {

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
}  // namespace
}  // namespace hydra3::ext::mortal_detail
