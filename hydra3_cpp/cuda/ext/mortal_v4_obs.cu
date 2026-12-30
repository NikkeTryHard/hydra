// 100% GPU Mortal v4 (`0308`) observation encoder (channels 0..888 + mask46),
// quick-eval/agari_guard post-decoder, and Pass-2 Riichi / kan_select bridge.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "ext/mortal_v4_common.cuh"
#include "mahcu/action.hpp"
#include "mahcu/river.hpp"
#include "mortal_obs_build_state_detail.cuh"
#include "mortal_obs_encode_emit_detail.cuh"
#include "mortal_obs_types.cuh"

namespace hydra3::ext::mortal_detail {
namespace {

struct CompactActiveArgs {
    fast::DeviceBatch batch;
    const u8* lane_mask;
    int* active_lanes;
    u32* active_count;
};

// Deterministic 1-CTA ascending-order lane compaction (STACK: 0, <1.5 us for <=4096 lanes).
__global__ void __launch_bounds__(256, 1) mortal_compact_active_kernel(CompactActiveArgs a) {
    constexpr u32 kFull = 0xFFFFFFFFU;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const u32 lt_mask = (1U << static_cast<u32>(lane)) - 1U;
    __shared__ u32 s_wcnt[8];
    __shared__ u32 s_base;
    if (tid == 0) {
        s_base = 0U;
    }
    __syncthreads();

    for (int base = 0; base < a.batch.games; base += 256) {
        const int g = base + tid;
        bool ok = false;
        if (g < a.batch.games) {
            const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
            ok = (((rp >> 28U) & 1U) == 0U) && (a.lane_mask == nullptr || a.lane_mask[g] != 0U);
        }
        const u32 m = __ballot_sync(kFull, ok);
        if (lane == 0) {
            s_wcnt[warp] = static_cast<u32>(__popc(m));
        }
        __syncthreads();
        if (tid == 0) {
            u32 run = s_base;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const u32 c = s_wcnt[w];
                s_wcnt[w] = run;
                run += c;
            }
            s_base = run;
        }
        __syncthreads();
        if (ok) {
            const u32 slot = s_wcnt[warp] + static_cast<u32>(__popc(m & lt_mask));
            a.active_lanes[slot] = g;
        }
        __syncthreads();
    }
    if (tid == 0) {
        *a.active_count = s_base;
    }
}

// Post-Pass1 decode: applies quick-eval, agari_guard, and queues Step-2 Riichi / kan_select!
__global__ void __launch_bounds__(64, 4) mortal_post_pass1_kernel(MortalPostPass1Args a) {
    const int slot = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (slot >= a.active_count)
        return;
    const int g = a.active_lanes[slot];
    const MortalExtractedState& e = a.ext[slot];

    if (a.pass2_slot_flags != nullptr) {
        a.pass2_slot_flags[slot] = 0U;
    }
    if ((e.flags3 & (kMf3QuickBypass | kMf3NonDecision)) != 0U) {
        a.mahcu_actions_out[g] = e.quick_mahcu_action;
        return;
    }

    int m_act = a.act46[slot];
    if (m_act == 43 && a.enable_agari_guard) {
        __shared__ i8 s_h37[64][37];
        __shared__ i8 s_dora[64][34];
        __shared__ u8 s_full[64][34];
        __shared__ u8 s_seen[64][34];
        if (!eval_rule_based_agari(
                e,
                a.tables,
                s_h37[threadIdx.x],
                s_dora[threadIdx.x],
                s_full[threadIdx.x],
                s_seen[threadIdx.x]
            )) {
            const float* q = a.q46 + static_cast<std::size_t>(slot) * kActSpace;
            int best_a = 45;
            float best_q = -1.0e29F;
            for (int k = 0; k < kActSpace; ++k) {
                if (k == 43)
                    continue;
                if (q[k] > best_q) {
                    best_q = q[k];
                    best_a = k;
                }
            }
            m_act = best_a;
        }
    }

    // Two-step Riichi -> fused 87..124
    if (m_act == 37) {
        const u64 rm = e.riichi_discard_aka_mask;
        const int rcnt = __popcll(rm);
        if (rcnt <= 1) {
            const int d = (rcnt == 1) ? (__ffsll(static_cast<long long>(rm)) - 1) : 0;
            a.mahcu_actions_out[g] = (d == static_cast<int>(e.last_self_tsumo))
                ? kActionRiichiTsumogiri
                : (kActionRiichiDiscardFirst + d);
        } else {
            if (a.pass2_slot_flags != nullptr) {
                a.pass2_slot_flags[slot] = 1U;
            } else {
                const u32 p2 = atomicAdd(a.pass2_count, 1U);
                a.pass2_slots[p2] = slot;
                a.pass2_kind[p2] = 1U;
            }
        }
        return;
    }

    // Multi-candidate self-kan -> Pass-2 kan_select
    if (m_act == 42 && ((e.flags & kMfCanDaiminkan) == 0U) && (__popcll(e.kan_cand_mask) > 1)) {
        if (a.pass2_slot_flags != nullptr) {
            a.pass2_slot_flags[slot] = 2U;
        } else {
            const u32 p2 = atomicAdd(a.pass2_count, 1U);
            a.pass2_slots[p2] = slot;
            a.pass2_kind[p2] = 2U;
        }
        return;
    }

    a.mahcu_actions_out[g] = decode_mortal_to_mahcu_single(e, m_act);
}

// 1 block (256 threads) per Pass-2 lane: copies obs and mutates ONLY the delta channels!
__global__ void __launch_bounds__(256, 4) mortal_prep_pass2_kernel(MortalPrepPass2Args a) {
    const int p2 = static_cast<int>(blockIdx.x);
    if (p2 >= a.pass2_count)
        return;
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = a.pass2_slots[p2];
    const u8 kind = a.pass2_kind[p2];
    const MortalExtractedState& e = a.ext[slot];

    const float* src =
        a.obs_src + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kInCh * kLen);
    float* dst = a.obs_p2 + static_cast<std::size_t>(p2) * static_cast<std::size_t>(kInCh * kLen);
    const auto* src4 = reinterpret_cast<const float4*>(src);
    auto* dst4 = reinterpret_cast<float4*>(dst);
    constexpr int kObsF4 = (kInCh * kLen) / 4;
    for (int i = tid; i < kObsF4; i += 256) {
        dst4[i] = src4[i];
    }
    u8* m = a.mask_p2 + static_cast<std::size_t>(p2) * static_cast<std::size_t>(kActSpace);
    if (tid < kActSpace) {
        m[tid] = 0U;
    }
    __syncthreads();

    if (kind == 1U) {
        // Riichi Step 2: mutate ch 874, 878, 879, 885..888 + mask46[0..36]
        if (tid < 34) {
            const u64 rm = e.riichi_discard_aka_mask;
            const bool ok = (((rm >> static_cast<u32>(tid)) & 1ULL) != 0ULL) ||
                (tid == 4 && ((rm >> 34U) & 1ULL) != 0ULL) ||
                (tid == 13 && ((rm >> 35U) & 1ULL) != 0ULL) ||
                (tid == 22 && ((rm >> 36U) & 1ULL) != 0ULL);
            obs_assign(dst, 874, tid, ok ? 1.0F : 0.0F);
        }
        obs_fill(dst, 878, 1.0F, tid, 256);
        obs_fill(dst, 879, 0.0F, tid, 256);
        obs_fill(dst, 885, 0.0F, tid, 256);
        obs_fill(dst, 886, 0.0F, tid, 256);
        obs_fill(dst, 887, 0.0F, tid, 256);
        obs_fill(dst, 888, 0.0F, tid, 256);
        if (tid < 37 && (((e.riichi_discard_aka_mask >> static_cast<u32>(tid)) & 1ULL) != 0ULL)) {
            m[tid] = 1U;
        }
    } else {
        // kan_select Step 2: flip ch 870 = 1.0 + mask46[kan_cand]
        obs_fill(dst, 870, 1.0F, tid, 256);
        if (tid < 34 && (((e.kan_cand_mask >> static_cast<u32>(tid)) & 1ULL) != 0ULL)) {
            m[tid] = 1U;
        }
    }
}

__global__ void __launch_bounds__(64, 4) mortal_finish_pass2_kernel(MortalFinishPass2Args a) {
    const int p2 = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (p2 >= a.pass2_count)
        return;
    const int slot = a.pass2_slots[p2];
    const int g = a.active_lanes[slot];
    const u8 kind = a.pass2_kind[p2];
    const MortalExtractedState& e = a.ext[slot];
    const int act = a.act_p2[p2];
    if (kind == 1U) {
        a.mahcu_actions_out[g] = (act == static_cast<int>(e.last_self_tsumo))
            ? kActionRiichiTsumogiri
            : (kActionRiichiDiscardFirst + act);
    } else {
        a.mahcu_actions_out[g] = 37 + act;
    }
}

struct CompactPass2Args {
    const u8* pass2_slot_flags;
    int active_count;
    int* pass2_slots;
    u8* pass2_kind;
    u32* pass2_count;
};

// Deterministic 1-CTA ascending-order Pass-2 compaction (zero atomic scatter non-determinism!).
__global__ void __launch_bounds__(256, 1) mortal_compact_pass2_kernel(CompactPass2Args a) {
    constexpr u32 kFull = 0xFFFFFFFFU;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const u32 lt_mask = (1U << static_cast<u32>(lane)) - 1U;
    __shared__ u32 s_wcnt[8];
    __shared__ u32 s_base;
    if (tid == 0) {
        s_base = 0U;
    }
    __syncthreads();

    for (int base = 0; base < a.active_count; base += 256) {
        const int slot = base + tid;
        const u8 fl = (slot < a.active_count) ? a.pass2_slot_flags[slot] : 0U;
        const bool ok = (fl != 0U);
        const u32 m = __ballot_sync(kFull, ok);
        if (lane == 0) {
            s_wcnt[warp] = static_cast<u32>(__popc(m));
        }
        __syncthreads();
        if (tid == 0) {
            u32 run = s_base;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const u32 c = s_wcnt[w];
                s_wcnt[w] = run;
                run += c;
            }
            s_base = run;
        }
        __syncthreads();
        if (ok) {
            const u32 pos = s_wcnt[warp] + static_cast<u32>(__popc(m & lt_mask));
            a.pass2_slots[pos] = slot;
            a.pass2_kind[pos] = fl;
        }
        __syncthreads();
    }
    if (tid == 0) {
        *a.pass2_count = s_base;
    }
}

// 1 block (64 threads) per active lane -> encodes channels 0..888 + mask46 + MortalExtractedState!
__global__ void __launch_bounds__(64, 4) mortal_encode_base_kernel(MortalEncodeBaseArgs a) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= a.active_count)
        return;
    const int tid = static_cast<int>(threadIdx.x);
    const int g = a.active_lanes[slot];

    __shared__ MortalObsSmem sm;
    float* obs =
        a.obs_nchw + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kInCh * kLen);
    u8* mask = a.mask46 + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kActSpace);

    // 1. Cooperative zeroing of mask[46] and SMEM (obs[1012*34] is zeroed via float4 AFTER
    //    skip_obs early-exit so quick-bypass lanes avoid 137.6 KB of wasted DRAM writes!)
    if (tid < kActSpace) {
        mask[tid] = 0U;
    }
    if (tid < 34) {
        sm.tiles_seen[tid] = 0U;
        sm.seen_at_3n1[tid] = 0U;
        sm.dora_f_cur[tid] = 0U;
        sm.dora_f_final[tid] = 0U;
        sm.keep_sh_mask[tid] = 0U;
        sm.next_sh_mask[tid] = 0U;
        sm.uncond_tp_mask[tid] = 0U;
        sm.sh_after_disc[tid] = 15U;
        sm.zero_dora[tid] = 0;
        for (int p = 0; p < 4; ++p) {
            sm.kawa_ov_cnt[p][tid] = 0U;
            sm.pon_slot[p][tid] = 0xFFU;
        }
    }
    if (tid < 4) {
        sm.kawa_len[tid] = 0U;
        sm.kawa_ov_aka[tid] = 0U;
        sm.fuuro_cnt[tid] = 0U;
        sm.ankan_mask[tid] = 0ULL;
        sm.pon_mask[tid] = 0ULL;
        sm.doras_owned[tid] = 0U;
        sm.riichi_decl_flag[tid] = 0U;
        sm.last_ted[tid][0] = 0xFFU;
        sm.last_ted[tid][1] = 0U;
        sm.rii_sute[tid][0] = 0xFFU;
        sm.rii_sute[tid][1] = 0U;
    }
    __syncthreads();

    if (tid == 0) {
        mortal_obs_build_state(a, g, mask, sm);
    }
    __syncthreads();

    // Fast exit for quick-eval / non-decision lanes when not explicitly encoding obs!
    const MortalExtractedState& e = sm.ext;
    const bool skip_obs =
        ((e.flags3 & (kMf3QuickBypass | kMf3NonDecision)) != 0U) && a.enable_quick_eval;
    if (skip_obs) {
        if (tid == 0) {
            a.ext[slot] = sm.ext;
        }
        return;
    }
    mortal_obs_encode_realtime(a, sm, slot, tid);
    mortal_obs_zero_obs(obs, tid);
    mortal_obs_encode_emit(a, sm, obs, slot, g, tid);
}

}  // namespace

void launch_mortal_compact_active(
    const mahcu::fast::DeviceBatch& batch,
    const std::uint8_t* d_lane_mask,
    int* d_active_lanes,
    mahcu::u32* d_active_count,
    cudaStream_t stream
) {
    if (batch.games <= 0) {
        if (d_active_count != nullptr) {
            ck(cudaMemsetAsync(d_active_count, 0, sizeof(mahcu::u32), stream),
               "mortal compact_active zero count");
        }
        return;
    }
    mortal_compact_active_kernel<<<1U, 256U, 0U, stream>>>(
        {batch, d_lane_mask, d_active_lanes, d_active_count}
    );
    ck(cudaGetLastError(), "mortal compact_active launch");
}

void launch_mortal_encode_base(const MortalEncodeBaseArgs& a, cudaStream_t stream) {
    if (a.active_count <= 0)
        return;
    mortal_encode_base_kernel<<<static_cast<unsigned int>(a.active_count), 64U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "mortal encode_base launch");
}

void launch_mortal_post_pass1(const MortalPostPass1Args& a, cudaStream_t stream) {
    if (a.active_count <= 0) {
        if (a.pass2_count != nullptr) {
            ck(cudaMemsetAsync(a.pass2_count, 0, sizeof(mahcu::u32), stream),
               "mortal post_pass1 zero count");
        }
        return;
    }
    const unsigned int blks = (static_cast<unsigned int>(a.active_count) + 63U) / 64U;
    mortal_post_pass1_kernel<<<blks, 64U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "mortal post_pass1 launch");
    if (a.pass2_slot_flags != nullptr) {
        mortal_compact_pass2_kernel<<<1U, 256U, 0U, stream>>>(
            {a.pass2_slot_flags, a.active_count, a.pass2_slots, a.pass2_kind, a.pass2_count}
        );
        ck(cudaGetLastError(), "mortal compact_pass2 launch");
    }
}

void launch_mortal_prep_pass2(const MortalPrepPass2Args& a, cudaStream_t stream) {
    if (a.pass2_count <= 0)
        return;
    mortal_prep_pass2_kernel<<<static_cast<unsigned int>(a.pass2_count), 256U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "mortal prep_pass2 launch");
}

void launch_mortal_finish_pass2(const MortalFinishPass2Args& a, cudaStream_t stream) {
    if (a.pass2_count <= 0)
        return;
    const unsigned int blks = (static_cast<unsigned int>(a.pass2_count) + 63U) / 64U;
    mortal_finish_pass2_kernel<<<blks, 64U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "mortal finish_pass2 launch");
}

}  // namespace hydra3::ext::mortal_detail
