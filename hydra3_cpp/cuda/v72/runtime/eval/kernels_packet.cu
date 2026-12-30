#include "v72_eval_detail.cuh"

namespace hydra3::v72 {

__global__ void __launch_bounds__(256, 4) v72_eval_gather_hydra_tok_kernel(EvalGatherTokArgs a) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= a.padded_n) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    if (slot >= a.active_n) {
        if (a.tok72_compact != nullptr) {
            constexpr Sz kTok72U4 = static_cast<Sz>(kV72PublicWireFloats) / 8U;
            auto* dst =
                reinterpret_cast<uint4*>(a.tok72_compact) + static_cast<Sz>(slot) * kTok72U4;
            const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
            for (Sz i = static_cast<Sz>(tid); i < kTok72U4; i += 256U) {
                dst[i] = z4;
            }
        }
        if (a.tok_ext_compact != nullptr) {
            constexpr Sz kExtU4 = static_cast<Sz>(kV72SeqLen * kV73TokExtCols) / 8U;
            auto* dst =
                reinterpret_cast<uint4*>(a.tok_ext_compact) + static_cast<Sz>(slot) * kExtU4;
            const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
            for (Sz i = static_cast<Sz>(tid); i < kExtU4; i += 256U) {
                dst[i] = z4;
            }
        }
        if (a.event_lens_compact != nullptr && tid == 0) {
            a.event_lens_compact[slot] = 0;
        }
        if (a.slot_rng_keys_compact != nullptr && tid == 0) {
            a.slot_rng_keys_compact[slot] = 0ULL;
        }
        if (a.slot_rng_steps_compact != nullptr && tid == 0) {
            a.slot_rng_steps_compact[slot] = 0U;
        }
        return;
    }
    const int g = a.active_lanes[slot];
    if (a.tok71_f32_compact != nullptr) {
        constexpr Sz kTok71Elems = 39U * 64U;
        const std::uint16_t* src = a.tok71_bf16 + static_cast<Sz>(g) * kTok71Elems;
        float* dst = a.tok71_f32_compact + static_cast<Sz>(slot) * kTok71Elems;
        for (Sz i = static_cast<Sz>(tid) * 8U; i < kTok71Elems; i += 256U * 8U) {
            const uint4 u = *reinterpret_cast<const uint4*>(src + i);
            __nv_bfloat162 b0, b1, b2, b3;
            *reinterpret_cast<U32*>(&b0) = u.x;
            *reinterpret_cast<U32*>(&b1) = u.y;
            *reinterpret_cast<U32*>(&b2) = u.z;
            *reinterpret_cast<U32*>(&b3) = u.w;
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            const float2 f2 = __bfloat1622float2(b2);
            const float2 f3 = __bfloat1622float2(b3);
            *reinterpret_cast<float4*>(dst + i) = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(dst + i + 4U) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
    }
    if (a.tok72_compact != nullptr) {
        constexpr Sz kTok72U4 = static_cast<Sz>(kV72PublicWireFloats) / 8U;
        const auto* src =
            reinterpret_cast<const uint4*>(a.tok72_bf16) + static_cast<Sz>(g) * kTok72U4;
        auto* dst = reinterpret_cast<uint4*>(a.tok72_compact) + static_cast<Sz>(slot) * kTok72U4;
        for (Sz i = static_cast<Sz>(tid); i < kTok72U4; i += 256U) {
            dst[i] = src[i];
        }
    }
    if (a.tok_ext_compact != nullptr && a.tok_ext_bf16 != nullptr) {
        constexpr Sz kExtU4 = static_cast<Sz>(kV72SeqLen * kV73TokExtCols) / 8U;
        const auto* src =
            reinterpret_cast<const uint4*>(a.tok_ext_bf16) + static_cast<Sz>(g) * kExtU4;
        auto* dst = reinterpret_cast<uint4*>(a.tok_ext_compact) + static_cast<Sz>(slot) * kExtU4;
        for (Sz i = static_cast<Sz>(tid); i < kExtU4; i += 256U) {
            dst[i] = src[i];
        }
    }
    if (a.events_compact != nullptr) {
        const int max_ev = (a.max_events > 0) ? a.max_events : kV72MaxEvents;
        const Sz ev_s = static_cast<Sz>(max_ev);
        for (int i = tid; i < max_ev; i += 256) {
            a.events_compact[static_cast<Sz>(slot) * ev_s + static_cast<Sz>(i)] =
                a.events_u32[static_cast<Sz>(g) * ev_s + static_cast<Sz>(i)];
        }
    }
    if (a.event_lens_compact != nullptr && tid == 0) {
        a.event_lens_compact[slot] = a.event_lens[g];
    }
    if (a.slot_rng_keys_compact != nullptr && a.lane_rng_keys != nullptr && tid == 0) {
        a.slot_rng_keys_compact[slot] = a.lane_rng_keys[g];
    }
    if (a.slot_rng_steps_compact != nullptr && a.fast_hot != nullptr && tid == 0) {
        a.slot_rng_steps_compact[slot] =
            a.fast_hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kStepCount)];
    }
}

__global__ void __launch_bounds__(256, 4) v72_eval_scatter_actions_kernel(
    const int* active_lanes,
    const std::int32_t* compact_act,
    std::int32_t* full_act,
    std::int32_t* full_act_mirror,
    int active_n
) {
    const int slot = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (slot < active_n) {
        const int g = active_lanes[slot];
        const std::int32_t act = compact_act[slot];
        full_act[g] = act;
        if (full_act_mirror != nullptr) {
            full_act_mirror[g] = act;
        }
    }
}

}  // namespace hydra3::v72
