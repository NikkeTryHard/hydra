// Four-seat self-play RL AIVAT sync-reset and step-delta kernels and API.
#include <cuda_runtime.h>

#include <cstdint>

#include "../aivat_launch.hpp"
#include "../fast_state.hpp"
#include "api_util.cuh"
#include "config_detail.cuh"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"

namespace mahcu::aivat_detail {
namespace {

// ADR-V72-038 VR-2: 4-Seat Self-Play RL AIVAT Helpers + Zero-Bias Imaginary-Deal
// Inter-Kyoku Reshuffle Kernels (ALL STACK: 0!)

__device__ __forceinline__ float aivat_rl_chan_scale_dev(int c) noexcept {
    if (c == kAivatUra7d || c == kAivatOwnTsumo7d || c == kAivatOppTsumo7d ||
        c == kAivatOwnForcedDi || c == kAivatOppForcedToSelf || c == kAivatOppForcedToOther ||
        c == kAivatOwnDrawnDanger || c == kAivatOppDrawnChance) {
        return 1.0F / 120.0F;
    }
    return 1.0F;
}

struct AivatRlSyncResetArgs {
    fast::DeviceBatch batch;
    AivatLaneState* states_4b;
    const u8* mask_b_opt;
};

__global__ void __launch_bounds__(256, 4) aivat_rl_sync_reset_lanes_kernel(AivatRlSyncResetArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.batch.games) {
        return;
    }
    if (a.mask_b_opt != nullptr && a.mask_b_opt[g] == 0U) {
        return;
    }
    const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    const fast::ColdMeta& cm = a.batch.cold[g];
    const u32 deal_key = (cm.deal << 8U) | (static_cast<u32>(cm.round) & 0xFFU);
    const u32 draw_key = ((cm.deal & 0xFFFFU) << 16U) | (rp & 0xFFFFU);
    const u8 n_kan_doras = static_cast<u8>((rp >> 24U) & 7U);
    const std::size_t games_u = static_cast<std::size_t>(a.batch.games);
    const std::size_t g_u = static_cast<std::size_t>(g);
#pragma unroll
    for (int s = 0; s < kPlayers; ++s) {
        AivatLaneState& av = a.states_4b[static_cast<std::size_t>(s) * games_u + g_u];
#pragma unroll
        for (int c = 0; c < kAivatChannels; ++c) {
            av.accum[c] = 0.0F;
        }
        av.last_deal_key = deal_key;
        av.last_draw_key = draw_key;
        av.last_ura_deal_key = 0xFFFFFFFFU;
        av.last_n_kan_doras = n_kan_doras;
        av.hero_seat = static_cast<u8>(s);
        av.pad0 = 0U;
        av.pad1 = 0U;
    }
}

struct AivatRlExtractStepArgs {
    AivatLaneState* states_4b;
    const float* w_lag20_opt;
    float* delta_ch_b4x20_out;
    float* cv4_b4_io;
    const u8* valid_b_opt;
    int games;
    int delta_stride;
};

__global__ void __launch_bounds__(256, 4) aivat_rl_extract_step_delta_kernel(
    AivatRlExtractStepArgs a
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (tid >= a.games * kPlayers) {
        return;
    }
    const int g = tid >> 2;
    const int s = tid & 3;
    const std::size_t games_u = static_cast<std::size_t>(a.games);
    const std::size_t gs_idx = static_cast<std::size_t>(g) * static_cast<std::size_t>(kPlayers) +
        static_cast<std::size_t>(s);
    AivatLaneState& av =
        a.states_4b[static_cast<std::size_t>(s) * games_u + static_cast<std::size_t>(g)];
    const bool valid = (a.valid_b_opt == nullptr) || (a.valid_b_opt[g] != 0U);
    const int stride = (a.delta_stride >= kAivatChannels) ? a.delta_stride : kAivatChannels;
    float* const dst_ch = (a.delta_ch_b4x20_out != nullptr)
        ? (a.delta_ch_b4x20_out + gs_idx * static_cast<std::size_t>(stride))
        : nullptr;
    float cv = 0.0F;
#pragma unroll
    for (int c = 0; c < kAivatChannels; ++c) {
        const float raw = av.accum[c];
        av.accum[c] = 0.0F;
        const float scaled = valid ? (raw * aivat_rl_chan_scale_dev(c)) : 0.0F;
        if (dst_ch != nullptr) {
            dst_ch[c] = scaled;
        }
        if (valid && a.w_lag20_opt != nullptr) {
            cv += a.w_lag20_opt[c] * scaled;
        }
    }
    if (dst_ch != nullptr) {
        for (int c = kAivatChannels; c < stride; ++c) {
            dst_ch[c] = 0.0F;
        }
    }
    if (valid && a.w_lag20_opt != nullptr && a.cv4_b4_io != nullptr) {
        a.cv4_b4_io[gs_idx] += cv;
    }
}

}  // namespace
}  // namespace mahcu::aivat_detail

namespace mahcu {

void aivat_rl_sync_reset_lanes_async(
    const CudaBatch& batch,
    AivatLaneState* d_states_4b,
    const std::uint8_t* d_mask_b_opt,
    void* cuda_stream
) {
    fast::DeviceBatch fb{};
    Tables tables{};
    batch.get_fast_device_handles(&fb, &tables);
    const unsigned int blocks = (static_cast<unsigned int>(fb.games) + 255U) / 256U;
    if (blocks == 0U || d_states_4b == nullptr) {
        return;
    }
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    aivat_detail::aivat_rl_sync_reset_lanes_kernel<<<blocks, 256U, 0U, stream>>>(
        {fb, d_states_4b, d_mask_b_opt}
    );
    check_aivat_launch("aivat_rl_sync_reset_lanes_kernel");
}

void aivat_rl_extract_step_delta_async(const AivatRlExtractStepDesc& desc, void* cuda_stream) {
    if (desc.games <= 0 || desc.d_states_4b == nullptr) {
        return;
    }
    const unsigned int total =
        static_cast<unsigned int>(desc.games) * static_cast<unsigned int>(kPlayers);
    const unsigned int blocks = (total + 255U) / 256U;
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    aivat_detail::aivat_rl_extract_step_delta_kernel<<<blocks, 256U, 0U, stream>>>({
        desc.d_states_4b,
        desc.d_w_lag20_opt,
        desc.d_delta_ch_b4x20_out,
        desc.d_cv4_b4_io,
        desc.d_valid_b_opt,
        desc.games,
        desc.delta_stride,
    });
    check_aivat_launch("aivat_rl_extract_step_delta_kernel");
}

}  // namespace mahcu
