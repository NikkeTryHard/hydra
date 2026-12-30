// Opt-in VR-3 AIVAT-28 lane-key sync reset and Vgrp evaluation kernels and API.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#include "../aivat_launch.hpp"
#include "../fast_state.hpp"
#include "api_util.cuh"
#include "basic_detail.cuh"
#include "config_detail.cuh"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "v28_basic_detail.cuh"
#include "v28_mlp_detail.cuh"

namespace mahcu::aivat_detail {
namespace {

struct AivatV28SyncResetArgs {
    fast::DeviceBatch batch;
    AivatV28LaneKey* lane_keys;
    const u8* mask_b_opt;
};

__global__ void __launch_bounds__(256, 4) aivat_v28_sync_reset_lanes_kernel(
    AivatV28SyncResetArgs a
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.batch.games) {
        return;
    }
    if (a.mask_b_opt != nullptr && a.mask_b_opt[g] == 0U) {
        return;
    }
    const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    const fast::ColdMeta& cm = a.batch.cold[g];
    AivatV28LaneKey k{};
    k.last_deal_key = (cm.deal << 8U) | (static_cast<u32>(cm.round) & 0xFFU);
    k.last_draw_key = ((cm.deal & 0xFFFFU) << 16U) | (rp & 0xFFFFU);
    a.lane_keys[g] = k;
}

// Opt-in VR-3 AIVAT-28 extra-8 kernel (1 warp/game, <= 10 params via struct, STACK: 0).
// Computes exact zero-mean Red5 / SafeDraw / SujiSafeDraw / DoraKeep / UkeireImp / WaitWidth /
// DealUkeire / VgrpShift channels without touching legacy 20-channel AivatLaneState.

struct AivatV28EvalVgrpArgs {
    const float* MAHCU_RESTRICT d_vgrp_weights;
    const AivatV28VgrpQuery* MAHCU_RESTRICT d_queries;
    float* MAHCU_RESTRICT d_out_util4;
    float u4_per_seat[4][4];
    int count;
    int round_limit;
    int target_score;
    int sudden_death_rounds;
    u8 flags;
};

__global__ void __launch_bounds__(kBlockThreads, 2) aivat_v28_eval_vgrp_kernel(
    AivatV28EvalVgrpArgs a
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
    if (idx >= a.count) {
        return;
    }

    __shared__ AivatV28WarpSmem s_v28[kWarpsPerBlock];
    AivatV28WarpSmem& sw = s_v28[warp_in_blk];
    if (lane == 0) {
#pragma unroll
        for (int si = 0; si < kPlayers; ++si) {
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                sw.u4[si][ri] = a.u4_per_seat[si][ri];
            }
        }
    }
    __syncwarp();

    const AivatV28VgrpQuery& q = a.d_queries[idx];
    const Sc4 sc_pts{q.scores4_pts[0], q.scores4_pts[1], q.scores4_pts[2], q.scores4_pts[3]};
    const Sc4 iw_raw{
        static_cast<int>(q.init_wind4[0]),
        static_cast<int>(q.init_wind4[1]),
        static_cast<int>(q.init_wind4[2]),
        static_cast<int>(q.init_wind4[3])
    };
    const Sc4 iw = h3grp2_sanitize_iw_dev(iw_raw);

    float u0 = 0.0F;
    float u1 = 0.0F;
    float u2 = 0.0F;
    float u3 = 0.0F;
    eval_vgrp_state_warp(
        a.d_vgrp_weights,
        sc_pts,
        iw,
        q.dealer & 3,
        q.round,
        q.honba,
        q.kyotaku,
        q.is_post_kyoku != 0U,
        q.dealer_continues != 0U,
        a.round_limit,
        a.target_score,
        a.sudden_death_rounds,
        a.flags,
        true,
        sw,
        lane,
        u0,
        u1,
        u2,
        u3
    );
    if (lane == 0) {
        float* const dst = a.d_out_util4 + static_cast<std::size_t>(idx) * 4U;
        dst[0] = u0;
        dst[1] = u1;
        dst[2] = u2;
        dst[3] = u3;
    }
}

}  // namespace
}  // namespace mahcu::aivat_detail

namespace mahcu {

void aivat_v28_sync_reset_lanes_async(
    const CudaBatch& batch,
    AivatV28LaneKey* d_lane_keys,
    const std::uint8_t* d_mask_b_opt,
    void* cuda_stream
) {
    if (d_lane_keys == nullptr) {
        return;
    }
    fast::DeviceBatch fb{};
    Tables tables{};
    batch.get_fast_device_handles(&fb, &tables);
    const unsigned int blocks = (static_cast<unsigned int>(fb.games) + 255U) / 256U;
    if (blocks == 0U) {
        return;
    }
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    aivat_detail::aivat_v28_sync_reset_lanes_kernel<<<blocks, 256U, 0U, stream>>>(
        {fb, d_lane_keys, d_mask_b_opt}
    );
    check_aivat_launch("aivat_v28_sync_reset_lanes_kernel");
}

void aivat_v28_eval_vgrp_batch_async(
    const AivatV28Config& config,
    const AivatV28VgrpQuery* d_queries,
    int count,
    float* d_out_util4,
    void* cuda_stream
) {
    if (count <= 0 || d_queries == nullptr || d_out_util4 == nullptr) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(count) +
                                 static_cast<unsigned int>(aivat_detail::kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(aivat_detail::kWarpsPerBlock);
    aivat_detail::AivatV28EvalVgrpArgs kargs{};
    kargs.d_vgrp_weights =
        (config.vgrp_weights != nullptr) ? config.vgrp_weights->device_ptr() : nullptr;
    kargs.d_queries = d_queries;
    kargs.d_out_util4 = d_out_util4;
    std::memcpy(kargs.u4_per_seat, config.u4_per_seat, sizeof(kargs.u4_per_seat));
    kargs.count = count;
    kargs.round_limit = (config.round_limit >= 0) ? config.round_limit : 0;
    kargs.target_score = config.target_score;
    kargs.sudden_death_rounds = (config.sudden_death_rounds >= 0) ? config.sudden_death_rounds : 0;
    kargs.flags = static_cast<u8>(
        (config.use_red_fives ? aivat_detail::kV28FlagUseRed : 0U) |
        (config.west_round_enabled ? aivat_detail::kV28FlagWestRound : 0U) |
        (config.agariyame_enabled ? aivat_detail::kV28FlagAgariyame : 0U) |
        (config.tobi_enabled ? aivat_detail::kV28FlagTobi : 0U)
    );
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    aivat_detail::aivat_v28_eval_vgrp_kernel<<<blocks, aivat_detail::kBlockThreads, 0U, stream>>>(
        kargs
    );
    check_aivat_launch("aivat_v28_eval_vgrp_kernel");
}

}  // namespace mahcu
