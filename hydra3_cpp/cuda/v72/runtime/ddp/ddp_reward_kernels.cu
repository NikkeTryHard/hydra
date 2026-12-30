#include "ddp_internal.cuh"

namespace hydra3::v72::ddp {

__device__ __forceinline__ int ddp_seat_rank(const mahcu::LaneRolloutMeta& m, int target) noexcept {
    const int st = m.scores[target];
    const int wt = static_cast<int>(m.init_wind[target]);
    int rk = 0;
    for (int p = 0; p < 4; ++p) {
        if (p != target &&
            (m.scores[p] > st || (m.scores[p] == st && static_cast<int>(m.init_wind[p]) < wt))) {
            ++rk;
        }
    }
    return rk;
}

__global__ void __launch_bounds__(256, 4) v72_ddp_stamp_lambda_kernel(DdpStampLambdaArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    int src_g = g;
    if (a.fork_src_lane != nullptr) {
        const int fi = (g < a.num_forks) ? g : (g - a.num_forks);
        src_g = a.fork_src_lane[fi];
        if (src_g < 0 || src_g >= a.src_games) {
            return;
        }
    }
    const int raw_lid = static_cast<int>(a.lane_lid[src_g]);
    const int lid = (raw_lid < 0) ? 0 : ((raw_lid > 4) ? 4 : raw_lid);
    const float lnorm = fminf(1.5F, fmaxf(0.0F, a.lane_lambda[src_g] * (1.0F / 12.0F)));
    const std::uint16_t one_u16 = __bfloat16_as_ushort(__float2bfloat16(1.0F));
    const std::uint16_t zero_u16 = __bfloat16_as_ushort(__float2bfloat16(0.0F));
    const std::uint16_t val_u16 = __bfloat16_as_ushort(__float2bfloat16(lnorm));

    if (a.tok_pub != nullptr) {
        std::uint16_t* r_pub = a.tok_pub +
            (static_cast<Sz>(g) * static_cast<Sz>(kV72SeqLen) + 38U) *
                static_cast<Sz>(kV72PublicWireWidth);
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            r_pub[81 + i] = zero_u16;
        }
        r_pub[81 + lid] = one_u16;
        r_pub[86] = val_u16;
    }
    if (a.tok_priv != nullptr) {
        std::uint16_t* r_priv = a.tok_priv +
            (static_cast<Sz>(g) * static_cast<Sz>(kV72SeqLen) + 38U) *
                static_cast<Sz>(kV72PrivWireWidth);
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            r_priv[81 + i] = zero_u16;
        }
        r_priv[81 + lid] = one_u16;
        r_priv[86] = val_u16;
    }
}

__global__ void __launch_bounds__(256, 4) v72_ddp_reward_delta4_kernel(DdpReward4Args a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const mahcu::LaneRolloutMeta& mp = a.pre[g];
    const mahcu::LaneRolloutMeta& mn = a.post[g];
    const int actor = static_cast<int>(mp.current_player) & 3;
    const bool valid = (mp.done == 0U);
    a.actor_seat_out[g] = static_cast<std::uint8_t>(actor);
    a.valid_out[g] = valid ? 1U : 0U;
    if (a.round_id_out != nullptr) {
        a.round_id_out[g] = static_cast<std::uint8_t>(mp.round >= 0 ? mp.round : 0);
    }

    const Sz base4 = static_cast<Sz>(g) * 4U;
    if (!valid) {
        a.term_done_out[g] = 0U;
        a.kyoku_done_out[g] = 0U;
        for (int p = 0; p < 4; ++p) {
            a.rewards4_out[base4 + static_cast<Sz>(p)] = 0.0F;
            a.ds4_pts_out[base4 + static_cast<Sz>(p)] = 0.0F;
            a.term_rank4_abs_out[base4 + static_cast<Sz>(p)] = 0U;
        }
        return;
    }

    const bool term = (mn.done != 0U);
    const bool kyoku_end =
        term || (mn.round != mp.round) || (mn.honba != mp.honba) || (mn.live_wall > mp.live_wall);
    a.term_done_out[g] = term ? 1U : 0U;
    a.kyoku_done_out[g] = kyoku_end ? 1U : 0U;
    const float lam = (a.lane_lambda != nullptr) ? a.lane_lambda[g] : a.uma_lambda;
    const V72PayoffVec pv = v72_payoff_vec(a.utility_mode, lam);
    int n_pos = 0;
    int n_neg = 0;
    float max_gain = 0.0F;
    for (int p = 0; p < 4; ++p) {
        const float ds_pts = static_cast<float>(mn.scores[p] - mp.scores[p]) * kV72ScoreUnitPts;
        a.ds4_pts_out[base4 + static_cast<Sz>(p)] = ds_pts;
        if (ds_pts > 0.0F) {
            ++n_pos;
            max_gain = fmaxf(max_gain, ds_pts);
        } else if (ds_pts < 0.0F) {
            ++n_neg;
        }
        const int rk = ddp_seat_rank(mn, p);
        a.term_rank4_abs_out[base4 + static_cast<Sz>(p)] = static_cast<std::uint8_t>(rk);
        if (term) {
            a.rewards4_out[base4 + static_cast<Sz>(p)] = pv.u[rk];
        } else {
            a.rewards4_out[base4 + static_cast<Sz>(p)] = (a.score_shaping_weight != 0.0F)
                ? (ds_pts * (1.0F / 25000.0F) * a.score_shaping_weight)
                : 0.0F;
        }
    }
    if (a.game_stats4_out != nullptr && kyoku_end) {
        atomicAdd(&a.game_stats4_out[1], 1U);
        if (term) {
            atomicAdd(&a.game_stats4_out[0], 1U);
        }
        if (n_neg == 1 && n_pos >= 1 && max_gain >= 1000.0F &&
            !(n_pos == 3 && max_gain == 1000.0F)) {
            atomicAdd(&a.game_stats4_out[2], 1U);
        } else if (n_pos == 1 && n_neg == 3 && max_gain != 3000.0F) {
            atomicAdd(&a.game_stats4_out[3], 1U);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_ddp_extract_cur_player_kernel(
    const mahcu::LaneRolloutMeta* meta,
    std::uint8_t* cur_player_out,
    int games
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= games) {
        return;
    }
    cur_player_out[g] = static_cast<std::uint8_t>(meta[g].current_player & 3);
}

__global__ void __launch_bounds__(256, 4) v72_ddp_scatter_cand_target_kernel(DdpCandTargetArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.batch) {
        return;
    }
    if (a.hero_mask != nullptr && a.hero_mask[g] == 0U) {
        return;
    }
    const float m = a.hlgauss_mask[g];
    if (!(m > 0.0F)) {
        return;
    }
    const int lc = static_cast<int>(a.lc[g]);
    const int ch = static_cast<int>(a.chosen_idx[g]);
    if (lc <= 0 || ch < 0 || ch >= lc) {
        return;
    }
    const U32 c = a.offsets[g] + static_cast<U32>(ch);
    const float h = a.hlgauss_tgt[g];
    a.cand_target_mask_out[c] = m;
    float* dst = a.cand_target_out + static_cast<Sz>(c) * static_cast<Sz>(kV73CandTargetDim);
    dst[0] = (h >= 1000.0F) ? 1.0F : 0.0F;
    dst[1] = (h >= 3900.0F) ? 1.0F : 0.0F;
    dst[2] = (h <= -2000.0F) ? 1.0F : 0.0F;
    dst[3] = fminf(3.0F, fmaxf(-3.0F, h * (1.0F / 8000.0F)));
}

__global__ void __launch_bounds__(256, 4) v72_ddp_mask_nonhero_dlogits_kernel(
    DdpMaskNonHeroArgs a
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games || a.hero_mask[g] != 0U) {
        return;
    }
    const U32 off = a.offsets[g];
    const int lc = static_cast<int>(a.lc[g]);
    for (int k = 0; k < lc; ++k) {
        a.d_logits_io[off + static_cast<U32>(k)] = 0.0F;
    }
}

cudaError_t launch_v72_ddp_scatter_cand_target(const DdpCandTargetArgs& a, cudaStream_t stream) {
    v72_ddp_scatter_cand_target_kernel<<<
        static_cast<unsigned int>((a.batch + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    return cudaGetLastError();
}

cudaError_t launch_v72_ddp_stamp_lambda(const DdpStampLambdaArgs& a, cudaStream_t stream) {
    v72_ddp_stamp_lambda_kernel<<<
        static_cast<unsigned int>((a.games + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    return cudaGetLastError();
}

cudaError_t launch_v72_ddp_reward_delta4(const DdpReward4Args& a, cudaStream_t stream) {
    v72_ddp_reward_delta4_kernel<<<
        static_cast<unsigned int>((a.games + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    return cudaGetLastError();
}

cudaError_t launch_v72_ddp_extract_cur_player(
    const mahcu::LaneRolloutMeta* meta,
    std::uint8_t* cur_player_out,
    int games,
    cudaStream_t stream
) {
    v72_ddp_extract_cur_player_kernel<<<
        static_cast<unsigned int>((games + 255) / 256),
        256U,
        0U,
        stream>>>(meta, cur_player_out, games);
    return cudaGetLastError();
}

cudaError_t launch_v72_ddp_mask_nonhero_dlogits(const DdpMaskNonHeroArgs& a, cudaStream_t stream) {
    v72_ddp_mask_nonhero_dlogits_kernel<<<
        static_cast<unsigned int>((a.games + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    return cudaGetLastError();
}

}  // namespace hydra3::v72::ddp
