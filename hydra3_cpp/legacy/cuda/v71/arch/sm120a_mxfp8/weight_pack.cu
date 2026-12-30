#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/arch/sm120a_mxfp8.cuh"
#include "hydra3/v71/model.hpp"

namespace hydra3::v71 {

V71Mxfp8WeightPack::V71Mxfp8WeightPack(V71ModelConfig cfg) : cfg_(cfg) {
    cfg_.validate();
    if ((cfg_.width % kV71Mxfp8BlockSize) != 0 || (cfg_.ff % kV71Mxfp8BlockSize) != 0) {
        throw std::invalid_argument("V71Mxfp8WeightPack requires width and ff divisible by 32");
    }

    const auto d = static_cast<std::size_t>(cfg_.depth);
    const auto w = static_cast<std::size_t>(cfg_.width);
    const auto f = static_cast<std::size_t>(cfg_.ff);
    const std::size_t w_sf = w / static_cast<std::size_t>(kV71Mxfp8BlockSize);
    const std::size_t f_sf = f / static_cast<std::size_t>(kV71Mxfp8BlockSize);

    struct BlockOffsets {
        std::size_t qgkv_e4m3 = 0U;
        std::size_t qgkv_sf = 0U;
        std::size_t attn_out_e4m3 = 0U;
        std::size_t attn_out_sf = 0U;
        std::size_t ff0_e4m3 = 0U;
        std::size_t ff0_sf = 0U;
        std::size_t ff2_e4m3 = 0U;
        std::size_t ff2_sf = 0U;
    };

    ArenaPlanner planner;
    std::vector<BlockOffsets> offsets(d);
    for (std::size_t l = 0U; l < d; ++l) {
        auto& o = offsets[l];
        o.qgkv_e4m3 = planner.reserve<std::uint8_t>(4U * w * w, 128U);
        o.qgkv_sf = planner.reserve<std::uint8_t>(4U * w * w_sf, 128U);
        o.attn_out_e4m3 = planner.reserve<std::uint8_t>(w * w, 128U);
        o.attn_out_sf = planner.reserve<std::uint8_t>(w * w_sf, 128U);
        o.ff0_e4m3 = planner.reserve<std::uint8_t>(f * w, 128U);
        o.ff0_sf = planner.reserve<std::uint8_t>(f * w_sf, 128U);
        o.ff2_e4m3 = planner.reserve<std::uint8_t>(w * f, 128U);
        o.ff2_sf = planner.reserve<std::uint8_t>(w * f_sf, 128U);
    }

    arena_.allocate(planner.total_bytes(256U));
    blocks_.resize(d);
    for (std::size_t l = 0U; l < d; ++l) {
        const auto& o = offsets[l];
        auto& b = blocks_[l];
        b.qgkv_e4m3 = arena_.at<std::uint8_t>(o.qgkv_e4m3);
        b.qgkv_sf = arena_.at<std::uint8_t>(o.qgkv_sf);
        b.attn_out_e4m3 = arena_.at<std::uint8_t>(o.attn_out_e4m3);
        b.attn_out_sf = arena_.at<std::uint8_t>(o.attn_out_sf);
        b.ff0_e4m3 = arena_.at<std::uint8_t>(o.ff0_e4m3);
        b.ff0_sf = arena_.at<std::uint8_t>(o.ff0_sf);
        b.ff2_e4m3 = arena_.at<std::uint8_t>(o.ff2_e4m3);
        b.ff2_sf = arena_.at<std::uint8_t>(o.ff2_sf);
    }
}

void V71Mxfp8WeightPack::sync_from_params(const V71PolicyParams& params, cudaStream_t stream) {
    const V71ModelConfig& pcfg = params.config();
    if (pcfg.width != cfg_.width || pcfg.depth != cfg_.depth || pcfg.ff != cfg_.ff) {
        throw std::invalid_argument("V71Mxfp8WeightPack::sync_from_params config mismatch");
    }
    const V71ParamIds& ids = params.ids();
    const int w = cfg_.width;
    const int f = cfg_.ff;
    for (int l = 0; l < cfg_.depth; ++l) {
        const auto idx = static_cast<std::size_t>(l);
        const auto& b_ids = ids.blocks[idx];
        const auto& dst = blocks_[idx];
        kernels::launch_v71_quant_f32_to_ue8m0_1x32(
            {4 * w, w},
            {params.f32_ptr(b_ids.qgkv_w), dst.qgkv_e4m3, dst.qgkv_sf},
            stream
        );
        kernels::launch_v71_quant_f32_to_ue8m0_1x32(
            {w, w},
            {params.f32_ptr(b_ids.attn_out_w), dst.attn_out_e4m3, dst.attn_out_sf},
            stream
        );
        kernels::launch_v71_quant_f32_to_ue8m0_1x32(
            {f, w},
            {params.f32_ptr(b_ids.ff0_w), dst.ff0_e4m3, dst.ff0_sf},
            stream
        );
        kernels::launch_v71_quant_f32_to_ue8m0_1x32(
            {w, f},
            {params.f32_ptr(b_ids.ff2_w), dst.ff2_e4m3, dst.ff2_sf},
            stream
        );
    }
}

V71Mxfp8EncoderWorkspace::V71Mxfp8EncoderWorkspace(V71ModelConfig cfg_in, int max_batch_in)
    : cfg(cfg_in), max_batch(max_batch_in) {
    cfg.validate();
    if (max_batch <= 0) {
        throw std::invalid_argument("V71Mxfp8EncoderWorkspace max_batch must be positive");
    }
    if ((cfg.width % kV71Mxfp8BlockSize) != 0 || (cfg.ff % kV71Mxfp8BlockSize) != 0) {
        throw std::invalid_argument(
            "V71Mxfp8EncoderWorkspace requires width and ff divisible by 32"
        );
    }

    const std::size_t max_rows =
        static_cast<std::size_t>(max_batch) * static_cast<std::size_t>(kTokenCount);
    const auto w = static_cast<std::size_t>(cfg.width);
    const auto f = static_cast<std::size_t>(cfg.ff);
    const auto d = static_cast<std::size_t>(cfg.depth);
    const std::size_t max_k = std::max(w, f);
    const std::size_t max_n = std::max(4U * w, f);
    const std::size_t max_k_sf = max_k / static_cast<std::size_t>(kV71Mxfp8BlockSize);

    ArenaPlanner planner;
    const std::size_t o_act_e4m3 = planner.reserve<std::uint8_t>(max_rows * max_k, 128U);
    const std::size_t o_act_sf = planner.reserve<std::uint8_t>(max_rows * max_k_sf, 128U);
    const std::size_t o_gemm_bf16 = planner.reserve<__nv_bfloat16>(max_rows * max_n, 128U);
    const std::size_t o_bias_ff0 = planner.reserve<__nv_bfloat16>(d * f, 128U);

    arena.allocate(planner.total_bytes(256U));
    act_e4m3 = arena.at<std::uint8_t>(o_act_e4m3);
    act_sf = arena.at<std::uint8_t>(o_act_sf);
    gemm_out_bf16 = arena.at<__nv_bfloat16>(o_gemm_bf16);
    bias_ff0_bf16 = arena.at<__nv_bfloat16>(o_bias_ff0);
}

}  // namespace hydra3::v71
