#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/arch/gh200_opt.hpp"

namespace hydra3::v72::gh200 {
namespace {

using U32 = std::uint32_t;

inline void check_cuda(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

__global__ void __launch_bounds__(256, 4) v72_gh200_pack_pair_offsets_kernel(
    RlPairPackOffsetsGh200Config cfg,
    RlPairPackOffsetsGh200Views v
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= 2 * cfg.batch) {
        return;
    }
    if (idx < cfg.batch) {
        v.out_offsets[idx] = v.offsets0[idx];
    } else {
        v.out_offsets[idx] = v.offsets1[idx - cfg.batch] + cfg.tc0;
    }
}

__global__ void __launch_bounds__(256, 4) v72_gh200_pack_pair_cands_kernel(
    RlPairPackCandsGh200Config cfg,
    RlPairPackCandsGh200Views v
) {
    const U32 idx = static_cast<U32>(blockIdx.x) * 256U + static_cast<U32>(threadIdx.x);
    const U32 total = cfg.tc0 + cfg.tc1;
    if (idx >= total) {
        return;
    }
    const bool second = (idx >= cfg.tc0);
    const U32 sidx = second ? (idx - cfg.tc0) : idx;

    if (v.desc_out != nullptr) {
        const auto* src = reinterpret_cast<const uint4*>(second ? v.desc1 : v.desc0);
        reinterpret_cast<uint4*>(v.desc_out)[idx] = src[sidx];
    }
    if (v.old_out != nullptr) {
        v.old_out[idx] = (second ? v.old1 : v.old0)[sidx];
    }
    if (v.ema_out != nullptr) {
        v.ema_out[idx] = (second ? v.ema1 : v.ema0)[sidx];
    }
    if (v.bc_out != nullptr) {
        v.bc_out[idx] = (second ? v.bc1 : v.bc0)[sidx];
    }
    if (v.qpriv_out != nullptr) {
        v.qpriv_out[idx] = (second ? v.qpriv1 : v.qpriv0)[sidx];
    }
}

__global__ void __launch_bounds__(256, 4) v72_gh200_unpack_pair_f32_kernel(
    RlPairPackCandsGh200Config cfg,
    const float* src,
    float* dst0,
    float* dst1
) {
    const U32 idx = static_cast<U32>(blockIdx.x) * 256U + static_cast<U32>(threadIdx.x);
    const U32 total = cfg.tc0 + cfg.tc1;
    if (idx >= total) {
        return;
    }
    const float val = src[idx];
    if (idx < cfg.tc0) {
        dst0[idx] = val;
    } else {
        dst1[idx - cfg.tc0] = val;
    }
}

}  // namespace

void launch_v72_gh200_pack_pair_offsets(
    const RlPairPackOffsetsGh200Config& cfg,
    const RlPairPackOffsetsGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((2 * cfg.batch + 255) / 256);
    v72_gh200_pack_pair_offsets_kernel<<<blocks, 256U, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_gh200_pack_pair_offsets");
}

void launch_v72_gh200_pack_pair_cands(
    const RlPairPackCandsGh200Config& cfg,
    const RlPairPackCandsGh200Views& v,
    cudaStream_t stream
) {
    const U32 total = cfg.tc0 + cfg.tc1;
    if (total == 0U) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((total + 255U) / 256U);
    v72_gh200_pack_pair_cands_kernel<<<blocks, 256U, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_gh200_pack_pair_cands");
}

void launch_v72_gh200_unpack_pair_f32(
    const RlPairPackCandsGh200Config& cfg,
    const float* src,
    float* dst0,
    float* dst1,
    cudaStream_t stream
) {
    const U32 total = cfg.tc0 + cfg.tc1;
    if (total == 0U) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((total + 255U) / 256U);
    v72_gh200_unpack_pair_f32_kernel<<<blocks, 256U, 0U, stream>>>(cfg, src, dst0, dst1);
    check_cuda(cudaGetLastError(), "v72_gh200_unpack_pair_f32");
}

}  // namespace hydra3::v72::gh200
