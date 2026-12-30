#pragma once

#include <cuda_runtime.h>

#include "hydra3/v72/arch/gh200_opt.hpp"

namespace hydra3::v72::gh200::block_ops_launch_detail {

inline bool set_carveout_attrs(const void* const* fns, int n, int pct) noexcept {
    bool ok = true;
    constexpr auto kAttr = cudaFuncAttributePreferredSharedMemoryCarveout;
    for (int i = 0; i < n; ++i) {
        if (cudaFuncSetAttribute(fns[i], kAttr, pct) != cudaSuccess) {
            (void)cudaGetLastError();
            ok = false;
        }
    }
    return ok;
}

bool launch_fwd_w256(
    int num_sources,
    unsigned int blocks,
    bool has_extras,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
);

bool launch_fwd_w384(
    int num_sources,
    unsigned int blocks,
    bool has_extras,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
);

bool launch_fwd_generic(
    int num_sources,
    bool w384,
    unsigned int blocks,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
);

bool launch_bwd_bf16_w256(
    int num_sources,
    unsigned int blocks,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
);

bool launch_bwd_bf16_w384(
    int num_sources,
    unsigned int blocks,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
);

bool launch_bwd_bf16_generic(
    int num_sources,
    bool w384,
    unsigned int blocks,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
);

void ensure_ar_bwd_w256_smem_gh200(cudaStream_t stream) noexcept;

void ensure_ar_bwd_w384_smem_gh200(cudaStream_t stream) noexcept;

bool launch_ar_bwd_w256(
    int num_sources,
    unsigned int blocks,
    bool has_le,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormBwdGh200Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
);

bool launch_ar_bwd_w384(
    int num_sources,
    unsigned int blocks,
    bool has_le,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormBwdGh200Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
);

}  // namespace hydra3::v72::gh200::block_ops_launch_detail
