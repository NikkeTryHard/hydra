#pragma once

#include "v72_bnet_detail.cuh"

namespace hydra3::v72 {
using namespace bnet_detail;

__global__ void v72_bnet_pool_enc_kernel(EncPoolArgs a);
__global__ void v72_bnet_sf_gather_kernel(BNetSfGatherArgs a);
__global__ void v72_bnet_sf_bilinear_fwd_kernel(BNetSfFwdArgs a);
__global__ void v72_bnet_sf_bilinear_bwd_kernel(BNetSfBwdArgs a);
__global__ void v72_bnet_build_prefix_kernel(BuildPrefixArgs a);
__global__ void v72_bnet_combine_tok_kernel(CombineTokArgs a);
__global__ void v72_bnet_causal_attn_fwd_kernel(BNetAttnArgs a);
__global__ void v72_bnet_causal_attn_bwd_kernel(BNetAttnBwdArgs a);
__global__ void v72_bnet_step_attn_kernel(BNetStepAttnArgs a);
__global__ void v72_bnet_combine_rmsnorm_fwd_kernel(BNetCombineRmsArgs a);
__global__ void v72_bnet_add_rmsnorm_fwd_kernel(BNetAddRmsArgs a);
__global__ void v72_bnet_set_sample_params_kernel(
    U64* d_seed,
    float* d_inv_temp,
    U64 seed,
    float inv_temp
);
__global__ void v72_bnet_loss_bwd_kernel(BNetLossArgs a);
__global__ void v72_bnet_sample_block_kernel(BNetSampleStepArgs a);
__global__ void v72_bnet_init_sample_ctx_kernel(
    const float* row_sums_4,
    float* sample_rem_row,
    Bf16* step_ctx_bf16,
    int num_worlds,
    bool broadcast_state
);
__global__ void v72_bnet_blk_pos_bwd_kernel(
    const Bf16* d_x0,
    float* d_blk_pos_io,
    int batch,
    int width
);
__global__ void v72_bnet_sum_blocks_bwd_kernel(
    const Bf16* d_x0,
    Bf16* d_cond_out,
    int batch,
    int width
);

}  // namespace hydra3::v72
