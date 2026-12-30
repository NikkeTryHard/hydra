#pragma once

#include "bwd_kernel_args_detail.cuh"
#include "edit_scorer_bwd_detail.cuh"

namespace hydra3::v72 {

void launch_silu_bias_bwd(
    const Bf16* pre,
    const Bf16* d_act,
    Bf16* d_pre_out,
    float* d_bias_f32_io,
    int rows,
    int cols,
    cudaStream_t stream
);
void ensure_edit_scorer_fused_smem_carveout(int dev, cudaStream_t stream) noexcept;
bool try_launch_b2_proj_bwd_scatter(const B2ProjBwdScatterArgs& a, cudaStream_t stream);
bool try_launch_read_opp_proj_bwd_scatter(const ReadOppProjBwdScatterArgs& a, cudaStream_t stream);
void launch_v72_small_out_proj_bwd_kernel_impl(
    int kN,
    int kVec,
    const SmallOutProjBwdArgs& a,
    unsigned int gx,
    unsigned int gy,
    cudaStream_t stream
);

template <int kN, int kVec>
[[nodiscard]] inline bool try_launch_small_out_proj_bwd(
    const SmallOutProjBwdArgs& a,
    cudaStream_t stream
) {
    if (!gh200::v72_use_gh200_opt()) {
        return false;
    }
    if (a.rows <= 0) {
        return true;
    }
    const bool do_dx = (a.dx_bf16_io != nullptr);
    if ((a.width & 7) != 0 || a.width <= 0 || a.width > 1024 || a.dy_f32 == nullptr ||
        a.x_bf16 == nullptr || a.dw_f32_io == nullptr || !al16_bwd(a.x_bf16) ||
        (do_dx && (a.w_bf16 == nullptr || !al16_bwd(a.w_bf16) || !al16_bwd(a.dx_bf16_io)))) {
        return false;
    }
    constexpr int kRowsPerCta = kVec;
    const unsigned int gy = static_cast<unsigned int>((a.width + 127) / 128);
    const unsigned int raw_gx = static_cast<unsigned int>((a.rows + kRowsPerCta - 1) / kRowsPerCta);
    const unsigned int gx = (raw_gx < 256U) ? raw_gx : 256U;
    launch_v72_small_out_proj_bwd_kernel_impl(kN, kVec, a, gx, gy, stream);
    detail::ck_cuda(cudaGetLastError(), "v72_small_out_proj_bwd");
    return true;
}

__global__ void v72_relu_bf16_bwd_kernel(
    const Bf16* __restrict__ pre,
    const Bf16* __restrict__ d_act,
    Bf16* __restrict__ d_pre_out,
    Sz numel
);
__global__ void v72_add_bias_bf16_kernel(
    const Bf16* x,
    const Bf16* bias,
    Bf16* out,
    int rows,
    int cols
);
__global__ void v72_silu_bias_bwd_kernel(
    const Bf16* pre,
    const Bf16* d_act,
    Bf16* d_pre_out,
    float* d_bias_f32_io,
    int rows,
    int cols
);
__global__ void v72_reduce_bias_f32_kernel(const float* dy, float* db_f32_io, int rows, int cols);
__global__ void v72_stem_pos_bwd_kernel(
    const Bf16* __restrict__ d_stem_pre,
    float* __restrict__ d_pos_emb_f32,
    int batch,
    int width
);
__global__ void v72_stem_pos_bwd_scalar_kernel(
    const Bf16* __restrict__ d_stem_pre,
    float* __restrict__ d_pos_emb_f32,
    int batch,
    int width
);
__global__ void v72_b1_active_scale_kernel(
    const float* row_sums,
    int batch,
    float b1_weight,
    float* scale_rescale2_out
);
__global__ void v72_b1_kl_loss_kernel(
    const float* probs,
    const float* targets,
    const float* row_sums,
    float* loss_out,
    float loss_scale,
    Sz n_elems,
    const float* b1_scale_dev
);
__global__ void v72_b1_bilinear_bwd_kernel(
    const float* d_logits,
    const float* seat_p,
    const float* tile_p,
    float* d_seat_p_out,
    float* d_tile_p_out,
    float* d_b1_bias_io,
    int batch,
    const float* b1_rescale_dev_opt
);
__global__ void v72_b1_unpack_dtiles37_kernel(
    const float* d_tile_p,
    float* dt34_out,
    float* dt3_out,
    int batch
);
__global__ void v72_b1_scatter_tokens_kernel(
    const Bf16* d_zones,
    const Bf16* d_red5,
    float* d_encoded_f32_io,
    int batch,
    int width
);
__global__ void v72_b2_untranspose_bwd_kernel(
    const float* d_out,
    float* d_b34_3_out,
    float* d_bias3_io,
    int batch
);
__global__ void v72_b1_regather_tokens_kernel(
    const Bf16* __restrict__ encoded,
    Bf16* __restrict__ zones_out,
    Bf16* __restrict__ red5_out,
    int batch,
    int width
);
__global__ void v72_b1_bilinear_bwd_fused_bf16_kernel(B1BilinearBwdFusedArgs a);
__global__ void v72_b1_regather_tokens_vec8_kernel(
    const Bf16* __restrict__ encoded,
    Bf16* __restrict__ zones_out,
    Bf16* __restrict__ red5_out,
    int batch,
    int width
);
__global__ void v72_b1_scatter_all_gh200_kernel(B1ScatterAllArgs a);
__global__ void v72_dist_q_active_scales_kernel(DistQActiveScalesArgs a);
__global__ void v72_dist_q_finalize_scales_kernel(DistQActiveScalesArgs a);
__global__ void v72_dist_q_rank4_loss_bwd_kernel(DistQRank4BwdArgs a);
__global__ void v72_dist_q_rank4_opp_ce_bwd_kernel(DistQRank4OppBwdArgs a);
__global__ void v72_add_f32_inplace_kernel(float* dst_io, const float* src, int n);
__global__ void v72_reduce_loop_emb_bwd_kernel(
    const Bf16* d_in,
    float* d_loop_emb_io,
    int rows,
    int width
);
__global__ void v72_scatter_store_slices_kernel(
    int batch,
    int width,
    const Bf16* __restrict__ d_tiles,
    const Bf16* __restrict__ d_seats,
    const Bf16* __restrict__ d_glob,
    float* __restrict__ d_encoded_f32_out,
    const Bf16* __restrict__ d_hero_opt
);
__global__ void v72_cand_direct_bwd_kernel(CandDirectBwdArgs a);
__global__ void v72_bwd_extract_hero_seat_kernel(
    const Bf16* seats,
    Bf16* hero_out,
    int batch,
    int width
);
__global__ void v72_scatter_hero_seat_grad_kernel(
    const Bf16* d_hero_bf16,
    float* d_encoded_f32_io,
    int batch,
    int width
);
__global__ void v72_bwd_extract_opp_seats_kernel(
    const Bf16* seats,
    Bf16* opp_out,
    int batch,
    int width
);
__global__ void v72_scatter_opp_seats_grad_kernel(
    const Bf16* d_opp_bf16,
    float* d_encoded_f32_io,
    int batch,
    int width
);
__global__ void v72_hlgauss_soft_blend_loss_bwd_kernel(HlGaussSoftBlendBwdArgs a);
__global__ void v72_cand_target_weight_sum_kernel(
    const float* __restrict__ mask,
    int total_cands,
    float* __restrict__ w_sum_out
);
__global__ void v72_cand_target_loss_bwd_kernel(CandTargetLossBwdArgs a);
__global__ void v72_reading_count_active_kernel(
    const float* __restrict__ opp_targets,
    int opp_rows,
    const float* __restrict__ tile_targets,
    int tile_rows,
    int* __restrict__ out2
);
__global__ void v72_reading_opp_loss_bwd_kernel(ReadingOppLossBwdArgs a);
__global__ void v72_reading_tile_loss_bwd_kernel(ReadingTileLossBwdArgs a);
__global__ void v72_edit_scorer_bwd_fused_bf16_kernel(EditScorerBwdFusedBf16Args a);
__global__ void v72_b2_proj_bwd_scatter_kernel(B2ProjBwdScatterArgs a);
__global__ void v72_read_opp_proj_bwd_scatter_kernel(ReadOppProjBwdScatterArgs a);

}  // namespace hydra3::v72
