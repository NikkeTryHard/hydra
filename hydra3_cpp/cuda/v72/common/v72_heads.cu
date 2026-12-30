#include <cmath>
#include <stdexcept>

#include "v72_heads_detail.cuh"

namespace hydra3::v72 {
using namespace heads_detail;

__global__ void v72_pma4_pool_fwd_kernel(Pma4V72Config cfg, Pma4V72FwdViews v);
__global__ void v72_pma4_pool_bwd_kernel(Pma4V72Config cfg, Pma4V72BwdViews v);
__global__ void v72_extract_slices_kernel(int batch, int width, SliceExtractV72Views v);
__global__ void v72_scatter_add_slices_kernel(int batch, int width, SliceScatterV72Views v);
__global__ void v72_rank4_ce_count_active_kernel(
    int batch,
    const std::uint8_t* targets,
    const float* soft_targets,
    unsigned int* active_cnt_out
);
__global__ void v72_rank4_ce_loss_bwd_kernel(
    Rank4CeV72Config cfg,
    const float* logits,
    const std::uint8_t* targets,
    const float* soft_targets,  // optional [B, 4, 4] probability distribution (sum <= 0 -> ignore)
    float* d_logits_out,
    float* d_loss_sum_out,
    const unsigned int* active_cnt_opt  // non-null => multi-CTA mode reading count, skipping bs==0
);
__global__ void v72_rank4_ce_loss_bwd_bs0_kernel(
    Rank4CeV72Config cfg,
    const float* logits,
    const std::uint8_t* targets,
    const float* soft_targets,
    float* d_logits_out,
    float* d_loss_sum_out
);
__global__ void v72_bce_count_active_kernel(
    const float* targets,
    int numel,
    unsigned int* active_cnt_out
);
__global__ void v72_bce_logits_loss_bwd_kernel(
    BceLogitsV72Config cfg,
    const float* logits,
    const float* targets,
    float* d_logits_out,
    float* d_loss_sum_out,
    const unsigned int* active_cnt_opt  // non-null => multi-CTA mode reading count, skipping idx==0
);
__global__ void v72_bce_logits_loss_bwd_idx0_kernel(
    BceLogitsV72Config cfg,
    const float* logits,
    const float* targets,
    float* d_logits_out,
    float* d_loss_sum_out
);
__global__ void v72_cand_mse_count_active_kernel(
    const float* mask_opt,
    int total_cands,
    float* active_sum_out
);
__global__ void v72_cand_mse_loss_bwd_kernel(
    CandMseV72Config cfg,
    const float* q_pred,
    const float* q_target,
    const float* mask_opt,
    float* d_q_pred_out,
    float* d_loss_sum_out,
    const float* active_sum_opt  // non-null => multi-CTA mode reading sum, skipping idx==0
);
__global__ void v72_cand_mse_loss_bwd_idx0_kernel(
    CandMseV72Config cfg,
    const float* q_pred,
    const float* q_target,
    const float* mask_opt,
    float* d_q_pred_out,
    float* d_loss_sum_out
);

void launch_v72_pma4_pool_fwd(
    const Pma4V72Config& cfg,
    const Pma4V72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || cfg.seq_len > kMaxSeq || cfg.width <= 0 ||
        (cfg.width % 8) != 0 || cfg.width > 1024 || cfg.seeds <= 0 || cfg.seeds > kV72PmaSeeds ||
        v.encoded == nullptr || v.seeds == nullptr || v.pooled_out == nullptr) {
        throw std::invalid_argument("launch_v72_pma4_pool_fwd: invalid args");
    }
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch);
    v72_pma4_pool_fwd_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_pma4_pool_fwd");
}

void launch_v72_pma4_pool_bwd(
    const Pma4V72Config& cfg,
    const Pma4V72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || cfg.seq_len > kMaxSeq || cfg.width <= 0 ||
        (cfg.width % 8) != 0 || cfg.width > 1024 || cfg.seeds <= 0 || cfg.seeds > kV72PmaSeeds ||
        v.encoded == nullptr || v.seeds == nullptr || v.attn_w == nullptr ||
        v.d_pooled == nullptr || v.d_encoded_f32_io == nullptr || v.d_seeds_f32_io == nullptr) {
        throw std::invalid_argument("launch_v72_pma4_pool_bwd: invalid args");
    }
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch < 512 ? cfg.batch : 512);
    v72_pma4_pool_bwd_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_pma4_pool_bwd");
}

void launch_v72_extract_slices(
    int batch,
    int width,
    const SliceExtractV72Views& v,
    cudaStream_t stream
) {
    if (batch <= 0 || width <= 0 || (width % 8) != 0) {
        return;
    }
    const Sz total = static_cast<Sz>(batch) * 39U * static_cast<Sz>(width >> 3);
    const unsigned int blocks = static_cast<unsigned int>((total + 255U) / 256U);
    v72_extract_slices_kernel<<<blocks, 256U, 0U, stream>>>(batch, width, v);
    check_cuda(cudaGetLastError(), "v72_extract_slices");
}

void launch_v72_scatter_add_slices(
    int batch,
    int width,
    const SliceScatterV72Views& v,
    cudaStream_t stream
) {
    if (batch <= 0 || width <= 0 || (width % 8) != 0) {
        return;
    }
    const Sz total = static_cast<Sz>(batch) * 39U * static_cast<Sz>(width >> 3);
    const unsigned int blocks = static_cast<unsigned int>((total + 255U) / 256U);
    v72_scatter_add_slices_kernel<<<blocks, 256U, 0U, stream>>>(batch, width, v);
    check_cuda(cudaGetLastError(), "v72_scatter_add_slices");
}

void launch_v72_rank4_ce_loss_bwd(
    const Rank4CeV72Config& cfg,
    const float* logits_f32,
    const std::uint8_t* targets_u8,
    float* d_logits_out,
    float* d_loss_sum_out,
    cudaStream_t stream,
    const float* soft_targets_f32
) {
    if (cfg.batch <= 0) {
        return;
    }
    v72_rank4_ce_loss_bwd_kernel<<<1U, 256U, 0U, stream>>>(
        cfg,
        logits_f32,
        targets_u8,
        soft_targets_f32,
        d_logits_out,
        d_loss_sum_out,
        nullptr
    );
    check_cuda(cudaGetLastError(), "v72_rank4_ce_loss_bwd");
}

void launch_v72_rank4_ce_loss_bwd_multi_cta(
    const Rank4CeV72Config& cfg,
    const float* logits_f32,
    const std::uint8_t* targets_u8,
    float* d_logits_out,
    float* d_loss_sum_out,
    cudaStream_t stream,
    const float* soft_targets_f32
) {
    if (cfg.batch <= 0) {
        return;
    }
    const int total = cfg.batch * 4;
    const bool use_multi_cta =
        (total >= 1024) && (d_logits_out != logits_f32) && (d_logits_out != soft_targets_f32);
    if (use_multi_cta) {
        const unsigned int raw_blk = static_cast<unsigned int>((total + 255) / 256);
        const unsigned int blocks = (raw_blk < 256U) ? raw_blk : 256U;
        auto* cnt_u32 = reinterpret_cast<unsigned int*>(d_logits_out);
        check_cuda(
            cudaMemsetAsync(cnt_u32, 0, sizeof(unsigned int), stream),
            "v72_rank4_ce_zero_active"
        );
        v72_rank4_ce_count_active_kernel<<<blocks, 256U, 0U, stream>>>(
            cfg.batch,
            targets_u8,
            soft_targets_f32,
            cnt_u32
        );
        v72_rank4_ce_loss_bwd_kernel<<<blocks, 256U, 0U, stream>>>(
            cfg,
            logits_f32,
            targets_u8,
            soft_targets_f32,
            d_logits_out,
            d_loss_sum_out,
            cnt_u32
        );
        v72_rank4_ce_loss_bwd_bs0_kernel<<<1U, 32U, 0U, stream>>>(
            cfg,
            logits_f32,
            targets_u8,
            soft_targets_f32,
            d_logits_out,
            d_loss_sum_out
        );
    } else {
        v72_rank4_ce_loss_bwd_kernel<<<1U, 256U, 0U, stream>>>(
            cfg,
            logits_f32,
            targets_u8,
            soft_targets_f32,
            d_logits_out,
            d_loss_sum_out,
            nullptr
        );
    }
    check_cuda(cudaGetLastError(), "v72_rank4_ce_loss_bwd_multi_cta");
}

void launch_v72_bce_logits_loss_bwd(
    const BceLogitsV72Config& cfg,
    const float* logits_f32,
    const float* targets_f32,
    float* d_logits_out,
    float* d_loss_sum_out,
    cudaStream_t stream
) {
    if (cfg.numel <= 0) {
        return;
    }
    v72_bce_logits_loss_bwd_kernel<<<1U, 256U, 0U, stream>>>(
        cfg,
        logits_f32,
        targets_f32,
        d_logits_out,
        d_loss_sum_out,
        nullptr
    );
    check_cuda(cudaGetLastError(), "v72_bce_logits_loss_bwd");
}

void launch_v72_bce_logits_loss_bwd_multi_cta(
    const BceLogitsV72Config& cfg,
    const float* logits_f32,
    const float* targets_f32,
    float* d_logits_out,
    float* d_loss_sum_out,
    cudaStream_t stream
) {
    if (cfg.numel <= 0) {
        return;
    }
    const bool use_multi_cta =
        (cfg.numel >= 2048) && (d_logits_out != logits_f32) && (d_logits_out != targets_f32);
    if (use_multi_cta) {
        const unsigned int raw_blk = static_cast<unsigned int>((cfg.numel + 255) / 256);
        const unsigned int blocks = (raw_blk < 256U) ? raw_blk : 256U;
        auto* cnt_u32 = reinterpret_cast<unsigned int*>(d_logits_out);
        check_cuda(
            cudaMemsetAsync(cnt_u32, 0, sizeof(unsigned int), stream),
            "v72_bce_zero_active"
        );
        v72_bce_count_active_kernel<<<blocks, 256U, 0U, stream>>>(targets_f32, cfg.numel, cnt_u32);
        v72_bce_logits_loss_bwd_kernel<<<blocks, 256U, 0U, stream>>>(
            cfg,
            logits_f32,
            targets_f32,
            d_logits_out,
            d_loss_sum_out,
            cnt_u32
        );
        v72_bce_logits_loss_bwd_idx0_kernel<<<1U, 32U, 0U, stream>>>(
            cfg,
            logits_f32,
            targets_f32,
            d_logits_out,
            d_loss_sum_out
        );
    } else {
        v72_bce_logits_loss_bwd_kernel<<<1U, 256U, 0U, stream>>>(
            cfg,
            logits_f32,
            targets_f32,
            d_logits_out,
            d_loss_sum_out,
            nullptr
        );
    }
    check_cuda(cudaGetLastError(), "v72_bce_logits_loss_bwd_multi_cta");
}

void launch_v72_cand_mse_loss_bwd(
    const CandMseV72Config& cfg,
    const float* q_pred_f32,
    const float* q_target_f32,
    const float* mask_opt,
    float* d_q_pred_out,
    float* d_loss_sum_out,
    cudaStream_t stream
) {
    if (cfg.total_cands <= 0) {
        return;
    }
    const unsigned int raw_blk = static_cast<unsigned int>((cfg.total_cands + 255) / 256);
    const unsigned int blocks = (raw_blk < 256U) ? raw_blk : 256U;
    if (mask_opt == nullptr) {
        v72_cand_mse_loss_bwd_kernel<<<blocks, 256U, 0U, stream>>>(
            cfg,
            q_pred_f32,
            q_target_f32,
            nullptr,
            d_q_pred_out,
            d_loss_sum_out,
            nullptr
        );
    } else {
        v72_cand_mse_loss_bwd_kernel<<<1U, 256U, 0U, stream>>>(
            cfg,
            q_pred_f32,
            q_target_f32,
            mask_opt,
            d_q_pred_out,
            d_loss_sum_out,
            nullptr
        );
    }
    check_cuda(cudaGetLastError(), "v72_cand_mse_loss_bwd");
}

void launch_v72_cand_mse_loss_bwd_multi_cta(
    const CandMseV72Config& cfg,
    const float* q_pred_f32,
    const float* q_target_f32,
    const float* mask_opt,
    float* d_q_pred_out,
    float* d_loss_sum_out,
    cudaStream_t stream
) {
    if (cfg.total_cands <= 0) {
        return;
    }
    const unsigned int raw_blk = static_cast<unsigned int>((cfg.total_cands + 255) / 256);
    const unsigned int blocks = (raw_blk < 256U) ? raw_blk : 256U;
    if (mask_opt == nullptr) {
        v72_cand_mse_loss_bwd_kernel<<<blocks, 256U, 0U, stream>>>(
            cfg,
            q_pred_f32,
            q_target_f32,
            nullptr,
            d_q_pred_out,
            d_loss_sum_out,
            nullptr
        );
    } else if (
        cfg.total_cands >= 2048 && d_q_pred_out != q_pred_f32 && d_q_pred_out != q_target_f32 &&
        d_q_pred_out != mask_opt
    ) {
        check_cuda(
            cudaMemsetAsync(d_q_pred_out, 0, sizeof(float), stream),
            "v72_cand_mse_zero_active"
        );
        v72_cand_mse_count_active_kernel<<<blocks, 256U, 0U, stream>>>(
            mask_opt,
            cfg.total_cands,
            d_q_pred_out
        );
        v72_cand_mse_loss_bwd_kernel<<<blocks, 256U, 0U, stream>>>(
            cfg,
            q_pred_f32,
            q_target_f32,
            mask_opt,
            d_q_pred_out,
            d_loss_sum_out,
            d_q_pred_out
        );
        v72_cand_mse_loss_bwd_idx0_kernel<<<1U, 32U, 0U, stream>>>(
            cfg,
            q_pred_f32,
            q_target_f32,
            mask_opt,
            d_q_pred_out,
            d_loss_sum_out
        );
    } else {
        v72_cand_mse_loss_bwd_kernel<<<1U, 256U, 0U, stream>>>(
            cfg,
            q_pred_f32,
            q_target_f32,
            mask_opt,
            d_q_pred_out,
            d_loss_sum_out,
            nullptr
        );
    }
    check_cuda(cudaGetLastError(), "v72_cand_mse_loss_bwd_multi_cta");
}

}  // namespace hydra3::v72
