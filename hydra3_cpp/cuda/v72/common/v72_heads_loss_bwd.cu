#include <cmath>
#include <stdexcept>

#include "v72_heads_detail.cuh"

namespace hydra3::v72 {
using namespace heads_detail;

__global__ void __launch_bounds__(256, 4) v72_rank4_ce_count_active_kernel(
    int batch,
    const std::uint8_t* targets,
    const float* soft_targets,
    unsigned int* active_cnt_out
) {
    const int total = batch * 4;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    int local_active = 0;
    for (int bs = static_cast<int>(blockIdx.x) * 256 + tid; bs < total; bs += stride) {
        if (soft_targets != nullptr) {
            const float* sp = soft_targets + static_cast<Sz>(bs) * 4U;
            if (sp[0] + sp[1] + sp[2] + sp[3] > 0.5F) {
                ++local_active;
            }
        } else {
            const int tgt = (targets != nullptr) ? static_cast<int>(targets[bs]) : -1;
            if (tgt >= 0 && tgt < 4) {
                ++local_active;
            }
        }
    }
    const int blk_active = block_reduce_sum_i32(local_active);
    if (tid == 0 && blk_active > 0) {
        atomicAdd(active_cnt_out, static_cast<unsigned int>(blk_active));
    }
}

__global__ void __launch_bounds__(256, 4) v72_rank4_ce_loss_bwd_kernel(
    Rank4CeV72Config cfg,
    const float* logits,
    const std::uint8_t* targets,
    const float* soft_targets,  // optional [B, 4, 4] probability distribution (sum <= 0 -> ignore)
    float* d_logits_out,
    float* d_loss_sum_out,
    const unsigned int* active_cnt_opt  // non-null => multi-CTA mode reading count, skipping bs==0
) {
    const int total = cfg.batch * 4;
    const int tid = static_cast<int>(threadIdx.x);
    int active_cnt = 0;
    int start_bs = tid;
    int stride = 256;
    if (active_cnt_opt != nullptr) {
        active_cnt = static_cast<int>(__ldg(active_cnt_opt));
        start_bs = 1 + static_cast<int>(blockIdx.x) * 256 + tid;
        stride = static_cast<int>(gridDim.x) * 256;
    } else {
        int local_active = 0;
        for (int bs = tid; bs < total; bs += 256) {
            if (soft_targets != nullptr) {
                const float* sp = soft_targets + static_cast<Sz>(bs) * 4U;
                if (sp[0] + sp[1] + sp[2] + sp[3] > 0.5F) {
                    ++local_active;
                }
            } else {
                const int tgt = (targets != nullptr) ? static_cast<int>(targets[bs]) : -1;
                if (tgt >= 0 && tgt < 4) {
                    ++local_active;
                }
            }
        }
        active_cnt = block_reduce_sum_i32(local_active);
    }

    const float scale =
        (active_cnt > 0) ? (cfg.loss_weight / static_cast<float>(active_cnt)) : 0.0F;
    float loss_acc = 0.0F;
    for (int bs = start_bs; bs < total; bs += stride) {
        const float item_loss = rank4_ce_eval_item(
            bs,
            active_cnt,
            scale,
            logits,
            targets,
            soft_targets,
            d_logits_out + static_cast<Sz>(bs) * 4U,
            false
        );
        if (d_loss_sum_out != nullptr) {
            loss_acc += item_loss;
        }
    }
    if (d_loss_sum_out != nullptr) {
        block_atomic_add_f32(loss_acc, d_loss_sum_out);
    }
}

__global__ void __launch_bounds__(32, 1) v72_rank4_ce_loss_bwd_bs0_kernel(
    Rank4CeV72Config cfg,
    const float* logits,
    const std::uint8_t* targets,
    const float* soft_targets,
    float* d_logits_out,
    float* d_loss_sum_out
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    const int active_cnt = static_cast<int>(*reinterpret_cast<const unsigned int*>(d_logits_out));
    const float scale =
        (active_cnt > 0) ? (cfg.loss_weight / static_cast<float>(active_cnt)) : 0.0F;
    const float loss0 =
        rank4_ce_eval_item(0, active_cnt, scale, logits, targets, soft_targets, d_logits_out, true);
    if (d_loss_sum_out != nullptr && loss0 != 0.0F) {
        atomicAdd(d_loss_sum_out, loss0);
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_bce_count_active_kernel(const float* targets, int numel, unsigned int* active_cnt_out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    int local_active = 0;
    for (int idx = static_cast<int>(blockIdx.x) * 256 + tid; idx < numel; idx += stride) {
        if (targets[idx] >= 0.0F) {
            ++local_active;
        }
    }
    const int blk_active = block_reduce_sum_i32(local_active);
    if (tid == 0 && blk_active > 0) {
        atomicAdd(active_cnt_out, static_cast<unsigned int>(blk_active));
    }
}

__global__ void __launch_bounds__(256, 4) v72_bce_logits_loss_bwd_kernel(
    BceLogitsV72Config cfg,
    const float* logits,
    const float* targets,
    float* d_logits_out,
    float* d_loss_sum_out,
    const unsigned int* active_cnt_opt  // non-null => multi-CTA mode reading count, skipping idx==0
) {
    const int tid = static_cast<int>(threadIdx.x);
    int active_cnt = 0;
    int start_idx = tid;
    int stride = 256;
    if (active_cnt_opt != nullptr) {
        active_cnt = static_cast<int>(__ldg(active_cnt_opt));
        start_idx = 1 + static_cast<int>(blockIdx.x) * 256 + tid;
        stride = static_cast<int>(gridDim.x) * 256;
    } else {
        int local_active = 0;
        for (int idx = tid; idx < cfg.numel; idx += 256) {
            if (targets[idx] >= 0.0F) {
                ++local_active;
            }
        }
        active_cnt = block_reduce_sum_i32(local_active);
    }

    const float scale =
        (active_cnt > 0) ? (cfg.loss_weight / static_cast<float>(active_cnt)) : 0.0F;
    const float pw = (cfg.pos_weight > 0.0F) ? cfg.pos_weight : 1.0F;
    const bool weighted = (fabsf(pw - 1.0F) > 1.0e-7F);
    float loss_acc = 0.0F;
    for (int idx = start_idx; idx < cfg.numel; idx += stride) {
        const float y = targets[idx];
        if (!(y >= 0.0F) || active_cnt <= 0) {
            d_logits_out[idx] = 0.0F;
            continue;
        }
        const float x = logits[idx];
        const float p = 1.0F / (1.0F + expf(-x));
        const float grad_elem = weighted ? (p * (1.0F + (pw - 1.0F) * y) - pw * y) : (p - y);
        d_logits_out[idx] = grad_elem * scale;
        if (d_loss_sum_out != nullptr) {
            const float log1p_e = log1pf(expf(-fabsf(x)));
            float loss_elem = 0.0F;
            if (!weighted) {
                loss_elem = fmaxf(x, 0.0F) - x * y + log1p_e;
            } else {
                const float neg_log_p = fmaxf(-x, 0.0F) + log1p_e;
                const float neg_log_1mp = fmaxf(x, 0.0F) + log1p_e;
                loss_elem = (pw * y) * neg_log_p + (1.0F - y) * neg_log_1mp;
            }
            loss_acc += loss_elem * scale;
        }
    }
    if (d_loss_sum_out != nullptr) {
        block_atomic_add_f32(loss_acc, d_loss_sum_out);
    }
}

__global__ void __launch_bounds__(32, 1) v72_bce_logits_loss_bwd_idx0_kernel(
    BceLogitsV72Config cfg,
    const float* logits,
    const float* targets,
    float* d_logits_out,
    float* d_loss_sum_out
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    const int active_cnt = static_cast<int>(*reinterpret_cast<const unsigned int*>(d_logits_out));
    const float scale =
        (active_cnt > 0) ? (cfg.loss_weight / static_cast<float>(active_cnt)) : 0.0F;
    const float y = targets[0];
    if (!(y >= 0.0F) || active_cnt <= 0) {
        *reinterpret_cast<unsigned int*>(d_logits_out) = __float_as_uint(0.0F);
        return;
    }
    const float pw = (cfg.pos_weight > 0.0F) ? cfg.pos_weight : 1.0F;
    const bool weighted = (fabsf(pw - 1.0F) > 1.0e-7F);
    const float x = logits[0];
    const float p = 1.0F / (1.0F + expf(-x));
    const float grad_elem = weighted ? (p * (1.0F + (pw - 1.0F) * y) - pw * y) : (p - y);
    *reinterpret_cast<unsigned int*>(d_logits_out) = __float_as_uint(grad_elem * scale);
    if (d_loss_sum_out != nullptr) {
        const float log1p_e = log1pf(expf(-fabsf(x)));
        float loss_elem = 0.0F;
        if (!weighted) {
            loss_elem = fmaxf(x, 0.0F) - x * y + log1p_e;
        } else {
            const float neg_log_p = fmaxf(-x, 0.0F) + log1p_e;
            const float neg_log_1mp = fmaxf(x, 0.0F) + log1p_e;
            loss_elem = (pw * y) * neg_log_p + (1.0F - y) * neg_log_1mp;
        }
        const float loss0 = loss_elem * scale;
        if (loss0 != 0.0F) {
            atomicAdd(d_loss_sum_out, loss0);
        }
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_cand_mse_count_active_kernel(const float* mask_opt, int total_cands, float* active_sum_out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    float local_active = 0.0F;
    for (int idx = static_cast<int>(blockIdx.x) * 256 + tid; idx < total_cands; idx += stride) {
        const float m = mask_opt[idx];
        if (m > 0.0F) {
            local_active += m;
        }
    }
    const float blk_active = block_reduce_sum_f32(local_active);
    if (tid == 0 && blk_active > 0.0F) {
        atomicAdd(active_sum_out, blk_active);
    }
}

__global__ void __launch_bounds__(256, 4) v72_cand_mse_loss_bwd_kernel(
    CandMseV72Config cfg,
    const float* q_pred,
    const float* q_target,
    const float* mask_opt,
    float* d_q_pred_out,
    float* d_loss_sum_out,
    const float* active_sum_opt  // non-null => multi-CTA mode reading sum, skipping idx==0
) {
    const int tid = static_cast<int>(threadIdx.x);
    float active_sum = 0.0F;
    int start_idx = static_cast<int>(blockIdx.x) * 256 + tid;
    int stride = static_cast<int>(gridDim.x) * 256;
    if (active_sum_opt != nullptr) {
        active_sum = __ldg(active_sum_opt);
        start_idx = 1 + static_cast<int>(blockIdx.x) * 256 + tid;
    } else if (mask_opt == nullptr) {
        active_sum = static_cast<float>(cfg.total_cands);
    } else {
        float local_active = 0.0F;
        for (int idx = tid; idx < cfg.total_cands; idx += 256) {
            const float m = mask_opt[idx];
            if (m > 0.0F) {
                local_active += m;
            }
        }
        active_sum = block_reduce_sum_f32(local_active);
        start_idx = tid;
        stride = 256;
    }

    const float scale = (active_sum > 0.0F) ? (cfg.loss_weight / fmaxf(active_sum, 1.0F)) : 0.0F;
    const float hd = cfg.huber_delta;
    float loss_acc = 0.0F;
    for (int idx = start_idx; idx < cfg.total_cands; idx += stride) {
        const float m = (mask_opt != nullptr) ? mask_opt[idx] : 1.0F;
        if (!(m > 0.0F) || !(active_sum > 0.0F)) {
            d_q_pred_out[idx] = 0.0F;
            continue;
        }
        const float diff = q_pred[idx] - q_target[idx];
        const float adiff = fabsf(diff);
        if (hd > 0.0F && adiff > hd) {
            d_q_pred_out[idx] = m * copysignf(hd, diff) * scale;
            if (d_loss_sum_out != nullptr) {
                loss_acc += m * hd * (adiff - 0.5F * hd) * scale;
            }
        } else {
            d_q_pred_out[idx] = m * diff * scale;
            if (d_loss_sum_out != nullptr) {
                loss_acc += 0.5F * m * diff * diff * scale;
            }
        }
    }
    if (d_loss_sum_out != nullptr) {
        block_atomic_add_f32(loss_acc, d_loss_sum_out);
    }
}

__global__ void __launch_bounds__(32, 1) v72_cand_mse_loss_bwd_idx0_kernel(
    CandMseV72Config cfg,
    const float* q_pred,
    const float* q_target,
    const float* mask_opt,
    float* d_q_pred_out,
    float* d_loss_sum_out
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    const float active_sum = d_q_pred_out[0];
    const float scale = (active_sum > 0.0F) ? (cfg.loss_weight / fmaxf(active_sum, 1.0F)) : 0.0F;
    const float m = (mask_opt != nullptr) ? mask_opt[0] : 1.0F;
    if (!(m > 0.0F) || !(active_sum > 0.0F)) {
        d_q_pred_out[0] = 0.0F;
        return;
    }
    const float diff = q_pred[0] - q_target[0];
    const float adiff = fabsf(diff);
    const float hd = cfg.huber_delta;
    float loss0 = 0.0F;
    if (hd > 0.0F && adiff > hd) {
        d_q_pred_out[0] = m * copysignf(hd, diff) * scale;
        loss0 = m * hd * (adiff - 0.5F * hd) * scale;
    } else {
        d_q_pred_out[0] = m * diff * scale;
        loss0 = 0.5F * m * diff * diff * scale;
    }
    if (d_loss_sum_out != nullptr && loss0 != 0.0F) {
        atomicAdd(d_loss_sum_out, loss0);
    }
}

}  // namespace hydra3::v72
