#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/loss_opt.cuh"
#include "hydra3/slot_layout.hpp"
#include "hydra3/trainer.hpp"

namespace hydra3 {

namespace {

bool should_decay_param(const ParamSpec& spec) noexcept {
    const std::string_view n = spec.name;
    const auto has = [n](std::string_view sub) noexcept {
        return n.find(sub) != std::string_view::npos;
    };
    return (spec.shape.size() >= 2U) && !n.ends_with(".bias") && !has("norm_") &&
        !has(".fuse.0.") && !has("score.net.0.") && !has("critic.net.0.") &&
        (n != "encoder.attn_res.query") && !has("encoder.roles.") &&
        (n != "scorer.descriptor.kind.weight");
}

}  // namespace

PolicyOptimState::PolicyOptimState(const PolicyParams& params)
    : padded_numel_(params.padded_numel()) {
    ArenaPlanner p;
    const std::size_t o_g = p.reserve<float>(padded_numel_, 64U);
    const std::size_t o_m = p.reserve<float>(padded_numel_, 64U);
    const std::size_t o_v = p.reserve<float>(padded_numel_, 64U);
    const std::size_t o_sc = p.reserve<std::uint32_t>(7U, 64U);
    arena_.allocate(p.total_bytes(256U));
    arena_.zero_async(nullptr);

    grad_base_ = arena_.at<float>(o_g);
    m_base_ = arena_.at<float>(o_m);
    v_base_ = arena_.at<float>(o_v);
    auto* scalars = arena_.at<std::uint32_t>(o_sc);
    d_sum_sq_ = reinterpret_cast<float*>(scalars + 0);
    d_step_nonfinite_ = scalars + 1;
    d_epoch_nonfinite_ = scalars + 2;
    d_step_t_ = scalars + 3;
    d_sum_sq_parts_ = reinterpret_cast<float*>(scalars + 4);

    const std::size_t mask_words = std::max<std::size_t>((padded_numel_ + 31U) / 32U, 1U);
    std::vector<std::uint32_t> h_wd_mask(mask_words, 0U);
    for (const ParamSpec& spec : params.specs()) {
        if (!should_decay_param(spec)) {
            continue;
        }
        const std::size_t end = spec.offset_elems + spec.numel;
        for (std::size_t k = spec.offset_elems; k < end; ++k) {
            h_wd_mask[k >> 5U] |= (std::uint32_t{1} << (k & 31U));
        }
    }
    ArenaPlanner wp;
    const std::size_t o_wd = wp.reserve<std::uint32_t>(mask_words, 64U);
    wd_mask_arena_.allocate(wp.total_bytes(64U));
    d_wd_mask_ = wd_mask_arena_.at<std::uint32_t>(o_wd);
    cuda_check(
        cudaMemcpyAsync(
            d_wd_mask_,
            h_wd_mask.data(),
            mask_words * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice,
            nullptr
        ),
        "PolicyOptimState wd_mask H2D"
    );
    cuda_check(cudaStreamSynchronize(nullptr), "PolicyOptimState wd_mask sync");
}

void PolicyOptimState::zero_grads_async(cudaStream_t stream) const {
    cuda_check(
        cudaMemsetAsync(grad_base_, 0, padded_numel_ * sizeof(float), stream),
        "PolicyOptimState::zero_grads_async"
    );
}

void PolicyOptimState::zero_grads_range_async(std::size_t start_elem, cudaStream_t stream) const {
    if (start_elem >= padded_numel_) {
        return;
    }
    cuda_check(
        cudaMemsetAsync(
            grad_base_ + start_elem,
            0,
            (padded_numel_ - start_elem) * sizeof(float),
            stream
        ),
        "PolicyOptimState::zero_grads_range_async"
    );
}

void PolicyOptimState::reset_optimizer_async(cudaStream_t stream) const {
    arena_.zero_async(stream);
}

std::uint32_t PolicyOptimState::download_step(cudaStream_t stream) const {
    std::uint32_t v = 0U;
    cuda_check(
        cudaMemcpyAsync(&v, d_step_t_, sizeof(v), cudaMemcpyDeviceToHost, stream),
        "download_step memcpy"
    );
    cuda_check(cudaStreamSynchronize(stream), "download_step sync");
    return v;
}

std::uint32_t PolicyOptimState::download_epoch_nonfinite(cudaStream_t stream) const {
    std::uint32_t v = 0U;
    cuda_check(
        cudaMemcpyAsync(&v, d_epoch_nonfinite_, sizeof(v), cudaMemcpyDeviceToHost, stream),
        "download_epoch_nonfinite memcpy"
    );
    cuda_check(cudaStreamSynchronize(stream), "download_epoch_nonfinite sync");
    return v;
}

void PolicyOptimState::reset_epoch_nonfinite_async(cudaStream_t stream) const {
    cuda_check(
        cudaMemsetAsync(d_epoch_nonfinite_, 0, sizeof(std::uint32_t), stream),
        "reset_epoch_nonfinite"
    );
}

namespace {

constexpr int kMaxGradZeroRanges = 96;

struct GradZeroRanges {
    std::uint32_t begin4[kMaxGradZeroRanges]{};
    std::uint32_t len4[kMaxGradZeroRanges]{};
    int count = 0;
};

__global__ __launch_bounds__(
    256
) void zero_grad_ranges_kernel(float* __restrict__ grad_base, GradZeroRanges ranges) {
    const std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t stride = gridDim.x * blockDim.x;
    auto* g4 = reinterpret_cast<float4*>(grad_base);
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int r = 0; r < ranges.count; ++r) {
        const std::uint32_t base = ranges.begin4[r];
        const std::uint32_t len = ranges.len4[r];
        for (std::uint32_t k = tid; k < len; k += stride) {
            g4[base + k] = z;
        }
    }
}

}  // namespace

void PolicyOptimState::zero_non_enc_dw_grads_async(
    const PolicyParams& params,
    cudaStream_t stream
) const {
    const auto& specs = params.specs();
    const auto& blocks = params.ids().blocks;
    std::vector<std::pair<std::size_t, std::size_t>> skip;
    skip.reserve(blocks.size() * 4U);
    for (const auto& blk : blocks) {
        const int dw_ids[4] = {blk.qkv_w, blk.attn_out_w, blk.ff0_w, blk.ff2_w};
        for (const int id : dw_ids) {
            if (id >= 0) {
                const auto& sp = specs[static_cast<std::size_t>(id)];
                skip.emplace_back(sp.offset_elems, sp.offset_elems + sp.numel);
            }
        }
    }
    std::sort(skip.begin(), skip.end());

    GradZeroRanges ranges{};
    std::size_t cursor = 0U;
    std::uint32_t max_len4 = 0U;
    constexpr std::size_t kMaxU32 =
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    auto push_range = [&](std::size_t b, std::size_t e) -> bool {
        if (e <= b) {
            return true;
        }
        if ((b & 3U) != 0U || (e & 3U) != 0U || (e / 4U) > kMaxU32 ||
            ranges.count >= kMaxGradZeroRanges) {
            return false;
        }
        const auto len4 = static_cast<std::uint32_t>((e - b) / 4U);
        ranges.begin4[ranges.count] = static_cast<std::uint32_t>(b / 4U);
        ranges.len4[ranges.count] = len4;
        max_len4 = std::max(max_len4, len4);
        ++ranges.count;
        return true;
    };
    for (const auto& seg : skip) {
        if (!push_range(cursor, seg.first)) {
            zero_grads_async(stream);
            return;
        }
        cursor = std::max(cursor, seg.second);
    }
    if (!push_range(cursor, padded_numel_)) {
        zero_grads_async(stream);
        return;
    }
    if (ranges.count == 0 || max_len4 == 0U) {
        return;
    }
    const unsigned int blocks_grid =
        std::min<unsigned int>(query_device_profile().sm_grid(3U), ((max_len4 - 1U) / 256U) + 1U);
    zero_grad_ranges_kernel<<<blocks_grid, 256U, 0, stream>>>(grad_base_, ranges);
}

namespace kernels {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;

__global__ void accum_epoch_metrics_kernel(
    const float* __restrict__ d_mb_metrics6,
    const std::uint32_t* __restrict__ d_mb_actor_rows,
    float* __restrict__ d_epoch_metrics6,
    std::uint64_t* __restrict__ d_epoch_actor_rows,
    std::uint32_t* __restrict__ d_mb_cursor,
    float* __restrict__ d_first_mb_kl2,
    const float* __restrict__ d_mb_exact_kl,
    float* __restrict__ d_epoch_exact_kl
) {
    using L = LossMetricSlot;
    using K = ExactKlStatSlot;
    constexpr unsigned int kLossSumEnd = static_cast<unsigned int>(slot_idx(L::RatioMax));
    constexpr unsigned int kRatioMaxTid = static_cast<unsigned int>(slot_idx(L::RatioMax));
    constexpr unsigned int kRatioMinTid = static_cast<unsigned int>(slot_idx(L::RatioMin));
    constexpr unsigned int kLossCount = static_cast<unsigned int>(slot_idx(L::Count));
    constexpr unsigned int kActorTid = kLossCount;
    constexpr unsigned int kCursorTid = kLossCount + 1U;
    constexpr unsigned int kKlBaseTid = kLossCount + 2U;
    constexpr unsigned int kKlSumEndTid = kKlBaseTid + static_cast<unsigned int>(slot_idx(K::Max));
    const unsigned int tid = threadIdx.x;
    if (tid < kLossSumEnd) {
        d_epoch_metrics6[tid] += d_mb_metrics6[tid];
    } else if (tid == kRatioMaxTid) {
        d_epoch_metrics6[tid] = fmaxf(d_epoch_metrics6[tid], d_mb_metrics6[tid]);
    } else if (tid == kRatioMinTid) {
        auto* ep_u = reinterpret_cast<std::uint32_t*>(&d_epoch_metrics6[tid]);
        const auto* mb_u = reinterpret_cast<const std::uint32_t*>(&d_mb_metrics6[tid]);
        if (*mb_u > *ep_u) {
            *ep_u = *mb_u;
        }
    } else if (tid == kActorTid) {
        *d_epoch_actor_rows += static_cast<std::uint64_t>(*d_mb_actor_rows);
    } else if (tid == kCursorTid && d_mb_cursor != nullptr) {
        const std::uint32_t cur = *d_mb_cursor;
        if (cur == 0U && d_first_mb_kl2 != nullptr) {
            d_first_mb_kl2[0] = d_mb_metrics6[slot_idx(L::ApproxKl)];
            d_first_mb_kl2[1] = static_cast<float>(*d_mb_actor_rows);
        }
        *d_mb_cursor = cur + 1U;
    } else if (
        tid >= kKlBaseTid && tid < kKlSumEndTid && d_mb_exact_kl != nullptr &&
        d_epoch_exact_kl != nullptr
    ) {
        const unsigned int kl_slot = tid - kKlBaseTid;
        d_epoch_exact_kl[kl_slot] += d_mb_exact_kl[kl_slot];
    } else if (tid == kKlSumEndTid && d_mb_exact_kl != nullptr && d_epoch_exact_kl != nullptr) {
        constexpr std::size_t kMaxSlot = slot_idx(K::Max);
        d_epoch_exact_kl[kMaxSlot] = fmaxf(d_epoch_exact_kl[kMaxSlot], d_mb_exact_kl[kMaxSlot]);
    }
}

// First of the two zero-sync optimizer kernels: global + per-component (encoder,
// actor, critic) squared L2 gradient norms and non-finite detection.
__global__ __launch_bounds__(256) void gradnorm_partial_kernel(
    const float* __restrict__ grad_fp32,
    std::size_t start_n4,
    std::size_t actor_n4,
    std::size_t critic_n4,
    std::size_t n4,
    float* __restrict__ d_sum_sq,
    std::uint32_t* __restrict__ d_nonfinite_flag,
    float* __restrict__ d_sum_sq_parts
) {
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const auto* g4 = reinterpret_cast<const float4*>(grad_fp32);

    float acc_enc = 0.0f;
    float acc_act = 0.0f;
    float acc_crit = 0.0f;
    std::uint32_t bad = 0U;
    const bool split = (d_sum_sq_parts != nullptr);
    for (std::size_t i = start_n4 + tid; i < n4; i += stride) {
        const float4 v = g4[i];
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {
            bad = 1U;
        }
        const float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        if (!split || i < actor_n4) {
            acc_enc += sq;
        } else if (i < critic_n4) {
            acc_act += sq;
        } else {
            acc_crit += sq;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_enc += __shfl_xor_sync(kFullMask, acc_enc, off);
        acc_act += __shfl_xor_sync(kFullMask, acc_act, off);
        acc_crit += __shfl_xor_sync(kFullMask, acc_crit, off);
        bad |= __shfl_xor_sync(kFullMask, bad, off);
    }
    __shared__ float s_sum[8][3];
    __shared__ std::uint32_t s_bad[8];
    if ((threadIdx.x & 31U) == 0U) {
        const unsigned int w = threadIdx.x >> 5U;
        s_sum[w][0] = acc_enc;
        s_sum[w][1] = acc_act;
        s_sum[w][2] = acc_crit;
        s_bad[w] = bad;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        float te = 0.0f;
        float ta = 0.0f;
        float tc = 0.0f;
        std::uint32_t any_bad = 0U;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            te += s_sum[w][0];
            ta += s_sum[w][1];
            tc += s_sum[w][2];
            any_bad |= s_bad[w];
        }
        atomicAdd(d_sum_sq, te + ta + tc);
        if (d_sum_sq_parts != nullptr) {
            if (te != 0.0f) {
                atomicAdd(&d_sum_sq_parts[0], te);
            }
            if (ta != 0.0f) {
                atomicAdd(&d_sum_sq_parts[1], ta);
            }
            if (tc != 0.0f) {
                atomicAdd(&d_sum_sq_parts[2], tc);
            }
        }
        if (any_bad != 0U) {
            atomicOr(d_nonfinite_flag, 1U);
        }
    }
}

struct AdamwHyper {
    float lr, min_lr, beta1, beta2, eps, weight_decay, max_grad_norm, grad_scale;
    float enc_lr_scale, anchor_wd;
    std::uint32_t warmup_steps, total_steps;
};

// Second of the two zero-sync optimizer kernels: clipped vectorized decoupled
// AdamW and the BF16 compute copy. Reads d_sum_sq, d_nonfinite_flag, d_step_t,
// and optional d_opt_dyn directly from device memory.
__global__ __launch_bounds__(256, 6) void adamw_vec4_kernel(
    float* __restrict__ fp32_master,
    float* __restrict__ adam_m,
    float* __restrict__ adam_v,
    const float* __restrict__ grad_fp32,
    __nv_bfloat16* __restrict__ bf16_compute,
    std::size_t start_n4,
    std::size_t actor_n4,
    std::size_t critic_n4,
    std::size_t n4,
    AdamwHyper hp,
    const float* __restrict__ d_sum_sq,
    const std::uint32_t* __restrict__ d_nonfinite_flag,
    std::uint32_t* __restrict__ d_step_t,
    const float* __restrict__ d_opt_dyn,
    const float* __restrict__ d_anchor_fp32,
    const std::uint32_t* __restrict__ d_wd_mask
) {
    if (*d_nonfinite_flag != 0U || (d_sum_sq != nullptr && !isfinite(*d_sum_sq))) {
        return;
    }
    __shared__ float s_scalars[4];
    if (threadIdx.x == 0U) {
        const float base_lr = (d_opt_dyn != nullptr) ? d_opt_dyn[0] : hp.lr;
        const float base_min_lr = (d_opt_dyn != nullptr) ? d_opt_dyn[1] : hp.min_lr;
        const float eff_gs = (d_opt_dyn != nullptr) ? d_opt_dyn[2] : hp.grad_scale;
        const std::uint32_t step = *d_step_t + 1U;
        const float total_norm = sqrtf(*d_sum_sq) * eff_gs;
        const float clip_coef =
            (hp.max_grad_norm > 0.0f) ? fminf(1.0f, hp.max_grad_norm / (total_norm + 1e-6f)) : 1.0f;
        const float bc1 = 1.0f - powf(hp.beta1, static_cast<float>(step));
        const float bc2 = 1.0f - powf(hp.beta2, static_cast<float>(step));
        float eff_lr = base_lr;
        if (hp.warmup_steps > 0U && step <= hp.warmup_steps) {
            eff_lr = base_lr * (static_cast<float>(step) / static_cast<float>(hp.warmup_steps));
        } else if (hp.total_steps > hp.warmup_steps) {
            const float prog = fminf(
                1.0f,
                fmaxf(
                    0.0f,
                    static_cast<float>(step - hp.warmup_steps) /
                        static_cast<float>(hp.total_steps - hp.warmup_steps)
                )
            );
            eff_lr = base_min_lr +
                0.5f * (base_lr - base_min_lr) * (1.0f + __cosf(3.14159265358979323846f * prog));
        }
        s_scalars[0] = clip_coef * eff_gs;
        s_scalars[1] = eff_lr / bc1;
        s_scalars[2] = rsqrtf(bc2);
        s_scalars[3] = eff_lr;
    }
    __syncthreads();
    const float clip_coef = s_scalars[0], step_size = s_scalars[1];
    const float inv_sqrt_bc2 = s_scalars[2], eff_lr = s_scalars[3];
    const float one_m_b1 = 1.0f - hp.beta1, one_m_b2 = 1.0f - hp.beta2;

    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    auto* p4 = reinterpret_cast<float4*>(fp32_master);
    auto* m4 = reinterpret_cast<float4*>(adam_m);
    auto* v4 = reinterpret_cast<float4*>(adam_v);
    const auto* g4 = reinterpret_cast<const float4*>(grad_fp32);
    const auto* a4 = reinterpret_cast<const float4*>(d_anchor_fp32);
    auto* b4 = reinterpret_cast<uint2*>(bf16_compute);

    auto upd_mv = [&](float& m, float& v, float g_raw) {
        const float g = g_raw * clip_coef;
        m = hp.beta1 * m + one_m_b1 * g;
        v = hp.beta2 * v + one_m_b2 * g * g;
    };
    auto upd_p = [&](float& p, float m, float v, float lstep, float wdf, float awd_a) {
        p = p * wdf + awd_a - lstep * m / (sqrtf(v) * inv_sqrt_bc2 + hp.eps);
    };

    if (n4 <= start_n4 + tid) {
        return;
    }
    auto run_loop = [&](auto has_bf16) {
        for (std::size_t i = (n4 - 1U) - tid;; i -= stride) {
            const float4 g = __ldcs(g4 + i);
            float4 m = __ldcs(m4 + i);
            float4 v = __ldcs(v4 + i);
            float4 p = __ldcs(p4 + i);
            upd_mv(m.x, v.x, g.x);
            upd_mv(m.y, v.y, g.y);
            upd_mv(m.z, v.z, g.z);
            upd_mv(m.w, v.w, g.w);
            __stcs(m4 + i, m);
            __stcs(v4 + i, v);

            const float lr_mult = (actor_n4 > 0U && i < actor_n4) ? hp.enc_lr_scale : 1.0f;
            const float l_eff_lr = eff_lr * lr_mult;
            const float l_step = step_size * lr_mult;
            const bool use_awd =
                (a4 != nullptr && hp.anchor_wd > 0.0f && critic_n4 > 0U && i < critic_n4);
            if (use_awd) {
                const float4 a = __ldcs(a4 + i);
                const float aw_lr = l_eff_lr * hp.anchor_wd;
                const float wdf = 1.0f - aw_lr;
                upd_p(p.x, m.x, v.x, l_step, wdf, aw_lr * a.x);
                upd_p(p.y, m.y, v.y, l_step, wdf, aw_lr * a.y);
                upd_p(p.z, m.z, v.z, l_step, wdf, aw_lr * a.z);
                upd_p(p.w, m.w, v.w, l_step, wdf, aw_lr * a.w);
            } else {
                const std::uint32_t mask4 = (d_wd_mask != nullptr)
                    ? ((d_wd_mask[i >> 3U] >> ((i & 7U) * 4U)) & 0xFU)
                    : 0xFU;
                const float wd_scale = 1.0f - l_eff_lr * hp.weight_decay;
                upd_p(p.x, m.x, v.x, l_step, ((mask4 & 1U) != 0U) ? wd_scale : 1.0f, 0.0f);
                upd_p(p.y, m.y, v.y, l_step, ((mask4 & 2U) != 0U) ? wd_scale : 1.0f, 0.0f);
                upd_p(p.z, m.z, v.z, l_step, ((mask4 & 4U) != 0U) ? wd_scale : 1.0f, 0.0f);
                upd_p(p.w, m.w, v.w, l_step, ((mask4 & 8U) != 0U) ? wd_scale : 1.0f, 0.0f);
            }
            __stcs(p4 + i, p);
            if constexpr (has_bf16.value) {
                const __nv_bfloat162 lo = __floats2bfloat162_rn(p.x, p.y);
                const __nv_bfloat162 hi = __floats2bfloat162_rn(p.z, p.w);
                __stcs(
                    b4 + i,
                    make_uint2(
                        *reinterpret_cast<const unsigned int*>(&lo),
                        *reinterpret_cast<const unsigned int*>(&hi)
                    )
                );
            }
            if (i - start_n4 < stride) {
                break;
            }
        }
    };
    b4 != nullptr ? run_loop(std::true_type{}) : run_loop(std::false_type{});
}

__global__ void increment_step_if_finite_kernel(
    const std::uint32_t* __restrict__ d_step_nonfinite,
    std::uint32_t* __restrict__ d_epoch_nonfinite,
    std::uint32_t* __restrict__ d_step_t,
    const float* __restrict__ d_sum_sq,
    const float* __restrict__ d_opt_dyn,
    const float* __restrict__ d_sum_sq_parts,
    float grad_scale,
    float max_grad_norm,
    float* __restrict__ d_epoch_grad_stats
) {
    if (*d_step_nonfinite == 0U && (d_sum_sq == nullptr || isfinite(*d_sum_sq))) {
        *d_step_t = *d_step_t + 1U;
        if (d_epoch_grad_stats != nullptr && d_sum_sq != nullptr) {
            using G = EpochGradStatSlot;
            const float gs = (d_opt_dyn != nullptr) ? d_opt_dyn[2] : grad_scale;
            const float gn = (gs > 0.0f) ? (sqrtf(fmaxf(0.0f, *d_sum_sq)) * gs) : 0.0f;
            d_epoch_grad_stats[slot_idx(G::Sum)] += gn;
            d_epoch_grad_stats[slot_idx(G::Max)] = fmaxf(d_epoch_grad_stats[slot_idx(G::Max)], gn);
            if (max_grad_norm > 0.0f && gn > max_grad_norm) {
                d_epoch_grad_stats[slot_idx(G::Clipped)] += 1.0f;
            }
            d_epoch_grad_stats[slot_idx(G::Count)] += 1.0f;
            if (d_sum_sq_parts != nullptr) {
                d_epoch_grad_stats[slot_idx(G::EncSum)] +=
                    (gs > 0.0f) ? (sqrtf(fmaxf(0.0f, d_sum_sq_parts[0])) * gs) : 0.0f;
                d_epoch_grad_stats[slot_idx(G::ActorSum)] +=
                    (gs > 0.0f) ? (sqrtf(fmaxf(0.0f, d_sum_sq_parts[1])) * gs) : 0.0f;
                d_epoch_grad_stats[slot_idx(G::CriticSum)] +=
                    (gs > 0.0f) ? (sqrtf(fmaxf(0.0f, d_sum_sq_parts[2])) * gs) : 0.0f;
            }
        }
    } else if (d_epoch_nonfinite != nullptr) {
        *d_epoch_nonfinite = *d_epoch_nonfinite + 1U;
    }
}

}  // namespace

void launch_accum_epoch_metrics(
    const float* d_mb_metrics6,
    const std::uint32_t* d_mb_actor_rows,
    float* d_epoch_metrics6,
    std::uint64_t* d_epoch_actor_rows,
    cudaStream_t stream,
    std::uint32_t* d_mb_cursor,
    float* d_first_mb_kl2,
    const float* d_mb_exact_kl,
    float* d_epoch_exact_kl
) {
    accum_epoch_metrics_kernel<<<1U, 32U, 0, stream>>>(
        d_mb_metrics6,
        d_mb_actor_rows,
        d_epoch_metrics6,
        d_epoch_actor_rows,
        d_mb_cursor,
        d_first_mb_kl2,
        d_mb_exact_kl,
        d_epoch_exact_kl
    );
}

void launch_gradnorm_and_adamw_vec4(
    float* fp32_master,
    float* adam_m,
    float* adam_v,
    const float* grad_fp32,
    __nv_bfloat16* bf16_compute,
    std::size_t padded_numel,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float max_grad_norm,
    float* d_sum_sq,
    std::uint32_t* d_step_nonfinite,
    std::uint32_t* d_epoch_nonfinite,
    std::uint32_t* d_step_t,
    cudaStream_t stream,
    float min_lr,
    std::uint32_t warmup_steps,
    std::uint32_t total_steps,
    std::size_t start_elem,
    float grad_scale,
    const float* d_opt_dyn,
    float* d_epoch_grad_stats,
    float* d_sum_sq_parts,
    std::size_t actor_elem,
    std::size_t critic_elem,
    float enc_lr_scale,
    float anchor_wd,
    const float* d_anchor_fp32,
    const std::uint32_t* d_wd_mask
) {
    if (padded_numel == 0U) {
        return;
    }
    const std::size_t n4 = padded_numel / 4U;
    const std::size_t start_n4 = (start_elem / 4U <= n4) ? (start_elem / 4U) : n4;
    const std::size_t actor_n4 = std::min(actor_elem / 4U, n4);
    const std::size_t critic_n4 = std::min(std::max(critic_elem / 4U, actor_n4), n4);
    if (reinterpret_cast<const std::byte*>(d_step_nonfinite) ==
        reinterpret_cast<const std::byte*>(d_sum_sq) + sizeof(float)) {
        (void)cudaMemsetAsync(d_sum_sq, 0, sizeof(float) + sizeof(std::uint32_t), stream);
    } else {
        (void)cudaMemsetAsync(d_sum_sq, 0, sizeof(float), stream);
        (void)cudaMemsetAsync(d_step_nonfinite, 0, sizeof(std::uint32_t), stream);
    }
    if (d_sum_sq_parts != nullptr) {
        (void)cudaMemsetAsync(d_sum_sq_parts, 0, 3U * sizeof(float), stream);
    }
    gradnorm_partial_kernel<<<query_device_profile().sm_grid(3U), 256U, 0, stream>>>(
        grad_fp32,
        start_n4,
        actor_n4,
        critic_n4,
        n4,
        d_sum_sq,
        d_step_nonfinite,
        d_sum_sq_parts
    );
    const AdamwHyper hp{
        lr,
        min_lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        max_grad_norm,
        grad_scale,
        enc_lr_scale,
        anchor_wd,
        warmup_steps,
        total_steps
    };
    adamw_vec4_kernel<<<query_device_profile().sm_grid(6U), 256U, 0, stream>>>(
        fp32_master,
        adam_m,
        adam_v,
        grad_fp32,
        bf16_compute,
        start_n4,
        actor_n4,
        critic_n4,
        n4,
        hp,
        d_sum_sq,
        d_step_nonfinite,
        d_step_t,
        d_opt_dyn,
        d_anchor_fp32,
        d_wd_mask
    );
    increment_step_if_finite_kernel<<<1, 1, 0, stream>>>(
        d_step_nonfinite,
        d_epoch_nonfinite,
        d_step_t,
        d_sum_sq,
        d_opt_dyn,
        d_sum_sq_parts,
        grad_scale,
        max_grad_norm,
        d_epoch_grad_stats
    );
}

}  // namespace kernels

}  // namespace hydra3
