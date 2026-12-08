#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/device_profile.hpp"
#include "hydra3/v71/arch/g4_opt.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/kernel_ops.cuh"
#include "hydra3/v71/kernel_views.cuh"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

namespace {

constexpr int kMaxAttnResSources = 32;
constexpr int kL2PinH100 = 16;

[[nodiscard]] bool is_aligned16(const void* p) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U);
}

[[nodiscard]] int select_h100_l2_pin_slices(int rows, int width) noexcept {
    const std::size_t l2_bytes = hydra3::query_device_profile().l2_bytes;
    const std::size_t slice_bytes = static_cast<std::size_t>(static_cast<std::uint32_t>(rows)) *
        static_cast<std::size_t>(static_cast<std::uint32_t>(width)) * sizeof(__nv_bfloat16);
    if (slice_bytes == 0U || l2_bytes == 0U) {
        return 1;
    }
    if (slice_bytes * 4U > l2_bytes) {
        return 0;
    }
    const std::size_t budget = (l2_bytes * 85U) / 100U;
    return static_cast<int>(
        std::clamp<std::size_t>(budget / slice_bytes, 1U, static_cast<std::size_t>(kL2PinH100))
    );
}

// ---------------------------------------------------------------------------
// Hopper H100 (sm_90a) tier dispatch wrappers with clean fallbacks
// ---------------------------------------------------------------------------

void h100_bc_gather_minibatch(
    const BcV71GatherConfig& cfg,
    const BcV71GatherViews& v,
    cudaStream_t s
) {
    if (cfg.batch <= 0 || v.row_idx == nullptr) {
        if (v.dst_total_cands != nullptr) {
            (void)cudaMemsetAsync(v.dst_total_cands, 0, sizeof(std::uint32_t), s);
        }
        return;
    }
    const bool has_payload_dst =
        (v.dst_tok_f32 != nullptr) || (v.dst_desc != nullptr) || (v.dst_b1 != nullptr);
    const bool tok_ok =
        (cfg.token_elems == 0) || ((cfg.token_elems > 0) && ((cfg.token_elems & 7) == 0));
    const bool h100_payload_ok = has_payload_dst && tok_ok && is_aligned16(v.src_tok) &&
        is_aligned16(v.dst_tok_f32) && is_aligned16(v.src_desc) && is_aligned16(v.dst_desc);
    if (h100_payload_ok) {
        // Compute dst_off / dst_lc / scalar metadata first via common offsets pass (payload dsts
        // nulled so only offsets and scalar targets are written), then launch the vectorized
        // Hopper payload kernel.
        BcV71GatherViews offsets_only = v;
        offsets_only.dst_tok_f32 = nullptr;
        offsets_only.dst_desc = nullptr;
        offsets_only.dst_b1 = nullptr;
        common_impl::launch_v71_bc_gather_minibatch_common(cfg, offsets_only, s);
        if (try_launch_v71_bc_gather_payload_h100(cfg, v, s)) {
            return;
        }
    }
    common_impl::launch_v71_bc_gather_minibatch_common(cfg, v, s);
}

void h100_belief_bilinear_fwd(
    const BeliefV71Config& c,
    const BeliefV71FwdViews& v,
    cudaStream_t s
) {
    if (c.batch <= 0 || c.rank <= 0) {
        return;
    }
    const bool has_b1 =
        (v.b1_tile != nullptr && v.b1_seat != nullptr && v.b1_logits_out != nullptr);
    const bool has_b2b =
        (v.b2b_tile != nullptr && v.b2b_seat != nullptr && v.b2b_logits_out != nullptr);
    if (!has_b1 && !has_b2b) {
        return;
    }
    if (!try_launch_v71_belief_bilinear_fwd_h100(c, v, s)) {
        common_impl::launch_v71_belief_bilinear_fwd_common(c, v, s);
    }
}

void h100_belief_bilinear_bwd(
    const BeliefV71Config& c,
    const BeliefV71BwdViews& v,
    cudaStream_t s
) {
    if (c.batch <= 0 || c.rank <= 0) {
        return;
    }
    if (!try_launch_v71_belief_bilinear_bwd_h100(c, v, s)) {
        common_impl::launch_v71_belief_bilinear_bwd_common(c, v, s);
    }
}

void h100_grad_norm_sq(
    const float* g,
    std::size_t n,
    float* norm_sq,
    std::uint32_t* nonfin,
    cudaStream_t s,
    float scale
) {
    const bool h100_ok =
        (n > 0U) && (g != nullptr) && is_aligned16(g) && (norm_sq != nullptr || nonfin != nullptr);
    if (h100_ok) {
        if (norm_sq != nullptr) {
            (void)cudaMemsetAsync(norm_sq, 0, sizeof(float), s);
        }
        if (nonfin != nullptr) {
            (void)cudaMemsetAsync(nonfin, 0, sizeof(std::uint32_t), s);
        }
        if (try_launch_v71_grad_norm_sq_h100(g, n, norm_sq, nonfin, s, scale)) {
            return;
        }
    }
    common_impl::launch_v71_grad_norm_sq_common(g, n, norm_sq, nonfin, s, scale);
}

void h100_cautious_adamw_step(
    const CautiousAdamWConfig& cfg,
    const CautiousAdamWViews& v,
    float bc1_inv,
    float bc2_inv,
    cudaStream_t s
) {
    if (cfg.total_numel == 0U || v.param_f32 == nullptr || v.grad_f32 == nullptr ||
        v.m_f32 == nullptr || v.v_f32 == nullptr) {
        return;
    }
    if (cfg.lr_enc <= 0.0F && cfg.lr_scorer <= 0.0F && cfg.lr_critic <= 0.0F) {
        return;
    }
    if (!try_launch_v71_cautious_adamw_step_h100(cfg, v, bc1_inv, bc2_inv, s)) {
        common_impl::launch_v71_cautious_adamw_step_common(cfg, v, bc1_inv, bc2_inv, s);
    }
}

void h100_pma4_fwd(const Pma4Config& c, const Pma4FwdViews& v, cudaStream_t s) {
    if (!try_launch_v71_pma4_fwd_h100(c, v, s)) {
        common_impl::launch_v71_pma4_fwd_common(c, v, s);
    }
}

void h100_pma4_bwd(const Pma4Config& c, const Pma4BwdViews& v, cudaStream_t s) {
    if (!try_launch_v71_pma4_bwd_h100(c, v, s)) {
        common_impl::launch_v71_pma4_bwd_common(c, v, s);
    }
}

void h100_scorer_edit_gather_fwd(
    const ScorerEditV71Config& cfg,
    const ScorerEditV71FwdViews& v,
    cudaStream_t s
) {
    if (cfg.width <= 0) {
        return;
    }
    if (try_launch_v71_scorer_edit_gather_fwd_h100(cfg, v, s)) {
        const int eff_cap = (cfg.cand_cap >= cfg.total_cands) ? cfg.cand_cap : cfg.total_cands;
        if (eff_cap > cfg.total_cands) {
            const std::size_t r0 =
                static_cast<std::size_t>((cfg.total_cands > 0) ? cfg.total_cands : 0);
            const std::size_t n_pad = static_cast<std::size_t>(eff_cap) - r0;
            const std::size_t w_sz = static_cast<std::size_t>(cfg.width);
            auto zero_tail = [&](auto* dst, std::size_t mult) {
                if (dst != nullptr) {
                    (void)cudaMemsetAsync(
                        dst + r0 * mult * w_sz,
                        0,
                        n_pad * mult * w_sz * sizeof(*dst),
                        s
                    );
                }
            };
            zero_tail(v.edit_in_out, 6U);
            zero_tail(v.desc_in_out, 4U);
            zero_tail(v.edit_in_bf16_out, 6U);
            zero_tail(v.desc_in_bf16_out, 4U);
        }
        return;
    }
    common_impl::launch_v71_scorer_edit_gather_fwd_common(cfg, v, s);
}

void h100_scorer_edit_gather_bwd(
    const ScorerEditV71Config& c,
    const ScorerEditV71BwdViews& v,
    cudaStream_t s
) {
    if (!try_launch_v71_scorer_edit_gather_bwd_h100(c, v, s)) {
        common_impl::launch_v71_scorer_edit_gather_bwd_common(c, v, s);
    }
}

void h100_scorer_dot_softcap_bwd(const SoftCapConfig& c, const SoftCapBwdViews& v, cudaStream_t s) {
    if (!try_launch_v71_scorer_dot_softcap_bwd_h100(c, v, s)) {
        common_impl::launch_v71_scorer_dot_softcap_bwd_common(c, v, s);
    }
}

void h100_attn_g1_fwd_bf16(const AttnG1Config& c, const AttnG1TcBf16FwdViews& v, cudaStream_t s) {
    if (!try_launch_v71_attn_g1_fwd_tc_h100(c, v, s)) {
        g4_impl::launch_v71_attn_g1_fwd_tc_g4_impl(c, v, s);
    }
}

void h100_attn_g1_bwd_bf16(const AttnG1Config& c, const AttnG1TcBf16BwdViews& v, cudaStream_t s) {
    if (!try_launch_v71_attn_g1_bwd_tc_h100(c, v, s)) {
        g4_impl::launch_v71_attn_g1_bwd_tc_g4_impl(c, v, s);
    }
}

void h100_rmsnorm_fwd_bf16(const RmsNormConfig& c, const RmsNormBf16FwdViews& v, cudaStream_t s) {
    if (c.rows > 0 && ((v.y_f32_out != nullptr) || (v.y_bf16_out != nullptr)) &&
        try_launch_v71_rmsnorm_fwd_bf16_h100(c, v, s)) {
        return;
    }
    g4_impl::launch_v71_rmsnorm_fwd_bf16_g4_impl(c, v, s);
}

void h100_rmsnorm_bwd_bf16(const RmsNormConfig& c, const RmsNormBf16BwdViews& v, cudaStream_t s) {
    if (!try_launch_v71_rmsnorm_bwd_bf16_h100(c, v, s)) {
        g4_impl::launch_v71_rmsnorm_bwd_bf16_g4_impl(c, v, s);
    }
}

void h100_gelu_erff_fwd_bf16(const GeluErffConfig& c, const GeluBf16Views& v, cudaStream_t s) {
    if (!try_launch_v71_gelu_erff_fwd_bf16_h100(c, v, s)) {
        g4_impl::launch_v71_gelu_erff_fwd_bf16_g4_impl(c, v, s);
    }
}

void h100_gelu_erff_bwd_bf16(const GeluErffConfig& c, const GeluBf16Views& v, cudaStream_t s) {
    if (!try_launch_v71_gelu_erff_bwd_bf16_h100(c, v, s)) {
        g4_impl::launch_v71_gelu_erff_bwd_bf16_g4_impl(c, v, s);
    }
}

[[nodiscard]] bool qk_stride_ok(const QkRmsNormConfig& c) noexcept {
    return c.rows > 0 && c.heads > 0 && c.head_dim > 0 &&
        (c.qgkv_stride == 0 || c.qgkv_stride >= 4 * c.heads * c.head_dim);
}

void h100_qk_rmsnorm_fwd_bf16(
    const QkRmsNormConfig& c,
    const QkRmsNormBf16FwdViews& v,
    cudaStream_t s
) {
    if (!qk_stride_ok(c) || !try_launch_v71_qk_rmsnorm_fwd_bf16_h100(c, v, s)) {
        g4_impl::launch_v71_qk_rmsnorm_fwd_bf16_g4_impl(c, v, s);
    }
}

void h100_qk_rmsnorm_bwd_bf16(
    const QkRmsNormConfig& c,
    const QkRmsNormBf16BwdViews& v,
    cudaStream_t s
) {
    if (!qk_stride_ok(c) || !try_launch_v71_qk_rmsnorm_bwd_bf16_h100(c, v, s)) {
        g4_impl::launch_v71_qk_rmsnorm_bwd_bf16_g4_impl(c, v, s);
    }
}

void h100_attnres_rmsnorm_fwd_bf16(
    const SublayerAttnResConfig& c,
    const AttnResRmsNormBf16FwdViews& v,
    cudaStream_t s
) {
    if (c.rows <= 0 || c.width <= 0 || c.num_sources <= 0) {
        return;
    }
    if (c.num_sources > kMaxAttnResSources || v.v_bank_bf16 == nullptr) {
        throw std::invalid_argument("attnres_rms_fwd_g4");
    }
    const int l2_pin = select_h100_l2_pin_slices(c.rows, c.width);
    if (!try_launch_v71_attnres_rmsnorm_fwd_bf16_h100(c, v, l2_pin, s)) {
        g4_impl::launch_v71_attnres_rmsnorm_fwd_bf16_g4_impl(c, v, s);
    }
}

void h100_attnres_pull_postnorm_bwd_bf16(
    const SublayerAttnResConfig& c,
    const AttnResPullPostNormBf16BwdViews& v,
    cudaStream_t s
) {
    if (c.rows <= 0 || c.width <= 0) {
        return;
    }
    const int tq = (v.total_queries > 0) ? v.total_queries : c.total_queries;
    const int nq = (tq > 0) ? tq : c.num_sources;
    const int sk = v.src_index;
    const bool need_post =
        (v.dx_f32_out != nullptr) || (v.dx_bf16_out != nullptr) || (v.dgamma_post != nullptr);
    const void* px = (v.post_x_bf16_in != nullptr) ? static_cast<const void*>(v.post_x_bf16_in)
                                                   : static_cast<const void*>(v.post_x_in);
    if (nq < 1 || nq > kMaxAttnResSources || sk < 0 || sk >= nq || v.v_bank_bf16 == nullptr ||
        v.dy_bank_bf16 == nullptr || (need_post && px == nullptr) ||
        (nq > 1 && v.alpha_bank == nullptr)) {
        throw std::invalid_argument("v71_attnres_pull_postnorm_bwd_bf16_g4 invalid args");
    }
    const int l2_pin = select_h100_l2_pin_slices(c.rows, c.width);
    if (!try_launch_v71_attnres_pull_postnorm_bwd_bf16_h100(c, v, nq, l2_pin, s)) {
        g4_impl::launch_v71_attnres_pull_postnorm_bwd_bf16_g4_impl(c, v, s);
    }
}

void h100_attnres_dq_bf16(
    const SublayerAttnResConfig& c,
    const AttnResDqBf16Views& v,
    cudaStream_t s
) {
    if (c.rows <= 0 || c.width <= 0 || v.num_dq <= 0) {
        return;
    }
    if (v.coeff_bf16 == nullptr || v.v_src_bf16 == nullptr || v.dq_out == nullptr) {
        throw std::invalid_argument("v71_attnres_dq_bf16_g4 invalid args");
    }
    if (!try_launch_v71_attnres_dq_bf16_h100(c, v, s)) {
        g4_impl::launch_v71_attnres_dq_bf16_g4_impl(c, v, s);
    }
}

}  // namespace

// ============================================================================
// Explicit Per-GPU Dispatch Tables
// ============================================================================

const V71KernelOps& get_v71_kernel_ops(hydra3::GpuArchTier tier) noexcept {
    static constexpr V71KernelOps kGenericOps{
        &common_impl::launch_v71_bc_gather_minibatch_common,
        &common_impl::launch_v71_belief_bilinear_fwd_common,
        &common_impl::launch_v71_belief_bilinear_bwd_common,
        &common_impl::launch_v71_grad_norm_sq_common,
        &common_impl::launch_v71_cautious_adamw_step_common,
        &common_impl::launch_v71_pma4_fwd_common,
        &common_impl::launch_v71_pma4_bwd_common,
        &common_impl::launch_v71_scorer_edit_gather_fwd_common,
        &common_impl::launch_v71_scorer_edit_gather_bwd_common,
        &common_impl::launch_v71_scorer_dot_softcap_bwd_common,
        &g4_impl::launch_v71_attn_g1_fwd_tc_g4_impl,
        &g4_impl::launch_v71_attn_g1_bwd_tc_g4_impl,
        &g4_impl::launch_v71_rmsnorm_fwd_bf16_g4_impl,
        &g4_impl::launch_v71_rmsnorm_bwd_bf16_g4_impl,
        &g4_impl::launch_v71_gelu_erff_fwd_bf16_g4_impl,
        &g4_impl::launch_v71_gelu_erff_bwd_bf16_g4_impl,
        &g4_impl::launch_v71_qk_rmsnorm_fwd_bf16_g4_impl,
        &g4_impl::launch_v71_qk_rmsnorm_bwd_bf16_g4_impl,
        &g4_impl::launch_v71_attnres_rmsnorm_fwd_bf16_g4_impl,
        &g4_impl::launch_v71_attnres_pull_postnorm_bwd_bf16_g4_impl,
        &g4_impl::launch_v71_attnres_dq_bf16_g4_impl,
    };
    static constexpr V71KernelOps kBlackwellG4Ops = kGenericOps;
    static constexpr V71KernelOps kHopperH100Ops{
        &h100_bc_gather_minibatch,
        &h100_belief_bilinear_fwd,
        &h100_belief_bilinear_bwd,
        &h100_grad_norm_sq,
        &h100_cautious_adamw_step,
        &h100_pma4_fwd,
        &h100_pma4_bwd,
        &h100_scorer_edit_gather_fwd,
        &h100_scorer_edit_gather_bwd,
        &h100_scorer_dot_softcap_bwd,
        &h100_attn_g1_fwd_bf16,
        &h100_attn_g1_bwd_bf16,
        &h100_rmsnorm_fwd_bf16,
        &h100_rmsnorm_bwd_bf16,
        &h100_gelu_erff_fwd_bf16,
        &h100_gelu_erff_bwd_bf16,
        &h100_qk_rmsnorm_fwd_bf16,
        &h100_qk_rmsnorm_bwd_bf16,
        &h100_attnres_rmsnorm_fwd_bf16,
        &h100_attnres_pull_postnorm_bwd_bf16,
        &h100_attnres_dq_bf16,
    };

    if (tier == hydra3::GpuArchTier::HopperH100) {
        return kHopperH100Ops;
    }
    if (tier == hydra3::GpuArchTier::BlackwellG4) {
        return kBlackwellG4Ops;
    }
    return kGenericOps;
}

const V71KernelOps& active_v71_kernel_ops() noexcept {
    return get_v71_kernel_ops(hydra3::query_device_profile().arch_tier);
}

// ============================================================================
// Public Common-Level Dispatch Wrappers (declared in bc.hpp & kernels.cuh)
// ============================================================================

void launch_v71_bc_gather_minibatch(
    const BcV71GatherConfig& cfg,
    const BcV71GatherViews& views,
    cudaStream_t stream
) {
    active_v71_kernel_ops().bc_gather_minibatch(cfg, views, stream);
}

void launch_v71_belief_bilinear_fwd(
    const BeliefV71Config& cfg,
    const BeliefV71FwdViews& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().belief_bilinear_fwd(cfg, v, s);
}

void launch_v71_belief_bilinear_bwd(
    const BeliefV71Config& cfg,
    const BeliefV71BwdViews& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().belief_bilinear_bwd(cfg, v, s);
}

void launch_v71_grad_norm_sq(
    const float* grad_f32,
    std::size_t total_numel,
    float* d_norm_sq_out,
    std::uint32_t* d_nonfinite_out,
    cudaStream_t s,
    float grad_scale
) {
    active_v71_kernel_ops()
        .grad_norm_sq(grad_f32, total_numel, d_norm_sq_out, d_nonfinite_out, s, grad_scale);
}

void launch_v71_cautious_adamw_step(
    const CautiousAdamWConfig& cfg,
    const CautiousAdamWViews& v,
    cudaStream_t s
) {
    if (cfg.total_numel == 0U || v.param_f32 == nullptr || v.grad_f32 == nullptr ||
        v.m_f32 == nullptr || v.v_f32 == nullptr) {
        return;
    }
    if (cfg.lr_enc <= 0.0F && cfg.lr_scorer <= 0.0F && cfg.lr_critic <= 0.0F) {
        return;
    }
    const std::uint32_t eff_step = (cfg.step > 0U) ? cfg.step : 1U;
    const double bc1 =
        1.0 - std::pow(static_cast<double>(cfg.beta1), static_cast<double>(eff_step));
    const double bc2 =
        1.0 - std::pow(static_cast<double>(cfg.beta2), static_cast<double>(eff_step));
    const float bc1_inv = static_cast<float>(1.0 / ((bc1 > 1.0e-12) ? bc1 : 1.0e-12));
    const float bc2_inv = static_cast<float>(1.0 / ((bc2 > 1.0e-12) ? bc2 : 1.0e-12));
    active_v71_kernel_ops().cautious_adamw_step(cfg, v, bc1_inv, bc2_inv, s);
}

void launch_v71_pma4_fwd(const Pma4Config& cfg, const Pma4FwdViews& v, cudaStream_t s) {
    active_v71_kernel_ops().pma4_fwd(cfg, v, s);
}

void launch_v71_pma4_bwd(const Pma4Config& cfg, const Pma4BwdViews& v, cudaStream_t s) {
    active_v71_kernel_ops().pma4_bwd(cfg, v, s);
}

void launch_v71_scorer_edit_gather_fwd(
    const ScorerEditV71Config& cfg,
    const ScorerEditV71FwdViews& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().scorer_edit_gather_fwd(cfg, v, s);
}

void launch_v71_scorer_edit_gather_bwd(
    const ScorerEditV71Config& cfg,
    const ScorerEditV71BwdViews& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().scorer_edit_gather_bwd(cfg, v, s);
}

void launch_v71_scorer_dot_softcap_bwd(
    const SoftCapConfig& cfg,
    const SoftCapBwdViews& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().scorer_dot_softcap_bwd(cfg, v, s);
}

// ============================================================================
// Public BF16 / G4 Dispatch Wrappers (declared in arch/g4_opt.cuh)
// ============================================================================

void launch_v71_attn_g1_fwd_tc_g4(
    const AttnG1Config& cfg,
    const AttnG1TcG4FwdViews& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().attn_g1_fwd_bf16(cfg, v, s);
}

void launch_v71_attn_g1_bwd_tc_g4(
    const AttnG1Config& cfg,
    const AttnG1TcG4BwdViews& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().attn_g1_bwd_bf16(cfg, v, s);
}

void launch_v71_rmsnorm_fwd_bf16_g4(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4FwdViews& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().rmsnorm_fwd_bf16(cfg, v, s);
}

void launch_v71_rmsnorm_bwd_bf16_g4(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4BwdViews& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().rmsnorm_bwd_bf16(cfg, v, s);
}

void launch_v71_gelu_erff_fwd_bf16_g4(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().gelu_erff_fwd_bf16(cfg, v, s);
}

void launch_v71_gelu_erff_bwd_bf16_g4(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().gelu_erff_bwd_bf16(cfg, v, s);
}

void launch_v71_attnres_dq_bf16_g4(
    const SublayerAttnResConfig& cfg,
    const AttnResDqBf16G4Views& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().attnres_dq_bf16(cfg, v, s);
}

void launch_v71_attnres_rmsnorm_fwd_bf16_g4(
    const SublayerAttnResConfig& cfg,
    const AttnResRmsNormBf16G4FwdViews& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().attnres_rmsnorm_fwd_bf16(cfg, v, s);
}

void launch_v71_attnres_pull_postnorm_bwd_bf16_g4(
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormBf16G4BwdViews& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().attnres_pull_postnorm_bwd_bf16(cfg, v, s);
}

void launch_v71_qk_rmsnorm_fwd_bf16_g4(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4FwdViews& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().qk_rmsnorm_fwd_bf16(cfg, v, s);
}

void launch_v71_qk_rmsnorm_bwd_bf16_g4(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4BwdViews& v,
    cudaStream_t s
) {
    active_v71_kernel_ops().qk_rmsnorm_bwd_bf16(cfg, v, s);
}

}  // namespace hydra3::v71::kernels
