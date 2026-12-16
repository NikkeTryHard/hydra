#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v8_cd1_schur_common.cuh"
#include "hydra3/kernels/v8_belief_cd1.cuh"

namespace hydra3::kernels::v8 {

namespace {

__device__ __forceinline__ bool cd1_entry_is_free(
    bool row_act,
    bool col_act,
    float prob,
    const float* cap_ptr,
    int offset,
    float box_eps
) noexcept {
    if (!row_act || !col_act) {
        return false;
    }
    if (cap_ptr == nullptr) {
        return true;
    }
    const float cap = cap_ptr[offset];
    return (cap > 0.0f) && (prob < (cap - box_eps));
}

}  // namespace

__global__ void __launch_bounds__(detail::kCd1BlockThreads, 8) v8_cd1_schur_4x4_vjp_bwd_kernel(
    Cd1SchurBwdConfig cfg,
    Cd1BwdViews v
) {
    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5U);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int state = static_cast<int>(blockIdx.x) * detail::kCd1WarpsPerCta + warp_in_cta;
    if (state >= cfg.batch) {
        return;
    }

    const bool has_c1 = (lane < detail::kCd1SecondColCutoff);
    const int c0 = lane;
    const int c1 = detail::kCd1WarpSize + lane;
    const std::size_t state_u = static_cast<std::size_t>(state);
    const std::size_t mat_off = state_u * static_cast<std::size_t>(kCd1StateFloats);

    const float* probs = v.probs_4x37 + mat_off;
    const float* r_ptr = (v.row_sums_4 != nullptr)
        ? (v.row_sums_4 + state_u * static_cast<std::size_t>(kCd1Zones))
        : nullptr;
    const float* u_ptr = (v.col_sums_37 != nullptr)
        ? (v.col_sums_37 + state_u * static_cast<std::size_t>(kCd1Faces37))
        : nullptr;
    const float* cap_ptr =
        (v.box_cap_4x37_opt != nullptr) ? (v.box_cap_4x37_opt + mat_off) : nullptr;
    const float* d_in = v.d_probs_or_targets_4x37 + mat_off;

    const float p0_0 = probs[0 * kCd1Faces37 + c0];
    const float p0_1 = probs[1 * kCd1Faces37 + c0];
    const float p0_2 = probs[2 * kCd1Faces37 + c0];
    const float p0_3 = probs[3 * kCd1Faces37 + c0];
    const float p1_0 = has_c1 ? probs[0 * kCd1Faces37 + c1] : 0.0f;
    const float p1_1 = has_c1 ? probs[1 * kCd1Faces37 + c1] : 0.0f;
    const float p1_2 = has_c1 ? probs[2 * kCd1Faces37 + c1] : 0.0f;
    const float p1_3 = has_c1 ? probs[3 * kCd1Faces37 + c1] : 0.0f;

    const bool row_act_0 =
        (r_ptr != nullptr) ? (r_ptr[0] > 0.0f) : (detail::cd1_warp_reduce_sum(p0_0 + p1_0) > 0.0f);
    const bool row_act_1 =
        (r_ptr != nullptr) ? (r_ptr[1] > 0.0f) : (detail::cd1_warp_reduce_sum(p0_1 + p1_1) > 0.0f);
    const bool row_act_2 =
        (r_ptr != nullptr) ? (r_ptr[2] > 0.0f) : (detail::cd1_warp_reduce_sum(p0_2 + p1_2) > 0.0f);
    const bool row_act_3 =
        (r_ptr != nullptr) ? (r_ptr[3] > 0.0f) : (detail::cd1_warp_reduce_sum(p0_3 + p1_3) > 0.0f);

    const bool col_act_0 =
        (u_ptr != nullptr) ? (u_ptr[c0] > 0.0f) : ((p0_0 + p0_1 + p0_2 + p0_3) > 0.0f);
    const bool col_act_1 =
        has_c1 && ((u_ptr != nullptr) ? (u_ptr[c1] > 0.0f) : ((p1_0 + p1_1 + p1_2 + p1_3) > 0.0f));

    const float box_eps = fmaxf(cfg.box_eps, 0.0f);
    const bool f0_0 =
        cd1_entry_is_free(row_act_0, col_act_0, p0_0, cap_ptr, 0 * kCd1Faces37 + c0, box_eps);
    const bool f0_1 =
        cd1_entry_is_free(row_act_1, col_act_0, p0_1, cap_ptr, 1 * kCd1Faces37 + c0, box_eps);
    const bool f0_2 =
        cd1_entry_is_free(row_act_2, col_act_0, p0_2, cap_ptr, 2 * kCd1Faces37 + c0, box_eps);
    const bool f0_3 =
        cd1_entry_is_free(row_act_3, col_act_0, p0_3, cap_ptr, 3 * kCd1Faces37 + c0, box_eps);
    const bool f1_0 =
        cd1_entry_is_free(row_act_0, col_act_1, p1_0, cap_ptr, 0 * kCd1Faces37 + c1, box_eps);
    const bool f1_1 =
        cd1_entry_is_free(row_act_1, col_act_1, p1_1, cap_ptr, 1 * kCd1Faces37 + c1, box_eps);
    const bool f1_2 =
        cd1_entry_is_free(row_act_2, col_act_1, p1_2, cap_ptr, 2 * kCd1Faces37 + c1, box_eps);
    const bool f1_3 =
        cd1_entry_is_free(row_act_3, col_act_1, p1_3, cap_ptr, 3 * kCd1Faces37 + c1, box_eps);

    const float w0_0 = f0_0 ? fmaxf(p0_0, 0.0f) : 0.0f;
    const float w0_1 = f0_1 ? fmaxf(p0_1, 0.0f) : 0.0f;
    const float w0_2 = f0_2 ? fmaxf(p0_2, 0.0f) : 0.0f;
    const float w0_3 = f0_3 ? fmaxf(p0_3, 0.0f) : 0.0f;
    const float w1_0 = f1_0 ? fmaxf(p1_0, 0.0f) : 0.0f;
    const float w1_1 = f1_1 ? fmaxf(p1_1, 0.0f) : 0.0f;
    const float w1_2 = f1_2 ? fmaxf(p1_2, 0.0f) : 0.0f;
    const float w1_3 = f1_3 ? fmaxf(p1_3, 0.0f) : 0.0f;

    const float u0_free = w0_0 + w0_1 + w0_2 + w0_3;
    const float u1_free = w1_0 + w1_1 + w1_2 + w1_3;
    const float inv_u0 = (u0_free > 0.0f) ? (1.0f / u0_free) : 0.0f;
    const float inv_u1 = (u1_free > 0.0f) ? (1.0f / u1_free) : 0.0f;

    const float g0_0 = d_in[0 * kCd1Faces37 + c0];
    const float g0_1 = d_in[1 * kCd1Faces37 + c0];
    const float g0_2 = d_in[2 * kCd1Faces37 + c0];
    const float g0_3 = d_in[3 * kCd1Faces37 + c0];
    const float g1_0 = has_c1 ? d_in[0 * kCd1Faces37 + c1] : 0.0f;
    const float g1_1 = has_c1 ? d_in[1 * kCd1Faces37 + c1] : 0.0f;
    const float g1_2 = has_c1 ? d_in[2 * kCd1Faces37 + c1] : 0.0f;
    const float g1_3 = has_c1 ? d_in[3 * kCd1Faces37 + c1] : 0.0f;

    float eff_scale = cfg.loss_scale;
    if (cfg.normalize_by_unseen) {
        const float n_unseen = (r_ptr != nullptr)
            ? fmaxf(r_ptr[0] + r_ptr[1] + r_ptr[2] + r_ptr[3], 1.0f)
            : fmaxf(
                  detail::cd1_warp_reduce_sum(
                      (p0_0 + p0_1 + p0_2 + p0_3) + (p1_0 + p1_1 + p1_2 + p1_3)
                  ),
                  1.0f
              );
        eff_scale = cfg.loss_scale / n_unseen;
    }

    float h0_0 = 0.0f;
    float h0_1 = 0.0f;
    float h0_2 = 0.0f;
    float h0_3 = 0.0f;
    float h1_0 = 0.0f;
    float h1_1 = 0.0f;
    float h1_2 = 0.0f;
    float h1_3 = 0.0f;
    if (cfg.fused_kl_mode) {
        const float neg_scale = -eff_scale;
        if (u0_free > 0.0f) {
            h0_0 = f0_0 ? (neg_scale * g0_0) : 0.0f;
            h0_1 = f0_1 ? (neg_scale * g0_1) : 0.0f;
            h0_2 = f0_2 ? (neg_scale * g0_2) : 0.0f;
            h0_3 = f0_3 ? (neg_scale * g0_3) : 0.0f;
        }
        if (u1_free > 0.0f) {
            h1_0 = f1_0 ? (neg_scale * g1_0) : 0.0f;
            h1_1 = f1_1 ? (neg_scale * g1_1) : 0.0f;
            h1_2 = f1_2 ? (neg_scale * g1_2) : 0.0f;
            h1_3 = f1_3 ? (neg_scale * g1_3) : 0.0f;
        }
    } else {
        const float scale = eff_scale;
        h0_0 = scale * w0_0 * g0_0;
        h0_1 = scale * w0_1 * g0_1;
        h0_2 = scale * w0_2 * g0_2;
        h0_3 = scale * w0_3 * g0_3;
        h1_0 = scale * w1_0 * g1_0;
        h1_1 = scale * w1_1 * g1_1;
        h1_2 = scale * w1_2 * g1_2;
        h1_3 = scale * w1_3 * g1_3;
    }

    const float c0_sum = h0_0 + h0_1 + h0_2 + h0_3;
    const float c1_sum = h1_0 + h1_1 + h1_2 + h1_3;

    const float s01 = detail::cd1_warp_reduce_sum(-(w0_0 * w0_1 * inv_u0 + w1_0 * w1_1 * inv_u1));
    const float s02 = detail::cd1_warp_reduce_sum(-(w0_0 * w0_2 * inv_u0 + w1_0 * w1_2 * inv_u1));
    const float s03 = detail::cd1_warp_reduce_sum(-(w0_0 * w0_3 * inv_u0 + w1_0 * w1_3 * inv_u1));
    const float s12 = detail::cd1_warp_reduce_sum(-(w0_1 * w0_2 * inv_u0 + w1_1 * w1_2 * inv_u1));
    const float s13 = detail::cd1_warp_reduce_sum(-(w0_1 * w0_3 * inv_u0 + w1_1 * w1_3 * inv_u1));
    const float s23 = detail::cd1_warp_reduce_sum(-(w0_2 * w0_3 * inv_u0 + w1_2 * w1_3 * inv_u1));

    const float b0 = detail::cd1_warp_reduce_sum(
        (-h0_0 + w0_0 * c0_sum * inv_u0) + (-h1_0 + w1_0 * c1_sum * inv_u1)
    );
    const float b1 = detail::cd1_warp_reduce_sum(
        (-h0_1 + w0_1 * c0_sum * inv_u0) + (-h1_1 + w1_1 * c1_sum * inv_u1)
    );
    const float b2 = detail::cd1_warp_reduce_sum(
        (-h0_2 + w0_2 * c0_sum * inv_u0) + (-h1_2 + w1_2 * c1_sum * inv_u1)
    );
    const float b3 = detail::cd1_warp_reduce_sum(
        (-h0_3 + w0_3 * c0_sum * inv_u0) + (-h1_3 + w1_3 * c1_sum * inv_u1)
    );

    float mu0 = 0.0f;
    float mu1 = 0.0f;
    float mu2 = 0.0f;
    float mu3 = 0.0f;
    if (lane == 0) {
        const float damp = fmaxf(cfg.tikhonov_damp, 1.0e-12f);
        const auto sys =
            detail::make_laplacian_schur4(s01, s02, s03, s12, s13, s23, b0, b1, b2, b3, damp);
        const auto sol = detail::solve_spd_4x4_cholesky(sys);
        mu0 = sol.x0;
        mu1 = sol.x1;
        mu2 = sol.x2;
        mu3 = sol.x3;
    }
    mu0 = __shfl_sync(detail::kCd1FullWarpMask, mu0, 0);
    mu1 = __shfl_sync(detail::kCd1FullWarpMask, mu1, 0);
    mu2 = __shfl_sync(detail::kCd1FullWarpMask, mu2, 0);
    mu3 = __shfl_sync(detail::kCd1FullWarpMask, mu3, 0);

    const float nu0 = -(c0_sum + w0_0 * mu0 + w0_1 * mu1 + w0_2 * mu2 + w0_3 * mu3) * inv_u0;
    const float nu1 = -(c1_sum + w1_0 * mu0 + w1_1 * mu1 + w1_2 * mu2 + w1_3 * mu3) * inv_u1;

    float* d_out = v.d_logits_4x37_out + mat_off;
    d_out[0 * kCd1Faces37 + c0] = h0_0 + w0_0 * (mu0 + nu0);
    d_out[1 * kCd1Faces37 + c0] = h0_1 + w0_1 * (mu1 + nu0);
    d_out[2 * kCd1Faces37 + c0] = h0_2 + w0_2 * (mu2 + nu0);
    d_out[3 * kCd1Faces37 + c0] = h0_3 + w0_3 * (mu3 + nu0);
    if (has_c1) {
        d_out[0 * kCd1Faces37 + c1] = h1_0 + w1_0 * (mu0 + nu1);
        d_out[1 * kCd1Faces37 + c1] = h1_1 + w1_1 * (mu1 + nu1);
        d_out[2 * kCd1Faces37 + c1] = h1_2 + w1_2 * (mu2 + nu1);
        d_out[3 * kCd1Faces37 + c1] = h1_3 + w1_3 * (mu3 + nu1);
    }
}

void launch_v8_cd1_schur_4x4_vjp_bwd(
    const Cd1SchurBwdConfig& cfg,
    const Cd1BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || v.probs_4x37 == nullptr || v.d_probs_or_targets_4x37 == nullptr ||
        v.d_logits_4x37_out == nullptr) {
        return;
    }
    const unsigned blocks =
        static_cast<unsigned>((cfg.batch + detail::kCd1WarpsPerCta - 1) / detail::kCd1WarpsPerCta);
    v8_cd1_schur_4x4_vjp_bwd_kernel<<<blocks, detail::kCd1BlockThreads, 0, stream>>>(cfg, v);
}

}  // namespace hydra3::kernels::v8
