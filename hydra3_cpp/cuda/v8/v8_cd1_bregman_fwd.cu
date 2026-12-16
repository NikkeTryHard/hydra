#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v8_cd1_schur_common.cuh"
#include "hydra3/kernels/v8_belief_cd1.cuh"

namespace hydra3::kernels::v8 {

namespace {

__device__ __forceinline__ bool bit_on(std::uint32_t mask, unsigned bit) noexcept {
    return ((mask >> bit) & 1U) != 0U;
}

__device__ __forceinline__ void cd1_row_project(
    float& z0,
    float& z1,
    bool act0,
    bool act1,
    float r_val,
    float eps
) noexcept {
    if (r_val <= 0.0f) {
        return;
    }
    float m_loc = detail::kCd1NegMax;
    if (act0) {
        m_loc = fmaxf(m_loc, z0);
    }
    if (act1) {
        m_loc = fmaxf(m_loc, z1);
    }
    const float m = detail::cd1_warp_reduce_max(m_loc);
    if (m <= detail::kCd1NegMax * 0.5f) {
        return;
    }
    const float s_loc = (act0 ? expf(z0 - m) : 0.0f) + (act1 ? expf(z1 - m) : 0.0f);
    const float delta = logf(r_val) - (m + logf(fmaxf(detail::cd1_warp_reduce_sum(s_loc), eps)));
    if (act0) {
        z0 += delta;
    }
    if (act1) {
        z1 += delta;
    }
}

__device__ __forceinline__ void cd1_col_project(
    float& z0,
    float& z1,
    float& z2,
    float& z3,
    std::uint32_t act_mask,
    unsigned shift,
    float u_val,
    float eps
) noexcept {
    if (u_val <= 0.0f) {
        return;
    }
    const bool a0 = bit_on(act_mask, shift + 0U);
    const bool a1 = bit_on(act_mask, shift + 1U);
    const bool a2 = bit_on(act_mask, shift + 2U);
    const bool a3 = bit_on(act_mask, shift + 3U);
    float m = detail::kCd1NegMax;
    if (a0) {
        m = fmaxf(m, z0);
    }
    if (a1) {
        m = fmaxf(m, z1);
    }
    if (a2) {
        m = fmaxf(m, z2);
    }
    if (a3) {
        m = fmaxf(m, z3);
    }
    if (m <= detail::kCd1NegMax * 0.5f) {
        return;
    }
    const float s = (a0 ? expf(z0 - m) : 0.0f) + (a1 ? expf(z1 - m) : 0.0f) +
        (a2 ? expf(z2 - m) : 0.0f) + (a3 ? expf(z3 - m) : 0.0f);
    const float gamma = logf(u_val) - (m + logf(fmaxf(s, eps)));
    if (a0) {
        z0 += gamma;
    }
    if (a1) {
        z1 += gamma;
    }
    if (a2) {
        z2 += gamma;
    }
    if (a3) {
        z3 += gamma;
    }
}

__device__ __forceinline__ void cd1_box_project(float& z, float& q, bool act, float cap) noexcept {
    if (!act) {
        return;
    }
    const float y = z + q;
    const float z_new = fminf(y, logf(cap));
    q = fmaxf(0.0f, y - z_new);
    z = z_new;
}

__device__ __forceinline__ float cd1_check_err(
    float z0_0,
    float z0_1,
    float z0_2,
    float z0_3,
    float z1_0,
    float z1_1,
    float z1_2,
    float z1_3,
    std::uint32_t act_mask,
    const float* r_ptr,
    float u0,
    float u1,
    bool has_c1
) noexcept {
    float row_err = 0.0f;
    float cs0 = 0.0f;
    float cs1 = 0.0f;
    auto acc_row = [&](float z0, float z1, unsigned b0, unsigned b1, float ri) {
        const float p0 = bit_on(act_mask, b0) ? expf(z0) : 0.0f;
        const float p1 = bit_on(act_mask, b1) ? expf(z1) : 0.0f;
        cs0 += p0;
        cs1 += p1;
        row_err = fmaxf(row_err, fabsf(detail::cd1_warp_reduce_sum(p0 + p1) - ri));
    };
    acc_row(z0_0, z1_0, 0U, 4U, r_ptr[0]);
    acc_row(z0_1, z1_1, 1U, 5U, r_ptr[1]);
    acc_row(z0_2, z1_2, 2U, 6U, r_ptr[2]);
    acc_row(z0_3, z1_3, 3U, 7U, r_ptr[3]);
    const float ec0 = (u0 > 0.0f) ? fabsf(cs0 - u0) : 0.0f;
    const float ec1 = (has_c1 && (u1 > 0.0f)) ? fabsf(cs1 - u1) : 0.0f;
    return fmaxf(row_err, detail::cd1_warp_reduce_max(fmaxf(ec0, ec1)));
}

}  // namespace

template <bool kHasBoxCap>
__global__ void __launch_bounds__(
    detail::kCd1BlockThreads,
    8
) v8_cd1_bregman_dykstra_4x37_fwd_kernel(Cd1BregmanConfig cfg, Cd1FwdViews v) {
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

    const float* r_ptr = v.row_sums_4 + state_u * static_cast<std::size_t>(kCd1Zones);
    const float* u_ptr = v.col_sums_37 + state_u * static_cast<std::size_t>(kCd1Faces37);
    const float u0 = u_ptr[c0];
    const float u1 = has_c1 ? u_ptr[c1] : 0.0f;

    std::uint32_t act_mask = 0U;
    for (int i = 0; i < kCd1Zones; ++i) {
        const float ri = r_ptr[i];
        const int off0 = i * kCd1Faces37 + c0;
        const bool ok0 =
            !kHasBoxCap || (v.box_cap_4x37_opt[mat_off + static_cast<std::size_t>(off0)] > 0.0f);
        if ((ri > 0.0f) && (u0 > 0.0f) && ok0) {
            act_mask |= 1U << static_cast<unsigned>(i);
        }
        const int off1 = i * kCd1Faces37 + c1;
        const bool ok1 = !kHasBoxCap ||
            (has_c1 && (v.box_cap_4x37_opt[mat_off + static_cast<std::size_t>(off1)] > 0.0f));
        if (has_c1 && (ri > 0.0f) && (u1 > 0.0f) && ok1) {
            act_mask |= 1U << static_cast<unsigned>(i + 4);
        }
    }

    const float* logits = v.logits_4x37 + mat_off;
    float z0_0 = bit_on(act_mask, 0U) ? logits[0 * kCd1Faces37 + c0] : 0.0f;
    float z0_1 = bit_on(act_mask, 1U) ? logits[1 * kCd1Faces37 + c0] : 0.0f;
    float z0_2 = bit_on(act_mask, 2U) ? logits[2 * kCd1Faces37 + c0] : 0.0f;
    float z0_3 = bit_on(act_mask, 3U) ? logits[3 * kCd1Faces37 + c0] : 0.0f;
    float z1_0 = bit_on(act_mask, 4U) ? logits[0 * kCd1Faces37 + c1] : 0.0f;
    float z1_1 = bit_on(act_mask, 5U) ? logits[1 * kCd1Faces37 + c1] : 0.0f;
    float z1_2 = bit_on(act_mask, 6U) ? logits[2 * kCd1Faces37 + c1] : 0.0f;
    float z1_3 = bit_on(act_mask, 7U) ? logits[3 * kCd1Faces37 + c1] : 0.0f;

    float q0_0 = 0.0f;
    float q0_1 = 0.0f;
    float q0_2 = 0.0f;
    float q0_3 = 0.0f;
    float q1_0 = 0.0f;
    float q1_1 = 0.0f;
    float q1_2 = 0.0f;
    float q1_3 = 0.0f;

    const float eps = fmaxf(cfg.eps, detail::kCd1MinEps);
    const int max_iters = (cfg.max_iters > 0) ? cfg.max_iters : 1;

    for (int iter = 0; iter < max_iters; ++iter) {
        cd1_row_project(z0_0, z1_0, bit_on(act_mask, 0U), bit_on(act_mask, 4U), r_ptr[0], eps);
        cd1_row_project(z0_1, z1_1, bit_on(act_mask, 1U), bit_on(act_mask, 5U), r_ptr[1], eps);
        cd1_row_project(z0_2, z1_2, bit_on(act_mask, 2U), bit_on(act_mask, 6U), r_ptr[2], eps);
        cd1_row_project(z0_3, z1_3, bit_on(act_mask, 3U), bit_on(act_mask, 7U), r_ptr[3], eps);

        cd1_col_project(z0_0, z0_1, z0_2, z0_3, act_mask, 0U, u0, eps);
        if (has_c1) {
            cd1_col_project(z1_0, z1_1, z1_2, z1_3, act_mask, 4U, u1, eps);
        }

        if constexpr (kHasBoxCap) {
            const float* cap = v.box_cap_4x37_opt + mat_off;
            cd1_box_project(z0_0, q0_0, bit_on(act_mask, 0U), cap[0 * kCd1Faces37 + c0]);
            cd1_box_project(z0_1, q0_1, bit_on(act_mask, 1U), cap[1 * kCd1Faces37 + c0]);
            cd1_box_project(z0_2, q0_2, bit_on(act_mask, 2U), cap[2 * kCd1Faces37 + c0]);
            cd1_box_project(z0_3, q0_3, bit_on(act_mask, 3U), cap[3 * kCd1Faces37 + c0]);
            if (has_c1) {
                cd1_box_project(z1_0, q1_0, bit_on(act_mask, 4U), cap[0 * kCd1Faces37 + c1]);
                cd1_box_project(z1_1, q1_1, bit_on(act_mask, 5U), cap[1 * kCd1Faces37 + c1]);
                cd1_box_project(z1_2, q1_2, bit_on(act_mask, 6U), cap[2 * kCd1Faces37 + c1]);
                cd1_box_project(z1_3, q1_3, bit_on(act_mask, 7U), cap[3 * kCd1Faces37 + c1]);
            }
        }

        if ((cfg.tol > 0.0f) &&
            (cd1_check_err(
                 z0_0,
                 z0_1,
                 z0_2,
                 z0_3,
                 z1_0,
                 z1_1,
                 z1_2,
                 z1_3,
                 act_mask,
                 r_ptr,
                 u0,
                 u1,
                 has_c1
             ) <= cfg.tol)) {
            break;
        }
    }

    float* probs_out = v.probs_4x37_out + mat_off;
    auto write_entry = [&](float z, unsigned bit, int off) {
        float val = bit_on(act_mask, bit) ? expf(z) : 0.0f;
        if constexpr (kHasBoxCap) {
            if (bit_on(act_mask, bit)) {
                val = fminf(val, v.box_cap_4x37_opt[mat_off + static_cast<std::size_t>(off)]);
            }
        }
        probs_out[off] = val;
    };
    write_entry(z0_0, 0U, 0 * kCd1Faces37 + c0);
    write_entry(z0_1, 1U, 1 * kCd1Faces37 + c0);
    write_entry(z0_2, 2U, 2 * kCd1Faces37 + c0);
    write_entry(z0_3, 3U, 3 * kCd1Faces37 + c0);
    if (has_c1) {
        write_entry(z1_0, 4U, 0 * kCd1Faces37 + c1);
        write_entry(z1_1, 5U, 1 * kCd1Faces37 + c1);
        write_entry(z1_2, 6U, 2 * kCd1Faces37 + c1);
        write_entry(z1_3, 7U, 3 * kCd1Faces37 + c1);
    }
}

void launch_v8_cd1_bregman_dykstra_4x37_fwd(
    const Cd1BregmanConfig& cfg,
    const Cd1FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || v.logits_4x37 == nullptr || v.row_sums_4 == nullptr ||
        v.col_sums_37 == nullptr || v.probs_4x37_out == nullptr) {
        return;
    }
    const unsigned blocks =
        static_cast<unsigned>((cfg.batch + detail::kCd1WarpsPerCta - 1) / detail::kCd1WarpsPerCta);
    if (v.box_cap_4x37_opt != nullptr) {
        v8_cd1_bregman_dykstra_4x37_fwd_kernel<true>
            <<<blocks, detail::kCd1BlockThreads, 0, stream>>>(cfg, v);
    } else {
        v8_cd1_bregman_dykstra_4x37_fwd_kernel<false>
            <<<blocks, detail::kCd1BlockThreads, 0, stream>>>(cfg, v);
    }
}

}  // namespace hydra3::kernels::v8
