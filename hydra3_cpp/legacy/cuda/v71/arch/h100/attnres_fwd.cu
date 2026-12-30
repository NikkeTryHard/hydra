#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/attnres_common.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace h100_attnres;

// 2-stage cp.async.cg.L2::256B[.L2::cache_hint] Hopper BF16 AttnRes + RMSNorm Forward:
// Lane-major zero-conflict s_q4/s_g4, 2-pass SMEM s_v read for <=56 regs / zero spills,
// streaming x_in_bf16_out when l2_pin==0, optional CTA-coalesced src-major alpha_out[k*r+row].
template <bool kAlphaSrcMajor, bool kWriteRstd>
__global__
__launch_bounds__(128, kH100ArFwdMinBlocks) void v71_attnres_rmsnorm_fwd_bf16_h100_kernel(
    SublayerAttnResConfig cfg,
    AttnResRmsNormBf16G4FwdViews v,
    int l2_pin
) {
    alignas(16) __shared__ uint4 s_v[2][4][64];
    alignas(16) __shared__ float4 s_q4[2][2][32];
    alignas(16) __shared__ float4 s_g4[2][2][32];
    __shared__ float s_score[4][kMaxSources];
    __shared__ float s_rstd[kWriteRstd ? 4 : 1][kWriteRstd ? kMaxSources : 1];

    {
        const int tid = static_cast<int>(threadIdx.x);
        const int w4 = cfg.width >> 2;
        const int i8 = tid >> 1;
        const int sub = tid & 1;
        const int g = i8 >> 5;
        const int ln = i8 & 31;
        s_q4[g][sub][ln] = (v.query != nullptr && tid < w4)
            ? reinterpret_cast<const float4*>(v.query)[tid]
            : f4_zero();
        s_g4[g][sub][ln] = (v.norm_gamma != nullptr && tid < w4)
            ? reinterpret_cast<const float4*>(v.norm_gamma)[tid]
            : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
    }
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int r = cfg.rows;
    if (row < r) {
        const int w = cfg.width;
        const int w8 = w >> 3;
        const float inv_w = 1.0F / static_cast<float>(w);
        const float inv_sqrt_w = rsqrtf(static_cast<float>(w));

        float4 a[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
        float m_run = -INFINITY;
        float l_run = 1.0F;

        cp_async_slice_h100(
            s_v[0][warp],
            v.v_bank_bf16 + bank_off(0, row, r, w),
            lane,
            w8,
            0 >= l2_pin
        );
        {
            if (1 < cfg.num_sources) {
                cp_async_slice_h100(
                    s_v[1][warp],
                    v.v_bank_bf16 + bank_off(1, row, r, w),
                    lane,
                    w8,
                    1 >= l2_pin
                );
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            float sq0 = 0.0F;
            float qd0 = 0.0F;
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int i8 = lane + g * 32;
                float4 v0;
                float4 v1;
                unpack_u4_to_f4x2(s_v[0][warp][i8], v0, v1);
                a[g * 2] = v0;
                a[g * 2 + 1] = v1;
                sq0 += dot4_f32(v0, v0) + dot4_f32(v1, v1);
                if (i8 < w8) {
                    qd0 += dot4_f32(s_q4[g][0][lane], v0) + dot4_f32(s_q4[g][1][lane], v1);
                }
            }
            const float rs0 = rsqrtf(warp_sum_f32(sq0) * inv_w + cfg.rms_eps);
            const float sc0 = (warp_sum_f32(qd0) * rs0) * inv_sqrt_w;
            if (lane == 0) {
                if constexpr (kWriteRstd) {
                    s_rstd[warp][0] = rs0;
                }
                s_score[warp][0] = sc0;
            }
            m_run = sc0;
        }

        for (int k = 1; k < cfg.num_sources; ++k) {
            const int cur = k & 1;
            if (k + 1 < cfg.num_sources) {
                cp_async_slice_h100(
                    s_v[cur ^ 1][warp],
                    v.v_bank_bf16 + bank_off(k + 1, row, r, w),
                    lane,
                    w8,
                    (k + 1) >= l2_pin
                );
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            const uint4* const v_cur = s_v[cur][warp];
            float sq_k = 0.0F;
            float qd_k = 0.0F;
#pragma unroll 1
            for (int g = 0; g < 2; ++g) {
                const int i8 = lane + g * 32;
                float4 v0;
                float4 v1;
                unpack_u4_to_f4x2(v_cur[i8], v0, v1);
                sq_k += dot4_f32(v0, v0) + dot4_f32(v1, v1);
                if (i8 < w8) {
                    qd_k += dot4_f32(s_q4[g][0][lane], v0) + dot4_f32(s_q4[g][1][lane], v1);
                }
            }
            const float rstd_k = rsqrtf(warp_sum_f32(sq_k) * inv_w + cfg.rms_eps);
            const float score_k = (warp_sum_f32(qd_k) * rstd_k) * inv_sqrt_w;
            const bool grew = (score_k > m_run);
            float ex = 0.0F;
            if (lane == 0) {
                if constexpr (kWriteRstd) {
                    s_rstd[warp][k] = rstd_k;
                }
                s_score[warp][k] = score_k;
                ex = __expf(grew ? (m_run - score_k) : (score_k - m_run));
            }
            ex = __shfl_sync(0xFFFFFFFFU, ex, 0);
            if (grew) {
                l_run = fmaf(l_run, ex, 1.0F);
                m_run = score_k;
            } else {
                l_run += ex;
            }
            const float s_a = grew ? ex : 1.0F;
            const float s_v_mul = grew ? 1.0F : ex;
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int j = g * 2;
                const int i8 = lane + g * 32;
                float4 v0;
                float4 v1;
                unpack_u4_to_f4x2(v_cur[i8], v0, v1);
                a[j] = f4_fma_s(s_v_mul, v0, f4_scale(a[j], s_a));
                a[j + 1] = f4_fma_s(s_v_mul, v1, f4_scale(a[j + 1], s_a));
            }
        }

        const Sz row_off = uz(row) * uz(w);
        const bool emit_x = (v.x_in_f32_out != nullptr) || (v.x_in_bf16_out != nullptr);
        const bool emit_ln = (v.ln_f32_out != nullptr) || (v.ln_bf16_out != nullptr);
        const bool need_ln = emit_ln || (v.ln_rstd_out != nullptr);
        const bool stream_x = (l2_pin == 0);
        const float inv_l = __frcp_rn(l_run);
        float sq_x = 0.0F;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int j = g * 2;
            const int i8 = lane + g * 32;
            a[j] = f4_scale(a[j], inv_l);
            a[j + 1] = f4_scale(a[j + 1], inv_l);
            sq_x += dot4_f32(a[j], a[j]) + dot4_f32(a[j + 1], a[j + 1]);
            if (emit_x && i8 < w8) {
                float* const xr = row_ptr(v.x_in_f32_out, row_off);
                Bf16* const xbr = row_ptr(v.x_in_bf16_out, row_off);
                if (stream_x) {
                    st_aligned8<true>(xr, xbr, i8, a[j], a[j + 1]);
                } else {
                    st_aligned8<false>(xr, xbr, i8, a[j], a[j + 1]);
                }
            }
        }
        const float ln_rs = need_ln ? rsqrtf(warp_sum_f32(sq_x) * inv_w + cfg.rms_eps) : 0.0F;
        if (need_ln && lane == 0 && v.ln_rstd_out != nullptr) {
            v.ln_rstd_out[row] = ln_rs;
        }
        if (emit_ln) {
            float* const lr = row_ptr(v.ln_f32_out, row_off);
            Bf16* const lbr = row_ptr(v.ln_bf16_out, row_off);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int j = g * 2;
                const int i8 = lane + g * 32;
                if (i8 < w8) {
                    const float4 y0 = f4_mul3(a[j], ln_rs, s_g4[g][0][lane]);
                    const float4 y1 = f4_mul3(a[j + 1], ln_rs, s_g4[g][1][lane]);
                    st_aligned8<false>(lr, lbr, i8, y0, y1);
                }
            }
        }
        __syncwarp();
        if constexpr (kAlphaSrcMajor) {
            if (v.alpha_out != nullptr && lane < cfg.num_sources) {
                s_score[warp][lane] = __expf(s_score[warp][lane] - m_run) * inv_l;
            }
            if constexpr (kWriteRstd) {
                if (v.rstd_out != nullptr && lane < cfg.num_sources) {
                    const Sz a_off = uz(row) * uz(max(cfg.total_queries, cfg.num_sources));
                    v.rstd_out[a_off + uz(lane)] = s_rstd[warp][lane];
                }
            }
        } else {
            if ((v.alpha_out != nullptr || (kWriteRstd && v.rstd_out != nullptr)) &&
                lane < cfg.num_sources) {
                const Sz a_off = uz(row) * uz(max(cfg.total_queries, cfg.num_sources));
                if (v.alpha_out != nullptr) {
                    v.alpha_out[a_off + uz(lane)] = __expf(s_score[warp][lane] - m_run) * inv_l;
                }
                if constexpr (kWriteRstd) {
                    if (v.rstd_out != nullptr) {
                        v.rstd_out[a_off + uz(lane)] = s_rstd[warp][lane];
                    }
                }
            }
        }
    }

    if constexpr (kAlphaSrcMajor) {
        if (v.alpha_out != nullptr) {
            __syncthreads();
            const int tid2 = static_cast<int>(threadIdx.x);
            const int rb2 = static_cast<int>(blockIdx.x) * 4;
            if (tid2 < cfg.num_sources) {
                float* const dst = v.alpha_out + uz(tid2) * uz(r) + uz(rb2);
                if ((rb2 + 3 < r) && is_al(dst, 15U)) {
                    *reinterpret_cast<float4*>(dst) = make_float4(
                        s_score[0][tid2],
                        s_score[1][tid2],
                        s_score[2][tid2],
                        s_score[3][tid2]
                    );
                } else {
                    if (rb2 + 0 < r) {
                        dst[0] = s_score[0][tid2];
                    }
                    if (rb2 + 1 < r) {
                        dst[1] = s_score[1][tid2];
                    }
                    if (rb2 + 2 < r) {
                        dst[2] = s_score[2][tid2];
                    }
                    if (rb2 + 3 < r) {
                        dst[3] = s_score[3][tid2];
                    }
                }
            }
        }
    }
}

}  // namespace

bool try_launch_v71_attnres_rmsnorm_fwd_bf16_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResRmsNormBf16G4FwdViews& v,
    int l2_pin,
    cudaStream_t stream
) {
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastWidth) &&
        ((cfg.width & 7) == 0) && (cfg.num_sources > 0) && (cfg.num_sources <= kMaxSources) &&
        (v.v_bank_bf16 != nullptr) && is_al(v.v_bank_bf16, 15U) && is_al(v.query, 15U) &&
        is_al(v.norm_gamma, 15U) && is_al(v.x_in_f32_out, 15U) && is_al(v.x_in_bf16_out, 15U) &&
        is_al(v.ln_f32_out, 15U) && is_al(v.ln_bf16_out, 15U);
    if (!ok) {
        return false;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.rows + 3) / 4);
    const bool write_rstd = (v.rstd_out != nullptr);
    if (v.alpha_src_major) {
        if (write_rstd) {
            v71_attnres_rmsnorm_fwd_bf16_h100_kernel<true, true>
                <<<blocks, 128U, 0U, stream>>>(cfg, v, l2_pin);
        } else {
            v71_attnres_rmsnorm_fwd_bf16_h100_kernel<true, false>
                <<<blocks, 128U, 0U, stream>>>(cfg, v, l2_pin);
        }
    } else {
        if (write_rstd) {
            v71_attnres_rmsnorm_fwd_bf16_h100_kernel<false, true>
                <<<blocks, 128U, 0U, stream>>>(cfg, v, l2_pin);
        } else {
            v71_attnres_rmsnorm_fwd_bf16_h100_kernel<false, false>
                <<<blocks, 128U, 0U, stream>>>(cfg, v, l2_pin);
        }
    }
    return true;
}

}  // namespace hydra3::v71::kernels
