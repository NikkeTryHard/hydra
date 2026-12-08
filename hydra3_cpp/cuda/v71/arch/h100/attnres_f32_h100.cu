#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/arch/h100_tf32.cuh"
#include "v71/arch/h100/detail/attnres_common.cuh"
#include "v71/arch/h100/detail/h100_env.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace h100_attnres;

__device__ __forceinline__ void cp_async_f32_slice_h100(
    float4* smem_warp_buf,
    const float* row_f32,
    int lane,
    int w4,
    bool evict_first
) {
    const auto* p = reinterpret_cast<const float4*>(row_f32);
    if (evict_first) {
        const std::uint64_t pol = h100_ptx::make_evict_first_policy();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = lane + k * 32;
            const bool ok = (i4 < w4);
            h100_ptx::cp_async_cg_16_l2_256b<true>(smem_warp_buf + i4, ok ? (p + i4) : p, ok, pol);
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = lane + k * 32;
            const bool ok = (i4 < w4);
            h100_ptx::cp_async_cg_16_l2_256b<false>(smem_warp_buf + i4, ok ? (p + i4) : p, ok);
        }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void st_f32_cs_f4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(ptr),
                 "f"(v.x),
                 "f"(v.y),
                 "f"(v.z),
                 "f"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

[[nodiscard]] int select_h100_l2_pin_f32_slices(int rows, int width) noexcept {
    const std::size_t l2_bytes = hydra3::query_device_profile().l2_bytes;
    const std::size_t slice_bytes = static_cast<std::size_t>(static_cast<std::uint32_t>(rows)) *
        static_cast<std::size_t>(static_cast<std::uint32_t>(width)) * sizeof(float);
    if (slice_bytes == 0U || l2_bytes == 0U) {
        return 1;
    }
    const std::size_t budget = (l2_bytes * 85U) / 100U;
    if (slice_bytes > budget) {
        return 0;
    }
    return static_cast<int>(
        std::clamp<std::size_t>(budget / slice_bytes, 1U, static_cast<std::size_t>(kMaxSources))
    );
}

__device__ __forceinline__ float4 ld_f32_cg_l2_256b(const float4* ptr) {
    float4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm("ld.global.cg.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
#else
    v = *ptr;
#endif
    return v;
}

// Hopper 2-stage cp.async.cg.L2::256B FP32 Fused AttnRes + Pre-Norm RMSNorm Forward:
//   - 4 warps (128 threads), 21.5 KiB SMEM -> 8 CTAs/SM on H100.
//   - Fuses AttnRes aggregation + Pre-Norm RMSNorm into 1 launch (eliminates 328k separate
//     rmsnorm_fwd launches and eliminates sub_out HBM traffic during RL rollouts).
template <bool kAlphaSrcMajor>
__global__ __launch_bounds__(128, 6) void v71_attnres_rmsnorm_fwd_f32_h100_kernel(
    SublayerAttnResConfig cfg,
    AttnResRmsNormF32H100Views v,
    int l2_pin
) {
    alignas(16) __shared__ float4 s_v[2][4][128];
    alignas(16) __shared__ float4 s_q4[4][32];
    alignas(16) __shared__ float4 s_g4[4][32];
    __shared__ float s_score[4][kMaxSources];
    __shared__ float s_rstd[4][kMaxSources];

    const int tid = static_cast<int>(threadIdx.x);
    const int w4 = cfg.width >> 2;
    {
        const int k = tid >> 5;
        const int ln = tid & 31;
        const int i4 = ln + k * 32;
        s_q4[k][ln] = (v.query != nullptr && i4 < w4)
            ? __ldg(reinterpret_cast<const float4*>(v.query) + i4)
            : f4_zero();
        s_g4[k][ln] = (v.norm_gamma != nullptr && i4 < w4)
            ? __ldg(reinterpret_cast<const float4*>(v.norm_gamma) + i4)
            : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = cfg.rows;
    const int w = cfg.width;
    const float inv_w = 1.0F / static_cast<float>(w);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(w));
    const int row_stride = static_cast<int>(gridDim.x) * 4;

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < r; row += row_stride) {
        float4 a[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
        float m_run = -INFINITY;
        float l_run = 1.0F;

        cp_async_f32_slice_h100(
            s_v[0][warp],
            v.v_bank + bank_off(0, row, r, w),
            lane,
            w4,
            0 >= l2_pin
        );
        {
            if (1 < cfg.num_sources) {
                cp_async_f32_slice_h100(
                    s_v[1][warp],
                    v.v_bank + bank_off(1, row, r, w),
                    lane,
                    w4,
                    1 >= l2_pin
                );
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            float sq0 = 0.0F;
            float qd0 = 0.0F;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i4 = lane + k * 32;
                const float4 vk = s_v[0][warp][i4];
                a[k] = vk;
                sq0 += dot4_f32(vk, vk);
                if (i4 < w4) {
                    qd0 += dot4_f32(s_q4[k][lane], vk);
                }
            }
            const float rs0 = rsqrtf(warp_sum_f32(sq0) * inv_w + cfg.rms_eps);
            const float sc0 = (warp_sum_f32(qd0) * rs0) * inv_sqrt_w;
            if (lane == 0) {
                s_rstd[warp][0] = rs0;
                s_score[warp][0] = sc0;
            }
            m_run = sc0;
        }

        for (int src = 1; src < cfg.num_sources; ++src) {
            const int cur = src & 1;
            if (src + 1 < cfg.num_sources) {
                cp_async_f32_slice_h100(
                    s_v[cur ^ 1][warp],
                    v.v_bank + bank_off(src + 1, row, r, w),
                    lane,
                    w4,
                    (src + 1) >= l2_pin
                );
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            const float4* const v_cur = s_v[cur][warp];
            float sq_k = 0.0F;
            float qd_k = 0.0F;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i4 = lane + k * 32;
                const float4 vk = v_cur[i4];
                sq_k += dot4_f32(vk, vk);
                if (i4 < w4) {
                    qd_k += dot4_f32(s_q4[k][lane], vk);
                }
            }
            const float rs_k = rsqrtf(warp_sum_f32(sq_k) * inv_w + cfg.rms_eps);
            const float sc_k = (warp_sum_f32(qd_k) * rs_k) * inv_sqrt_w;
            const bool grew = (sc_k > m_run);
            float ex = 0.0F;
            if (lane == 0) {
                s_rstd[warp][src] = rs_k;
                s_score[warp][src] = sc_k;
                ex = __expf(grew ? (m_run - sc_k) : (sc_k - m_run));
            }
            ex = __shfl_sync(0xFFFFFFFFU, ex, 0);
            if (grew) {
                l_run = fmaf(l_run, ex, 1.0F);
                m_run = sc_k;
            } else {
                l_run += ex;
            }
            const float s_a = grew ? ex : 1.0F;
            const float s_vm = grew ? 1.0F : ex;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i4 = lane + k * 32;
                a[k] = f4_fma_s(s_vm, v_cur[i4], f4_scale(a[k], s_a));
            }
        }

        const Sz row_off = uz(row) * uz(w);
        const float inv_l = __frcp_rn(l_run);
        float sq_x = 0.0F;
        auto* const x4_out =
            (v.x_in_out != nullptr) ? reinterpret_cast<float4*>(v.x_in_out + row_off) : nullptr;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = lane + k * 32;
            a[k] = f4_scale(a[k], inv_l);
            sq_x += dot4_f32(a[k], a[k]);
            if (x4_out != nullptr && i4 < w4) {
                st_f32_cs_f4(x4_out + i4, a[k]);
            }
        }
        const float ln_rs = rsqrtf(warp_sum_f32(sq_x) * inv_w + cfg.rms_eps);
        if (lane == 0 && v.ln_rstd_out != nullptr) {
            v.ln_rstd_out[row] = ln_rs;
        }
        if (v.ln_out != nullptr) {
            auto* const y4_out = reinterpret_cast<float4*>(v.ln_out + row_off);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i4 = lane + k * 32;
                if (i4 < w4) {
                    y4_out[i4] = f4_mul3(a[k], ln_rs, s_g4[k][lane]);
                }
            }
        }
        __syncwarp();
        if (lane < cfg.num_sources) {
            if (v.alpha_out != nullptr) {
                const float ak = __expf(s_score[warp][lane] - m_run) * inv_l;
                if constexpr (kAlphaSrcMajor) {
                    v.alpha_out[uz(lane) * uz(r) + uz(row)] = ak;
                } else {
                    const Sz tq = uz(max(cfg.total_queries, cfg.num_sources));
                    v.alpha_out[uz(row) * tq + uz(lane)] = ak;
                }
            }
            if (v.rstd_out != nullptr) {
                const Sz tq = uz(max(cfg.total_queries, cfg.num_sources));
                v.rstd_out[uz(row) * tq + uz(lane)] = s_rstd[warp][lane];
            }
        }
        __syncwarp();
    }
}

// Hopper 2-stage cp.async.cg.L2::256B FP32 Fused AttnRes Pull + Post-Norm RMSNorm Backward:
//   - Eliminates dv_bank HBM round-trip AND eliminates per-row SMEM atomics on dq by emitting
//     coalesced coeff_out[ndq, rows] flushed once by v71_attnres_dq_f32_h100_kernel.
//   - 4 warps (128 threads), 24.6 KiB SMEM -> 8 CTAs/SM on H100.
template <bool kAlphaSrcMajor>
__global__ __launch_bounds__(128, 6) void v71_attnres_pull_postnorm_bwd_f32_h100_kernel(
    SublayerAttnResConfig cfg,
    AttnResPullPostNormF32H100Views v,
    int total_q,
    int l2_pin
) {
    alignas(16) __shared__ float4 s_dy[2][4][128];
    alignas(16) __shared__ float4 s_dg[4][4][32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = cfg.rows;
    const int w = cfg.width;
    const int w4 = w >> 2;
    const float inv_w = 1.0F / static_cast<float>(w);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(w));

    const bool do_dg = (v.dgamma_post != nullptr);
    if (do_dg) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            s_dg[warp][k][lane] = f4_zero();
        }
    }

    const int src_k = v.src_index;
    const int q0 = (src_k > 0) ? src_k : 1;
    const int ndq = max(0, total_q - q0);
    const int pin_lo = total_q - l2_pin;
    const int row_stride = static_cast<int>(gridDim.x) * 4;

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < r; row += row_stride) {
        if (ndq > 0) {
            cp_async_f32_slice_h100(
                s_dy[0][warp],
                v.dy_sub_bank + bank_off(q0, row, r, w),
                lane,
                w4,
                q0 < pin_lo
            );
        }

        float4 dv[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
        if (src_k == 0) {
            const auto* const dy0_4 =
                reinterpret_cast<const float4*>(v.dy_sub_bank + uz(row) * uz(w));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i4 = lane + k * 32;
                if (i4 < w4) {
                    dv[k] = ld_f32_cg_l2_256b(dy0_4 + i4);
                }
            }
        }

        if (ndq > 0) {
            const auto* const vk_4 =
                reinterpret_cast<const float4*>(v.v_bank + bank_off(src_k, row, r, w));
            float4 vk[4];
            float sq_vk = 0.0F;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i4 = lane + k * 32;
                if (i4 < w4) {
                    vk[k] = ld_f32_cg_l2_256b(vk_4 + i4);
                    sq_vk += dot4_f32(vk[k], vk[k]);
                } else {
                    vk[k] = f4_zero();
                }
            }
            const float r_k = rsqrtf(warp_sum_f32(sq_vk) * inv_w + cfg.rms_eps);
            float r_scale = r_k * inv_sqrt_w;
            asm volatile("" : "+f"(r_scale));

            float my_a = 0.0F;
            float my_mda = 0.0F;
            if (lane < ndq) {
                const int qi = q0 + lane;
                const Sz a_idx = kAlphaSrcMajor ? (uz(qi * total_q + src_k) * uz(r) + uz(row))
                                                : (bank_off(qi, row, r, total_q) + uz(src_k));
                my_a = __ldg(v.alpha_bank + a_idx);
                my_mda = __ldg(v.mean_da_bank + uz(qi) * uz(r) + uz(row));
            }

            float vk_coeff_sum = 0.0F;
            for (int dq = 0; dq < ndq; ++dq) {
                const int cur = dq & 1;
                if (dq + 1 < ndq) {
                    cp_async_f32_slice_h100(
                        s_dy[cur ^ 1][warp],
                        v.dy_sub_bank + bank_off(q0 + dq + 1, row, r, w),
                        lane,
                        w4,
                        (q0 + dq + 1) < pin_lo
                    );
                    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                } else {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                }
                const float a_qk = __shfl_sync(0xFFFFFFFFU, my_a, dq);
                const float4* const dy_cur = s_dy[cur][warp];
                float da_loc = 0.0F;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int i4 = lane + k * 32;
                    if (i4 < w4) {
                        const float4 dyv = dy_cur[i4];
                        da_loc += dot4_f32(dyv, vk[k]);
                        dv[k] = f4_fma_s(a_qk, dyv, dv[k]);
                    }
                }
                const float da_k = warp_sum_f32(da_loc);
                const float mda = __shfl_sync(0xFFFFFFFFU, my_mda, dq);
                const float coeff = (a_qk * (da_k - mda)) * r_scale;
                if (lane == dq) {
                    my_mda = coeff;
                }
                const auto* const q_row4 =
                    reinterpret_cast<const float4*>(v.queries + uz(q0 + dq) * uz(w));
                float qv_loc = 0.0F;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int i4 = lane + k * 32;
                    if (i4 < w4) {
                        const float4 qv = __ldg(q_row4 + i4);
                        qv_loc += dot4_f32(qv, vk[k]);
                        dv[k] = f4_fma_s(coeff, qv, dv[k]);
                    }
                }
                const float qv_k = warp_sum_f32(qv_loc);
                const float srw = (qv_k * r_scale) * r_scale;
                vk_coeff_sum = fmaf(coeff, srw, vk_coeff_sum);
            }

            if (v.coeff_out != nullptr && lane < ndq) {
                v.coeff_out[uz(lane) * uz(r) + uz(row)] = my_mda;
            }
            const float neg_vcs = -vk_coeff_sum;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                dv[k] = f4_fma_s(neg_vcs, vk[k], dv[k]);
            }
        }

        // Fused Post-Norm RMSNorm backward: dx_post = rs * (dv * gamma - c * x_post).
        const Sz row_off = uz(row) * uz(w);
        const auto* const xp4 = reinterpret_cast<const float4*>(v.x_post + row_off);
        const auto* const gp4 =
            (v.gamma_post != nullptr) ? reinterpret_cast<const float4*>(v.gamma_post) : nullptr;
        auto* const dx4 = (v.dx_post_out != nullptr)
            ? reinterpret_cast<float4*>(v.dx_post_out + row_off)
            : nullptr;
        float4 xp[4];
        float xx = 0.0F;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = lane + k * 32;
            if (i4 < w4) {
                xp[k] = h100_vec::ld_global_cs_f4(xp4 + i4);
                if (v.rstd_post == nullptr) {
                    xx += dot4_f32(xp[k], xp[k]);
                }
            } else {
                xp[k] = f4_zero();
            }
        }
        const float rs = (v.rstd_post != nullptr) ? __ldg(v.rstd_post + row)
                                                  : rsqrtf(warp_sum_f32(xx) * inv_w + cfg.rms_eps);
        float gx = 0.0F;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = lane + k * 32;
            if (i4 < w4) {
                if (do_dg) {
                    accum_s_dg(s_dg[warp][k][lane], dv[k], rs, xp[k]);
                }
                const float4 gv =
                    (gp4 != nullptr) ? __ldg(gp4 + i4) : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
                dv[k] = f4_mul(dv[k], gv);
                gx += dot4_f32(dv[k], xp[k]);
            }
        }
        const float c_post = (warp_sum_f32(gx) * inv_w) * rs * rs;
        if (dx4 != nullptr) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i4 = lane + k * 32;
                if (i4 < w4) {
                    dx4[i4] = f4_post_dx_premul(dv[k], xp[k], rs, c_post);
                }
            }
        }
    }

    if (do_dg) {
        __syncthreads();
        const int k = tid >> 5;
        const int ln = tid & 31;
        const int i4 = ln + k * 32;
        if (i4 < w4) {
            const float4 s0 = s_dg[0][k][ln];
            const float4 s1 = s_dg[1][k][ln];
            const float4 s2 = s_dg[2][k][ln];
            const float4 s3 = s_dg[3][k][ln];
            const float4 tot = f4_add(f4_add(s0, s1), f4_add(s2, s3));
            h100_vec::red_v4_nz(
                v.dgamma_post + uz(i4) * 4U,
                is_al(v.dgamma_post, 15U),
                tot.x,
                tot.y,
                tot.z,
                tot.w
            );
        }
    }
}

// Hopper exact-FP32 Split-K AttnRes dQ GEMM:
//   dq_out[ndq, width] += coeff_f32[ndq, rows] @ v_src_f32[rows, width]
//   - 0 SMEM, ~28 regs (STACK: 0), 100% coalesced float4 v_src reads shared in L1 across 4 warps.
//   - Each warp owns up to 4 queries (covering ndq <= 16); grid.x tiles width in 128-float strips.
__global__ __launch_bounds__(128, 8) void v71_attnres_dq_f32_h100_kernel(
    SublayerAttnResConfig cfg,
    AttnResDqF32H100Views v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int w4 = cfg.width >> 2;
    const int col4 = static_cast<int>(blockIdx.x) * 32 + lane;
    const int q_base = warp * 4;
    if (col4 >= w4 || q_base >= v.num_dq) {
        return;
    }

    const int rows = cfg.rows;
    const Sz rows_sz = uz(rows);
    const Sz split_k = static_cast<Sz>(gridDim.y);
    const int r_beg = static_cast<int>((rows_sz * static_cast<Sz>(blockIdx.y)) / split_k);
    const int r_end = static_cast<int>((rows_sz * static_cast<Sz>(blockIdx.y + 1U)) / split_k);
    if (r_beg >= r_end) {
        return;
    }

    const int nq = min(4, v.num_dq - q_base);
    const float* c_ptrs[4]{
        v.coeff_f32 + uz(q_base + 0) * rows_sz,
        (nq > 1) ? (v.coeff_f32 + uz(q_base + 1) * rows_sz) : nullptr,
        (nq > 2) ? (v.coeff_f32 + uz(q_base + 2) * rows_sz) : nullptr,
        (nq > 3) ? (v.coeff_f32 + uz(q_base + 3) * rows_sz) : nullptr,
    };

    float4 acc[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
    const auto* const v4_base = reinterpret_cast<const float4*>(v.v_src_f32) + col4;
    const Sz w4_sz = uz(w4);
    for (int r = r_beg; r < r_end; ++r) {
        const float4 vr = h100_vec::ld_global_cs_f4(v4_base + uz(r) * w4_sz);
        acc[0] = f4_fma_s(__ldg(c_ptrs[0] + r), vr, acc[0]);
        if (nq > 1) {
            acc[1] = f4_fma_s(__ldg(c_ptrs[1] + r), vr, acc[1]);
        }
        if (nq > 2) {
            acc[2] = f4_fma_s(__ldg(c_ptrs[2] + r), vr, acc[2]);
        }
        if (nq > 3) {
            acc[3] = f4_fma_s(__ldg(c_ptrs[3] + r), vr, acc[3]);
        }
    }

    const bool dq_al16 = is_al(v.dq_out, 15U);
    const Sz w_sz = uz(cfg.width);
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        if (qi < nq) {
            h100_vec::red_v4_nz(
                v.dq_out + uz(q_base + qi) * w_sz + uz(col4) * 4U,
                dq_al16,
                acc[qi].x,
                acc[qi].y,
                acc[qi].z,
                acc[qi].w
            );
        }
    }
}

}  // namespace

bool try_launch_v71_attnres_rmsnorm_fwd_f32_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResRmsNormF32H100Views& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastWidth) &&
        ((cfg.width & 3) == 0) && (cfg.num_sources >= 1) && (cfg.num_sources <= kMaxSources) &&
        (v.v_bank != nullptr) && (v.ln_out != nullptr) && is_al(v.v_bank, 15U) &&
        is_al(v.ln_out, 15U) && is_al(v.x_in_out, 15U) && is_al(v.query, 15U) &&
        is_al(v.norm_gamma, 15U);
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + 3) / 4;
    // __launch_bounds__(128, 6) gives 6 resident CTAs/SM on Hopper (REG:72 -> 684 CTAs on
    // 114-SM PCIe); launching sm * 6 avoids the 1.33-wave tail cliff of sm * 8.
    const auto gx =
        static_cast<unsigned int>(std::min(rb, std::max(192, detail::query_cur_sm_count() * 6)));
    const int l2_pin = select_h100_l2_pin_f32_slices(cfg.rows, cfg.width);
    if (v.alpha_src_major) {
        v71_attnres_rmsnorm_fwd_f32_h100_kernel<true><<<gx, 128U, 0U, stream>>>(cfg, v, l2_pin);
    } else {
        v71_attnres_rmsnorm_fwd_f32_h100_kernel<false><<<gx, 128U, 0U, stream>>>(cfg, v, l2_pin);
    }
    return true;
}

bool try_launch_v71_attnres_pull_postnorm_bwd_f32_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormF32H100Views& v,
    int total_q,
    cudaStream_t stream
) {
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastWidth) &&
        ((cfg.width & 3) == 0) && (total_q >= 1) && (total_q <= kMaxSources) &&
        (v.src_index >= 0) && (v.src_index < total_q) && (v.v_bank != nullptr) &&
        (v.queries != nullptr) && (v.dy_sub_bank != nullptr) && (v.alpha_bank != nullptr) &&
        (v.mean_da_bank != nullptr) && (v.x_post != nullptr) && (v.dx_post_out != nullptr) &&
        is_al(v.v_bank, 15U) && is_al(v.queries, 15U) && is_al(v.dy_sub_bank, 15U) &&
        is_al(v.x_post, 15U) && is_al(v.dx_post_out, 15U) && is_al(v.gamma_post, 15U);
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + 3) / 4;
    // __launch_bounds__(128, 6) gives 6 resident CTAs/SM on Hopper (REG:80 -> 684 CTAs on
    // 114-SM PCIe); launching sm * 6 eliminates the 1.33-wave tail cliff.
    const auto gx = static_cast<unsigned int>(
        std::min(rb, std::max(192, detail::query_cur_bwd_sm_count() * 6))
    );
    const int l2_pin = select_h100_l2_pin_f32_slices(cfg.rows, cfg.width);
    if (v.alpha_src_major) {
        v71_attnres_pull_postnorm_bwd_f32_h100_kernel<true>
            <<<gx, 128U, 0U, stream>>>(cfg, v, total_q, l2_pin);
    } else {
        v71_attnres_pull_postnorm_bwd_f32_h100_kernel<false>
            <<<gx, 128U, 0U, stream>>>(cfg, v, total_q, l2_pin);
    }
    return true;
}

bool try_launch_v71_attnres_dq_f32_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResDqF32H100Views& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && ((cfg.width & 3) == 0) &&
        (v.num_dq >= 1) && (v.num_dq <= 16) && (v.coeff_f32 != nullptr) &&
        (v.v_src_f32 != nullptr) && (v.dq_out != nullptr) && is_al(v.v_src_f32, 15U) &&
        is_al(v.dq_out, 7U);
    if (!ok) {
        return false;
    }
    const int n_strips = ((cfg.width >> 2) + 31) / 32;
    const int sm = std::max(1, detail::query_cur_bwd_sm_count());
    const int target_ctas = std::max(1, (sm * 2) / std::max(1, n_strips));
    const int max_split = std::max(1, (cfg.rows + 63) / 64);
    const int split_k = std::max(1, std::min(target_ctas, max_split));
    const dim3 grid(static_cast<unsigned int>(n_strips), static_cast<unsigned int>(split_k));
    v71_attnres_dq_f32_h100_kernel<<<grid, 128U, 0U, stream>>>(cfg, v);
    return true;
}

}  // namespace hydra3::v71::kernels
