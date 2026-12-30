#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/attnres_common.cuh"
#include "v71/arch/h100/detail/h100_env.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace h100_attnres;

// Hopper 8-CTA/SM BF16 AttnRes Pull + Post-Norm RMSNorm Backward:
// Static SMEM only (16,384 B + 1 KiB reserve = 17.0 KiB -> 136 KiB <= 164 KiB, leaving 92 KiB L1
// to pin queries + post_gamma via __ldg). Fuses Pass 2 (dv += a_qk * dy) into the dy pass and
// fuses Pass 3 (dv += coeff * q) into a single __ldg query pass (since coeff is independent of
// qv_k, cutting query L1 loads in half), specializes kWidth512 to eliminate bounds/null checks and
// unroll g=0..1, hoists rsqrtf(w)/r_scale out of the q-loop, overwrites dv *= post_gamma in-place,
// vectorizes s_dg to conflict-free float4 LDS.128/STS.128, and writes coeff_bf16_out directly
// per-lane after the q-loop with zero in-loop BAR.SYNCs.
template <bool kWidth512, bool kAlphaSrcMajor, bool kUseRstdBank, bool kBf16PostX>
__global__
__launch_bounds__(128, kH100ArBwdMinBlocks) void v71_attnres_pull_postnorm_bwd_bf16_h100_kernel(
    SublayerAttnResConfig cfg,
    AttnResPullPostNormBf16G4BwdViews v,
    int total_q,
    int l2_pin
) {
    alignas(16) __shared__ uint4 s_dy[2][4][64];
    alignas(16) __shared__ float4 s_dg[4][4][32];
    static_assert(sizeof(s_dy[0]) == 4096U);

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = cfg.rows;
    const int w = kWidth512 ? kFastWidth : cfg.width;
    const int w8 = kWidth512 ? 64 : (w >> 3);
    const int w4 = kWidth512 ? 128 : (w >> 2);

    if (v.dgamma_post != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_dg[warp][j][lane] = f4_zero();
        }
    }

    const int row_stride = static_cast<int>(gridDim.x) * 4;
    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < r; row += row_stride) {
        const int src_k = v.src_index;
        const int q0 = (src_k > 0) ? src_k : 1;
        if (total_q > q0) {
            const std::uint32_t s_dy0 =
                static_cast<std::uint32_t>(__cvta_generic_to_shared(&s_dy[0][warp][lane]));
            // Issue dy_bank[q0] cp.async first so its HBM latency overlaps dy_bank[0] + v_bank.
            const uint4* const dy0_u4 =
                reinterpret_cast<const uint4*>(v.dy_bank_bf16 + bank_off(q0, row, r, w)) +
                (kWidth512 ? lane : 0);
            cp_async_slice_addr_h100<kWidth512>(s_dy0, dy0_u4, lane, w8, q0 < (total_q - l2_pin));
        }
        float4 dv[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
        if (src_k == 0) {
            ld_bf16_f4<kWidth512>(
                v.dy_bank_bf16 + uz(row) * uz(w),
                lane,
                w8,
                0 < (total_q - l2_pin),
                dv
            );
        }
        if (total_q > q0) {
            const int ndq = total_q - q0;
            const float inv_w = kWidth512 ? (1.0F / 512.0F) : __frcp_rn(static_cast<float>(w));
            const float inv_sqrt_w =
                kWidth512 ? 0.044194173824159216F : rsqrtf(static_cast<float>(w));
            const U4x2 vk_raw =
                ld_u4_cg_l2_256b<kWidth512>(v.v_bank_bf16 + bank_off(src_k, row, r, w), lane, w8);
            const uint4 vk0 = vk_raw.v[0];
            const uint4 vk1 = vk_raw.v[1];
            float my_a = 0.0F;
            float my_mda = 0.0F;
            // r_scale = r_k / sqrt(w), so r_scale * r_scale == r_k^2 / w (1 live reg, 0 MUFU in q-loop).
            float my_r_scale = 0.0F;
            if constexpr (!kUseRstdBank) {
                float sq_vk = 0.0F;
                if constexpr (kWidth512) {
                    {
                        float4 v0;
                        float4 v1;
                        unpack_u4_to_f4x2(vk0, v0, v1);
                        sq_vk = dot4_f32(v0, v0) + dot4_f32(v1, v1);
                    }
                    {
                        float4 v0;
                        float4 v1;
                        unpack_u4_to_f4x2(vk1, v0, v1);
                        sq_vk += dot4_f32(v0, v0) + dot4_f32(v1, v1);
                    }
                } else {
#pragma unroll 1
                    for (int g = 0; g < 2; ++g) {
                        const uint4 vg = (g == 0) ? vk0 : vk1;
                        float4 v0;
                        float4 v1;
                        unpack_u4_to_f4x2(vg, v0, v1);
                        sq_vk += dot4_f32(v0, v0) + dot4_f32(v1, v1);
                    }
                }
                const float sq_sum = warp_sum_f32(sq_vk);
                const float r_k = rsqrtf(sq_sum * inv_w + cfg.rms_eps);
                my_r_scale = r_k * inv_sqrt_w;
                // Keep r_scale hoisted out of the q-loop so ptxas never sinks *inv_sqrt_w inside
                // and holds both r_k and r_scale live simultaneously.
                asm volatile("" : "+f"(my_r_scale));
                if (lane < ndq) {
                    const int qi = q0 + lane;
                    const Sz a_idx = kAlphaSrcMajor ? (uz(qi * total_q + src_k) * uz(r) + uz(row))
                                                    : (bank_off(qi, row, r, total_q) + uz(src_k));
                    my_a = __ldg(v.alpha_bank + a_idx);
                    my_mda = __ldg(v.mean_da_bank + uz(qi) * uz(r) + uz(row));
                }
            } else {
                if (lane < ndq) {
                    const int qi = q0 + lane;
                    const Sz a_idx = kAlphaSrcMajor ? (uz(qi * total_q + src_k) * uz(r) + uz(row))
                                                    : (bank_off(qi, row, r, total_q) + uz(src_k));
                    my_a = __ldg(v.alpha_bank + a_idx);
                    my_mda = __ldg(v.mean_da_bank + uz(qi) * uz(r) + uz(row));
                    my_r_scale =
                        __ldg(v.rstd_bank + bank_off(qi, row, r, total_q) + uz(src_k)) * inv_sqrt_w;
                }
            }
            float4 vk_f[4];
            if constexpr (kWidth512) {
                unpack_u4_to_f4x2(vk0, vk_f[0], vk_f[1]);
                // Kill packed vk0/vk1 immediately before the q-loop so cicc never holds both
                // 16-reg vk_f and 8-reg vk0/vk1 across the q-loop (zero unpacks inside q-loop).
                pin_f4(vk_f[0]);
                pin_f4(vk_f[1]);
                unpack_u4_to_f4x2(vk1, vk_f[2], vk_f[3]);
                pin_f4(vk_f[2]);
                pin_f4(vk_f[3]);
            }
            const std::uint32_t s_dy0_lane =
                static_cast<std::uint32_t>(__cvta_generic_to_shared(&s_dy[0][warp][lane]));
            const uint4* dy_u4_ptr = nullptr;
            const float4* q_lane_ptr = nullptr;
            if constexpr (kWidth512) {
                dy_u4_ptr =
                    reinterpret_cast<const uint4*>(v.dy_bank_bf16 + bank_off(q0, row, r, w)) + lane;
                q_lane_ptr =
                    reinterpret_cast<const float4*>(v.queries) + uz(q0) * 128U + uz(lane) * 2U;
            }
            float vk_coeff_sum = 0.0F;
            for (int dq = 0; dq < ndq; ++dq) {
                const std::uint32_t cur_off = static_cast<std::uint32_t>(dq & 1) << 12U;
                const std::uint32_t s_cur_addr = s_dy0_lane + cur_off;
                const std::uint32_t s_nxt_addr = s_dy0_lane + (cur_off ^ 4096U);
                const float a_qk = __shfl_sync(0xFFFFFFFFU, my_a, dq);
                if (dq + 1 < ndq) {
                    const uint4* dy_nxt_u4 = nullptr;
                    if constexpr (kWidth512) {
                        dy_u4_ptr += uz(r) * 64U;
                        dy_nxt_u4 = dy_u4_ptr;
                    } else {
                        dy_nxt_u4 = reinterpret_cast<const uint4*>(
                            v.dy_bank_bf16 + bank_off(q0 + dq + 1, row, r, w)
                        );
                    }
                    cp_async_slice_addr_h100<kWidth512>(
                        s_nxt_addr,
                        dy_nxt_u4,
                        lane,
                        w8,
                        (dq + 1) < (ndq - l2_pin)
                    );
                    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                } else {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                }
                const float* q_row = kWidth512 ? nullptr : row_ptr(v.queries, uz(q0 + dq) * uz(w));
                const std::uint32_t s_cur_b = s_cur_addr;
                float da_loc = 0.0F;
                // Fused dy pass: da_loc = dot(dy, vk) and dv += a_qk * dy while d is unpacked.
                if constexpr (kWidth512) {
                    {
                        const uint4 d_raw = ld_shared_u4<0>(s_cur_b);
                        const float4 d0 = unpack_u2_f4(d_raw.x, d_raw.y);
                        da_loc += dot4_f32(d0, vk_f[0]);
                        dv[0] = f4_fma_s(a_qk, d0, dv[0]);
                        const float4 d1 = unpack_u2_f4(d_raw.z, d_raw.w);
                        da_loc += dot4_f32(d1, vk_f[1]);
                        dv[1] = f4_fma_s(a_qk, d1, dv[1]);
                    }
                    {
                        const uint4 d_raw = ld_shared_u4<512>(s_cur_b);
                        const float4 d0 = unpack_u2_f4(d_raw.x, d_raw.y);
                        da_loc += dot4_f32(d0, vk_f[2]);
                        dv[2] = f4_fma_s(a_qk, d0, dv[2]);
                        const float4 d1 = unpack_u2_f4(d_raw.z, d_raw.w);
                        da_loc += dot4_f32(d1, vk_f[3]);
                        dv[3] = f4_fma_s(a_qk, d1, dv[3]);
                    }
                } else {
                    const uint4* const dy_cur = s_dy[dq & 1][warp];
#pragma unroll 1
                    for (int g = 0; g < 2; ++g) {
                        const int i8 = lane + g * 32;
                        const uint4 vg = (g == 0) ? vk0 : vk1;
                        const uint4 d_raw = dy_cur[i8];
                        const float4 v0 = unpack_u2_f4(vg.x, vg.y);
                        const float4 d0 = unpack_u2_f4(d_raw.x, d_raw.y);
                        da_loc += dot4_f32(d0, v0);
                        const float4 v1 = unpack_u2_f4(vg.z, vg.w);
                        const float4 d1 = unpack_u2_f4(d_raw.z, d_raw.w);
                        da_loc += dot4_f32(d1, v1);
                        if (g == 0) {
                            dv[0] = f4_fma_s(a_qk, d0, dv[0]);
                            dv[1] = f4_fma_s(a_qk, d1, dv[1]);
                        } else {
                            dv[2] = f4_fma_s(a_qk, d0, dv[2]);
                            dv[3] = f4_fma_s(a_qk, d1, dv[3]);
                        }
                    }
                }
                const float da_k = warp_sum_f32(da_loc);
                const float mda = __shfl_sync(0xFFFFFFFFU, my_mda, dq);
                const float r_scale =
                    kUseRstdBank ? __shfl_sync(0xFFFFFFFFU, my_r_scale, dq) : my_r_scale;
                const float coeff = (a_qk * (da_k - mda)) * r_scale;
                // Lane dq's my_mda is dead after the shuffle above; reuse it to stage coeff.
                if (lane == dq) {
                    my_mda = coeff;
                }
                // Fused single-read query pass: coeff is independent of qv_k, so each q vector is
                // loaded once via __ldg to accumulate both qv_loc = dot(q, vk) and dv += coeff * q.
                float qv_loc = 0.0F;
                if constexpr (kWidth512) {
                    {
                        const float4 q0v = __ldg(q_lane_ptr);
                        const float4 q1v = __ldg(q_lane_ptr + 1);
                        qv_loc += dot4_f32(q0v, vk_f[0]) + dot4_f32(q1v, vk_f[1]);
                        dv[0] = f4_fma_s(coeff, q0v, dv[0]);
                        dv[1] = f4_fma_s(coeff, q1v, dv[1]);
                    }
                    asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
                    {
                        const float4 q2v = __ldg(q_lane_ptr + 64);
                        const float4 q3v = __ldg(q_lane_ptr + 65);
                        qv_loc += dot4_f32(q2v, vk_f[2]) + dot4_f32(q3v, vk_f[3]);
                        dv[2] = f4_fma_s(coeff, q2v, dv[2]);
                        dv[3] = f4_fma_s(coeff, q3v, dv[3]);
                    }
                    q_lane_ptr += 128;
                } else {
#pragma unroll 1
                    for (int g = 0; g < 2; ++g) {
                        const int i4 = (lane + g * 32) * 2;
                        const uint4 vg = (g == 0) ? vk0 : vk1;
                        const float4 q0 = ld_ldg_f4_nocse(q_row, i4, w4);
                        const float4 q1 = ld_ldg_f4_nocse(q_row, i4 + 1, w4);
                        const float4 v0 = unpack_u2_f4(vg.x, vg.y);
                        const float4 v1 = unpack_u2_f4(vg.z, vg.w);
                        qv_loc += dot4_f32(q0, v0) + dot4_f32(q1, v1);
                        if (g == 0) {
                            dv[0] = f4_fma_s(coeff, q0, dv[0]);
                            dv[1] = f4_fma_s(coeff, q1, dv[1]);
                        } else {
                            dv[2] = f4_fma_s(coeff, q0, dv[2]);
                            dv[3] = f4_fma_s(coeff, q1, dv[3]);
                        }
                    }
                }
                const float qv_k = warp_sum_f32(qv_loc);
                const float srw = (qv_k * r_scale) * r_scale;
                vk_coeff_sum = fmaf(coeff, srw, vk_coeff_sum);
            }
            if (lane < ndq) {
                v.coeff_bf16_out[uz(lane) * uz(r) + uz(row)] = __float2bfloat16_rn(my_mda);
            }
            const float neg_vcs = -vk_coeff_sum;
            if constexpr (kWidth512) {
                dv[0] = f4_fma_s(neg_vcs, vk_f[0], dv[0]);
                dv[1] = f4_fma_s(neg_vcs, vk_f[1], dv[1]);
                dv[2] = f4_fma_s(neg_vcs, vk_f[2], dv[2]);
                dv[3] = f4_fma_s(neg_vcs, vk_f[3], dv[3]);
            } else {
                {
                    float4 v0;
                    float4 v1;
                    unpack_u4_to_f4x2(vk0, v0, v1);
                    dv[0] = f4_fma_s(neg_vcs, v0, dv[0]);
                    dv[1] = f4_fma_s(neg_vcs, v1, dv[1]);
                }
                {
                    float4 v0;
                    float4 v1;
                    unpack_u4_to_f4x2(vk1, v0, v1);
                    dv[2] = f4_fma_s(neg_vcs, v0, dv[2]);
                    dv[3] = f4_fma_s(neg_vcs, v1, dv[3]);
                }
            }
        }
        const bool do_dg = (v.dgamma_post != nullptr);
        const bool dx = (v.dx_f32_out != nullptr) || (v.dx_bf16_out != nullptr);
        if (do_dg || dx) {
            const Sz row_off = uz(row) * uz(w);
            const float inv_w_post = kWidth512 ? (1.0F / 512.0F) : __frcp_rn(static_cast<float>(w));
            uint4 px0 = make_uint4(0U, 0U, 0U, 0U);
            uint4 px1 = make_uint4(0U, 0U, 0U, 0U);
            if constexpr (kBf16PostX) {
                const U4x2 px_raw =
                    ld_u4_cg_l2_256b<kWidth512>(v.post_x_bf16_in + row_off, lane, w8);
                px0 = px_raw.v[0];
                px1 = px_raw.v[1];
            }
            const float* const px_f32_row = kBf16PostX ? nullptr : (v.post_x_in + row_off);
            const float4* const px_f32_lane = (!kBf16PostX && kWidth512)
                ? (reinterpret_cast<const float4*>(px_f32_row) + uz(lane) * 2U)
                : nullptr;
            float rs = (v.post_rstd != nullptr) ? __ldg(v.post_rstd + row) : 0.0F;
            if (v.post_rstd == nullptr) {
                float xx = 0.0F;
                if constexpr (kBf16PostX) {
                    {
                        float4 x0;
                        float4 x1;
                        unpack_u4_to_f4x2(px0, x0, x1);
                        xx += dot4_f32(x0, x0) + dot4_f32(x1, x1);
                    }
                    {
                        float4 x0;
                        float4 x1;
                        unpack_u4_to_f4x2(px1, x0, x1);
                        xx += dot4_f32(x0, x0) + dot4_f32(x1, x1);
                    }
                } else if constexpr (kWidth512) {
                    const float4 x0 = ld_ldg_ca_f4<0>(px_f32_lane);
                    const float4 x1 = ld_ldg_ca_f4<1>(px_f32_lane);
                    const float4 x2 = ld_ldg_ca_f4<64>(px_f32_lane);
                    const float4 x3 = ld_ldg_ca_f4<65>(px_f32_lane);
                    xx += dot4_f32(x0, x0) + dot4_f32(x1, x1) + dot4_f32(x2, x2) + dot4_f32(x3, x3);
                } else {
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const int i4 = (lane + g * 32) * 2;
                        const float4 x0 = ld_ldg_f4_nocse(px_f32_row, i4, w4);
                        const float4 x1 = ld_ldg_f4_nocse(px_f32_row, i4 + 1, w4);
                        xx += dot4_f32(x0, x0) + dot4_f32(x1, x1);
                    }
                }
                rs = rsqrtf(warp_sum_f32(xx) * inv_w_post + cfg.rms_eps);
            }
            const float4* const pg_lane = kWidth512
                ? (reinterpret_cast<const float4*>(v.post_gamma) + uz(lane) * 2U)
                : nullptr;
            float gx = 0.0F;
            {
                float4 x0;
                float4 x1;
                if constexpr (kBf16PostX) {
                    unpack_u4_to_f4x2(px0, x0, x1);
                } else if constexpr (kWidth512) {
                    x0 = ld_ldg_ca_f4<0>(px_f32_lane);
                    x1 = ld_ldg_ca_f4<1>(px_f32_lane);
                } else {
                    x0 = ld_ldg_f4_nocse(px_f32_row, lane * 2, w4);
                    x1 = ld_ldg_f4_nocse(px_f32_row, lane * 2 + 1, w4);
                }
                if (do_dg && (kWidth512 || lane < w8)) {
                    accum_s_dg(s_dg[warp][0][lane], dv[0], rs, x0);
                    accum_s_dg(s_dg[warp][1][lane], dv[1], rs, x1);
                }
                if (dx) {
                    const float4 g0 = kWidth512 ? ld_ldg_ca_f4<0>(pg_lane)
                                                : ld_ldg_g4(v.post_gamma, lane * 2, w4);
                    const float4 g1 = kWidth512 ? ld_ldg_ca_f4<1>(pg_lane)
                                                : ld_ldg_g4(v.post_gamma, lane * 2 + 1, w4);
                    dv[0] = f4_mul(dv[0], g0);
                    dv[1] = f4_mul(dv[1], g1);
                    gx += dot4_f32(dv[0], x0) + dot4_f32(dv[1], x1);
                }
            }
            {
                float4 x0;
                float4 x1;
                if constexpr (kBf16PostX) {
                    unpack_u4_to_f4x2(px1, x0, x1);
                } else if constexpr (kWidth512) {
                    x0 = ld_ldg_ca_f4<64>(px_f32_lane);
                    x1 = ld_ldg_ca_f4<65>(px_f32_lane);
                } else {
                    x0 = ld_ldg_f4_nocse(px_f32_row, (lane + 32) * 2, w4);
                    x1 = ld_ldg_f4_nocse(px_f32_row, (lane + 32) * 2 + 1, w4);
                }
                if (do_dg && (kWidth512 || (lane + 32) < w8)) {
                    accum_s_dg(s_dg[warp][2][lane], dv[2], rs, x0);
                    accum_s_dg(s_dg[warp][3][lane], dv[3], rs, x1);
                }
                if (dx) {
                    const float4 g0 = kWidth512 ? ld_ldg_ca_f4<64>(pg_lane)
                                                : ld_ldg_g4(v.post_gamma, (lane + 32) * 2, w4);
                    const float4 g1 = kWidth512 ? ld_ldg_ca_f4<65>(pg_lane)
                                                : ld_ldg_g4(v.post_gamma, (lane + 32) * 2 + 1, w4);
                    dv[2] = f4_mul(dv[2], g0);
                    dv[3] = f4_mul(dv[3], g1);
                    gx += dot4_f32(dv[2], x0) + dot4_f32(dv[3], x1);
                }
            }
            if (dx) {
                const float c = (warp_sum_f32(gx) * inv_w_post) * rs * rs;
                if constexpr (!kBf16PostX) {
                    asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
                }
                float* const dx_f32_row = row_ptr(v.dx_f32_out, row_off);
                Bf16* const dx_bf16_row = row_ptr(v.dx_bf16_out, row_off);
                if (kWidth512 || lane < w8) {
                    float4 x0;
                    float4 x1;
                    if constexpr (kBf16PostX) {
                        unpack_u4_to_f4x2(px0, x0, x1);
                    } else if constexpr (kWidth512) {
                        x0 = ld_ldg_ca_f4<0>(px_f32_lane);
                        x1 = ld_ldg_ca_f4<1>(px_f32_lane);
                    } else {
                        x0 = ld_ldg_f4_nocse(px_f32_row, lane * 2, w4);
                        x1 = ld_ldg_f4_nocse(px_f32_row, lane * 2 + 1, w4);
                    }
                    st_aligned8<false>(
                        dx_f32_row,
                        dx_bf16_row,
                        lane,
                        f4_post_dx_premul(dv[0], x0, rs, c),
                        f4_post_dx_premul(dv[1], x1, rs, c)
                    );
                }
                if (kWidth512 || (lane + 32) < w8) {
                    float4 x0;
                    float4 x1;
                    if constexpr (kBf16PostX) {
                        unpack_u4_to_f4x2(px1, x0, x1);
                    } else if constexpr (kWidth512) {
                        x0 = ld_ldg_ca_f4<64>(px_f32_lane);
                        x1 = ld_ldg_ca_f4<65>(px_f32_lane);
                    } else {
                        x0 = ld_ldg_f4_nocse(px_f32_row, (lane + 32) * 2, w4);
                        x1 = ld_ldg_f4_nocse(px_f32_row, (lane + 32) * 2 + 1, w4);
                    }
                    st_aligned8<false>(
                        dx_f32_row,
                        dx_bf16_row,
                        lane + 32,
                        f4_post_dx_premul(dv[2], x0, rs, c),
                        f4_post_dx_premul(dv[3], x1, rs, c)
                    );
                }
            }
        }
    }

    if (v.dgamma_post != nullptr) {
        __syncthreads();
        // Re-read %tid.x after the row loop so ptxas never keeps entry tid live (or spills it).
        int end_tid = 0;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(end_tid));
        flush_dgamma_post_h100(s_dg, v.dgamma_post, end_tid, w, w4);
    }
}

using BwdKernelFn = void (*)(SublayerAttnResConfig, AttnResPullPostNormBf16G4BwdViews, int, int);

}  // namespace

bool try_launch_v71_attnres_pull_postnorm_bwd_bf16_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormBf16G4BwdViews& v,
    int total_q,
    int l2_pin,
    cudaStream_t stream
) {
    const bool need_post =
        (v.dx_f32_out != nullptr) || (v.dx_bf16_out != nullptr) || (v.dgamma_post != nullptr);
    const void* px =
        (v.post_x_bf16_in != nullptr) ? static_cast<const void*>(v.post_x_bf16_in) : v.post_x_in;
    const int q0 = (v.src_index > 0) ? v.src_index : 1;
    const int ndq = (total_q > q0) ? (total_q - q0) : 0;
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastWidth) &&
        ((cfg.width & 7) == 0) && (total_q >= 1) && (total_q <= kMaxSources) &&
        (v.src_index >= 0) && (v.src_index < total_q) && (ndq == 0 || v.alpha_bank != nullptr) &&
        (v.mean_da_bank != nullptr) && (v.coeff_bf16_out != nullptr) && (v.dq_bank == nullptr) &&
        (v.v_bank_bf16 != nullptr) && (v.dy_bank_bf16 != nullptr) &&
        (!need_post || (px != nullptr && is_al(px, 15U))) && is_al(v.v_bank_bf16, 15U) &&
        is_al(v.dy_bank_bf16, 15U) && is_al(v.queries, 15U) && is_al(v.post_gamma, 15U) &&
        is_al(v.dx_f32_out, 15U) && is_al(v.dx_bf16_out, 15U);
    if (!ok) {
        return false;
    }
    const int sm = std::max(1, query_cur_bwd_sm_count());
    const int rb = (cfg.rows + 3) / 4;
    const int nb = (v.dgamma_post != nullptr) ? std::min(rb, sm * 8) : rb;
    const unsigned int grid = static_cast<unsigned int>(nb);
    const bool use_rstd = (v.rstd_bank != nullptr);
    const bool bf16_px = need_post && (v.post_x_bf16_in != nullptr);
    const bool w512 = (cfg.width == kFastWidth) && (ndq == 0 || v.queries != nullptr) &&
        (!need_post || v.post_gamma != nullptr);

    static const BwdKernelFn kKernels[16] = {
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<false, false, false, false>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<false, false, false, true>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<false, false, true, false>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<false, false, true, true>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<false, true, false, false>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<false, true, false, true>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<false, true, true, false>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<false, true, true, true>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<true, false, false, false>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<true, false, false, true>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<true, false, true, false>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<true, false, true, true>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<true, true, false, false>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<true, true, false, true>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<true, true, true, false>,
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<true, true, true, true>,
    };
    const int mode =
        (w512 ? 8 : 0) | (v.alpha_src_major ? 4 : 0) | (use_rstd ? 2 : 0) | (bf16_px ? 1 : 0);
    kKernels[mode]<<<grid, 128U, 0U, stream>>>(cfg, v, total_q, l2_pin);
    return true;
}

}  // namespace hydra3::v71::kernels
