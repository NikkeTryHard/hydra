#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

#include "mortal_net_common.cuh"

namespace hydra3::ext::mortal_detail {
namespace {

__global__ void __launch_bounds__(544, 2) mortal_ca_resadd_hopper_kernel(CaResAddHopperArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    if (b >= a.B || sp >= a.c_splits) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const Sz base = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    auto* xb_f4 = reinterpret_cast<float4*>(a.x_nlc + base);
    const auto* hb_u4 = reinterpret_cast<const uint4*>(a.h_bf16 + base);
    auto* col_u4 = reinterpret_cast<uint4*>(a.next_col);

    alignas(16) __shared__ uint4 s_h[kLen][kHopperCaBf16RowU4];  // 19,584 B (reused for im2col!)
    alignas(16) __shared__ float s_avg[kC];  // 1,024 B
    alignas(16) __shared__ float s_mx[kC];  // 1,024 B
    alignas(16) __shared__ float s_psum[3][kC];  // 3,072 B (quarters 1..3 partial sums)
    alignas(16) __shared__ float s_pmx[3][kC];  // 3,072 B (quarters 1..3 partial maxes)
    alignas(16) __shared__ float s_h1_avg[kCaHidden];  // 64 B
    alignas(16) __shared__ float s_h1_mx[kCaHidden];  // 64 B
    alignas(16) __shared__ float s_gate_lo[132];  // 528 B (+4 pad shifts s_gate_hi by +4 banks)
    alignas(16) __shared__ float s_gate_hi[128];  // 512 B

    // 17 warps x 2 exact full passes cover all 34 rows with zero idle warps!
    s_h[warp][lane] = __ldg(hb_u4 + static_cast<Sz>(warp) * 32U + static_cast<Sz>(lane));
    s_h[warp + 17][lane] = __ldg(hb_u4 + static_cast<Sz>(warp + 17) * 32U + static_cast<Sz>(lane));
    __syncthreads();

    // 4-quarter x 32-bit bfloat162 vectorized FP32 reduction across l=0..33 (0 bank conflicts!)
    {
        float psum_a = 0.0F;
        float psum_b = 0.0F;
        float pmx_a = -1.0e30F;
        float pmx_b = -1.0e30F;
        const int pair = tid & 127;
        const int q = tid >> 7;
        if (tid < 512) {
            const auto* s_h2 = reinterpret_cast<const __nv_bfloat162*>(s_h);
            const int l0 = (q == 0) ? 0 : ((q == 1) ? 9 : ((q == 2) ? 17 : 26));
            float sa0 = 0.0F;
            float sa1 = 0.0F;
            float sb0 = 0.0F;
            float sb1 = 0.0F;
            float ma0 = -1.0e30F;
            float ma1 = -1.0e30F;
            float mb0 = -1.0e30F;
            float mb1 = -1.0e30F;
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const float2 f0 =
                    __bfloat1622float2(s_h2[(l0 + j) * kHopperCaBf16RowBf16x2 + pair]);
                const float2 f1 =
                    __bfloat1622float2(s_h2[(l0 + j + 1) * kHopperCaBf16RowBf16x2 + pair]);
                sa0 += f0.x;
                sb0 += f0.y;
                sa1 += f1.x;
                sb1 += f1.y;
                ma0 = fmaxf(ma0, f0.x);
                mb0 = fmaxf(mb0, f0.y);
                ma1 = fmaxf(ma1, f1.x);
                mb1 = fmaxf(mb1, f1.y);
            }
            psum_a = sa0 + sa1;
            psum_b = sb0 + sb1;
            pmx_a = fmaxf(ma0, ma1);
            pmx_b = fmaxf(mb0, mb1);
            if ((q & 1) == 0) {
                const float2 f8 =
                    __bfloat1622float2(s_h2[(l0 + 8) * kHopperCaBf16RowBf16x2 + pair]);
                psum_a += f8.x;
                psum_b += f8.y;
                pmx_a = fmaxf(pmx_a, f8.x);
                pmx_b = fmaxf(pmx_b, f8.y);
            }
            if (q > 0) {
                reinterpret_cast<float2*>(s_psum[q - 1])[pair] = make_float2(psum_a, psum_b);
                reinterpret_cast<float2*>(s_pmx[q - 1])[pair] = make_float2(pmx_a, pmx_b);
            }
        }
        __syncthreads();
        if (tid < 128) {
            const float2 p1 = reinterpret_cast<const float2*>(s_psum[0])[pair];
            const float2 p2 = reinterpret_cast<const float2*>(s_psum[1])[pair];
            const float2 p3 = reinterpret_cast<const float2*>(s_psum[2])[pair];
            const float inv_len = 1.0F / static_cast<float>(kLen);
            reinterpret_cast<float2*>(s_avg)[pair] = make_float2(
                ((psum_a + p1.x) + (p2.x + p3.x)) * inv_len,
                ((psum_b + p1.y) + (p2.y + p3.y)) * inv_len
            );
            const float2 m1 = reinterpret_cast<const float2*>(s_pmx[0])[pair];
            const float2 m2 = reinterpret_cast<const float2*>(s_pmx[1])[pair];
            const float2 m3 = reinterpret_cast<const float2*>(s_pmx[2])[pair];
            reinterpret_cast<float2*>(s_mx)[pair] = make_float2(
                fmaxf(fmaxf(pmx_a, m1.x), fmaxf(m2.x, m3.x)),
                fmaxf(fmaxf(pmx_b, m1.y), fmaxf(m2.y, m3.y))
            );
        }
    }
    __syncthreads();

    // 16 full warps compute fc0 (256 -> 16) + Mish via 100% coalesced float4 + warp shuffle
    if (warp < 16) {
        const auto* w0k4 = reinterpret_cast<const float4*>(a.fc0_w + static_cast<Sz>(warp) * kC);
        const auto* avg4 = reinterpret_cast<const float4*>(s_avg);
        const auto* mx4 = reinterpret_cast<const float4*>(s_mx);
        const float4 w0 = __ldg(w0k4 + lane);
        const float4 w1 = __ldg(w0k4 + 32 + lane);
        const float4 a0 = avg4[lane];
        const float4 a1 = avg4[32 + lane];
        const float4 mx0 = mx4[lane];
        const float4 mx1 = mx4[32 + lane];
        float da = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w0.z, a0.z, w0.w * a0.w)));
        da = fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, fmaf(w1.z, a1.z, fmaf(w1.w, a1.w, da))));
        float dm = fmaf(w0.x, mx0.x, fmaf(w0.y, mx0.y, fmaf(w0.z, mx0.z, w0.w * mx0.w)));
        dm = fmaf(w1.x, mx1.x, fmaf(w1.y, mx1.y, fmaf(w1.z, mx1.z, fmaf(w1.w, mx1.w, dm))));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            da += __shfl_xor_sync(0xFFFFFFFFU, da, off);
            dm += __shfl_xor_sync(0xFFFFFFFFU, dm, off);
        }
        if (lane == 0) {
            const float b0 = __ldg(a.fc0_b + warp);
            s_h1_avg[warp] = mish_f32(da + b0);
            s_h1_mx[warp] = mish_f32(dm + b0);
        }
    }
    __syncthreads();

    // 100% coalesced float4 fc1 (16 -> c_per_sp) + sigmoid gate into bank-conflict-free split halves
    if (tid < 512) {
        const int c_per_sp = kC / a.c_splits;
        const int c_off = sp * c_per_sp;
        const int n_f4 = c_per_sp * 4;
        const auto* w1_f4 =
            reinterpret_cast<const float4*>(a.fc1_w + static_cast<Sz>(c_off) * kCaHidden);
        const auto* h1a4 = reinterpret_cast<const float4*>(s_h1_avg);
        const auto* h1m4 = reinterpret_cast<const float4*>(s_h1_mx);
        for (int idx = tid; idx < n_f4; idx += 512) {
            const int loc_c = idx >> 2;
            const int q = idx & 3;
            const float4 w = __ldg(w1_f4 + idx);
            const float4 ha = h1a4[q];
            const float4 hm = h1m4[q];
            float za = fmaf(w.x, ha.x, fmaf(w.y, ha.y, fmaf(w.z, ha.z, w.w * ha.w)));
            float zm = fmaf(w.x, hm.x, fmaf(w.y, hm.y, fmaf(w.z, hm.z, w.w * hm.w)));
            za += __shfl_xor_sync(0xFFFFFFFFU, za, 2);
            zm += __shfl_xor_sync(0xFFFFFFFFU, zm, 2);
            za += __shfl_xor_sync(0xFFFFFFFFU, za, 1);
            zm += __shfl_xor_sync(0xFFFFFFFFU, zm, 1);
            if (q == 0) {
                const int c_glob = c_off + loc_c;
                const float b1 = __ldg(a.fc1_b + c_glob);
                const float gval = 1.0F / (1.0F + __expf(-((za + b1) + (zm + b1))));
                const int g_idx = ((c_glob >> 3) << 2) | (c_glob & 3);
                if ((c_glob & 4) == 0) {
                    s_gate_lo[g_idx] = gval;
                } else {
                    s_gate_hi[g_idx] = gval;
                }
            }
        }
    }
    __syncthreads();

    // Update x_nlc (float4) + compute next BN+Mish into s_h (reused SMEM!) for this CTA's slice.
    // c_splits==1: l_step=17 (2 exact passes, zero idle warps); c_splits==2: l_step=34 (1 exact pass).
    // Half-scoped loads keep peak live registers <= 56 so 2 CTAs/SM run with STACK: 0!
    const int u4_per_sp = 32 / a.c_splits;
    const int u4_off = sp * u4_per_sp;
    const int u_loc = tid & (u4_per_sp - 1);
    const int u_glob = u4_off + u_loc;
    const int l_start = tid / u4_per_sp;
    const int l_step = 544 / u4_per_sp;

    if (l_start < kLen) {
        const auto* gate_lo_f4 = reinterpret_cast<const float4*>(s_gate_lo);
        const auto* gate_hi_f4 = reinterpret_cast<const float4*>(s_gate_hi);
        const auto* ns_f4 = reinterpret_cast<const float4*>(a.next_bn_s) + u_glob * 2;
        const auto* nb_f4 = reinterpret_cast<const float4*>(a.next_bn_b) + u_glob * 2;

        for (int l = l_start; l < kLen; l += l_step) {
            const uint4 hu = s_h[l][u_glob];
            const Sz x_idx = (static_cast<Sz>(l) * 32U + static_cast<Sz>(u_glob)) * 2U;
            uint2 y0{};
            {
                const float4 g0 = gate_lo_f4[u_glob];
                const float4 ns0 = __ldg(ns_f4);
                const float4 nb0 = __ldg(nb_f4);
                const float4 x0 = xb_f4[x_idx];
                const float4 h0 = unpack_bf16x4(hu.x, hu.y);
                const float n0 = fmaf(h0.x, g0.x, x0.x);
                const float n1 = fmaf(h0.y, g0.y, x0.y);
                const float n2 = fmaf(h0.z, g0.z, x0.z);
                const float n3 = fmaf(h0.w, g0.w, x0.w);
                xb_f4[x_idx] = make_float4(n0, n1, n2, n3);
                y0 = pack_bf16x4(
                    mish_f32(fmaf(n0, ns0.x, nb0.x)),
                    mish_f32(fmaf(n1, ns0.y, nb0.y)),
                    mish_f32(fmaf(n2, ns0.z, nb0.z)),
                    mish_f32(fmaf(n3, ns0.w, nb0.w))
                );
            }
            uint2 y1{};
            {
                const float4 g1 = gate_hi_f4[u_glob];
                const float4 ns1 = __ldg(ns_f4 + 1);
                const float4 nb1 = __ldg(nb_f4 + 1);
                const float4 x1 = xb_f4[x_idx + 1U];
                const float4 h1 = unpack_bf16x4(hu.z, hu.w);
                const float n4 = fmaf(h1.x, g1.x, x1.x);
                const float n5 = fmaf(h1.y, g1.y, x1.y);
                const float n6 = fmaf(h1.z, g1.z, x1.z);
                const float n7 = fmaf(h1.w, g1.w, x1.w);
                xb_f4[x_idx + 1U] = make_float4(n4, n5, n6, n7);
                y1 = pack_bf16x4(
                    mish_f32(fmaf(n4, ns1.x, nb1.x)),
                    mish_f32(fmaf(n5, ns1.y, nb1.y)),
                    mish_f32(fmaf(n6, ns1.z, nb1.z)),
                    mish_f32(fmaf(n7, ns1.w, nb1.w))
                );
            }
            s_h[l][u_glob] = make_uint4(y0.x, y0.y, y1.x, y1.y);
        }
    }
    __syncthreads();

    // Emit 128-bit coalesced 3-tap im2col for this CTA's channel slice directly from SMEM s_h!
    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
    for (int l = l_start; l < kLen; l += l_step) {
        const Sz row_u4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 96U;
        col_u4[row_u4 + static_cast<Sz>(u_glob)] = (l > 0) ? s_h[l - 1][u_glob] : z4;
        col_u4[row_u4 + 32U + static_cast<Sz>(u_glob)] = s_h[l][u_glob];
        col_u4[row_u4 + 64U + static_cast<Sz>(u_glob)] = (l + 1 < kLen) ? s_h[l + 1][u_glob] : z4;
    }
}

__global__ void __launch_bounds__(544, 2) mortal_ca_resadd_hopper_f32_kernel(
    CaResAddHopperF32Args a
) {
    const int b = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    if (b >= a.B || sp >= a.c_splits) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const Sz base = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    auto* xb_f4 = reinterpret_cast<float4*>(a.x_nlc + base);
    const auto* hb_f4 = reinterpret_cast<const float4*>(a.h_f32 + base);
    auto* col_f4 = reinterpret_cast<float4*>(a.next_col);

    alignas(16) __shared__ float4 s_h[kLen][64];  // 34,816 B (single read of h, reused for im2col!)
    alignas(16) __shared__ float s_avg[kC];  // 1,024 B
    alignas(16) __shared__ float s_mx[kC];  // 1,024 B
    alignas(16) __shared__ float s_h1_avg[kCaHidden];  // 64 B
    alignas(16) __shared__ float s_h1_mx[kCaHidden];  // 64 B
    alignas(16) __shared__ float s_gate[kC];  // 1,024 B

    // 17 warps x 4 exact 128-bit passes cover all 34 x 64 = 2,176 float4s with zero idle warps!
    s_h[warp][lane] = __ldg(hb_f4 + static_cast<Sz>(warp) * 64U + static_cast<Sz>(lane));
    s_h[warp][lane + 32] = __ldg(hb_f4 + static_cast<Sz>(warp) * 64U + static_cast<Sz>(lane + 32));
    s_h[warp + 17][lane] = __ldg(hb_f4 + static_cast<Sz>(warp + 17) * 64U + static_cast<Sz>(lane));
    s_h[warp + 17][lane + 32] =
        __ldg(hb_f4 + static_cast<Sz>(warp + 17) * 64U + static_cast<Sz>(lane + 32));
    __syncthreads();

    // 2 halves/channel x 4-way ILP unrolled FP32 reduction across l=0..33 (32-bit LDS, 0 conflicts)
    {
        float psum = 0.0F;
        float pmx = -1.0e30F;
        const int c = tid & 255;
        const int half = tid >> 8;
        if (tid < 512) {
            const auto* s_hf = reinterpret_cast<const float*>(s_h);
            const int l0 = half * 17;
            float s0 = 0.0F;
            float s1 = 0.0F;
            float s2 = 0.0F;
            float s3 = 0.0F;
            float m0 = -1.0e30F;
            float m1 = -1.0e30F;
            float m2 = -1.0e30F;
            float m3 = -1.0e30F;
#pragma unroll
            for (int j = 0; j < 16; j += 4) {
                const float v0 = s_hf[(l0 + j + 0) * kC + c];
                const float v1 = s_hf[(l0 + j + 1) * kC + c];
                const float v2 = s_hf[(l0 + j + 2) * kC + c];
                const float v3 = s_hf[(l0 + j + 3) * kC + c];
                s0 += v0;
                s1 += v1;
                s2 += v2;
                s3 += v3;
                m0 = fmaxf(m0, v0);
                m1 = fmaxf(m1, v1);
                m2 = fmaxf(m2, v2);
                m3 = fmaxf(m3, v3);
            }
            const float v16 = s_hf[(l0 + 16) * kC + c];
            psum = ((s0 + s1) + (s2 + s3)) + v16;
            pmx = fmaxf(fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)), v16);
            if (half == 1) {
                s_avg[c] = psum;
                s_mx[c] = pmx;
            }
        }
        __syncthreads();
        if (tid < 256) {
            s_avg[c] = (psum + s_avg[c]) * (1.0F / static_cast<float>(kLen));
            s_mx[c] = fmaxf(pmx, s_mx[c]);
        }
    }
    __syncthreads();

    // 16 full warps compute fc0 (256 -> 16) + Mish via 100% coalesced float4 + warp shuffle
    if (warp < 16) {
        const auto* w0k4 = reinterpret_cast<const float4*>(a.fc0_w + static_cast<Sz>(warp) * kC);
        const auto* avg4 = reinterpret_cast<const float4*>(s_avg);
        const auto* mx4 = reinterpret_cast<const float4*>(s_mx);
        const float4 w0 = __ldg(w0k4 + lane);
        const float4 w1 = __ldg(w0k4 + 32 + lane);
        const float4 a0 = avg4[lane];
        const float4 a1 = avg4[32 + lane];
        const float4 mx0 = mx4[lane];
        const float4 mx1 = mx4[32 + lane];
        float da = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w0.z, a0.z, w0.w * a0.w)));
        da = fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, fmaf(w1.z, a1.z, fmaf(w1.w, a1.w, da))));
        float dm = fmaf(w0.x, mx0.x, fmaf(w0.y, mx0.y, fmaf(w0.z, mx0.z, w0.w * mx0.w)));
        dm = fmaf(w1.x, mx1.x, fmaf(w1.y, mx1.y, fmaf(w1.z, mx1.z, fmaf(w1.w, mx1.w, dm))));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            da += __shfl_xor_sync(0xFFFFFFFFU, da, off);
            dm += __shfl_xor_sync(0xFFFFFFFFU, dm, off);
        }
        if (lane == 0) {
            const float b0 = __ldg(a.fc0_b + warp);
            s_h1_avg[warp] = mish_f32(da + b0);
            s_h1_mx[warp] = mish_f32(dm + b0);
        }
    }
    __syncthreads();

    // 100% coalesced float4 fc1 (16 -> c_per_sp) + sigmoid gate for this CTA's channel slice
    if (tid < 512) {
        const int c_per_sp = kC / a.c_splits;
        const int c_off = sp * c_per_sp;
        const int n_f4 = c_per_sp * 4;
        const auto* w1_f4 =
            reinterpret_cast<const float4*>(a.fc1_w + static_cast<Sz>(c_off) * kCaHidden);
        const auto* h1a4 = reinterpret_cast<const float4*>(s_h1_avg);
        const auto* h1m4 = reinterpret_cast<const float4*>(s_h1_mx);
        for (int idx = tid; idx < n_f4; idx += 512) {
            const int loc_c = idx >> 2;
            const int q = idx & 3;
            const float4 w = __ldg(w1_f4 + idx);
            const float4 ha = h1a4[q];
            const float4 hm = h1m4[q];
            float za = fmaf(w.x, ha.x, fmaf(w.y, ha.y, fmaf(w.z, ha.z, w.w * ha.w)));
            float zm = fmaf(w.x, hm.x, fmaf(w.y, hm.y, fmaf(w.z, hm.z, w.w * hm.w)));
            za += __shfl_xor_sync(0xFFFFFFFFU, za, 2);
            zm += __shfl_xor_sync(0xFFFFFFFFU, zm, 2);
            za += __shfl_xor_sync(0xFFFFFFFFU, za, 1);
            zm += __shfl_xor_sync(0xFFFFFFFFU, zm, 1);
            if (q == 0) {
                const int c_glob = c_off + loc_c;
                const float b1 = __ldg(a.fc1_b + c_glob);
                s_gate[c_glob] = 1.0F / (1.0F + __expf(-((za + b1) + (zm + b1))));
            }
        }
    }
    __syncthreads();

    // Update x_nlc (float4) + compute next BN+Mish into s_h (reused SMEM!) + emit 3-tap im2col!
    const auto* gate_f4 = reinterpret_cast<const float4*>(s_gate);
    const auto* ns_f4 = reinterpret_cast<const float4*>(a.next_bn_s);
    const auto* nb_f4 = reinterpret_cast<const float4*>(a.next_bn_b);
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

    if (a.c_splits == 1) {
        for (int half_c = 0; half_c < 2; ++half_c) {
            const int u_glob = half_c * 32 + lane;
            const float4 g = gate_f4[u_glob];
            const float4 ns = __ldg(ns_f4 + u_glob);
            const float4 nb = __ldg(nb_f4 + u_glob);
            for (int row_p = 0; row_p < 2; ++row_p) {
                const int l = warp + row_p * 17;
                const float4 hv = s_h[l][u_glob];
                const Sz x_idx = static_cast<Sz>(l) * 64U + static_cast<Sz>(u_glob);
                const float4 xv = xb_f4[x_idx];
                const float n0 = fmaf(hv.x, g.x, xv.x);
                const float n1 = fmaf(hv.y, g.y, xv.y);
                const float n2 = fmaf(hv.z, g.z, xv.z);
                const float n3 = fmaf(hv.w, g.w, xv.w);
                xb_f4[x_idx] = make_float4(n0, n1, n2, n3);
                s_h[l][u_glob] = make_float4(
                    mish_f32(fmaf(n0, ns.x, nb.x)),
                    mish_f32(fmaf(n1, ns.y, nb.y)),
                    mish_f32(fmaf(n2, ns.z, nb.z)),
                    mish_f32(fmaf(n3, ns.w, nb.w))
                );
            }
        }
        __syncthreads();
        for (int row_p = 0; row_p < 2; ++row_p) {
            const int l = warp + row_p * 17;
            const Sz row_f4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 192U;
            for (int half_c = 0; half_c < 2; ++half_c) {
                const int u_glob = half_c * 32 + lane;
                col_f4[row_f4 + static_cast<Sz>(u_glob)] = (l > 0) ? s_h[l - 1][u_glob] : z4;
                col_f4[row_f4 + 64U + static_cast<Sz>(u_glob)] = s_h[l][u_glob];
                col_f4[row_f4 + 128U + static_cast<Sz>(u_glob)] =
                    (l + 1 < kLen) ? s_h[l + 1][u_glob] : z4;
            }
        }
    } else {
        const int f4_per_sp = 64 / a.c_splits;
        const int f4_off = sp * f4_per_sp;
        const int u_loc = tid & (f4_per_sp - 1);
        const int u_glob = f4_off + u_loc;
        const int l_start = tid / f4_per_sp;
        const int l_step = 544 / f4_per_sp;
        if (l_start < kLen) {
            const float4 g = gate_f4[u_glob];
            const float4 ns = __ldg(ns_f4 + u_glob);
            const float4 nb = __ldg(nb_f4 + u_glob);
            for (int l = l_start; l < kLen; l += l_step) {
                const float4 hv = s_h[l][u_glob];
                const Sz x_idx = static_cast<Sz>(l) * 64U + static_cast<Sz>(u_glob);
                const float4 xv = xb_f4[x_idx];
                const float n0 = fmaf(hv.x, g.x, xv.x);
                const float n1 = fmaf(hv.y, g.y, xv.y);
                const float n2 = fmaf(hv.z, g.z, xv.z);
                const float n3 = fmaf(hv.w, g.w, xv.w);
                xb_f4[x_idx] = make_float4(n0, n1, n2, n3);
                s_h[l][u_glob] = make_float4(
                    mish_f32(fmaf(n0, ns.x, nb.x)),
                    mish_f32(fmaf(n1, ns.y, nb.y)),
                    mish_f32(fmaf(n2, ns.z, nb.z)),
                    mish_f32(fmaf(n3, ns.w, nb.w))
                );
            }
        }
        __syncthreads();
        for (int l = l_start; l < kLen; l += l_step) {
            const Sz row_f4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 192U;
            col_f4[row_f4 + static_cast<Sz>(u_glob)] = (l > 0) ? s_h[l - 1][u_glob] : z4;
            col_f4[row_f4 + 64U + static_cast<Sz>(u_glob)] = s_h[l][u_glob];
            col_f4[row_f4 + 128U + static_cast<Sz>(u_glob)] =
                (l + 1 < kLen) ? s_h[l + 1][u_glob] : z4;
        }
    }
}

}  // namespace

void launch_mortal_ca_resadd_hopper(const CaResAddHopperArgs& a, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(a.B), static_cast<unsigned int>(a.c_splits));
    mortal_ca_resadd_hopper_kernel<<<grid, 544U, 0U, stream>>>(a);
}

void launch_mortal_ca_resadd_hopper_f32(const CaResAddHopperF32Args& a, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(a.B), static_cast<unsigned int>(a.c_splits));
    mortal_ca_resadd_hopper_f32_kernel<<<grid, 544U, 0U, stream>>>(a);
}

}  // namespace hydra3::ext::mortal_detail
