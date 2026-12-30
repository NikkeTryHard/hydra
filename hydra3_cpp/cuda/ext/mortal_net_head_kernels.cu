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

__global__ void __launch_bounds__(256, 4) mortal_ca_resadd_kernel(CaResAddFusedArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.B) {
        return;
    }
    const int c = static_cast<int>(threadIdx.x);
    const Sz base = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    float* xb = a.x_nlc + base;
    const Bf16* hb_bf16 = a.h_is_bf16 ? (static_cast<const Bf16*>(a.h_ptr) + base) : nullptr;
    const float* hb_f32 = a.h_is_bf16 ? nullptr : (static_cast<const float*>(a.h_ptr) + base);

    __shared__ Bf16 s_h[kLen][kC];  // 17 KB SMEM cache for BF16 h_nlc
    __shared__ float s_avg[kC];
    __shared__ float s_mx[kC];
    __shared__ float s_h1_avg[kCaHidden];
    __shared__ float s_h1_mx[kCaHidden];

    float sum = 0.0F;
    float mx = -1.0e30F;
    for (int l = 0; l < kLen; ++l) {
        const Sz idx = static_cast<Sz>(l) * kC + static_cast<Sz>(c);
        float v = 0.0F;
        if (a.h_is_bf16) {
            const Bf16 bv = hb_bf16[idx];
            s_h[l][c] = bv;
            v = __bfloat162float(bv);
        } else {
            v = hb_f32[idx];
        }
        sum += v;
        mx = fmaxf(mx, v);
    }

    s_avg[c] = sum * (1.0F / static_cast<float>(kLen));
    s_mx[c] = mx;
    __syncthreads();

    // 16 groups of 16 threads compute fc0 (256 -> 16) + Mish via half-warp shuffle!
    const int k = c >> 4;
    const int sub = c & 15;
    float da = 0.0F;
    float dm = 0.0F;
    const float* w0k = a.fc0_w + static_cast<Sz>(k) * kC;
#pragma unroll
    for (int j = sub; j < kC; j += 16) {
        const float w = w0k[j];
        da = fmaf(w, s_avg[j], da);
        dm = fmaf(w, s_mx[j], dm);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        da += __shfl_xor_sync(0xFFFFFFFFU, da, off);
        dm += __shfl_xor_sync(0xFFFFFFFFU, dm, off);
    }
    if (sub == 0) {
        const float b0 = a.fc0_b[k];
        s_h1_avg[k] = mish_f32(da + b0);
        s_h1_mx[k] = mish_f32(dm + b0);
    }
    __syncthreads();

    // Thread c computes fc1 (16 -> 256), sigmoid gate, updates x_nlc, AND fuses next bn+mish+im2col!
    const float* w1c = a.fc1_w + static_cast<Sz>(c) * kCaHidden;
    float za = a.fc1_b[c];
    float zm = za;
#pragma unroll
    for (int i = 0; i < kCaHidden; ++i) {
        const float w = w1c[i];
        za = fmaf(w, s_h1_avg[i], za);
        zm = fmaf(w, s_h1_mx[i], zm);
    }
    const float gate = 1.0F / (1.0F + __expf(-(za + zm)));
    const float next_sc = a.next_bn_s[c];
    const float next_sh = a.next_bn_b[c];
    Bf16* col_bf16 = a.h_is_bf16 ? static_cast<Bf16*>(a.next_col) : nullptr;
    float* col_f32 = a.h_is_bf16 ? nullptr : static_cast<float*>(a.next_col);

    auto step_x_mish = [&](int l) -> float {
        const Sz idx = static_cast<Sz>(l) * kC + static_cast<Sz>(c);
        const float hv = a.h_is_bf16 ? __bfloat162float(s_h[l][c]) : hb_f32[idx];
        const float nx = fmaf(hv, gate, xb[idx]);
        xb[idx] = nx;
        return mish_f32(fmaf(nx, next_sc, next_sh));
    };

    float vp = 0.0F;
    float vc = step_x_mish(0);
    for (int l = 0; l < kLen; ++l) {
        const float vn = (l + 1 < kLen) ? step_x_mish(l + 1) : 0.0F;
        const Sz row = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * static_cast<Sz>(3 * kC);
        if (col_bf16 != nullptr) {
            col_bf16[row + static_cast<Sz>(c)] = __float2bfloat16(vp);
            col_bf16[row + static_cast<Sz>(kC + c)] = __float2bfloat16(vc);
            col_bf16[row + static_cast<Sz>(2 * kC + c)] = __float2bfloat16(vn);
        } else {
            col_f32[row + static_cast<Sz>(c)] = vp;
            col_f32[row + static_cast<Sz>(kC + c)] = vc;
            col_f32[row + static_cast<Sz>(2 * kC + c)] = vn;
        }
        vp = vc;
        vc = vn;
    }
}

__global__ void __launch_bounds__(256, 4) mortal_bias_mish_kernel(BiasMishArgs a) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(a.rows) * static_cast<Sz>(a.cols);
    if (idx >= total) {
        return;
    }
    const int col = static_cast<int>(idx % static_cast<Sz>(a.cols));
    const float v = mish_f32(a.x_f32[idx] + a.bias[col]);
    a.x_f32[idx] = v;
    if (a.out_bf16_opt != nullptr) {
        a.out_bf16_opt[idx] = __float2bfloat16(v);
    }
}

__global__ void __launch_bounds__(64, 8) mortal_dueling_dqn_kernel(DuelingDqnArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    const int raw_real_b = (a.d_real_b != nullptr) ? *a.d_real_b : a.B;
    const int real_b = (raw_real_b < a.B) ? raw_real_b : a.B;
    if (b >= real_b) {
        return;
    }
    const int t = static_cast<int>(threadIdx.x);
    const float* r = a.raw47 + static_cast<Sz>(b) * kDqnOut;
    const std::uint8_t* m = a.mask46 + static_cast<Sz>(b) * kActSpace;
    float* qout = (a.q46_out != nullptr) ? (a.q46_out + static_cast<Sz>(b) * kActSpace) : nullptr;

    __shared__ float s_adv[64];
    __shared__ int s_leg[64];
    __shared__ float s_v;
    if (t == 0) {
        s_v = r[0] + a.bias47[0];
    }
    if (t < kActSpace) {
        const int leg = (m[t] != 0U) ? 1 : 0;
        s_leg[t] = leg;
        s_adv[t] = (leg != 0) ? (r[t + 1] + a.bias47[t + 1]) : 0.0F;
    } else {
        s_leg[t] = 0;
        s_adv[t] = 0.0F;
    }
    __syncthreads();

    __shared__ float s_mean;
    if (t == 0) {
        float sum = 0.0F;
        int cnt = 0;
        int best_a = 45;
        float best_adv = -1.0e30F;
        for (int k = 0; k < kActSpace; ++k) {
            if (s_leg[k] != 0) {
                const float ak = s_adv[k];
                sum += ak;
                ++cnt;
                if (ak > best_adv) {
                    best_adv = ak;
                    best_a = k;
                }
            }
        }
        s_mean = (cnt > 0) ? (sum / static_cast<float>(cnt)) : 0.0F;
        if (a.act_out != nullptr) {
            a.act_out[b] = best_a;
        }
    }
    __syncthreads();

    if (qout != nullptr && t < kActSpace) {
        qout[t] = (s_leg[t] != 0) ? (s_v + s_adv[t] - s_mean) : -1.0e30F;
    }
}

__global__ void __launch_bounds__(256, 4) mortal_cast_f32_bf16_kernel(CastF32ToBf16Args a) {
    const Sz i = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (i < a.n) {
        a.dst[i] = __float2bfloat16(a.src[i]);
    }
}

__global__ void __launch_bounds__(256, 4) mortal_cast_f32_bf16_padded_rows_kernel(
    CastF32ToBf16PaddedRowsArgs a
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz dst_c = static_cast<Sz>(a.dst_cols);
    const Sz total = static_cast<Sz>(a.rows) * dst_c;
    if (idx >= total) {
        return;
    }
    const Sz row = idx / dst_c;
    const Sz col = idx - row * dst_c;
    if (col < static_cast<Sz>(a.src_cols)) {
        a.dst[idx] = __float2bfloat16(a.src[row * static_cast<Sz>(a.src_cols) + col]);
    } else {
        a.dst[idx] = __float2bfloat16(0.0F);
    }
}

}  // namespace

void launch_mortal_ca_resadd(const CaResAddFusedArgs& a, cudaStream_t stream) {
    mortal_ca_resadd_kernel<<<static_cast<unsigned int>(a.B), 256U, 0U, stream>>>(a);
}

void launch_mortal_bias_mish(const BiasMishArgs& a, cudaStream_t stream) {
    const std::size_t tot = static_cast<std::size_t>(a.rows) * static_cast<std::size_t>(a.cols);
    const unsigned int blks = static_cast<unsigned int>((tot + 255U) / 256U);
    mortal_bias_mish_kernel<<<blks, 256U, 0U, stream>>>(a);
}

void launch_mortal_dueling_dqn(const DuelingDqnArgs& a, cudaStream_t stream) {
    mortal_dueling_dqn_kernel<<<static_cast<unsigned int>(a.B), 64U, 0U, stream>>>(a);
}

void launch_mortal_cast_f32_bf16(const CastF32ToBf16Args& a, cudaStream_t stream) {
    const unsigned int blks = static_cast<unsigned int>((a.n + 255U) / 256U);
    mortal_cast_f32_bf16_kernel<<<blks, 256U, 0U, stream>>>(a);
}

void launch_mortal_cast_f32_bf16_padded_rows(
    const CastF32ToBf16PaddedRowsArgs& a,
    cudaStream_t stream
) {
    const Sz n = static_cast<Sz>(a.rows) * static_cast<Sz>(a.dst_cols);
    const unsigned int blks = static_cast<unsigned int>((n + 255U) / 256U);
    mortal_cast_f32_bf16_padded_rows_kernel<<<blks, 256U, 0U, stream>>>(a);
}

}  // namespace hydra3::ext::mortal_detail
