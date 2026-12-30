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

__global__ void __launch_bounds__(32, 1) mortal_set_real_b_kernel(int* dst, int val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *dst = val;
    }
}

__global__ void __launch_bounds__(256, 4) mortal_stem_im2col_kernel(StemIm2ColArgs a) {
    const int bl = static_cast<int>(blockIdx.x);
    if (bl >= a.B * kLen) {
        return;
    }
    const int b = bl / kLen;
    const int l = bl - b * kLen;
    const int raw_real_b = (a.d_real_b != nullptr) ? *a.d_real_b : a.B;
    const int real_b = (raw_real_b < a.B) ? raw_real_b : a.B;
    const Sz row_off = static_cast<Sz>(bl) * static_cast<Sz>(3 * kInCh);
    if (b >= real_b) {
        for (int c = static_cast<int>(threadIdx.x); c < kInCh; c += 256) {
            if (a.col_bf16 != nullptr) {
                const Bf16 z = __float2bfloat16(0.0F);
                a.col_bf16[row_off + static_cast<Sz>(c)] = z;
                a.col_bf16[row_off + static_cast<Sz>(kInCh + c)] = z;
                a.col_bf16[row_off + static_cast<Sz>(2 * kInCh + c)] = z;
            } else {
                a.col_f32[row_off + static_cast<Sz>(c)] = 0.0F;
                a.col_f32[row_off + static_cast<Sz>(kInCh + c)] = 0.0F;
                a.col_f32[row_off + static_cast<Sz>(2 * kInCh + c)] = 0.0F;
            }
        }
        return;
    }
    const float* base_obs = a.obs_nchw + static_cast<Sz>(b) * static_cast<Sz>(kInCh * kLen);

    for (int c = static_cast<int>(threadIdx.x); c < kInCh; c += 256) {
        const float* ch_ptr = base_obs + static_cast<Sz>(c) * static_cast<Sz>(kLen);
        const float v0 = (l > 0) ? ch_ptr[l - 1] : 0.0F;
        const float v1 = ch_ptr[l];
        const float v2 = (l + 1 < kLen) ? ch_ptr[l + 1] : 0.0F;
        if (a.col_bf16 != nullptr) {
            a.col_bf16[row_off + static_cast<Sz>(c)] = __float2bfloat16(v0);
            a.col_bf16[row_off + static_cast<Sz>(kInCh + c)] = __float2bfloat16(v1);
            a.col_bf16[row_off + static_cast<Sz>(2 * kInCh + c)] = __float2bfloat16(v2);
        } else {
            a.col_f32[row_off + static_cast<Sz>(c)] = v0;
            a.col_f32[row_off + static_cast<Sz>(kInCh + c)] = v1;
            a.col_f32[row_off + static_cast<Sz>(2 * kInCh + c)] = v2;
        }
    }
}

__global__ void __launch_bounds__(256, 4) mortal_stem_im2col_tiled_kernel(StemIm2ColTiledArgs a) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b = blk >> 5;
    if (b >= a.B) {
        return;
    }
    const int tile = blk & 31;
    const int c0 = tile << 5;
    const int c_rem = kInCh - c0;
    const int n_ch = (c_rem < 32) ? c_rem : 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int raw_real_b = (a.d_real_b != nullptr) ? *a.d_real_b : a.B;
    const int real_b = (raw_real_b < a.B) ? raw_real_b : a.B;
    const Sz k_stride_sz = static_cast<Sz>(a.k_stride);
    const int pad_k = a.k_stride - kStemKRaw;
    const bool write_pad =
        (a.col_bf16 != nullptr) && (tile == 31) && (lane >= n_ch) && (lane < n_ch + pad_k);

    if (b >= real_b) {
        const Bf16 z = __float2bfloat16(0.0F);
        if (lane < n_ch) {
            const int c = c0 + lane;
            for (int l = warp; l < kLen; l += 8) {
                const Sz row_off = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * k_stride_sz;
                if (a.col_bf16 != nullptr) {
                    a.col_bf16[row_off + static_cast<Sz>(c)] = z;
                    a.col_bf16[row_off + static_cast<Sz>(kInCh + c)] = z;
                    a.col_bf16[row_off + static_cast<Sz>(2 * kInCh + c)] = z;
                } else {
                    a.col_f32[row_off + static_cast<Sz>(c)] = 0.0F;
                    a.col_f32[row_off + static_cast<Sz>(kInCh + c)] = 0.0F;
                    a.col_f32[row_off + static_cast<Sz>(2 * kInCh + c)] = 0.0F;
                }
            }
        } else if (write_pad) {
            const Sz pad_col = static_cast<Sz>(kStemKRaw + (lane - n_ch));
            for (int l = warp; l < kLen; l += 8) {
                const Sz row_off = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * k_stride_sz;
                a.col_bf16[row_off + pad_col] = z;
            }
        }
        return;
    }

    __shared__ float s_tile[kLen][33];  // 4,488 B, stride-33 bank-conflict-free transpose
    const float* base =
        a.obs_nchw + (static_cast<Sz>(b) * static_cast<Sz>(kInCh) + static_cast<Sz>(c0)) * kLen;
    const int total_in = n_ch * kLen;
    for (int idx = tid; idx < total_in; idx += 256) {
        const int c_loc = idx / kLen;
        const int l = idx - c_loc * kLen;
        s_tile[l][c_loc] = base[idx];
    }
    __syncthreads();

    if (lane < n_ch) {
        const int c = c0 + lane;
        for (int l = warp; l < kLen; l += 8) {
            const float v0 = (l > 0) ? s_tile[l - 1][lane] : 0.0F;
            const float v1 = s_tile[l][lane];
            const float v2 = (l + 1 < kLen) ? s_tile[l + 1][lane] : 0.0F;
            const Sz row_off = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * k_stride_sz;
            if (a.col_bf16 != nullptr) {
                a.col_bf16[row_off + static_cast<Sz>(c)] = __float2bfloat16(v0);
                a.col_bf16[row_off + static_cast<Sz>(kInCh + c)] = __float2bfloat16(v1);
                a.col_bf16[row_off + static_cast<Sz>(2 * kInCh + c)] = __float2bfloat16(v2);
            } else {
                a.col_f32[row_off + static_cast<Sz>(c)] = v0;
                a.col_f32[row_off + static_cast<Sz>(kInCh + c)] = v1;
                a.col_f32[row_off + static_cast<Sz>(2 * kInCh + c)] = v2;
            }
        }
    } else if (write_pad) {
        const Bf16 z = __float2bfloat16(0.0F);
        const Sz pad_col = static_cast<Sz>(kStemKRaw + (lane - n_ch));
        for (int l = warp; l < kLen; l += 8) {
            const Sz row_off = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * k_stride_sz;
            a.col_bf16[row_off + pad_col] = z;
        }
    }
}

__global__ void __launch_bounds__(256, 4) mortal_bn_mish_im2col_kernel(BnMishIm2ColArgs a) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b = blk >> 1;
    const int half = blk & 1;
    if (b >= a.B) {
        return;
    }
    const int c = static_cast<int>(threadIdx.x);
    const int l_begin = half * 17;
    const int l_end = l_begin + 17;
    const float sc = a.scale[c];
    const float sh = a.shift[c];
    const Sz b_off = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    const float* xb_f32 = (a.x_f32 != nullptr) ? (a.x_f32 + b_off) : nullptr;
    const Bf16* xb_bf16 = (a.x_bf16 != nullptr) ? (a.x_bf16 + b_off) : nullptr;

    auto eval_at = [&](int l) -> float {
        if (l < 0 || l >= kLen) {
            return 0.0F;
        }
        const Sz idx = static_cast<Sz>(l) * kC + static_cast<Sz>(c);
        const float xv = (xb_bf16 != nullptr) ? __bfloat162float(xb_bf16[idx]) : xb_f32[idx];
        return mish_f32(fmaf(xv, sc, sh));
    };

    float vp = eval_at(l_begin - 1);
    float vc = eval_at(l_begin);
    for (int l = l_begin; l < l_end; ++l) {
        const float vn = eval_at(l + 1);
        const Sz row = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * static_cast<Sz>(3 * kC);
        if (a.col_bf16 != nullptr) {
            a.col_bf16[row + static_cast<Sz>(c)] = __float2bfloat16(vp);
            a.col_bf16[row + static_cast<Sz>(kC + c)] = __float2bfloat16(vc);
            a.col_bf16[row + static_cast<Sz>(2 * kC + c)] = __float2bfloat16(vn);
        } else {
            a.col_f32[row + static_cast<Sz>(c)] = vp;
            a.col_f32[row + static_cast<Sz>(kC + c)] = vc;
            a.col_f32[row + static_cast<Sz>(2 * kC + c)] = vn;
        }
        vp = vc;
        vc = vn;
    }
}

__global__ void __launch_bounds__(128, 8) mortal_bn_mish_im2col_hopper_kernel(
    BnMishIm2ColHopperArgs a
) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b = blk / a.chunks_per_b;
    const int ch = blk - b * a.chunks_per_b;
    if (b >= a.B) {
        return;
    }
    const int step = (kLen + a.chunks_per_b - 1) / a.chunks_per_b;
    const int l_begin = ch * step;
    if (l_begin >= kLen) {
        return;
    }
    const int l_end = (l_begin + step < kLen) ? (l_begin + step) : kLen;
    const int l_lo = (l_begin > 0) ? (l_begin - 1) : 0;
    const int l_hi = (l_end < kLen) ? (l_end + 1) : kLen;
    const int n_eval = l_hi - l_lo;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(a.scale) + lane * 2);
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(a.scale) + lane * 2 + 1);
    const float4 sh0 = __ldg(reinterpret_cast<const float4*>(a.shift) + lane * 2);
    const float4 sh1 = __ldg(reinterpret_cast<const float4*>(a.shift) + lane * 2 + 1);

    const Sz b_off = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    const float* xb_f32 = (a.x_f32 != nullptr) ? (a.x_f32 + b_off) : nullptr;
    const Bf16* xb_bf16 = (a.x_bf16 != nullptr) ? (a.x_bf16 + b_off) : nullptr;
    auto* col_u4 = reinterpret_cast<uint4*>(a.col_bf16);

    extern __shared__ uint4 s_bn_mish_y[];  // [n_eval][32], 16B aligned, bank-conflict-free!

    for (int r = warp; r < n_eval; r += 4) {
        const int l = l_lo + r;
        float4 x0{};
        float4 x1{};
        if (xb_bf16 != nullptr) {
            const uint4 u =
                __ldg(reinterpret_cast<const uint4*>(xb_bf16 + static_cast<Sz>(l) * kC) + lane);
            x0 = unpack_bf16x4(u.x, u.y);
            x1 = unpack_bf16x4(u.z, u.w);
        } else {
            const auto* f4 =
                reinterpret_cast<const float4*>(xb_f32 + static_cast<Sz>(l) * kC) + lane * 2;
            x0 = __ldg(f4);
            x1 = __ldg(f4 + 1);
        }
        const uint2 y0 = pack_bf16x4(
            mish_f32(fmaf(x0.x, sc0.x, sh0.x)),
            mish_f32(fmaf(x0.y, sc0.y, sh0.y)),
            mish_f32(fmaf(x0.z, sc0.z, sh0.z)),
            mish_f32(fmaf(x0.w, sc0.w, sh0.w))
        );
        const uint2 y1 = pack_bf16x4(
            mish_f32(fmaf(x1.x, sc1.x, sh1.x)),
            mish_f32(fmaf(x1.y, sc1.y, sh1.y)),
            mish_f32(fmaf(x1.z, sc1.z, sh1.z)),
            mish_f32(fmaf(x1.w, sc1.w, sh1.w))
        );
        s_bn_mish_y[r * 32 + lane] = make_uint4(y0.x, y0.y, y1.x, y1.y);
    }
    __syncthreads();

    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
    if (l_end - l_begin == 1) {
        if (warp < 3) {
            const int l = l_begin;
            const int tap_l = l + (warp - 1);
            const uint4 val =
                (tap_l >= 0 && tap_l < kLen) ? s_bn_mish_y[(tap_l - l_lo) * 32 + lane] : z4;
            const Sz row_u4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 96U;
            col_u4[row_u4 + static_cast<Sz>(warp) * 32U + static_cast<Sz>(lane)] = val;
        }
    } else {
        for (int l = l_begin + warp; l < l_end; l += 4) {
            const int r = l - l_lo;
            const Sz row_u4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 96U;
            col_u4[row_u4 + static_cast<Sz>(lane)] =
                (l > 0) ? s_bn_mish_y[(r - 1) * 32 + lane] : z4;
            col_u4[row_u4 + 32U + static_cast<Sz>(lane)] = s_bn_mish_y[r * 32 + lane];
            col_u4[row_u4 + 64U + static_cast<Sz>(lane)] =
                (l + 1 < kLen) ? s_bn_mish_y[(r + 1) * 32 + lane] : z4;
        }
    }
}

__global__ void __launch_bounds__(128, 8) mortal_bn_mish_im2col_hopper_f32_kernel(
    BnMishIm2ColHopperF32Args a
) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b = blk / a.chunks_per_b;
    const int ch = blk - b * a.chunks_per_b;
    if (b >= a.B) {
        return;
    }
    const int step = (kLen + a.chunks_per_b - 1) / a.chunks_per_b;
    const int l_begin = ch * step;
    if (l_begin >= kLen) {
        return;
    }
    const int l_end = (l_begin + step < kLen) ? (l_begin + step) : kLen;
    const int l_lo = (l_begin > 0) ? (l_begin - 1) : 0;
    const int l_hi = (l_end < kLen) ? (l_end + 1) : kLen;
    const int n_eval = l_hi - l_lo;

    const int tid = static_cast<int>(threadIdx.x);
    const int row_grp = tid >> 6;  // 0 or 1 (2 rows in parallel per CTA)
    const int f4_col = tid & 63;  // 0..63 (256 channels / 4)

    const float4 sc = __ldg(reinterpret_cast<const float4*>(a.scale) + f4_col);
    const float4 sh = __ldg(reinterpret_cast<const float4*>(a.shift) + f4_col);

    const Sz b_off_f4 = static_cast<Sz>(b) * static_cast<Sz>(kLen * 64);
    const auto* xb_f4 = reinterpret_cast<const float4*>(a.x_f32) + b_off_f4;
    auto* col_f4 = reinterpret_cast<float4*>(a.col_f32);

    extern __shared__ float4 s_bn_mish_f4[];  // [n_eval][64], 16B aligned, bank-conflict-free!

    for (int r = row_grp; r < n_eval; r += 2) {
        const int l = l_lo + r;
        const float4 xv = __ldg(xb_f4 + static_cast<Sz>(l) * 64U + static_cast<Sz>(f4_col));
        s_bn_mish_f4[r * 64 + f4_col] = make_float4(
            mish_f32(fmaf(xv.x, sc.x, sh.x)),
            mish_f32(fmaf(xv.y, sc.y, sh.y)),
            mish_f32(fmaf(xv.z, sc.z, sh.z)),
            mish_f32(fmaf(xv.w, sc.w, sh.w))
        );
    }
    __syncthreads();

    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    for (int l = l_begin + row_grp; l < l_end; l += 2) {
        const int r = l - l_lo;
        const Sz row_f4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 192U;
        col_f4[row_f4 + static_cast<Sz>(f4_col)] =
            (l > 0) ? s_bn_mish_f4[(r - 1) * 64 + f4_col] : z4;
        col_f4[row_f4 + 64U + static_cast<Sz>(f4_col)] = s_bn_mish_f4[r * 64 + f4_col];
        col_f4[row_f4 + 128U + static_cast<Sz>(f4_col)] =
            (l + 1 < kLen) ? s_bn_mish_f4[(r + 1) * 64 + f4_col] : z4;
    }
}

}  // namespace

void launch_mortal_stem_im2col(const StemIm2ColArgs& a, cudaStream_t stream) {
    mortal_stem_im2col_kernel<<<static_cast<unsigned int>(a.B * kLen), 256U, 0U, stream>>>(a);
}

void launch_mortal_stem_im2col_tiled(const StemIm2ColTiledArgs& a, cudaStream_t stream) {
    mortal_stem_im2col_tiled_kernel<<<static_cast<unsigned int>(a.B * 32), 256U, 0U, stream>>>(a);
}

void launch_mortal_bn_mish_im2col(const BnMishIm2ColArgs& a, cudaStream_t stream) {
    mortal_bn_mish_im2col_kernel<<<static_cast<unsigned int>(a.B * 2), 256U, 0U, stream>>>(a);
}

void launch_mortal_bn_mish_im2col_hopper(
    const BnMishIm2ColHopperArgs& a,
    unsigned int smem_bytes,
    cudaStream_t stream
) {
    mortal_bn_mish_im2col_hopper_kernel<<<
        static_cast<unsigned int>(a.B * a.chunks_per_b),
        128U,
        smem_bytes,
        stream>>>(a);
}

void launch_mortal_bn_mish_im2col_hopper_f32(
    const BnMishIm2ColHopperF32Args& a,
    unsigned int smem_bytes,
    cudaStream_t stream
) {
    mortal_bn_mish_im2col_hopper_f32_kernel<<<
        static_cast<unsigned int>(a.B * a.chunks_per_b),
        128U,
        smem_bytes,
        stream>>>(a);
}

void launch_mortal_set_real_b(int* dst, int val, cudaStream_t stream) {
    mortal_set_real_b_kernel<<<1U, 32U, 0U, stream>>>(dst, val);
}

}  // namespace hydra3::ext::mortal_detail
