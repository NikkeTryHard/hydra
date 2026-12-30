#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_block_ops.hpp"
#include "hydra3/v72/v72_bnet.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "v72_bnet_detail.cuh"

namespace hydra3::v72 {
using namespace bnet_detail;

__global__ void __launch_bounds__(128, 6) v72_bnet_step_attn_kernel(BNetStepAttnArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int kh = static_cast<int>(blockIdx.x) * 4 + warp;
    if (kh >= a.num_worlds * a.heads) {
        return;
    }
    const int h = kh % a.heads;
    const int kw = kh / a.heads;
    const Sz w2 = static_cast<Sz>(a.width >> 1);
    const Sz h2 = static_cast<Sz>(h * 32);
    const auto* src2 =
        reinterpret_cast<const __nv_bfloat162*>(a.step_qkv) + static_cast<Sz>(kw) * 3U * w2;
    const float2 qf = __bfloat1622float2(src2[h2 + lane]);

    // Store current step K & V into KV cache (128B coalesced warp write)
    auto* kc2 = reinterpret_cast<__nv_bfloat162*>(a.kv_k) + static_cast<Sz>(kw) * kBNetBlocks * w2;
    auto* vc2 = reinterpret_cast<__nv_bfloat162*>(a.kv_v) + static_cast<Sz>(kw) * kBNetBlocks * w2;
    const __nv_bfloat162 k_cur = src2[w2 + h2 + lane];
    const __nv_bfloat162 v_cur = src2[2U * w2 + h2 + lane];
    kc2[static_cast<Sz>(a.step_s) * w2 + h2 + lane] = k_cur;
    vc2[static_cast<Sz>(a.step_s) * w2 + h2 + lane] = v_cur;

    float sc_val = -1.0e30F;
    float mx = -1.0e30F;
    for (int t = 0; t <= a.step_s; ++t) {
        const float2 kf = (t == a.step_s)
            ? __bfloat1622float2(k_cur)
            : __bfloat1622float2(kc2[static_cast<Sz>(t) * w2 + h2 + lane]);
        float dot = qf.x * kf.x + qf.y * kf.y;
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            dot += __shfl_xor_sync(kFullMask, dot, s);
        }
        const float sc = dot * 0.125F;
        mx = fmaxf(mx, sc);
        if (lane == t) {
            sc_val = sc;
        }
    }
    const float e = (lane <= a.step_s) ? __expf(sc_val - mx) : 0.0F;
    float se = e;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        se += __shfl_xor_sync(kFullMask, se, s);
    }
    const float prob = (lane <= a.step_s) ? (e / fmaxf(se, 1.0e-30F)) : 0.0F;

    float o0 = 0.0F;
    float o1 = 0.0F;
    for (int t = 0; t <= a.step_s; ++t) {
        const float pt = __shfl_sync(kFullMask, prob, t);
        const float2 vf = (t == a.step_s)
            ? __bfloat1622float2(v_cur)
            : __bfloat1622float2(vc2[static_cast<Sz>(t) * w2 + h2 + lane]);
        o0 = fmaf(pt, vf.x, o0);
        o1 = fmaf(pt, vf.y, o1);
    }
    auto* op2 = reinterpret_cast<__nv_bfloat162*>(a.out) + static_cast<Sz>(kw) * w2;
    op2[h2 + lane] = __floats2bfloat162_rn(o0, o1);
}

__global__ void __launch_bounds__(128, 6) v72_bnet_combine_rmsnorm_fwd_kernel(
    BNetCombineRmsArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= a.rows) {
        return;
    }
    const int n8 = a.width >> 3;
    const Sz cb = a.broadcast_cond ? 0U : static_cast<Sz>(row);
    const auto* c8 = reinterpret_cast<const uint4*>(a.cond + cb * static_cast<Sz>(a.width));
    const auto* p8 = reinterpret_cast<const uint4*>(
        a.ctx_proj + static_cast<Sz>(row) * static_cast<Sz>(a.width)
    );
    const auto* b8 = reinterpret_cast<const uint4*>(a.blk_pos_s);
    const auto* g8 = reinterpret_cast<const uint4*>(a.gamma);
    auto* t8 =
        reinterpret_cast<uint4*>(a.tok_out + static_cast<Sz>(row) * static_cast<Sz>(a.width));
    auto* y8 =
        reinterpret_cast<uint4*>(a.norm_out + static_cast<Sz>(row) * static_cast<Sz>(a.width));

    float ss = 0.0F;
    auto combine_u4 = [&](int idx) -> uint4 {
        const uint4 uc = c8[idx];
        const uint4 up = p8[idx];
        const uint4 ub = b8[idx];
        auto add_pair = [&](U32 pc, U32 pp, U32 pb) -> U32 {
            const float2 fc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pc));
            const float2 fp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pp));
            const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pb));
            const float v0 = fc.x + fp.x + fb.x;
            const float v1 = fc.y + fp.y + fb.y;
            ss = fmaf(v0, v0, fmaf(v1, v1, ss));
            const __nv_bfloat162 o = __floats2bfloat162_rn(v0, v1);
            return *reinterpret_cast<const U32*>(&o);
        };
        const uint4 out = make_uint4(
            add_pair(uc.x, up.x, ub.x),
            add_pair(uc.y, up.y, ub.y),
            add_pair(uc.z, up.z, ub.z),
            add_pair(uc.w, up.w, ub.w)
        );
        t8[idx] = out;
        return out;
    };

    uint4 r0 = make_uint4(0U, 0U, 0U, 0U);
    uint4 r1 = make_uint4(0U, 0U, 0U, 0U);
    if (n8 <= 64) {
        if (lane < n8) {
            r0 = combine_u4(lane);
        }
        if (lane + 32 < n8) {
            r1 = combine_u4(lane + 32);
        }
    } else {
        for (int i = lane; i < n8; i += 32) {
            (void)combine_u4(i);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(kFullMask, ss, off);
    }
    const float rstd = rsqrtf(ss / static_cast<float>(a.width) + a.eps);
    auto norm_u4 = [&](uint4 ut, int idx) {
        const uint4 ug = g8[idx];
        auto scale_pair = [&](U32 pt, U32 pg) -> U32 {
            const float2 ft = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pt));
            const float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg));
            const __nv_bfloat162 o = __floats2bfloat162_rn(ft.x * rstd * fg.x, ft.y * rstd * fg.y);
            return *reinterpret_cast<const U32*>(&o);
        };
        y8[idx] = make_uint4(
            scale_pair(ut.x, ug.x),
            scale_pair(ut.y, ug.y),
            scale_pair(ut.z, ug.z),
            scale_pair(ut.w, ug.w)
        );
    };
    if (n8 <= 64) {
        if (lane < n8) {
            norm_u4(r0, lane);
        }
        if (lane + 32 < n8) {
            norm_u4(r1, lane + 32);
        }
    } else {
        for (int i = lane; i < n8; i += 32) {
            norm_u4(t8[i], i);
        }
    }
}

__global__ void __launch_bounds__(128, 6) v72_bnet_add_rmsnorm_fwd_kernel(BNetAddRmsArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= a.rows) {
        return;
    }
    const int n8 = a.width >> 3;
    const Sz off = static_cast<Sz>(row) * static_cast<Sz>(a.width);
    auto* t8 = reinterpret_cast<uint4*>(a.tok_io + off);
    const auto* d8 = reinterpret_cast<const uint4*>(a.delta + off);
    const auto* g8 = reinterpret_cast<const uint4*>(a.gamma);
    auto* y8 = reinterpret_cast<uint4*>(a.norm_out + off);

    float ss = 0.0F;
    auto add_u4 = [&](int idx) -> uint4 {
        const uint4 ut = t8[idx];
        const uint4 ud = d8[idx];
        auto add_pair = [&](U32 pt, U32 pd) -> U32 {
            const float2 ft = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pt));
            const float2 fd = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pd));
            const float v0 = ft.x + fd.x;
            const float v1 = ft.y + fd.y;
            ss = fmaf(v0, v0, fmaf(v1, v1, ss));
            const __nv_bfloat162 o = __floats2bfloat162_rn(v0, v1);
            return *reinterpret_cast<const U32*>(&o);
        };
        const uint4 out = make_uint4(
            add_pair(ut.x, ud.x),
            add_pair(ut.y, ud.y),
            add_pair(ut.z, ud.z),
            add_pair(ut.w, ud.w)
        );
        t8[idx] = out;
        return out;
    };

    uint4 r0 = make_uint4(0U, 0U, 0U, 0U);
    uint4 r1 = make_uint4(0U, 0U, 0U, 0U);
    if (n8 <= 64) {
        if (lane < n8) {
            r0 = add_u4(lane);
        }
        if (lane + 32 < n8) {
            r1 = add_u4(lane + 32);
        }
    } else {
        for (int i = lane; i < n8; i += 32) {
            (void)add_u4(i);
        }
    }
#pragma unroll
    for (int off_s = 16; off_s > 0; off_s >>= 1) {
        ss += __shfl_xor_sync(kFullMask, ss, off_s);
    }
    const float rstd = rsqrtf(ss / static_cast<float>(a.width) + a.eps);
    auto norm_u4 = [&](uint4 ut, int idx) {
        const uint4 ug = g8[idx];
        auto scale_pair = [&](U32 pt, U32 pg) -> U32 {
            const float2 ft = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pt));
            const float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg));
            const __nv_bfloat162 o = __floats2bfloat162_rn(ft.x * rstd * fg.x, ft.y * rstd * fg.y);
            return *reinterpret_cast<const U32*>(&o);
        };
        y8[idx] = make_uint4(
            scale_pair(ut.x, ug.x),
            scale_pair(ut.y, ug.y),
            scale_pair(ut.z, ug.z),
            scale_pair(ut.w, ug.w)
        );
    };
    if (n8 <= 64) {
        if (lane < n8) {
            norm_u4(r0, lane);
        }
        if (lane + 32 < n8) {
            norm_u4(r1, lane + 32);
        }
    } else {
        for (int i = lane; i < n8; i += 32) {
            norm_u4(t8[i], i);
        }
    }
}

__global__ void __launch_bounds__(
    32,
    1
) v72_bnet_set_sample_params_kernel(U64* d_seed, float* d_inv_temp, U64 seed, float inv_temp) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *d_seed = seed;
        *d_inv_temp = inv_temp;
    }
}

__global__ void __launch_bounds__(256, 4) v72_bnet_loss_bwd_kernel(BNetLossArgs a) {
    const int bs = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (bs >= a.batch * kBNetBlocks) {
        return;
    }
    const int b = bs / kBNetBlocks;
    const int s = bs - b * kBNetBlocks;
    const int f0 = bnet_block_start(s);
    const int fl = bnet_block_len(s);
    const float* lg = a.block_logits + static_cast<Sz>(bs) * 16U;
    float* dl = a.d_block_logits + static_cast<Sz>(bs) * 16U;
    const float* tgt = a.tgt_4x37 + static_cast<Sz>(b) * 148U;
    const float* rs =
        (a.row_sums_4 != nullptr) ? (a.row_sums_4 + static_cast<Sz>(b) * 4U) : nullptr;
    const float n_unseen = (rs != nullptr) ? fmaxf(rs[0] + rs[1] + rs[2] + rs[3], 1.0F) : 90.0F;
    const float inv_norm = 1.0F / (static_cast<float>(a.batch) * n_unseen);

    // Reconstruct exact remaining zone capacities entering block `s`.
    float rem0 = 1.0F;
    float rem1 = 1.0F;
    float rem2 = 1.0F;
    float rem3 = 1.0F;
    if (rs != nullptr) {
        float u0 = 0.0F;
        float u1 = 0.0F;
        float u2 = 0.0F;
        float u3 = 0.0F;
        for (int f = 0; f < f0; ++f) {
            u0 += tgt[0 * 37 + f];
            u1 += tgt[1 * 37 + f];
            u2 += tgt[2 * 37 + f];
            u3 += tgt[3 * 37 + f];
        }
        rem0 = fmaxf(0.0F, rs[0] - u0);
        rem1 = fmaxf(0.0F, rs[1] - u1);
        rem2 = fmaxf(0.0F, rs[2] - u2);
        rem3 = fmaxf(0.0F, rs[3] - u3);
    }

    float nll = 0.0F;
    float tiles = 0.0F;
    for (int i = 0; i < 4; ++i) {
        if (i >= fl) {
            for (int z = 0; z < 4; ++z) {
                dl[i * 4 + z] = 0.0F;
            }
            continue;
        }
        const int f = f0 + i;
        const float t0 = tgt[0 * 37 + f];
        const float t1 = tgt[1 * 37 + f];
        const float t2 = tgt[2 * 37 + f];
        const float t3 = tgt[3 * 37 + f];
        const float col_sum = t0 + t1 + t2 + t3;
        if (col_sum <= 0.0F) {
            dl[i * 4 + 0] = dl[i * 4 + 1] = dl[i * 4 + 2] = dl[i * 4 + 3] = 0.0F;
            continue;
        }
        const bool a0 = (rs == nullptr) || (rem0 > 0.5F);
        const bool a1 = (rs == nullptr) || (rem1 > 0.5F);
        const bool a2 = (rs == nullptr) || (rem2 > 0.5F);
        const bool a3 = (rs == nullptr) || (rem3 > 0.5F);
        const float* sfr =
            (a.sf_res_4x37 != nullptr) ? (a.sf_res_4x37 + static_cast<Sz>(b) * 148U) : nullptr;
        const float l0 = lg[i * 4 + 0] + a.bias_out[i * 4 + 0] +
            (sfr != nullptr ? sfr[0 * 37 + f] : 0.0F) + (rs != nullptr && a0 ? logf(rem0) : 0.0F);
        const float l1 = lg[i * 4 + 1] + a.bias_out[i * 4 + 1] +
            (sfr != nullptr ? sfr[1 * 37 + f] : 0.0F) + (rs != nullptr && a1 ? logf(rem1) : 0.0F);
        const float l2 = lg[i * 4 + 2] + a.bias_out[i * 4 + 2] +
            (sfr != nullptr ? sfr[2 * 37 + f] : 0.0F) + (rs != nullptr && a2 ? logf(rem2) : 0.0F);
        const float l3 = lg[i * 4 + 3] + a.bias_out[i * 4 + 3] +
            (sfr != nullptr ? sfr[3 * 37 + f] : 0.0F) + (rs != nullptr && a3 ? logf(rem3) : 0.0F);
        float mx = -1.0e30F;
        if (a0)
            mx = fmaxf(mx, l0);
        if (a1)
            mx = fmaxf(mx, l1);
        if (a2)
            mx = fmaxf(mx, l2);
        if (a3)
            mx = fmaxf(mx, l3);
        const float e0 = a0 ? expf(l0 - mx) : 0.0F;
        const float e1 = a1 ? expf(l1 - mx) : 0.0F;
        const float e2 = a2 ? expf(l2 - mx) : 0.0F;
        const float e3 = a3 ? expf(l3 - mx) : 0.0F;
        const float sm = fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
        const float inv_sm = 1.0F / sm;
        const float lz = mx + logf(sm);
        if (t0 > 0.0F && a0)
            nll += -t0 * (l0 - lz);
        if (t1 > 0.0F && a1)
            nll += -t1 * (l1 - lz);
        if (t2 > 0.0F && a2)
            nll += -t2 * (l2 - lz);
        if (t3 > 0.0F && a3)
            nll += -t3 * (l3 - lz);
        tiles += col_sum;
        const float g0 = a0 ? ((col_sum * e0 * inv_sm - t0) * inv_norm) : 0.0F;
        const float g1 = a1 ? ((col_sum * e1 * inv_sm - t1) * inv_norm) : 0.0F;
        const float g2 = a2 ? ((col_sum * e2 * inv_sm - t2) * inv_norm) : 0.0F;
        const float g3 = a3 ? ((col_sum * e3 * inv_sm - t3) * inv_norm) : 0.0F;
        dl[i * 4 + 0] = g0;
        dl[i * 4 + 1] = g1;
        dl[i * 4 + 2] = g2;
        dl[i * 4 + 3] = g3;
        atomicAdd(a.d_bias_out_io + i * 4 + 0, g0);
        atomicAdd(a.d_bias_out_io + i * 4 + 1, g1);
        atomicAdd(a.d_bias_out_io + i * 4 + 2, g2);
        atomicAdd(a.d_bias_out_io + i * 4 + 3, g3);
        if (rs != nullptr) {
            rem0 = fmaxf(0.0F, rem0 - t0);
            rem1 = fmaxf(0.0F, rem1 - t1);
            rem2 = fmaxf(0.0F, rem2 - t2);
            rem3 = fmaxf(0.0F, rem3 - t3);
        }
    }
    if (a.loss_out2 != nullptr && tiles > 0.0F) {
        atomicAdd(&a.loss_out2[0], nll);
        atomicAdd(&a.loss_out2[1], tiles);
    }
}

}  // namespace hydra3::v72
