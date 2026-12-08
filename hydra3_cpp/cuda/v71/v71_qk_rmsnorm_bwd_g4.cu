#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

#define DEV_INL __device__ __forceinline__

constexpr int kHd64 = 64, kHd64Vec = kHd64 / 4, kFastThreads = 256;
constexpr int kFastRowsPerCta = kFastThreads / kHd64Vec;
constexpr int kW512Heads = 8, kW512 = kW512Heads * kHd64, kW512RowsPerCta = kFastThreads / 64;
constexpr int kMaxQkHeadDimSmem = 256;
constexpr float kInvHd64 = 1.0F / static_cast<float>(kHd64);

struct QkLayout {
    int head_base, stride, width, heads, head;
    bool has_q, has_k, do_dqg, do_dkg, copy_gv, do_gv, emit_qk;
};

__host__ __device__ __forceinline__ constexpr bool has_view(const void* a, const void* b) noexcept {
    return (a != nullptr) || (b != nullptr);
}

DEV_INL Sz to_sz(int n) {
    return static_cast<Sz>(n);
}

DEV_INL QkLayout
make_qk_layout(const QkRmsNormConfig& c, const QkRmsNormBf16G4BwdViews& v, int head, int hd) {
    const int w = c.heads * hd, st = (c.qgkv_stride > 0) ? c.qgkv_stride : (4 * w), hb = head * hd;
    const bool has_q = has_view(v.dq_norm, v.dq_norm_bf16),
               has_k = has_view(v.dk_norm, v.dk_norm_bf16);
    const bool copy_gv = (v.dqgkv_f32_out != nullptr) && (v.dqgkv_f32_out != v.dqgkv_gv_in);
    const bool dqg = (v.dq_gamma != nullptr) && has_q, dkg = (v.dk_gamma != nullptr) && has_k;
    const bool gv = (v.dqgkv_gv_in != nullptr) && ((v.dqgkv_bf16_out != nullptr) || copy_gv);
    const bool eqk = (v.dqgkv_f32_out != nullptr) || (v.dqgkv_bf16_out != nullptr);
    return {hb, st, w, c.heads, head, has_q, has_k, dqg, dkg, copy_gv, gv, eqk};
}

template <int kStart>
DEV_INL float shfl_sum(float val, unsigned int mask) {
#pragma unroll
    for (int d = kStart; d > 0; d >>= 1) {
        val += __shfl_xor_sync(mask, val, d);
    }
    return val;
}

DEV_INL float f4_gx_dot(float4 d, float4 g, float4 x) {
    return fmaf(d.x * g.x, x.x, fmaf(d.y * g.y, x.y, fmaf(d.z * g.z, x.z, (d.w * g.w) * x.w)));
}

DEV_INL void f4_acc_dg(float4& dg, float4 d, float4 x, float rs) {
    dg.x = fmaf(d.x * x.x, rs, dg.x);
    dg.y = fmaf(d.y * x.y, rs, dg.y);
    dg.z = fmaf(d.z * x.z, rs, dg.z);
    dg.w = fmaf(d.w * x.w, rs, dg.w);
}

DEV_INL float2 bf2_to_f2(unsigned int u) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

DEV_INL unsigned int f2_to_bf2(float a, float b) {
    const __nv_bfloat162 p = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const unsigned int*>(&p);
}

DEV_INL float bf8_sq(uint4 u) {
    const float2 a = bf2_to_f2(u.x), b = bf2_to_f2(u.y), c = bf2_to_f2(u.z), d = bf2_to_f2(u.w);
    return fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, b.y * b.y))) +
        fmaf(c.x, c.x, fmaf(c.y, c.y, fmaf(d.x, d.x, d.y * d.y)));
}

DEV_INL void store_rstd(const QkRmsNormBf16G4FwdViews& v, Sz rh, float qr, float kr) {
    if (v.q_rstd != nullptr) {
        v.q_rstd[rh] = qr;
    }
    if (v.k_rstd != nullptr) {
        v.k_rstd[rh] = kr;
    }
}

DEV_INL float4 load_bf16x4_u2(const Bf16* src, int lane16) {
    const uint2 raw = reinterpret_cast<const uint2*>(src)[lane16];
    const float2 lo = bf2_to_f2(raw.x), hi = bf2_to_f2(raw.y);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

DEV_INL float4 load_f4_any(const float* fp, const Bf16* bp, Sz off, int lane16) {
    return (bp != nullptr) ? load_bf16x4_u2(bp + off, lane16)
                           : reinterpret_cast<const float4*>(fp + off)[lane16];
}

DEV_INL void store_bf16x4_u2(Bf16* dst, int lane16, float4 val) {
    reinterpret_cast<uint2*>(dst)[lane16] =
        make_uint2(f2_to_bf2(val.x, val.y), f2_to_bf2(val.z, val.w));
}

DEV_INL void qk_w512_dot_dg4(
    uint2 wx,
    uint2 wd,
    float4 g,
    float rs,
    bool do_dg,
    float& dot_gx,
    float4& dg
) {
    const float2 x0 = bf2_to_f2(wx.x), d0 = bf2_to_f2(wd.x);
    const float2 x1 = bf2_to_f2(wx.y), d1 = bf2_to_f2(wd.y);
    dot_gx = fmaf(d0.x * g.x, x0.x, fmaf(d0.y * g.y, x0.y, dot_gx));
    dot_gx = fmaf(d1.x * g.z, x1.x, fmaf(d1.y * g.w, x1.y, dot_gx));
    if (do_dg) {
        f4_acc_dg(dg, make_float4(d0.x, d0.y, d1.x, d1.y), make_float4(x0.x, x0.y, x1.x, x1.y), rs);
    }
}

DEV_INL uint2 qk_w512_dx4(uint2 wx, uint2 wd, float4 g, float rs, float c) {
    const float2 x0 = bf2_to_f2(wx.x), d0 = bf2_to_f2(wd.x);
    const float2 x1 = bf2_to_f2(wx.y), d1 = bf2_to_f2(wd.y);
    return make_uint2(
        f2_to_bf2(rs * (d0.x * g.x - x0.x * c), rs * (d0.y * g.y - x0.y * c)),
        f2_to_bf2(rs * (d1.x * g.z - x1.x * c), rs * (d1.y * g.w - x1.y * c))
    );
}

DEV_INL void store_pair_s(float* f32, Bf16* bf, Sz i, float val) {
    if (f32 != nullptr) {
        f32[i] = val;
    }
    if (bf != nullptr) {
        bf[i] = __float2bfloat16_rn(val);
    }
}

template <int kStep>
DEV_INL void flush_qk_smem(
    const QkRmsNormBf16G4BwdViews& v,
    const float* sq,
    const float* sk,
    int tid,
    int lim,
    const QkLayout& ly
) {
    if (!ly.do_dqg && !ly.do_dkg) {
        return;
    }
    __syncthreads();
    for (int d = tid; d < lim; d += kStep) {
        const int col = ly.head_base + d;
        if (ly.do_dqg && sq[d] != 0.0F) {
            atomicAdd(v.dq_gamma + col, sq[d]);
        }
        if (ly.do_dkg && sk[d] != 0.0F) {
            atomicAdd(v.dk_gamma + col, sk[d]);
        }
    }
}

DEV_INL float warp_rstd(const float* xf, const Bf16* xb, int n, int ln, float inv, float e) {
    float sq = 0.0F;
    for (int d = ln; d < n; d += 32) {
        const float xv = (xb != nullptr) ? __bfloat162float(xb[d]) : xf[d];
        sq = fmaf(xv, xv, sq);
    }
    return rsqrtf(warp_sum_f32(sq) * inv + e);
}

__global__ __launch_bounds__(kFastThreads, 4) void v71_qk_rmsnorm_fwd_bf16_g4_hd64_kernel(
    QkRmsNormConfig cfg,
    QkRmsNormBf16G4FwdViews v
) {
    __shared__ alignas(16) float s_qg[kHd64], s_kg[kHd64];
    const int tid = static_cast<int>(threadIdx.x), head = static_cast<int>(blockIdx.y);
    const int width = cfg.heads * kHd64, head_base = head * kHd64;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * width);
    if (tid < kHd64) {
        s_qg[tid] = (v.q_gamma != nullptr) ? v.q_gamma[head_base + tid] : 1.0F;
        s_kg[tid] = (v.k_gamma != nullptr) ? v.k_gamma[head_base + tid] : 1.0F;
    }
    __syncthreads();

    const int sub = tid >> 4, lane16 = tid & 15;
    const int row = static_cast<int>(blockIdx.x) * kFastRowsPerCta + sub;
    if (row >= cfg.rows) {
        return;
    }
    const unsigned int hmask = ((tid & 16) == 0) ? 0x0000FFFFU : 0xFFFF0000U;
    const Sz r = to_sz(row), w = to_sz(width), hb = to_sz(head_base);
    const Sz qr = r * to_sz(stride), out_off = r * w + hb;
    const Sz rh = r * to_sz(cfg.heads) + to_sz(head);

    const float4 q = load_bf16x4_u2(v.qgkv_bf16 + qr + hb, lane16);
    const float4 k = load_bf16x4_u2(v.qgkv_bf16 + qr + 2U * w + hb, lane16);
    const float q_rs = rsqrtf(shfl_sum<8>(dot4_f32(q, q), hmask) * kInvHd64 + cfg.eps);
    const float k_rs = rsqrtf(shfl_sum<8>(dot4_f32(k, k), hmask) * kInvHd64 + cfg.eps);
    if (lane16 == 0) {
        store_rstd(v, rh, q_rs, k_rs);
    }
    const float4 qg = reinterpret_cast<const float4*>(s_qg)[lane16];
    const float4 kg = reinterpret_cast<const float4*>(s_kg)[lane16];
    const float4 qn{q.x * q_rs * qg.x, q.y * q_rs * qg.y, q.z * q_rs * qg.z, q.w * q_rs * qg.w};
    const float4 kn{k.x * k_rs * kg.x, k.y * k_rs * kg.y, k.z * k_rs * kg.z, k.w * k_rs * kg.w};
    store_bf16x4_u2(v.q_norm_bf16 + out_off, lane16, qn);
    store_bf16x4_u2(v.k_norm_bf16 + out_off, lane16, kn);
}

__global__ __launch_bounds__(128, 4) void v71_qk_rmsnorm_fwd_bf16_g4_generic_kernel(
    QkRmsNormConfig cfg,
    QkRmsNormBf16G4FwdViews v
) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= cfg.rows) {
        return;
    }
    const int head = static_cast<int>(blockIdx.y), width = cfg.heads * cfg.head_dim;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * width);
    const int head_base = head * cfg.head_dim;
    const float inv_hd = 1.0F / static_cast<float>(cfg.head_dim);

    const Sz r = to_sz(row), w = to_sz(width), hb = to_sz(head_base);
    const Sz qr = r * to_sz(stride), out_off = r * w + hb;
    const Sz rh = r * to_sz(cfg.heads) + to_sz(head);
    const Bf16* q_in = v.qgkv_bf16 + qr + hb;
    const Bf16* k_in = v.qgkv_bf16 + qr + 2U * w + hb;
    const float q_rs = warp_rstd(nullptr, q_in, cfg.head_dim, lane, inv_hd, cfg.eps);
    const float k_rs = warp_rstd(nullptr, k_in, cfg.head_dim, lane, inv_hd, cfg.eps);
    if (lane == 0) {
        store_rstd(v, rh, q_rs, k_rs);
    }
    for (int d = lane; d < cfg.head_dim; d += 32) {
        const int col = head_base + d;
        const float qg = (v.q_gamma != nullptr) ? v.q_gamma[col] : 1.0F;
        const float kg = (v.k_gamma != nullptr) ? v.k_gamma[col] : 1.0F;
        const Sz du = to_sz(d);
        v.q_norm_bf16[out_off + du] = __float2bfloat16_rn(__bfloat162float(q_in[d]) * q_rs * qg);
        v.k_norm_bf16[out_off + du] = __float2bfloat16_rn(__bfloat162float(k_in[d]) * k_rs * kg);
    }
}

// Wave 6 fast path for production (H=8, HD=64, W=512) pure-BF16 QK-RMSNorm backward:
// 256 threads = 4 full 512-wide rows/CTA, 128-bit contiguous uint4 loads/stores, 8-lane sub-warp
// XOR reduction, register-accumulated dgamma, zero-atomic 10 KiB SMEM reduction -> 6 CTAs/SM.
__global__ __launch_bounds__(kFastThreads, 4) void v71_qk_rmsnorm_bwd_bf16_g4_w512_hd64_kernel(
    QkRmsNormConfig cfg,
    QkRmsNormBf16G4BwdViews v
) {
    __shared__ alignas(16) float s_g[kW512];
    __shared__ alignas(16) float s_red[kW512RowsPerCta][kW512];
    const int tid = static_cast<int>(threadIdx.x);
    const int row_slot = tid >> 6, col8 = tid & 63, head = col8 >> 3, g_base = col8 << 3;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * kW512);
    const int row0 = static_cast<int>(blockIdx.x) * kW512RowsPerCta + row_slot;
    const int row_stride = static_cast<int>(gridDim.x) * kW512RowsPerCta;

#pragma unroll 1
    for (int is_k = 0; is_k < 2; ++is_k) {
        const Bf16* dy_ptr = (is_k != 0) ? v.dk_norm_bf16 : v.dq_norm_bf16;
        if (dy_ptr == nullptr) {
            continue;
        }
        if (is_k != 0) {
            __syncthreads();
        }
        const float* g_ptr = (is_k != 0) ? v.k_gamma : v.q_gamma;
        const float* rstd_ptr = (is_k != 0) ? v.k_rstd : v.q_rstd;
        float* dg_ptr = (is_k != 0) ? v.dk_gamma : v.dq_gamma;
        const bool do_dg = (dg_ptr != nullptr);
        const Sz slice_off = (is_k != 0) ? to_sz(2 * kW512) : 0U;

        if (tid < kW512 / 4) {
            reinterpret_cast<float4*>(s_g)[tid] = (g_ptr != nullptr)
                ? reinterpret_cast<const float4*>(g_ptr)[tid]
                : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
        }
        __syncthreads();

        const float4* s_g4 = reinterpret_cast<const float4*>(s_g + g_base);
        float4 dg_lo = f4_zero(), dg_hi = f4_zero();
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const Sz r = to_sz(row), x_off = r * to_sz(stride) + slice_off, noff = r * to_sz(kW512);
            const uint4 rx = reinterpret_cast<const uint4*>(v.qgkv_bf16 + x_off)[col8];
            const uint4 rd = reinterpret_cast<const uint4*>(dy_ptr + noff)[col8];
            const float rs = (rstd_ptr != nullptr)
                ? rstd_ptr[r * to_sz(kW512Heads) + to_sz(head)]
                : rsqrtf(shfl_sum<4>(bf8_sq(rx), 0xFFFFFFFFU) * kInvHd64 + cfg.eps);
            float dot_gx = 0.0F;
            qk_w512_dot_dg4({rx.x, rx.y}, {rd.x, rd.y}, s_g4[0], rs, do_dg, dot_gx, dg_lo);
            qk_w512_dot_dg4({rx.z, rx.w}, {rd.z, rd.w}, s_g4[1], rs, do_dg, dot_gx, dg_hi);
            const float c = (shfl_sum<4>(dot_gx, 0xFFFFFFFFU) * kInvHd64) * rs * rs;
            const uint2 o_lo = qk_w512_dx4({rx.x, rx.y}, {rd.x, rd.y}, s_g4[0], rs, c);
            const uint2 o_hi = qk_w512_dx4({rx.z, rx.w}, {rd.z, rd.w}, s_g4[1], rs, c);
            reinterpret_cast<uint4*>(v.dqgkv_bf16_out + x_off)[col8] =
                make_uint4(o_lo.x, o_lo.y, o_hi.x, o_hi.y);
        }
        if (do_dg) {
            auto* s_row = reinterpret_cast<float4*>(s_red[row_slot] + g_base);
            s_row[0] = dg_lo;
            s_row[1] = dg_hi;
            __syncthreads();
            for (int c = tid; c < kW512; c += kFastThreads) {
                const float sum = s_red[0][c] + s_red[1][c] + s_red[2][c] + s_red[3][c];
                if (sum != 0.0F) {
                    atomicAdd(dg_ptr + c, sum);
                }
            }
        }
    }
}

// Fast path for head_dim == 64: 16 threads per (row, head) with float4 loads, uint2 BF16 stores,
// register-accumulated dgamma flushed once per CTA through SMEM, and fused G/V BF16 copy.
__global__ __launch_bounds__(kFastThreads, 2) void v71_qk_rmsnorm_bwd_bf16_g4_hd64_kernel(
    QkRmsNormConfig cfg,
    QkRmsNormBf16G4BwdViews v
) {
    __shared__ float s_dqg[kHd64], s_dkg[kHd64];
    __shared__ alignas(16) float s_qg[kHd64], s_kg[kHd64];
    const int tid = static_cast<int>(threadIdx.x), sub = tid >> 4, lane16 = tid & 15;
    const unsigned int hmask = ((tid & 16) == 0) ? 0x0000FFFFU : 0xFFFF0000U;
    const QkLayout ly = make_qk_layout(cfg, v, static_cast<int>(blockIdx.y), kHd64);
    if (tid < kHd64) {
        s_dqg[tid] = 0.0F;
        s_dkg[tid] = 0.0F;
        s_qg[tid] = (ly.has_q && v.q_gamma != nullptr) ? v.q_gamma[ly.head_base + tid] : 1.0F;
        s_kg[tid] = (ly.has_k && v.k_gamma != nullptr) ? v.k_gamma[ly.head_base + tid] : 1.0F;
    }
    __syncthreads();

    const int row0 = static_cast<int>(blockIdx.x) * kFastRowsPerCta + sub;
    const int row_stride = static_cast<int>(gridDim.x) * kFastRowsPerCta;
    float4 dqg_acc = f4_zero(), dkg_acc = f4_zero();

    auto emit_f4 = [&](Sz off, bool write_f32, float4 val) {
        if (write_f32) {
            reinterpret_cast<float4*>(v.dqgkv_f32_out + off)[lane16] = val;
        }
        if (v.dqgkv_bf16_out != nullptr) {
            store_bf16x4_u2(v.dqgkv_bf16_out + off, lane16, val);
        }
    };

    auto run_qk = [&](bool is_k, Sz off, Sz noff, Sz rh) {
        const float* dy_f32 = is_k ? v.dk_norm : v.dq_norm;
        const Bf16* dy_bf16 = is_k ? v.dk_norm_bf16 : v.dq_norm_bf16;
        const float* rstd = is_k ? v.k_rstd : v.q_rstd;
        const float4 g = reinterpret_cast<const float4*>(is_k ? s_kg : s_qg)[lane16];
        float4& dg = is_k ? dkg_acc : dqg_acc;
        const float4 x = load_f4_any(v.qgkv, v.qgkv_bf16, off, lane16);
        const float4 d = load_f4_any(dy_f32, dy_bf16, noff, lane16);
        const float rs = (rstd != nullptr)
            ? rstd[rh]
            : rsqrtf(shfl_sum<8>(dot4_f32(x, x), hmask) * kInvHd64 + cfg.eps);
        if (is_k ? ly.do_dkg : ly.do_dqg) {
            f4_acc_dg(dg, d, x, rs);
        }
        if (!ly.emit_qk) {
            return;
        }
        const float c = (shfl_sum<8>(f4_gx_dot(d, g, x), hmask) * kInvHd64) * rs * rs;
        const float4 dx{
            rs * (d.x * g.x - x.x * c),
            rs * (d.y * g.y - x.y * c),
            rs * (d.z * g.z - x.z * c),
            rs * (d.w * g.w - x.w * c)
        };
        emit_f4(off, v.dqgkv_f32_out != nullptr, dx);
    };

    for (int row = row0; row < cfg.rows; row += row_stride) {
        const Sz r = to_sz(row), w = to_sz(ly.width), hb = to_sz(ly.head_base);
        const Sz qr = r * to_sz(ly.stride), noff = r * w + hb;
        const Sz rh = r * to_sz(ly.heads) + to_sz(ly.head);
        if (ly.has_q) {
            run_qk(false, qr + hb, noff, rh);
        }
        if (ly.has_k) {
            run_qk(true, qr + 2U * w + hb, noff, rh);
        }
        if (ly.do_gv) {
            const Sz go = qr + w + hb, vo = qr + 3U * w + hb;
            emit_f4(go, ly.copy_gv, reinterpret_cast<const float4*>(v.dqgkv_gv_in + go)[lane16]);
            emit_f4(vo, ly.copy_gv, reinterpret_cast<const float4*>(v.dqgkv_gv_in + vo)[lane16]);
        }
    }

    if (ly.do_dqg && row0 < cfg.rows) {
        flush_f4_smem(s_dqg, lane16, kHd64Vec, dqg_acc);
    }
    if (ly.do_dkg && row0 < cfg.rows) {
        flush_f4_smem(s_dkg, lane16, kHd64Vec, dkg_acc);
    }
    flush_qk_smem<kFastThreads>(v, s_dqg, s_dkg, tid, kHd64, ly);
}

__global__ __launch_bounds__(128, 4) void v71_qk_rmsnorm_bwd_bf16_g4_generic_kernel(
    QkRmsNormConfig cfg,
    QkRmsNormBf16G4BwdViews v
) {
    __shared__ float s_dqg[kMaxQkHeadDimSmem], s_dkg[kMaxQkHeadDimSmem];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const QkLayout ly = make_qk_layout(cfg, v, static_cast<int>(blockIdx.y), cfg.head_dim);
    const int smem_hd = (cfg.head_dim < kMaxQkHeadDimSmem) ? cfg.head_dim : kMaxQkHeadDimSmem;
    if (ly.do_dqg || ly.do_dkg) {
        for (int d = tid; d < smem_hd; d += 128) {
            s_dqg[d] = 0.0F;
            s_dkg[d] = 0.0F;
        }
        __syncthreads();
    }

    const float inv_hd = 1.0F / static_cast<float>(cfg.head_dim);
    const int row_stride = static_cast<int>(gridDim.x) * 4;
    const bool use_bf16_x = (v.qgkv_bf16 != nullptr);

    auto run_qk = [&](bool is_k, Sz off, Sz noff, Sz rh) {
        const float* x_f32 = use_bf16_x ? nullptr : (v.qgkv + off);
        const Bf16* x_bf16 = use_bf16_x ? (v.qgkv_bf16 + off) : nullptr;
        const Bf16* dy_b = is_k ? v.dk_norm_bf16 : v.dq_norm_bf16;
        const float* dy_f = (dy_b != nullptr) ? nullptr : ((is_k ? v.dk_norm : v.dq_norm) + noff);
        dy_b = (dy_b != nullptr) ? (dy_b + noff) : nullptr;
        const float* rstd = is_k ? v.k_rstd : v.q_rstd;
        const float* g_raw = is_k ? v.k_gamma : v.q_gamma;
        const float* g_ptr = (g_raw != nullptr) ? (g_raw + ly.head_base) : nullptr;
        float* dg_raw =
            is_k ? (ly.do_dkg ? v.dk_gamma : nullptr) : (ly.do_dqg ? v.dq_gamma : nullptr);
        float* dg_ptr = (dg_raw != nullptr) ? (dg_raw + ly.head_base) : nullptr;
        float* s_dg = is_k ? s_dkg : s_dqg;
        const float rs = (rstd != nullptr)
            ? rstd[rh]
            : warp_rstd(x_f32, x_bf16, cfg.head_dim, lane, inv_hd, cfg.eps);
        float dot_gx = 0.0F;
        for (int d = lane; d < cfg.head_dim; d += 32) {
            const float xv = use_bf16_x ? __bfloat162float(x_bf16[d]) : x_f32[d];
            const float dyv = (dy_b != nullptr) ? __bfloat162float(dy_b[d]) : dy_f[d];
            const float gv = (g_ptr != nullptr) ? g_ptr[d] : 1.0F;
            dot_gx = fmaf(dyv * gv, xv, dot_gx);
            if (dg_ptr != nullptr) {
                atomicAdd((d < kMaxQkHeadDimSmem) ? &s_dg[d] : (dg_ptr + d), dyv * xv * rs);
            }
        }
        if (!ly.emit_qk) {
            return;
        }
        const float c = (warp_sum_f32(dot_gx) * inv_hd) * rs * rs;
        float* f32_dst = (v.dqgkv_f32_out != nullptr) ? (v.dqgkv_f32_out + off) : nullptr;
        Bf16* bf_dst = (v.dqgkv_bf16_out != nullptr) ? (v.dqgkv_bf16_out + off) : nullptr;
        for (int d = lane; d < cfg.head_dim; d += 32) {
            const float gv = (g_ptr != nullptr) ? g_ptr[d] : 1.0F;
            const float xv = use_bf16_x ? __bfloat162float(x_bf16[d]) : x_f32[d];
            const float dyv = (dy_b != nullptr) ? __bfloat162float(dy_b[d]) : dy_f[d];
            store_pair_s(f32_dst, bf_dst, static_cast<Sz>(d), rs * (dyv * gv - xv * c));
        }
    };

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < cfg.rows; row += row_stride) {
        const Sz r = to_sz(row), w = to_sz(ly.width), hb = to_sz(ly.head_base);
        const Sz qr = r * to_sz(ly.stride), noff = r * w + hb;
        const Sz rh = r * to_sz(ly.heads) + to_sz(ly.head);
        if (ly.has_q) {
            run_qk(false, qr + hb, noff, rh);
        }
        if (ly.has_k) {
            run_qk(true, qr + 2U * w + hb, noff, rh);
        }
        if (ly.do_gv) {
            const Sz go = qr + w + hb, vo = qr + 3U * w + hb;
            float* f32_base = ly.copy_gv ? v.dqgkv_f32_out : nullptr;
            for (int d = lane; d < cfg.head_dim; d += 32) {
                const Sz du = static_cast<Sz>(d);
                store_pair_s(f32_base, v.dqgkv_bf16_out, go + du, v.dqgkv_gv_in[go + du]);
                store_pair_s(f32_base, v.dqgkv_bf16_out, vo + du, v.dqgkv_gv_in[vo + du]);
            }
        }
    }
    flush_qk_smem<128>(v, s_dqg, s_dkg, tid, smem_hd, ly);
}

#undef DEV_INL

[[nodiscard]] bool ptr_aligned(const void* p, std::uintptr_t mask) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & mask) == 0U);
}

[[nodiscard]] bool view_aligned(const Bf16* b, const float* f) noexcept {
    return (b != nullptr) ? ptr_aligned(b, 7U) : ptr_aligned(f, 15U);
}

}  // namespace

void launch_v71_qk_rmsnorm_fwd_bf16_g4(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4FwdViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0) {
        return;
    }
    const int w = cfg.heads * cfg.head_dim;
    if (cfg.heads <= 0 || cfg.head_dim <= 0 || (cfg.qgkv_stride != 0 && cfg.qgkv_stride < 4 * w) ||
        v.qgkv_bf16 == nullptr || v.q_norm_bf16 == nullptr || v.k_norm_bf16 == nullptr) {
        throw std::invalid_argument("v71_qk_rmsnorm_fwd_bf16_g4");
    }
    if (query_cur_is_hopper() && try_launch_v71_qk_rmsnorm_fwd_bf16_h100(cfg, v, s)) {
        return;
    }
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * w);
    const bool fast_hd64 = (cfg.head_dim == kHd64) && ((stride & 3) == 0) &&
        ptr_aligned(v.qgkv_bf16, 7U) && ptr_aligned(v.q_norm_bf16, 7U) &&
        ptr_aligned(v.k_norm_bf16, 7U);
    if (fast_hd64) {
        const int rb = (cfg.rows + kFastRowsPerCta - 1) / kFastRowsPerCta;
        const dim3 grid(static_cast<unsigned int>(rb), static_cast<unsigned int>(cfg.heads));
        v71_qk_rmsnorm_fwd_bf16_g4_hd64_kernel<<<grid, kFastThreads, 0U, s>>>(cfg, v);
        return;
    }
    const int rb = (cfg.rows + 3) / 4;
    const dim3 grid(static_cast<unsigned int>(rb), static_cast<unsigned int>(cfg.heads));
    v71_qk_rmsnorm_fwd_bf16_g4_generic_kernel<<<grid, 128U, 0U, s>>>(cfg, v);
}

void launch_v71_qk_rmsnorm_bwd_bf16_g4(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4BwdViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0) {
        return;
    }
    const int w = cfg.heads * cfg.head_dim;
    if (cfg.heads <= 0 || cfg.head_dim <= 0 || (cfg.qgkv_stride != 0 && cfg.qgkv_stride < 4 * w) ||
        !has_view(v.qgkv, v.qgkv_bf16)) {
        throw std::invalid_argument("v71_qk_rmsnorm_bwd_bf16_g4");
    }
    if (query_cur_is_hopper() && try_launch_v71_qk_rmsnorm_bwd_bf16_h100(cfg, v, s)) {
        return;
    }
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * w), sm = query_cur_sm_count();
    const bool has_q = has_view(v.dq_norm, v.dq_norm_bf16),
               has_k = has_view(v.dk_norm, v.dk_norm_bf16);
    const bool has_dgamma = (v.dq_gamma != nullptr && has_q) || (v.dk_gamma != nullptr && has_k);

    const bool fast_w512_hd64 = (cfg.heads == kW512Heads) && (cfg.head_dim == kHd64) &&
        ((stride & 7) == 0) && (v.qgkv_bf16 != nullptr) &&
        (v.dq_norm_bf16 != nullptr || v.dq_norm == nullptr) &&
        (v.dk_norm_bf16 != nullptr || v.dk_norm == nullptr) && (v.dqgkv_bf16_out != nullptr) &&
        (v.dqgkv_f32_out == nullptr) && (v.dqgkv_gv_in == nullptr) &&
        ptr_aligned(v.qgkv_bf16, 15U) && ptr_aligned(v.dq_norm_bf16, 15U) &&
        ptr_aligned(v.dk_norm_bf16, 15U) && ptr_aligned(v.dqgkv_bf16_out, 15U) &&
        ptr_aligned(v.q_gamma, 15U) && ptr_aligned(v.k_gamma, 15U);
    if (fast_w512_hd64) {
        const int rb = (cfg.rows + kW512RowsPerCta - 1) / kW512RowsPerCta;
        const auto gx = static_cast<unsigned int>(std::min(rb, std::max(256, sm * 5)));
        v71_qk_rmsnorm_bwd_bf16_g4_w512_hd64_kernel<<<gx, kFastThreads, 0U, s>>>(cfg, v);
        return;
    }

    const bool fast_hd64 = (cfg.head_dim == kHd64) && ((stride & 3) == 0) &&
        view_aligned(v.qgkv_bf16, v.qgkv) && view_aligned(v.dq_norm_bf16, v.dq_norm) &&
        view_aligned(v.dk_norm_bf16, v.dk_norm) && ptr_aligned(v.q_gamma, 15U) &&
        ptr_aligned(v.k_gamma, 15U) && ptr_aligned(v.dqgkv_gv_in, 15U) &&
        ptr_aligned(v.dqgkv_f32_out, 15U) && ptr_aligned(v.dqgkv_bf16_out, 7U);
    if (fast_hd64) {
        const int rb = (cfg.rows + kFastRowsPerCta - 1) / kFastRowsPerCta;
        const int cap_x = std::max(1, (sm * 3) / cfg.heads);
        const int gx = has_dgamma ? std::min(rb, cap_x) : rb;
        const dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(cfg.heads));
        v71_qk_rmsnorm_bwd_bf16_g4_hd64_kernel<<<grid, kFastThreads, 0U, s>>>(cfg, v);
        return;
    }

    const int rb = (cfg.rows + 3) / 4;
    const int gx = has_dgamma ? std::min(rb, std::max(128, sm * 2)) : rb;
    const dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(cfg.heads));
    v71_qk_rmsnorm_bwd_bf16_g4_generic_kernel<<<grid, 128U, 0U, s>>>(cfg, v);
}

}  // namespace hydra3::v71::kernels
