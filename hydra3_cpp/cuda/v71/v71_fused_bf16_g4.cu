#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using RmsCfg = RmsNormConfig;
using RmsFwdV = RmsNormBf16G4FwdViews;
using RmsBwdV = RmsNormBf16G4BwdViews;
using GeluCfg = GeluErffConfig;
using GeluV = GeluBf16G4Views;

constexpr int kFastRmsW = 512, kMaxSmemW = 1024, kRmsT = 256, kRmsW = kRmsT / 32;
constexpr float kInvSqrt2 = 0.70710678118654752440F, kInvSqrt2Pi = 0.39894228040143267794F;

__host__ __device__ __forceinline__ bool is_al(const void* p, std::uintptr_t mask) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & mask) == 0U);
}

__host__ __device__ __forceinline__ bool al_p(const float* f, const Bf16* b) noexcept {
    return (b != nullptr) ? is_al(b, 7U) : is_al(f, 15U);
}

__device__ __forceinline__ float ld_sc(const float* fp, const Bf16* bp, Sz i) {
    return (bp != nullptr) ? __bfloat162float(bp[i]) : fp[i];
}

__device__ __forceinline__ float2 u2f2(unsigned a) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
}

__device__ __forceinline__ unsigned f2u(float a, float b) {
    const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const unsigned*>(&v);
}

__device__ __forceinline__ float4 u2f4(uint2 r) {
    const float2 lo = u2f2(r.x), hi = u2f2(r.y);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float4 f4_mul(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ void ld_u4x2(const Bf16* p, int lane, int w8, uint4 u[2]) {
    const auto* p8 = reinterpret_cast<const uint4*>(p);
    u[0] = (lane < w8) ? p8[lane] : uint4{};
    u[1] = (lane + 32 < w8) ? p8[lane + 32] : uint4{};
}

__device__ __forceinline__ float4 ld_p4(const float* f, const Bf16* b, Sz i) {
    return b ? u2f4(reinterpret_cast<const uint2*>(b)[i]) : reinterpret_cast<const float4*>(f)[i];
}

template <bool kF8>
__device__ __forceinline__ float4
rms_ld4(const float* f, const Bf16* b, Sz o, const uint4 u[2], int k, int i, int n) {
    if constexpr (kF8) {
        const uint4& v = (k < 2) ? u[0] : u[1];
        return u2f4(((k & 1) != 0) ? uint2{v.z, v.w} : uint2{v.x, v.y});
    }
    return (i < n) ? ld_p4(f, b, (o >> 2U) + static_cast<Sz>(i)) : f4_zero();
}

__device__ __forceinline__ void atomic_add_nz(float* dst, float val) {
    if (val != 0.0F) {
        atomicAdd(dst, val);
    }
}

__device__ __forceinline__ void atomic_add_f4_nz(float* dst, int base, float4 v) {
    atomic_add_nz(dst + base + 0, v.x);
    atomic_add_nz(dst + base + 1, v.y);
    atomic_add_nz(dst + base + 2, v.z);
    atomic_add_nz(dst + base + 3, v.w);
}

__device__ __forceinline__ void st_bf_u2(Bf16* b, bool a8, Sz i, uint2 p) {
    if (a8) {
        reinterpret_cast<uint2*>(b)[i] = p;
        return;
    }
    const auto* s2 = reinterpret_cast<const __nv_bfloat162*>(&p);
    Bf16* d = b + (i << 2U);
    d[0] = s2[0].x;
    d[1] = s2[0].y;
    d[2] = s2[1].x;
    d[3] = s2[1].y;
}

__device__ __forceinline__ void st_p4(float* f, Bf16* b, bool a8, Sz i, float4 v) {
    if (f != nullptr) {
        reinterpret_cast<float4*>(f)[i] = v;
    }
    if (b != nullptr) {
        st_bf_u2(b, a8, i, {f2u(v.x, v.y), f2u(v.z, v.w)});
    }
}

template <bool kF8>
__device__ void st_bf_k(Bf16* b, bool a16, bool a8, int k, int i, uint2& p0, float4 v) {
    if (b == nullptr) {
        return;
    }
    const uint2 p{f2u(v.x, v.y), f2u(v.z, v.w)};
    if constexpr (!kF8) {
        st_bf_u2(b, a8, static_cast<Sz>(i), p);
    } else if ((k & 1) == 0) {
        p0 = p;
    } else if (a16) {
        reinterpret_cast<uint4*>(b)[i >> 1] = make_uint4(p0.x, p0.y, p.x, p.y);
    } else {
        st_bf_u2(b, a8, static_cast<Sz>(i - 1), p0);
        st_bf_u2(b, a8, static_cast<Sz>(i), p);
    }
}

__device__ __forceinline__ void store_pair(float* f32, Bf16* bf, Sz i, float v) {
    if (f32 != nullptr) {
        f32[i] = v;
    }
    if (bf != nullptr) {
        bf[i] = __float2bfloat16_rn(v);
    }
}

__device__ __forceinline__ void store_wsum(float* dst, int row, float val, int lane) {
    if (dst != nullptr) {
        val = warp_sum_f32(val);
        if (lane == 0) {
            dst[row] = val;
        }
    }
}

__device__ float rms_rstd(const float* x, const Bf16* xb, Sz o, RmsCfg c, int l, float iv) {
    float sq = 0.0F;
    for (int col = l; col < c.width; col += 32) {
        const float xv = ld_sc(x, xb, o + static_cast<Sz>(col));
        sq = fmaf(xv, xv, sq);
    }
    return rsqrtf(warp_sum_f32(sq) * iv + c.eps);
}

__device__ __forceinline__ float gelu_f(float x) {
    return x * (0.5F * (1.0F + erff(x * kInvSqrt2)));
}

__device__ __forceinline__ float gelu_b(float x, float dy) {
    const float cdf = 0.5F * (1.0F + erff(x * kInvSqrt2));
    return dy * (cdf + x * (kInvSqrt2Pi * expf(-0.5F * x * x)));
}

template <bool kP>
__device__ __forceinline__ unsigned gf2(unsigned xu, float2 b, [[maybe_unused]] unsigned& pu) {
    const float2 x = u2f2(xu);
    const float x0 = x.x + b.x, x1 = x.y + b.y;
    if constexpr (kP) {
        pu = f2u(x0, x1);
    }
    return f2u(gelu_f(x0), gelu_f(x1));
}

__device__ __forceinline__ unsigned gb2(unsigned xu, unsigned du, float2 b, float& d0, float& d1) {
    const float2 x = u2f2(xu), d = u2f2(du);
    const float o0 = gelu_b(x.x + b.x, d.x), o1 = gelu_b(x.y + b.y, d.y);
    d0 += o0;
    d1 += o1;
    return f2u(o0, o1);
}

__host__ __device__ bool gelu_f8(const GeluCfg& c, const GeluV& v, bool b) {
    bool e = b ? (v.dy_bf16 && is_al(v.dy_bf16, 15U)) : (!v.pre_out && is_al(v.pre_bf16_out, 15U));
    return ((c.width & 7) == 0) && v.x_bf16_in && is_al(v.x_bf16_in, 15U) && !v.y_f32_out &&
        v.y_bf16_out && is_al(v.y_bf16_out, 15U) && is_al(v.bias, 15U) && e;
}

__host__ __device__ bool gelu_f4(const GeluCfg& c, const GeluV& v, bool b) {
    bool e = b ? al_p(v.dy, v.dy_bf16) : (is_al(v.pre_out, 15U) && is_al(v.pre_bf16_out, 7U));
    return ((c.width & 3) == 0) && al_p(v.x_in, v.x_bf16_in) && e && is_al(v.y_f32_out, 15U) &&
        is_al(v.bias, 15U);
}

template <bool kF8>
__global__ __launch_bounds__(kRmsT, 4) void v71_rmsnorm_fwd_bf16_g4_kernel(RmsCfg c, RmsFwdV v) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kRmsW + warp;
    const int r_str = static_cast<int>(gridDim.x) * kRmsW;
    const Sz w_sz = static_cast<Sz>(c.width);
    const float inv_w = 1.0F / static_cast<float>(c.width);
    const auto* g4 = reinterpret_cast<const float4*>(v.gamma);
    const bool fast = kF8 ||
        ((c.width <= kFastRmsW) && ((c.width & 3) == 0) && al_p(v.x_in, v.x_bf16_in) &&
         is_al(v.y_f32_out, 15U) && is_al(v.gamma, 15U));
    if (fast) {
        const int w8 = c.width >> 3, w4 = c.width >> 2;
        const bool a16 = is_al(v.y_bf16_out, 15U), a8 = is_al(v.y_bf16_out, 7U);
        for (int row = row0; row < c.rows; row += r_str) {
            const Sz roff = static_cast<Sz>(row) * w_sz;
            auto* y4 = v.y_f32_out ? reinterpret_cast<float4*>(v.y_f32_out + roff) : nullptr;
            Bf16* yb = v.y_bf16_out ? (v.y_bf16_out + roff) : nullptr;
            uint4 xb[2];
            float4 x[4];
            float sq = 0.0F;
            if constexpr (kF8) {
                ld_u4x2(v.x_bf16_in + roff, lane, w8, xb);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 xk = rms_ld4<kF8>(v.x_in, v.x_bf16_in, roff, xb, k, lane + k * 32, w4);
                if constexpr (!kF8) {
                    x[k] = xk;
                }
                sq += dot4_f32(xk, xk);
            }
            const float rs = rsqrtf(warp_sum_f32(sq) * inv_w + c.eps);
            if (lane == 0 && v.rstd_out != nullptr) {
                v.rstd_out[row] = rs;
            }
            uint2 p0{0U, 0U};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = kF8 ? ((lane + (k >> 1) * 32) * 2 + (k & 1)) : (lane + k * 32);
                if (i < w4) {
                    const float4 xk = kF8 ? rms_ld4<true>(nullptr, nullptr, 0U, xb, k, 0, 0) : x[k];
                    const float4 y = f4_scale(f4_mul(xk, load_g4(g4, i, w4)), rs);
                    if (y4 != nullptr) {
                        y4[i] = y;
                    }
                    st_bf_k<kF8>(yb, a16, a8, k, i, p0, y);
                }
            }
        }
    } else if constexpr (!kF8) {
        for (int row = row0; row < c.rows; row += r_str) {
            const Sz roff = static_cast<Sz>(row) * w_sz;
            const float rs = rms_rstd(v.x_in, v.x_bf16_in, roff, c, lane, inv_w);
            if (lane == 0 && v.rstd_out != nullptr) {
                v.rstd_out[row] = rs;
            }
            for (int col = lane; col < c.width; col += 32) {
                const Sz idx = roff + static_cast<Sz>(col);
                const float yv =
                    ld_sc(v.x_in, v.x_bf16_in, idx) * rs * (v.gamma ? v.gamma[col] : 1.0F);
                store_pair(v.y_f32_out, v.y_bf16_out, idx, yv);
            }
        }
    }
}

template <bool kF8>
__global__ __launch_bounds__(kRmsT, 4) void v71_rmsnorm_bwd_bf16_g4_kernel(RmsCfg c, RmsBwdV v) {
    __shared__ alignas(16) float s_dg[kRmsW * kFastRmsW], s_g[kFastRmsW];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kRmsW + warp;
    const int r_str = static_cast<int>(gridDim.x) * kRmsW, smem_w = min(c.width, kMaxSmemW);
    const float iw = 1.0F / static_cast<float>(c.width);
    const bool do_dg = v.dgamma, wd = v.dot_dx_x_out, emit_dx = v.dx_f32 || v.dx_bf16 || wd;
    const bool fast = kF8 ||
        ((c.width <= kFastRmsW) && ((c.width & 3) == 0) && al_p(v.x_in, v.x_bf16_in) &&
         al_p(v.dy, v.dy_bf16_in) && is_al(v.dx_f32, 15U));
    if (do_dg || fast) {
        const int n_dg = do_dg ? (fast ? (kRmsW * c.width) : smem_w) : 0;
        for (int col = tid; col < n_dg; col += kRmsT) {
            s_dg[col] = 0.0F;
        }
        for (int col = tid; fast && col < kFastRmsW; col += kRmsT) {
            s_g[col] = (col < c.width && v.gamma != nullptr) ? v.gamma[col] : 1.0F;
        }
        __syncthreads();
    }
    const Sz w_sz = static_cast<Sz>(c.width);
    if (fast) {
        const int w8 = c.width >> 3, w4 = c.width >> 2;
        const bool a16 = is_al(v.dx_bf16, 15U), a8 = is_al(v.dx_bf16, 7U);
        const auto* sg4 = reinterpret_cast<const float4*>(s_g);
        auto* wdg4 = reinterpret_cast<float4*>(s_dg + warp * c.width);
        for (int row = row0; row < c.rows; row += r_str) {
            const Sz roff = static_cast<Sz>(row) * w_sz;
            uint4 xb[2], db[2];
            if constexpr (kF8) {
                ld_u4x2(v.x_bf16_in + roff, lane, w8, xb);
                ld_u4x2(v.dy_bf16_in + roff, lane, w8, db);
            }
            float rs = v.rstd ? v.rstd[row] : 0.0F, gx = 0.0F;
            if (v.rstd == nullptr) {
                float sq = 0.0F;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const auto xk =
                        rms_ld4<kF8>(v.x_in, v.x_bf16_in, roff, xb, k, lane + k * 32, w4);
                    sq += dot4_f32(xk, xk);
                }
                rs = rsqrtf(warp_sum_f32(sq) * iw + c.eps);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = kF8 ? ((lane + (k >> 1) * 32) * 2 + (k & 1)) : (lane + k * 32);
                if (i < w4) {
                    const float4 xk = rms_ld4<kF8>(v.x_in, v.x_bf16_in, roff, xb, k, i, w4);
                    const float4 dk = rms_ld4<kF8>(v.dy, v.dy_bf16_in, roff, db, k, i, w4);
                    gx += dot4_f32(f4_mul(dk, sg4[i]), xk);
                    if (do_dg) {
                        wdg4[i] = f4_fma_s(rs, f4_mul(dk, xk), wdg4[i]);
                    }
                }
            }
            const float cc = (warp_sum_f32(gx) * iw) * rs * rs;
            if (emit_dx) {
                auto* dx4 = v.dx_f32 ? reinterpret_cast<float4*>(v.dx_f32 + roff) : nullptr;
                Bf16* dxb = v.dx_bf16 ? (v.dx_bf16 + roff) : nullptr;
                float dxx = 0.0F;
                uint2 p0{0U, 0U};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int i = kF8 ? ((lane + (k >> 1) * 32) * 2 + (k & 1)) : (lane + k * 32);
                    if (i < w4) {
                        const float4 xk = rms_ld4<kF8>(v.x_in, v.x_bf16_in, roff, xb, k, i, w4);
                        const float4 dk = rms_ld4<kF8>(v.dy, v.dy_bf16_in, roff, db, k, i, w4);
                        const float4 dv = f4_scale(f4_fma_s(-cc, xk, f4_mul(dk, sg4[i])), rs);
                        float4 ov = dv;
                        if (dx4 != nullptr) {
                            ov = c.accumulate_dx ? f4_add(dx4[i], dv) : dv;
                            dx4[i] = ov;
                        }
                        if (wd) {
                            dxx += dot4_f32(dv, xk);
                        }
                        st_bf_k<kF8>(dxb, a16, a8, k, i, p0, ov);
                    }
                }
                if (wd) {
                    store_wsum(v.dot_dx_x_out, row, dxx, lane);
                }
            }
        }
    } else if constexpr (!kF8) {
        for (int row = row0; row < c.rows; row += r_str) {
            const Sz roff = static_cast<Sz>(row) * w_sz;
            const float rs =
                v.rstd ? v.rstd[row] : rms_rstd(v.x_in, v.x_bf16_in, roff, c, lane, iw);
            float dot_gx = 0.0F, dxx = 0.0F;
            for (int col = lane; col < c.width; col += 32) {
                const Sz idx = roff + static_cast<Sz>(col);
                const float x = ld_sc(v.x_in, v.x_bf16_in, idx), d = ld_sc(v.dy, v.dy_bf16_in, idx);
                dot_gx = fmaf(d * (v.gamma ? v.gamma[col] : 1.0F), x, dot_gx);
                if (do_dg) {
                    atomicAdd((col < kMaxSmemW) ? &s_dg[col] : (v.dgamma + col), d * x * rs);
                }
            }
            const float cc = (warp_sum_f32(dot_gx) * iw) * rs * rs;
            for (int col = lane; emit_dx && col < c.width; col += 32) {
                const Sz idx = roff + static_cast<Sz>(col);
                const float x = ld_sc(v.x_in, v.x_bf16_in, idx), d = ld_sc(v.dy, v.dy_bf16_in, idx);
                const float dxv = rs * (d * (v.gamma ? v.gamma[col] : 1.0F) - x * cc);
                const float fv = (v.dx_f32 && c.accumulate_dx) ? (v.dx_f32[idx] + dxv) : dxv;
                store_pair(v.dx_f32, v.dx_bf16, idx, fv);
                dxx += wd ? (dxv * x) : 0.0F;
            }
            store_wsum(v.dot_dx_x_out, row, dxx, lane);
        }
    }
    if (do_dg) {
        __syncthreads();
        for (int col = tid; col < smem_w; col += kRmsT) {
            float sum = s_dg[col];
            if (fast) {
#pragma unroll
                for (int w = 1; w < kRmsW; ++w) {
                    sum += s_dg[w * c.width + col];
                }
            }
            atomic_add_nz(v.dgamma + col, sum);
        }
    }
}

template <bool kVec4>
__device__ __forceinline__ void flush_db(float* dbias, float4* s, int col, bool act, float4 db) {
    if (dbias == nullptr) {
        return;
    }
    if (blockDim.y > 1U) {
        const unsigned int lx = threadIdx.x, ly = threadIdx.y, bx = blockDim.x;
        s[ly * bx + lx] = db;
        __syncthreads();
        if (ly != 0U || !act) {
            return;
        }
        for (unsigned int y = 1U; y < blockDim.y; ++y) {
            db = f4_add(db, s[y * bx + lx]);
        }
    } else if (!act) {
        return;
    }
    if constexpr (kVec4) {
        atomic_add_f4_nz(dbias, col << 2, db);
    } else {
        atomic_add_nz(dbias + col, db.x);
    }
}

template <bool kBwd>
__device__ void gelu_g4_impl(GeluCfg c, GeluV v, [[maybe_unused]] float4* s_db) {
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row0 = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int r_str = static_cast<int>(gridDim.y * blockDim.y);
    if (gelu_f4(c, v, kBwd)) {
        const int w4 = c.width >> 2;
        const bool act = (col < w4), ya8 = is_al(v.y_bf16_out, 7U);
        [[maybe_unused]] float4 db = f4_zero();
        const auto* b4 = (act && c.has_bias) ? reinterpret_cast<const float4*>(v.bias) : nullptr;
        const float4 bv = b4 ? b4[col] : f4_zero();
        for (int row = row0; act && row < c.rows; row += r_str) {
            const Sz idx = static_cast<Sz>(row) * static_cast<Sz>(w4) + static_cast<Sz>(col);
            const float4 x = f4_add(ld_p4(v.x_in, v.x_bf16_in, idx), bv);
            float4 out;
            if constexpr (!kBwd) {
                st_p4(v.pre_out, v.pre_bf16_out, true, idx, x);
                out = {gelu_f(x.x), gelu_f(x.y), gelu_f(x.z), gelu_f(x.w)};
            } else {
                const float4 d = ld_p4(v.dy, v.dy_bf16, idx);
                out = {gelu_b(x.x, d.x), gelu_b(x.y, d.y), gelu_b(x.z, d.z), gelu_b(x.w, d.w)};
                db = f4_add(db, out);
            }
            st_p4(v.y_f32_out, v.y_bf16_out, ya8, idx, out);
        }
        if constexpr (kBwd) {
            flush_db<true>(v.dbias, s_db, col, act, db);
        }
        return;
    }
    const bool act = (col < c.width);
    [[maybe_unused]] float db_acc = 0.0F,
                           b_val = (act && c.has_bias && v.bias) ? v.bias[col] : 0.0F;
    for (int row = row0; act && row < c.rows; row += r_str) {
        const Sz idx = static_cast<Sz>(row) * static_cast<Sz>(c.width) + static_cast<Sz>(col);
        const float x = ld_sc(v.x_in, v.x_bf16_in, idx) + b_val;
        if constexpr (!kBwd) {
            store_pair(v.pre_out, v.pre_bf16_out, idx, x);
            store_pair(v.y_f32_out, v.y_bf16_out, idx, gelu_f(x));
        } else {
            const float dx = gelu_b(x, ld_sc(v.dy, v.dy_bf16, idx));
            store_pair(v.y_f32_out, v.y_bf16_out, idx, dx);
            db_acc += dx;
        }
    }
    if constexpr (kBwd) {
        flush_db<false>(v.dbias, s_db, col, act, make_float4(db_acc, 0.0F, 0.0F, 0.0F));
    }
}

template <bool kP>
__global__ __launch_bounds__(256, 6) void v71_gelu_erff_fwd_bf16_g4_f8_kernel(GeluCfg c, GeluV v) {
    const int w8 = c.width >> 3;
    const Sz w8s = static_cast<Sz>(w8), tot = static_cast<Sz>(c.rows) * w8s;
    const Sz i0 = blockIdx.x * Sz{256} + threadIdx.x, str = gridDim.x * Sz{256};
    const auto* b4 = (c.has_bias && v.bias) ? reinterpret_cast<const float4*>(v.bias) : nullptr;
    int step = b4 ? static_cast<int>(str % w8s) : 0, col = b4 ? static_cast<int>(i0 % w8s) : 0;
    for (Sz i = i0; i < tot; i += str) {
        const uint4 xv = reinterpret_cast<const uint4*>(v.x_bf16_in)[i];
        const float4 b0 = (b4 != nullptr) ? b4[col << 1] : f4_zero();
        unsigned p0 = 0U, p1 = 0U, p2 = 0U, p3 = 0U;
        const unsigned o0 = gf2<kP>(xv.x, {b0.x, b0.y}, p0), o1 = gf2<kP>(xv.y, {b0.z, b0.w}, p1);
        const float4 b1 = (b4 != nullptr) ? b4[(col << 1) + 1] : f4_zero();
        const unsigned o2 = gf2<kP>(xv.z, {b1.x, b1.y}, p2), o3 = gf2<kP>(xv.w, {b1.z, b1.w}, p3);
        if constexpr (kP) {
            reinterpret_cast<uint4*>(v.pre_bf16_out)[i] = make_uint4(p0, p1, p2, p3);
        }
        reinterpret_cast<uint4*>(v.y_bf16_out)[i] = make_uint4(o0, o1, o2, o3);
        col = b4 ? ((col + step >= w8) ? (col + step - w8) : (col + step)) : 0;
    }
}

__global__ __launch_bounds__(256, 5) void v71_gelu_erff_bwd_bf16_g4_f8_kernel(GeluCfg c, GeluV v) {
    __shared__ float4 s_db[256];
    const int w8 = c.width >> 3, col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const bool act = (col < w8);
    float4 db0 = f4_zero(), db1 = f4_zero();
    const Sz w8s = static_cast<Sz>(w8), lim = static_cast<Sz>(c.rows) * w8s;
    const Sz step = static_cast<Sz>(gridDim.y * blockDim.y) * w8s;
    const Sz i0 = (blockIdx.y * blockDim.y + threadIdx.y) * w8s + static_cast<Sz>(col);
    const auto* b4 = (act && c.has_bias) ? reinterpret_cast<const float4*>(v.bias) : nullptr;
    for (Sz i = i0; act && i < lim; i += step) {
        const uint4 xv = reinterpret_cast<const uint4*>(v.x_bf16_in)[i];
        const uint4 dv = reinterpret_cast<const uint4*>(v.dy_bf16)[i];
        const float4 b0 = (b4 != nullptr) ? b4[col << 1] : f4_zero();
        const unsigned o0 = gb2(xv.x, dv.x, {b0.x, b0.y}, db0.x, db0.y);
        const unsigned o1 = gb2(xv.y, dv.y, {b0.z, b0.w}, db0.z, db0.w);
        const float4 b1 = (b4 != nullptr) ? b4[(col << 1) + 1] : f4_zero();
        const unsigned o2 = gb2(xv.z, dv.z, {b1.x, b1.y}, db1.x, db1.y);
        const unsigned o3 = gb2(xv.w, dv.w, {b1.z, b1.w}, db1.z, db1.w);
        reinterpret_cast<uint4*>(v.y_bf16_out)[i] = make_uint4(o0, o1, o2, o3);
    }
    flush_db<true>(v.dbias, s_db, col << 1, act, db0);
    if (v.dbias != nullptr && blockDim.y > 1U) {
        __syncthreads();
    }
    flush_db<true>(v.dbias, s_db, (col << 1) + 1, act, db1);
}

__global__ __launch_bounds__(256, 4) void v71_gelu_erff_fwd_bf16_g4_kernel(GeluCfg c, GeluV v) {
    gelu_g4_impl<false>(c, v, nullptr);
}

__global__ __launch_bounds__(256, 4) void v71_gelu_erff_bwd_bf16_g4_kernel(GeluCfg c, GeluV v) {
    __shared__ float4 s_db[256];
    gelu_g4_impl<true>(c, v, s_db);
}

unsigned int rms_g4_blocks(int rows, int min_cap, int mult) noexcept {
    const int rb = (rows + kRmsW - 1) / kRmsW;
    return static_cast<unsigned int>(std::min(rb, std::max(min_cap, query_cur_sm_count() * mult)));
}

std::pair<dim3, dim3> make_gelu_dims(const GeluCfg& c, const GeluV& v, bool b, bool f8) noexcept {
    const int xe = f8 ? (c.width >> 3) : (gelu_f4(c, v, b) ? (c.width >> 2) : c.width);
    unsigned int bx = (xe <= 32) ? 32U : (xe <= 64) ? 64U : (xe <= 128) ? 128U : 256U;
    if (f8) {
        bx = (xe <= 16) ? 16U : (xe <= 64) ? bx : (((xe % 32) == 0) ? 32U : 16U);
    } else if (xe > 128 && (xe % 256) != 0 && (xe % 32) == 0) {
        bx = ((xe % 64) == 0) ? 64U : 32U;
    }
    const int sm = query_cur_sm_count(), cap = f8 ? std::max(1, sm * 5) : std::max(256, sm * 4);
    const unsigned by = 256U / bx, gx = (static_cast<unsigned>(xe) + bx - 1U) / bx;
    const unsigned rb = (static_cast<unsigned>(c.rows) + by - 1U) / by;
    return {dim3(gx, std::min(rb, std::max(1U, static_cast<unsigned>(cap) / gx))), dim3(bx, by)};
}

bool g4_prep(int r, int w, bool hx, bool hy, const char* m) {
    if (r > 0 && (w <= 0 || !hx || !hy)) {
        throw std::invalid_argument(m);
    }
    return r > 0;
}

}  // namespace

void launch_v71_rmsnorm_fwd_bf16_g4(const RmsCfg& c, const RmsFwdV& v, cudaStream_t s) {
    if (!g4_prep(c.rows, c.width, v.x_in || v.x_bf16_in, v.y_f32_out || v.y_bf16_out, "rms_f")) {
        return;
    }
    if (query_cur_is_hopper() && try_launch_v71_rmsnorm_fwd_bf16_h100(c, v, s)) {
        return;
    }
    const bool f8 = v.x_bf16_in && (c.width <= kFastRmsW) && ((c.width & 7) == 0) &&
        is_al(v.x_bf16_in, 15U) && is_al(v.y_f32_out, 15U) && is_al(v.gamma, 15U);
    auto fn = f8 ? v71_rmsnorm_fwd_bf16_g4_kernel<true> : v71_rmsnorm_fwd_bf16_g4_kernel<false>;
    fn<<<rms_g4_blocks(c.rows, 1, 6), kRmsT, 0U, s>>>(c, v);
}

void launch_v71_rmsnorm_bwd_bf16_g4(const RmsCfg& c, const RmsBwdV& v, cudaStream_t s) {
    if (!g4_prep(c.rows, c.width, v.x_in || v.x_bf16_in, v.dy || v.dy_bf16_in, "rms_b")) {
        return;
    }
    if (query_cur_is_hopper() && try_launch_v71_rmsnorm_bwd_bf16_h100(c, v, s)) {
        return;
    }
    const bool f8 = v.x_bf16_in && v.dy_bf16_in && (c.width <= kFastRmsW) && ((c.width & 7) == 0) &&
        is_al(v.x_bf16_in, 15U) && is_al(v.dy_bf16_in, 15U) && is_al(v.dx_f32, 15U);
    auto fn = f8 ? v71_rmsnorm_bwd_bf16_g4_kernel<true> : v71_rmsnorm_bwd_bf16_g4_kernel<false>;
    fn<<<rms_g4_blocks(c.rows, 256, 6), kRmsT, 0U, s>>>(c, v);
}

void launch_v71_gelu_erff_fwd_bf16_g4(const GeluCfg& c, const GeluV& v, cudaStream_t s) {
    if (!g4_prep(c.rows, c.width, v.x_in || v.x_bf16_in, v.y_f32_out || v.y_bf16_out, "gelu_f")) {
        return;
    }
    if (query_cur_is_hopper() && try_launch_v71_gelu_erff_fwd_bf16_h100(c, v, s)) {
        return;
    }
    if (gelu_f8(c, v, false)) {
        const Sz nb = (static_cast<Sz>(c.rows) * static_cast<Sz>(c.width >> 3) + 255U) / 256U;
        const auto cap = static_cast<Sz>(std::max(256, query_cur_sm_count() * 12));
        auto fn = v.pre_bf16_out ? v71_gelu_erff_fwd_bf16_g4_f8_kernel<true>
                                 : v71_gelu_erff_fwd_bf16_g4_f8_kernel<false>;
        fn<<<static_cast<unsigned int>(std::min(nb, cap)), 256U, 0U, s>>>(c, v);
        return;
    }
    const auto [g, b] = make_gelu_dims(c, v, false, false);
    v71_gelu_erff_fwd_bf16_g4_kernel<<<g, b, 0U, s>>>(c, v);
}

void launch_v71_gelu_erff_bwd_bf16_g4(const GeluCfg& c, const GeluV& v, cudaStream_t s) {
    if (!g4_prep(c.rows, c.width, v.x_in || v.x_bf16_in, v.dy || v.dy_bf16, "gelu_b")) {
        return;
    }
    if (query_cur_is_hopper() && try_launch_v71_gelu_erff_bwd_bf16_h100(c, v, s)) {
        return;
    }
    const bool f8 = gelu_f8(c, v, true);
    const auto [g, b] = make_gelu_dims(c, v, true, f8);
    auto fn = f8 ? v71_gelu_erff_bwd_bf16_g4_f8_kernel : v71_gelu_erff_bwd_bf16_g4_kernel;
    fn<<<g, b, 0U, s>>>(c, v);
}

}  // namespace hydra3::v71::kernels
