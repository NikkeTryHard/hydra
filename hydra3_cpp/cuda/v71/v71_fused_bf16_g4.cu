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

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using Dims2 = std::pair<dim3, dim3>;

constexpr int kFastRmsWidth = 512, kMaxRmsSmemWidth = 1024;
constexpr int kG4RmsThreads = 256, kG4RmsWarps = kG4RmsThreads / 32;
constexpr float kInvSqrt2 = 0.70710678118654752440F, kInvSqrt2Pi = 0.39894228040143267794F;

__host__ __device__ __forceinline__ bool is_al(const void* p, std::uintptr_t mask) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & mask) == 0U);
}

__device__ __forceinline__ float ld_sc(const float* fp, const Bf16* bp, Sz i) {
    return (bp != nullptr) ? __bfloat162float(bp[i]) : fp[i];
}

__device__ __forceinline__ float4 u2f4(unsigned a, unsigned b) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint2 f4u2(float4 v) {
    const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(v.z, v.w));
    return {*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi)};
}

__device__ __forceinline__ float4 u4_half(const uint4 u[2], int k) {
    const uint4& v = (k < 2) ? u[0] : u[1];
    return ((k & 1) != 0) ? u2f4(v.z, v.w) : u2f4(v.x, v.y);
}

__device__ __forceinline__ float4 ld_p4(const float* fp, const Bf16* bp, Sz i) {
    if (bp != nullptr) {
        const uint2 r = reinterpret_cast<const uint2*>(bp)[i];
        return u2f4(r.x, r.y);
    }
    return reinterpret_cast<const float4*>(fp)[i];
}

template <bool kF8>
__device__ __forceinline__ float4
rms_ld4(const float* f, const Bf16* b, Sz o, const uint4 u[2], int k, int i, int n) {
    if constexpr (kF8) {
        return u4_half(u, k);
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

__device__ __forceinline__ void st_bf_u2(Bf16* b, uint2* v4, Sz i, uint2 p) {
    if (v4 != nullptr) {
        v4[i] = p;
        return;
    }
    const Sz s = i << 2U;
    const auto lo = *reinterpret_cast<const __nv_bfloat162*>(&p.x);
    const auto hi = *reinterpret_cast<const __nv_bfloat162*>(&p.y);
    b[s + 0U] = lo.x;
    b[s + 1U] = lo.y;
    b[s + 2U] = hi.x;
    b[s + 3U] = hi.y;
}

template <bool kF8>
__device__ void st_bf_k(Bf16* b, bool a16, bool a8, int k, int i, uint2& p0, float4 v) {
    if (b == nullptr) {
        return;
    }
    const uint2 p = f4u2(v);
    uint2* b4 = a8 ? reinterpret_cast<uint2*>(b) : nullptr;
    if constexpr (!kF8) {
        st_bf_u2(b, b4, static_cast<Sz>(i), p);
    } else if ((k & 1) == 0) {
        p0 = p;
    } else if (a16) {
        reinterpret_cast<uint4*>(b)[i >> 1] = make_uint4(p0.x, p0.y, p.x, p.y);
    } else {
        st_bf_u2(b, b4, static_cast<Sz>(i - 1), p0);
        st_bf_u2(b, b4, static_cast<Sz>(i), p);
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

__device__ __forceinline__ void store_wsum(float* dst, float val, int lane) {
    val = warp_sum_f32(val);
    if (lane == 0) {
        *dst = val;
    }
}

__device__ float rms_rstd(const float* x, const Bf16* xb, Sz o, int n, int l, float iv, float e) {
    float sq = 0.0F;
    for (int col = l; col < n; col += 32) {
        const float xv = ld_sc(x, xb, o + static_cast<Sz>(col));
        sq = fmaf(xv, xv, sq);
    }
    return rsqrtf(warp_sum_f32(sq) * iv + e);
}

__device__ __forceinline__ float gelu_f(float x) {
    return x * (0.5F * (1.0F + erff(x * kInvSqrt2)));
}

__device__ __forceinline__ float gelu_b(float x, float dy) {
    const float cdf = 0.5F * (1.0F + erff(x * kInvSqrt2));
    return dy * (cdf + x * (kInvSqrt2Pi * expf(-0.5F * x * x)));
}

__host__ __device__ bool gelu_f4(const GeluErffConfig& c, const GeluBf16G4Views& v, bool b) {
    const bool x_ok = (v.x_bf16_in != nullptr) ? is_al(v.x_bf16_in, 7U) : is_al(v.x_in, 15U);
    const bool ex_ok = b ? ((v.dy_bf16 != nullptr) ? is_al(v.dy_bf16, 7U) : is_al(v.dy, 15U))
                         : (is_al(v.pre_out, 15U) && is_al(v.pre_bf16_out, 7U));
    return ((c.width & 3) == 0) && x_ok && ex_ok && is_al(v.y_f32_out, 15U) && is_al(v.bias, 15U);
}

template <bool kFast8>
__global__ __launch_bounds__(kG4RmsThreads, 4) void v71_rmsnorm_fwd_bf16_g4_kernel(
    RmsNormConfig cfg,
    RmsNormBf16G4FwdViews v
) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kG4RmsWarps + warp;
    const int row_stride = static_cast<int>(gridDim.x) * kG4RmsWarps;
    const Sz width_sz = static_cast<Sz>(cfg.width);
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const auto* g4 = reinterpret_cast<const float4*>(v.gamma);
    const bool bx = kFast8 || (v.x_bf16_in != nullptr);
    const bool fast = kFast8 ||
        ((cfg.width <= kFastRmsWidth) && ((cfg.width & 3) == 0) &&
         (bx ? is_al(v.x_bf16_in, 7U) : is_al(v.x_in, 15U)) && is_al(v.y_f32_out, 15U) &&
         is_al(v.gamma, 15U));
    if (fast) {
        const int w8 = cfg.width >> 3, w4 = cfg.width >> 2;
        const bool a16 = is_al(v.y_bf16_out, 15U), a8 = is_al(v.y_bf16_out, 7U);
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const Sz roff = static_cast<Sz>(row) * width_sz;
            auto* y4 = v.y_f32_out ? reinterpret_cast<float4*>(v.y_f32_out + roff) : nullptr;
            Bf16* yb = v.y_bf16_out ? (v.y_bf16_out + roff) : nullptr;
            uint4 xb[2];
            float4 x[4];
            float sq = 0.0F;
            if constexpr (kFast8) {
                const auto* xb8 = reinterpret_cast<const uint4*>(v.x_bf16_in + roff);
                xb[0] = (lane < w8) ? xb8[lane] : uint4{};
                xb[1] = (lane + 32 < w8) ? xb8[lane + 32] : uint4{};
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 xk =
                    rms_ld4<kFast8>(v.x_in, v.x_bf16_in, roff, xb, k, lane + k * 32, w4);
                if constexpr (!kFast8) {
                    x[k] = xk;
                }
                sq += dot4_f32(xk, xk);
            }
            const float rs = rsqrtf(warp_sum_f32(sq) * inv_w + cfg.eps);
            if (lane == 0 && v.rstd_out != nullptr) {
                v.rstd_out[row] = rs;
            }
            uint2 p0{0U, 0U};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = kFast8 ? ((lane + (k >> 1) * 32) * 2 + (k & 1)) : (lane + k * 32);
                if (i < w4) {
                    const float4 xk = kFast8 ? u4_half(xb, k) : x[k], g = load_g4(g4, i, w4);
                    const float4 y = f4_scale({xk.x * g.x, xk.y * g.y, xk.z * g.z, xk.w * g.w}, rs);
                    if (y4 != nullptr) {
                        y4[i] = y;
                    }
                    st_bf_k<kFast8>(yb, a16, a8, k, i, p0, y);
                }
            }
        }
        return;
    }
    if constexpr (!kFast8) {
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const Sz roff = static_cast<Sz>(row) * width_sz;
            const float rs = rms_rstd(v.x_in, v.x_bf16_in, roff, cfg.width, lane, inv_w, cfg.eps);
            if (lane == 0 && v.rstd_out != nullptr) {
                v.rstd_out[row] = rs;
            }
            for (int c = lane; c < cfg.width; c += 32) {
                const Sz idx = roff + static_cast<Sz>(c);
                const float yv =
                    ld_sc(v.x_in, v.x_bf16_in, idx) * rs * (v.gamma ? v.gamma[c] : 1.0F);
                store_pair(v.y_f32_out, v.y_bf16_out, idx, yv);
            }
        }
    }
}

template <bool kFast8>
__global__ __launch_bounds__(kG4RmsThreads, 4) void v71_rmsnorm_bwd_bf16_g4_kernel(
    RmsNormConfig cfg,
    RmsNormBf16G4BwdViews v
) {
    __shared__ alignas(16) float s_dg[kG4RmsWarps * kFastRmsWidth];
    __shared__ alignas(16) float s_g[kFastRmsWidth];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kG4RmsWarps + warp;
    const int row_stride = static_cast<int>(gridDim.x) * kG4RmsWarps;
    const bool do_dg = (v.dgamma != nullptr), wd = (v.dot_dx_x_out != nullptr);
    const bool bx = kFast8 || (v.x_bf16_in != nullptr), bd = kFast8 || (v.dy_bf16_in != nullptr);
    const bool emit_dx = (v.dx_f32 != nullptr) || (v.dx_bf16 != nullptr) || wd;
    const bool fast = kFast8 ||
        ((cfg.width <= kFastRmsWidth) && ((cfg.width & 3) == 0) &&
         (bx ? is_al(v.x_bf16_in, 7U) : is_al(v.x_in, 15U)) &&
         (bd ? is_al(v.dy_bf16_in, 7U) : is_al(v.dy, 15U)) && is_al(v.dx_f32, 15U));
    const int smem_w = (cfg.width < kMaxRmsSmemWidth) ? cfg.width : kMaxRmsSmemWidth;
    if (do_dg) {
        const int n_dg = fast ? (kG4RmsWarps * cfg.width) : smem_w;
        for (int c = tid; c < n_dg; c += kG4RmsThreads) {
            s_dg[c] = 0.0F;
        }
    }
    if (fast) {
        for (int c = tid; c < kFastRmsWidth; c += kG4RmsThreads) {
            s_g[c] = (c < cfg.width && v.gamma != nullptr) ? v.gamma[c] : 1.0F;
        }
    }
    if (do_dg || fast) {
        __syncthreads();
    }
    const Sz width_sz = static_cast<Sz>(cfg.width);
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    if (fast) {
        const int w8 = cfg.width >> 3, w4 = cfg.width >> 2;
        const bool a16 = is_al(v.dx_bf16, 15U), a8 = is_al(v.dx_bf16, 7U);
        const auto* sg4 = reinterpret_cast<const float4*>(s_g);
        auto* wdg4 = reinterpret_cast<float4*>(s_dg + warp * cfg.width);
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const Sz roff = static_cast<Sz>(row) * width_sz;
            uint4 xb[2], db[2];
            if constexpr (kFast8) {
                const auto* xb8 = reinterpret_cast<const uint4*>(v.x_bf16_in + roff);
                const auto* db8 = reinterpret_cast<const uint4*>(v.dy_bf16_in + roff);
                xb[0] = (lane < w8) ? xb8[lane] : uint4{};
                db[0] = (lane < w8) ? db8[lane] : uint4{};
                xb[1] = (lane + 32 < w8) ? xb8[lane + 32] : uint4{};
                db[1] = (lane + 32 < w8) ? db8[lane + 32] : uint4{};
            }
            float rs = (v.rstd != nullptr) ? v.rstd[row] : 0.0F, gx = 0.0F;
            if (v.rstd == nullptr) {
                float sq = 0.0F;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 xk =
                        rms_ld4<kFast8>(v.x_in, v.x_bf16_in, roff, xb, k, lane + k * 32, w4);
                    sq += dot4_f32(xk, xk);
                }
                rs = rsqrtf(warp_sum_f32(sq) * inv_w + cfg.eps);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = kFast8 ? ((lane + (k >> 1) * 32) * 2 + (k & 1)) : (lane + k * 32);
                if (i < w4) {
                    const float4 xk = rms_ld4<kFast8>(v.x_in, v.x_bf16_in, roff, xb, k, i, w4);
                    const float4 dk = rms_ld4<kFast8>(v.dy, v.dy_bf16_in, roff, db, k, i, w4);
                    const float4 g = sg4[i];
                    gx += dot4_f32({dk.x * g.x, dk.y * g.y, dk.z * g.z, dk.w * g.w}, xk);
                    if (do_dg) {
                        const float4 p{dk.x * xk.x, dk.y * xk.y, dk.z * xk.z, dk.w * xk.w};
                        wdg4[i] = f4_fma_s(rs, p, wdg4[i]);
                    }
                }
            }
            const float c = (warp_sum_f32(gx) * inv_w) * rs * rs;
            if (emit_dx) {
                auto* dx4 = v.dx_f32 ? reinterpret_cast<float4*>(v.dx_f32 + roff) : nullptr;
                Bf16* dxb = v.dx_bf16 ? (v.dx_bf16 + roff) : nullptr;
                float dxx = 0.0F;
                uint2 p0{0U, 0U};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int i = kFast8 ? ((lane + (k >> 1) * 32) * 2 + (k & 1)) : (lane + k * 32);
                    if (i < w4) {
                        const float4 xk = rms_ld4<kFast8>(v.x_in, v.x_bf16_in, roff, xb, k, i, w4);
                        const float4 dk = rms_ld4<kFast8>(v.dy, v.dy_bf16_in, roff, db, k, i, w4);
                        const float4 g = sg4[i];
                        const float4 dg{dk.x * g.x, dk.y * g.y, dk.z * g.z, dk.w * g.w};
                        const float4 dv = f4_scale(f4_fma_s(-c, xk, dg), rs);
                        float4 ov = dv;
                        if (dx4 != nullptr) {
                            ov = cfg.accumulate_dx ? f4_add(dx4[i], dv) : dv;
                            dx4[i] = ov;
                        }
                        if (wd) {
                            dxx += dot4_f32(dv, xk);
                        }
                        st_bf_k<kFast8>(dxb, a16, a8, k, i, p0, ov);
                    }
                }
                if (wd) {
                    store_wsum(v.dot_dx_x_out + row, dxx, lane);
                }
            }
        }
    } else if constexpr (!kFast8) {
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const Sz roff = static_cast<Sz>(row) * width_sz;
            const float rs = v.rstd
                ? v.rstd[row]
                : rms_rstd(v.x_in, v.x_bf16_in, roff, cfg.width, lane, inv_w, cfg.eps);
            float dot_gx = 0.0F;
            for (int col = lane; col < cfg.width; col += 32) {
                const Sz idx = roff + static_cast<Sz>(col);
                const float x = ld_sc(v.x_in, v.x_bf16_in, idx), d = ld_sc(v.dy, v.dy_bf16_in, idx);
                dot_gx = fmaf(d * (v.gamma ? v.gamma[col] : 1.0F), x, dot_gx);
                if (do_dg) {
                    float* dst = (col < kMaxRmsSmemWidth) ? &s_dg[col] : (v.dgamma + col);
                    atomicAdd(dst, d * x * rs);
                }
            }
            const float c = (warp_sum_f32(dot_gx) * inv_w) * rs * rs;
            if (!emit_dx) {
                continue;
            }
            float dxx = 0.0F;
            for (int col = lane; col < cfg.width; col += 32) {
                const Sz idx = roff + static_cast<Sz>(col);
                const float x = ld_sc(v.x_in, v.x_bf16_in, idx), d = ld_sc(v.dy, v.dy_bf16_in, idx);
                const float dxv = rs * (d * (v.gamma ? v.gamma[col] : 1.0F) - x * c);
                const float fv = (v.dx_f32 && cfg.accumulate_dx) ? (v.dx_f32[idx] + dxv) : dxv;
                store_pair(v.dx_f32, v.dx_bf16, idx, fv);
                if (wd) {
                    dxx = fmaf(dxv, x, dxx);
                }
            }
            if (wd) {
                store_wsum(v.dot_dx_x_out + row, dxx, lane);
            }
        }
    }
    if (do_dg) {
        __syncthreads();
        for (int c = tid; c < smem_w; c += kG4RmsThreads) {
            float sum = s_dg[c];
            if (fast) {
#pragma unroll
                for (int w = 1; w < kG4RmsWarps; ++w) {
                    sum += s_dg[w * cfg.width + c];
                }
            }
            atomic_add_nz(v.dgamma + c, sum);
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
__device__ void gelu_g4_impl(GeluErffConfig cfg, GeluBf16G4Views v, [[maybe_unused]] float4* s_db) {
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row0 = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int row_stride = static_cast<int>(gridDim.y * blockDim.y);
    if (gelu_f4(cfg, v, kBwd)) {
        const int w4 = cfg.width >> 2;
        const bool active = (col < w4);
        [[maybe_unused]] float4 db = f4_zero();
        if (active) {
            const auto* b4 = reinterpret_cast<const float4*>(v.bias);
            const float4 bv = (cfg.has_bias && b4 != nullptr) ? b4[col] : f4_zero();
            const auto w4_sz = static_cast<Sz>(w4), col4 = static_cast<Sz>(col);
            auto* o4 = reinterpret_cast<float4*>(v.y_f32_out);
            uint2* yb4 = is_al(v.y_bf16_out, 7U) ? reinterpret_cast<uint2*>(v.y_bf16_out) : nullptr;
            for (int row = row0; row < cfg.rows; row += row_stride) {
                const Sz idx = static_cast<Sz>(row) * w4_sz + col4;
                const float4 x = f4_add(ld_p4(v.x_in, v.x_bf16_in, idx), bv);
                float4 out;
                if constexpr (!kBwd) {
                    if (v.pre_out != nullptr) {
                        reinterpret_cast<float4*>(v.pre_out)[idx] = x;
                    }
                    if (v.pre_bf16_out != nullptr) {
                        reinterpret_cast<uint2*>(v.pre_bf16_out)[idx] = f4u2(x);
                    }
                    out = {gelu_f(x.x), gelu_f(x.y), gelu_f(x.z), gelu_f(x.w)};
                } else {
                    const float4 d = ld_p4(v.dy, v.dy_bf16, idx);
                    out = {gelu_b(x.x, d.x), gelu_b(x.y, d.y), gelu_b(x.z, d.z), gelu_b(x.w, d.w)};
                    db = f4_add(db, out);
                }
                if (o4 != nullptr) {
                    o4[idx] = out;
                }
                if (v.y_bf16_out != nullptr) {
                    st_bf_u2(v.y_bf16_out, yb4, idx, f4u2(out));
                }
            }
        }
        if constexpr (kBwd) {
            flush_db<true>(v.dbias, s_db, col, active, db);
        }
        return;
    }
    const bool active = (col < cfg.width);
    [[maybe_unused]] float db_acc = 0.0F;
    if (active) {
        const float b_val = (cfg.has_bias && v.bias != nullptr) ? v.bias[col] : 0.0F;
        const auto w_sz = static_cast<Sz>(cfg.width), col_sz = static_cast<Sz>(col);
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const Sz idx = static_cast<Sz>(row) * w_sz + col_sz;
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
    }
    if constexpr (kBwd) {
        flush_db<false>(v.dbias, s_db, col, active, make_float4(db_acc, 0.0F, 0.0F, 0.0F));
    }
}

__global__ __launch_bounds__(256, 4) void v71_gelu_erff_fwd_bf16_g4_kernel(
    GeluErffConfig cfg,
    GeluBf16G4Views v
) {
    gelu_g4_impl<false>(cfg, v, nullptr);
}

__global__ __launch_bounds__(256, 4) void v71_gelu_erff_bwd_bf16_g4_kernel(
    GeluErffConfig cfg,
    GeluBf16G4Views v
) {
    __shared__ float4 s_db[256];
    gelu_g4_impl<true>(cfg, v, s_db);
}

unsigned int rms_g4_blocks(int rows, int min_cap, int mult) noexcept {
    const int rb = (rows + kG4RmsWarps - 1) / kG4RmsWarps;
    return static_cast<unsigned int>(std::min(rb, std::max(min_cap, query_cur_sm_count() * mult)));
}

Dims2 make_gelu_dims(const GeluErffConfig& c, const GeluBf16G4Views& v, bool b) noexcept {
    const int xe = gelu_f4(c, v, b) ? (c.width >> 2) : c.width;
    const int max_ctas = std::max(256, query_cur_sm_count() * 4);
    const unsigned int bx = (xe <= 32)        ? 32U
        : (xe <= 64)                          ? 64U
        : (xe <= 128)                         ? 128U
        : ((xe % 256) != 0 && (xe % 32) == 0) ? (((xe % 64) == 0) ? 64U : 32U)
                                              : 256U;
    const dim3 block(bx, 256U / bx, 1U);
    const unsigned int gx = (static_cast<unsigned int>(xe) + bx - 1U) / bx;
    const unsigned int rb = (static_cast<unsigned int>(c.rows) + block.y - 1U) / block.y;
    const unsigned int max_gy = std::max(1U, static_cast<unsigned int>(max_ctas) / gx);
    return {dim3(gx, std::min(rb, max_gy)), block};
}

bool g4_prep(int r, int w, bool ok, const char* m) {
    if (r <= 0) {
        return false;
    }
    if (w <= 0 || !ok) {
        throw std::invalid_argument(m);
    }
    return true;
}

}  // namespace

void launch_v71_rmsnorm_fwd_bf16_g4(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4FwdViews& v,
    cudaStream_t s
) {
    const bool ok = (v.x_in || v.x_bf16_in) && (v.y_f32_out || v.y_bf16_out);
    if (!g4_prep(cfg.rows, cfg.width, ok, "rmsnorm_fwd_g4")) {
        return;
    }
    const unsigned int grid = rms_g4_blocks(cfg.rows, 1, 6);
    const bool f8 = v.x_bf16_in && (cfg.width <= kFastRmsWidth) && ((cfg.width & 7) == 0) &&
        is_al(v.x_bf16_in, 15U) && is_al(v.y_f32_out, 15U) && is_al(v.gamma, 15U);
    if (f8) {
        v71_rmsnorm_fwd_bf16_g4_kernel<true><<<grid, kG4RmsThreads, 0U, s>>>(cfg, v);
    } else {
        v71_rmsnorm_fwd_bf16_g4_kernel<false><<<grid, kG4RmsThreads, 0U, s>>>(cfg, v);
    }
}

void launch_v71_rmsnorm_bwd_bf16_g4(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4BwdViews& v,
    cudaStream_t s
) {
    const bool ok = (v.x_in || v.x_bf16_in) && (v.dy || v.dy_bf16_in);
    if (!g4_prep(cfg.rows, cfg.width, ok, "rmsnorm_bwd_g4")) {
        return;
    }
    const unsigned int grid = rms_g4_blocks(cfg.rows, 256, 6);
    const bool f8 = v.x_bf16_in && v.dy_bf16_in && (cfg.width <= kFastRmsWidth) &&
        ((cfg.width & 7) == 0) && is_al(v.x_bf16_in, 15U) && is_al(v.dy_bf16_in, 15U) &&
        is_al(v.dx_f32, 15U);
    if (f8) {
        v71_rmsnorm_bwd_bf16_g4_kernel<true><<<grid, kG4RmsThreads, 0U, s>>>(cfg, v);
    } else {
        v71_rmsnorm_bwd_bf16_g4_kernel<false><<<grid, kG4RmsThreads, 0U, s>>>(cfg, v);
    }
}

void launch_v71_gelu_erff_fwd_bf16_g4(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t s
) {
    const bool ok = (v.x_in || v.x_bf16_in) && (v.y_f32_out || v.y_bf16_out);
    if (!g4_prep(cfg.rows, cfg.width, ok, "gelu_fwd_g4")) {
        return;
    }
    const auto [g, b] = make_gelu_dims(cfg, v, false);
    v71_gelu_erff_fwd_bf16_g4_kernel<<<g, b, 0U, s>>>(cfg, v);
}

void launch_v71_gelu_erff_bwd_bf16_g4(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t s
) {
    const bool ok = (v.x_in || v.x_bf16_in) && (v.dy || v.dy_bf16);
    if (!g4_prep(cfg.rows, cfg.width, ok, "gelu_bwd_g4")) {
        return;
    }
    const auto [g, b] = make_gelu_dims(cfg, v, true);
    v71_gelu_erff_bwd_bf16_g4_kernel<<<g, b, 0U, s>>>(cfg, v);
}

}  // namespace hydra3::v71::kernels
