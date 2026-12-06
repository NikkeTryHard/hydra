#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "detail/pdl.cuh"
#include "detail/v7_common.cuh"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/v7_ln_g4.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

template <bool kActive, std::size_t kM, std::size_t kN>
struct Smem4 {
    float buf[4U][kM][kN];
};

template <std::size_t kM, std::size_t kN>
struct Smem4<false, kM, kN> {
    float dummy;
};

struct F32x16 {
    float v[16]{};
};

struct LnRowStats {
    float m, rs, s1, s2;
};

struct NormScale {
    float m, rs, inv_s;
};

__device__ __forceinline__ Bf16x8 ldg_bf16x8(const __nv_bfloat16* p) {
    return unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(p)));
}

template <int kChunk, typename Vec>
__device__ __forceinline__ auto& vec_half(Vec& v) {
    if constexpr (kChunk == 0) {
        return v.lo;
    } else {
        return v.hi;
    }
}

__device__ __forceinline__ Bf16x8 add_bf16x8(const Bf16x8& a, const Bf16x8& b) {
    return Bf16x8{
        __hadd2(a.v0, b.v0),
        __hadd2(a.v1, b.v1),
        __hadd2(a.v2, b.v2),
        __hadd2(a.v3, b.v3)
    };
}

__device__ __forceinline__ Bf16x8 pack_bf16x8_arr(const float (&v)[8]) {
    return Bf16x8{
        __floats2bfloat162_rn(v[0], v[1]),
        __floats2bfloat162_rn(v[2], v[3]),
        __floats2bfloat162_rn(v[4], v[5]),
        __floats2bfloat162_rn(v[6], v[7])
    };
}

__device__ __forceinline__ void fma8_arr(const Bf16x8& w, float scale, float (&v)[8]) {
    fma8_from_bf16(w, scale, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ uint2 pack_e5m2_arr(const float (&v)[8], float inv_s, float& lmax) {
    lmax = fmaxf(lmax, max_abs8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]));
    return pack_fp8x8_e5m2(inv_s, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ void store_fp8x16_evict_last(std::uint8_t* dst, uint2 lo, uint2 hi) {
    __stwb(reinterpret_cast<uint4*>(dst), make_uint4(lo.x, lo.y, hi.x, hi.y));
}

__device__ __forceinline__ void atomic_add_f32x2(float* dst, float v0, float v1) {
    if (v0 == 0.0f && v1 == 0.0f) {
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U) {
        asm volatile("red.global.v2.f32.add [%0], {%1, %2};"
                     :
                     : "l"(dst), "f"(v0), "f"(v1)
                     : "memory");
        return;
    }
#endif
    if (v0 != 0.0f) {
        atomicAdd(dst, v0);
    }
    if (v1 != 0.0f) {
        atomicAdd(dst + 1, v1);
    }
}

__device__ __forceinline__ void flush_cta_amax(const float (&sm)[4U], int tid, std::uint32_t* out) {
    if (tid == 0 && out != nullptr) {
        const float cta_max = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        if (isfinite(cta_max)) {
            const std::uint32_t u = __float_as_uint(cta_max);
            if (u > *out) {
                atomicMax(out, u);
            }
        }
    }
}

template <std::size_t kS>
__device__ __forceinline__ void flush_pairs(const float (&sm)[4U][16U][kS], int tid, float* dst) {
    for (int pair = tid; pair < 256; pair += 128) {
        const int c = pair * 2, cl = c >> 4, j0 = c & 15;
        const float v0 = sm[0][j0][cl] + sm[1][j0][cl] + sm[2][j0][cl] + sm[3][j0][cl];
        const float v1 =
            sm[0][j0 + 1][cl] + sm[1][j0 + 1][cl] + sm[2][j0 + 1][cl] + sm[3][j0 + 1][cl];
        atomic_add_f32x2(dst + c, v0, v1);
    }
}

__device__ __forceinline__ void compute_dx8(
    const Bf16x8& x,
    const Bf16x8& y,
    const Bf16x8& g,
    LnRowStats st,
    float (&v)[8]
) {
    auto pair = [&](auto o_tag, __nv_bfloat162 x2, __nv_bfloat162 y2, __nv_bfloat162 g2) {
        constexpr int kO = decltype(o_tag)::value;
        const float2 xf = __bfloat1622float2(x2), yf = __bfloat1622float2(y2);
        const float2 gf = __bfloat1622float2(g2);
        v[kO] = st.rs * (yf.x * gf.x - st.s1 - ((xf.x - st.m) * st.rs) * st.s2);
        v[kO + 1] = st.rs * (yf.y * gf.y - st.s1 - ((xf.y - st.m) * st.rs) * st.s2);
    };
    pair(std::integral_constant<int, 0>{}, x.v0, y.v0, g.v0);
    pair(std::integral_constant<int, 2>{}, x.v1, y.v1, g.v1);
    pair(std::integral_constant<int, 4>{}, x.v2, y.v2, g.v2);
    pair(std::integral_constant<int, 6>{}, x.v3, y.v3, g.v3);
}

__device__ __forceinline__ uint2
emit_fp8_e4m3_8(const float* h, const Bf16x8& gm, const Bf16x8& bt, NormScale ns, float& lmax) {
    float y[8];
    auto pair = [&](auto o_tag, __nv_bfloat162 g2, __nv_bfloat162 b2) {
        constexpr int kO = decltype(o_tag)::value;
        const float2 gf = __bfloat1622float2(g2), bf = __bfloat1622float2(b2);
        y[kO] = fmaf((h[kO] - ns.m) * ns.rs, gf.x, bf.x);
        y[kO + 1] = fmaf((h[kO + 1] - ns.m) * ns.rs, gf.y, bf.y);
    };
    pair(std::integral_constant<int, 0>{}, gm.v0, bt.v0);
    pair(std::integral_constant<int, 2>{}, gm.v1, bt.v1);
    pair(std::integral_constant<int, 4>{}, gm.v2, bt.v2);
    pair(std::integral_constant<int, 6>{}, gm.v3, bt.v3);
    lmax = fmaxf(lmax, max_abs8(y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]));
    return pack_fp8x8_e4m3(ns.inv_s, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
}

template <bool kDualAttnRes, bool kAddDx, bool kHasFp8>
constexpr int ln_bwd_g4_min_blocks() noexcept {
    return (!kDualAttnRes && !kAddDx && kHasFp8) ? 4 : 5;
}

// G4-tuned W=512 LayerNorm backward (128T = 4 rows/CTA, 5 CTAs/SM -> <=96 regs,
// zero spills): per-warp SMEM s_bg, G4 128 MB L2 hints, PDL + red.global.v2.f32.add.
template <
    bool kAddDx,
    bool kHasBiasGrad,
    bool kHasFp8,
    bool kDualAttnRes,
    bool kHasDualResOut,
    bool kFuseGateDx,
    int kFixedHeads = 0>
__global__ __launch_bounds__(
    128,
    ln_bwd_g4_min_blocks<kDualAttnRes, kAddDx, kHasFp8>()
) void ln_bwd_bf16_w512_g4_kernel(LnBwdW512G4Params a) {
    constexpr float kInvW = 1.0f / 512.0f;
    constexpr bool kDualNeedsRes = kDualAttnRes && (kHasDualResOut || kHasBiasGrad || kHasFp8);

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int col = lane * 16, row_stride = static_cast<int>(gridDim.x) * 4;

    __shared__ float s_ep[4U][16U][33U], s_max[4U];
    __shared__ Smem4<kHasBiasGrad, 16U, 32U> s_bg;
    __shared__ Smem4<kFuseGateDx, 1U, 8U> s_dz;

    if constexpr (kHasBiasGrad) {
        unroll_k<0, 16>([&](auto j_tag) {
            s_bg.buf[warp][j_tag.value][lane] = 0.0f;
        });
    }

    F32x16 dg{}, db{};
    pdl_wait();
    [[maybe_unused]] const float inv_scale = kHasFp8 ? *a.d_inv_scale : 0.0f;
    [[maybe_unused]] float local_max = 0.0f;

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < a.rows; row += row_stride) {
        const std::size_t row_col =
            static_cast<std::size_t>(row) * 512U + static_cast<std::size_t>(col);
        const float m = a.mean[row], rs = a.rstd[row];
        if constexpr (kFuseGateDx) {
            const int h_cnt = (kFixedHeads > 0) ? kFixedHeads : a.heads;
            const std::size_t dz_row =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(a.heads);
            __syncwarp();
            if (lane < h_cnt) {
                s_dz.buf[warp][0][lane] = a.gate_dz[dz_row + static_cast<std::size_t>(lane)];
            }
            __syncwarp();
        }

        const Bf16x16 xv = load_bf16x16_stream(a.x + row_col);
        const Bf16x16 yv = load_bf16x16_stream(a.dy + row_col);

        float s1 = 0.0f, s2 = 0.0f;
        unroll_k<0, 2>([&](auto ch) {
            const auto& xh = vec_half<ch.value>(xv);
            const auto& yh = vec_half<ch.value>(yv);
            const Bf16x8 gh = ldg_bf16x8(a.gamma + col + ch.value * 8);
            auto step = [&](auto o_tag, __nv_bfloat162 x2, __nv_bfloat162 y2, __nv_bfloat162 g2) {
                constexpr int kIdx = ch.value * 8 + decltype(o_tag)::value;
                const float2 xf = __bfloat1622float2(x2), yf = __bfloat1622float2(y2);
                const float2 gf = __bfloat1622float2(g2);
                const float x0 = (xf.x - m) * rs, x1 = (xf.y - m) * rs;
                const float d0 = yf.x * gf.x, d1 = yf.y * gf.y;
                s1 += d0 + d1;
                s2 += d0 * x0 + d1 * x1;
                dg.v[kIdx] = fmaf(yf.x, x0, dg.v[kIdx]);
                dg.v[kIdx + 1] = fmaf(yf.y, x1, dg.v[kIdx + 1]);
                db.v[kIdx] += yf.x;
                db.v[kIdx + 1] += yf.y;
            };
            step(std::integral_constant<int, 0>{}, xh.v0, yh.v0, gh.v0);
            step(std::integral_constant<int, 2>{}, xh.v1, yh.v1, gh.v1);
            step(std::integral_constant<int, 4>{}, xh.v2, yh.v2, gh.v2);
            step(std::integral_constant<int, 6>{}, xh.v3, yh.v3, gh.v3);
        });
        const LnRowStats st{m, rs, warp_sum(s1) * kInvW, warp_sum(s2) * kInvW};

        [[maybe_unused]] Bf16x16 extra{};
        if constexpr (kDualNeedsRes) {
            extra = load_bf16x16_stream(a.dual_res_in + row_col);
        } else if constexpr (!kDualAttnRes && kAddDx) {
            extra = load_bf16x16_stream(a.dx_or_dln + row_col);
        }

        Bf16x16 out_main{};
        [[maybe_unused]] Bf16x16 out_u{};
        [[maybe_unused]] uint2 fp8_v[2]{};
        unroll_k<0, 2>([&](auto ch) {
            const auto& xh = vec_half<ch.value>(xv);
            const auto& yh = vec_half<ch.value>(yv);
            const Bf16x8 gh = ldg_bf16x8(a.gamma + col + ch.value * 8);
            [[maybe_unused]] const auto& eh = vec_half<ch.value>(extra);
            float v[8];
            compute_dx8(xh, yh, gh, st, v);

            if constexpr (kDualAttnRes) {
                vec_half<ch.value>(out_main) = pack_bf16x8_arr(v);
                if constexpr (kDualNeedsRes) {
                    fma8_arr(eh, 1.0f, v);
                    if constexpr (kHasDualResOut) {
                        vec_half<ch.value>(out_u) = pack_bf16x8_arr(v);
                    }
                }
            } else {
                if constexpr (kAddDx) {
                    fma8_arr(eh, 1.0f, v);
                }
                if constexpr (kFuseGateDx) {
                    const int h_cnt = (kFixedHeads > 0) ? kFixedHeads : a.heads;
#pragma unroll 1
                    for (int h = 0; h < h_cnt; ++h) {
                        const std::size_t wo = static_cast<std::size_t>(h) * 512U +
                            static_cast<std::size_t>(col + ch.value * 8);
                        fma8_arr(ldg_bf16x8(a.w_gate + wo), s_dz.buf[warp][0][h], v);
                    }
                }
                vec_half<ch.value>(out_main) = pack_bf16x8_arr(v);
            }
            if constexpr (kHasBiasGrad) {
                unroll_k<0, 8>([&](auto k_tag) {
                    s_bg.buf[warp][ch.value * 8 + k_tag.value][lane] += v[k_tag.value];
                });
            }
            if constexpr (kHasFp8) {
                fp8_v[ch.value] = pack_e5m2_arr(v, inv_scale, local_max);
            }
        });
        store_bf16x16_evict_last(a.dx_or_dln + row_col, out_main);
        if constexpr (kDualAttnRes && kHasDualResOut) {
            store_bf16x16_evict_last(a.dual_res_out + row_col, out_u);
        }
        if constexpr (kHasFp8) {
            store_fp8x16_evict_last(a.dx_fp8 + row_col, fp8_v[0], fp8_v[1]);
        }
    }

    if constexpr (kHasFp8) {
        local_max = warp_max_ln(local_max);
        if (lane == 0) {
            s_max[warp] = local_max;
        }
    }
    __syncthreads();
    pdl_trigger();

    auto flush_reg = [&](const F32x16& acc, float* dst_f32) {
        if (dst_f32 == nullptr) {
            return;
        }
        unroll_k<0, 16>([&](auto j_tag) {
            s_ep[warp][j_tag.value][lane] = acc.v[j_tag.value];
        });
        __syncthreads();
        flush_pairs(s_ep, tid, dst_f32);
        __syncthreads();
    };
    flush_reg(dg, a.dgamma_f32);
    flush_reg(db, a.dbeta_f32);
    if constexpr (kHasBiasGrad) {
        if (a.dx_bias_grad_f32 != nullptr) {
            flush_pairs(s_bg.buf, tid, a.dx_bias_grad_f32);
        }
    }
    if constexpr (kHasFp8) {
        flush_cta_amax(s_max, tid, a.d_amax_cur);
    }
}

// G4-tuned persistent W=512 fused Add + LayerNorm -> FP8 E4M3 (128T = 4 rows/CTA,
// 6 CTAs/SM): 256-bit BF16 + 128-bit L2-hot FP8, single unpack, CTA amax, PDL.
__global__ __launch_bounds__(128, 6) void add_ln_fwd_bf16_to_fp8_w512_g4_kernel(
    AddLnFwdFp8W512G4Params a
) {
    constexpr float kInvW = 1.0f / 512.0f;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int col = lane * 16, row_stride = static_cast<int>(gridDim.x) * 4;

    __shared__ float s_max[4U];
    pdl_wait();
    const float inv_scale = *a.d_inv_scale;
    float local_max = 0.0f;

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < a.rows; row += row_stride) {
        const std::size_t row_col =
            static_cast<std::size_t>(row) * 512U + static_cast<std::size_t>(col);
        const Bf16x16 rv = load_bf16x16_evict_last(a.res + row_col);
        Bf16x16 bv = load_bf16x16_stream(a.branch + row_col);
        if (a.branch_bias != nullptr) {
            bv.lo = add_bf16x8(bv.lo, ldg_bf16x8(a.branch_bias + col));
            bv.hi = add_bf16x8(bv.hi, ldg_bf16x8(a.branch_bias + col + 8));
        }
        const Bf16x16 hv{add_bf16x8(rv.lo, bv.lo), add_bf16x8(rv.hi, bv.hi)};
        if (a.res_out != nullptr) {
            store_bf16x16_evict_last(a.res_out + row_col, hv);
        }

        float h[16];
        bf16x8_to_f8(hv.lo, h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        bf16x8_to_f8(hv.hi, h[8], h[9], h[10], h[11], h[12], h[13], h[14], h[15]);
        float sum = 0.0f, var_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            sum += h[i];
        }
        const float mean = warp_sum(sum) * kInvW;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float d = h[i] - mean;
            var_sum = fmaf(d, d, var_sum);
        }
        const float rstd = rsqrtf(warp_sum(var_sum) * kInvW + kLnEps);
        if (lane == 0) {
            if (a.mean_out != nullptr) {
                a.mean_out[row] = mean;
            }
            if (a.rstd_out != nullptr) {
                a.rstd_out[row] = rstd;
            }
        }

        const NormScale ns{mean, rstd, inv_scale};
        const Bf16x8 g0 = ldg_bf16x8(a.gamma + col), b0 = ldg_bf16x8(a.beta + col);
        const Bf16x8 g1 = ldg_bf16x8(a.gamma + col + 8), b1 = ldg_bf16x8(a.beta + col + 8);
        const uint2 p_lo = emit_fp8_e4m3_8(h, g0, b0, ns, local_max);
        const uint2 p_hi = emit_fp8_e4m3_8(h + 8, g1, b1, ns, local_max);
        store_fp8x16_evict_last(a.ln_out_fp8 + row_col, p_lo, p_hi);
    }

    local_max = warp_max_ln(local_max);
    if (lane == 0) {
        s_max[warp] = local_max;
    }
    __syncthreads();
    pdl_trigger();
    flush_cta_amax(s_max, tid, a.d_amax_cur);
}

// G4-tuned W=512 G1 gate-projection dW (128T = 32x4, 5 CTAs/SM): gridDim.z =
// heads / 4 (64 acc regs/thread), 256-bit L2-hot x_in, red.global.v2.f32.add.
__global__ __launch_bounds__(128, 5) void g1_gate_proj_dw_g4_kernel(G1GateProjDwG4Params a) {
    const int tx = static_cast<int>(threadIdx.x), ty = static_cast<int>(threadIdx.y);
    const int tid = ty * 32 + tx, col = tx * 16, h_base = static_cast<int>(blockIdx.z) * 4;
    const int row_start = static_cast<int>(blockIdx.y) * 4 + ty;
    const int row_stride = static_cast<int>(gridDim.y) * 4;

    F32x16 acc[4]{};
    for (int r = row_start; r < a.rows; r += row_stride) {
        const auto rs = static_cast<std::size_t>(r);
        const float* dz_r =
            a.d_z + rs * static_cast<std::size_t>(a.heads) + static_cast<std::size_t>(h_base);
        const Bf16x16 xv =
            load_bf16x16_evict_last(a.x_in + rs * 512U + static_cast<std::size_t>(col));
        const float z[4] = {__ldg(dz_r), __ldg(dz_r + 1), __ldg(dz_r + 2), __ldg(dz_r + 3)};
        unroll_k<0, 2>([&](auto ch_tag) {
            const auto& xh = vec_half<ch_tag.value>(xv);
            auto accum_p = [&](auto p_tag, __nv_bfloat162 x2) {
                constexpr int kOff = ch_tag.value * 8 + decltype(p_tag)::value * 2;
                const float2 xf = __bfloat1622float2(x2);
                unroll_k<0, 4>([&](auto h_tag) {
                    constexpr int kH = decltype(h_tag)::value;
                    acc[kH].v[kOff] = fmaf(z[kH], xf.x, acc[kH].v[kOff]);
                    acc[kH].v[kOff + 1] = fmaf(z[kH], xf.y, acc[kH].v[kOff + 1]);
                });
            };
            accum_p(std::integral_constant<int, 0>{}, xh.v0);
            accum_p(std::integral_constant<int, 1>{}, xh.v1);
            accum_p(std::integral_constant<int, 2>{}, xh.v2);
            accum_p(std::integral_constant<int, 3>{}, xh.v3);
        });
    }

    __shared__ float s_red[4U][16U][33U];
    unroll_k<0, 4>([&](auto h_tag) {
        constexpr int kH = decltype(h_tag)::value;
        unroll_k<0, 16>([&](auto j_tag) {
            s_red[ty][j_tag.value][tx] = acc[kH].v[j_tag.value];
        });
        __syncthreads();
        flush_pairs(s_red, tid, a.d_w_gate_f32 + static_cast<std::size_t>(h_base + kH) * 512U);
        if constexpr (kH + 1 < 4) {
            __syncthreads();
        }
    });
}

inline unsigned int g4_row4_blocks(int rows, unsigned int mult) noexcept {
    const auto need = (static_cast<unsigned int>(rows) + 3U) / 4U;
    return std::min(need, query_device_profile().sm_grid(mult));
}

struct BwdRunner {
    const LnBwdW512G4Params& p;
    cudaStream_t s;

    template <bool kA, bool kB, bool kC, bool kD, bool kE, bool kF, int kH = 0>
    void run() const {
        auto* fn = ln_bwd_bf16_w512_g4_kernel<kA, kB, kC, kD, kE, kF, kH>;
        static std::atomic<bool> carved{false};
        if (!carved.load(std::memory_order_acquire) && !attnres_stream_is_capturing(s)) {
            static std::once_flag once;
            std::call_once(once, [fn]() {
                set_preferred_smem_carveout(reinterpret_cast<const void*>(fn), 100);
                carved.store(true, std::memory_order_release);
            });
        }
        const unsigned int blocks =
            g4_row4_blocks(p.rows, static_cast<unsigned int>(ln_bwd_g4_min_blocks<kD, kA, kC>()));
        (void)launch_kernel_pdl(blocks, 128U, 0U, s, fn, p);
    }
};

template <typename Fn>
void dispatch_bool(bool flag, Fn&& fn) {
    flag ? fn(std::true_type{}) : fn(std::false_type{});
}

}  // namespace

bool launch_ln_bwd_bf16_w512_g4(const LnBwdW512G4Params& p, cudaStream_t stream) {
    if (p.rows <= 0) {
        return true;
    }
    const bool has_fp8 = (p.dx_fp8 != nullptr), has_bg = (p.dx_bias_grad_f32 != nullptr);
    if (p.dy == nullptr || p.x == nullptr || p.gamma == nullptr || p.mean == nullptr ||
        p.rstd == nullptr || p.dx_or_dln == nullptr || (has_fp8 && p.d_inv_scale == nullptr) ||
        !ptr_aligned32(p.dy) || !ptr_aligned32(p.x) || !ptr_aligned32(p.dx_or_dln) ||
        !ptr_aligned32(p.dual_res_in) || !ptr_aligned32(p.dual_res_out) ||
        !ptr_aligned16(p.gamma) || !ptr_aligned16(p.dx_fp8) || !ptr_aligned16(p.w_gate)) {
        return false;
    }
    const BwdRunner r{p, stream};

    if (p.dual_attnres) {
        const bool has_dro = (p.dual_res_out != nullptr);
        if (p.add_dx || p.gate_dz != nullptr ||
            ((has_dro || has_bg || has_fp8) && p.dual_res_in == nullptr)) {
            return false;
        }
        dispatch_bool(has_bg, [&](auto bg_t) {
            dispatch_bool(has_fp8, [&](auto fp8_t) {
                dispatch_bool(has_dro, [&](auto dro_t) {
                    r.run<false, bg_t.value, fp8_t.value, true, dro_t.value, false>();
                });
            });
        });
        return true;
    }
    if (p.gate_dz != nullptr) {
        if (!p.add_dx || has_bg || has_fp8 || p.w_gate == nullptr || p.heads <= 0 || p.heads > 8) {
            return false;
        }
        dispatch_bool(p.heads == 8, [&](auto h8_t) {
            r.run<true, false, false, false, false, true, h8_t.value ? 8 : 0>();
        });
        return true;
    }
    dispatch_bool(p.add_dx, [&](auto add_t) {
        dispatch_bool(has_bg, [&](auto bg_t) {
            dispatch_bool(has_fp8, [&](auto fp8_t) {
                r.run<add_t.value, bg_t.value, fp8_t.value, false, false, false>();
            });
        });
    });
    return true;
}

bool launch_add_ln_fwd_bf16_to_fp8_w512_g4(const AddLnFwdFp8W512G4Params& p, cudaStream_t stream) {
    if (p.rows <= 0) {
        return true;
    }
    if (p.res == nullptr || p.branch == nullptr || p.gamma == nullptr || p.beta == nullptr ||
        p.ln_out_fp8 == nullptr || p.d_inv_scale == nullptr || !ptr_aligned32(p.res) ||
        !ptr_aligned32(p.branch) || !ptr_aligned32(p.res_out) || !ptr_aligned16(p.branch_bias) ||
        !ptr_aligned16(p.gamma) || !ptr_aligned16(p.beta) || !ptr_aligned16(p.ln_out_fp8)) {
        return false;
    }
    auto* fn = add_ln_fwd_bf16_to_fp8_w512_g4_kernel;
    (void)launch_kernel_pdl(g4_row4_blocks(p.rows, 6U), 128U, 0U, stream, fn, p);
    return true;
}

bool launch_g1_gate_proj_dw_g4(const G1GateProjDwG4Params& p, cudaStream_t stream) {
    if (p.width != 512 || (p.heads != 4 && p.heads != 8) || p.d_z == nullptr || p.x_in == nullptr ||
        p.d_w_gate_f32 == nullptr || !ptr_aligned32(p.x_in)) {
        return false;
    }
    if (p.rows <= 0) {
        return true;
    }
    const int gz = p.heads / 4;
    const int splits =
        std::min((p.rows + 3) / 4, std::max(1, query_device_profile().sm_grid_i(5) / gz));
    const dim3 grid(1U, static_cast<unsigned int>(splits), static_cast<unsigned int>(gz));
    g1_gate_proj_dw_g4_kernel<<<grid, dim3(32U, 4U, 1U), 0U, stream>>>(p);
    return true;
}

}  // namespace hydra3::kernels
