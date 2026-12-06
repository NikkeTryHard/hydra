#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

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
#include "hydra3/kernels/g4/v7_attnres_g4.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

template <std::size_t kElems>
struct RegAcc {
    float v[kElems]{};
};

__device__ __forceinline__ Bf16x8 ldg_bf16x8(const __nv_bfloat16* p) {
    return unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(p)));
}

__device__ __forceinline__ void fma8_arr(const Bf16x8& vec, float s, float* out) {
    fma8_from_bf16(vec, s, out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]);
}

__device__ __forceinline__ Bf16x8 pack8_arr(const float* src) {
    return {
        __floats2bfloat162_rn(src[0], src[1]),
        __floats2bfloat162_rn(src[2], src[3]),
        __floats2bfloat162_rn(src[4], src[5]),
        __floats2bfloat162_rn(src[6], src[7])
    };
}

template <int kChunk, typename Vec>
__device__ __forceinline__ auto& half_of(Vec& vec) {
    if constexpr (kChunk == 0) {
        return vec.lo;
    } else {
        return vec.hi;
    }
}

template <int kBase>
__device__ __forceinline__ void fma_bf16x8_to_reg(const Bf16x8& vec, float s, RegAcc<16U>& acc) {
    const float2 f0 = __bfloat1622float2(vec.v0), f1 = __bfloat1622float2(vec.v1);
    const float2 f2 = __bfloat1622float2(vec.v2), f3 = __bfloat1622float2(vec.v3);
    acc.v[kBase + 0] = fmaf(s, f0.x, acc.v[kBase + 0]);
    acc.v[kBase + 1] = fmaf(s, f0.y, acc.v[kBase + 1]);
    acc.v[kBase + 2] = fmaf(s, f1.x, acc.v[kBase + 2]);
    acc.v[kBase + 3] = fmaf(s, f1.y, acc.v[kBase + 3]);
    acc.v[kBase + 4] = fmaf(s, f2.x, acc.v[kBase + 4]);
    acc.v[kBase + 5] = fmaf(s, f2.y, acc.v[kBase + 5]);
    acc.v[kBase + 6] = fmaf(s, f3.x, acc.v[kBase + 6]);
    acc.v[kBase + 7] = fmaf(s, f3.y, acc.v[kBase + 7]);
}

__device__ __forceinline__ void store_fp8x16_evict_last(std::uint8_t* dst, uint2 lo, uint2 hi) {
    __stwb(reinterpret_cast<uint4*>(dst), make_uint4(lo.x, lo.y, hi.x, hi.y));
}

__device__ __forceinline__ void red_global_add_f32_pair(float* dst, int c, float v0, float v1) {
    if (dst == nullptr || (v0 == 0.0f && v1 == 0.0f)) {
        return;
    }
    float* const ptr = dst + c;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 7U) == 0U) {
        asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n"
                     :
                     : "l"(ptr), "f"(v0), "f"(v1)
                     : "memory");
        return;
    }
#endif
    if (v0 != 0.0f) {
        atomicAdd(ptr, v0);
    }
    if (v1 != 0.0f) {
        atomicAdd(ptr + 1, v1);
    }
}

template <bool kEnabled>
struct SmemBg {
    float buf[4U][16U][32U];
};

template <>
struct SmemBg<false> {
    float dummy;
};

constexpr int attnres_bwd_min_blocks(int kN, bool kOverwrite, bool kEmitNext) noexcept {
    return (kN == 1 || (kEmitNext && (kN >= 4 || (kN == 2 && !kOverwrite)))) ? 3 : 4;
}

template <int kN, bool kOverwrite, bool kEmitNext>
__global__ __launch_bounds__(
    128,
    attnres_bwd_min_blocks(kN, kOverwrite, kEmitNext)
) void ln_bwd_attnres_bwd_w512_g4_kernel(LnBwdAttnResBwdG4Params a) {
    constexpr int kWidth = 512;
    constexpr int kElems = 16;
    constexpr float kInvW = 1.0f / static_cast<float>(kWidth);
    constexpr std::size_t kSmemK = static_cast<std::size_t>(kN);

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int col = lane * kElems, row_stride = static_cast<int>(gridDim.x) * 4;

    union WorkSmem {
        std::uint32_t src[4U][kSmemK][8U][32U];
        float ep[4U][16U][33U];
    };

    __shared__ WorkSmem s_work;
    __shared__ SmemBg<kEmitNext> s_bg;
    __shared__ const __nv_bfloat16* s_ptrs[5U];
    __shared__ __nv_bfloat16* ds_ptrs[5U];
    __shared__ float s_a[4U][static_cast<std::size_t>(kN)], s_r[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_s[4U][static_cast<std::size_t>(kN)], s_ds[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_dz[4U][8U], s_max[4U], s_inv_scale;

    if (tid == 0) {
        unroll_k<0, 5>([&](auto k_tag) {
            s_ptrs[k_tag.value] = a.sources.ptr[k_tag.value];
            ds_ptrs[k_tag.value] = a.d_sources_bf16.ptr[k_tag.value];
        });
        s_inv_scale = (kEmitNext && a.next_fp8_e5m2 != nullptr) ? __ldg(a.next_d_inv_scale) : 0.0f;
    }
    if constexpr (kEmitNext) {
        unroll_k<0, 16>([&](auto j_tag) {
            s_bg.buf[warp][j_tag.value][lane] = 0.0f;
        });
    }
    __syncthreads();
    pdl_wait();

    RegAcc<16U> dg{}, db{}, dq{};

    const bool has_gate = (a.gate_dz != nullptr);
    [[maybe_unused]] const bool has_fp8 = kEmitNext && (a.next_fp8_e5m2 != nullptr);
    [[maybe_unused]] const bool has_bgrad = kEmitNext && (a.next_bgrad_f32 != nullptr);
    [[maybe_unused]] float local_max = 0.0f;

#pragma unroll 1
    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < a.rows; row += row_stride) {
        const std::size_t row_col =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth) +
            static_cast<std::size_t>(col);
        if (lane < kN) {
            const std::size_t st =
                static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(lane);
            s_a[warp][lane] = __ldg(a.alpha + st);
            s_r[warp][lane] = __ldg(a.rms_inv + st);
        }
        if (has_gate && lane < a.heads) {
            s_dz[warp][lane] = __ldg(
                a.gate_dz + static_cast<std::size_t>(row) * static_cast<std::size_t>(a.heads) +
                static_cast<std::size_t>(lane)
            );
        }
        __syncwarp();

        // Pass 1: Load each s_k once, accumulate xv and qdot, and stage s_k into s_work.src.
        Bf16x16 xv{};
        {
            float xf[16]{};
#pragma unroll 1
            for (int k_idx = 0; k_idx < kN; ++k_idx) {
                const Bf16x16 vk = load_bf16x16_stream(s_ptrs[k_idx] + row_col);
                store_smem_bf16x8(s_work.src[warp][k_idx], 0, lane, vk.lo);
                store_smem_bf16x8(s_work.src[warp][k_idx], 4, lane, vk.hi);
                const float ak = s_a[warp][k_idx];
                fma8_arr(vk.lo, ak, xf);
                float qdot = dot8(ldg_bf16x8(a.query + col), vk.lo);
                fma8_arr(vk.hi, ak, xf + 8);
                qdot += dot8(ldg_bf16x8(a.query + col + 8), vk.hi);
                qdot = warp_sum(qdot);
                if (lane == 0) {
                    s_s[warp][k_idx] = qdot * s_r[warp][k_idx];
                }
            }
            xv.lo = pack8_arr(xf);
            xv.hi = pack8_arr(xf + 8);
        }

        // Pass 2: LN backward (+ d_res_in + G1 gate_dx), overwriting xv in-place into dy_ar.
        {
            const Bf16x16 dyv = load_bf16x16_stream(a.dy_ln + row_col);
            const float m = __ldg(a.ln_mean + row), rs = __ldg(a.ln_rstd + row);
            float s1 = 0.0f, s2 = 0.0f;
            unroll_k<0, 2>([&](auto ch) {
                const Bf16x8& xh = half_of<ch.value>(xv);
                const Bf16x8& yh = half_of<ch.value>(dyv);
                const Bf16x8 gh = ldg_bf16x8(a.ln_gamma + col + ch.value * 8);
                auto st = [&](auto o_tag, __nv_bfloat162 x2, __nv_bfloat162 y2, __nv_bfloat162 g2) {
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
                st(std::integral_constant<int, 0>{}, xh.v0, yh.v0, gh.v0);
                st(std::integral_constant<int, 2>{}, xh.v1, yh.v1, gh.v1);
                st(std::integral_constant<int, 4>{}, xh.v2, yh.v2, gh.v2);
                st(std::integral_constant<int, 6>{}, xh.v3, yh.v3, gh.v3);
            });
            s1 = warp_sum(s1) * kInvW;
            s2 = warp_sum(s2) * kInvW;

            const bool has_dr = (a.d_res_in != nullptr);
            Bf16x16 dr_in{};
            if (has_dr) {
                dr_in = load_bf16x16_stream(a.d_res_in + row_col);
            }
            unroll_k<0, 2>([&](auto ch) {
                const Bf16x8& xh = half_of<ch.value>(xv);
                const Bf16x8& yh = half_of<ch.value>(dyv);
                const Bf16x8 gh = ldg_bf16x8(a.ln_gamma + col + ch.value * 8);
                const Bf16x8& drh = half_of<ch.value>(dr_in);
                float dx_buf[8];
                auto dp = [&](auto o_tag,
                              __nv_bfloat162 x2,
                              __nv_bfloat162 y2,
                              __nv_bfloat162 g2,
                              __nv_bfloat162 d2) {
                    constexpr int kO = decltype(o_tag)::value;
                    const float2 xf = __bfloat1622float2(x2), yf = __bfloat1622float2(y2);
                    const float2 gf = __bfloat1622float2(g2);
                    dx_buf[kO] = rs * (yf.x * gf.x - s1 - ((xf.x - m) * rs) * s2);
                    dx_buf[kO + 1] = rs * (yf.y * gf.y - s1 - ((xf.y - m) * rs) * s2);
                    if (has_dr) {
                        const float2 df = __bfloat1622float2(d2);
                        dx_buf[kO] += df.x;
                        dx_buf[kO + 1] += df.y;
                    }
                };
                dp(std::integral_constant<int, 0>{}, xh.v0, yh.v0, gh.v0, drh.v0);
                dp(std::integral_constant<int, 2>{}, xh.v1, yh.v1, gh.v1, drh.v1);
                dp(std::integral_constant<int, 4>{}, xh.v2, yh.v2, gh.v2, drh.v2);
                dp(std::integral_constant<int, 6>{}, xh.v3, yh.v3, gh.v3, drh.v3);
                if (has_gate) {
#pragma unroll 1
                    for (int h = 0; h < a.heads; ++h) {
                        const std::size_t wo = static_cast<std::size_t>(h) * 512U +
                            static_cast<std::size_t>(col + ch.value * 8);
                        fma8_arr(ldg_bf16x8(a.w_gate + wo), s_dz[warp][h], dx_buf);
                    }
                }
                half_of<ch.value>(xv) = pack8_arr(dx_buf);
            });
        }
        const Bf16x16& dy_ar = xv;

        // Pass 3: Softmax backward and source gradient emission reading s_k from SMEM.
        auto load_vk_half = [&](int k_idx, auto ch) -> Bf16x8 {
            return load_smem_bf16x8(s_work.src[warp][k_idx], ch.value * 4, lane);
        };

        if constexpr (kN == 1) {
            float da = dot8(dy_ar.lo, load_smem_bf16x8(s_work.src[warp][0], 0, lane));
            da += dot8(dy_ar.hi, load_smem_bf16x8(s_work.src[warp][0], 4, lane));
            da = warp_sum(da);
            if (lane == 0) {
                const float ak = s_a[warp][0];
                s_ds[warp][0] = ak * (da - ak * da);
            }
            __syncwarp();
        } else {
#pragma unroll 1
            for (int k_idx = 0; k_idx < kN; ++k_idx) {
                float da = dot8(dy_ar.lo, load_smem_bf16x8(s_work.src[warp][k_idx], 0, lane));
                da += dot8(dy_ar.hi, load_smem_bf16x8(s_work.src[warp][k_idx], 4, lane));
                da = warp_sum(da);
                if (lane == 0) {
                    s_ds[warp][k_idx] = da;
                }
            }
            __syncwarp();
            if (lane == 0) {
                float dot_a = 0.0f;
                for (int k_idx = 0; k_idx < kN; ++k_idx) {
                    dot_a += s_a[warp][k_idx] * s_ds[warp][k_idx];
                }
                for (int k_idx = 0; k_idx < kN; ++k_idx) {
                    s_ds[warp][k_idx] = s_a[warp][k_idx] * (s_ds[warp][k_idx] - dot_a);
                }
            }
            __syncwarp();
        }

        auto emit_src = [&](int k_idx) {
            __nv_bfloat16* const dst = ds_ptrs[k_idx];
            const float rk = s_r[warp][k_idx];
            const float ak = s_a[warp][k_idx];
            const float dr = s_ds[warp][k_idx] * rk;
            if (dst == nullptr) {
                if (dr != 0.0f) {
                    unroll_k<0, 2>([&](auto ch) {
                        fma_bf16x8_to_reg<ch.value * 8>(load_vk_half(k_idx, ch), dr, dq);
                    });
                }
                return;
            }
            const float srw = s_s[warp][k_idx] * rk * kInvW;
            [[maybe_unused]] const bool e_fp8 = kEmitNext && (k_idx == kN - 1) && has_fp8;
            [[maybe_unused]] const bool e_bg = kEmitNext && (k_idx == kN - 1) && has_bgrad;
            [[maybe_unused]] const float inv_sc = s_inv_scale;

            const bool is_last_src = (k_idx == kN - 1);
            Bf16x16 buf{};
            if constexpr (!kOverwrite) {
                buf = is_last_src ? load_bf16x16_evict_last(dst + row_col)
                                  : load_bf16x16_stream(dst + row_col);
            }
            [[maybe_unused]] uint2 fp8_v[2]{};
            unroll_k<0, 2>([&](auto ch) {
                const Bf16x8 vh = load_vk_half(k_idx, ch);
                const Bf16x8 qh = ldg_bf16x8(a.query + col + ch.value * 8);
                const Bf16x8& dh = half_of<ch.value>(dy_ar);
                Bf16x8& bh = half_of<ch.value>(buf);
                [[maybe_unused]] std::uint16_t p0 = 0U, p1 = 0U, p2 = 0U, p3 = 0U;
                auto step = [&](auto i_tag,
                                __nv_bfloat162 d2,
                                __nv_bfloat162 v2,
                                __nv_bfloat162 q2,
                                [[maybe_unused]] __nv_bfloat162 p2_in,
                                [[maybe_unused]] std::uint16_t& fp8_pair) {
                    constexpr int kIdx = ch.value * 8 + 2 * decltype(i_tag)::value;
                    const float2 vf = __bfloat1622float2(v2);
                    if (dr != 0.0f) {
                        dq.v[kIdx] = fmaf(dr, vf.x, dq.v[kIdx]);
                        dq.v[kIdx + 1] = fmaf(dr, vf.y, dq.v[kIdx + 1]);
                    }
                    const float2 df = __bfloat1622float2(d2), qf = __bfloat1622float2(q2);
                    float g0 = ak * df.x + dr * (qf.x - srw * vf.x);
                    float g1 = ak * df.y + dr * (qf.y - srw * vf.y);
                    if constexpr (!kOverwrite) {
                        const float2 pf = __bfloat1622float2(p2_in);
                        g0 += pf.x;
                        g1 += pf.y;
                    }
                    if constexpr (kEmitNext) {
                        if (e_fp8) {
                            fp8_pair = __nv_fp8x2_e5m2(make_float2(g0 * inv_sc, g1 * inv_sc)).__x;
                            local_max = fmaxf(local_max, fmaxf(fabsf(g0), fabsf(g1)));
                        }
                        if (e_bg) {
                            s_bg.buf[warp][kIdx][lane] += g0;
                            s_bg.buf[warp][kIdx + 1][lane] += g1;
                        }
                    }
                    return __floats2bfloat162_rn(g0, g1);
                };
                bh.v0 = step(std::integral_constant<int, 0>{}, dh.v0, vh.v0, qh.v0, bh.v0, p0);
                bh.v1 = step(std::integral_constant<int, 1>{}, dh.v1, vh.v1, qh.v1, bh.v1, p1);
                bh.v2 = step(std::integral_constant<int, 2>{}, dh.v2, vh.v2, qh.v2, bh.v2, p2);
                bh.v3 = step(std::integral_constant<int, 3>{}, dh.v3, vh.v3, qh.v3, bh.v3, p3);
                if constexpr (kEmitNext) {
                    if (e_fp8) {
                        fp8_v[ch.value] = make_uint2(
                            static_cast<std::uint32_t>(p0) |
                                (static_cast<std::uint32_t>(p1) << 16U),
                            static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16U)
                        );
                    }
                }
            });
            if (is_last_src) {
                store_bf16x16_evict_last(dst + row_col, buf);
            } else {
                store_bf16x16_stream(dst + row_col, buf);
            }
            if constexpr (kEmitNext) {
                if (e_fp8) {
                    store_fp8x16_evict_last(a.next_fp8_e5m2 + row_col, fp8_v[0], fp8_v[1]);
                }
            }
        };

        if constexpr (kN == 1) {
            emit_src(0);
        } else {
#pragma unroll 1
            for (int k_idx = 0; k_idx < kN; ++k_idx) {
                emit_src(k_idx);
            }
        }
        __syncwarp();
    }

    if constexpr (kEmitNext) {
        if (has_fp8) {
            local_max = warp_max_ln(local_max);
            if (lane == 0) {
                s_max[warp] = local_max;
            }
        }
    }
    // Barrier before switching s_work from src[] to ep[] and reading s_max[].
    __syncthreads();
    pdl_trigger();

    if constexpr (kEmitNext) {
        if (has_fp8 && tid == 0 && a.next_d_amax_cur != nullptr) {
            const float cm = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
            if (isfinite(cm)) {
                const std::uint32_t u = __float_as_uint(cm);
                if (u > *a.next_d_amax_cur) {
                    atomicMax(a.next_d_amax_cur, u);
                }
            }
        }
    }

    auto flush_reg16 = [&](float* dst_f32, const RegAcc<16U>& acc) {
        if (dst_f32 == nullptr) {
            return;
        }
        unroll_k<0, 16>([&](auto j_tag) {
            s_work.ep[warp][j_tag.value][lane] = acc.v[j_tag.value];
        });
        __syncthreads();
        for (int pair_idx = tid; pair_idx < 256; pair_idx += 128) {
            const int cl = pair_idx >> 3;
            const int j0 = (pair_idx & 7) * 2;
            const int j1 = j0 + 1;
            const float v0 = s_work.ep[0][j0][cl] + s_work.ep[1][j0][cl] + s_work.ep[2][j0][cl] +
                s_work.ep[3][j0][cl];
            const float v1 = s_work.ep[0][j1][cl] + s_work.ep[1][j1][cl] + s_work.ep[2][j1][cl] +
                s_work.ep[3][j1][cl];
            red_global_add_f32_pair(dst_f32, pair_idx * 2, v0, v1);
        }
        __syncthreads();
    };

    flush_reg16(a.d_ln_gamma_f32, dg);
    flush_reg16(a.d_ln_beta_f32, db);
    flush_reg16(a.d_query_f32, dq);
    if constexpr (kEmitNext) {
        if (a.next_bgrad_f32 != nullptr) {
            for (int pair_idx = tid; pair_idx < 256; pair_idx += 128) {
                const int cl = pair_idx >> 3;
                const int j0 = (pair_idx & 7) * 2;
                const int j1 = j0 + 1;
                const float v0 = s_bg.buf[0][j0][cl] + s_bg.buf[1][j0][cl] + s_bg.buf[2][j0][cl] +
                    s_bg.buf[3][j0][cl];
                const float v1 = s_bg.buf[0][j1][cl] + s_bg.buf[1][j1][cl] + s_bg.buf[2][j1][cl] +
                    s_bg.buf[3][j1][cl];
                red_global_add_f32_pair(a.next_bgrad_f32, pair_idx * 2, v0, v1);
            }
        }
    }
}

template <typename Fn>
inline void dispatch_bool(bool flag, Fn&& fn) {
    flag ? fn(std::true_type{}) : fn(std::false_type{});
}

template <int kI = 1, typename Fn>
inline void dispatch_sources(int n, Fn&& fn) {
    if constexpr (kI <= 5) {
        (n == kI || kI == 5) ? fn(std::integral_constant<int, kI>{})
                             : dispatch_sources<kI + 1>(n, fn);
    }
}

template <int kN>
void reg_bwd_g4_carveout() noexcept {
    const void* fns[4] = {
        reinterpret_cast<const void*>(ln_bwd_attnres_bwd_w512_g4_kernel<kN, false, false>),
        reinterpret_cast<const void*>(ln_bwd_attnres_bwd_w512_g4_kernel<kN, false, true>),
        reinterpret_cast<const void*>(ln_bwd_attnres_bwd_w512_g4_kernel<kN, true, false>),
        reinterpret_cast<const void*>(ln_bwd_attnres_bwd_w512_g4_kernel<kN, true, true>)
    };
    for (const void* fn : fns) {
        set_preferred_smem_carveout(fn, 100);
    }
    if constexpr (kN < 5) {
        reg_bwd_g4_carveout<kN + 1>();
    }
}

void ensure_bwd_g4_carveout(cudaStream_t stream) noexcept {
    static std::atomic<bool> configured{false};
    if (configured.load(std::memory_order_acquire) || attnres_stream_is_capturing(stream)) {
        return;
    }
    static std::once_flag once;
    std::call_once(once, []() {
        reg_bwd_g4_carveout<1>();
        configured.store(true, std::memory_order_release);
    });
}

}  // namespace

bool launch_ln_bwd_attnres_bwd_w512_g4(const LnBwdAttnResBwdG4Params& p, cudaStream_t stream) {
    if (p.num_sources < 1 || p.num_sources > 5) {
        return false;
    }
    const bool has_gate = (p.gate_dz != nullptr);
    const bool has_fp8 = (p.next_fp8_e5m2 != nullptr);
    if ((has_gate && (p.w_gate == nullptr || p.heads <= 0 || p.heads > 8)) ||
        (has_fp8 && p.next_d_inv_scale == nullptr) || p.dy_ln == nullptr || p.ln_gamma == nullptr ||
        p.ln_mean == nullptr || p.ln_rstd == nullptr || p.query == nullptr || p.alpha == nullptr ||
        p.rms_inv == nullptr) {
        return false;
    }
    bool aligned = ptr_aligned32(p.dy_ln) && ptr_aligned32(p.d_res_in) &&
        ptr_aligned16(p.ln_gamma) && ptr_aligned16(p.query) && ptr_aligned16(p.next_fp8_e5m2) &&
        (!has_gate || ptr_aligned16(p.w_gate));
    for (int i = 0; i < p.num_sources; ++i) {
        aligned = aligned && p.sources.ptr[i] != nullptr && ptr_aligned32(p.sources.ptr[i]) &&
            ptr_aligned32(p.d_sources_bf16.ptr[i]);
    }
    if (!aligned) {
        return false;
    }
    if (p.rows <= 0) {
        return true;
    }

    ensure_bwd_g4_carveout(stream);
    const bool emit_next = has_fp8 || (p.next_bgrad_f32 != nullptr);
    const unsigned int need = (static_cast<unsigned int>(p.rows) + 3U) / 4U;
    cudaError_t err = cudaSuccess;
    dispatch_bool(p.overwrite, [&](auto ow_flag) {
        dispatch_bool(emit_next, [&](auto next_flag) {
            dispatch_sources(p.num_sources, [&](auto n_tag) {
                const unsigned int cap = query_device_profile().sm_grid(
                    static_cast<unsigned int>(
                        attnres_bwd_min_blocks(n_tag.value, ow_flag.value, next_flag.value)
                    )
                );
                const unsigned int blocks = (need < cap) ? need : cap;
                auto* fn =
                    ln_bwd_attnres_bwd_w512_g4_kernel<n_tag.value, ow_flag.value, next_flag.value>;
                err = launch_kernel_pdl(blocks, 128U, 0U, stream, fn, p);
            });
        });
    });
    return err == cudaSuccess;
}

}  // namespace hydra3::kernels
