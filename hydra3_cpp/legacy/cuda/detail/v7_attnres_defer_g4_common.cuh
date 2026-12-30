#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "ln_common.cuh"
#include "shared/pdl.cuh"
#include "v7_common.cuh"

namespace hydra3::kernels::detail {

template <bool kPerWarp>
struct BgSmem {
    float buf[kPerWarp ? 4U : 1U][16U][32U];
};

__device__ __forceinline__ void defer_store_smem_bf16x8(
    uint4 (&arr)[2U][32U],
    int half_idx,
    int lane,
    const Bf16x8& v
) {
    uint4 raw{};
    std::memcpy(&raw, &v, sizeof(raw));
    arr[half_idx][lane] = raw;
}

__device__ __forceinline__ Bf16x8
defer_load_smem_bf16x8(const uint4 (&arr)[2U][32U], int half_idx, int lane) {
    const uint4 raw = arr[half_idx][lane];
    Bf16x8 out{};
    std::memcpy(&out, &raw, sizeof(out));
    return out;
}

template <std::size_t kElems>
struct DeferRegAcc {
    float v[kElems]{};
};

__device__ __forceinline__ Bf16x8 defer_ldg_bf16x8(const __nv_bfloat16* p) {
    return unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(p)));
}

__device__ __forceinline__ Bf16x8 defer_pack8_arr(const float* src) {
    return {
        __floats2bfloat162_rn(src[0], src[1]),
        __floats2bfloat162_rn(src[2], src[3]),
        __floats2bfloat162_rn(src[4], src[5]),
        __floats2bfloat162_rn(src[6], src[7])
    };
}

__device__ __forceinline__ void defer_fma8_arr(const Bf16x8& vec, float s, float* out) {
    fma8_from_bf16(vec, s, out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]);
}

__device__ __forceinline__ void defer_fma16_arr(const Bf16x16& vec, float s, float* out) {
    defer_fma8_arr(vec.lo, s, out);
    defer_fma8_arr(vec.hi, s, out + 8);
}

template <int kChunk, typename Vec>
__device__ __forceinline__ auto& defer_half_of(Vec& vec) {
    if constexpr (kChunk == 0) {
        return vec.lo;
    } else {
        return vec.hi;
    }
}

__device__ __forceinline__ void defer_store_fp8x16_evict_last(
    std::uint8_t* dst,
    uint2 lo,
    uint2 hi
) {
    __stwb(reinterpret_cast<uint4*>(dst), make_uint4(lo.x, lo.y, hi.x, hi.y));
}

__device__ __forceinline__ void defer_red_global_add_f32_pair(
    float* dst,
    int c,
    float v0,
    float v1
) {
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

__device__ __forceinline__ void defer_flush_reg16(
    float (&ep)[4U][16U][33U],
    int tid,
    int warp,
    int lane,
    float* dst_f32,
    const DeferRegAcc<16U>& acc
) {
    if (dst_f32 == nullptr) {
        return;
    }
    unroll_k<0, 16>([&](auto j_tag) {
        ep[warp][j_tag.value][lane] = acc.v[j_tag.value];
    });
    __syncthreads();
    for (int pair_idx = tid; pair_idx < 256; pair_idx += 128) {
        const int cl = pair_idx >> 3, j0 = (pair_idx & 7) * 2;
        const float v0 = ep[0][j0][cl] + ep[1][j0][cl] + ep[2][j0][cl] + ep[3][j0][cl];
        const float v1 =
            ep[0][j0 + 1][cl] + ep[1][j0 + 1][cl] + ep[2][j0 + 1][cl] + ep[3][j0 + 1][cl];
        defer_red_global_add_f32_pair(dst_f32, pair_idx * 2, v0, v1);
    }
    __syncthreads();
}

template <bool kPerWarpBg>
__device__ __forceinline__ void defer_finish_bgrad_and_amax(
    const BgSmem<kPerWarpBg>& s_bg,
    float (&s_max)[4U],
    int tid,
    int lane,
    bool has_fp8,
    bool has_bgrad,
    float local_max,
    std::uint32_t* d_amax_cur,
    float* bgrad_f32
) {
    if (has_fp8) {
        local_max = warp_max_ln(local_max);
        if (lane == 0) {
            s_max[tid >> 5] = local_max;
        }
    }
    __syncthreads();
    pdl_trigger();
    if (has_fp8 && tid == 0 && d_amax_cur != nullptr) {
        const float cm = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        if (isfinite(cm)) {
            const std::uint32_t u = __float_as_uint(cm);
            if (u > *d_amax_cur) {
                atomicMax(d_amax_cur, u);
            }
        }
    }
    if (has_bgrad && bgrad_f32 != nullptr) {
        for (int pair_idx = tid; pair_idx < 256; pair_idx += 128) {
            const int cl = pair_idx >> 3, j0 = (pair_idx & 7) * 2;
            if constexpr (kPerWarpBg) {
                const float v0 = s_bg.buf[0][j0][cl] + s_bg.buf[1][j0][cl] + s_bg.buf[2][j0][cl] +
                    s_bg.buf[3][j0][cl];
                const float v1 = s_bg.buf[0][j0 + 1][cl] + s_bg.buf[1][j0 + 1][cl] +
                    s_bg.buf[2][j0 + 1][cl] + s_bg.buf[3][j0 + 1][cl];
                defer_red_global_add_f32_pair(bgrad_f32, pair_idx * 2, v0, v1);
            } else {
                defer_red_global_add_f32_pair(
                    bgrad_f32,
                    pair_idx * 2,
                    s_bg.buf[0][j0][cl],
                    s_bg.buf[0][j0 + 1][cl]
                );
            }
        }
    }
}

template <int kN, int kRowSlots>
__device__ __forceinline__ Bf16x16 defer_stage_sources_and_qdot(
    const __nv_bfloat16* const (&s_ptrs)[5U],
    uint4 (&src_smem)[4U][static_cast<std::size_t>(kRowSlots)][2U][32U],
    const Bf16x8& q0,
    const Bf16x8& q1,
    const float (&s_a)[4U][static_cast<std::size_t>(kN)],
    const float (&s_r)[4U][static_cast<std::size_t>(kN)],
    float (&s_s)[4U][static_cast<std::size_t>(kN)],
    std::size_t rc,
    int warp,
    int lane
) {
    float xf[16]{};
#pragma unroll 1
    for (int k = 0; k < kN; ++k) {
        const Bf16x16 vk = load_bf16x16_stream(s_ptrs[k] + rc);
        defer_store_smem_bf16x8(src_smem[warp][k], 0, lane, vk.lo);
        defer_store_smem_bf16x8(src_smem[warp][k], 1, lane, vk.hi);
        defer_fma16_arr(vk, s_a[warp][k], xf);
        const float qd = warp_sum(dot8(q0, vk.lo) + dot8(q1, vk.hi));
        if (lane == 0) {
            s_s[warp][k] = qd * s_r[warp][k];
        }
    }
    return {defer_pack8_arr(xf), defer_pack8_arr(xf + 8)};
}

__device__ __forceinline__ Bf16x16 defer_compute_ln_bwd_dy_ar(
    const Bf16x16& xv,
    const __nv_bfloat16* dy_ln,
    const __nv_bfloat16* ln_gamma,
    float m,
    float rs,
    const __nv_bfloat16* d_res_in,
    const float (&s_dz_row)[8U],
    const __nv_bfloat16* w_gate,
    int heads,
    std::size_t row_col,
    int col,
    DeferRegAcc<16U>& dg,
    DeferRegAcc<16U>& db
) {
    constexpr float kInvW = 1.0f / 512.0f;
    const Bf16x16 dyv = load_bf16x16_stream(dy_ln + row_col);
    float s1 = 0.0f, s2 = 0.0f;
    unroll_k<0, 2>([&](auto ch) {
        const Bf16x8& xh = defer_half_of<ch.value>(xv);
        const Bf16x8& yh = defer_half_of<ch.value>(dyv);
        const Bf16x8 gh = defer_ldg_bf16x8(ln_gamma + col + ch.value * 8);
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

    const bool has_dr = (d_res_in != nullptr);
    const Bf16x16 dr_in = has_dr ? load_bf16x16_stream(d_res_in + row_col) : Bf16x16{};
    Bf16x16 out{};
    unroll_k<0, 2>([&](auto ch) {
        const Bf16x8& xh = defer_half_of<ch.value>(xv);
        const Bf16x8& yh = defer_half_of<ch.value>(dyv);
        const Bf16x8 gh = defer_ldg_bf16x8(ln_gamma + col + ch.value * 8);
        const Bf16x8& drh = defer_half_of<ch.value>(dr_in);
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
        if (heads > 0) {
#pragma unroll 1
            for (int hd = 0; hd < heads; ++hd) {
                const std::size_t wo = static_cast<std::size_t>(hd) * 512U +
                    static_cast<std::size_t>(col + ch.value * 8);
                defer_fma8_arr(defer_ldg_bf16x8(w_gate + wo), s_dz_row[hd], dx_buf);
            }
        }
        defer_half_of<ch.value>(out) = defer_pack8_arr(dx_buf);
    });
    return out;
}

template <int kN, int kRowSlots>
__device__ __forceinline__ void defer_compute_softmax_bwd(
    const Bf16x16& dy_ar,
    const uint4 (&src_smem)[4U][static_cast<std::size_t>(kRowSlots)][2U][32U],
    const float (&s_a)[4U][static_cast<std::size_t>(kN)],
    float (&s_ds)[4U][static_cast<std::size_t>(kN)],
    int warp,
    int lane
) {
#pragma unroll 1
    for (int k = 0; k < kN; ++k) {
        const Bf16x8 v0 = defer_load_smem_bf16x8(src_smem[warp][k], 0, lane);
        const Bf16x8 v1 = defer_load_smem_bf16x8(src_smem[warp][k], 1, lane);
        const float da = warp_sum(dot8(dy_ar.lo, v0) + dot8(dy_ar.hi, v1));
        if (lane == 0) {
            s_ds[warp][k] = da;
        }
    }
    __syncwarp();
    if (lane == 0) {
        float dot_a = 0.0f;
        for (int k = 0; k < kN; ++k) {
            dot_a += s_a[warp][k] * s_ds[warp][k];
        }
        for (int k = 0; k < kN; ++k) {
            s_ds[warp][k] = s_a[warp][k] * (s_ds[warp][k] - dot_a);
        }
    }
    __syncwarp();
}

template <bool kPerWarpBg>
__device__ __forceinline__ void defer_emit_fp8_e5m2_and_bgrad(
    const float* acc,
    float inv_sc,
    bool has_fp8,
    bool has_bgrad,
    std::uint8_t* fp8_dst,
    std::size_t rc,
    BgSmem<kPerWarpBg>& s_bg,
    int warp,
    int lane,
    float& local_max
) {
    if (has_bgrad) {
        if constexpr (kPerWarpBg) {
            unroll_k<0, 16>([&](auto i_tag) {
                s_bg.buf[warp][i_tag.value][lane] += acc[i_tag.value];
            });
        } else {
            auto add_bg4 = [&](auto base_tag) {
                constexpr int kB = decltype(base_tag)::value;
                atomicAdd(&s_bg.buf[0][kB + 0][lane], acc[kB + 0]);
                atomicAdd(&s_bg.buf[0][kB + 1][lane], acc[kB + 1]);
                atomicAdd(&s_bg.buf[0][kB + 2][lane], acc[kB + 2]);
                atomicAdd(&s_bg.buf[0][kB + 3][lane], acc[kB + 3]);
            };
            if (warp == 0) {
                add_bg4(std::integral_constant<int, 0>{});
                add_bg4(std::integral_constant<int, 4>{});
                add_bg4(std::integral_constant<int, 8>{});
                add_bg4(std::integral_constant<int, 12>{});
            } else if (warp == 1) {
                add_bg4(std::integral_constant<int, 4>{});
                add_bg4(std::integral_constant<int, 8>{});
                add_bg4(std::integral_constant<int, 12>{});
                add_bg4(std::integral_constant<int, 0>{});
            } else if (warp == 2) {
                add_bg4(std::integral_constant<int, 8>{});
                add_bg4(std::integral_constant<int, 12>{});
                add_bg4(std::integral_constant<int, 0>{});
                add_bg4(std::integral_constant<int, 4>{});
            } else {
                add_bg4(std::integral_constant<int, 12>{});
                add_bg4(std::integral_constant<int, 0>{});
                add_bg4(std::integral_constant<int, 4>{});
                add_bg4(std::integral_constant<int, 8>{});
            }
        }
    }
    if (has_fp8) {
        local_max = fmaxf(
            local_max,
            fmaxf(
                max_abs8(acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]),
                max_abs8(acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15])
            )
        );
        const uint2 e0 =
            pack_fp8x8_e5m2(inv_sc, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]);
        const uint2 e1 = pack_fp8x8_e5m2(
            inv_sc,
            acc[8],
            acc[9],
            acc[10],
            acc[11],
            acc[12],
            acc[13],
            acc[14],
            acc[15]
        );
        defer_store_fp8x16_evict_last(fp8_dst + rc, e0, e1);
    }
}

}  // namespace hydra3::kernels::detail
