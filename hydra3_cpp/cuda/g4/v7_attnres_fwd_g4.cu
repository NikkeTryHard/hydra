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
#include "hydra3/kernels/g4/v7_attnres_g4.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

struct F16 {
    float v[16]{};
};

__device__ __forceinline__ Bf16x8 ldg_bf16x8(const __nv_bfloat16* p) {
    return unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(p)));
}

template <int kStageCount>
struct FwdSrcSmem {
    std::uint32_t buf[4U][static_cast<std::size_t>(kStageCount)][8U][32U];
};

template <>
struct FwdSrcSmem<0> {
    std::uint32_t dummy;
};

template <int kBase>
__device__ __forceinline__ void bf16x8_to_f16(const Bf16x8& vec, F16& r) {
    const float2 f0 = __bfloat1622float2(vec.v0), f1 = __bfloat1622float2(vec.v1);
    const float2 f2 = __bfloat1622float2(vec.v2), f3 = __bfloat1622float2(vec.v3);
    r.v[kBase + 0] = f0.x;
    r.v[kBase + 1] = f0.y;
    r.v[kBase + 2] = f1.x;
    r.v[kBase + 3] = f1.y;
    r.v[kBase + 4] = f2.x;
    r.v[kBase + 5] = f2.y;
    r.v[kBase + 6] = f3.x;
    r.v[kBase + 7] = f3.y;
}

template <int kBase>
__device__ __forceinline__ void fma_bf16x8_to_f16(const Bf16x8& vec, float ak, F16& r) {
    const float2 f0 = __bfloat1622float2(vec.v0), f1 = __bfloat1622float2(vec.v1);
    const float2 f2 = __bfloat1622float2(vec.v2), f3 = __bfloat1622float2(vec.v3);
    r.v[kBase + 0] = fmaf(ak, f0.x, r.v[kBase + 0]);
    r.v[kBase + 1] = fmaf(ak, f0.y, r.v[kBase + 1]);
    r.v[kBase + 2] = fmaf(ak, f1.x, r.v[kBase + 2]);
    r.v[kBase + 3] = fmaf(ak, f1.y, r.v[kBase + 3]);
    r.v[kBase + 4] = fmaf(ak, f2.x, r.v[kBase + 4]);
    r.v[kBase + 5] = fmaf(ak, f2.y, r.v[kBase + 5]);
    r.v[kBase + 6] = fmaf(ak, f3.x, r.v[kBase + 6]);
    r.v[kBase + 7] = fmaf(ak, f3.y, r.v[kBase + 7]);
}

__device__ __forceinline__ void fma_bf16x16_to_f16(const Bf16x16& vec, float ak, F16& r) {
    fma_bf16x8_to_f16<0>(vec.lo, ak, r);
    fma_bf16x8_to_f16<8>(vec.hi, ak, r);
}

__device__ __forceinline__ void round_bf16_f16(F16& r, __nv_bfloat16* opt_out) {
    Bf16x16 b{};
    b.lo = round_f8_to_bf16x8(r.v[0], r.v[1], r.v[2], r.v[3], r.v[4], r.v[5], r.v[6], r.v[7]);
    b.hi = round_f8_to_bf16x8(r.v[8], r.v[9], r.v[10], r.v[11], r.v[12], r.v[13], r.v[14], r.v[15]);
    if (opt_out != nullptr) {
        store_bf16x16_evict_last(opt_out, b);
    }
}

template <bool kL2Cache>
__device__ __forceinline__ Bf16x16 load_ar_bf16(const __nv_bfloat16* p) {
    return kL2Cache ? load_bf16x16_evict_last(p) : load_bf16x16_stream(p);
}

template <bool kL2Cache>
__device__ __forceinline__ void store_ar_bf16(__nv_bfloat16* p, const Bf16x16& v) {
    if constexpr (kL2Cache) {
        store_bf16x16_evict_last(p, v);
    } else {
        store_bf16x16_stream(p, v);
    }
}

__device__ __forceinline__ Bf16x8 compute_delta_bf16x8_vals(
    const Bf16x8& xi,
    const Bf16x8& xm,
    const Bf16x8& ff,
    const Bf16x8& pin,
    float xi_sign,
    const Bf16x8& bias_v
) {
    auto pair = [xi_sign](
                    __nv_bfloat162 a2,
                    __nv_bfloat162 b2,
                    __nv_bfloat162 c2,
                    __nv_bfloat162 d2,
                    __nv_bfloat162 e2
                ) {
        const float2 af = __bfloat1622float2(a2), bf = __bfloat1622float2(b2);
        const float2 cf = __bfloat1622float2(c2), df = __bfloat1622float2(d2);
        const float2 ef = __bfloat1622float2(e2);
        return __floats2bfloat162_rn(
            df.x + fmaf(xi_sign, af.x, bf.x) + cf.x + ef.x,
            df.y + fmaf(xi_sign, af.y, bf.y) + cf.y + ef.y
        );
    };
    return {
        pair(xi.v0, xm.v0, ff.v0, pin.v0, bias_v.v0),
        pair(xi.v1, xm.v1, ff.v1, pin.v1, bias_v.v1),
        pair(xi.v2, xm.v2, ff.v2, pin.v2, bias_v.v2),
        pair(xi.v3, xm.v3, ff.v3, pin.v3, bias_v.v3)
    };
}

template <bool kL2Cache>
__device__ __forceinline__ Bf16x16
compute_delta_lane_w512_g4(const AttnResDeltaFwdLnG4Params& a, std::size_t row_col, int col) {
    const float xi_sign = (a.x_in != nullptr) ? ((a.x_mid != nullptr) ? -1.0f : 1.0f) : 0.0f;
    const Bf16x16 xi = (a.x_in != nullptr) ? load_ar_bf16<kL2Cache>(a.x_in + row_col) : Bf16x16{};
    const Bf16x16 xm = (a.x_mid != nullptr) ? load_ar_bf16<kL2Cache>(a.x_mid + row_col) : Bf16x16{};
    Bf16x16 ff = load_ar_bf16<kL2Cache>(a.ff2_out + row_col);
    const Bf16x16 pin =
        (a.partial_in != nullptr) ? load_ar_bf16<kL2Cache>(a.partial_in + row_col) : Bf16x16{};
    const Bf16x8 b0 = (a.ff2_bias != nullptr) ? ldg_bf16x8(a.ff2_bias + col) : Bf16x8{};
    const Bf16x8 b1 = (a.ff2_bias != nullptr) ? ldg_bf16x8(a.ff2_bias + col + 8) : Bf16x8{};
    ff.lo = compute_delta_bf16x8_vals(xi.lo, xm.lo, ff.lo, pin.lo, xi_sign, b0);
    ff.hi = compute_delta_bf16x8_vals(xi.hi, xm.hi, ff.hi, pin.hi, xi_sign, b1);
    if (a.delta_dst != nullptr) {
        store_ar_bf16<kL2Cache>(a.delta_dst + row_col, ff);
    }
    return ff;
}

__device__ __forceinline__ float dot4_u2(float4 v, std::uint32_t u0, std::uint32_t u1, float acc) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
    return fmaf(v.x, f0.x, fmaf(v.y, f0.y, fmaf(v.z, f1.x, fmaf(v.w, f1.y, acc))));
}

__device__ __forceinline__ void emit_delta_g1_gate_512_h8(
    const F16& r,
    const AttnResDeltaFwdLnG4Params& a,
    int row,
    int col,
    int lane
) {
    const float4 v0 = make_float4(r.v[0], r.v[1], r.v[2], r.v[3]);
    const float4 v1 = make_float4(r.v[4], r.v[5], r.v[6], r.v[7]);
    const float4 v2 = make_float4(r.v[8], r.v[9], r.v[10], r.v[11]);
    const float4 v3 = make_float4(r.v[12], r.v[13], r.v[14], r.v[15]);
#pragma unroll 1
    for (int h = 0; h < 8; ++h) {
        const auto* wp = reinterpret_cast<const uint4*>(
            a.g1_w_gate + static_cast<std::size_t>(h) * 512U + static_cast<std::size_t>(col)
        );
        const uint4 w0 = __ldg(wp);
        const uint4 w1 = __ldg(wp + 1);
        float dot = dot4_u2(v0, w0.x, w0.y, 0.0f);
        dot = dot4_u2(v1, w0.z, w0.w, dot);
        dot = dot4_u2(v2, w1.x, w1.y, dot);
        dot = warp_sum(dot4_u2(v3, w1.z, w1.w, dot));
        if (lane == 0) {
            const float bv =
                (a.g1_b_gate != nullptr) ? __bfloat162float(__ldg(a.g1_b_gate + h)) : 0.0f;
            a.g1_gate_probs_out[static_cast<std::size_t>(row) * 8U + static_cast<std::size_t>(h)] =
                1.0f / (1.0f + expf(-(dot + bv)));
        }
    }
}

template <int kBase>
__device__ __forceinline__ void ln_half_f16(
    const F16& r,
    const Bf16x8& gm,
    const Bf16x8& bt,
    float m,
    float rs,
    float (&y)[8]
) {
    const float2 g0 = __bfloat1622float2(gm.v0), b0 = __bfloat1622float2(bt.v0);
    const float2 g1 = __bfloat1622float2(gm.v1), b1 = __bfloat1622float2(bt.v1);
    const float2 g2 = __bfloat1622float2(gm.v2), b2 = __bfloat1622float2(bt.v2);
    const float2 g3 = __bfloat1622float2(gm.v3), b3 = __bfloat1622float2(bt.v3);
    y[0] = fmaf((r.v[kBase + 0] - m) * rs, g0.x, b0.x);
    y[1] = fmaf((r.v[kBase + 1] - m) * rs, g0.y, b0.y);
    y[2] = fmaf((r.v[kBase + 2] - m) * rs, g1.x, b1.x);
    y[3] = fmaf((r.v[kBase + 3] - m) * rs, g1.y, b1.y);
    y[4] = fmaf((r.v[kBase + 4] - m) * rs, g2.x, b2.x);
    y[5] = fmaf((r.v[kBase + 5] - m) * rs, g2.y, b2.y);
    y[6] = fmaf((r.v[kBase + 6] - m) * rs, g3.x, b3.x);
    y[7] = fmaf((r.v[kBase + 7] - m) * rs, g3.y, b3.y);
}

template <bool kFp8Out>
__device__ __forceinline__ void emit_ln_16_g4(
    const F16& r,
    const AttnResDeltaFwdLnG4Params& a,
    std::size_t row_col,
    int col,
    float m,
    float rs,
    [[maybe_unused]] float inv_scale,
    [[maybe_unused]] float& local_max
) {
    [[maybe_unused]] uint2 fp8_v[2]{};
    [[maybe_unused]] Bf16x16 out{};
    unroll_k<0, 2>([&](auto ch) {
        const Bf16x8 gm =
            (a.ln_gamma != nullptr) ? ldg_bf16x8(a.ln_gamma + col + ch.value * 8) : Bf16x8{};
        const Bf16x8 bt =
            (a.ln_beta != nullptr) ? ldg_bf16x8(a.ln_beta + col + ch.value * 8) : Bf16x8{};
        float y[8];
        ln_half_f16<ch.value * 8>(r, gm, bt, m, rs, y);
        if constexpr (kFp8Out) {
            fp8_v[ch.value] =
                pack_fp8x8_e4m3(inv_scale, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
            local_max = fmaxf(local_max, max_abs8(y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]));
        } else {
            Bf16x8& dst = (ch.value == 0) ? out.lo : out.hi;
            dst = {
                __floats2bfloat162_rn(y[0], y[1]),
                __floats2bfloat162_rn(y[2], y[3]),
                __floats2bfloat162_rn(y[4], y[5]),
                __floats2bfloat162_rn(y[6], y[7])
            };
        }
    });
    if constexpr (kFp8Out) {
        store_fp8x16_evict_last(a.ln_fp8_out + row_col, fp8_v[0], fp8_v[1]);
    } else {
        store_bf16x16_stream(a.ln_out + row_col, out);
    }
}

constexpr int attnres_fwd_min_blocks(int kN, bool kFp8Out, bool kEmitG1Gate) noexcept {
    return (kN >= 4 && kFp8Out && !kEmitG1Gate) ? 5 : 6;
}

template <int kN, bool kFp8Out, bool kEmitG1Gate, bool kL2Cache>
__global__ __launch_bounds__(
    128,
    attnres_fwd_min_blocks(kN, kFp8Out, kEmitG1Gate)
) void block_attnres_delta_fwd_ln_w512_g4_kernel(AttnResDeltaFwdLnG4Params a, int rows_per_warp) {
    constexpr int kWidth = 512;
    constexpr int kElemsPerLane = 16;
    constexpr float kInvW = 1.0f / static_cast<float>(kWidth);

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int col = lane * kElemsPerLane;
    const int row_start = static_cast<int>(blockIdx.x) * (4 * rows_per_warp) + warp * rows_per_warp;

    constexpr int kStageCount = (kN >= 3) ? (kN - 2) : 0;
    __shared__ std::uint32_t s_q[8U][32U];
    __shared__ FwdSrcSmem<kStageCount> s_src;
    __shared__ const __nv_bfloat16* s_ptrs[5U];
    __shared__ float s_rms_inv[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_alpha[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_max[4U];

    if (tid == 0) {
        unroll_k<0, 5>([&](auto k_tag) {
            s_ptrs[k_tag.value] = a.sources.ptr[k_tag.value];
        });
    }
    if (warp == 0) {
        const Bf16x8 q0 = (a.query != nullptr) ? ldg_bf16x8(a.query + col) : Bf16x8{};
        store_smem_bf16x8(s_q, 0, lane, q0);
        const Bf16x8 q1 = (a.query != nullptr) ? ldg_bf16x8(a.query + col + 8) : Bf16x8{};
        store_smem_bf16x8(s_q, 4, lane, q1);
    }
    __syncthreads();
    pdl_wait();

    const float inv_scale = kFp8Out ? __ldg(a.d_inv_scale) : 0.0f;
    float local_max = 0.0f;

    for (int r_off = 0; r_off < rows_per_warp; ++r_off) {
        const int row = row_start + r_off;
        if (row >= a.rows) {
            break;
        }
        const std::size_t row_col =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth) +
            static_cast<std::size_t>(col);

        const Bf16x16 d_v = compute_delta_lane_w512_g4<kL2Cache>(a, row_col, col);
        F16 r{};

        if constexpr (kN == 1) {
            bf16x8_to_f16<0>(d_v.lo, r);
            bf16x8_to_f16<8>(d_v.hi, r);
            if (a.rms_inv_out != nullptr) {
                float sq_sum = 0.0f;
                unroll_k<0, 16>([&](auto j_tag) {
                    sq_sum += r.v[j_tag.value] * r.v[j_tag.value];
                });
                sq_sum = warp_sum(sq_sum);
                if (lane == 0) {
                    a.rms_inv_out[static_cast<std::size_t>(row) * 5U] =
                        rsqrtf(sq_sum * kInvW + kLnEps);
                }
            }
            if (a.alpha_out != nullptr && lane == 0) {
                a.alpha_out[static_cast<std::size_t>(row) * 5U] = 1.0f;
            }
        } else {
            auto eval_src = [&](int k_idx, const Bf16x16& vec) {
                float sq_sum = 0.0f;
                float qdot = 0.0f;
                score_lane_vec<512>(vec, s_q, lane, sq_sum, qdot);
                sq_sum = warp_sum(sq_sum);
                qdot = warp_sum(qdot);
                if (lane == 0) {
                    const float r_k = rsqrtf(sq_sum * kInvW + kLnEps);
                    s_rms_inv[warp][k_idx] = r_k;
                    s_alpha[warp][k_idx] = qdot * r_k;
                }
            };

            const Bf16x16 v_reg0 = load_ar_bf16<kL2Cache>(a.sources.ptr[0] + row_col);
            eval_src(0, v_reg0);
            if constexpr (kN >= 3) {
#pragma unroll 1
                for (int k_idx = 1; k_idx < kN - 1; ++k_idx) {
                    const Bf16x16 vk = load_ar_bf16<kL2Cache>(s_ptrs[k_idx] + row_col);
                    store_smem_bf16x8(s_src.buf[warp][k_idx - 1], 0, lane, vk.lo);
                    store_smem_bf16x8(s_src.buf[warp][k_idx - 1], 4, lane, vk.hi);
                    eval_src(k_idx, vk);
                }
            }
            eval_src(kN - 1, d_v);
            __syncwarp();

            if (lane == 0) {
                float mx = s_alpha[warp][0];
                for (int k_idx = 1; k_idx < kN; ++k_idx) {
                    mx = fmaxf(mx, s_alpha[warp][k_idx]);
                }
                float se = 0.0f;
                for (int k_idx = 0; k_idx < kN; ++k_idx) {
                    const float e = expf(s_alpha[warp][k_idx] - mx);
                    s_alpha[warp][k_idx] = e;
                    se += e;
                }
                const float inv_se = 1.0f / se;
                for (int k_idx = 0; k_idx < kN; ++k_idx) {
                    s_alpha[warp][k_idx] *= inv_se;
                }
            }
            __syncwarp();

            if (lane < kN) {
                const std::size_t st_idx =
                    static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(lane);
                if (a.alpha_out != nullptr) {
                    a.alpha_out[st_idx] = s_alpha[warp][lane];
                }
                if (a.rms_inv_out != nullptr) {
                    a.rms_inv_out[st_idx] = s_rms_inv[warp][lane];
                }
            }

            fma_bf16x16_to_f16(v_reg0, s_alpha[warp][0], r);
            if constexpr (kN >= 3) {
#pragma unroll 1
                for (int k_idx = 1; k_idx < kN - 1; ++k_idx) {
                    const Bf16x16 vk{
                        load_smem_bf16x8(s_src.buf[warp][k_idx - 1], 0, lane),
                        load_smem_bf16x8(s_src.buf[warp][k_idx - 1], 4, lane)
                    };
                    fma_bf16x16_to_f16(vk, s_alpha[warp][k_idx], r);
                }
            }
            fma_bf16x16_to_f16(d_v, s_alpha[warp][kN - 1], r);
            __syncwarp();
        }

        round_bf16_f16(r, (a.res_out != nullptr) ? (a.res_out + row_col) : nullptr);

        float sum = 0.0f;
        unroll_k<0, 16>([&](auto j_tag) {
            sum += r.v[j_tag.value];
        });
        const float m = warp_sum(sum) * kInvW;

        float var = 0.0f;
        unroll_k<0, 16>([&](auto j_tag) {
            const float diff = r.v[j_tag.value] - m;
            var += diff * diff;
        });
        const float rs = rsqrtf(warp_sum(var) * kInvW + kLnEps);
        if (lane == 0) {
            if (a.ln_mean_out != nullptr) {
                a.ln_mean_out[row] = m;
            }
            if (a.ln_rstd_out != nullptr) {
                a.ln_rstd_out[row] = rs;
            }
        }

        if (r_off + 1 == rows_per_warp || row + 1 >= a.rows) {
            pdl_trigger();
        }
        emit_ln_16_g4<kFp8Out>(r, a, row_col, col, m, rs, inv_scale, local_max);
        if constexpr (kEmitG1Gate) {
            emit_delta_g1_gate_512_h8(r, a, row, col, lane);
        }
    }

    if constexpr (kFp8Out) {
        local_max = warp_max_ln(local_max);
        if (lane == 0) {
            s_max[warp] = local_max;
        }
        __syncthreads();
        if (tid == 0 && a.d_amax_cur != nullptr) {
            const float cta_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
            if (isfinite(cta_max)) {
                const std::uint32_t u = __float_as_uint(cta_max);
                if (u > *a.d_amax_cur) {
                    atomicMax(a.d_amax_cur, u);
                }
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
void reg_fwd_g4_carveout() noexcept {
    const void* fns[8] = {
        reinterpret_cast<const void*>(
            block_attnres_delta_fwd_ln_w512_g4_kernel<kN, false, false, false>
        ),
        reinterpret_cast<const void*>(
            block_attnres_delta_fwd_ln_w512_g4_kernel<kN, false, false, true>
        ),
        reinterpret_cast<const void*>(
            block_attnres_delta_fwd_ln_w512_g4_kernel<kN, false, true, false>
        ),
        reinterpret_cast<const void*>(
            block_attnres_delta_fwd_ln_w512_g4_kernel<kN, false, true, true>
        ),
        reinterpret_cast<const void*>(
            block_attnres_delta_fwd_ln_w512_g4_kernel<kN, true, false, false>
        ),
        reinterpret_cast<const void*>(
            block_attnres_delta_fwd_ln_w512_g4_kernel<kN, true, false, true>
        ),
        reinterpret_cast<const void*>(
            block_attnres_delta_fwd_ln_w512_g4_kernel<kN, true, true, false>
        ),
        reinterpret_cast<const void*>(
            block_attnres_delta_fwd_ln_w512_g4_kernel<kN, true, true, true>
        )
    };
    for (const void* fn : fns) {
        set_preferred_smem_carveout(fn, (kN >= 3) ? 100 : 25);
    }
    if constexpr (kN < 5) {
        reg_fwd_g4_carveout<kN + 1>();
    }
}

void ensure_fwd_g4_carveout(cudaStream_t stream) noexcept {
    static std::atomic<bool> configured{false};
    if (configured.load(std::memory_order_acquire) || attnres_stream_is_capturing(stream)) {
        return;
    }
    static std::once_flag once;
    std::call_once(once, []() {
        reg_fwd_g4_carveout<1>();
        configured.store(true, std::memory_order_release);
    });
}

}  // namespace

bool launch_block_attnres_delta_fwd_ln_w512_g4(
    const AttnResDeltaFwdLnG4Params& p,
    cudaStream_t stream
) {
    if (p.num_sources < 1 || p.num_sources > 5 || p.ff2_out == nullptr) {
        return false;
    }
    const bool want_g1 = (p.g1_gate_probs_out != nullptr);
    const bool fp8_out = (p.ln_fp8_out != nullptr);
    if ((want_g1 && (p.g1_w_gate == nullptr || p.g1_heads != 8 || !ptr_aligned16(p.g1_w_gate))) ||
        (fp8_out && p.d_inv_scale == nullptr) || (!fp8_out && p.ln_out == nullptr)) {
        return false;
    }
    const bool delta_is_last_src =
        (p.delta_dst == nullptr) || (p.sources.ptr[p.num_sources - 1] == p.delta_dst);
    if (!delta_is_last_src) {
        return false;
    }
    bool aligned = ptr_aligned32(p.partial_in) && ptr_aligned32(p.x_in) && ptr_aligned32(p.x_mid) &&
        ptr_aligned32(p.ff2_out) && ptr_aligned16(p.ff2_bias) && ptr_aligned32(p.delta_dst) &&
        ptr_aligned16(p.query) && ptr_aligned32(p.res_out) && ptr_aligned16(p.ln_gamma) &&
        ptr_aligned16(p.ln_beta) && ptr_aligned32(p.ln_out) && ptr_aligned16(p.ln_fp8_out);
    for (int i = 0; i < p.num_sources - 1; ++i) {
        aligned = aligned && p.sources.ptr[i] != nullptr && ptr_aligned32(p.sources.ptr[i]);
    }
    if (!aligned) {
        return false;
    }
    if (p.rows <= 0) {
        return true;
    }

    ensure_fwd_g4_carveout(stream);
    const int rpw = (p.rows >= 9984) ? 2 : 1;
    const bool l2_cache = (p.rows <= 9984);
    const unsigned int rows_per_cta = static_cast<unsigned int>(4 * rpw);
    const unsigned int blocks =
        (static_cast<unsigned int>(p.rows) + rows_per_cta - 1U) / rows_per_cta;
    cudaError_t err = cudaSuccess;
    dispatch_bool(fp8_out, [&](auto fp8_tag) {
        dispatch_bool(want_g1, [&](auto g1_tag) {
            dispatch_bool(l2_cache, [&](auto l2_tag) {
                dispatch_sources(p.num_sources, [&](auto n_tag) {
                    auto* fn = block_attnres_delta_fwd_ln_w512_g4_kernel<
                        n_tag.value,
                        fp8_tag.value,
                        g1_tag.value,
                        l2_tag.value>;
                    err = launch_kernel_pdl(blocks, 128U, 0U, stream, fn, p, rpw);
                });
            });
        });
    });
    return err == cudaSuccess;
}

}  // namespace hydra3::kernels
