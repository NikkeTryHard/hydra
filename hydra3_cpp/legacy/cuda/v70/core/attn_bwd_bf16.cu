#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/attn_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

using namespace detail;

// Register-resident BF16 attention backward pass built on PTX mma.sync.m16n8k16,
// ldmatrix, stmatrix, and coalesced 16-byte global stores.
// - Three warps (96 threads) for S = 39. Staging P and dS sequentially into one
//   aliased 4.5 KiB buffer and aliasing sdo over dead sk keeps static SMEM at
//   10.875 KiB (11.875 KiB total on sm_120), raising occupancy from six to eight
//   CTAs per SM (+33.3%).
// - Zero-byte XOR swizzling eliminates SMEM bank conflicts across ldmatrix,
//   stmatrix, and uint4 output staging.
// - Reads interleaved QKV [B, S, 3, H, D], dO [B, S, H, D], and LSE [B, H, S],
//   and writes dQKV [B, S, 3, H, D] via coalesced 16-byte uint4 stores.
template <int D, int S, bool kAccBias, bool kFp8Out = false, bool kGated = false>
__global__ void
__launch_bounds__(((S + 15) / 16) * 32, (D == 32 && !kGated) ? 8 : 4) attn_bwd_qkv_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ qkv_bias,
    const __nv_bfloat16* __restrict__ dout,
    const float* __restrict__ gate_probs,
    const float* __restrict__ lse,
    void* __restrict__ dqkv_raw,
    float* __restrict__ dqkv_bias_grad_f32,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    float* __restrict__ dz_out,
    float* __restrict__ d_b_gate_f32,
    int heads,
    float scale
) {
    constexpr int kWarps = (S + 15) / 16;  // 3 for S=39
    constexpr int kPad = kWarps * 16;  // 48
    constexpr int kNTiles = (S + 7) / 8;  // 5 (cols 0..39)
    constexpr int kKSteps = D / 16;  // 2 for D=32, 4 for D=64
    constexpr int kPSteps = kPad / 16;  // 3 for S=39
    constexpr int kOTiles = D / 8;  // 4 for D=32, 8 for D=64
    constexpr int kVecCols = D / 8;  // 4 or 8
    constexpr int kOutU4Fp8 = D / 16;  // 2 for D=32, 4 for D=64
    constexpr int kSwizShift = (D == 32) ? 1 : 0;
    constexpr int kSwizMask = kVecCols - 1;
    constexpr float kLog2e = 1.4426950408889634f;
    static_assert((D == 32 || D == 64) && kNTiles <= 6, "geometry check");

    auto swiz_d = [](int r, int c) -> int {
        return c ^ ((r >> kSwizShift) & kSwizMask);
    };
    auto swiz_p = [](int r, int t) -> int {
        return t ^ ((r >> 2) & 1);
    };

    struct alignas(128) AttnBwdSmem {
        __nv_bfloat16 sq[kPad * D];

        union {
            __nv_bfloat16 sk[kPad * D];
            __nv_bfloat16 sdo[kPad * D];
            std::uint8_t out_u8[kPad * D];
        } s1;

        union {
            __nv_bfloat16 sv[kPad * D];
            __nv_bfloat16 sp[kPad * kPad];
            __nv_bfloat16 sds[kPad * kPad];
            __nv_bfloat16 out_bf16[kPad * D];
            std::uint8_t out_u8[kPad * D];
        } s2;

        float sb[kAccBias ? kWarps : 1][kAccBias ? D : 1];
        float s_dbg[kGated ? kWarps : 1];
    };

    __shared__ AttnBwdSmem smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_row = lane >> 2;  // 0..7
    const int g_col = lane & 3;  // 0..3
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / heads;
    const int h = bh - b * heads;
    const int width = heads * D;
    const int width_vec = heads * kVecCols;
    const int h_vec = h * kVecCols;

    const std::size_t qkv_batch_elems = static_cast<std::size_t>(b) * static_cast<std::size_t>(S) *
        static_cast<std::size_t>(3 * width);
    const auto* qkv_v = reinterpret_cast<const uint4*>(qkv + qkv_batch_elems);
    const auto* bias_v = reinterpret_cast<const uint4*>(qkv_bias);
    const auto* do_v = reinterpret_cast<const uint4*>(dout) +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(S) *
            static_cast<std::size_t>(width_vec) +
        static_cast<std::size_t>(h_vec);
    auto* sq_v = reinterpret_cast<uint4*>(smem.sq);
    auto* sk_v = reinterpret_cast<uint4*>(smem.s1.sk);
    auto* sv_v = reinterpret_cast<uint4*>(smem.s2.sv);
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);

    // 1. Load Q, K, V into XOR-swizzled SMEM via 16B uint4 transactions.
    for (int i = tid; i < kPad * kVecCols; i += kWarps * 32) {
        const int r = i / kVecCols;
        const int c = i & (kVecCols - 1);
        const int dst_i = r * kVecCols + swiz_d(r, c);
        if (r < S) {
            const std::size_t base =
                static_cast<std::size_t>(r) * static_cast<std::size_t>(3 * width_vec) +
                static_cast<std::size_t>(h_vec + c);
            uint4 qv = qkv_v[base];
            uint4 kv = qkv_v[base + static_cast<std::size_t>(width_vec)];
            uint4 vv = qkv_v[base + static_cast<std::size_t>(2 * width_vec)];
            if (bias_v != nullptr) {
                qv = add_bf16x8_u4(qv, bias_v[static_cast<std::size_t>(h_vec + c)]);
                kv = add_bf16x8_u4(kv, bias_v[static_cast<std::size_t>(width_vec + h_vec + c)]);
                vv = add_bf16x8_u4(vv, bias_v[static_cast<std::size_t>(2 * width_vec + h_vec + c)]);
            }
            sq_v[dst_i] = qv;
            sk_v[dst_i] = kv;
            sv_v[dst_i] = vv;
        } else {
            sq_v[dst_i] = zero4;
            sk_v[dst_i] = zero4;
            sv_v[dst_i] = zero4;
        }
    }
    __syncthreads();  // Barrier 1: Q, K, V ready

    const int q_base_r = warp * 16;
    const int r0 = q_base_r + g_row;
    const int r1 = r0 + 8;
    const std::size_t lse_base = static_cast<std::size_t>(bh) * static_cast<std::size_t>(S);
    const float lse0_log2 =
        (r0 < S) ? (lse[lse_base + static_cast<std::size_t>(r0)] * kLog2e) : 0.0f;
    const float lse1_log2 =
        (r1 < S) ? (lse[lse_base + static_cast<std::size_t>(r1)] * kLog2e) : 0.0f;
    const float scale_log2e = scale * kLog2e;

    // 2. Phase A, where the warp owns query rows r0 and r1: multiply Q by K
    //    transpose using ldmatrix.x4 / ldmatrix.x2 and compute P via hardware exp2f.
    std::uint32_t fa[kKSteps][4];
    const int q_ld_r = q_base_r + (lane & 15);
    const int q_ld_c_off = lane >> 4;
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        const int qc = kk * 2 + q_ld_c_off;
        ldmatrix_x4(
            fa[kk][0],
            fa[kk][1],
            fa[kk][2],
            fa[kk][3],
            smem.sq + q_ld_r * D + swiz_d(q_ld_r, qc) * 8
        );
    }

    float p_reg[kNTiles][4];
    const int k_ld_r_off = lane & 7;
    const int k_ld_c_off = (lane >> 3) & 1;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        p_reg[t][0] = 0.0f;
        p_reg[t][1] = 0.0f;
        p_reg[t][2] = 0.0f;
        p_reg[t][3] = 0.0f;
        const int kr = t * 8 + k_ld_r_off;
#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
            std::uint32_t b0, b1;
            const int kc = kk * 2 + k_ld_c_off;
            ldmatrix_x2(b0, b1, smem.s1.sk + kr * D + swiz_d(kr, kc) * 8);
            mma_m16n8k16_bf16(
                p_reg[t][0],
                p_reg[t][1],
                p_reg[t][2],
                p_reg[t][3],
                fa[kk][0],
                fa[kk][1],
                fa[kk][2],
                fa[kk][3],
                b0,
                b1
            );
        }
        const int col0 = t * 8 + g_col * 2;
        const int col1 = col0 + 1;
        if (t < 4) {
            p_reg[t][0] = (r0 < S) ? fast_exp2f(p_reg[t][0] * scale_log2e - lse0_log2) : 0.0f;
            p_reg[t][1] = (r0 < S) ? fast_exp2f(p_reg[t][1] * scale_log2e - lse0_log2) : 0.0f;
            p_reg[t][2] = (r1 < S) ? fast_exp2f(p_reg[t][2] * scale_log2e - lse1_log2) : 0.0f;
            p_reg[t][3] = (r1 < S) ? fast_exp2f(p_reg[t][3] * scale_log2e - lse1_log2) : 0.0f;
        } else {
            p_reg[t][0] =
                (r0 < S && col0 < S) ? fast_exp2f(p_reg[t][0] * scale_log2e - lse0_log2) : 0.0f;
            p_reg[t][1] =
                (r0 < S && col1 < S) ? fast_exp2f(p_reg[t][1] * scale_log2e - lse0_log2) : 0.0f;
            p_reg[t][2] =
                (r1 < S && col0 < S) ? fast_exp2f(p_reg[t][2] * scale_log2e - lse1_log2) : 0.0f;
            p_reg[t][3] =
                (r1 < S && col1 < S) ? fast_exp2f(p_reg[t][3] * scale_log2e - lse1_log2) : 0.0f;
        }
    }

    // 3. Load this warp's 16 rows of dO via coalesced 16B uint4 transactions +
    //    quad transpose into fa, then multiply dO by V transpose via ldmatrix.x2.
#pragma unroll
    for (int half = 0; half < D / 32; ++half) {
        const int vc = half * 4 + g_col;
        uint4 dv0 = (r0 < S)
            ? do_v
                  [static_cast<std::size_t>(r0) * static_cast<std::size_t>(width_vec) +
                   static_cast<std::size_t>(vc)]
            : zero4;
        uint4 dv1 = (r1 < S)
            ? do_v
                  [static_cast<std::size_t>(r1) * static_cast<std::size_t>(width_vec) +
                   static_cast<std::size_t>(vc)]
            : zero4;
        transpose_4x4_u32_quad(g_col, dv0.x, dv0.y, dv0.z, dv0.w);
        transpose_4x4_u32_quad(g_col, dv1.x, dv1.y, dv1.z, dv1.w);
        fa[half * 2 + 0][0] = dv0.x;
        fa[half * 2 + 0][1] = dv1.x;
        fa[half * 2 + 0][2] = dv0.y;
        fa[half * 2 + 0][3] = dv1.y;
        fa[half * 2 + 1][0] = dv0.z;
        fa[half * 2 + 1][1] = dv1.z;
        fa[half * 2 + 1][2] = dv0.w;
        fa[half * 2 + 1][3] = dv1.w;
    }

    float dp_reg[kNTiles][4];
    float dot0 = 0.0f;
    float dot1 = 0.0f;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        dp_reg[t][0] = 0.0f;
        dp_reg[t][1] = 0.0f;
        dp_reg[t][2] = 0.0f;
        dp_reg[t][3] = 0.0f;
        const int vr = t * 8 + k_ld_r_off;
#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
            std::uint32_t b0, b1;
            const int vc = kk * 2 + k_ld_c_off;
            ldmatrix_x2(b0, b1, smem.s2.sv + vr * D + swiz_d(vr, vc) * 8);
            mma_m16n8k16_bf16(
                dp_reg[t][0],
                dp_reg[t][1],
                dp_reg[t][2],
                dp_reg[t][3],
                fa[kk][0],
                fa[kk][1],
                fa[kk][2],
                fa[kk][3],
                b0,
                b1
            );
        }
        dot0 += p_reg[t][0] * dp_reg[t][0] + p_reg[t][1] * dp_reg[t][1];
        dot1 += p_reg[t][2] * dp_reg[t][2] + p_reg[t][3] * dp_reg[t][3];
    }
    dot0 += __shfl_xor_sync(kFullMask, dot0, 1);
    dot0 += __shfl_xor_sync(kFullMask, dot0, 2);
    dot1 += __shfl_xor_sync(kFullMask, dot1, 1);
    dot1 += __shfl_xor_sync(kFullMask, dot1, 2);

    if constexpr (kGated) {
        const std::size_t g_batch =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(S * heads);
        const float g0 =
            (r0 < S) ? gate_probs[g_batch + static_cast<std::size_t>(r0 * heads + h)] : 0.0f;
        const float g1 =
            (r1 < S) ? gate_probs[g_batch + static_cast<std::size_t>(r1 * heads + h)] : 0.0f;
        float dbg_local = 0.0f;
        if (g_col == 0) {
            if (r0 < S) {
                const float dz0 = dot0 * g0 * (1.0f - g0);
                if (dz_out != nullptr) {
                    dz_out[g_batch + static_cast<std::size_t>(r0 * heads + h)] = dz0;
                }
                dbg_local += dz0;
            }
            if (r1 < S) {
                const float dz1 = dot1 * g1 * (1.0f - g1);
                if (dz_out != nullptr) {
                    dz_out[g_batch + static_cast<std::size_t>(r1 * heads + h)] = dz1;
                }
                dbg_local += dz1;
            }
        }
        dbg_local += __shfl_xor_sync(kFullMask, dbg_local, 4);
        dbg_local += __shfl_xor_sync(kFullMask, dbg_local, 8);
        dbg_local += __shfl_xor_sync(kFullMask, dbg_local, 16);
        if (lane == 0) {
            smem.s_dbg[warp] = dbg_local;
        }
#pragma unroll
        for (int t = 0; t < kNTiles; ++t) {
            p_reg[t][0] *= g0;
            p_reg[t][1] *= g0;
            p_reg[t][2] *= g1;
            p_reg[t][3] *= g1;
        }
    } else {
        (void)gate_probs;
        (void)dz_out;
        (void)d_b_gate_f32;
    }

    // 4. Pack P into pa[kPSteps][4] and dS into dsa[kPSteps][4] in registers.
    //    When kFp8Out is enabled, keep dS unscaled here and fold `scale` into the
    //    dQ/dK FP8 quantization factor and bias flush (saves 20 FMULs per warp).
    std::uint32_t pa[kPSteps][4];
    std::uint32_t dsa[kPSteps][4];
    auto pack_ds = [&](float p0, float dp0, float p1, float dp1, float row_dot) -> std::uint32_t {
        if constexpr (kFp8Out) {
            return pack_bf16x2(p0 * (dp0 - row_dot), p1 * (dp1 - row_dot));
        } else {
            return pack_bf16x2(p0 * (dp0 - row_dot) * scale, p1 * (dp1 - row_dot) * scale);
        }
    };
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int t0 = kk * 2;
        const int t1 = kk * 2 + 1;
        pa[kk][0] = pack_bf16x2(p_reg[t0][0], p_reg[t0][1]);
        pa[kk][1] = pack_bf16x2(p_reg[t0][2], p_reg[t0][3]);
        dsa[kk][0] = pack_ds(p_reg[t0][0], dp_reg[t0][0], p_reg[t0][1], dp_reg[t0][1], dot0);
        dsa[kk][1] = pack_ds(p_reg[t0][2], dp_reg[t0][2], p_reg[t0][3], dp_reg[t0][3], dot1);
        if (t1 < kNTiles) {
            pa[kk][2] = pack_bf16x2(p_reg[t1][0], p_reg[t1][1]);
            pa[kk][3] = pack_bf16x2(p_reg[t1][2], p_reg[t1][3]);
            dsa[kk][2] = pack_ds(p_reg[t1][0], dp_reg[t1][0], p_reg[t1][1], dp_reg[t1][1], dot0);
            dsa[kk][3] = pack_ds(p_reg[t1][2], dp_reg[t1][2], p_reg[t1][3], dp_reg[t1][3], dot1);
        } else {
            pa[kk][2] = 0U;
            pa[kk][3] = 0U;
            dsa[kk][2] = 0U;
            dsa[kk][3] = 0U;
        }
    }

    auto acc_comp_bias = [&](int col, float o0, float o1, float o2, float o3) {
        if constexpr (kAccBias) {
            // Padded rows r >= S have zero P and dS rows, so o0..o3 are already 0.0f.
            float ve = o0 + o2;
            float vo = o1 + o3;
            ve += __shfl_xor_sync(kFullMask, ve, 4);
            ve += __shfl_xor_sync(kFullMask, ve, 8);
            ve += __shfl_xor_sync(kFullMask, ve, 16);
            vo += __shfl_xor_sync(kFullMask, vo, 4);
            vo += __shfl_xor_sync(kFullMask, vo, 8);
            vo += __shfl_xor_sync(kFullMask, vo, 16);
            if (g_row == 0) {
                smem.sb[warp][col] = ve;
                smem.sb[warp][col + 1] = vo;
            }
        } else {
            (void)col;
            (void)o0;
            (void)o1;
            (void)o2;
            (void)o3;
        }
    };
    auto flush_comp_bias = [&](int comp, float comp_scale) {
        if constexpr (kAccBias) {
            if (tid < D) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    tot += smem.sb[w][tid];
                }
                const float val = tot * comp_scale;
                const float val_odd = __shfl_xor_sync(kFullMask, val, 1);
                if ((tid & 1) == 0) {
                    red_global_add_v2_f32_attn(
                        &dqkv_bias_grad_f32[comp * width + h * D + tid],
                        val,
                        val_odd
                    );
                }
            }
        } else {
            (void)comp;
            (void)comp_scale;
        }
    };

    const std::size_t dqkv_base_off = qkv_batch_elems + static_cast<std::size_t>(h * D);
    const float inv_scale = kFp8Out ? *d_inv_scale : 0.0f;
    const float inv_scale_s = inv_scale * scale;
    float local_max = 0.0f;
    float local_max_s = 0.0f;

    auto stage_tile =
        [&](void* smem_stage, int tj, float o0, float o1, float o2, float o3, bool apply_scale) {
            if constexpr (kFp8Out) {
                const float m01 = fmaxf(fabsf(o0), fabsf(o1));
                const float m23 = fmaxf(fabsf(o2), fabsf(o3));
                if (apply_scale) {
                    local_max_s = fmaxf(local_max_s, fmaxf(m01, m23));
                } else {
                    local_max = fmaxf(local_max, fmaxf(m01, m23));
                }
                const float q_inv = apply_scale ? inv_scale_s : inv_scale;
                const std::uint32_t p01 =
                    static_cast<std::uint32_t>(pack_fp8x2_e5m2(o0 * q_inv, o1 * q_inv));
                const std::uint32_t p23 =
                    static_cast<std::uint32_t>(pack_fp8x2_e5m2(o2 * q_inv, o3 * q_inv));
                const std::uint32_t peer01 = __shfl_xor_sync(kFullMask, p01, 1);
                const std::uint32_t peer23 = __shfl_xor_sync(kFullMask, p23, 1);
                if ((lane & 1) == 0) {
                    auto* s_u8 = static_cast<std::uint8_t*>(smem_stage);
                    const int c_byte = tj * 8 + g_col * 2;
                    const int ch = c_byte >> 4;
                    const int in_ch = c_byte & 15;
                    *reinterpret_cast<std::uint32_t*>(
                        s_u8 + r0 * D + swiz_fp8_d<D>(r0, ch) * 16 + in_ch
                    ) = p01 | (peer01 << 16U);
                    *reinterpret_cast<std::uint32_t*>(
                        s_u8 + r1 * D + swiz_fp8_d<D>(r1, ch) * 16 + in_ch
                    ) = p23 | (peer23 << 16U);
                }
            } else {
                (void)apply_scale;
                auto* s_bf16 = static_cast<__nv_bfloat16*>(smem_stage);
                *reinterpret_cast<std::uint32_t*>(
                    s_bf16 + r0 * D + swiz_d(r0, tj) * 8 + g_col * 2
                ) = pack_bf16x2(o0, o1);
                *reinterpret_cast<std::uint32_t*>(
                    s_bf16 + r1 * D + swiz_d(r1, tj) * 8 + g_col * 2
                ) = pack_bf16x2(o2, o3);
            }
        };

    auto store_staged_comp = [&](const void* smem_stage, int comp) {
        __syncwarp();
        const std::size_t comp_off =
            dqkv_base_off + static_cast<std::size_t>(comp) * static_cast<std::size_t>(width);
        const std::size_t row_stride = static_cast<std::size_t>(3 * width);
        if constexpr (kFp8Out) {
            const auto* s_u8 = static_cast<const std::uint8_t*>(smem_stage);
            auto* dst_u8 = static_cast<std::uint8_t*>(dqkv_raw) + comp_off;
#pragma unroll
            for (int idx = lane; idx < 16 * kOutU4Fp8; idx += 32) {
                const int r = q_base_r + (idx / kOutU4Fp8);
                const int ch = idx & (kOutU4Fp8 - 1);
                if (r < S) {
                    const uint4 v =
                        *reinterpret_cast<const uint4*>(s_u8 + r * D + swiz_fp8_d<D>(r, ch) * 16);
                    *reinterpret_cast<uint4*>(
                        dst_u8 + static_cast<std::size_t>(r) * row_stride +
                        static_cast<std::size_t>(ch * 16)
                    ) = v;
                }
            }
        } else {
            const auto* s_bf16 = static_cast<const __nv_bfloat16*>(smem_stage);
            auto* dst_bf16 = static_cast<__nv_bfloat16*>(dqkv_raw) + comp_off;
#pragma unroll
            for (int idx = lane; idx < 16 * kVecCols; idx += 32) {
                const int r = q_base_r + (idx / kVecCols);
                const int c = idx & (kVecCols - 1);
                if (r < S) {
                    const uint4 v =
                        *reinterpret_cast<const uint4*>(s_bf16 + r * D + swiz_d(r, c) * 8);
                    *reinterpret_cast<uint4*>(
                        dst_bf16 + static_cast<std::size_t>(r) * row_stride +
                        static_cast<std::size_t>(c * 8)
                    ) = v;
                }
            }
        }
    };

    // Wait for all warps to finish reading sv before reusing s2 for dQ staging.
    __syncthreads();  // Barrier 2: sv dead, s_dbg ready

    if constexpr (kGated) {
        if (tid == 0 && d_b_gate_f32 != nullptr) {
            float dbg_tot = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                dbg_tot += smem.s_dbg[w];
            }
            if (dbg_tot != 0.0f) {
                atomicAdd(&d_b_gate_f32[h], dbg_tot);
            }
        }
    }

    // 5. Multiply dS by K straight from dsa registers, stage dQ into s2, and
    //    write coalesced 16B stores to dqkv, component 0.
    const int ld_row = lane & 15;
    auto run_bf16_bwd_comp = [&](const __nv_bfloat16* s_b,
                                 void* s_stage,
                                 const std::uint32_t (&a_frags)[kPSteps][4],
                                 int comp,
                                 bool apply_scale) {
#pragma unroll
        for (int tj = 0; tj < kOTiles; ++tj) {
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
            for (int kk = 0; kk < kPSteps; ++kk) {
                std::uint32_t b0, b1;
                const int br = kk * 16 + ld_row;
                ldmatrix_x2_trans(b0, b1, s_b + br * D + swiz_d(br, tj) * 8);
                mma_m16n8k16_bf16(
                    o0,
                    o1,
                    o2,
                    o3,
                    a_frags[kk][0],
                    a_frags[kk][1],
                    a_frags[kk][2],
                    a_frags[kk][3],
                    b0,
                    b1
                );
            }
            stage_tile(s_stage, tj, o0, o1, o2, o3, apply_scale);
            acc_comp_bias(tj * 8 + g_col * 2, o0, o1, o2, o3);
        }
        store_staged_comp(s_stage, comp);
    };
    run_bf16_bwd_comp(smem.s1.sk, smem.s2.out_bf16, dsa, 0, true);

    __syncthreads();  // Barrier 3: sk, s2 dQ stage, and sb finished
    flush_comp_bias(0, kFp8Out ? scale : 1.0f);

    // Load dO into s1 (over dead sk) and stage P into s2 via stmatrix.x4.
    auto* sdo_v = reinterpret_cast<uint4*>(smem.s1.sdo);
    for (int i = tid; i < kPad * kVecCols; i += kWarps * 32) {
        const int r = i / kVecCols;
        const int c = i & (kVecCols - 1);
        const int dst_i = r * kVecCols + swiz_d(r, c);
        sdo_v[dst_i] = (r < S)
            ? do_v
                  [static_cast<std::size_t>(r) * static_cast<std::size_t>(width_vec) +
                   static_cast<std::size_t>(c)]
            : zero4;
    }
    const int st_r = q_base_r + (lane & 15);
    const int st_t_off = lane >> 4;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int st_t = kk * 2 + st_t_off;
        stmatrix_x4(
            smem.s2.sp + st_r * kPad + swiz_p(st_r, st_t) * 8,
            pa[kk][0],
            pa[kk][1],
            pa[kk][2],
            pa[kk][3]
        );
    }

    __syncthreads();  // Barrier 4: sdo and sp ready

    // 6. Phase B, where the warp owns key and value rows r0 and r1: load P
    //    transpose via ldmatrix.x4.trans into pa, multiply by dO, and write dV.
    const int tr_r = ((lane & 16) >> 1) + (lane & 7);
    const int tr_t = warp * 2 + ((lane & 8) >> 3);
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int sr = kk * 16 + tr_r;
        ldmatrix_x4_trans(
            pa[kk][0],
            pa[kk][1],
            pa[kk][2],
            pa[kk][3],
            smem.s2.sp + sr * kPad + swiz_p(sr, tr_t) * 8
        );
    }
    __syncthreads();  // Barrier 5: sp read complete; s2 free for dV staging
    run_bf16_bwd_comp(smem.s1.sdo, smem.s2.out_bf16, pa, 2, false);

    __syncthreads();  // Barrier 6: sdo, s2 dV stage, and sb finished
    flush_comp_bias(2, 1.0f);

    // Stage dS into s2 via stmatrix.x4 (s1 is now free for dK output staging).
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int st_t = kk * 2 + st_t_off;
        stmatrix_x4(
            smem.s2.sds + st_r * kPad + swiz_p(st_r, st_t) * 8,
            dsa[kk][0],
            dsa[kk][1],
            dsa[kk][2],
            dsa[kk][3]
        );
    }
    __syncthreads();  // Barrier 7: sds ready

    // 7. Multiply dS transpose by Q and write dK via s1 staging, component 1.
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int sr = kk * 16 + tr_r;
        ldmatrix_x4_trans(
            dsa[kk][0],
            dsa[kk][1],
            dsa[kk][2],
            dsa[kk][3],
            smem.s2.sds + sr * kPad + swiz_p(sr, tr_t) * 8
        );
    }
    run_bf16_bwd_comp(smem.sq, smem.s1.sdo, dsa, 1, true);
    if constexpr (kAccBias) {
        __syncthreads();
        flush_comp_bias(1, kFp8Out ? scale : 1.0f);
    } else {
        (void)dqkv_bias_grad_f32;
    }
    if constexpr (kFp8Out) {
        if (d_amax_cur != nullptr) {
            local_max = fmaxf(local_max, local_max_s * scale);
            local_max = warp_max_attn(local_max);
            if (lane == 0) {
                atomic_max_amax_u32(d_amax_cur, local_max);
            }
        }
    } else {
        (void)inv_scale;
        (void)inv_scale_s;
        (void)local_max;
        (void)local_max_s;
        (void)d_amax_cur;
    }
}

template <int D, bool kAccBias, bool kFp8Out, bool kGated>
void dispatch_attn_bwd_bf16_kernel(
    unsigned int grid,
    cudaStream_t stream,
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* qkv_bias,
    const __nv_bfloat16* dout,
    const float* gate_probs,
    const float* lse,
    void* dqkv_raw,
    float* dqkv_bias_grad_f32,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    float* dz_out,
    float* d_b_gate_f32,
    int heads,
    float scale
) {
    attn_bwd_qkv_bf16_kernel<D, 39, kAccBias, kFp8Out, kGated><<<grid, 96, 0, stream>>>(
        qkv,
        qkv_bias,
        dout,
        kGated ? gate_probs : nullptr,
        lse,
        dqkv_raw,
        kAccBias ? dqkv_bias_grad_f32 : nullptr,
        kFp8Out ? d_inv_scale : nullptr,
        kFp8Out ? d_amax_cur : nullptr,
        kGated ? dz_out : nullptr,
        kGated ? d_b_gate_f32 : nullptr,
        heads,
        scale
    );
}

template <bool kFp8Out, bool kGated>
void launch_attn_bwd_qkv_bf16_dispatch(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* dout,
    const float* gate_probs,
    const float* lse,
    void* dqkv_raw,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    float* dz_out,
    float* d_b_gate_f32,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    float* dqkv_bias_grad_f32,
    const __nv_bfloat16* qkv_bias
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int grid = static_cast<unsigned int>(batch * heads);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const bool acc_bias = (dqkv_bias_grad_f32 != nullptr);
    using Fn = void (*)(
        unsigned int,
        cudaStream_t,
        const __nv_bfloat16*,
        const __nv_bfloat16*,
        const __nv_bfloat16*,
        const float*,
        const float*,
        void*,
        float*,
        const float*,
        std::uint32_t*,
        float*,
        float*,
        int,
        float
    );
    Fn fn = nullptr;
    if (seq_len == 39 && head_dim == 32) {
        fn = acc_bias ? &dispatch_attn_bwd_bf16_kernel<32, true, kFp8Out, kGated>
                      : &dispatch_attn_bwd_bf16_kernel<32, false, kFp8Out, kGated>;
    } else if (seq_len == 39 && head_dim == 64) {
        fn = acc_bias ? &dispatch_attn_bwd_bf16_kernel<64, true, kFp8Out, kGated>
                      : &dispatch_attn_bwd_bf16_kernel<64, false, kFp8Out, kGated>;
    } else {
        throw std::invalid_argument(
            kFp8Out ? "Unsupported FP8 attention backward geometry"
                    : "Unsupported BF16 attention backward geometry"
        );
    }
    fn(grid,
       stream,
       qkv,
       qkv_bias,
       dout,
       gate_probs,
       lse,
       dqkv_raw,
       dqkv_bias_grad_f32,
       d_inv_scale,
       d_amax_cur,
       dz_out,
       d_b_gate_f32,
       heads,
       scale);
}

}  // namespace

void launch_attn_bwd_qkv_bf16(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* dout,
    const float* lse,
    __nv_bfloat16* dqkv,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    float* dqkv_bias_grad_f32,
    const __nv_bfloat16* qkv_bias
) {
    launch_attn_bwd_qkv_bf16_dispatch<false, false>(
        qkv,
        dout,
        nullptr,
        lse,
        dqkv,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        batch,
        seq_len,
        heads,
        head_dim,
        stream,
        dqkv_bias_grad_f32,
        qkv_bias
    );
}

void launch_attn_bwd_qkv_bf16_g1_to_fp8_e5m2(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* d_y_bf16,
    const float* gate_probs,
    const float* lse,
    std::uint8_t* dqkv_fp8,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    float* dz_out,
    float* d_b_gate_f32,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    float* dqkv_bias_grad_f32,
    const __nv_bfloat16* qkv_bias
) {
    if (gate_probs != nullptr) {
        launch_attn_bwd_qkv_bf16_dispatch<true, true>(
            qkv,
            d_y_bf16,
            gate_probs,
            lse,
            dqkv_fp8,
            d_inv_scale,
            d_amax_cur,
            dz_out,
            d_b_gate_f32,
            batch,
            seq_len,
            heads,
            head_dim,
            stream,
            dqkv_bias_grad_f32,
            qkv_bias
        );
    } else {
        launch_attn_bwd_qkv_bf16_dispatch<true, false>(
            qkv,
            d_y_bf16,
            nullptr,
            lse,
            dqkv_fp8,
            d_inv_scale,
            d_amax_cur,
            nullptr,
            nullptr,
            batch,
            seq_len,
            heads,
            head_dim,
            stream,
            dqkv_bias_grad_f32,
            qkv_bias
        );
    }
}

void launch_attn_bwd_qkv_bf16_to_fp8_e5m2(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* dout,
    const float* lse,
    std::uint8_t* dqkv_fp8,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    float* dqkv_bias_grad_f32,
    const __nv_bfloat16* qkv_bias
) {
    launch_attn_bwd_qkv_bf16_g1_to_fp8_e5m2(
        qkv,
        dout,
        nullptr,
        lse,
        dqkv_fp8,
        d_inv_scale,
        d_amax_cur,
        nullptr,
        nullptr,
        batch,
        seq_len,
        heads,
        head_dim,
        stream,
        dqkv_bias_grad_f32,
        qkv_bias
    );
}

}  // namespace hydra3::kernels
