#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "v8_ptx_guards.cuh"
#define HYDRA3_V8_ATTN_HD __host__ __device__
#else
#define HYDRA3_V8_ATTN_HD
#endif

namespace hydra3::kernels::v8::detail {

inline constexpr int kAttnSeqLen = 39;
inline constexpr int kAttnSeqPad = 48;
inline constexpr int kAttnHeadDim = 64;
inline constexpr int kAttnKvHeads = 12;
inline constexpr int kAttnGraphEdgeTypes = 16;
inline constexpr int kAttnGraphEdgeTypesDirected = 24;
inline constexpr int kAttnWarps = 3;  // ceil(39 / 16) = 3 warps (96 threads)
inline constexpr int kAttnNTiles = 5;  // ceil(39 / 8)  = 5 tiles (cols 0..39)
inline constexpr int kAttnKSteps = 4;  // 64 / 16 = 4
inline constexpr int kAttnPSteps = 3;  // 48 / 16 = 3
inline constexpr int kAttnOTiles = 8;  // 64 / 8  = 8
inline constexpr int kAttnVecCols = 8;  // 64 BF16 / 8 BF16 per uint4 = 8
inline constexpr unsigned int kAttnFullMask = 0xFFFFFFFFU;
inline constexpr float kAttnLog2e = 1.4426950408889634f;
inline constexpr float kAttnLn2 = 0.6931471805599453f;
inline constexpr float kAttnInvSqrtD = 0.125f;  // 1 / sqrt(64)

// Exact verified edge counts for the 16-edge 39x39 Mahjong static graph bias
// (sum = 1,521 = 39 * 39; symmetric across (i, j)).
inline constexpr std::array<int, kAttnGraphEdgeTypes> kExpectedGraphEdgeCounts = {
    39,  // 0:  self_loop
    48,  // 1:  same_suit_adj_rank_1_ryanmen_penchan
    42,  // 2:  same_suit_gap_2_kanchan
    36,  // 3:  same_suit_gap_3_suji_defense
    90,  // 4:  same_suit_gap_ge4_flush_honitsu
    54,  // 5:  cross_suit_same_rank_sanshoku
    96,  // 6:  cross_suit_adj_rank_sanshoku_bridge
    12,  // 7:  cross_suit_terminals_chanta_kokushi (1 vs 9 across suits)
    12,  // 8:  wind_wind_yakuhai_suushii
    6,  // 9:  dragon_dragon_sangen
    108,  // 10: honor_terminal_or_wind_dragon (84 + 24)
    68,  // 11: tile_to_self_seat_34
    204,  // 12: tile_to_opp_seats_35_37
    68,  // 13: tile_to_match_token_38
    12,  // 14: seat_to_seat_turn_order_rank
    626,  // 15: seat_to_match_and_other_distant (8 + 324 + 294)
};

// Pure host+device 16-edge classifier over the 39 Hydra Mahjong tokens:
//   0..26  : suited tiles (suit = t / 9 in {0:m, 1:p, 2:s}, rank = t % 9)
//   27..30 : winds (E, S, W, N)
//   31..33 : dragons (White, Green, Red)
//   34     : self seat token
//   35..37 : opponent seat tokens
//   38     : match context token
HYDRA3_V8_ATTN_HD constexpr std::uint8_t graph_edge_type_39x39(int i, int j) noexcept {
    if (i == j) {
        return 0U;
    }
    const bool i_tile = (i < 34);
    const bool j_tile = (j < 34);
    if (i_tile != j_tile) {
        const int other = i_tile ? j : i;
        if (other == 34) {
            return 11U;
        }
        if (other <= 37) {
            return 12U;
        }
        return 13U;
    }
    if (!i_tile) {
        if (i <= 37 && j <= 37) {
            return 14U;
        }
        return 15U;
    }

    const bool i_suited = (i < 27);
    const bool j_suited = (j < 27);
    if (i_suited && j_suited) {
        const int si = i / 9;
        const int sj = j / 9;
        const int ri = i - si * 9;
        const int rj = j - sj * 9;
        const int dr = (ri >= rj) ? (ri - rj) : (rj - ri);
        if (si == sj) {
            if (dr == 1) {
                return 1U;
            }
            if (dr == 2) {
                return 2U;
            }
            if (dr == 3) {
                return 3U;
            }
            return 4U;
        }
        if (dr == 0) {
            return 5U;
        }
        if (dr == 1) {
            return 6U;
        }
        const bool i_term = (ri == 0 || ri == 8);
        const bool j_term = (rj == 0 || rj == 8);
        if (i_term && j_term) {
            return 7U;
        }
        return 15U;
    }

    if (!i_suited && !j_suited) {
        const bool i_wind = (i <= 30);
        const bool j_wind = (j <= 30);
        if (i_wind && j_wind) {
            return 8U;
        }
        if (!i_wind && !j_wind) {
            return 9U;
        }
        return 10U;
    }

    const int suited = i_suited ? i : j;
    const int rank = suited % 9;
    if (rank == 0 || rank == 8) {
        return 10U;
    }
    return 15U;
}

// Pure host+device 24-edge directed, S_3 suit-equivariant 39x39 Mahjong graph edge classifier
// (bit-exact replica of build_edge_type_39x39_directed in hydra3_tpu/config.py).
HYDRA3_V8_ATTN_HD constexpr std::uint8_t graph_edge_type_39x39_directed24(int i, int j) noexcept {
    if (i == j) {
        return 0U;
    }
    if (i < 27 && j < 27) {
        const int si = i / 9;
        const int ri = i - si * 9;
        const int sj = j / 9;
        const int rj = j - sj * 9;
        if (si == sj) {
            const int diff = rj - ri;
            if (diff == 1) {
                return 1U;
            }
            if (diff == -1) {
                return 2U;
            }
            if (diff == 2) {
                return 3U;
            }
            if (diff == -2) {
                return 4U;
            }
            if (diff == 3 || diff == -3) {
                return 5U;
            }
            return 6U;
        }
        if (ri == rj) {
            return 7U;
        }
        const int adr = (ri >= rj) ? (ri - rj) : (rj - ri);
        if (adr == 1) {
            return 8U;
        }
        if ((ri == 0 || ri == 8) && (rj == 0 || rj == 8)) {
            return 9U;
        }
        return 10U;
    }
    if (i >= 27 && i <= 33 && j >= 27 && j <= 33) {
        if (i <= 30 && j <= 30) {
            return 11U;
        }
        if (i >= 31 && j >= 31) {
            return 12U;
        }
        return 13U;
    }
    if (i < 27 && j >= 27 && j <= 33) {
        const int ri = i % 9;
        return (ri == 0 || ri == 8) ? 14U : 16U;
    }
    if (i >= 27 && i <= 33 && j < 27) {
        const int rj = j % 9;
        return (rj == 0 || rj == 8) ? 15U : 16U;
    }
    if (i < 34 && j >= 34) {
        if (j == 34) {
            return 17U;
        }
        if (j <= 37) {
            return 19U;
        }
        return 21U;
    }
    if (i >= 34 && j < 34) {
        if (i == 34) {
            return 18U;
        }
        if (i <= 37) {
            return 20U;
        }
        return 22U;
    }
    return 23U;
}

// Conflict-free XOR swizzle for 48x64 BF16 tiles (8 uint4 chunks per row).
HYDRA3_V8_ATTN_HD constexpr int swiz_d64(int row, int chunk) noexcept {
    return chunk ^ (row & 7);
}

// Conflict-free XOR swizzle for 48x48 BF16 tiles (6 8-BF16 chunks per row).
// Maps {0<->1, 2<->3, 4<->5}, staying strictly within [0, 5].
HYDRA3_V8_ATTN_HD constexpr int swiz_p48(int row, int tile) noexcept {
    return tile ^ ((row >> 2) & 1);
}

// Per-head QK-Clip rescale factor eta = min(1, sqrt(tau / max(s_max_qk, tau))).
HYDRA3_V8_ATTN_HD inline float compute_qk_clip_eta(float s_max_qk, float tau) noexcept {
    if (tau <= 0.0f || !(s_max_qk > tau)) {
        return 1.0f;
    }
    return std::sqrt(tau / s_max_qk);
}

// Signed-int monotonic float encoding helper for non-negative atomicMax (#466 H1).
HYDRA3_V8_ATTN_HD inline int encode_nonneg_f32_for_atomic_max(float value) noexcept {
    const float clamped = (value > 0.0f) ? value : 0.0f;
    int bits = 0;
    std::memcpy(&bits, &clamped, sizeof(bits));
    return bits;
}

#if defined(__CUDACC__)

__device__ __forceinline__ void v8_pdl_wait() {
#if HYDRA3_V8_HAS_PDL
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void v8_pdl_launch_dependents() {
#if HYDRA3_V8_HAS_PDL
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ float v8_fast_exp2f(float x) {
    float y = 0.0f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float v8_sigmoid_f32(float x) {
    return __frcp_rn(1.0f + v8_fast_exp2f(-x * kAttnLog2e));
}

__device__ __forceinline__ std::uint32_t v8_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    std::uint32_t out = 0U;
    std::memcpy(&out, &p, sizeof(out));
    return out;
}

__device__ __forceinline__ float2 v8_unpack_bf16x2(std::uint32_t u) {
    __nv_bfloat162 p{};
    std::memcpy(&p, &u, sizeof(p));
    return __bfloat1622float2(p);
}

__device__ __forceinline__ float v8_warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kAttnFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ float v8_warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kAttnFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float v8_quad_sum_f32(float v) {
    v += __shfl_xor_sync(kAttnFullMask, v, 1);
    v += __shfl_xor_sync(kAttnFullMask, v, 2);
    return v;
}

__device__ __forceinline__ float v8_quad_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(kAttnFullMask, v, 1));
    v = fmaxf(v, __shfl_xor_sync(kAttnFullMask, v, 2));
    return v;
}

__device__ __forceinline__ float v8_sub8_sum_f32(float v) {
    v += __shfl_xor_sync(kAttnFullMask, v, 1);
    v += __shfl_xor_sync(kAttnFullMask, v, 2);
    v += __shfl_xor_sync(kAttnFullMask, v, 4);
    return v;
}

// Clamps fmaxf(0.0f, val) before signed int atomicMax (#466 H1).
__device__ __forceinline__ void v8_atomic_max_nonneg_f32(float* addr, float val) {
    const float clamped = fmaxf(0.0f, val);
    if (isfinite(clamped)) {
        const int bits = __float_as_int(clamped);
        auto* iaddr = reinterpret_cast<int*>(addr);
        if (bits > *iaddr) {
            atomicMax(iaddr, bits);
        }
    }
}

__device__ __forceinline__ void v8_red_global_add_v2_f32(float* ptr, float x, float y) {
#if HYDRA3_V8_HAS_PDL
    asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n" : : "l"(ptr), "f"(x), "f"(y) : "memory");
#else
    atomicAdd(ptr, x);
    atomicAdd(ptr + 1, y);
#endif
}

__device__ __forceinline__ void v8_mma_m16n8k16_bf16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    std::uint32_t a0,
    std::uint32_t a1,
    std::uint32_t a2,
    std::uint32_t a3,
    std::uint32_t b0,
    std::uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void v8_transpose_4x4_u32_quad(
    int g_col,
    std::uint32_t& a,
    std::uint32_t& b,
    std::uint32_t& c,
    std::uint32_t& d
) {
    const bool odd = (g_col & 1) != 0;
    const std::uint32_t s0 = odd ? a : b;
    const std::uint32_t s1 = odd ? c : d;
    const std::uint32_t r0 = __shfl_xor_sync(kAttnFullMask, s0, 1);
    const std::uint32_t r1 = __shfl_xor_sync(kAttnFullMask, s1, 1);
    const std::uint32_t t0 = odd ? r0 : a;
    const std::uint32_t t1 = odd ? b : r0;
    const std::uint32_t t2 = odd ? r1 : c;
    const std::uint32_t t3 = odd ? d : r1;

    const bool hi = (g_col & 2) != 0;
    const std::uint32_t u0 = hi ? t0 : t2;
    const std::uint32_t u1 = hi ? t1 : t3;
    const std::uint32_t w0 = __shfl_xor_sync(kAttnFullMask, u0, 2);
    const std::uint32_t w1 = __shfl_xor_sync(kAttnFullMask, u1, 2);
    a = hi ? w0 : t0;
    b = hi ? w1 : t1;
    c = hi ? t2 : w0;
    d = hi ? t3 : w1;
}

__device__ __forceinline__ void v8_ldmatrix_x2(
    std::uint32_t& b0,
    std::uint32_t& b1,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared::cta.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

__device__ __forceinline__ void v8_ldmatrix_x4(
    std::uint32_t& a0,
    std::uint32_t& a1,
    std::uint32_t& a2,
    std::uint32_t& a3,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

__device__ __forceinline__ void v8_ldmatrix_x2_trans(
    std::uint32_t& b0,
    std::uint32_t& b1,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

__device__ __forceinline__ void v8_ldmatrix_x4_trans(
    std::uint32_t& a0,
    std::uint32_t& a1,
    std::uint32_t& a2,
    std::uint32_t& a3,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

__device__ __forceinline__ void v8_stmatrix_x4(
    void* smem_ptr,
    std::uint32_t r0,
    std::uint32_t r1,
    std::uint32_t r2,
    std::uint32_t r3
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if HYDRA3_V8_HAS_PDL
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};"
                 :
                 : "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
                 : "memory");
#else
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int group = lane >> 2;
    const std::uint32_t word_off = static_cast<std::uint32_t>(lane & 3) * 4U;
    auto store_mat = [&](int src_base, std::uint32_t val) {
        const std::uint32_t row_addr = __shfl_sync(kAttnFullMask, addr, src_base + group);
        asm volatile("st.shared.u32 [%0], %1;\n" : : "r"(row_addr + word_off), "r"(val) : "memory");
    };
    store_mat(0, r0);
    store_mat(8, r1);
    store_mat(16, r2);
    store_mat(24, r3);
#endif
}

// Normalizes 8 BF16 elements owned by lane8 (0..7) for a single 64-dim row and
// writes the swizzled BF16 result + optional FP32 rstd.
__device__ __forceinline__ void v8_norm_row_d64_sub8(
    uint4 raw_u4,
    const __nv_bfloat16* __restrict__ s_gamma,
    int lane8,
    float rms_eps,
    float* __restrict__ rstd_out_elem,
    uint4& out_u4
) {
    const float2 f0 = v8_unpack_bf16x2(raw_u4.x);
    const float2 f1 = v8_unpack_bf16x2(raw_u4.y);
    const float2 f2 = v8_unpack_bf16x2(raw_u4.z);
    const float2 f3 = v8_unpack_bf16x2(raw_u4.w);

    const float partial_sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y + f2.x * f2.x +
        f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
    const float sum_sq = v8_sub8_sum_f32(partial_sq);
    const float rstd = rsqrtf(sum_sq * (1.0f / static_cast<float>(kAttnHeadDim)) + rms_eps);
    if (lane8 == 0 && rstd_out_elem != nullptr) {
        *rstd_out_elem = rstd;
    }

    const uint4 g_u4 = reinterpret_cast<const uint4*>(s_gamma)[lane8];
    const float2 g0 = v8_unpack_bf16x2(g_u4.x);
    const float2 g1 = v8_unpack_bf16x2(g_u4.y);
    const float2 g2 = v8_unpack_bf16x2(g_u4.z);
    const float2 g3 = v8_unpack_bf16x2(g_u4.w);

    out_u4.x = v8_pack_bf16x2(f0.x * rstd * g0.x, f0.y * rstd * g0.y);
    out_u4.y = v8_pack_bf16x2(f1.x * rstd * g1.x, f1.y * rstd * g1.y);
    out_u4.z = v8_pack_bf16x2(f2.x * rstd * g2.x, f2.y * rstd * g2.y);
    out_u4.w = v8_pack_bf16x2(f3.x * rstd * g3.x, f3.y * rstd * g3.y);
}

// Loads a 64-dim row via 8-lane sub-group, fetches cached rstd (or computes it
// if null), normalizes with FP32 s_gamma, and returns BF16 uint4.
__device__ __forceinline__ uint4 v8_load_and_norm_row_bwd_sub8(
    const uint4* __restrict__ qkv_v,
    const float* __restrict__ rstd_in,
    const float* __restrict__ s_gamma,
    float* __restrict__ s_rstd_dst,
    int bh,
    int r,
    int lane8,
    int comp_vec_off,
    int h_vec,
    int row_stride_vec,
    float rms_eps
) {
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
    if (r >= kAttnSeqLen) {
        if (lane8 == 0) {
            s_rstd_dst[r] = 0.0f;
        }
        return zero4;
    }

    const std::size_t row_off =
        static_cast<std::size_t>(r) * static_cast<std::size_t>(row_stride_vec);
    const uint4 raw = qkv_v[row_off + static_cast<std::size_t>(comp_vec_off + h_vec + lane8)];
    const float2 f0 = v8_unpack_bf16x2(raw.x);
    const float2 f1 = v8_unpack_bf16x2(raw.y);
    const float2 f2 = v8_unpack_bf16x2(raw.z);
    const float2 f3 = v8_unpack_bf16x2(raw.w);

    float rstd = 0.0f;
    if (rstd_in != nullptr) {
        rstd = rstd_in
            [static_cast<std::size_t>(bh) * static_cast<std::size_t>(kAttnSeqLen) +
             static_cast<std::size_t>(r)];
    } else {
        const float partial_sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
            f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
        const float sum_sq = v8_sub8_sum_f32(partial_sq);
        rstd = rsqrtf(sum_sq * (1.0f / static_cast<float>(kAttnHeadDim)) + rms_eps);
    }
    if (lane8 == 0) {
        s_rstd_dst[r] = rstd;
    }

    const int d_base = lane8 * 8;
    return make_uint4(
        v8_pack_bf16x2(f0.x * rstd * s_gamma[d_base + 0], f0.y * rstd * s_gamma[d_base + 1]),
        v8_pack_bf16x2(f1.x * rstd * s_gamma[d_base + 2], f1.y * rstd * s_gamma[d_base + 3]),
        v8_pack_bf16x2(f2.x * rstd * s_gamma[d_base + 4], f2.y * rstd * s_gamma[d_base + 5]),
        v8_pack_bf16x2(f3.x * rstd * s_gamma[d_base + 6], f3.y * rstd * s_gamma[d_base + 7])
    );
}

// Loads transposed [48, 48] BF16 matrix tile from swiz_p48 SMEM into A-frags.
__device__ __forceinline__ void v8_load_p48_trans(
    std::uint32_t out[kAttnPSteps][4],
    const __nv_bfloat16* __restrict__ smem_p48,
    int tr_r,
    int tr_t
) {
#pragma unroll
    for (int kk = 0; kk < kAttnPSteps; ++kk) {
        const int sr = kk * 16 + tr_r;
        v8_ldmatrix_x4_trans(
            out[kk][0],
            out[kk][1],
            out[kk][2],
            out[kk][3],
            smem_p48 + sr * kAttnSeqPad + swiz_p48(sr, tr_t) * 8
        );
    }
}

// Accumulates acc[8][4] += a[3][4] @ smem_mat (where smem_mat is 48x64 swiz_d64).
__device__ __forceinline__ void v8_mma_p_times_mat_accum(
    float acc[kAttnOTiles][4],
    const std::uint32_t a[kAttnPSteps][4],
    const __nv_bfloat16* __restrict__ smem_mat,
    int ld_row
) {
#pragma unroll
    for (int tj = 0; tj < kAttnOTiles; ++tj) {
#pragma unroll
        for (int kk = 0; kk < kAttnPSteps; ++kk) {
            std::uint32_t b0 = 0U;
            std::uint32_t b1 = 0U;
            const int r = kk * 16 + ld_row;
            v8_ldmatrix_x2_trans(b0, b1, smem_mat + r * kAttnHeadDim + swiz_d64(r, tj) * 8);
            v8_mma_m16n8k16_bf16(
                acc[tj][0],
                acc[tj][1],
                acc[tj][2],
                acc[tj][3],
                a[kk][0],
                a[kk][1],
                a[kk][2],
                a[kk][3],
                b0,
                b1
            );
        }
    }
}

// Writes or adds 4 unscaled dS elements for tile t into d_b_shared_f32 [B*H, 39, 39].
template <bool kAdd>
__device__ __forceinline__ void v8_write_db_tile(
    float* __restrict__ d_b_shared_f32,
    std::size_t b_base,
    int t,
    int r0,
    int r1,
    int g_col,
    float v0,
    float v1,
    float v2,
    float v3
) {
    if (d_b_shared_f32 == nullptr) {
        return;
    }
    const int c0 = t * 8 + g_col * 2;
    const int c1 = c0 + 1;
    auto put = [&](int r, int c, float val) {
        if (r < kAttnSeqLen && c < kAttnSeqLen) {
            const std::size_t idx = b_base + static_cast<std::size_t>(r * kAttnSeqLen + c);
            if constexpr (kAdd) {
                d_b_shared_f32[idx] += val;
            } else {
                d_b_shared_f32[idx] = val;
            }
        }
    };
    put(r0, c0, v0);
    put(r0, c1, v1);
    put(r1, c0, v2);
    put(r1, c1, v3);
}

// Applies full-FP32 division-free QK-RMSNorm backward (safe at gamma == 0) in
// registers and emits coalesced 16B uint4 STG.128 stores via quad transpose.
__device__ __forceinline__ void v8_apply_qk_rmsnorm_bwd_and_store_quad(
    const float d_norm[kAttnOTiles][4],
    const uint4* __restrict__ qkv_v,
    uint4* __restrict__ dqkv_v,
    const float* __restrict__ s_gamma,
    float* __restrict__ s_dgamma,
    const float* __restrict__ s_rstd,
    int comp_vec_off,
    int h_vec,
    int row_stride_vec,
    int r0,
    int r1,
    int g_row,
    int g_col,
    bool want_dgamma
) {
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
    std::uint32_t q_r0[kAttnOTiles];
    std::uint32_t q_r1[kAttnOTiles];

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int vc = comp_vec_off + h_vec + half * 4 + g_col;
        uint4 v0 = (r0 < kAttnSeqLen)
            ? qkv_v
                  [static_cast<std::size_t>(r0) * static_cast<std::size_t>(row_stride_vec) +
                   static_cast<std::size_t>(vc)]
            : zero4;
        uint4 v1 = (r1 < kAttnSeqLen)
            ? qkv_v
                  [static_cast<std::size_t>(r1) * static_cast<std::size_t>(row_stride_vec) +
                   static_cast<std::size_t>(vc)]
            : zero4;
        v8_transpose_4x4_u32_quad(g_col, v0.x, v0.y, v0.z, v0.w);
        v8_transpose_4x4_u32_quad(g_col, v1.x, v1.y, v1.z, v1.w);
        q_r0[half * 4 + 0] = v0.x;
        q_r0[half * 4 + 1] = v0.y;
        q_r0[half * 4 + 2] = v0.z;
        q_r0[half * 4 + 3] = v0.w;
        q_r1[half * 4 + 0] = v1.x;
        q_r1[half * 4 + 1] = v1.y;
        q_r1[half * 4 + 2] = v1.z;
        q_r1[half * 4 + 3] = v1.w;
    }

    const float rstd0 = (r0 < kAttnSeqLen) ? s_rstd[r0] : 0.0f;
    const float rstd1 = (r1 < kAttnSeqLen) ? s_rstd[r1] : 0.0f;
    float dot0 = 0.0f;
    float dot1 = 0.0f;
#pragma unroll
    for (int tj = 0; tj < kAttnOTiles; ++tj) {
        const int d0 = tj * 8 + g_col * 2;
        const int d1 = d0 + 1;
        const float g0 = s_gamma[d0];
        const float g1 = s_gamma[d1];
        const float2 qr0 = v8_unpack_bf16x2(q_r0[tj]);
        const float2 qr1 = v8_unpack_bf16x2(q_r1[tj]);
        dot0 = fmaf(d_norm[tj][0] * g0, qr0.x, dot0);
        dot0 = fmaf(d_norm[tj][1] * g1, qr0.y, dot0);
        dot1 = fmaf(d_norm[tj][2] * g0, qr1.x, dot1);
        dot1 = fmaf(d_norm[tj][3] * g1, qr1.y, dot1);
        if (want_dgamma) {
            float dg0 = 0.0f;
            float dg1 = 0.0f;
            if (r0 < kAttnSeqLen) {
                dg0 = fmaf(d_norm[tj][0], qr0.x * rstd0, dg0);
                dg1 = fmaf(d_norm[tj][1], qr0.y * rstd0, dg1);
            }
            if (r1 < kAttnSeqLen) {
                dg0 = fmaf(d_norm[tj][2], qr1.x * rstd1, dg0);
                dg1 = fmaf(d_norm[tj][3], qr1.y * rstd1, dg1);
            }
            dg0 += __shfl_xor_sync(kAttnFullMask, dg0, 4);
            dg0 += __shfl_xor_sync(kAttnFullMask, dg0, 8);
            dg0 += __shfl_xor_sync(kAttnFullMask, dg0, 16);
            dg1 += __shfl_xor_sync(kAttnFullMask, dg1, 4);
            dg1 += __shfl_xor_sync(kAttnFullMask, dg1, 8);
            dg1 += __shfl_xor_sync(kAttnFullMask, dg1, 16);
            if (g_row == 0) {
                atomicAdd(&s_dgamma[d0], dg0);
                atomicAdd(&s_dgamma[d1], dg1);
            }
        }
    }

    dot0 = v8_quad_sum_f32(dot0);
    dot1 = v8_quad_sum_f32(dot1);
    const float c0 = dot0 * (1.0f / static_cast<float>(kAttnHeadDim)) * (rstd0 * rstd0);
    const float c1 = dot1 * (1.0f / static_cast<float>(kAttnHeadDim)) * (rstd1 * rstd1);

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        std::uint32_t o0_w[4];
        std::uint32_t o1_w[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int tj = half * 4 + sub;
            const int d0 = tj * 8 + g_col * 2;
            const int d1 = d0 + 1;
            const float g0 = s_gamma[d0];
            const float g1 = s_gamma[d1];
            const float2 qr0 = v8_unpack_bf16x2(q_r0[tj]);
            const float2 qr1 = v8_unpack_bf16x2(q_r1[tj]);
            o0_w[sub] = v8_pack_bf16x2(
                rstd0 * (d_norm[tj][0] * g0 - qr0.x * c0),
                rstd0 * (d_norm[tj][1] * g1 - qr0.y * c0)
            );
            o1_w[sub] = v8_pack_bf16x2(
                rstd1 * (d_norm[tj][2] * g0 - qr1.x * c1),
                rstd1 * (d_norm[tj][3] * g1 - qr1.y * c1)
            );
        }
        v8_transpose_4x4_u32_quad(g_col, o0_w[0], o0_w[1], o0_w[2], o0_w[3]);
        v8_transpose_4x4_u32_quad(g_col, o1_w[0], o1_w[1], o1_w[2], o1_w[3]);
        const int vc = comp_vec_off + h_vec + half * 4 + g_col;
        if (r0 < kAttnSeqLen) {
            dqkv_v
                [static_cast<std::size_t>(r0) * static_cast<std::size_t>(row_stride_vec) +
                 static_cast<std::size_t>(vc)] = make_uint4(o0_w[0], o0_w[1], o0_w[2], o0_w[3]);
        }
        if (r1 < kAttnSeqLen) {
            dqkv_v
                [static_cast<std::size_t>(r1) * static_cast<std::size_t>(row_stride_vec) +
                 static_cast<std::size_t>(vc)] = make_uint4(o1_w[0], o1_w[1], o1_w[2], o1_w[3]);
        }
    }
}

// Emits coalesced 16B uint4 STG.128 stores directly from register dV[8][4].
__device__ __forceinline__ void v8_store_dv_quad(
    const float dv[kAttnOTiles][4],
    uint4* __restrict__ dqkv_v,
    int comp_vec_off,
    int h_vec,
    int row_stride_vec,
    int r0,
    int r1,
    int g_col
) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        std::uint32_t o0_w[4];
        std::uint32_t o1_w[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int tj = half * 4 + sub;
            o0_w[sub] = v8_pack_bf16x2(dv[tj][0], dv[tj][1]);
            o1_w[sub] = v8_pack_bf16x2(dv[tj][2], dv[tj][3]);
        }
        v8_transpose_4x4_u32_quad(g_col, o0_w[0], o0_w[1], o0_w[2], o0_w[3]);
        v8_transpose_4x4_u32_quad(g_col, o1_w[0], o1_w[1], o1_w[2], o1_w[3]);
        const int vc = comp_vec_off + h_vec + half * 4 + g_col;
        if (r0 < kAttnSeqLen) {
            dqkv_v
                [static_cast<std::size_t>(r0) * static_cast<std::size_t>(row_stride_vec) +
                 static_cast<std::size_t>(vc)] = make_uint4(o0_w[0], o0_w[1], o0_w[2], o0_w[3]);
        }
        if (r1 < kAttnSeqLen) {
            dqkv_v
                [static_cast<std::size_t>(r1) * static_cast<std::size_t>(row_stride_vec) +
                 static_cast<std::size_t>(vc)] = make_uint4(o1_w[0], o1_w[1], o1_w[2], o1_w[3]);
        }
    }
}

#endif  // defined(__CUDACC__)

}  // namespace hydra3::kernels::v8::detail
