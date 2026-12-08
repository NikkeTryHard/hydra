#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/config.hpp"
#include "v71/arch/h100/detail/h100_ptx.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

constexpr int kHd64 = 64, kW512Heads = 8, kW512 = kW512Heads * kHd64;
constexpr int kTailThreads = 256, kQkRowsPerCta = kTailThreads / 64, kScorerThreads = 64;
constexpr int kSliceThreads = 128;
constexpr int kRmsFwdWarps = kSliceThreads / 32;
constexpr int kScBwdBatch = 32;
constexpr int kBeliefSeatsB1 = 4;
constexpr int kBeliefOpps = 3;
constexpr int kBeliefMaxRank = 128;
constexpr int kBeliefBwdMaxRank = 256;
constexpr int kBeliefBwdWarps = kSliceThreads / 32;
constexpr int kScalarFlagCount = 14;
constexpr float kInvHd64 = 1.0F / static_cast<float>(kHd64);
constexpr float kMaxOwnCountF = 4.0F, kInvMaxOwnCount = 0.25F;
constexpr unsigned int kFullMask = 0xFFFFFFFFU;

static_assert(kActionWidth == 16, "v71_h100_tail assumes 16-byte action descriptors");

__host__ __device__ __forceinline__ bool is_al(const void* p, std::uintptr_t mask) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & mask) == 0U);
}

__device__ __forceinline__ float4 ld_global_cs_f4(const float4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float4 r;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(ptr));
    return r;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float4 f4_mul(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ float2 u2f2(unsigned int a) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
}

__device__ __forceinline__ unsigned int f2u(float a, float b) {
    const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const unsigned int*>(&v);
}

__device__ __forceinline__ void unpack_u4_f4x2(uint4 u, float4& v0, float4& v1) {
    const float2 a = u2f2(u.x), b = u2f2(u.y), c = u2f2(u.z), d = u2f2(u.w);
    v0 = make_float4(a.x, a.y, b.x, b.y);
    v1 = make_float4(c.x, c.y, d.x, d.y);
}

__device__ __forceinline__ uint4 pack_f4x2_u4(float4 v0, float4 v1) {
    return make_uint4(f2u(v0.x, v0.y), f2u(v0.z, v0.w), f2u(v1.x, v1.y), f2u(v1.z, v1.w));
}

template <int kStart>
__device__ __forceinline__ float shfl_sum(float val) {
#pragma unroll
    for (int d = kStart; d > 0; d >>= 1) {
        val += __shfl_xor_sync(kFullMask, val, d);
    }
    return val;
}

__device__ __forceinline__ int i8_lane(unsigned int word, unsigned int shift) {
    return static_cast<int>(static_cast<std::int8_t>(static_cast<std::uint8_t>(word >> shift)));
}

__device__ __forceinline__ void f2_add_ip(float2& dst, float2 v) {
    dst.x += v.x;
    dst.y += v.y;
}

__device__ __forceinline__ void red_v4_nz(float* dst, float4 v) {
    if (v.x != 0.0F || v.y != 0.0F || v.z != 0.0F || v.w != 0.0F) {
        h100_ptx::red_global_add_v4_f32(dst, v.x, v.y, v.z, v.w);
    }
}

__device__ __forceinline__ void atomic_add_smem_f4(float* s_dst, float4 v) {
    atomicAdd(s_dst + 0, v.x);
    atomicAdd(s_dst + 1, v.y);
    atomicAdd(s_dst + 2, v.z);
    atomicAdd(s_dst + 3, v.w);
}

struct DecodedDescH100 {
    int kind, src_raw, pri_raw;
    bool src_ok, pri_ok;
    std::uint32_t scal_mask, rem_pack, red_mask;
};

struct EditFaceH100 {
    int face, cnt;
    float bc, br, ac, ar;
};

// Bit-exact 128-bit descriptor decode matching v71_scorer_softcap.cu::decode_desc_i8_row.
__device__ __forceinline__ DecodedDescH100 decode_desc_i8_u4(const std::int8_t* row) {
    const uint4 raw = reinterpret_cast<const uint4*>(row)[0];
    DecodedDescH100 d{};
    const int k_raw = i8_lane(raw.x, 8U);
    d.kind = (k_raw < 0) ? 0 : ((k_raw >= kActionKindCount) ? (kActionKindCount - 1) : k_raw);
    d.src_raw = i8_lane(raw.x, 16U);
    d.src_ok = (d.src_raw >= 0 && d.src_raw < kSeatTokens);
    d.pri_raw = i8_lane(raw.x, 24U);
    d.pri_ok = (d.pri_raw >= 0 && d.pri_raw < kTileFaces);
    std::uint32_t sm = ((d.pri_ok && i8_lane(raw.y, 0U) > 0) ? 1U : 0U) |
        ((i8_lane(raw.y, 8U) > 0) ? 2U : 0U) | ((i8_lane(raw.y, 16U) > 0) ? 4U : 0U) |
        ((i8_lane(raw.w, 24U) > 0) ? 8U : 0U) | (d.src_ok ? 16U : 0U) | (d.pri_ok ? 32U : 0U);
    const int rem[4] =
        {i8_lane(raw.y, 24U), i8_lane(raw.z, 0U), i8_lane(raw.z, 8U), i8_lane(raw.z, 16U)};
    const int rred[4] =
        {i8_lane(raw.z, 24U), i8_lane(raw.w, 0U), i8_lane(raw.w, 8U), i8_lane(raw.w, 16U)};
    d.rem_pack = 0U;
    d.red_mask = 0U;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const bool rok = (rem[j] >= 0 && rem[j] < kTileFaces);
        const unsigned int ju = static_cast<unsigned int>(j);
        d.rem_pack |= (rok ? static_cast<std::uint32_t>(rem[j]) : 0xFFU) << (ju * 8U);
        if (rok) {
            sm |= 1U << (6U + ju);
            if (rred[j] > 0) {
                d.red_mask |= (1U << ju);
                sm |= 1U << (10U + ju);
            }
        }
    }
    d.scal_mask = sm;
    return d;
}

__device__ __forceinline__ bool next_unique_edit_face_h100(
    const DecodedDescH100& d,
    int i,
    const float* s_own_cnt,
    const float* s_own_red,
    EditFaceH100& out
) {
    const std::uint32_t f_u = (d.rem_pack >> (static_cast<unsigned int>(i) * 8U)) & 0xFFU;
    if (f_u == 0xFFU) {
        return false;
    }
    bool dup = false;
    int cnt = 0, rsum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (((d.rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU) == f_u) {
            if (j < i) {
                dup = true;
            } else {
                ++cnt;
                rsum += static_cast<int>((d.red_mask >> static_cast<unsigned int>(j)) & 1U);
            }
        }
    }
    if (dup) {
        return false;
    }
    out.face = static_cast<int>(f_u);
    out.cnt = cnt;
    out.bc = s_own_cnt[out.face];
    out.br = s_own_red[out.face];
    out.ac = fminf(fmaxf(out.bc - static_cast<float>(cnt), 0.0F), kMaxOwnCountF);
    out.ar = fminf(fmaxf(out.br - static_cast<float>(rsum), 0.0F), 1.0F);
    return true;
}

__device__ __forceinline__ void load_own_tile_stats_h100(
    const float* tokens_f32,
    int b,
    int token_width,
    int tid,
    float* s_own_cnt,
    float* s_own_red
) {
    if (tid >= kTileFaces) {
        return;
    }
    if (tokens_f32 != nullptr) {
        const Sz base = (static_cast<Sz>(b) * static_cast<Sz>(kTokenCount) + static_cast<Sz>(tid)) *
            static_cast<Sz>(token_width);
        s_own_cnt[tid] = fminf(fmaxf(tokens_f32[base + 0U], 0.0F), kMaxOwnCountF);
        s_own_red[tid] = fminf(fmaxf(tokens_f32[base + 1U], 0.0F), 1.0F);
    } else {
        s_own_cnt[tid] = 0.0F;
        s_own_red[tid] = 0.0F;
    }
}

[[nodiscard]] dim3 make_splitk_grid(Sz sw_vecs, int batch) noexcept {
    const unsigned int gx = static_cast<unsigned int>(
        (sw_vecs + static_cast<Sz>(kTailThreads) - 1U) / static_cast<Sz>(kTailThreads)
    );
    const int target = std::max(228, query_cur_sm_count() * 2);
    const int split_b =
        std::clamp((target + static_cast<int>(gx) - 1) / static_cast<int>(gx), 1, batch);
    return dim3(gx, static_cast<unsigned int>(split_b));
}

// 1. Standalone Hopper BF16 QK-RMSNorm forward (H=8, HD=64, W=512):
// 256 threads = 4 rows/CTA (8 lanes/head x 8 heads), 16B uint4 loads/stores, 0 SMEM.
__global__ __launch_bounds__(kTailThreads, 4) void v71_qk_rmsnorm_fwd_bf16_h100_w512_hd64_kernel(
    QkRmsNormConfig cfg,
    QkRmsNormBf16G4FwdViews v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int row_slot = tid >> 6, col8 = tid & 63, head = col8 >> 3, lane8 = col8 & 7;
    const int col4 = col8 << 1;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * kW512);
    const int row0 = static_cast<int>(blockIdx.x) * kQkRowsPerCta + row_slot;
    const int row_stride = static_cast<int>(gridDim.x) * kQkRowsPerCta;
    const float4 ones = make_float4(1.0F, 1.0F, 1.0F, 1.0F);
    const auto ld_g = [&](const float* g, int off) -> float4 {
        return (g != nullptr) ? __ldg(reinterpret_cast<const float4*>(g) + off) : ones;
    };
    const float4 qg_lo = ld_g(v.q_gamma, col4), qg_hi = ld_g(v.q_gamma, col4 + 1);
    const float4 kg_lo = ld_g(v.k_gamma, col4), kg_hi = ld_g(v.k_gamma, col4 + 1);

    for (int row = row0; row < cfg.rows; row += row_stride) {
        const Sz r = static_cast<Sz>(row), x_off = r * static_cast<Sz>(stride);
        const Sz o_off = r * static_cast<Sz>(kW512);
        const uint4 rq = reinterpret_cast<const uint4*>(v.qgkv_bf16 + x_off)[col8];
        const uint4 rk =
            reinterpret_cast<const uint4*>(v.qgkv_bf16 + x_off + static_cast<Sz>(2 * kW512))[col8];
        float4 ql{}, qh{}, kl{}, kh{};
        unpack_u4_f4x2(rq, ql, qh);
        unpack_u4_f4x2(rk, kl, kh);
        const float q_rs =
            rsqrtf(shfl_sum<4>(dot4_f32(ql, ql) + dot4_f32(qh, qh)) * kInvHd64 + cfg.eps);
        const float k_rs =
            rsqrtf(shfl_sum<4>(dot4_f32(kl, kl) + dot4_f32(kh, kh)) * kInvHd64 + cfg.eps);
        if (lane8 == 0) {
            const Sz rh = r * static_cast<Sz>(kW512Heads) + static_cast<Sz>(head);
            if (v.q_rstd != nullptr) {
                v.q_rstd[rh] = q_rs;
            }
            if (v.k_rstd != nullptr) {
                v.k_rstd[rh] = k_rs;
            }
        }
        auto scale_mul = [](float4 a, float4 g, float rs) -> float4 {
            return make_float4(a.x * rs * g.x, a.y * rs * g.y, a.z * rs * g.z, a.w * rs * g.w);
        };
        reinterpret_cast<uint4*>(v.q_norm_bf16 + o_off)[col8] =
            pack_f4x2_u4(scale_mul(ql, qg_lo, q_rs), scale_mul(qh, qg_hi, q_rs));
        reinterpret_cast<uint4*>(v.k_norm_bf16 + o_off)[col8] =
            pack_f4x2_u4(scale_mul(kl, kg_lo, k_rs), scale_mul(kh, kg_hi, k_rs));
    }
}

// 2. Vectorized Hopper Scorer Edit Gather forward (width == 512):
// Grid: batch, Block: 64 threads (8 cols/thread = 2x float4 -> 128-bit uint4 BF16 stores).
// Decodes s_own_cnt/red and each 16B desc_i8 ONCE per batch (4x fewer decodes).
__global__ __launch_bounds__(kScorerThreads, 8) void v71_scorer_edit_gather_fwd_h100_kernel(
    ScorerEditV71Config cfg,
    ScorerEditV71FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    const int lc = (b < cfg.batch) ? static_cast<int>(v.legal_count[b]) : 0;
    if (lc <= 0) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x), col0 = tid * 8;
    const Sz col8 = static_cast<Sz>(tid), col4_0 = col8 * 2U;
    constexpr Sz kW4 = static_cast<Sz>(kW512 / 4), kW8 = static_cast<Sz>(kW512 / 8);

    __shared__ float s_own_cnt[kTileFaces];
    __shared__ float s_own_red[kTileFaces];
    load_own_tile_stats_h100(v.tokens_f32, b, cfg.token_width, tid, s_own_cnt, s_own_red);
    __syncthreads();

    const auto* enc4 =
        reinterpret_cast<const float4*>(v.enc_h) + static_cast<Sz>(b) * kTokenCount * kW4;
    const auto* kind4 = reinterpret_cast<const float4*>(v.kind_emb);
    const auto* null4 = reinterpret_cast<const float4*>(v.null_tile);
    const std::uint32_t row_off = v.offsets[b];
    const int row_limit = (cfg.cand_cap < cfg.total_cands) ? cfg.cand_cap : cfg.total_cands;
    const bool do_desc = (v.desc_in_out != nullptr) || (v.desc_in_bf16_out != nullptr);
    const bool do_edit = (v.edit_in_out != nullptr) || (v.edit_in_bf16_out != nullptr);

    auto put8 = [&](float* fp, Bf16* bp, Sz base4, Sz base8, Sz sl, float4 lo, float4 hi) {
        if (fp != nullptr) {
            auto* d4 = reinterpret_cast<float4*>(fp) + base4 + sl * kW4;
            d4[col4_0] = lo;
            d4[col4_0 + 1U] = hi;
        }
        if (bp != nullptr) {
            reinterpret_cast<uint4*>(bp)[base8 + sl * kW8 + col8] = pack_f4x2_u4(lo, hi);
        }
    };

    for (int k = 0; k < lc; ++k) {
        const int r = static_cast<int>(row_off) + k;
        if (r < 0 || r >= row_limit) {
            continue;
        }
        const Sz r_sz = static_cast<Sz>(r);
        const DecodedDescH100 d =
            decode_desc_i8_u4(v.desc_i8 + r_sz * static_cast<Sz>(kActionWidth));

        if (do_desc) {
            const Sz db4 = r_sz * 4U * kW4, db8 = r_sz * 4U * kW8;
            const Sz ko = static_cast<Sz>(d.kind) * kW4 + col4_0;
            put8(v.desc_in_out, v.desc_in_bf16_out, db4, db8, 0U, kind4[ko], kind4[ko + 1U]);
            const Sz po = static_cast<Sz>(d.pri_raw) * kW4 + col4_0;
            put8(
                v.desc_in_out,
                v.desc_in_bf16_out,
                db4,
                db8,
                1U,
                d.pri_ok ? enc4[po] : null4[col4_0],
                d.pri_ok ? enc4[po + 1U] : null4[col4_0 + 1U]
            );
            const Sz so = static_cast<Sz>(kSelfSeatToken + d.src_raw) * kW4 + col4_0;
            put8(
                v.desc_in_out,
                v.desc_in_bf16_out,
                db4,
                db8,
                2U,
                d.src_ok ? enc4[so] : f4_zero(),
                d.src_ok ? enc4[so + 1U] : f4_zero()
            );
            const Sz mo = static_cast<Sz>(kMatchToken) * kW4 + col4_0;
            put8(v.desc_in_out, v.desc_in_bf16_out, db4, db8, 3U, enc4[mo], enc4[mo + 1U]);
        }

        if (do_edit) {
            float4 e_lo[5] = {f4_zero(), f4_zero(), f4_zero(), f4_zero(), f4_zero()};
            float4 e_hi[5] = {f4_zero(), f4_zero(), f4_zero(), f4_zero(), f4_zero()};
            if (d.rem_pack != 0xFFFFFFFFU) {
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    EditFaceH100 ef{};
                    if (!next_unique_edit_face_h100(d, i, s_own_cnt, s_own_red, ef)) {
                        continue;
                    }
                    const Sz fo = static_cast<Sz>(ef.face) * kW4 + col4_0;
                    const float4 hl = enc4[fo], hh = enc4[fo + 1U];
                    const float w[5] = {
                        static_cast<float>(ef.cnt) * kInvMaxOwnCount,
                        ef.bc * kInvMaxOwnCount,
                        ef.ac * kInvMaxOwnCount,
                        ef.br,
                        ef.ar
                    };
#pragma unroll
                    for (int s = 0; s < 5; ++s) {
                        e_lo[s] = f4_fma_s(w[s], hl, e_lo[s]);
                        e_hi[s] = f4_fma_s(w[s], hh, e_hi[s]);
                    }
                }
            }
            const Sz so = static_cast<Sz>(kSelfSeatToken) * kW4 + col4_0;
            float4 e5_lo = enc4[so], e5_hi = enc4[so + 1U];
            if (col0 < kScalarFlagCount) {
                auto fl = [&](int off) -> float {
                    const int c = col0 + off;
                    return (c < kScalarFlagCount &&
                            ((d.scal_mask >> static_cast<unsigned int>(c)) & 1U) != 0U)
                        ? 1.0F
                        : 0.0F;
                };
                e5_lo.x += fl(0);
                e5_lo.y += fl(1);
                e5_lo.z += fl(2);
                e5_lo.w += fl(3);
                e5_hi.x += fl(4);
                e5_hi.y += fl(5);
                e5_hi.z += fl(6);
                e5_hi.w += fl(7);
            }
            const Sz eb4 = r_sz * 6U * kW4, eb8 = r_sz * 6U * kW8;
#pragma unroll
            for (int s = 0; s < 5; ++s) {
                put8(
                    v.edit_in_out,
                    v.edit_in_bf16_out,
                    eb4,
                    eb8,
                    static_cast<Sz>(s),
                    e_lo[s],
                    e_hi[s]
                );
            }
            put8(v.edit_in_out, v.edit_in_bf16_out, eb4, eb8, 5U, e5_lo, e5_hi);
        }
    }
}

// 3. Vectorized Hopper Scorer Edit Gather backward (width == 512):
// Grid: (batch, 4), Block: 64 threads (2 cols/thread = 128 cols/CTA).
// SMEM: float2 s_tok[39][64] + float2 s_kind[13][64] (~26.3 KiB, 0 bank conflicts) + red.v2.
__global__ __launch_bounds__(kScorerThreads, 4) void v71_scorer_edit_gather_bwd_h100_kernel(
    ScorerEditV71Config cfg,
    ScorerEditV71BwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    const int lc = (b < cfg.batch) ? static_cast<int>(v.legal_count[b]) : 0;
    if (lc <= 0) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    constexpr Sz kW2 = static_cast<Sz>(kW512 / 2);
    const Sz col2 = static_cast<Sz>(blockIdx.y) * 64U + static_cast<Sz>(tid);

    __shared__ float s_own_cnt[kTileFaces], s_own_red[kTileFaces];
    alignas(8) __shared__ float2 s_tok[kTokenCount][kScorerThreads];
    alignas(8) __shared__ float2 s_kind[kActionKindCount][kScorerThreads];

    load_own_tile_stats_h100(v.tokens_f32, b, cfg.token_width, tid, s_own_cnt, s_own_red);
#pragma unroll
    for (int t = 0; t < kTokenCount; ++t) {
        s_tok[t][tid] = make_float2(0.0F, 0.0F);
    }
#pragma unroll
    for (int k = 0; k < kActionKindCount; ++k) {
        s_kind[k][tid] = make_float2(0.0F, 0.0F);
    }
    __syncthreads();

    const std::uint32_t row_off = v.offsets[b];
    const int row_limit = (cfg.cand_cap < cfg.total_cands) ? cfg.cand_cap : cfg.total_cands;
    float2 acc_null = make_float2(0.0F, 0.0F);

    for (int k = 0; k < lc; ++k) {
        const int r = static_cast<int>(row_off) + k;
        if (r < 0 || r >= row_limit) {
            continue;
        }
        const Sz r_sz = static_cast<Sz>(r);
        const DecodedDescH100 d =
            decode_desc_i8_u4(v.desc_i8 + r_sz * static_cast<Sz>(kActionWidth));
        if (v.d_desc_in != nullptr) {
            const auto* dd2 = reinterpret_cast<const float2*>(v.d_desc_in) + r_sz * 4U * kW2 + col2;
            f2_add_ip(s_kind[d.kind][tid], dd2[0U * kW2]);
            const float2 gd1 = dd2[1U * kW2];
            if (d.pri_ok) {
                f2_add_ip(s_tok[d.pri_raw][tid], gd1);
            } else {
                f2_add_ip(acc_null, gd1);
            }
            if (d.src_ok) {
                f2_add_ip(s_tok[kSelfSeatToken + d.src_raw][tid], dd2[2U * kW2]);
            }
            f2_add_ip(s_tok[kMatchToken][tid], dd2[3U * kW2]);
        }
        if (v.d_edit_in != nullptr) {
            const auto* de2 = reinterpret_cast<const float2*>(v.d_edit_in) + r_sz * 6U * kW2 + col2;
            f2_add_ip(s_tok[kSelfSeatToken][tid], de2[5U * kW2]);
            if (d.rem_pack != 0xFFFFFFFFU) {
                const float2 ge0 = de2[0U * kW2], ge1 = de2[1U * kW2], ge2 = de2[2U * kW2];
                const float2 ge3 = de2[3U * kW2], ge4 = de2[4U * kW2];
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    EditFaceH100 ef{};
                    if (!next_unique_edit_face_h100(d, i, s_own_cnt, s_own_red, ef)) {
                        continue;
                    }
                    const float w0 = static_cast<float>(ef.cnt) * kInvMaxOwnCount;
                    const float w1 = ef.bc * kInvMaxOwnCount, w2 = ef.ac * kInvMaxOwnCount;
                    float2& dst = s_tok[ef.face][tid];
                    dst.x += ge0.x * w0 + ge1.x * w1 + ge2.x * w2 + ge3.x * ef.br + ge4.x * ef.ar;
                    dst.y += ge0.y * w0 + ge1.y * w1 + ge2.y * w2 + ge3.y * ef.br + ge4.y * ef.ar;
                }
            }
        }
    }

    if (v.d_enc_h != nullptr) {
        auto* denc2 = reinterpret_cast<float2*>(v.d_enc_h) +
            static_cast<Sz>(b) * static_cast<Sz>(kTokenCount) * kW2 + col2;
        for (int t = 0; t < kTokenCount; ++t) {
            const float2 g = s_tok[t][tid];
            if (g.x != 0.0F || g.y != 0.0F) {
                const Sz off = static_cast<Sz>(t) * kW2;
                const float2 cur = denc2[off];
                denc2[off] = make_float2(cur.x + g.x, cur.y + g.y);
            }
        }
    }
    const Sz col_f32 = col2 << 1U;
    if (v.d_kind_emb != nullptr) {
        for (int k = 0; k < kActionKindCount; ++k) {
            const float2 gk = s_kind[k][tid];
            if (gk.x != 0.0F || gk.y != 0.0F) {
                h100_ptx::red_global_add_v2_f32(
                    v.d_kind_emb + static_cast<Sz>(k) * static_cast<Sz>(kW512) + col_f32,
                    gk.x,
                    gk.y
                );
            }
        }
    }
    if (v.d_null_tile != nullptr && (acc_null.x != 0.0F || acc_null.y != 0.0F)) {
        h100_ptx::red_global_add_v2_f32(v.d_null_tile + col_f32, acc_null.x, acc_null.y);
    }
}

// 4. Vectorized Hopper BC gather payload (uint4 -> 2x float4 tokens, uint4 16B desc copy).
__global__ __launch_bounds__(kTailThreads, 4) void v71_bc_gather_payload_h100_kernel(
    BcV71GatherConfig cfg,
    BcV71GatherViews v
) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const std::uint32_t sd = v.row_idx[i];

    if (v.src_tok != nullptr && v.dst_tok_f32 != nullptr && cfg.token_elems > 0) {
        const Sz te = static_cast<Sz>(cfg.token_elems);
        const int te8 = cfg.token_elems >> 3;
        const auto* st8 = reinterpret_cast<const uint4*>(v.src_tok + static_cast<Sz>(sd) * te);
        auto* dt4 = reinterpret_cast<float4*>(v.dst_tok_f32 + static_cast<Sz>(i) * te);
        for (int k8 = tid; k8 < te8; k8 += kTailThreads) {
            float4 v0{}, v1{};
            unpack_u4_f4x2(st8[k8], v0, v1);
            dt4[k8 * 2 + 0] = v0;
            dt4[k8 * 2 + 1] = v1;
        }
    }
    if (v.src_desc != nullptr && v.dst_desc != nullptr && v.src_off != nullptr &&
        v.dst_off != nullptr && v.dst_lc != nullptr) {
        const int lc = static_cast<int>(v.dst_lc[i]);
        const auto* s16 =
            reinterpret_cast<const uint4*>(v.src_desc) + static_cast<Sz>(v.src_off[sd]);
        auto* d16 = reinterpret_cast<uint4*>(v.dst_desc) + static_cast<Sz>(v.dst_off[i]);
        for (int k = tid; k < lc; k += kTailThreads) {
            d16[k] = s16[k];
        }
    }
    if (v.src_b1 != nullptr && v.dst_b1 != nullptr && tid < kTileFaces) {
        const Sz t = static_cast<Sz>(tid);
        v.dst_b1[static_cast<Sz>(i) * static_cast<Sz>(kTileFaces) + t] =
            v.src_b1[static_cast<Sz>(sd) * static_cast<Sz>(kTileFaces) + t];
    }
}

// 5. Vectorized split-K FP32 roles backward accumulation (saturates 114 SMs + red.v4).
__global__ __launch_bounds__(kTailThreads, 4) void v71_roles_bwd_accum_h100_kernel(
    const float* __restrict__ d_stem,
    float* __restrict__ d_roles,
    int batch,
    int seq_len,
    int width
) {
    const Sz sw4 = (static_cast<Sz>(seq_len) * static_cast<Sz>(width)) >> 2U;
    const Sz idx4 =
        static_cast<Sz>(blockIdx.x) * static_cast<Sz>(kTailThreads) + static_cast<Sz>(threadIdx.x);
    if (idx4 >= sw4) {
        return;
    }
    const auto* s4 = reinterpret_cast<const float4*>(d_stem);
    float4 acc = f4_zero();
    for (int b = static_cast<int>(blockIdx.y); b < batch; b += static_cast<int>(gridDim.y)) {
        acc = f4_add(acc, s4[static_cast<Sz>(b) * sw4 + idx4]);
    }
    red_v4_nz(d_roles + (idx4 << 2U), acc);
}

// 6. Vectorized split-K FP32 bias backward accumulation (float4 loads + SMEM reduce + red.v4).
__global__ __launch_bounds__(kTailThreads, 4) void v71_bias_bwd_accum_h100_kernel(
    const float* __restrict__ dy,
    float* __restrict__ dbias,
    int rows,
    int cols
) {
    __shared__ float4 s_db[kTailThreads];
    const int cols4 = cols >> 2, col4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const bool act = (col4 < cols4);
    const int row0 = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int r_str = static_cast<int>(gridDim.y * blockDim.y);
    const auto* dy4 = reinterpret_cast<const float4*>(dy);
    const Sz c4_sz = static_cast<Sz>(cols4);

    float4 acc = f4_zero();
    for (int r = row0; act && r < rows; r += r_str) {
        acc = f4_add(acc, dy4[static_cast<Sz>(r) * c4_sz + static_cast<Sz>(col4)]);
    }
    if (blockDim.y > 1U) {
        const unsigned int lx = threadIdx.x, ly = threadIdx.y, bx = blockDim.x;
        s_db[ly * bx + lx] = acc;
        __syncthreads();
        if (ly != 0U || !act) {
            return;
        }
        for (unsigned int y = 1U; y < blockDim.y; ++y) {
            acc = f4_add(acc, s_db[y * bx + lx]);
        }
    } else if (!act) {
        return;
    }
    red_v4_nz(dbias + (static_cast<Sz>(col4) << 2U), acc);
}

// 7. Fused single-read BF16 stem roles + bias backward accumulation (saves 102.2 MB/mb).
__global__ __launch_bounds__(kTailThreads, 4) void v71_roles_and_bias_bwd_accum_bf16_h100_kernel(
    const Bf16* __restrict__ d_stem_bf16,
    float* __restrict__ d_roles,
    float* __restrict__ d_bias,
    int batch,
    int seq_len,
    int width
) {
    alignas(16) __shared__ float s_bias[kW512];
    const int tid = static_cast<int>(threadIdx.x), w8 = width >> 3;
    const Sz sw8 = static_cast<Sz>(seq_len) * static_cast<Sz>(w8);
    const Sz idx8 =
        static_cast<Sz>(blockIdx.x) * static_cast<Sz>(kTailThreads) + static_cast<Sz>(tid);

    if (d_bias != nullptr) {
        for (int c = tid; c < width; c += kTailThreads) {
            s_bias[c] = 0.0F;
        }
        __syncthreads();
    }
    if (idx8 < sw8) {
        const auto* src8 = reinterpret_cast<const uint4*>(d_stem_bf16);
        float4 acc_lo = f4_zero(), acc_hi = f4_zero();
        for (int b = static_cast<int>(blockIdx.y); b < batch; b += static_cast<int>(gridDim.y)) {
            float4 v0{}, v1{};
            unpack_u4_f4x2(src8[static_cast<Sz>(b) * sw8 + idx8], v0, v1);
            acc_lo = f4_add(acc_lo, v0);
            acc_hi = f4_add(acc_hi, v1);
        }
        if (d_roles != nullptr) {
            const Sz roff = idx8 << 3U;
            red_v4_nz(d_roles + roff, acc_lo);
            red_v4_nz(d_roles + roff + 4U, acc_hi);
        }
        if (d_bias != nullptr) {
            const int col_base = static_cast<int>(idx8 % static_cast<Sz>(w8)) << 3;
            atomic_add_smem_f4(s_bias + col_base, acc_lo);
            atomic_add_smem_f4(s_bias + col_base + 4, acc_hi);
        }
    }
    if (d_bias != nullptr) {
        __syncthreads();
        if (tid < (width >> 2)) {
            red_v4_nz(
                d_bias + (static_cast<Sz>(tid) << 2U),
                reinterpret_cast<const float4*>(s_bias)[tid]
            );
        }
    }
}

// 8. Vectorized Hopper token-slice gather (float4, 100% coalesced, 0 div/mod).
__global__ __launch_bounds__(kSliceThreads, 8) void v71_gather_token_slice_h100_kernel(
    const float* __restrict__ enc_h,
    float* __restrict__ out,
    int start_tok,
    int count,
    int width
) {
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int w4 = width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    const auto* src4 = reinterpret_cast<const float4*>(enc_h) +
        (static_cast<Sz>(b) * static_cast<Sz>(kTokenCount) + static_cast<Sz>(start_tok + t)) *
            w4_sz;
    auto* dst4 = reinterpret_cast<float4*>(out) +
        (static_cast<Sz>(b) * static_cast<Sz>(count) + static_cast<Sz>(t)) * w4_sz;
    for (int c4 = tid; c4 < w4; c4 += kSliceThreads) {
        dst4[c4] = __ldg(src4 + c4);
    }
}

// 9. Vectorized Hopper token-slice scatter-add (float4, non-atomic, 100% coalesced).
__global__ __launch_bounds__(kSliceThreads, 8) void v71_scatter_add_token_slice_h100_kernel(
    const float* __restrict__ d_slice,
    float* __restrict__ d_enc_h,
    int start_tok,
    int count,
    int width
) {
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int w4 = width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    const auto* src4 = reinterpret_cast<const float4*>(d_slice) +
        (static_cast<Sz>(b) * static_cast<Sz>(count) + static_cast<Sz>(t)) * w4_sz;
    auto* dst4 = reinterpret_cast<float4*>(d_enc_h) +
        (static_cast<Sz>(b) * static_cast<Sz>(kTokenCount) + static_cast<Sz>(start_tok + t)) *
            w4_sz;
    for (int c4 = tid; c4 < w4; c4 += kSliceThreads) {
        dst4[c4] = f4_add(dst4[c4], __ldg(src4 + c4));
    }
}

// 10. Vectorized Hopper FP32 roles add (float4, __ldg roles cached across batch stride).
__global__ __launch_bounds__(kSliceThreads, 8) void v71_add_roles_f32_h100_kernel(
    float* __restrict__ x,
    const float* __restrict__ roles,
    int batch,
    int seq_len,
    int width
) {
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int w4 = width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    const Sz sw4 = static_cast<Sz>(seq_len) * w4_sz;
    const Sz t_off = static_cast<Sz>(t) * w4_sz;
    const auto* r4 = reinterpret_cast<const float4*>(roles) + t_off;
    auto* x4 = reinterpret_cast<float4*>(x) + t_off;
    for (int c4 = tid; c4 < w4; c4 += kSliceThreads) {
        const float4 rv = __ldg(r4 + c4);
        for (int b = static_cast<int>(blockIdx.x); b < batch; b += static_cast<int>(gridDim.x)) {
            float4* const dst = x4 + static_cast<Sz>(b) * sw4 + c4;
            *dst = f4_add(*dst, rv);
        }
    }
}

// 11. Hopper active-row critic encoder gather (float4, 0xFFFFU pad rows strictly zeroed).
__global__ __launch_bounds__(kSliceThreads, 8) void v71_critic_compact_gather_h100_kernel(
    CriticCompactEncViews v
) {
    const int i = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int w4 = v.width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    const Sz seq_sz = static_cast<Sz>(v.seq_len);
    const Sz t_sz = static_cast<Sz>(t);
    const unsigned int idx = static_cast<unsigned int>(v.active_idx[i]);
    auto* dst4 =
        reinterpret_cast<float4*>(v.enc_compact) + (static_cast<Sz>(i) * seq_sz + t_sz) * w4_sz;
    if (idx != 0xFFFFU && idx < static_cast<unsigned int>(v.batch)) {
        const auto* src4 = reinterpret_cast<const float4*>(v.enc_src) +
            (static_cast<Sz>(idx) * seq_sz + t_sz) * w4_sz;
        for (int c4 = tid; c4 < w4; c4 += kSliceThreads) {
            dst4[c4] = __ldg(src4 + c4);
        }
    } else {
        const float4 z = f4_zero();
        for (int c4 = tid; c4 < w4; c4 += kSliceThreads) {
            dst4[c4] = z;
        }
    }
}

// 12. Hopper active-row critic encoder grad scatter-add (float4, non-atomic, distinct idx).
__global__ __launch_bounds__(kSliceThreads, 8) void v71_critic_compact_scatter_h100_kernel(
    CriticCompactScatterViews v
) {
    const int i = static_cast<int>(blockIdx.x);
    const unsigned int idx = static_cast<unsigned int>(v.active_idx[i]);
    if (idx == 0xFFFFU || idx >= static_cast<unsigned int>(v.batch)) {
        return;
    }
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int w4 = v.width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    const Sz seq_sz = static_cast<Sz>(v.seq_len);
    const Sz t_sz = static_cast<Sz>(t);
    const auto* src4 = reinterpret_cast<const float4*>(v.d_enc_compact) +
        (static_cast<Sz>(i) * seq_sz + t_sz) * w4_sz;
    auto* dst4 =
        reinterpret_cast<float4*>(v.d_enc_dst) + (static_cast<Sz>(idx) * seq_sz + t_sz) * w4_sz;
    for (int c4 = tid; c4 < w4; c4 += kSliceThreads) {
        dst4[c4] = f4_add(dst4[c4], __ldg(src4 + c4));
    }
}

// 13. Hopper active-row critic val4 scatter (1 block, float4 per active row).
__global__ __launch_bounds__(kTailThreads, 4) void v71_critic_compact_scatter_val4_h100_kernel(
    const float* __restrict__ val4_compact,
    const std::uint16_t* __restrict__ active_idx,
    float* __restrict__ val4_full,
    int crit_cap,
    int batch
) {
    const auto* src4 = reinterpret_cast<const float4*>(val4_compact);
    auto* dst4 = reinterpret_cast<float4*>(val4_full);
    for (int i = static_cast<int>(threadIdx.x); i < crit_cap; i += kTailThreads) {
        const unsigned int idx = static_cast<unsigned int>(active_idx[i]);
        if (idx != 0xFFFFU && idx < static_cast<unsigned int>(batch)) {
            dst4[idx] = __ldg(src4 + i);
        }
    }
}

// 14. Hopper active-row critic dval4 gather (1 block, float4 per active row, 0xFFFFU -> 0).
__global__ __launch_bounds__(kTailThreads, 4) void v71_critic_compact_gather_dval4_h100_kernel(
    const float* __restrict__ d_val4_full,
    const std::uint16_t* __restrict__ active_idx,
    float* __restrict__ d_val4_compact,
    int crit_cap,
    int batch
) {
    const auto* src4 = reinterpret_cast<const float4*>(d_val4_full);
    auto* dst4 = reinterpret_cast<float4*>(d_val4_compact);
    for (int i = static_cast<int>(threadIdx.x); i < crit_cap; i += kTailThreads) {
        const unsigned int idx = static_cast<unsigned int>(active_idx[i]);
        dst4[i] = (idx != 0xFFFFU && idx < static_cast<unsigned int>(batch)) ? __ldg(src4 + idx)
                                                                             : f4_zero();
    }
}

// 15. Hopper coalesced single-read belief bilinear forward (rank <= 128, multiple of 4):
// 1 CTA (256 threads = 8 warps) per batch row; stages b1_seat[4,R] + b2b_seat[3,R] + biases into
// SMEM in one parallel wave, then each warp reads b1_tile / b2b_tile ONCE via coalesced float4
// and dots against all seats in registers.
__global__ __launch_bounds__(kTailThreads, 4) void v71_belief_bilinear_fwd_h100_kernel(
    BeliefV71Config cfg,
    BeliefV71FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    alignas(16) __shared__ float4 s_b1_seat[kBeliefSeatsB1][kBeliefMaxRank / 4];
    alignas(16) __shared__ float4 s_b2b_seat[kBeliefOpps][kBeliefMaxRank / 4];
    __shared__ float s_b1_bias[kBeliefSeatsB1];
    __shared__ float s_b2b_bias;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r4 = cfg.rank >> 2;
    const Sz r4_sz = static_cast<Sz>(r4);
    const float inv_sqrt_r = rsqrtf(static_cast<float>(cfg.rank));
    const bool do_b1 = (v.b1_tile != nullptr && v.b1_seat != nullptr && v.b1_logits_out != nullptr);
    const bool do_b2b =
        (v.b2b_tile != nullptr && v.b2b_seat != nullptr && v.b2b_logits_out != nullptr);

    if (warp < kBeliefSeatsB1) {
        float4 sv = f4_zero();
        if (do_b1 && lane < r4) {
            const auto* s4 = reinterpret_cast<const float4*>(v.b1_seat) +
                (static_cast<Sz>(b) * static_cast<Sz>(kBeliefSeatsB1) + static_cast<Sz>(warp)) *
                    r4_sz;
            sv = __ldg(s4 + lane);
        }
        s_b1_seat[warp][lane] = sv;
    } else if (warp < kBeliefSeatsB1 + kBeliefOpps) {
        const int o = warp - kBeliefSeatsB1;
        float4 sv = f4_zero();
        if (do_b2b && lane < r4) {
            const auto* s4 = reinterpret_cast<const float4*>(v.b2b_seat) +
                (static_cast<Sz>(b) * static_cast<Sz>(kBeliefOpps) + static_cast<Sz>(o)) * r4_sz;
            sv = __ldg(s4 + lane);
        }
        s_b2b_seat[o][lane] = sv;
    } else {
        if (lane < kBeliefSeatsB1) {
            s_b1_bias[lane] = (v.b1_bias != nullptr) ? v.b1_bias[lane] : 0.0F;
        } else if (lane == kBeliefSeatsB1) {
            s_b2b_bias = (v.b2b_bias != nullptr) ? v.b2b_bias[0] : 0.0F;
        }
    }
    __syncthreads();

    if (do_b1) {
        const float4 bs0 = s_b1_seat[0][lane];
        const float4 bs1 = s_b1_seat[1][lane];
        const float4 bs2 = s_b1_seat[2][lane];
        const float4 bs3 = s_b1_seat[3][lane];
        const float bb0 = s_b1_bias[0];
        const float bb1 = s_b1_bias[1];
        const float bb2 = s_b1_bias[2];
        const float bb3 = s_b1_bias[3];
        const auto* t4 = reinterpret_cast<const float4*>(v.b1_tile) +
            static_cast<Sz>(b) * static_cast<Sz>(kTileFaces) * r4_sz;
        const bool out_al16 = is_al(v.b1_logits_out, 15U);
        const Sz b1_row_base = static_cast<Sz>(b) * static_cast<Sz>(kTileFaces);
        for (int t = warp; t < kTileFaces; t += (kTailThreads / 32)) {
            const float4 tv =
                (lane < r4) ? ld_global_cs_f4(t4 + static_cast<Sz>(t) * r4_sz + lane) : f4_zero();
            const float d0 = warp_sum_f32(dot4_f32(tv, bs0));
            const float d1 = warp_sum_f32(dot4_f32(tv, bs1));
            const float d2 = warp_sum_f32(dot4_f32(tv, bs2));
            const float d3 = warp_sum_f32(dot4_f32(tv, bs3));
            if (lane == 0) {
                const float z0 = fmaf(d0, inv_sqrt_r, bb0);
                const float z1 = fmaf(d1, inv_sqrt_r, bb1);
                const float z2 = fmaf(d2, inv_sqrt_r, bb2);
                const float z3 = fmaf(d3, inv_sqrt_r, bb3);
                const Sz o_t = b1_row_base + static_cast<Sz>(t);
                if (out_al16) {
                    reinterpret_cast<float4*>(v.b1_logits_out)[o_t] = make_float4(z0, z1, z2, z3);
                } else {
                    float* dst = v.b1_logits_out + (o_t << 2U);
                    dst[0] = z0;
                    dst[1] = z1;
                    dst[2] = z2;
                    dst[3] = z3;
                }
            }
        }
    }

    if (do_b2b) {
        const float4 os0 = s_b2b_seat[0][lane];
        const float4 os1 = s_b2b_seat[1][lane];
        const float4 os2 = s_b2b_seat[2][lane];
        const float b2b_b = s_b2b_bias;
        const auto* t4 = reinterpret_cast<const float4*>(v.b2b_tile) +
            static_cast<Sz>(b) * static_cast<Sz>(kTileFaces) * r4_sz;
        const Sz b2b_base =
            static_cast<Sz>(b) * static_cast<Sz>(kBeliefOpps) * static_cast<Sz>(kTileFaces);
        for (int t = warp; t < kTileFaces; t += (kTailThreads / 32)) {
            const float4 tv =
                (lane < r4) ? ld_global_cs_f4(t4 + static_cast<Sz>(t) * r4_sz + lane) : f4_zero();
            const float d0 = warp_sum_f32(dot4_f32(tv, os0));
            const float d1 = warp_sum_f32(dot4_f32(tv, os1));
            const float d2 = warp_sum_f32(dot4_f32(tv, os2));
            if (lane == 0) {
                const Sz t_sz = static_cast<Sz>(t);
                v.b2b_logits_out[b2b_base + 0U * static_cast<Sz>(kTileFaces) + t_sz] =
                    fmaf(d0, inv_sqrt_r, b2b_b);
                v.b2b_logits_out[b2b_base + 1U * static_cast<Sz>(kTileFaces) + t_sz] =
                    fmaf(d1, inv_sqrt_r, b2b_b);
                v.b2b_logits_out[b2b_base + 2U * static_cast<Sz>(kTileFaces) + t_sz] =
                    fmaf(d2, inv_sqrt_r, b2b_b);
            }
        }
    }
}

// 15b. Hopper coalesced single-read belief bilinear backward (rank <= 256, multiple of 4):
// Grid: (batch, gy) with head = blockIdx.y + head_base (0 = B1, 1 = B2b), Block: 128 threads
// (4 warps). Stages d_logits and seat vectors into SMEM, reads tile vectors ONCE via streaming
// float4, writes d_tile ONCE via float4, accumulates d_seat purely in registers across tiles,
// reduces across 4 warps in SMEM (zero SMEM atomics), and emits 1 vectorized/scalar bias reduction
// per batch row.
__global__ __launch_bounds__(kSliceThreads, 8) void v71_belief_bilinear_bwd_h100_kernel(
    BeliefV71Config cfg,
    BeliefV71BwdViews v,
    int head_base
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int head = static_cast<int>(blockIdx.y) + head_base;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r4 = cfg.rank >> 2;
    const Sz r4_sz = static_cast<Sz>(r4);
    const float inv_sqrt_r = rsqrtf(static_cast<float>(cfg.rank));
    const Sz tile_base4 = static_cast<Sz>(b) * static_cast<Sz>(kTileFaces) * r4_sz;

    alignas(16) __shared__ float4 s_seat[kBeliefSeatsB1][32];
    alignas(16) __shared__ float4 s_red[kBeliefBwdWarps][kBeliefSeatsB1][32];

    alignas(16) __shared__ union {
        float4 b1[kTileFaces];

        struct {
            float g[kBeliefOpps][kTileFaces];
            float wsum[kBeliefOpps];
        } b2b;
    } s_dl;

    if (head == 0) {
        const bool do_tile = (v.db1_tile != nullptr && v.b1_seat != nullptr);
        const bool do_seat = (v.db1_seat != nullptr && v.b1_tile != nullptr);
        const Sz seat_base4 = static_cast<Sz>(b) * static_cast<Sz>(kBeliefSeatsB1) * r4_sz;

        if (warp == 0) {
            float4 g0 = f4_zero();
            float4 g1 = f4_zero();
            if (v.db1_logits != nullptr) {
                const Sz row_base = static_cast<Sz>(b) * static_cast<Sz>(kTileFaces);
                if (is_al(v.db1_logits, 15U)) {
                    const auto* g4 = reinterpret_cast<const float4*>(v.db1_logits) + row_base;
                    g0 = __ldg(g4 + lane);
                    if (lane < 2) {
                        g1 = __ldg(g4 + 32 + lane);
                    }
                } else {
                    const float* gp0 = v.db1_logits + (row_base + static_cast<Sz>(lane)) * 4U;
                    g0 = make_float4(gp0[0], gp0[1], gp0[2], gp0[3]);
                    if (lane < 2) {
                        const float* gp1 =
                            v.db1_logits + (row_base + 32U + static_cast<Sz>(lane)) * 4U;
                        g1 = make_float4(gp1[0], gp1[1], gp1[2], gp1[3]);
                    }
                }
            }
            s_dl.b1[lane] = f4_scale(g0, inv_sqrt_r);
            if (lane < 2) {
                s_dl.b1[32 + lane] = f4_scale(g1, inv_sqrt_r);
            }
            if (v.db1_bias != nullptr && v.db1_logits != nullptr) {
                const float4 loc = f4_add(g0, g1);
                const float sb0 = warp_sum_f32(loc.x);
                const float sb1 = warp_sum_f32(loc.y);
                const float sb2 = warp_sum_f32(loc.z);
                const float sb3 = warp_sum_f32(loc.w);
                if (lane == 0) {
                    if (is_al(v.db1_bias, 15U)) {
                        red_v4_nz(v.db1_bias, make_float4(sb0, sb1, sb2, sb3));
                    } else {
                        if (sb0 != 0.0F) {
                            atomicAdd(v.db1_bias + 0, sb0);
                        }
                        if (sb1 != 0.0F) {
                            atomicAdd(v.db1_bias + 1, sb1);
                        }
                        if (sb2 != 0.0F) {
                            atomicAdd(v.db1_bias + 2, sb2);
                        }
                        if (sb3 != 0.0F) {
                            atomicAdd(v.db1_bias + 3, sb3);
                        }
                    }
                }
            }
        }
        if (do_tile) {
            const auto* b1_seat4 = reinterpret_cast<const float4*>(v.b1_seat);
            const Sz s_off = seat_base4 + static_cast<Sz>(warp) * r4_sz + static_cast<Sz>(lane);
            s_seat[warp][lane] = (lane < r4) ? __ldg(b1_seat4 + s_off) : f4_zero();
        }
        __syncthreads();

        if (!do_tile && !do_seat) {
            return;
        }
        for (int r4_off = 0; r4_off < r4; r4_off += 32) {
            const int col4 = r4_off + lane;
            const bool lane_ok = (col4 < r4);
            if (r4_off > 0) {
                __syncthreads();
                if (do_tile) {
                    const auto* b1_seat4 = reinterpret_cast<const float4*>(v.b1_seat);
                    const Sz s_off =
                        seat_base4 + static_cast<Sz>(warp) * r4_sz + static_cast<Sz>(col4);
                    s_seat[warp][lane] = lane_ok ? __ldg(b1_seat4 + s_off) : f4_zero();
                    __syncthreads();
                }
            }
            const auto* b1_tile4 = do_seat ? reinterpret_cast<const float4*>(v.b1_tile) : nullptr;
            auto* db1_tile4 = do_tile ? reinterpret_cast<float4*>(v.db1_tile) : nullptr;
            float4 acc0 = f4_zero(), acc1 = f4_zero(), acc2 = f4_zero(), acc3 = f4_zero();
#pragma unroll 1
            for (int t = warp; t < kTileFaces; t += kBeliefBwdWarps) {
                const float4 g = s_dl.b1[t];
                const Sz t_off = tile_base4 + static_cast<Sz>(t) * r4_sz + static_cast<Sz>(col4);
                const float4 tv =
                    (do_seat && lane_ok) ? ld_global_cs_f4(b1_tile4 + t_off) : f4_zero();
                if (do_tile && lane_ok) {
                    float4 dt = f4_scale(s_seat[0][lane], g.x);
                    dt = f4_fma_s(g.y, s_seat[1][lane], dt);
                    dt = f4_fma_s(g.z, s_seat[2][lane], dt);
                    dt = f4_fma_s(g.w, s_seat[3][lane], dt);
                    db1_tile4[t_off] = dt;
                }
                if (do_seat && lane_ok) {
                    acc0 = f4_fma_s(g.x, tv, acc0);
                    acc1 = f4_fma_s(g.y, tv, acc1);
                    acc2 = f4_fma_s(g.z, tv, acc2);
                    acc3 = f4_fma_s(g.w, tv, acc3);
                }
            }
            if (do_seat) {
                s_red[warp][0][lane] = acc0;
                s_red[warp][1][lane] = acc1;
                s_red[warp][2][lane] = acc2;
                s_red[warp][3][lane] = acc3;
                __syncthreads();
                if (lane_ok) {
                    auto* db1_seat4 = reinterpret_cast<float4*>(v.db1_seat);
                    float4 sum = f4_add(s_red[0][warp][lane], s_red[1][warp][lane]);
                    sum = f4_add(sum, s_red[2][warp][lane]);
                    sum = f4_add(sum, s_red[3][warp][lane]);
                    db1_seat4[seat_base4 + static_cast<Sz>(warp) * r4_sz + static_cast<Sz>(col4)] =
                        sum;
                }
            }
        }
        return;
    }

    const bool do_tile = (v.db2b_tile != nullptr && v.b2b_seat != nullptr);
    const bool do_seat = (v.db2b_seat != nullptr && v.b2b_tile != nullptr);
    const Sz seat_base4 = static_cast<Sz>(b) * static_cast<Sz>(kBeliefOpps) * r4_sz;

    if (warp < kBeliefOpps) {
        float g0 = 0.0F;
        float g1 = 0.0F;
        if (v.db2b_logits != nullptr) {
            const Sz row_base =
                (static_cast<Sz>(b) * static_cast<Sz>(kBeliefOpps) + static_cast<Sz>(warp)) *
                static_cast<Sz>(kTileFaces);
            g0 = __ldg(v.db2b_logits + row_base + static_cast<Sz>(lane));
            if (lane < 2) {
                g1 = __ldg(v.db2b_logits + row_base + 32U + static_cast<Sz>(lane));
            }
        }
        s_dl.b2b.g[warp][lane] = g0 * inv_sqrt_r;
        if (lane < 2) {
            s_dl.b2b.g[warp][32 + lane] = g1 * inv_sqrt_r;
        }
        if (v.db2b_bias != nullptr && v.db2b_logits != nullptr) {
            const float wsum = warp_sum_f32(g0 + g1);
            if (lane == 0) {
                s_dl.b2b.wsum[warp] = wsum;
            }
        }
        if (do_tile) {
            const auto* b2b_seat4 = reinterpret_cast<const float4*>(v.b2b_seat);
            const Sz s_off = seat_base4 + static_cast<Sz>(warp) * r4_sz + static_cast<Sz>(lane);
            s_seat[warp][lane] = (lane < r4) ? __ldg(b2b_seat4 + s_off) : f4_zero();
        }
    }
    __syncthreads();

    if (tid == 0 && v.db2b_bias != nullptr && v.db2b_logits != nullptr) {
        const float sum_b = s_dl.b2b.wsum[0] + s_dl.b2b.wsum[1] + s_dl.b2b.wsum[2];
        if (sum_b != 0.0F) {
            atomicAdd(&v.db2b_bias[0], sum_b);
        }
    }

    if (!do_tile && !do_seat) {
        return;
    }
    for (int r4_off = 0; r4_off < r4; r4_off += 32) {
        const int col4 = r4_off + lane;
        const bool lane_ok = (col4 < r4);
        if (r4_off > 0) {
            __syncthreads();
            if (do_tile) {
                if (warp < kBeliefOpps) {
                    const auto* b2b_seat4 = reinterpret_cast<const float4*>(v.b2b_seat);
                    const Sz s_off =
                        seat_base4 + static_cast<Sz>(warp) * r4_sz + static_cast<Sz>(col4);
                    s_seat[warp][lane] = lane_ok ? __ldg(b2b_seat4 + s_off) : f4_zero();
                }
                __syncthreads();
            }
        }
        const auto* b2b_tile4 = do_seat ? reinterpret_cast<const float4*>(v.b2b_tile) : nullptr;
        auto* db2b_tile4 = do_tile ? reinterpret_cast<float4*>(v.db2b_tile) : nullptr;
        float4 acc0 = f4_zero(), acc1 = f4_zero(), acc2 = f4_zero();
#pragma unroll 1
        for (int t = warp; t < kTileFaces; t += kBeliefBwdWarps) {
            const float g0 = s_dl.b2b.g[0][t];
            const float g1 = s_dl.b2b.g[1][t];
            const float g2 = s_dl.b2b.g[2][t];
            const Sz t_off = tile_base4 + static_cast<Sz>(t) * r4_sz + static_cast<Sz>(col4);
            const float4 tv = (do_seat && lane_ok) ? ld_global_cs_f4(b2b_tile4 + t_off) : f4_zero();
            if (do_tile && lane_ok) {
                float4 dt = f4_scale(s_seat[0][lane], g0);
                dt = f4_fma_s(g1, s_seat[1][lane], dt);
                dt = f4_fma_s(g2, s_seat[2][lane], dt);
                db2b_tile4[t_off] = dt;
            }
            if (do_seat && lane_ok) {
                acc0 = f4_fma_s(g0, tv, acc0);
                acc1 = f4_fma_s(g1, tv, acc1);
                acc2 = f4_fma_s(g2, tv, acc2);
            }
        }
        if (do_seat) {
            s_red[warp][0][lane] = acc0;
            s_red[warp][1][lane] = acc1;
            s_red[warp][2][lane] = acc2;
            __syncthreads();
            if (warp < kBeliefOpps && lane_ok) {
                auto* db2b_seat4 = reinterpret_cast<float4*>(v.db2b_seat);
                float4 sum = f4_add(s_red[0][warp][lane], s_red[1][warp][lane]);
                sum = f4_add(sum, s_red[2][warp][lane]);
                sum = f4_add(sum, s_red[3][warp][lane]);
                db2b_seat4[seat_base4 + static_cast<Sz>(warp) * r4_sz + static_cast<Sz>(col4)] =
                    sum;
            }
        }
    }
}

// 16. Hopper vectorized scorer dot+softcap backward (width <= 512, multiple of 4):
// 128 threads/CTA (each owns 1 float4 = 4 cols, covering W=512 in 1 pass), persistent 1-wave grid
// (sm*8) with balanced <=1-row-imbalance contiguous slices, warp-0 computes 32 tanhf() per batch
// in parallel (512x fewer tanhf calls), w3 cached in regs, and red.global.v4.f32.add for dw3.
__global__ __launch_bounds__(kSliceThreads, 8) void v71_scorer_dot_softcap_bwd_h100_kernel(
    SoftCapConfig cfg,
    SoftCapBwdViews v
) {
    __shared__ float s_dz_rstd[kScBwdBatch];
    __shared__ float s_z_rstd_iw[kScBwdBatch];

    const int eff_cap = (cfg.cand_cap >= cfg.total_cands) ? cfg.cand_cap : cfg.total_cands;
    const int bid = static_cast<int>(blockIdx.x);
    const int n_ctas = static_cast<int>(gridDim.x);
    const int q = eff_cap / n_ctas;
    const int rem = eff_cap - q * n_ctas;
    const int row_beg = bid * q + ((bid < rem) ? bid : rem);
    const int row_end = row_beg + q + ((bid < rem) ? 1 : 0);
    if (row_beg >= row_end) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int w4 = cfg.width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    const bool act = (tid < w4);
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const bool use_cap = (cfg.softcap > 0.0F);
    const float inv_cap = use_cap ? (1.0F / cfg.softcap) : 0.0F;

    const float4 wv =
        (act && v.w3 != nullptr) ? __ldg(reinterpret_cast<const float4*>(v.w3) + tid) : f4_zero();
    const auto* h1_4 = (v.h1 != nullptr) ? reinterpret_cast<const float4*>(v.h1) : nullptr;
    auto* dh1_4 = (v.dh1_out != nullptr) ? reinterpret_cast<float4*>(v.dh1_out) : nullptr;
    float4 acc_dw3 = f4_zero();

    for (int r0 = row_beg; r0 < row_end; r0 += kScBwdBatch) {
        const int n_batch = (row_end - r0 < kScBwdBatch) ? (row_end - r0) : kScBwdBatch;
        const int n_valid = (r0 < cfg.total_cands)
            ? ((cfg.total_cands - r0 < n_batch) ? (cfg.total_cands - r0) : n_batch)
            : 0;
        if (n_valid > 0) {
            if (tid < n_valid) {
                const int r = r0 + tid;
                const float z = v.z_raw[r];
                const float rstd = v.h1_rstd[r];
                const float th = use_cap ? tanhf(z * inv_cap) : 0.0F;
                const float dz = use_cap ? (v.d_logits[r] * (1.0F - th * th)) : v.d_logits[r];
                s_dz_rstd[tid] = dz * rstd;
                s_z_rstd_iw[tid] = z * rstd * inv_w;
            }
            __syncthreads();
            if (act) {
                for (int k = 0; k < n_valid; ++k) {
                    const float a = s_dz_rstd[k];
                    const float b = s_z_rstd_iw[k];
                    const Sz off4 = static_cast<Sz>(r0 + k) * w4_sz + static_cast<Sz>(tid);
                    const float4 hv = ld_global_cs_f4(h1_4 + off4);
                    if (dh1_4 != nullptr) {
                        dh1_4[off4] = f4_scale(f4_fma_s(-b, hv, wv), a);
                    }
                    acc_dw3 = f4_fma_s(a, hv, acc_dw3);
                }
            }
            if (r0 + kScBwdBatch < row_end) {
                __syncthreads();
            }
        }
        if (dh1_4 != nullptr && act) {
            const float4 zero4 = f4_zero();
            for (int k = n_valid; k < n_batch; ++k) {
                dh1_4[static_cast<Sz>(r0 + k) * w4_sz + static_cast<Sz>(tid)] = zero4;
            }
        }
    }

    if (v.dw3_out != nullptr && act) {
        float* dst = v.dw3_out + (static_cast<Sz>(tid) << 2U);
        if (is_al(v.dw3_out, 15U)) {
            red_v4_nz(dst, acc_dw3);
        } else {
            if (acc_dw3.x != 0.0F) {
                atomicAdd(dst + 0, acc_dw3.x);
            }
            if (acc_dw3.y != 0.0F) {
                atomicAdd(dst + 1, acc_dw3.y);
            }
            if (acc_dw3.z != 0.0F) {
                atomicAdd(dst + 2, acc_dw3.z);
            }
            if (acc_dw3.w != 0.0F) {
                atomicAdd(dst + 3, acc_dw3.w);
            }
        }
    }
}

// 17. Hopper fused stem roles add + post-norm RMSNorm forward (width <= 512, multiple of 4):
// Eliminates 81.8 MB intermediate RMW + 1 launch by updating stem_pre += roles[t] and emitting
// stem_rstd + v_bank0_bf16 in a single 4-warp-per-CTA pass.
__global__ __launch_bounds__(kSliceThreads, 8) void v71_stem_roles_rmsnorm_fwd_h100_kernel(
    StemRolesNormH100Views v
) {
    alignas(16) __shared__ float4 s_g[kW512 / 4];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int w4 = v.width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    if (v.norm_gamma != nullptr) {
        s_g[tid] = (tid < w4) ? __ldg(reinterpret_cast<const float4*>(v.norm_gamma) + tid)
                              : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
        __syncthreads();
    }

    const int total_rows = v.batch * v.seq_len;
    const int row0 = static_cast<int>(blockIdx.x) * kRmsFwdWarps + warp;
    const int r_str = static_cast<int>(gridDim.x) * kRmsFwdWarps;
    const float inv_w = 1.0F / static_cast<float>(v.width);
    const auto* roles4 = reinterpret_cast<const float4*>(v.roles);
    const bool has_g = (v.norm_gamma != nullptr);

    int t = (v.seq_len > 0) ? (row0 % v.seq_len) : 0;
    const int t_step = (v.seq_len > 0) ? (r_str % v.seq_len) : 0;

    for (int row = row0; row < total_rows; row += r_str) {
        const Sz r_off4 = static_cast<Sz>(row) * w4_sz;
        const Sz t_off4 = static_cast<Sz>(t) * w4_sz;
        auto* stem4 = reinterpret_cast<float4*>(v.stem_pre) + r_off4;
        const auto* r4_row = roles4 + t_off4;
        auto* out2 = reinterpret_cast<uint2*>(v.v_bank0_bf16) + r_off4;
        float4 x[4];
        float sq = 0.0F;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = lane + k * 32;
            if (i4 < w4) {
                const float4 xv = f4_add(stem4[i4], __ldg(r4_row + i4));
                x[k] = xv;
                stem4[i4] = xv;
                sq += dot4_f32(xv, xv);
            } else {
                x[k] = f4_zero();
            }
        }
        const float rs = rsqrtf(warp_sum_f32(sq) * inv_w + v.rms_eps);
        if (lane == 0 && v.stem_rstd != nullptr) {
            v.stem_rstd[row] = rs;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = lane + k * 32;
            if (i4 < w4) {
                const float4 y = has_g ? f4_scale(f4_mul(x[k], s_g[i4]), rs) : f4_scale(x[k], rs);
                out2[i4] = make_uint2(f2u(y.x, y.y), f2u(y.z, y.w));
            }
        }
        t += t_step;
        if (t >= v.seq_len) {
            t -= v.seq_len;
        }
    }
}

// 18. Hopper fused scorer residual add + RMSNorm forward (width <= 512, multiple of 4):
// Fuses add_inplace_f32(desc_out, edit_act) + score_n0 RMSNorm into one pass.
__global__ __launch_bounds__(kSliceThreads, 8) void v71_scorer_add_rmsnorm_fwd_h100_kernel(
    ScorerAddNormH100Views v
) {
    alignas(16) __shared__ float4 s_g[kW512 / 4];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int w4 = v.width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    const bool has_g = (v.norm_gamma != nullptr);
    if (has_g) {
        s_g[tid] = (tid < w4) ? __ldg(reinterpret_cast<const float4*>(v.norm_gamma) + tid)
                              : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
        __syncthreads();
    }

    const int row0 = static_cast<int>(blockIdx.x) * kRmsFwdWarps + warp;
    const int r_str = static_cast<int>(gridDim.x) * kRmsFwdWarps;
    const float inv_w = 1.0F / static_cast<float>(v.width);

    for (int row = row0; row < v.rows; row += r_str) {
        const Sz r_off4 = static_cast<Sz>(row) * w4_sz;
        auto* dst4 = reinterpret_cast<float4*>(v.dst_in_out) + r_off4;
        const auto* add4 = reinterpret_cast<const float4*>(v.add_in) + r_off4;
        auto* yf4 =
            (v.y_f32_out != nullptr) ? (reinterpret_cast<float4*>(v.y_f32_out) + r_off4) : nullptr;
        auto* yb2 =
            (v.y_bf16_out != nullptr) ? (reinterpret_cast<uint2*>(v.y_bf16_out) + r_off4) : nullptr;
        float4 x[4];
        float sq = 0.0F;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = lane + k * 32;
            if (i4 < w4) {
                const float4 xv = f4_add(dst4[i4], ld_global_cs_f4(add4 + i4));
                x[k] = xv;
                dst4[i4] = xv;
                sq += dot4_f32(xv, xv);
            } else {
                x[k] = f4_zero();
            }
        }
        const float rs = rsqrtf(warp_sum_f32(sq) * inv_w + v.rms_eps);
        if (lane == 0 && v.rstd_out != nullptr) {
            v.rstd_out[row] = rs;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = lane + k * 32;
            if (i4 < w4) {
                const float4 y = has_g ? f4_scale(f4_mul(x[k], s_g[i4]), rs) : f4_scale(x[k], rs);
                if (yf4 != nullptr) {
                    yf4[i4] = y;
                }
                if (yb2 != nullptr) {
                    yb2[i4] = make_uint2(f2u(y.x, y.y), f2u(y.z, y.w));
                }
            }
        }
    }
}

}  // namespace

bool try_launch_v71_qk_rmsnorm_fwd_bf16_h100(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4FwdViews& v,
    cudaStream_t stream
) {
    const int w = cfg.heads * cfg.head_dim;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * w);
    const bool ok = (cfg.rows > 0) && (cfg.heads == kW512Heads) && (cfg.head_dim == kHd64) &&
        (stride >= 4 * w) && ((stride & 7) == 0) && (v.qgkv_bf16 != nullptr) &&
        (v.q_norm_bf16 != nullptr) && (v.k_norm_bf16 != nullptr) && is_al(v.qgkv_bf16, 15U) &&
        is_al(v.q_norm_bf16, 15U) && is_al(v.k_norm_bf16, 15U) && is_al(v.q_gamma, 15U) &&
        is_al(v.k_gamma, 15U);
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + kQkRowsPerCta - 1) / kQkRowsPerCta;
    const auto gx =
        static_cast<unsigned int>(std::min(rb, std::max(256, query_cur_sm_count() * 8)));
    v71_qk_rmsnorm_fwd_bf16_h100_w512_hd64_kernel<<<gx, kTailThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_scorer_edit_gather_fwd_h100(
    const ScorerEditV71Config& cfg,
    const ScorerEditV71FwdViews& v,
    cudaStream_t stream
) {
    const bool has_out = (v.edit_in_out != nullptr) || (v.desc_in_out != nullptr) ||
        (v.edit_in_bf16_out != nullptr) || (v.desc_in_bf16_out != nullptr);
    const bool ok = (cfg.batch > 0) && (cfg.total_cands > 0) && (cfg.width == kW512) && has_out &&
        (v.enc_h != nullptr) && (v.desc_i8 != nullptr) && (v.offsets != nullptr) &&
        (v.legal_count != nullptr) && (v.kind_emb != nullptr) && (v.null_tile != nullptr) &&
        is_al(v.enc_h, 15U) && is_al(v.desc_i8, 15U) && is_al(v.kind_emb, 15U) &&
        is_al(v.null_tile, 15U) && is_al(v.edit_in_out, 15U) && is_al(v.desc_in_out, 15U) &&
        is_al(v.edit_in_bf16_out, 15U) && is_al(v.desc_in_bf16_out, 15U);
    if (!ok) {
        return false;
    }
    const auto gx = static_cast<unsigned int>(cfg.batch);
    v71_scorer_edit_gather_fwd_h100_kernel<<<gx, kScorerThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_scorer_edit_gather_bwd_h100(
    const ScorerEditV71Config& cfg,
    const ScorerEditV71BwdViews& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.batch > 0) && (cfg.total_cands > 0) && (cfg.width == kW512) &&
        (v.desc_i8 != nullptr) && (v.offsets != nullptr) && (v.legal_count != nullptr) &&
        ((v.d_edit_in != nullptr) || (v.d_desc_in != nullptr)) && is_al(v.desc_i8, 15U) &&
        is_al(v.d_edit_in, 7U) && is_al(v.d_desc_in, 7U) && is_al(v.d_enc_h, 7U) &&
        is_al(v.d_kind_emb, 7U) && is_al(v.d_null_tile, 7U);
    if (!ok) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(cfg.batch), 4U);
    v71_scorer_edit_gather_bwd_h100_kernel<<<grid, kScorerThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_bc_gather_payload_h100(
    const BcV71GatherConfig& cfg,
    const BcV71GatherViews& v,
    cudaStream_t stream
) {
    const bool tok_ok =
        (cfg.token_elems == 0) || ((cfg.token_elems > 0) && ((cfg.token_elems & 7) == 0));
    const bool ok = (cfg.batch > 0) && (v.row_idx != nullptr) && tok_ok && is_al(v.src_tok, 15U) &&
        is_al(v.dst_tok_f32, 15U) && is_al(v.src_desc, 15U) && is_al(v.dst_desc, 15U);
    if (!ok) {
        return false;
    }
    const auto gx = static_cast<unsigned int>(cfg.batch);
    v71_bc_gather_payload_h100_kernel<<<gx, kTailThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_roles_bwd_accum_h100(
    const float* d_stem,
    float* d_roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream
) {
    const bool ok = (batch > 0) && (seq_len > 0) && (width > 0) && ((width & 3) == 0) &&
        (d_stem != nullptr) && (d_roles != nullptr) && is_al(d_stem, 15U) && is_al(d_roles, 15U);
    if (!ok) {
        return false;
    }
    const dim3 grid =
        make_splitk_grid((static_cast<Sz>(seq_len) * static_cast<Sz>(width)) >> 2U, batch);
    v71_roles_bwd_accum_h100_kernel<<<grid, kTailThreads, 0U, stream>>>(
        d_stem,
        d_roles,
        batch,
        seq_len,
        width
    );
    return true;
}

bool try_launch_v71_bias_bwd_accum_h100(
    const float* dy,
    float* dbias,
    int rows,
    int cols,
    cudaStream_t stream
) {
    const bool ok = (rows > 0) && (cols > 0) && ((cols & 3) == 0) && (dy != nullptr) &&
        (dbias != nullptr) && is_al(dy, 15U) && is_al(dbias, 15U);
    if (!ok) {
        return false;
    }
    const unsigned int cols4 = static_cast<unsigned int>(cols >> 2);
    const unsigned int bx =
        (cols4 <= 32U) ? 32U : ((cols4 <= 64U) ? 64U : ((cols4 <= 128U) ? 128U : 256U));
    const unsigned int by = static_cast<unsigned int>(kTailThreads) / bx;
    const unsigned int gx = (cols4 + bx - 1U) / bx;
    const unsigned int rb = (static_cast<unsigned int>(rows) + by - 1U) / by;
    const int cap = std::max(256, query_cur_sm_count() * 4);
    const unsigned int gy = std::min(rb, std::max(1U, static_cast<unsigned int>(cap) / gx));
    v71_bias_bwd_accum_h100_kernel<<<dim3(gx, gy), dim3(bx, by), 0U, stream>>>(
        dy,
        dbias,
        rows,
        cols
    );
    return true;
}

bool try_launch_v71_roles_and_bias_bwd_accum_bf16_h100(
    const Bf16* d_stem_bf16,
    float* d_roles,
    float* d_bias,
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream
) {
    const bool ok = (batch > 0) && (seq_len > 0) && (width > 0) && (width <= kW512) &&
        ((width & 7) == 0) && (d_stem_bf16 != nullptr) &&
        ((d_roles != nullptr) || (d_bias != nullptr)) && is_al(d_stem_bf16, 15U) &&
        is_al(d_roles, 15U) && is_al(d_bias, 15U);
    if (!ok) {
        return false;
    }
    const dim3 grid =
        make_splitk_grid(static_cast<Sz>(seq_len) * static_cast<Sz>(width >> 3), batch);
    v71_roles_and_bias_bwd_accum_bf16_h100_kernel<<<grid, kTailThreads, 0U, stream>>>(
        d_stem_bf16,
        d_roles,
        d_bias,
        batch,
        seq_len,
        width
    );
    return true;
}

bool try_launch_v71_gather_token_slice_h100(
    const float* enc_h,
    float* out,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t stream
) {
    const bool ok = (batch > 0) && (count > 0) && (start_tok >= 0) &&
        (start_tok + count <= kTokenCount) && (width > 0) && ((width & 3) == 0) &&
        (enc_h != nullptr) && (out != nullptr) && is_al(enc_h, 15U) && is_al(out, 15U);
    if (!ok) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(count));
    v71_gather_token_slice_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(
        enc_h,
        out,
        start_tok,
        count,
        width
    );
    return true;
}

bool try_launch_v71_scatter_add_token_slice_h100(
    const float* d_slice,
    float* d_enc_h,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t stream
) {
    const bool ok = (batch > 0) && (count > 0) && (start_tok >= 0) &&
        (start_tok + count <= kTokenCount) && (width > 0) && ((width & 3) == 0) &&
        (d_slice != nullptr) && (d_enc_h != nullptr) && is_al(d_slice, 15U) && is_al(d_enc_h, 15U);
    if (!ok) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(count));
    v71_scatter_add_token_slice_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(
        d_slice,
        d_enc_h,
        start_tok,
        count,
        width
    );
    return true;
}

bool try_launch_v71_add_roles_f32_h100(
    float* x,
    const float* roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream
) {
    const bool ok = (batch > 0) && (seq_len > 0) && (seq_len <= 65535) && (width > 0) &&
        ((width & 3) == 0) && (x != nullptr) && (roles != nullptr) && is_al(x, 15U) &&
        is_al(roles, 15U);
    if (!ok) {
        return false;
    }
    const int target = std::max(256, query_cur_sm_count() * 12);
    const int gx = std::min(batch, std::max(1, (target + seq_len - 1) / seq_len));
    const dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(seq_len));
    v71_add_roles_f32_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(
        x,
        roles,
        batch,
        seq_len,
        width
    );
    return true;
}

bool try_launch_v71_critic_compact_gather_h100(
    const CriticCompactEncViews& v,
    cudaStream_t stream
) {
    const bool ok = (v.batch > 0) && (v.crit_cap > 0) && (v.seq_len > 0) && (v.seq_len <= 65535) &&
        (v.width > 0) && ((v.width & 3) == 0) && (v.enc_src != nullptr) &&
        (v.active_idx != nullptr) && (v.enc_compact != nullptr) && is_al(v.enc_src, 15U) &&
        is_al(v.enc_compact, 15U);
    if (!ok) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(v.crit_cap), static_cast<unsigned int>(v.seq_len));
    v71_critic_compact_gather_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(v);
    return true;
}

bool try_launch_v71_critic_compact_scatter_h100(
    const CriticCompactScatterViews& v,
    cudaStream_t stream
) {
    const bool ok = (v.batch > 0) && (v.crit_cap > 0) && (v.seq_len > 0) && (v.seq_len <= 65535) &&
        (v.width > 0) && ((v.width & 3) == 0) && (v.d_enc_compact != nullptr) &&
        (v.active_idx != nullptr) && (v.d_enc_dst != nullptr) && is_al(v.d_enc_compact, 15U) &&
        is_al(v.d_enc_dst, 15U);
    if (!ok) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(v.crit_cap), static_cast<unsigned int>(v.seq_len));
    v71_critic_compact_scatter_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(v);
    return true;
}

bool try_launch_v71_critic_compact_scatter_val4_h100(
    const float* val4_compact,
    const std::uint16_t* active_idx,
    float* val4_full,
    int crit_cap,
    int batch,
    cudaStream_t stream
) {
    const bool ok = (crit_cap > 0) && (batch > 0) && (val4_compact != nullptr) &&
        (active_idx != nullptr) && (val4_full != nullptr) && is_al(val4_compact, 15U) &&
        is_al(val4_full, 15U);
    if (!ok) {
        return false;
    }
    v71_critic_compact_scatter_val4_h100_kernel<<<1U, kTailThreads, 0U, stream>>>(
        val4_compact,
        active_idx,
        val4_full,
        crit_cap,
        batch
    );
    return true;
}

bool try_launch_v71_critic_compact_gather_dval4_h100(
    const float* d_val4_full,
    const std::uint16_t* active_idx,
    float* d_val4_compact,
    int crit_cap,
    int batch,
    cudaStream_t stream
) {
    const bool ok = (crit_cap > 0) && (batch > 0) && (d_val4_full != nullptr) &&
        (active_idx != nullptr) && (d_val4_compact != nullptr) && is_al(d_val4_full, 15U) &&
        is_al(d_val4_compact, 15U);
    if (!ok) {
        return false;
    }
    v71_critic_compact_gather_dval4_h100_kernel<<<1U, kTailThreads, 0U, stream>>>(
        d_val4_full,
        active_idx,
        d_val4_compact,
        crit_cap,
        batch
    );
    return true;
}

bool try_launch_v71_belief_bilinear_fwd_h100(
    const BeliefV71Config& cfg,
    const BeliefV71FwdViews& v,
    cudaStream_t stream
) {
    const bool has_b1 =
        (v.b1_tile != nullptr && v.b1_seat != nullptr && v.b1_logits_out != nullptr);
    const bool has_b2b =
        (v.b2b_tile != nullptr && v.b2b_seat != nullptr && v.b2b_logits_out != nullptr);
    const bool b1_ok = !has_b1 || (is_al(v.b1_tile, 15U) && is_al(v.b1_seat, 15U));
    const bool b2b_ok = !has_b2b || (is_al(v.b2b_tile, 15U) && is_al(v.b2b_seat, 15U));
    const bool ok = (cfg.batch > 0) && (cfg.rank > 0) && (cfg.rank <= kBeliefMaxRank) &&
        ((cfg.rank & 3) == 0) && (has_b1 || has_b2b) && b1_ok && b2b_ok;
    if (!ok) {
        return false;
    }
    v71_belief_bilinear_fwd_h100_kernel<<<
        static_cast<unsigned int>(cfg.batch),
        kTailThreads,
        0U,
        stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_belief_bilinear_bwd_h100(
    const BeliefV71Config& cfg,
    const BeliefV71BwdViews& v,
    cudaStream_t stream
) {
    const bool do_b1_tile = (v.db1_tile != nullptr && v.b1_seat != nullptr);
    const bool do_b1_seat = (v.db1_seat != nullptr && v.b1_tile != nullptr);
    const bool do_b1_bias = (v.db1_bias != nullptr && v.db1_logits != nullptr);
    const bool do_b1_any = do_b1_tile || do_b1_seat || do_b1_bias;

    const bool do_b2b_tile = (v.db2b_tile != nullptr && v.b2b_seat != nullptr);
    const bool do_b2b_seat = (v.db2b_seat != nullptr && v.b2b_tile != nullptr);
    const bool do_b2b_bias = (v.db2b_bias != nullptr && v.db2b_logits != nullptr);
    const bool do_b2b_any = do_b2b_tile || do_b2b_seat || do_b2b_bias;

    const bool b1_ok = (!do_b1_tile || (is_al(v.db1_tile, 15U) && is_al(v.b1_seat, 15U))) &&
        (!do_b1_seat || (is_al(v.db1_seat, 15U) && is_al(v.b1_tile, 15U)));
    const bool b2b_ok = (!do_b2b_tile || (is_al(v.db2b_tile, 15U) && is_al(v.b2b_seat, 15U))) &&
        (!do_b2b_seat || (is_al(v.db2b_seat, 15U) && is_al(v.b2b_tile, 15U)));
    const bool ok = (cfg.batch > 0) && (cfg.rank > 0) && (cfg.rank <= kBeliefBwdMaxRank) &&
        ((cfg.rank & 3) == 0) && b1_ok && b2b_ok;
    if (!ok) {
        return false;
    }
    if (!do_b1_any && !do_b2b_any) {
        return true;
    }
    const unsigned int gy = (do_b1_any && do_b2b_any) ? 2U : 1U;
    const int head_base = do_b1_any ? 0 : 1;
    const dim3 grid(static_cast<unsigned int>(cfg.batch), gy);
    v71_belief_bilinear_bwd_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(cfg, v, head_base);
    return true;
}

bool try_launch_v71_scorer_dot_softcap_bwd_h100(
    const SoftCapConfig& cfg,
    const SoftCapBwdViews& v,
    cudaStream_t stream
) {
    const int eff_cap = (cfg.cand_cap >= cfg.total_cands) ? cfg.cand_cap : cfg.total_cands;
    const bool active_ok = (cfg.total_cands <= 0) ||
        (v.w3 != nullptr && v.h1 != nullptr && v.h1_rstd != nullptr && v.z_raw != nullptr &&
         v.d_logits != nullptr);
    const bool ok = (eff_cap > 0) && (cfg.width > 0) && (cfg.width <= kW512) &&
        ((cfg.width & 3) == 0) && active_ok && is_al(v.h1, 15U) && is_al(v.w3, 15U) &&
        is_al(v.dh1_out, 15U);
    if (!ok) {
        return false;
    }
    const int cap = std::max(1, query_cur_sm_count() * 8);
    const unsigned int grid = static_cast<unsigned int>(std::min(eff_cap, cap));
    v71_scorer_dot_softcap_bwd_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_stem_roles_rmsnorm_fwd_h100(
    const StemRolesNormH100Views& v,
    cudaStream_t stream
) {
    const bool ok = (v.batch > 0) && (v.seq_len > 0) && (v.width > 0) && (v.width <= kW512) &&
        ((v.width & 3) == 0) && (v.stem_pre != nullptr) && (v.roles != nullptr) &&
        (v.v_bank0_bf16 != nullptr) && is_al(v.stem_pre, 15U) && is_al(v.roles, 15U) &&
        is_al(v.norm_gamma, 15U) && is_al(v.v_bank0_bf16, 7U);
    if (!ok) {
        return false;
    }
    const int total_rows = v.batch * v.seq_len;
    const int rb = (total_rows + kRmsFwdWarps - 1) / kRmsFwdWarps;
    const int cap = std::max(1, query_cur_sm_count() * 8);
    const unsigned int grid = static_cast<unsigned int>(std::min(rb, cap));
    v71_stem_roles_rmsnorm_fwd_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(v);
    return true;
}

bool try_launch_v71_scorer_add_rmsnorm_fwd_h100(
    const ScorerAddNormH100Views& v,
    cudaStream_t stream
) {
    const bool ok = (v.rows > 0) && (v.width > 0) && (v.width <= kW512) && ((v.width & 3) == 0) &&
        (v.dst_in_out != nullptr) && (v.add_in != nullptr) &&
        ((v.y_f32_out != nullptr) || (v.y_bf16_out != nullptr)) && is_al(v.dst_in_out, 15U) &&
        is_al(v.add_in, 15U) && is_al(v.norm_gamma, 15U) && is_al(v.y_f32_out, 15U) &&
        is_al(v.y_bf16_out, 7U);
    if (!ok) {
        return false;
    }
    const int rb = (v.rows + kRmsFwdWarps - 1) / kRmsFwdWarps;
    const int cap = std::max(1, query_cur_sm_count() * 8);
    const unsigned int grid = static_cast<unsigned int>(std::min(rb, cap));
    v71_scorer_add_rmsnorm_fwd_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(v);
    return true;
}

}  // namespace hydra3::v71::kernels
