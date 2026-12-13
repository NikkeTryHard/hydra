#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/v72/v72_heads.hpp"

namespace hydra3::v72 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kMaxSeq = 39;

__device__ __forceinline__ float2 u32_to_f2(U32 u) noexcept {
    __nv_bfloat162 b;
    *reinterpret_cast<U32*>(&b) = u;
    return __bfloat1622float2(b);
}

__device__ __forceinline__ U32 f2_to_u32(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ void add_u4_to_f8(float acc[8], uint4 u) noexcept {
    const float2 f0 = u32_to_f2(u.x);
    const float2 f1 = u32_to_f2(u.y);
    const float2 f2 = u32_to_f2(u.z);
    const float2 f3 = u32_to_f2(u.w);
    acc[0] += f0.x;
    acc[1] += f0.y;
    acc[2] += f1.x;
    acc[3] += f1.y;
    acc[4] += f2.x;
    acc[5] += f2.y;
    acc[6] += f3.x;
    acc[7] += f3.y;
}

__device__ __forceinline__ void atomic_add_f8(float* dst, const float v[8]) noexcept {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        atomicAdd(dst + i, v[i]);
    }
}

__device__ __forceinline__ void non_atomic_add_f8(float* dst, const float v[8]) noexcept {
    float4 lo = *reinterpret_cast<const float4*>(dst);
    float4 hi = *reinterpret_cast<const float4*>(dst + 4);
    lo.x += v[0];
    lo.y += v[1];
    lo.z += v[2];
    lo.w += v[3];
    hi.x += v[4];
    hi.y += v[5];
    hi.z += v[6];
    hi.w += v[7];
    *reinterpret_cast<float4*>(dst) = lo;
    *reinterpret_cast<float4*>(dst + 4) = hi;
}

struct DecodedDescV72 {
    int kind;
    int src;
    int pri;
    bool src_ok;
    bool pri_ok;
    U32 scal_mask;
    int uniq_cnt;
    U32 uniq_face_pack;
    U32 uniq_n_pack;
    U32 uniq_red_mask;
};

__device__ __forceinline__ DecodedDescV72 decode_desc_v72(const std::int8_t* row) noexcept {
    DecodedDescV72 d{};
    const int kr = static_cast<int>(row[1]);
    d.kind = (kr < 0) ? 0 : ((kr >= kV72ActionKindCount) ? (kV72ActionKindCount - 1) : kr);
    d.src = static_cast<int>(row[2]);
    d.src_ok = (d.src >= 0 && d.src < kV72SeatTokens);
    d.pri = static_cast<int>(row[3]);
    d.pri_ok = (d.pri >= 0 && d.pri < kV72TileFaces);

    U32 sm = ((d.pri_ok && static_cast<int>(row[4]) > 0) ? 1U : 0U) |
        ((static_cast<int>(row[5]) > 0) ? 2U : 0U) | ((static_cast<int>(row[6]) > 0) ? 4U : 0U) |
        ((static_cast<int>(row[15]) > 0) ? 8U : 0U) | (d.src_ok ? 16U : 0U) | (d.pri_ok ? 32U : 0U);

    U32 rem_pack = 0xFFFFFFFFU;
    U32 rred_mask = 0U;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rf = static_cast<int>(row[7 + j]);
        const unsigned int ju = static_cast<unsigned int>(j);
        if (rf >= 0 && rf < kV72TileFaces) {
            rem_pack &= ~(0xFFU << (ju * 8U));
            rem_pack |= (static_cast<U32>(rf) << (ju * 8U));
            sm |= (1U << (6U + ju));
            if (static_cast<int>(row[11 + j]) > 0) {
                rred_mask |= (1U << ju);
                sm |= (1U << (10U + ju));
            }
        }
    }
    d.scal_mask = sm;

    int uc = 0;
    U32 uf_pack = 0U;
    U32 un_pack = 0U;
    U32 ur_mask = 0U;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const U32 f = (rem_pack >> (static_cast<unsigned int>(i) * 8U)) & 0xFFU;
        if (f == 0xFFU) {
            continue;
        }
        bool seen = false;
#pragma unroll
        for (int j = 0; j < i; ++j) {
            if (((rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU) == f) {
                seen = true;
            }
        }
        if (seen) {
            continue;
        }
        U32 cnt = 0U;
        U32 has_r = 0U;
#pragma unroll
        for (int j = i; j < 4; ++j) {
            if (((rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU) == f) {
                ++cnt;
                has_r |= ((rred_mask >> static_cast<unsigned int>(j)) & 1U);
            }
        }
        const unsigned int ucu = static_cast<unsigned int>(uc);
        uf_pack |= (f << (ucu * 8U));
        un_pack |= (((cnt > 4U ? 4U : cnt) - 1U) << (ucu * 2U));
        ur_mask |= (has_r << ucu);
        ++uc;
    }
    d.uniq_cnt = uc;
    d.uniq_face_pack = uf_pack;
    d.uniq_n_pack = un_pack;
    d.uniq_red_mask = ur_mask;
    return d;
}

__device__ __forceinline__ float silu_f(float x) noexcept {
    return x / (1.0F + expf(-x));
}

__device__ __forceinline__ float dsilu_f(float x) noexcept {
    const float s = 1.0F / (1.0F + expf(-x));
    return s * (1.0F + x * (1.0F - s));
}

// -----------------------------------------------------------------------------
// 1. Cleaned Edit Scorer Forward & Backward (1 CTA per state b, 128 threads)
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 6) v72_edit_scorer_fwd_kernel(
    EditScorerV72Config cfg,
    EditScorerV72FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int vecs = cfg.width >> 3;
    if (tid >= vecs) {
        return;
    }
    const int col = tid * 8;
    const Sz w = static_cast<Sz>(cfg.width);
    const Sz off = static_cast<Sz>(v.offsets[b]);
    const int lc = static_cast<int>(v.legal_count[b]);
    if (lc <= 0) {
        return;
    }

    // Load per-state global + bias once into registers for all legal candidates.
    float base_f[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    add_u4_to_f8(
        base_f,
        *reinterpret_cast<const uint4*>(v.glob_proj + static_cast<Sz>(b) * w + col)
    );
    add_u4_to_f8(base_f, *reinterpret_cast<const uint4*>(v.b_scorer + col));

    const Bf16* tp_b = v.tile_prim + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
    const Bf16* te_b = v.tile_edit + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
    const Bf16* sp_b = v.seat_proj + static_cast<Sz>(b) * static_cast<Sz>(kV72SeatTokens) * w + col;

    for (int k = 0; k < lc; ++k) {
        const Sz crow = off + static_cast<Sz>(k);
        const DecodedDescV72 d = decode_desc_v72(v.desc_i8 + crow * kV72ActionDescWidth);

        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = base_f[i];
        }

        const Bf16* pri_p = d.pri_ok ? (tp_b + static_cast<Sz>(d.pri) * w) : (v.null_prim + col);
        const Bf16* src_p = d.src_ok ? (sp_b + static_cast<Sz>(d.src) * w) : (v.null_seat + col);
        add_u4_to_f8(acc, *reinterpret_cast<const uint4*>(pri_p));
        add_u4_to_f8(acc, *reinterpret_cast<const uint4*>(src_p));
        add_u4_to_f8(
            acc,
            *reinterpret_cast<const uint4*>(v.kind_emb + static_cast<Sz>(d.kind) * w + col)
        );

        U32 mask = d.scal_mask;
        while (mask != 0U) {
            const int bit = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1U);
            add_u4_to_f8(
                acc,
                *reinterpret_cast<const uint4*>(v.scal_emb + static_cast<Sz>(bit) * w + col)
            );
        }

        for (int u = 0; u < d.uniq_cnt; ++u) {
            const unsigned int uu = static_cast<unsigned int>(u);
            const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
            const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
            add_u4_to_f8(acc, *reinterpret_cast<const uint4*>(te_b + static_cast<Sz>(f) * w));
            add_u4_to_f8(
                acc,
                *reinterpret_cast<const uint4*>(v.edit_cnt_emb + static_cast<Sz>(cn) * w + col)
            );
            if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                add_u4_to_f8(acc, *reinterpret_cast<const uint4*>(v.edit_red_emb + col));
            }
        }

        const uint4 pre_u = make_uint4(
            f2_to_u32(acc[0], acc[1]),
            f2_to_u32(acc[2], acc[3]),
            f2_to_u32(acc[4], acc[5]),
            f2_to_u32(acc[6], acc[7])
        );
        const uint4 act_u = make_uint4(
            f2_to_u32(silu_f(acc[0]), silu_f(acc[1])),
            f2_to_u32(silu_f(acc[2]), silu_f(acc[3])),
            f2_to_u32(silu_f(acc[4]), silu_f(acc[5])),
            f2_to_u32(silu_f(acc[6]), silu_f(acc[7]))
        );
        *reinterpret_cast<uint4*>(v.h_pre_out + crow * w + col) = pre_u;
        *reinterpret_cast<uint4*>(v.h_act_out + crow * w + col) = act_u;
    }
}

// Persistent SMEM-reduced backward: grid = (min(128, B), (W + 127) / 128), block = 128 (4 warps).
// 128 threads/CTA -> 20 warps/SM (4x higher latency hiding than 1-warp CTA) with identical 17.9 KB SMEM!
__global__ void __launch_bounds__(128, 5) v72_edit_scorer_bwd_kernel(
    EditScorerV72Config cfg,
    EditScorerV72BwdViews v
) {
    constexpr int kTblRows = 35;
    __shared__ float s_tbl[kTblRows][128];

    const int tid = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 128 + tid;
    if (col >= cfg.width) {
        return;
    }
#pragma unroll
    for (int r = 0; r < kTblRows; ++r) {
        s_tbl[r][tid] = 0.0F;
    }

    const Sz w = static_cast<Sz>(cfg.width);
    const int stride_b = static_cast<int>(gridDim.x);
    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += stride_b) {
        const Sz off = static_cast<Sz>(v.offsets[b]);
        const int lc = static_cast<int>(v.legal_count[b]);
        if (lc <= 0) {
            continue;
        }
        float dg_b = 0.0F;
        float* dtp_b =
            v.d_tile_prim_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
        float* dte_b =
            v.d_tile_edit_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
        float* dsp_b =
            v.d_seat_proj_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72SeatTokens) * w + col;

        for (int k = 0; k < lc; ++k) {
            const Sz crow = off + static_cast<Sz>(k);
            const DecodedDescV72 d = decode_desc_v72(v.desc_i8 + crow * kV72ActionDescWidth);
            const float pre = __bfloat162float(v.h_pre[crow * w + col]);
            const float da = __bfloat162float(v.d_h_act[crow * w + col]);
            const float dp = da * dsilu_f(pre);

            dg_b += dp;
            if (d.pri_ok) {
                dtp_b[static_cast<Sz>(d.pri) * w] += dp;
            } else {
                s_tbl[27][tid] += dp;
            }
            if (d.src_ok) {
                dsp_b[static_cast<Sz>(d.src) * w] += dp;
            } else {
                s_tbl[28][tid] += dp;
            }
            s_tbl[d.kind][tid] += dp;

            U32 mask = d.scal_mask;
            while (mask != 0U) {
                const int bit = __ffs(static_cast<int>(mask)) - 1;
                mask &= (mask - 1U);
                s_tbl[13 + bit][tid] += dp;
            }

            for (int u = 0; u < d.uniq_cnt; ++u) {
                const unsigned int uu = static_cast<unsigned int>(u);
                const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
                const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
                dte_b[static_cast<Sz>(f) * w] += dp;
                s_tbl[29 + cn][tid] += dp;
                if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                    s_tbl[33][tid] += dp;
                }
            }
        }
        v.d_glob_proj_f32_io[static_cast<Sz>(b) * w + col] += dg_b;
        s_tbl[34][tid] += dg_b;
    }

    auto flush_row = [&](float* dst, int r) {
        const float val = s_tbl[r][tid];
        if (val != 0.0F) {
            atomicAdd(dst + col, val);
        }
    };
    for (int k = 0; k < kV72ActionKindCount; ++k) {
        flush_row(v.d_kind_emb_f32_io + static_cast<Sz>(k) * w, k);
    }
    for (int s = 0; s < kV72ScalarFlagCount; ++s) {
        flush_row(v.d_scal_emb_f32_io + static_cast<Sz>(s) * w, 13 + s);
    }
    flush_row(v.d_null_prim_f32_io, 27);
    flush_row(v.d_null_seat_f32_io, 28);
    for (int c = 0; c < kV72EditCountBuckets; ++c) {
        flush_row(v.d_edit_cnt_emb_f32_io + static_cast<Sz>(c) * w, 29 + c);
    }
    flush_row(v.d_edit_red_emb_f32_io, 33);
    flush_row(v.d_b_scorer_f32_io, 34);
}

// -----------------------------------------------------------------------------
// 2. Softcap Forward & Backward
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(
    256,
    4
) v72_softcap_fwd_kernel(SoftcapV72Config cfg, const float* raw_logits, float* out_logits) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= cfg.total_cands) {
        return;
    }
    const float x = raw_logits[idx];
    out_logits[idx] = (cfg.softcap > 0.0F) ? (cfg.softcap * tanhf(x / cfg.softcap)) : x;
}

__global__ void __launch_bounds__(256, 4) v72_softcap_bwd_kernel(
    SoftcapV72Config cfg,
    const float* raw_logits,
    const float* d_out_logits,
    float* d_raw_logits_out
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= cfg.total_cands) {
        return;
    }
    const float dy = d_out_logits[idx];
    if (cfg.softcap > 0.0F) {
        const float t = tanhf(raw_logits[idx] / cfg.softcap);
        d_raw_logits_out[idx] = dy * (1.0F - t * t);
    } else {
        d_raw_logits_out[idx] = dy;
    }
}

// -----------------------------------------------------------------------------
// 3. PMA-4 Pooling Forward & Backward (Fused 4-seed per state -> 0 d_enc atomics)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float dot_u4_bf16(uint4 a, uint4 b) noexcept {
    const float2 a0 = u32_to_f2(a.x);
    const float2 a1 = u32_to_f2(a.y);
    const float2 a2 = u32_to_f2(a.z);
    const float2 a3 = u32_to_f2(a.w);
    const float2 b0 = u32_to_f2(b.x);
    const float2 b1 = u32_to_f2(b.y);
    const float2 b2 = u32_to_f2(b.z);
    const float2 b3 = u32_to_f2(b.w);
    return a0.x * b0.x + a0.y * b0.y + a1.x * b1.x + a1.y * b1.y + a2.x * b2.x + a2.y * b2.y +
        a3.x * b3.x + a3.y * b3.y;
}

__global__ void __launch_bounds__(128, 6) v72_pma4_pool_fwd_kernel(
    Pma4V72Config cfg,
    Pma4V72FwdViews v
) {
    __shared__ float s_wred[4][kV72PmaSeeds];
    __shared__ float s_attn[kV72PmaSeeds][kMaxSeq];

    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const Sz w = static_cast<Sz>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));

    uint4 qv[kV72PmaSeeds];
#pragma unroll
    for (int s = 0; s < kV72PmaSeeds; ++s) {
        qv[s] = (tid < vecs && s < cfg.seeds)
            ? *reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(s) * w + tid * 8)
            : uint4{};
    }

    const Bf16* enc_b = v.encoded + static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w;
    for (int t = 0; t < cfg.seq_len; ++t) {
        const uint4 xv = (tid < vecs)
            ? *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + tid * 8)
            : uint4{};
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
            const float part =
                warp_sum((tid < vecs && s < cfg.seeds) ? dot_u4_bf16(qv[s], xv) : 0.0F);
            if (lane == 0) {
                s_wred[warp][s] = part;
            }
        }
        __syncthreads();
        if (tid < cfg.seeds) {
            s_attn[tid][t] =
                (s_wred[0][tid] + s_wred[1][tid] + s_wred[2][tid] + s_wred[3][tid]) * inv_sqrt_w;
        }
        __syncthreads();
    }

    if (tid < cfg.seeds) {
        float mx = s_attn[tid][0];
        for (int t = 1; t < cfg.seq_len; ++t) {
            mx = fmaxf(mx, s_attn[tid][t]);
        }
        float sm = 0.0F;
        for (int t = 0; t < cfg.seq_len; ++t) {
            const float e = expf(s_attn[tid][t] - mx);
            s_attn[tid][t] = e;
            sm += e;
        }
        const float inv_sm = 1.0F / sm;
        const Sz aoff = (static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) + static_cast<Sz>(tid)) *
            static_cast<Sz>(cfg.seq_len);
        for (int t = 0; t < cfg.seq_len; ++t) {
            const float a = s_attn[tid][t] * inv_sm;
            s_attn[tid][t] = a;
            if (v.attn_w_out != nullptr) {
                v.attn_w_out[aoff + static_cast<Sz>(t)] = a;
            }
        }
    }
    __syncthreads();

    if (tid < vecs) {
        for (int s = 0; s < cfg.seeds; ++s) {
            float o[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            for (int t = 0; t < cfg.seq_len; ++t) {
                const float a = s_attn[s][t];
                const uint4 xv =
                    *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + tid * 8);
                const float2 x0 = u32_to_f2(xv.x);
                const float2 x1 = u32_to_f2(xv.y);
                const float2 x2 = u32_to_f2(xv.z);
                const float2 x3 = u32_to_f2(xv.w);
                o[0] += a * x0.x;
                o[1] += a * x0.y;
                o[2] += a * x1.x;
                o[3] += a * x1.y;
                o[4] += a * x2.x;
                o[5] += a * x2.y;
                o[6] += a * x3.x;
                o[7] += a * x3.y;
            }
            const Sz out_idx = static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) + static_cast<Sz>(s);
            *reinterpret_cast<uint4*>(v.pooled_out + out_idx * w + tid * 8) = make_uint4(
                f2_to_u32(o[0], o[1]),
                f2_to_u32(o[2], o[3]),
                f2_to_u32(o[4], o[5]),
                f2_to_u32(o[6], o[7])
            );
        }
    }
}

__global__ void __launch_bounds__(128, 5) v72_pma4_pool_bwd_kernel(
    Pma4V72Config cfg,
    Pma4V72BwdViews v
) {
    __shared__ float s_wred[4][kV72PmaSeeds];
    __shared__ float s_da[kV72PmaSeeds][kMaxSeq];
    __shared__ float s_dz[kV72PmaSeeds][kMaxSeq];
    __shared__ float s_dseeds[kV72PmaSeeds][1024];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const Sz w = static_cast<Sz>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));

    if (tid < vecs) {
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_dseeds[s][tid * 8 + i] = 0.0F;
            }
        }
    }
    __syncthreads();

    uint4 qv[kV72PmaSeeds];
#pragma unroll
    for (int s = 0; s < kV72PmaSeeds; ++s) {
        qv[s] = (tid < vecs && s < cfg.seeds)
            ? *reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(s) * w + tid * 8)
            : uint4{};
    }

    const int stride_b = static_cast<int>(gridDim.x);
    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += stride_b) {
        uint4 dpv[kV72PmaSeeds];
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
            const Sz bs = static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) + static_cast<Sz>(s);
            dpv[s] = (tid < vecs && s < cfg.seeds)
                ? *reinterpret_cast<const uint4*>(v.d_pooled + bs * w + tid * 8)
                : uint4{};
        }

        const Bf16* enc_b = v.encoded + static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w;
        const Sz a_base =
            static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) * static_cast<Sz>(cfg.seq_len);

        for (int t = 0; t < cfg.seq_len; ++t) {
            const uint4 xv = (tid < vecs)
                ? *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + tid * 8)
                : uint4{};
#pragma unroll
            for (int s = 0; s < kV72PmaSeeds; ++s) {
                const float part =
                    warp_sum((tid < vecs && s < cfg.seeds) ? dot_u4_bf16(dpv[s], xv) : 0.0F);
                if (lane == 0) {
                    s_wred[warp][s] = part;
                }
            }
            __syncthreads();
            if (tid < cfg.seeds) {
                s_da[tid][t] = s_wred[0][tid] + s_wred[1][tid] + s_wred[2][tid] + s_wred[3][tid];
            }
            __syncthreads();
        }

        if (tid < cfg.seeds) {
            const Sz aoff = a_base + static_cast<Sz>(tid) * static_cast<Sz>(cfg.seq_len);
            float m = 0.0F;
            for (int t = 0; t < cfg.seq_len; ++t) {
                m += v.attn_w[aoff + static_cast<Sz>(t)] * s_da[tid][t];
            }
            for (int t = 0; t < cfg.seq_len; ++t) {
                s_dz[tid][t] =
                    v.attn_w[aoff + static_cast<Sz>(t)] * (s_da[tid][t] - m) * inv_sqrt_w;
            }
        }
        __syncthreads();

        if (tid < vecs) {
            float* denc_b = v.d_encoded_f32_io +
                static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w + tid * 8;
            for (int t = 0; t < cfg.seq_len; ++t) {
                const uint4 xv =
                    *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + tid * 8);
                const float2 x0 = u32_to_f2(xv.x);
                const float2 x1 = u32_to_f2(xv.y);
                const float2 x2 = u32_to_f2(xv.z);
                const float2 x3 = u32_to_f2(xv.w);

                float dx[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int s = 0; s < kV72PmaSeeds; ++s) {
                    if (s < cfg.seeds) {
                        const float a =
                            v.attn_w
                                [a_base + static_cast<Sz>(s) * static_cast<Sz>(cfg.seq_len) +
                                 static_cast<Sz>(t)];
                        const float dz = s_dz[s][t];
                        const float2 d0 = u32_to_f2(dpv[s].x);
                        const float2 d1 = u32_to_f2(dpv[s].y);
                        const float2 d2 = u32_to_f2(dpv[s].z);
                        const float2 d3 = u32_to_f2(dpv[s].w);
                        const float2 q0 = u32_to_f2(qv[s].x);
                        const float2 q1 = u32_to_f2(qv[s].y);
                        const float2 q2 = u32_to_f2(qv[s].z);
                        const float2 q3 = u32_to_f2(qv[s].w);
                        dx[0] += a * d0.x + dz * q0.x;
                        dx[1] += a * d0.y + dz * q0.y;
                        dx[2] += a * d1.x + dz * q1.x;
                        dx[3] += a * d1.y + dz * q1.y;
                        dx[4] += a * d2.x + dz * q2.x;
                        dx[5] += a * d2.y + dz * q2.y;
                        dx[6] += a * d3.x + dz * q3.x;
                        dx[7] += a * d3.y + dz * q3.y;

                        s_dseeds[s][tid * 8 + 0] += dz * x0.x;
                        s_dseeds[s][tid * 8 + 1] += dz * x0.y;
                        s_dseeds[s][tid * 8 + 2] += dz * x1.x;
                        s_dseeds[s][tid * 8 + 3] += dz * x1.y;
                        s_dseeds[s][tid * 8 + 4] += dz * x2.x;
                        s_dseeds[s][tid * 8 + 5] += dz * x2.y;
                        s_dseeds[s][tid * 8 + 6] += dz * x3.x;
                        s_dseeds[s][tid * 8 + 7] += dz * x3.y;
                    }
                }
                non_atomic_add_f8(denc_b + static_cast<Sz>(t) * w, dx);
            }
        }
        __syncthreads();
    }

    if (tid < vecs) {
        for (int s = 0; s < cfg.seeds; ++s) {
            float dq[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dq[i] = s_dseeds[s][tid * 8 + i];
            }
            atomic_add_f8(v.d_seeds_f32_io + static_cast<Sz>(s) * w + tid * 8, dq);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Token Slice Extract & Scatter-Add
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(
    256,
    4
) v72_extract_slices_kernel(int batch, int width, SliceExtractV72Views v) {
    const int vecs = width >> 3;
    const Sz total = static_cast<Sz>(batch) * 39U * static_cast<Sz>(vecs);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz tok_idx = g / static_cast<Sz>(vecs);
    const int col = static_cast<int>(g - tok_idx * static_cast<Sz>(vecs)) * 8;
    const Sz b = tok_idx / 39U;
    const int t = static_cast<int>(tok_idx - b * 39U);
    const Sz w = static_cast<Sz>(width);
    const uint4 val = *reinterpret_cast<const uint4*>(v.encoded + tok_idx * w + col);
    if (t < 34) {
        *reinterpret_cast<uint4*>(v.tiles_out + (b * 34U + static_cast<Sz>(t)) * w + col) = val;
    } else if (t < 38) {
        *reinterpret_cast<uint4*>(v.seats_out + (b * 4U + static_cast<Sz>(t - 34)) * w + col) = val;
    } else {
        *reinterpret_cast<uint4*>(v.glob_out + b * w + col) = val;
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_scatter_add_slices_kernel(int batch, int width, SliceScatterV72Views v) {
    const int vecs = width >> 3;
    const Sz total = static_cast<Sz>(batch) * 39U * static_cast<Sz>(vecs);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz tok_idx = g / static_cast<Sz>(vecs);
    const int col = static_cast<int>(g - tok_idx * static_cast<Sz>(vecs)) * 8;
    const Sz b = tok_idx / 39U;
    const int t = static_cast<int>(tok_idx - b * 39U);
    const Sz w = static_cast<Sz>(width);

    const Bf16* src = nullptr;
    if (t < 34 && v.d_tiles != nullptr) {
        src = v.d_tiles + (b * 34U + static_cast<Sz>(t)) * w + col;
    } else if (t >= 34 && t < 38 && v.d_seats != nullptr) {
        src = v.d_seats + (b * 4U + static_cast<Sz>(t - 34)) * w + col;
    } else if (t == 38 && v.d_glob != nullptr) {
        src = v.d_glob + b * w + col;
    }
    if (src == nullptr) {
        return;
    }
    const uint4 u = *reinterpret_cast<const uint4*>(src);
    float f[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    add_u4_to_f8(f, u);
    non_atomic_add_f8(v.d_encoded_f32_io + tok_idx * w + col, f);
}

// -----------------------------------------------------------------------------
// 5. Losses: 4-Seat Rank CE, Belief BCE, Candidate MSE (for PrivQCritic)
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4) v72_rank4_ce_loss_bwd_kernel(
    Rank4CeV72Config cfg,
    const float* logits,
    const std::uint8_t* targets,
    const float* soft_targets,  // optional [B, 4, 4] probability distribution (sum <= 0 -> ignore)
    float* d_logits_out,
    float* d_loss_sum_out
) {
    const int bs = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = cfg.batch * 4;
    if (bs >= total) {
        return;
    }
    const float* lp = logits + static_cast<Sz>(bs) * 4U;
    float* dp = d_logits_out + static_cast<Sz>(bs) * 4U;
    float q0 = 0.0F;
    float q1 = 0.0F;
    float q2 = 0.0F;
    float q3 = 0.0F;
    if (soft_targets != nullptr) {
        const float* sp = soft_targets + static_cast<Sz>(bs) * 4U;
        q0 = sp[0];
        q1 = sp[1];
        q2 = sp[2];
        q3 = sp[3];
        const float qsum = q0 + q1 + q2 + q3;
        if (!(qsum > 0.5F)) {
            dp[0] = dp[1] = dp[2] = dp[3] = 0.0F;
            return;
        }
        const float inv_q = 1.0F / qsum;
        q0 *= inv_q;
        q1 *= inv_q;
        q2 *= inv_q;
        q3 *= inv_q;
    } else {
        const int tgt = (targets != nullptr) ? static_cast<int>(targets[bs]) : -1;
        if (tgt < 0 || tgt >= 4) {
            dp[0] = dp[1] = dp[2] = dp[3] = 0.0F;
            return;
        }
        q0 = (tgt == 0) ? 1.0F : 0.0F;
        q1 = (tgt == 1) ? 1.0F : 0.0F;
        q2 = (tgt == 2) ? 1.0F : 0.0F;
        q3 = (tgt == 3) ? 1.0F : 0.0F;
    }
    const float l0 = lp[0];
    const float l1 = lp[1];
    const float l2 = lp[2];
    const float l3 = lp[3];
    const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - mx);
    const float e1 = expf(l1 - mx);
    const float e2 = expf(l2 - mx);
    const float e3 = expf(l3 - mx);
    const float sm = e0 + e1 + e2 + e3;
    const float inv_sm = 1.0F / sm;
    const float lz = mx + logf(sm);
    const float scale = cfg.loss_weight / static_cast<float>(total);
    dp[0] = (e0 * inv_sm - q0) * scale;
    dp[1] = (e1 * inv_sm - q1) * scale;
    dp[2] = (e2 * inv_sm - q2) * scale;
    dp[3] = (e3 * inv_sm - q3) * scale;
    if (d_loss_sum_out != nullptr) {
        const float loss =
            -(q0 * (l0 - lz) + q1 * (l1 - lz) + q2 * (l2 - lz) + q3 * (l3 - lz)) * scale;
        atomicAdd(d_loss_sum_out, loss);
    }
}

__global__ void __launch_bounds__(256, 4) v72_bce_logits_loss_bwd_kernel(
    BceLogitsV72Config cfg,
    const float* logits,
    const float* targets,
    float* d_logits_out,
    float* d_loss_sum_out
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= cfg.numel) {
        return;
    }
    const float x = logits[idx];
    const float y = targets[idx];
    const float p = 1.0F / (1.0F + expf(-x));
    const float scale = cfg.loss_weight / static_cast<float>(cfg.numel);
    d_logits_out[idx] = (p - y) * scale;
    if (d_loss_sum_out != nullptr) {
        const float max_x = fmaxf(x, 0.0F);
        const float loss = (max_x - x * y + log1pf(expf(-fabsf(x)))) * scale;
        atomicAdd(d_loss_sum_out, loss);
    }
}

__global__ void __launch_bounds__(256, 4) v72_cand_mse_loss_bwd_kernel(
    CandMseV72Config cfg,
    const float* q_pred,
    const float* q_target,
    const float* mask_opt,
    float* d_q_pred_out,
    float* d_loss_sum_out
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= cfg.total_cands) {
        return;
    }
    const float m = (mask_opt != nullptr) ? mask_opt[idx] : 1.0F;
    const float diff = q_pred[idx] - q_target[idx];
    const float scale = cfg.loss_weight / static_cast<float>(cfg.total_cands);
    d_q_pred_out[idx] = m * diff * scale;
    if (d_loss_sum_out != nullptr) {
        atomicAdd(d_loss_sum_out, 0.5F * m * diff * diff * scale);
    }
}

}  // namespace

void launch_v72_edit_scorer_fwd(
    const EditScorerV72Config& cfg,
    const EditScorerV72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 1024 ||
        v.desc_i8 == nullptr || v.offsets == nullptr || v.legal_count == nullptr ||
        v.tile_prim == nullptr || v.tile_edit == nullptr || v.seat_proj == nullptr ||
        v.glob_proj == nullptr || v.kind_emb == nullptr || v.scal_emb == nullptr ||
        v.null_prim == nullptr || v.null_seat == nullptr || v.edit_cnt_emb == nullptr ||
        v.edit_red_emb == nullptr || v.b_scorer == nullptr || v.h_pre_out == nullptr ||
        v.h_act_out == nullptr) {
        throw std::invalid_argument("launch_v72_edit_scorer_fwd: invalid args");
    }
    v72_edit_scorer_fwd_kernel<<<static_cast<unsigned int>(cfg.batch), 128U, 0U, stream>>>(cfg, v);
}

void launch_v72_edit_scorer_bwd(
    const EditScorerV72Config& cfg,
    const EditScorerV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 1024 ||
        v.desc_i8 == nullptr || v.offsets == nullptr || v.legal_count == nullptr ||
        v.h_pre == nullptr || v.d_h_act == nullptr || v.d_tile_prim_f32_io == nullptr ||
        v.d_tile_edit_f32_io == nullptr || v.d_seat_proj_f32_io == nullptr ||
        v.d_glob_proj_f32_io == nullptr || v.d_kind_emb_f32_io == nullptr ||
        v.d_scal_emb_f32_io == nullptr || v.d_null_prim_f32_io == nullptr ||
        v.d_null_seat_f32_io == nullptr || v.d_edit_cnt_emb_f32_io == nullptr ||
        v.d_edit_red_emb_f32_io == nullptr || v.d_b_scorer_f32_io == nullptr) {
        throw std::invalid_argument("launch_v72_edit_scorer_bwd: invalid args");
    }
    const unsigned int gx = static_cast<unsigned int>(cfg.batch < 128 ? cfg.batch : 128);
    const unsigned int gy = static_cast<unsigned int>((cfg.width + 127) / 128);
    v72_edit_scorer_bwd_kernel<<<dim3(gx, gy), 128U, 0U, stream>>>(cfg, v);
}

void launch_v72_softcap_fwd(
    const SoftcapV72Config& cfg,
    const float* raw_logits,
    float* out_logits,
    cudaStream_t stream
) {
    if (cfg.total_cands <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.total_cands + 255) / 256);
    v72_softcap_fwd_kernel<<<blocks, 256U, 0U, stream>>>(cfg, raw_logits, out_logits);
}

void launch_v72_softcap_bwd(
    const SoftcapV72Config& cfg,
    const float* raw_logits,
    const float* d_out_logits,
    float* d_raw_logits_out,
    cudaStream_t stream
) {
    if (cfg.total_cands <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.total_cands + 255) / 256);
    v72_softcap_bwd_kernel<<<blocks, 256U, 0U, stream>>>(
        cfg,
        raw_logits,
        d_out_logits,
        d_raw_logits_out
    );
}

void launch_v72_pma4_pool_fwd(
    const Pma4V72Config& cfg,
    const Pma4V72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || cfg.seq_len > kMaxSeq || cfg.width <= 0 ||
        (cfg.width % 8) != 0 || cfg.width > 1024 || cfg.seeds <= 0 || cfg.seeds > kV72PmaSeeds ||
        v.encoded == nullptr || v.seeds == nullptr || v.pooled_out == nullptr) {
        throw std::invalid_argument("launch_v72_pma4_pool_fwd: invalid args");
    }
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch);
    v72_pma4_pool_fwd_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
}

void launch_v72_pma4_pool_bwd(
    const Pma4V72Config& cfg,
    const Pma4V72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || cfg.seq_len > kMaxSeq || cfg.width <= 0 ||
        (cfg.width % 8) != 0 || cfg.width > 1024 || cfg.seeds <= 0 || cfg.seeds > kV72PmaSeeds ||
        v.encoded == nullptr || v.seeds == nullptr || v.attn_w == nullptr ||
        v.d_pooled == nullptr || v.d_encoded_f32_io == nullptr || v.d_seeds_f32_io == nullptr) {
        throw std::invalid_argument("launch_v72_pma4_pool_bwd: invalid args");
    }
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch < 512 ? cfg.batch : 512);
    v72_pma4_pool_bwd_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
}

void launch_v72_extract_slices(
    int batch,
    int width,
    const SliceExtractV72Views& v,
    cudaStream_t stream
) {
    if (batch <= 0 || width <= 0 || (width % 8) != 0) {
        return;
    }
    const Sz total = static_cast<Sz>(batch) * 39U * static_cast<Sz>(width >> 3);
    const unsigned int blocks = static_cast<unsigned int>((total + 255U) / 256U);
    v72_extract_slices_kernel<<<blocks, 256U, 0U, stream>>>(batch, width, v);
}

void launch_v72_scatter_add_slices(
    int batch,
    int width,
    const SliceScatterV72Views& v,
    cudaStream_t stream
) {
    if (batch <= 0 || width <= 0 || (width % 8) != 0) {
        return;
    }
    const Sz total = static_cast<Sz>(batch) * 39U * static_cast<Sz>(width >> 3);
    const unsigned int blocks = static_cast<unsigned int>((total + 255U) / 256U);
    v72_scatter_add_slices_kernel<<<blocks, 256U, 0U, stream>>>(batch, width, v);
}

void launch_v72_rank4_ce_loss_bwd(
    const Rank4CeV72Config& cfg,
    const float* logits_f32,
    const std::uint8_t* targets_u8,
    float* d_logits_out,
    float* d_loss_sum_out,
    cudaStream_t stream,
    const float* soft_targets_f32
) {
    if (cfg.batch <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.batch * 4 + 255) / 256);
    v72_rank4_ce_loss_bwd_kernel<<<blocks, 256U, 0U, stream>>>(
        cfg,
        logits_f32,
        targets_u8,
        soft_targets_f32,
        d_logits_out,
        d_loss_sum_out
    );
}

void launch_v72_bce_logits_loss_bwd(
    const BceLogitsV72Config& cfg,
    const float* logits_f32,
    const float* targets_f32,
    float* d_logits_out,
    float* d_loss_sum_out,
    cudaStream_t stream
) {
    if (cfg.numel <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.numel + 255) / 256);
    v72_bce_logits_loss_bwd_kernel<<<blocks, 256U, 0U, stream>>>(
        cfg,
        logits_f32,
        targets_f32,
        d_logits_out,
        d_loss_sum_out
    );
}

void launch_v72_cand_mse_loss_bwd(
    const CandMseV72Config& cfg,
    const float* q_pred_f32,
    const float* q_target_f32,
    const float* mask_opt,
    float* d_q_pred_out,
    float* d_loss_sum_out,
    cudaStream_t stream
) {
    if (cfg.total_cands <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.total_cands + 255) / 256);
    v72_cand_mse_loss_bwd_kernel<<<blocks, 256U, 0U, stream>>>(
        cfg,
        q_pred_f32,
        q_target_f32,
        mask_opt,
        d_q_pred_out,
        d_loss_sum_out
    );
}

}  // namespace hydra3::v72
