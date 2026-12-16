#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

namespace hydra3::v72::gh200 {
namespace {

namespace ptx = hydra3::v72::gh200::detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

__device__ __forceinline__ float2 u32_to_f2(U32 u) noexcept {
    __nv_bfloat162 b;
    *reinterpret_cast<U32*>(&b) = u;
    return __bfloat1622float2(b);
}

__device__ __forceinline__ U32 f2_to_u32(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

// 3. Vectorized 128-bit float4 / 64-bit bf16x4 EditScorer Backward (GH200)
//    Replaces scalar 1-BF16/1-F32 transactions with 4x wider coalesced vector ops
//    and scales grid across all 132 Hopper SMs + red.global.v4.f32 epilogue!
struct DecodedDescGh200 {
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

__device__ __forceinline__ DecodedDescGh200 decode_desc_gh200(const std::int8_t* row) noexcept {
    DecodedDescGh200 d{};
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

__device__ __forceinline__ float siluf_fast_gh200(float x) noexcept {
    return x * __frcp_rn(1.0F + __expf(-x));
}

__device__ __forceinline__ float dsilu_fast(float x) noexcept {
    const float s = __frcp_rn(1.0F + __expf(-x));
    return s * fmaf(x, 1.0F - s, 1.0F);
}

__device__ __forceinline__ void add_vec12_bf16(
    float acc[12],
    const Bf16* base_ptr,
    int col_u4,
    int col_u2
) noexcept {
    const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(base_ptr + col_u4));
    const uint2 u2 = __ldg(reinterpret_cast<const uint2*>(base_ptr + col_u2));
    const float2 f0 = u32_to_f2(u4.x);
    const float2 f1 = u32_to_f2(u4.y);
    const float2 f2 = u32_to_f2(u4.z);
    const float2 f3 = u32_to_f2(u4.w);
    const float2 f4 = u32_to_f2(u2.x);
    const float2 f5 = u32_to_f2(u2.y);
    acc[0] += f0.x;
    acc[1] += f0.y;
    acc[2] += f1.x;
    acc[3] += f1.y;
    acc[4] += f2.x;
    acc[5] += f2.y;
    acc[6] += f3.x;
    acc[7] += f3.y;
    acc[8] += f4.x;
    acc[9] += f4.y;
    acc[10] += f5.x;
    acc[11] += f5.y;
}

// 3A. Vectorized 100%-Active-Lane Exact W=384 EditScorer Forward (GH200)
//     4 warps/CTA (1 warp/candidate, 32 lanes x (uint4 + uint2) = 384 exact):
//     0% idle threads (vs 62.5% in generic!), 0 intra-warp divergence, STACK: 0!
__global__ void __launch_bounds__(128, 6) v72_edit_scorer_fwd_gh200_w384_kernel(
    EditScorerV72Config cfg,
    EditScorerV72FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int lc = static_cast<int>(v.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const Sz off = static_cast<Sz>(v.offsets[b]);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;  // 0..31
    const int col_u4 = lane * 8;  // 0..248 (covers 0..255)
    const int col_u2 = 256 + lane * 4;  // 256..380 (covers 256..383)

    float base_f[12]{};
    add_vec12_bf16(base_f, v.glob_proj + static_cast<Sz>(b) * 384U, col_u4, col_u2);
    add_vec12_bf16(base_f, v.b_scorer, col_u4, col_u2);

    const Bf16* tp_b = v.tile_prim + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * 384U;
    const Bf16* te_b = v.tile_edit + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * 384U;
    const Bf16* sp_b = v.seat_proj + static_cast<Sz>(b) * static_cast<Sz>(kV72SeatTokens) * 384U;

    for (int k = warp; k < lc; k += 4) {
        const Sz crow = off + static_cast<Sz>(k);
        const DecodedDescGh200 d = decode_desc_gh200(v.desc_i8 + crow * kV72ActionDescWidth);

        float acc[12];
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            acc[i] = base_f[i];
        }

        const Bf16* pri_p = d.pri_ok ? (tp_b + static_cast<Sz>(d.pri) * 384U) : v.null_prim;
        const Bf16* src_p = d.src_ok ? (sp_b + static_cast<Sz>(d.src) * 384U) : v.null_seat;
        add_vec12_bf16(acc, pri_p, col_u4, col_u2);
        add_vec12_bf16(acc, src_p, col_u4, col_u2);
        add_vec12_bf16(acc, v.kind_emb + static_cast<Sz>(d.kind) * 384U, col_u4, col_u2);

        U32 mask = d.scal_mask;
        while (mask != 0U) {
            const int bit = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1U);
            add_vec12_bf16(acc, v.scal_emb + static_cast<Sz>(bit) * 384U, col_u4, col_u2);
        }

        for (int u = 0; u < d.uniq_cnt; ++u) {
            const unsigned int uu = static_cast<unsigned int>(u);
            const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
            const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
            add_vec12_bf16(acc, te_b + static_cast<Sz>(f) * 384U, col_u4, col_u2);
            add_vec12_bf16(acc, v.edit_cnt_emb + static_cast<Sz>(cn) * 384U, col_u4, col_u2);
            if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                add_vec12_bf16(acc, v.edit_red_emb, col_u4, col_u2);
            }
        }

        Bf16* dst_pre = v.h_pre_out + crow * 384U;
        Bf16* dst_act = v.h_act_out + crow * 384U;
        ptx::st_global_v4_u32(
            dst_pre + col_u4,
            make_uint4(
                f2_to_u32(acc[0], acc[1]),
                f2_to_u32(acc[2], acc[3]),
                f2_to_u32(acc[4], acc[5]),
                f2_to_u32(acc[6], acc[7])
            )
        );
        *reinterpret_cast<uint2*>(dst_pre + col_u2) =
            make_uint2(f2_to_u32(acc[8], acc[9]), f2_to_u32(acc[10], acc[11]));

        ptx::st_global_v4_u32(
            dst_act + col_u4,
            make_uint4(
                f2_to_u32(siluf_fast_gh200(acc[0]), siluf_fast_gh200(acc[1])),
                f2_to_u32(siluf_fast_gh200(acc[2]), siluf_fast_gh200(acc[3])),
                f2_to_u32(siluf_fast_gh200(acc[4]), siluf_fast_gh200(acc[5])),
                f2_to_u32(siluf_fast_gh200(acc[6]), siluf_fast_gh200(acc[7]))
            )
        );
        *reinterpret_cast<uint2*>(dst_act + col_u2) = make_uint2(
            f2_to_u32(siluf_fast_gh200(acc[8]), siluf_fast_gh200(acc[9])),
            f2_to_u32(siluf_fast_gh200(acc[10]), siluf_fast_gh200(acc[11]))
        );
    }
}

__device__ __forceinline__ void f4_accum(float* dst, float4 add) noexcept {
    const float4 cur = *reinterpret_cast<const float4*>(dst);
    *reinterpret_cast<float4*>(dst) =
        make_float4(cur.x + add.x, cur.y + add.y, cur.z + add.z, cur.w + add.w);
}

__global__ void __launch_bounds__(32, 8) v72_edit_scorer_bwd_gh200_kernel(
    EditScorerV72Config cfg,
    EditScorerV72BwdViews v
) {
    constexpr int kTblRows = 35;
    alignas(16) __shared__ float4 s_tbl[kTblRows][32];  // 17,920 B (0 bank conflicts via float4!)

    const int lane = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 128 + lane * 4;
    if (col >= cfg.width) {
        return;
    }
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
    for (int r = 0; r < kTblRows; ++r) {
        s_tbl[r][lane] = z4;
    }

    auto add_tbl = [&](int r, float4 dp) {
        float4 cur = s_tbl[r][lane];
        cur.x += dp.x;
        cur.y += dp.y;
        cur.z += dp.z;
        cur.w += dp.w;
        s_tbl[r][lane] = cur;
    };

    const Sz w = static_cast<Sz>(cfg.width);
    const int stride_b = static_cast<int>(gridDim.x);
    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += stride_b) {
        const Sz off = static_cast<Sz>(v.offsets[b]);
        const int lc = static_cast<int>(v.legal_count[b]);
        if (lc <= 0) {
            continue;
        }
        float4 dg_b = z4;
        float* dtp_b =
            v.d_tile_prim_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
        float* dte_b =
            v.d_tile_edit_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
        float* dsp_b =
            v.d_seat_proj_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72SeatTokens) * w + col;

        for (int k = 0; k < lc; ++k) {
            const Sz crow = off + static_cast<Sz>(k);
            const DecodedDescGh200 d = decode_desc_gh200(v.desc_i8 + crow * kV72ActionDescWidth);
            const uint2 pre_u = *reinterpret_cast<const uint2*>(v.h_pre + crow * w + col);
            const uint2 da_u = *reinterpret_cast<const uint2*>(v.d_h_act + crow * w + col);
            const float2 p0 = u32_to_f2(pre_u.x);
            const float2 p1 = u32_to_f2(pre_u.y);
            const float2 a0 = u32_to_f2(da_u.x);
            const float2 a1 = u32_to_f2(da_u.y);
            const float4 dp = make_float4(
                a0.x * dsilu_fast(p0.x),
                a0.y * dsilu_fast(p0.y),
                a1.x * dsilu_fast(p1.x),
                a1.y * dsilu_fast(p1.y)
            );

            dg_b.x += dp.x;
            dg_b.y += dp.y;
            dg_b.z += dp.z;
            dg_b.w += dp.w;
            if (d.pri_ok) {
                f4_accum(dtp_b + static_cast<Sz>(d.pri) * w, dp);
            } else {
                add_tbl(27, dp);
            }
            if (d.src_ok) {
                f4_accum(dsp_b + static_cast<Sz>(d.src) * w, dp);
            } else {
                add_tbl(28, dp);
            }
            add_tbl(d.kind, dp);

            U32 mask = d.scal_mask;
            while (mask != 0U) {
                const int bit = __ffs(static_cast<int>(mask)) - 1;
                mask &= (mask - 1U);
                add_tbl(13 + bit, dp);
            }
            for (int u = 0; u < d.uniq_cnt; ++u) {
                const unsigned int uu = static_cast<unsigned int>(u);
                const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
                const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
                f4_accum(dte_b + static_cast<Sz>(f) * w, dp);
                add_tbl(29 + cn, dp);
                if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                    add_tbl(33, dp);
                }
            }
            add_tbl(34, dp);
        }
        f4_accum(v.d_glob_proj_f32_io + static_cast<Sz>(b) * w + col, dg_b);
    }

    auto flush_row = [&](float* dst, int r) {
        const float4 t = s_tbl[r][lane];
        if (dst != nullptr && (t.x != 0.0F || t.y != 0.0F || t.z != 0.0F || t.w != 0.0F)) {
            ptx::red_global_add_v4_f32(dst, t.x, t.y, t.z, t.w);
        }
    };
    if (v.d_kind_emb_f32_io != nullptr) {
        for (int k = 0; k < kV72ActionKindCount; ++k) {
            flush_row(v.d_kind_emb_f32_io + static_cast<Sz>(k) * w + col, k);
        }
    }
    if (v.d_scal_emb_f32_io != nullptr) {
        for (int s = 0; s < kV72ScalarFlagCount; ++s) {
            flush_row(v.d_scal_emb_f32_io + static_cast<Sz>(s) * w + col, 13 + s);
        }
    }
    flush_row(v.d_null_prim_f32_io ? (v.d_null_prim_f32_io + col) : nullptr, 27);
    flush_row(v.d_null_seat_f32_io ? (v.d_null_seat_f32_io + col) : nullptr, 28);
    if (v.d_edit_cnt_emb_f32_io != nullptr) {
        for (int c = 0; c < 4; ++c) {
            flush_row(v.d_edit_cnt_emb_f32_io + static_cast<Sz>(c) * w + col, 29 + c);
        }
    }
    flush_row(v.d_edit_red_emb_f32_io ? (v.d_edit_red_emb_f32_io + col) : nullptr, 33);
    flush_row(v.d_b_scorer_f32_io ? (v.d_b_scorer_f32_io + col) : nullptr, 34);
}

// 4. Vectorized 128-bit Hopper SiLU + Bias Backward (W=384 & General W%8==0)
//    Replaces scalar 1-BF16/thread kernel with coalesced uint4 loads,
//    st.global.v4.u32 stores, and 1 red.global.v4.f32 per CTA (STACK: 0!).
__device__ __forceinline__ uint4 silu_bwd_u4_accum(uint4 pre_u, uint4 da_u, float db[8]) noexcept {
    auto pair = [](U32 pu, U32 du, float& b0, float& b1) -> U32 {
        const float2 pf = u32_to_f2(pu);
        const float2 df = u32_to_f2(du);
        const float o0 = df.x * dsilu_fast(pf.x);
        const float o1 = df.y * dsilu_fast(pf.y);
        b0 += o0;
        b1 += o1;
        return f2_to_u32(o0, o1);
    };
    return make_uint4(
        pair(pre_u.x, da_u.x, db[0], db[1]),
        pair(pre_u.y, da_u.y, db[2], db[3]),
        pair(pre_u.z, da_u.z, db[4], db[5]),
        pair(pre_u.w, da_u.w, db[6], db[7])
    );
}

__global__ void __launch_bounds__(128, 5) v72_silu_bias_bwd_gh200_w384_kernel(
    SiluBiasBwdGh200Config cfg,
    SiluBiasBwdGh200Views v
) {
    __shared__ float s_db[8][8][50];  // 12.8 KB, 0 bank conflicts
    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;  // 0..7
    const int hl = tid & 15;  // 0..15

    float db0[8]{};
    float db1[8]{};
    float db2[8]{};

    const int total_hw = static_cast<int>(gridDim.x) * 8;
    const int global_hw = static_cast<int>(blockIdx.x) * 8 + hw;
    for (int r = global_hw; r < cfg.rows; r += total_hw) {
        const Sz off = static_cast<Sz>(r) * 384U;
        const auto* pre8 = reinterpret_cast<const uint4*>(v.pre + off);
        const auto* da8 = reinterpret_cast<const uint4*>(v.d_act + off);
        Bf16* dst = v.d_pre_out + off;

        const uint4 o0 = silu_bwd_u4_accum(__ldg(pre8 + hl), __ldg(da8 + hl), db0);
        const uint4 o1 = silu_bwd_u4_accum(__ldg(pre8 + hl + 16), __ldg(da8 + hl + 16), db1);
        const uint4 o2 = silu_bwd_u4_accum(__ldg(pre8 + hl + 32), __ldg(da8 + hl + 32), db2);
        ptx::st_global_v4_u32(dst + hl * 8, o0);
        ptx::st_global_v4_u32(dst + (hl + 16) * 8, o1);
        ptx::st_global_v4_u32(dst + (hl + 32) * 8, o2);
    }

    if (v.d_bias_f32_io != nullptr) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_db[hw][k][hl] = db0[k];
            s_db[hw][k][hl + 16] = db1[k];
            s_db[hw][k][hl + 32] = db2[k];
        }
        __syncthreads();
        if (tid < 96) {
            const int j0 = tid * 4;
            const int idx = j0 >> 3;
            const int k0 = j0 & 7;
            float t0 = 0.0F;
            float t1 = 0.0F;
            float t2 = 0.0F;
            float t3 = 0.0F;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                t0 += s_db[w][k0][idx];
                t1 += s_db[w][k0 + 1][idx];
                t2 += s_db[w][k0 + 2][idx];
                t3 += s_db[w][k0 + 3][idx];
            }
            ptx::red_global_add_v4_f32(v.d_bias_f32_io + j0, t0, t1, t2, t3);
        }
    }
}

__global__ void __launch_bounds__(128, 6) v72_silu_bias_bwd_gh200_kernel(
    SiluBiasBwdGh200Config cfg,
    SiluBiasBwdGh200Views v
) {
    const int cols8 = cfg.cols >> 3;
    const int c8 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (c8 >= cols8) {
        return;
    }
    const Sz cs = static_cast<Sz>(cfg.cols);
    float db[8]{};
    for (int r = static_cast<int>(blockIdx.y); r < cfg.rows; r += static_cast<int>(gridDim.y)) {
        const Sz off = static_cast<Sz>(r) * cs;
        const uint4 pu = __ldg(reinterpret_cast<const uint4*>(v.pre + off) + c8);
        const uint4 du = __ldg(reinterpret_cast<const uint4*>(v.d_act + off) + c8);
        ptx::st_global_v4_u32(v.d_pre_out + off + c8 * 8, silu_bwd_u4_accum(pu, du, db));
    }
    if (v.d_bias_f32_io != nullptr) {
        ptx::red_global_add_v4_f32(v.d_bias_f32_io + c8 * 8, db[0], db[1], db[2], db[3]);
        ptx::red_global_add_v4_f32(v.d_bias_f32_io + c8 * 8 + 4, db[4], db[5], db[6], db[7]);
    }
}

}  // namespace

bool try_launch_v72_edit_scorer_fwd_gh200(
    const EditScorerV72Config& cfg,
    const EditScorerV72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.width != 384 || !ptx::al16(v.tile_prim) || !ptx::al16(v.tile_edit) ||
        !ptx::al16(v.seat_proj) || !ptx::al16(v.glob_proj) || !ptx::al16(v.kind_emb) ||
        !ptx::al16(v.scal_emb) || !ptx::al16(v.null_prim) || !ptx::al16(v.null_seat) ||
        !ptx::al16(v.edit_cnt_emb) || !ptx::al16(v.edit_red_emb) || !ptx::al16(v.b_scorer) ||
        !ptx::al16(v.h_pre_out) || !ptx::al16(v.h_act_out)) {
        return false;
    }
    v72_edit_scorer_fwd_gh200_w384_kernel<<<
        static_cast<unsigned int>(cfg.batch),
        128U,
        0U,
        stream>>>(cfg, v);
    ptx::check_cuda(cudaGetLastError(), "v72_edit_scorer_fwd_gh200_w384");
    return true;
}

bool try_launch_v72_edit_scorer_bwd_gh200(
    const EditScorerV72Config& cfg,
    const EditScorerV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.width <= 0 || (cfg.width & 3) != 0 || v.h_pre == nullptr || v.d_h_act == nullptr ||
        !ptx::al8(v.h_pre) || !ptx::al8(v.d_h_act) || !ptx::al16(v.d_tile_prim_f32_io) ||
        !ptx::al16(v.d_tile_edit_f32_io) || !ptx::al16(v.d_seat_proj_f32_io) ||
        !ptx::al16(v.d_glob_proj_f32_io) || !ptx::al16(v.d_kind_emb_f32_io) ||
        !ptx::al16(v.d_scal_emb_f32_io) || !ptx::al16(v.d_null_prim_f32_io) ||
        !ptx::al16(v.d_null_seat_f32_io) || !ptx::al16(v.d_edit_cnt_emb_f32_io) ||
        !ptx::al16(v.d_edit_red_emb_f32_io) || !ptx::al16(v.d_b_scorer_f32_io)) {
        return false;
    }
    const unsigned int gy = static_cast<unsigned int>((cfg.width + 127) / 128);
    const int sm = ptx::query_cur_sm_count();
    const int max_gx = std::max(1, (sm * 8) / static_cast<int>(gy));  // 352x3 = 1,056 CTAs on GH200
    const unsigned int gx = static_cast<unsigned int>((cfg.batch < max_gx) ? cfg.batch : max_gx);
    v72_edit_scorer_bwd_gh200_kernel<<<dim3(gx, gy, 1U), 32U, 0U, stream>>>(cfg, v);
    ptx::check_cuda(cudaGetLastError(), "v72_edit_scorer_bwd_gh200");
    return true;
}

bool try_launch_v72_silu_bias_bwd_gh200(
    const SiluBiasBwdGh200Config& cfg,
    const SiluBiasBwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.cols <= 0) {
        return true;
    }
    if ((cfg.cols & 7) != 0 || v.pre == nullptr || v.d_act == nullptr || v.d_pre_out == nullptr ||
        !ptx::al16(v.pre) || !ptx::al16(v.d_act) || !ptx::al16(v.d_pre_out) ||
        !ptx::al16(v.d_bias_f32_io)) {
        return false;
    }
    const int sm = ptx::query_cur_sm_count();
    if (cfg.cols == 384) {
        const int need = (cfg.rows + 7) / 8;
        const int max_b = sm * 5;
        const unsigned int blocks = static_cast<unsigned int>((need < max_b) ? need : max_b);
        v72_silu_bias_bwd_gh200_w384_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
        ptx::check_cuda(cudaGetLastError(), "v72_silu_bias_bwd_gh200_w384");
        return true;
    }
    const int cols8 = cfg.cols >> 3;
    const unsigned int gx = static_cast<unsigned int>((cols8 + 127) / 128);
    const int max_gy = std::max(1, (sm * 6) / static_cast<int>(gx));
    const unsigned int gy = static_cast<unsigned int>((cfg.rows < max_gy) ? cfg.rows : max_gy);
    v72_silu_bias_bwd_gh200_kernel<<<dim3(gx, gy, 1U), 128U, 0U, stream>>>(cfg, v);
    ptx::check_cuda(cudaGetLastError(), "v72_silu_bias_bwd_gh200");
    return true;
}

}  // namespace hydra3::v72::gh200
