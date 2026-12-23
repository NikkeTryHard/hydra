#include <cmath>
#include <stdexcept>

#include "v72_heads_detail.cuh"

namespace hydra3::v72 {
namespace {

using namespace heads_detail;

constexpr int kCandFeatCols = 16;

struct DecodedDescV72 {
    int kind;
    int src;
    int pri;
    int chi_geom;  // -1=non-chi, 0=chi_l (pri+1,pri+2), 1=chi_m (pri-1,pri+1), 2=chi_r (pri-2,pri-1)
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

    d.chi_geom = -1;
    if (d.kind == 4 && d.pri_ok) {
        const int rf0 = static_cast<int>(row[7]);
        const int rf1 = static_cast<int>(row[8]);
        if (rf0 >= 0 && rf0 < kV72TileFaces && rf1 >= 0 && rf1 < kV72TileFaces) {
            const int lo_r = (rf0 < rf1) ? rf0 : rf1;
            const int hi_r = (rf0 > rf1) ? rf0 : rf1;
            if (lo_r == d.pri + 1 && hi_r == d.pri + 2) {
                d.chi_geom = 0;
            } else if (lo_r == d.pri - 1 && hi_r == d.pri + 1) {
                d.chi_geom = 1;
            } else if (lo_r == d.pri - 2 && hi_r == d.pri - 1) {
                d.chi_geom = 2;
            }
        }
    }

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

// 1. Cleaned Edit Scorer Forward & Backward (1 CTA per state b, 128 threads)

__global__ void __launch_bounds__(128, 4) v72_edit_scorer_fwd_kernel(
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

    // Load per-state global + optional hero_seat_proj + bias once into registers for all candidates.
    float base_f[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    add_u4_to_f8(
        base_f,
        *reinterpret_cast<const uint4*>(v.glob_proj + static_cast<Sz>(b) * w + col)
    );
    if (v.hero_seat_proj != nullptr) {
        add_u4_to_f8(
            base_f,
            *reinterpret_cast<const uint4*>(v.hero_seat_proj + static_cast<Sz>(b) * w + col)
        );
    }
    add_u4_to_f8(base_f, *reinterpret_cast<const uint4*>(v.b_scorer + col));

    const Bf16* tp_b = v.tile_prim + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
    const Bf16* te_b = v.tile_edit + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
    const Bf16* sp_b = v.seat_proj + static_cast<Sz>(b) * static_cast<Sz>(kV72SeatTokens) * w + col;
    const bool has_cf = (v.w_cand_feat != nullptr && v.cand_feat_bf16 != nullptr);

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
        if (v.chi_geom_emb != nullptr && d.chi_geom >= 0) {
            add_u4_to_f8(
                acc,
                *reinterpret_cast<const uint4*>(
                    v.chi_geom_emb + static_cast<Sz>(d.chi_geom) * w + col
                )
            );
        }
        if (has_cf) {
            const Bf16* cf_p = v.cand_feat_bf16 + crow * static_cast<Sz>(kCandFeatCols);
            {
                const uint4 cf_lo = __ldg(reinterpret_cast<const uint4*>(cf_p));
                const float2 c0 = u32_to_f2(cf_lo.x);
                const float2 c1 = u32_to_f2(cf_lo.y);
                const float2 c2 = u32_to_f2(cf_lo.z);
                const float2 c3 = u32_to_f2(cf_lo.w);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const Bf16* wrow =
                        v.w_cand_feat + static_cast<Sz>(col + i) * static_cast<Sz>(kCandFeatCols);
                    const uint4 w_lo = __ldg(reinterpret_cast<const uint4*>(wrow));
                    const float2 wl0 = u32_to_f2(w_lo.x);
                    const float2 wl1 = u32_to_f2(w_lo.y);
                    const float2 wl2 = u32_to_f2(w_lo.z);
                    const float2 wl3 = u32_to_f2(w_lo.w);
                    acc[i] += fmaf(
                        c0.x,
                        wl0.x,
                        fmaf(
                            c0.y,
                            wl0.y,
                            fmaf(
                                c1.x,
                                wl1.x,
                                fmaf(
                                    c1.y,
                                    wl1.y,
                                    fmaf(
                                        c2.x,
                                        wl2.x,
                                        fmaf(c2.y, wl2.y, fmaf(c3.x, wl3.x, c3.y * wl3.y))
                                    )
                                )
                            )
                        )
                    );
                }
            }
            {
                const uint4 cf_hi = __ldg(reinterpret_cast<const uint4*>(cf_p + 8U));
                const float2 c4 = u32_to_f2(cf_hi.x);
                const float2 c5 = u32_to_f2(cf_hi.y);
                const float2 c6 = u32_to_f2(cf_hi.z);
                const float2 c7 = u32_to_f2(cf_hi.w);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const Bf16* wrow = v.w_cand_feat +
                        static_cast<Sz>(col + i) * static_cast<Sz>(kCandFeatCols) + 8U;
                    const uint4 w_hi = __ldg(reinterpret_cast<const uint4*>(wrow));
                    const float2 wh0 = u32_to_f2(w_hi.x);
                    const float2 wh1 = u32_to_f2(w_hi.y);
                    const float2 wh2 = u32_to_f2(w_hi.z);
                    const float2 wh3 = u32_to_f2(w_hi.w);
                    acc[i] += fmaf(
                        c4.x,
                        wh0.x,
                        fmaf(
                            c4.y,
                            wh0.y,
                            fmaf(
                                c5.x,
                                wh1.x,
                                fmaf(
                                    c5.y,
                                    wh1.y,
                                    fmaf(
                                        c6.x,
                                        wh2.x,
                                        fmaf(c6.y, wh2.y, fmaf(c7.x, wh3.x, c7.y * wh3.y))
                                    )
                                )
                            )
                        )
                    );
                }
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
// 128 threads/CTA -> 20 warps/SM (4x higher latency hiding than 1-warp CTA) with 19.5 KB SMEM!
__global__ void __launch_bounds__(128, 3) v72_edit_scorer_bwd_kernel(
    EditScorerV72Config cfg,
    EditScorerV72BwdViews v
) {
    constexpr int kTblRows = 38;  // 0..34 base + 35..37 chi_geom_emb[0..2]
    __shared__ float s_tbl[kTblRows][128];
    __shared__ float s_dw_cf[kCandFeatCols][128];

    const int tid = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 128 + tid;
    if (col >= cfg.width) {
        return;
    }
#pragma unroll
    for (int r = 0; r < kTblRows; ++r) {
        s_tbl[r][tid] = 0.0F;
    }

    const bool has_cf = (v.d_w_cand_feat_f32_io != nullptr && v.cand_feat_bf16 != nullptr);
    if (has_cf) {
#pragma unroll
        for (int f = 0; f < kCandFeatCols; ++f) {
            s_dw_cf[f][tid] = 0.0F;
        }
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
            if (v.d_chi_geom_emb_f32_io != nullptr && d.chi_geom >= 0) {
                s_tbl[35 + d.chi_geom][tid] += dp;
            }
            if (has_cf) {
                const Bf16* cf_p = v.cand_feat_bf16 + crow * static_cast<Sz>(kCandFeatCols);
                const uint4 cf_lo = __ldg(reinterpret_cast<const uint4*>(cf_p));
                const uint4 cf_hi = __ldg(reinterpret_cast<const uint4*>(cf_p + 8U));
                const float2 c0 = u32_to_f2(cf_lo.x);
                const float2 c1 = u32_to_f2(cf_lo.y);
                const float2 c2 = u32_to_f2(cf_lo.z);
                const float2 c3 = u32_to_f2(cf_lo.w);
                s_dw_cf[0][tid] = fmaf(dp, c0.x, s_dw_cf[0][tid]);
                s_dw_cf[1][tid] = fmaf(dp, c0.y, s_dw_cf[1][tid]);
                s_dw_cf[2][tid] = fmaf(dp, c1.x, s_dw_cf[2][tid]);
                s_dw_cf[3][tid] = fmaf(dp, c1.y, s_dw_cf[3][tid]);
                s_dw_cf[4][tid] = fmaf(dp, c2.x, s_dw_cf[4][tid]);
                s_dw_cf[5][tid] = fmaf(dp, c2.y, s_dw_cf[5][tid]);
                s_dw_cf[6][tid] = fmaf(dp, c3.x, s_dw_cf[6][tid]);
                s_dw_cf[7][tid] = fmaf(dp, c3.y, s_dw_cf[7][tid]);
                const float2 c4 = u32_to_f2(cf_hi.x);
                const float2 c5 = u32_to_f2(cf_hi.y);
                const float2 c6 = u32_to_f2(cf_hi.z);
                const float2 c7 = u32_to_f2(cf_hi.w);
                s_dw_cf[8][tid] = fmaf(dp, c4.x, s_dw_cf[8][tid]);
                s_dw_cf[9][tid] = fmaf(dp, c4.y, s_dw_cf[9][tid]);
                s_dw_cf[10][tid] = fmaf(dp, c5.x, s_dw_cf[10][tid]);
                s_dw_cf[11][tid] = fmaf(dp, c5.y, s_dw_cf[11][tid]);
                s_dw_cf[12][tid] = fmaf(dp, c6.x, s_dw_cf[12][tid]);
                s_dw_cf[13][tid] = fmaf(dp, c6.y, s_dw_cf[13][tid]);
                s_dw_cf[14][tid] = fmaf(dp, c7.x, s_dw_cf[14][tid]);
                s_dw_cf[15][tid] = fmaf(dp, c7.y, s_dw_cf[15][tid]);
            }
        }
        v.d_glob_proj_f32_io[static_cast<Sz>(b) * w + col] += dg_b;
        if (v.d_hero_seat_proj_f32_io != nullptr) {
            v.d_hero_seat_proj_f32_io[static_cast<Sz>(b) * w + col] += dg_b;
        }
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
    if (v.d_chi_geom_emb_f32_io != nullptr) {
        for (int cg = 0; cg < 3; ++cg) {
            flush_row(v.d_chi_geom_emb_f32_io + static_cast<Sz>(cg) * w, 35 + cg);
        }
    }
    if (has_cf) {
        float* dst_cf =
            v.d_w_cand_feat_f32_io + static_cast<Sz>(col) * static_cast<Sz>(kCandFeatCols);
#pragma unroll
        for (int f = 0; f < kCandFeatCols; ++f) {
            const float val = s_dw_cf[f][tid];
            if (val != 0.0F) {
                atomicAdd(dst_cf + f, val);
            }
        }
    }
}

// 2. Softcap Forward & Backward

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
    check_cuda(cudaGetLastError(), "v72_edit_scorer_fwd");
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
    check_cuda(cudaGetLastError(), "v72_edit_scorer_bwd");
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
    check_cuda(cudaGetLastError(), "v72_softcap_fwd");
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
    check_cuda(cudaGetLastError(), "v72_softcap_bwd");
}

}  // namespace hydra3::v72
