#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/config.hpp"
#include "v71/arch/h100/detail/h100_ptx.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"
#include "v71/arch/h100/detail/scorer_desc_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using namespace h100_vec;
using namespace h100_scorer;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

constexpr int kW512 = 512;
constexpr int kScorerThreads = 64;
constexpr int kSliceThreads = 128;
constexpr int kRmsFwdWarps = kSliceThreads / 32;
constexpr int kScBwdBatch = 32;

// Vectorized Hopper Scorer Edit Gather forward (width == 512):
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

// Vectorized Hopper Scorer Edit Gather backward (width == 512):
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

// Hopper vectorized scorer dot+softcap backward (width <= 512, multiple of 4):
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
        red_v4_nz(dst, is_al(v.dw3_out, 15U), acc_dw3.x, acc_dw3.y, acc_dw3.z, acc_dw3.w);
    }
}

// Hopper fused scorer residual add + RMSNorm forward (width <= 512, multiple of 4):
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
