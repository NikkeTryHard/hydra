#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kGatherThreads = 128;
constexpr int kGatherWarps = kGatherThreads / 32;
constexpr int kSoftCapBwdRowsPerCta = 32;
constexpr unsigned int kSoftCapBwdMaxCtasX = 64U;
constexpr int kScalarFlagCount = 14;
constexpr float kMaxOwnCountF = 4.0F;
constexpr float kInvMaxOwnCount = 0.25F;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

struct DecodedDescV71 {
    int kind;
    int src_raw;
    int pri_raw;
    bool src_ok;
    bool pri_ok;
    std::uint32_t scal_mask;
    std::uint32_t rem_pack;
    std::uint32_t red_mask;
};

// Mirrors scorer_edit_fwd.cu:34-66 and mahcu/include/mahcu/token_wire.hpp:1225-1243:
// [0]=act_id, [1]=kind, [2]=source(0..3 or absent), [3]=primary_face(0..33 or -1),
// [4]=primary_red, [5]=from_draw, [6]=declare_riichi,
// [7..10]=rem[0..3], [11..14]=rem_red[0..3], [15]=claim_intent.
__device__ __forceinline__ DecodedDescV71 decode_desc_i8_row(const std::int8_t* row) {
    DecodedDescV71 d{};
    const int k_raw = static_cast<int>(row[1]);
    d.kind = (k_raw < 0) ? 0 : ((k_raw >= kActionKindCount) ? (kActionKindCount - 1) : k_raw);
    d.src_raw = static_cast<int>(row[2]);
    d.src_ok = (d.src_raw >= 0 && d.src_raw < kSeatTokens);
    d.pri_raw = static_cast<int>(row[3]);
    d.pri_ok = (d.pri_raw >= 0 && d.pri_raw < kTileFaces);

    std::uint32_t sm = ((d.pri_ok && static_cast<int>(row[4]) > 0) ? 1U : 0U) |
        ((static_cast<int>(row[5]) > 0) ? 2U : 0U) | ((static_cast<int>(row[6]) > 0) ? 4U : 0U) |
        ((static_cast<int>(row[15]) > 0) ? 8U : 0U) | (d.src_ok ? 16U : 0U) | (d.pri_ok ? 32U : 0U);
    d.rem_pack = 0U;
    d.red_mask = 0U;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rr = static_cast<int>(row[7 + j]);
        const bool rok = (rr >= 0 && rr < kTileFaces);
        const unsigned int ju = static_cast<unsigned int>(j);
        d.rem_pack |= (rok ? static_cast<std::uint32_t>(rr) : 0xFFU) << (ju * 8U);
        if (rok) {
            sm |= 1U << (6U + ju);
            if (static_cast<int>(row[11 + j]) > 0) {
                d.red_mask |= (1U << ju);
                sm |= 1U << (10U + ju);
            }
        }
    }
    d.scal_mask = sm;
    return d;
}

struct EditFaceV71 {
    int face;
    int cnt;
    float bc;
    float br;
    float ac;
    float ar;
};

__device__ __forceinline__ bool next_unique_edit_face_v71(
    const DecodedDescV71& d,
    int i,
    const float* s_own_cnt,
    const float* s_own_red,
    EditFaceV71& out
) {
    const std::uint32_t f_u = (d.rem_pack >> (static_cast<unsigned int>(i) * 8U)) & 0xFFU;
    if (f_u == 0xFFU) {
        return false;
    }
    bool dup = false;
    int cnt = 0;
    int rsum = 0;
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

__device__ __forceinline__ void load_own_tile_stats_v71(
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
        const std::size_t base =
            (static_cast<std::size_t>(b) * static_cast<std::size_t>(kTokenCount) +
             static_cast<std::size_t>(tid)) *
            static_cast<std::size_t>(token_width);
        s_own_cnt[tid] = fminf(fmaxf(tokens_f32[base + 0U], 0.0F), kMaxOwnCountF);
        s_own_red[tid] = fminf(fmaxf(tokens_f32[base + 1U], 0.0F), 1.0F);
    } else {
        s_own_cnt[tid] = 0.0F;
        s_own_red[tid] = 0.0F;
    }
}

}  // namespace

// Grid: (batch, ceil(width / 128)), Block: 128 threads.
// No null_seat: when !src_ok, desc_in[row, 2W..3W) is strictly 0.0F.
__global__ void __launch_bounds__(kGatherThreads, 4) v71_scorer_edit_gather_fwd_kernel(
    ScorerEditV71Config cfg,
    ScorerEditV71FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    const int lc = (b < cfg.batch) ? static_cast<int>(v.legal_count[b]) : 0;
    if (lc <= 0) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.y) * kGatherThreads + tid;

    __shared__ float s_own_cnt[kTileFaces];
    __shared__ float s_own_red[kTileFaces];
    load_own_tile_stats_v71(v.tokens_f32, b, cfg.token_width, tid, s_own_cnt, s_own_red);
    __syncthreads();
    if (col >= cfg.width) {
        return;
    }

    const std::size_t w_sz = static_cast<std::size_t>(cfg.width);
    const std::size_t col_sz = static_cast<std::size_t>(col);
    const std::size_t enc_b =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kTokenCount) * w_sz + col_sz;
    const float h_self = v.enc_h[enc_b + static_cast<std::size_t>(kSelfSeatToken) * w_sz];
    const float h_match = v.enc_h[enc_b + static_cast<std::size_t>(kMatchToken) * w_sz];
    const float null_t = v.null_tile[col_sz];
    const std::uint32_t row_off = v.offsets[b];
    const int row_limit = (cfg.cand_cap < cfg.total_cands) ? cfg.cand_cap : cfg.total_cands;

    for (int k = 0; k < lc; ++k) {
        const int r = static_cast<int>(row_off) + k;
        if (r < 0 || r >= row_limit) {
            continue;
        }
        const std::size_t r_sz = static_cast<std::size_t>(r);
        const DecodedDescV71 d =
            decode_desc_i8_row(v.desc_i8 + r_sz * static_cast<std::size_t>(kActionWidth));

        if (v.desc_in_out != nullptr || v.desc_in_bf16_out != nullptr) {
            const float d0 = v.kind_emb[static_cast<std::size_t>(d.kind) * w_sz + col_sz];
            const float d1 =
                d.pri_ok ? v.enc_h[enc_b + static_cast<std::size_t>(d.pri_raw) * w_sz] : null_t;
            const float d2 = d.src_ok
                ? v.enc_h[enc_b + static_cast<std::size_t>(kSelfSeatToken + d.src_raw) * w_sz]
                : 0.0F;
            const float d3 = h_match;
            const std::size_t db = r_sz * 4U * w_sz + col_sz;
            if (v.desc_in_out != nullptr) {
                v.desc_in_out[db + 0U * w_sz] = d0;
                v.desc_in_out[db + 1U * w_sz] = d1;
                v.desc_in_out[db + 2U * w_sz] = d2;
                v.desc_in_out[db + 3U * w_sz] = d3;
            }
            if (v.desc_in_bf16_out != nullptr) {
                v.desc_in_bf16_out[db + 0U * w_sz] = __float2bfloat16_rn(d0);
                v.desc_in_bf16_out[db + 1U * w_sz] = __float2bfloat16_rn(d1);
                v.desc_in_bf16_out[db + 2U * w_sz] = __float2bfloat16_rn(d2);
                v.desc_in_bf16_out[db + 3U * w_sz] = __float2bfloat16_rn(d3);
            }
        }

        if (v.edit_in_out != nullptr || v.edit_in_bf16_out != nullptr) {
            float e0 = 0.0F;
            float e1 = 0.0F;
            float e2 = 0.0F;
            float e3 = 0.0F;
            float e4 = 0.0F;
            if (d.rem_pack != 0xFFFFFFFFU) {
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    EditFaceV71 ef{};
                    if (!next_unique_edit_face_v71(d, i, s_own_cnt, s_own_red, ef)) {
                        continue;
                    }
                    const float hf = v.enc_h[enc_b + static_cast<std::size_t>(ef.face) * w_sz];
                    e0 += (static_cast<float>(ef.cnt) * kInvMaxOwnCount) * hf;
                    e1 += (ef.bc * kInvMaxOwnCount) * hf;
                    e2 += (ef.ac * kInvMaxOwnCount) * hf;
                    e3 += ef.br * hf;
                    e4 += ef.ar * hf;
                }
            }
            const float flag_v = (col < kScalarFlagCount &&
                                  ((d.scal_mask >> static_cast<unsigned int>(col)) & 1U) != 0U)
                ? 1.0F
                : 0.0F;
            const float e5 = h_self + flag_v;
            const std::size_t eb = r_sz * 6U * w_sz + col_sz;
            if (v.edit_in_out != nullptr) {
                v.edit_in_out[eb + 0U * w_sz] = e0;
                v.edit_in_out[eb + 1U * w_sz] = e1;
                v.edit_in_out[eb + 2U * w_sz] = e2;
                v.edit_in_out[eb + 3U * w_sz] = e3;
                v.edit_in_out[eb + 4U * w_sz] = e4;
                v.edit_in_out[eb + 5U * w_sz] = e5;
            }
            if (v.edit_in_bf16_out != nullptr) {
                v.edit_in_bf16_out[eb + 0U * w_sz] = __float2bfloat16_rn(e0);
                v.edit_in_bf16_out[eb + 1U * w_sz] = __float2bfloat16_rn(e1);
                v.edit_in_bf16_out[eb + 2U * w_sz] = __float2bfloat16_rn(e2);
                v.edit_in_bf16_out[eb + 3U * w_sz] = __float2bfloat16_rn(e3);
                v.edit_in_bf16_out[eb + 4U * w_sz] = __float2bfloat16_rn(e4);
                v.edit_in_bf16_out[eb + 5U * w_sz] = __float2bfloat16_rn(e5);
            }
        }
    }
}

// Grid: (batch, ceil(width / 128)), Block: 128 threads.
// Accumulates all 39 per-game token grads in SMEM so d_enc_h has ZERO global atomicAdd.
__global__ void __launch_bounds__(kGatherThreads, 2) v71_scorer_edit_gather_bwd_kernel(
    ScorerEditV71Config cfg,
    ScorerEditV71BwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    const int lc = (b < cfg.batch) ? static_cast<int>(v.legal_count[b]) : 0;
    if (lc <= 0) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.y) * kGatherThreads + tid;

    __shared__ float s_own_cnt[kTileFaces];
    __shared__ float s_own_red[kTileFaces];
    __shared__ float s_tok[kTokenCount][kGatherThreads];
    __shared__ float s_kind[kActionKindCount][kGatherThreads];

    load_own_tile_stats_v71(v.tokens_f32, b, cfg.token_width, tid, s_own_cnt, s_own_red);
#pragma unroll
    for (int t = 0; t < kTokenCount; ++t) {
        s_tok[t][tid] = 0.0F;
    }
#pragma unroll
    for (int k = 0; k < kActionKindCount; ++k) {
        s_kind[k][tid] = 0.0F;
    }
    __syncthreads();
    if (col >= cfg.width) {
        return;
    }

    const std::size_t w_sz = static_cast<std::size_t>(cfg.width);
    const std::size_t col_sz = static_cast<std::size_t>(col);
    const std::uint32_t row_off = v.offsets[b];
    const int row_limit = (cfg.cand_cap < cfg.total_cands) ? cfg.cand_cap : cfg.total_cands;
    float acc_null = 0.0F;

    for (int k = 0; k < lc; ++k) {
        const int r = static_cast<int>(row_off) + k;
        if (r < 0 || r >= row_limit) {
            continue;
        }
        const std::size_t r_sz = static_cast<std::size_t>(r);
        const DecodedDescV71 d =
            decode_desc_i8_row(v.desc_i8 + r_sz * static_cast<std::size_t>(kActionWidth));

        if (v.d_desc_in != nullptr) {
            const std::size_t db = r_sz * 4U * w_sz + col_sz;
            s_kind[d.kind][tid] += v.d_desc_in[db + 0U * w_sz];
            const float gd1 = v.d_desc_in[db + 1U * w_sz];
            if (d.pri_ok) {
                s_tok[d.pri_raw][tid] += gd1;
            } else {
                acc_null += gd1;
            }
            if (d.src_ok) {
                s_tok[kSelfSeatToken + d.src_raw][tid] += v.d_desc_in[db + 2U * w_sz];
            }
            s_tok[kMatchToken][tid] += v.d_desc_in[db + 3U * w_sz];
        }

        if (v.d_edit_in != nullptr) {
            const std::size_t eb = r_sz * 6U * w_sz + col_sz;
            s_tok[kSelfSeatToken][tid] += v.d_edit_in[eb + 5U * w_sz];
            if (d.rem_pack != 0xFFFFFFFFU) {
                const float ge0 = v.d_edit_in[eb + 0U * w_sz];
                const float ge1 = v.d_edit_in[eb + 1U * w_sz];
                const float ge2 = v.d_edit_in[eb + 2U * w_sz];
                const float ge3 = v.d_edit_in[eb + 3U * w_sz];
                const float ge4 = v.d_edit_in[eb + 4U * w_sz];
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    EditFaceV71 ef{};
                    if (!next_unique_edit_face_v71(d, i, s_own_cnt, s_own_red, ef)) {
                        continue;
                    }
                    s_tok[ef.face][tid] += ge0 * (static_cast<float>(ef.cnt) * kInvMaxOwnCount) +
                        ge1 * (ef.bc * kInvMaxOwnCount) + ge2 * (ef.ac * kInvMaxOwnCount) +
                        ge3 * ef.br + ge4 * ef.ar;
                }
            }
        }
    }

    if (v.d_enc_h != nullptr) {
        const std::size_t enc_b =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(kTokenCount) * w_sz + col_sz;
        for (int t = 0; t < kTokenCount; ++t) {
            const float g = s_tok[t][tid];
            if (g != 0.0F) {
                v.d_enc_h[enc_b + static_cast<std::size_t>(t) * w_sz] += g;
            }
        }
    }
    if (v.d_kind_emb != nullptr) {
        for (int k = 0; k < kActionKindCount; ++k) {
            const float gk = s_kind[k][tid];
            if (gk != 0.0F) {
                atomicAdd(&v.d_kind_emb[static_cast<std::size_t>(k) * w_sz + col_sz], gk);
            }
        }
    }
    if (v.d_null_tile != nullptr && acc_null != 0.0F) {
        atomicAdd(&v.d_null_tile[col_sz], acc_null);
    }
}

// 1 warp per candidate row: parameter-free RMSNorm + dot(w3) + Gemma-2 softcap.
// Strictly zeroes padded rows [total_cands, cand_cap).
__global__ void __launch_bounds__(kGatherThreads, 4) v71_scorer_dot_softcap_fwd_kernel(
    SoftCapConfig cfg,
    SoftCapFwdViews v
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * kGatherWarps + warp;
    const int eff_cap = (cfg.cand_cap >= cfg.total_cands) ? cfg.cand_cap : cfg.total_cands;
    if (row >= eff_cap) {
        return;
    }

    float rstd = 1.0F;
    float z_raw = 0.0F;
    float logit = 0.0F;
    if (row < cfg.total_cands) {
        const float* h_row =
            v.h1 + static_cast<std::size_t>(row) * static_cast<std::size_t>(cfg.width);
        float sq = 0.0F;
        float dot = 0.0F;
        for (int c = lane; c < cfg.width; c += 32) {
            const float hv = h_row[c];
            sq += hv * hv;
            dot += hv * v.w3[c];
        }
        sq = warp_sum_f32(sq);
        dot = warp_sum_f32(dot);
        rstd = rsqrtf(sq / static_cast<float>(cfg.width) + cfg.rms_eps);
        z_raw = dot * rstd;
        logit = (cfg.softcap > 0.0F) ? (cfg.softcap * tanhf(z_raw / cfg.softcap)) : z_raw;
    }
    if (lane == 0) {
        if (v.h1_rstd_out != nullptr) {
            v.h1_rstd_out[row] = rstd;
        }
        if (v.z_raw_out != nullptr) {
            v.z_raw_out[row] = z_raw;
        }
        if (v.logits_out != nullptr) {
            v.logits_out[row] = logit;
        }
    }
}

// Grid: (min(ceil(eff_cap / 32), 64), ceil(width / 128)), Block: 128 threads.
// Exact RMSNorm + dot + softcap backward; strictly zeroes dh1 for padded rows.
__global__ void __launch_bounds__(kGatherThreads, 4) v71_scorer_dot_softcap_bwd_kernel(
    SoftCapConfig cfg,
    SoftCapBwdViews v
) {
    const int col = static_cast<int>(blockIdx.y) * kGatherThreads + static_cast<int>(threadIdx.x);
    if (col >= cfg.width) {
        return;
    }

    const int eff_cap = (cfg.cand_cap >= cfg.total_cands) ? cfg.cand_cap : cfg.total_cands;
    const std::size_t w_sz = static_cast<std::size_t>(cfg.width);
    const std::size_t col_sz = static_cast<std::size_t>(col);
    const float wv = (v.w3 != nullptr) ? v.w3[col_sz] : 0.0F;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const bool use_cap = (cfg.softcap > 0.0F);
    const float inv_cap = use_cap ? (1.0F / cfg.softcap) : 0.0F;

    float acc_dw3 = 0.0F;
    const int r_stride = static_cast<int>(gridDim.x) * kSoftCapBwdRowsPerCta;
    for (int r_base = static_cast<int>(blockIdx.x) * kSoftCapBwdRowsPerCta; r_base < eff_cap;
         r_base += r_stride) {
        const int r_end =
            (r_base + kSoftCapBwdRowsPerCta < eff_cap) ? (r_base + kSoftCapBwdRowsPerCta) : eff_cap;
        for (int r = r_base; r < r_end; ++r) {
            const std::size_t idx = static_cast<std::size_t>(r) * w_sz + col_sz;
            if (r >= cfg.total_cands) {
                if (v.dh1_out != nullptr) {
                    v.dh1_out[idx] = 0.0F;
                }
                continue;
            }
            const float z = v.z_raw[r];
            const float rstd = v.h1_rstd[r];
            const float hv = v.h1[idx];
            const float th = use_cap ? tanhf(z * inv_cap) : 0.0F;
            const float dz = use_cap ? (v.d_logits[r] * (1.0F - th * th)) : v.d_logits[r];
            if (v.dh1_out != nullptr) {
                v.dh1_out[idx] = dz * rstd * (wv - hv * (z * rstd * inv_w));
            }
            acc_dw3 += dz * hv * rstd;
        }
    }
    if (v.dw3_out != nullptr && acc_dw3 != 0.0F) {
        atomicAdd(&v.dw3_out[col_sz], acc_dw3);
    }
}

void launch_v71_scorer_edit_gather_fwd(
    const ScorerEditV71Config& cfg,
    const ScorerEditV71FwdViews& v,
    cudaStream_t s
) {
    if (cfg.width <= 0) {
        return;
    }
    const int eff_cap = (cfg.cand_cap >= cfg.total_cands) ? cfg.cand_cap : cfg.total_cands;
    const bool has_out = (v.edit_in_out != nullptr) || (v.desc_in_out != nullptr) ||
        (v.edit_in_bf16_out != nullptr) || (v.desc_in_bf16_out != nullptr);
    if (cfg.batch > 0 && cfg.total_cands > 0 && has_out && v.enc_h != nullptr &&
        v.desc_i8 != nullptr && v.offsets != nullptr && v.legal_count != nullptr &&
        v.kind_emb != nullptr && v.null_tile != nullptr) {
        if (!(detail::query_cur_is_hopper() &&
              try_launch_v71_scorer_edit_gather_fwd_h100(cfg, v, s))) {
            const dim3 grid(
                static_cast<unsigned int>(cfg.batch),
                static_cast<unsigned int>((cfg.width + kGatherThreads - 1) / kGatherThreads)
            );
            v71_scorer_edit_gather_fwd_kernel<<<grid, kGatherThreads, 0, s>>>(cfg, v);
        }
    }
    if (eff_cap > cfg.total_cands) {
        const std::size_t r0 = static_cast<std::size_t>(cfg.total_cands > 0 ? cfg.total_cands : 0);
        const std::size_t n_pad = static_cast<std::size_t>(eff_cap) - r0;
        const std::size_t w_sz = static_cast<std::size_t>(cfg.width);
        auto zero_tail = [&](auto* dst, std::size_t mult) {
            if (dst != nullptr) {
                (void)cudaMemsetAsync(
                    dst + r0 * mult * w_sz,
                    0,
                    n_pad * mult * w_sz * sizeof(*dst),
                    s
                );
            }
        };
        zero_tail(v.edit_in_out, 6U);
        zero_tail(v.desc_in_out, 4U);
        zero_tail(v.edit_in_bf16_out, 6U);
        zero_tail(v.desc_in_bf16_out, 4U);
    }
}

void launch_v71_scorer_edit_gather_bwd(
    const ScorerEditV71Config& cfg,
    const ScorerEditV71BwdViews& v,
    cudaStream_t s
) {
    if (cfg.batch <= 0 || cfg.width <= 0 || cfg.total_cands <= 0 || v.desc_i8 == nullptr ||
        v.offsets == nullptr || v.legal_count == nullptr ||
        (v.d_edit_in == nullptr && v.d_desc_in == nullptr)) {
        return;
    }
    if (detail::query_cur_is_hopper() && try_launch_v71_scorer_edit_gather_bwd_h100(cfg, v, s)) {
        return;
    }
    const dim3 grid(
        static_cast<unsigned int>(cfg.batch),
        static_cast<unsigned int>((cfg.width + kGatherThreads - 1) / kGatherThreads)
    );
    v71_scorer_edit_gather_bwd_kernel<<<grid, kGatherThreads, 0, s>>>(cfg, v);
}

void launch_v71_scorer_dot_softcap_fwd(
    const SoftCapConfig& cfg,
    const SoftCapFwdViews& v,
    cudaStream_t s
) {
    const int eff_cap = (cfg.cand_cap >= cfg.total_cands) ? cfg.cand_cap : cfg.total_cands;
    if (eff_cap <= 0 || cfg.width <= 0 ||
        (cfg.total_cands > 0 && (v.h1 == nullptr || v.w3 == nullptr))) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((eff_cap + kGatherWarps - 1) / kGatherWarps);
    v71_scorer_dot_softcap_fwd_kernel<<<blocks, kGatherThreads, 0, s>>>(cfg, v);
}

void launch_v71_scorer_dot_softcap_bwd(
    const SoftCapConfig& cfg,
    const SoftCapBwdViews& v,
    cudaStream_t s
) {
    const int eff_cap = (cfg.cand_cap >= cfg.total_cands) ? cfg.cand_cap : cfg.total_cands;
    if (eff_cap <= 0 || cfg.width <= 0) {
        return;
    }
    if (cfg.total_cands > 0 &&
        (v.w3 == nullptr || v.h1 == nullptr || v.h1_rstd == nullptr || v.z_raw == nullptr ||
         v.d_logits == nullptr)) {
        return;
    }
    if (detail::query_cur_is_hopper() && try_launch_v71_scorer_dot_softcap_bwd_h100(cfg, v, s)) {
        return;
    }
    const unsigned int need_x =
        static_cast<unsigned int>((eff_cap + kSoftCapBwdRowsPerCta - 1) / kSoftCapBwdRowsPerCta);
    const dim3 grid(
        (need_x < kSoftCapBwdMaxCtasX) ? need_x : kSoftCapBwdMaxCtasX,
        static_cast<unsigned int>((cfg.width + kGatherThreads - 1) / kGatherThreads)
    );
    v71_scorer_dot_softcap_bwd_kernel<<<grid, kGatherThreads, 0, s>>>(cfg, v);
}

}  // namespace hydra3::v71::kernels
