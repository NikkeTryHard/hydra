#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/kernels/v8_attn.cuh"
#include "hydra3/kernels/v8_belief_cd1.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/arch/sm120_opt.hpp"
#include "hydra3/v72/attn_g1_graph_tc.hpp"
#include "hydra3/v72/event_gru.hpp"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_block_ops.hpp"
#include "hydra3/v72/v72_heads.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "v72_gemm_detail.cuh"

namespace hydra3::v72 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

__global__ void __launch_bounds__(256, 4) v72_add_bias_silu_bf16_kernel(
    const Bf16* x,
    const Bf16* bias,
    const Bf16* res_opt,
    Bf16* pre_out,
    Bf16* act_out,
    int rows,
    int cols
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(rows) * static_cast<Sz>(cols);
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>(idx % static_cast<Sz>(cols));
    float v = __bfloat162float(x[idx]) + __bfloat162float(bias[c]);
    if (res_opt != nullptr) {
        v += __bfloat162float(res_opt[idx]);
    }
    if (pre_out != nullptr) {
        pre_out[idx] = __float2bfloat16(v);
    }
    act_out[idx] = __float2bfloat16(v / (1.0F + expf(-v)));
}

__global__ void __launch_bounds__(
    256,
    4
) v72_add_bias_f32_kernel(float* y, const float* bias, int rows, int cols) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(rows) * static_cast<Sz>(cols);
    if (idx >= total) {
        return;
    }
    y[idx] += bias[idx % static_cast<Sz>(cols)];
}

__global__ void __launch_bounds__(
    256,
    4
) v72_add_loop_emb_bf16_kernel(Bf16* dst_io, const Bf16* loop_emb, int rows, int width) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(rows) * static_cast<Sz>(width);
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>(idx % static_cast<Sz>(width));
    dst_io[idx] = __float2bfloat16(__bfloat162float(dst_io[idx]) + __bfloat162float(loop_emb[c]));
}

// Reprices per-action 4-rank logits [TC, 4] via softmax(z) . payoff.u -> Q_u [TC] (STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_dist_q_rank4_reprice_kernel(
    const float* q_rk4_logits,
    float* q_out,
    int total_cands,
    V72PayoffVec payoff
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= total_cands) {
        return;
    }
    const float* z = q_rk4_logits + static_cast<Sz>(c) * 4U;
    const float z0 = z[0];
    const float z1 = z[1];
    const float z2 = z[2];
    const float z3 = z[3];
    const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
    const float e0 = expf(z0 - mx);
    const float e1 = expf(z1 - mx);
    const float e2 = expf(z2 - mx);
    const float e3 = expf(z3 - mx);
    const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    q_out[c] = (e0 * payoff.u[0] + e1 * payoff.u[1] + e2 * payoff.u[2] + e3 * payoff.u[3]) * inv;
}

// Builds B1_CD1 [B, 4, 37] logits from seat_p [B, 4, R_b] (opp1, opp2, opp3, glob)
// and tile_p [B, 37, R_b] (34 standard tiles + 3 red5 slots from tiles 4, 13, 22).
__global__ void __launch_bounds__(128, 6) v72_b1_bilinear_fwd_kernel(
    const float* seat_p,  // [B, 4, 128]
    const float* tile_p,  // [B, 37, 128]
    const float* b1_bias,  // [4, 37]
    float* logits_out,  // [B, 4, 37]
    int batch
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int kR = kV72BeliefRank;
    const float scale = rsqrtf(static_cast<float>(kR));
    const float* sp = seat_p + static_cast<Sz>(b) * 4U * kR;
    const float* tp = tile_p + static_cast<Sz>(b) * 37U * kR;
    float* out = logits_out + static_cast<Sz>(b) * 148U;

    for (int zf = tid; zf < 148; zf += 128) {
        const int z = zf / 37;
        const int f = zf - z * 37;
        float acc = 0.0F;
        for (int r = 0; r < kR; ++r) {
            acc += sp[z * kR + r] * tp[f * kR + r];
        }
        out[zf] = acc * scale + b1_bias[zf];
    }
}

// Extracts B1 inputs: 4 zone tokens [opp1(35), opp2(36), opp3(37), glob(38)] and 3 red5 tiles (4,13,22)
__global__ void __launch_bounds__(256, 4) v72_b1_gather_tokens_kernel(
    const Bf16* encoded,  // [B, 39, W]
    Bf16* zones_out,  // [B, 4, W]
    Bf16* red5_out,  // [B, 3, W]
    int batch,
    int width
) {
    const Sz w = static_cast<Sz>(width);
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(batch) * 7U * w;
    if (idx >= total) {
        return;
    }
    const Sz row = idx / w;
    const Sz col = idx - row * w;
    const Sz b = row / 7U;
    const int slot = static_cast<int>(row - b * 7U);
    if (slot < 4) {
        const int tok = 35 + slot;  // 35=opp1, 36=opp2, 37=opp3, 38=glob(WallBag)
        zones_out[(b * 4U + static_cast<Sz>(slot)) * w + col] =
            encoded[(b * 39U + static_cast<Sz>(tok)) * w + col];
    } else {
        constexpr int kRedFace[3] = {4, 13, 22};
        const int rslot = slot - 4;
        red5_out[(b * 3U + static_cast<Sz>(rslot)) * w + col] =
            encoded[(b * 39U + static_cast<Sz>(kRedFace[rslot])) * w + col];
    }
}

// Packs [B, 34, 128] + [B, 3, 128] -> [B, 37, 128]
__global__ void __launch_bounds__(256, 4) v72_b1_pack_tiles37_kernel(
    const float* t34,  // [B, 34, 128]
    const float* t3,  // [B, 3, 128]
    float* out37,  // [B, 37, 128]
    int batch
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(batch) * 37U * kV72BeliefRank;
    if (idx >= total) {
        return;
    }
    const Sz row = idx / kV72BeliefRank;
    const Sz c = idx - row * kV72BeliefRank;
    const Sz b = row / 37U;
    const Sz f = row - b * 37U;
    if (f < 34U) {
        out37[idx] = t34[(b * 34U + f) * kV72BeliefRank + c];
    } else {
        out37[idx] = t3[(b * 3U + (f - 34U)) * kV72BeliefRank + c];
    }
}

// Transpose [B, 34, 3] -> [B, 3, 34] + bias [3]
__global__ void __launch_bounds__(256, 4) v72_b2_transpose_bias_kernel(
    const float* in_b34_3,
    const float* bias3,
    float* out_b3_34,
    int batch
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(batch) * 102U;
    if (idx >= total) {
        return;
    }
    const Sz b = idx / 102U;
    const Sz rem = idx - b * 102U;
    const Sz opp = rem / 34U;
    const Sz f = rem - opp * 34U;
    out_b3_34[idx] = in_b34_3[(b * 34U + f) * 3U + opp] + bias3[opp];
}

EventGruWeights make_eg_weights(const V72ModelParams& p) noexcept {
    EventGruWeights eg{};
    eg.emb_table = p.f32.eg_emb_table;
    eg.dw1_w = p.f32.eg_dw1_w;
    eg.dw1_b = p.f32.eg_dw1_b;
    eg.dw2_w = p.f32.eg_dw2_w;
    eg.dw2_b = p.f32.eg_dw2_b;
    eg.gru_wx = p.f32.eg_gru_wx;
    eg.gru_wh = p.f32.eg_gru_wh;
    eg.gru_bx = p.f32.eg_gru_bx;
    eg.gru_bh = p.f32.eg_gru_bh;
    return eg;
}

}  // namespace

void v72_model_forward(
    const V72ModelParams& params,
    V72ModelWorkspace& ws,
    const V72ForwardInput& in,
    V72ForwardOutput& out,
    bool train_mode,
    cudaStream_t stream
) {
    const bool use_sm120 = sm120::v72_use_sm120_opt();
    const bool save_bwd = train_mode && !ws.inference_only;
    const auto& cfg = params.cfg;
    const int B = in.batch;
    const int TC = in.total_cands;
    if (B <= 0 || B > ws.max_batch || TC < 0 || TC > ws.max_cands || in.tokens_bf16 == nullptr) {
        throw std::invalid_argument("v72_model_forward: invalid batch/cands/tokens");
    }
    detail::ck_blas(cublasSetStream(ws.cublas, stream), "v72_model_forward setStream");
    ws.active_stream = stream;

    const int S = kV72SeqLen;
    const int R = B * S;
    const int W = cfg.width;
    const Sz wu = static_cast<Sz>(W);
    const int H = cfg.heads;
    const int F = cfg.swiglu_ff;
    const Sz rw_elems = static_cast<Sz>(R) * static_cast<Sz>(W);

    // 1. Stem linear [B*39, wire_width] @ w_stem[W, wire_width]^T -> stem_spatial [B*39, W]
    detail::gemm_fwd_bf16(
        ws,
        R,
        W,
        cfg.wire_width,
        in.tokens_bf16,
        params.bf16.w_stem,
        ws.stem_spatial
    );

    // 2. Optional Event-GRU [B, 39, 2*De] -> eg_proj [B*39, W]
    const Bf16* eg_proj_ptr = nullptr;
    if (cfg.enable_event_gru && in.events_u32 != nullptr && in.event_lens != nullptr &&
        in.event_seq_len > 0) {
        EventGruConfig
            ecfg{B, in.event_seq_len, cfg.event_dim, cfg.event_conv_k, false, in.event_stride};
        const EventGruWorkspace eg_ws =
            bind_event_gru_workspace(ws.eg_ws_buf, ecfg, !ws.inference_only);
        EventGruFwdViews efv{};
        efv.events_u32 = in.events_u32;
        efv.event_lens = in.event_lens;
        efv.out_tokens_2d = ws.eg_tokens_2d_f32;
        efv.cache_x0 = save_bwd ? ws.eg_cache_x0 : nullptr;
        efv.cache_c1 = save_bwd ? ws.eg_cache_c1 : nullptr;
        efv.cache_c2 = save_bwd ? ws.eg_cache_c2 : nullptr;
        efv.cache_h = save_bwd ? ws.eg_cache_h : nullptr;
        efv.cache_gates = save_bwd ? ws.eg_cache_gates : nullptr;
        if (use_sm120) {
            sm120::launch_v72_event_gru_fwd_sm120(
                ws.cublas,
                ecfg,
                make_eg_weights(params),
                efv,
                eg_ws,
                stream
            );
        } else {
            launch_v72_event_gru_fwd(ws.cublas, ecfg, make_eg_weights(params), efv, eg_ws, stream);
        }
        launch_v72_f32_to_bf16(
            ws.eg_tokens_2d_f32,
            ws.eg_tokens_2d_bf16,
            static_cast<Sz>(R) * static_cast<Sz>(2 * cfg.event_dim),
            stream
        );
        detail::gemm_fwd_bf16(
            ws,
            R,
            W,
            2 * cfg.event_dim,
            ws.eg_tokens_2d_bf16,
            params.bf16.eg_w_out_proj,
            ws.eg_proj_bf16
        );
        eg_proj_ptr = ws.eg_proj_bf16;
    }

    // Fuse spatial_proj + event_proj + pos_emb -> stem_pre, then Stem RMSNorm -> res_hist[0]
    launch_v72_stem_fuse_add(
        {B, S, W},
        {ws.stem_spatial, eg_proj_ptr, params.bf16.pos_emb, ws.stem_pre},
        stream
    );
    launch_v72_rmsnorm_fwd(
        {R, W, cfg.rms_eps},
        {ws.stem_pre, params.bf16.gamma_stem, ws.res_hist[0], ws.stem_rstd},
        stream
    );

    // 3. Transformer Backbone (eff_d layers; supports weight-tied recurrent core + loop-aware AttnRes)
    const int eff_d = cfg.effective_depth();
    for (int l = 0; l < eff_d; ++l) {
        const int pl = cfg.phys_layer_for_exec(l);
        const auto& lp = params.bf16.layers[pl];
        const int sub_a = 2 * l;
        const int sub_f = 2 * l + 1;

        // --- Attention Sub-layer ---
        const int lp_pass = cfg.loop_pass_for_exec(l);
        const Bf16* loop_emb_ptr =
            (lp_pass >= 1 && ((l - cfg.rec_core_start) % cfg.rec_core_len) == 0)
            ? params.bf16.loop_emb[lp_pass]
            : nullptr;
        bool fused_attn_ar = false;
        if (use_sm120 && cfg.enable_attn_res) {
            int slots[kV72MaxAttnResSources]{};
            const int ns = detail::attnres_source_slots(sub_a, eff_d, slots);
            sm120::BlockAttnResRmsNormFwdSm120Views fv{};
            for (int k = 0; k < ns; ++k) {
                fv.sources_bf16[k] = ws.res_hist[slots[k]];
            }
            fv.query_bf16 = params.bf16.attnres_q[sub_a];
            fv.loop_emb_opt = loop_emb_ptr;
            fv.rms_gamma_bf16 = lp.gamma_pre_attn;
            fv.ar_out_opt = save_bwd ? ws.ar_out[sub_a] : nullptr;
            fv.alpha_out = save_bwd ? ws.ar_alpha[sub_a] : nullptr;
            fv.rstd_out = save_bwd ? ws.ar_rstd[sub_a] : nullptr;
            fv.ln_out_bf16 = ws.ln_attn_out[l];
            fv.ln_rstd_out = save_bwd ? ws.ln_attn_rstd[l] : nullptr;
            fused_attn_ar = sm120::try_launch_v72_block_attnres_rmsnorm_fwd_sm120(
                {R, W, ns, cfg.rms_eps},
                fv,
                stream
            );
        }
        if (!fused_attn_ar) {
            Bf16* attn_in_mut = ws.res_hist[sub_a];
            if (cfg.enable_attn_res) {
                int slots[kV72MaxAttnResSources]{};
                const int ns = detail::attnres_source_slots(sub_a, eff_d, slots);
                BlockAttnResV72FwdViews fv{};
                for (int k = 0; k < ns; ++k) {
                    fv.sources_bf16[k] = ws.res_hist[slots[k]];
                }
                fv.query_bf16 = params.bf16.attnres_q[sub_a];
                fv.out_bf16 = ws.ar_out[sub_a];
                fv.alpha_out = ws.ar_alpha[sub_a];
                fv.rstd_out = ws.ar_rstd[sub_a];
                launch_v72_block_attnres_fwd({R, W, ns, cfg.rms_eps}, fv, stream);
                attn_in_mut = ws.ar_out[sub_a];
            }
            if (loop_emb_ptr != nullptr) {
                const unsigned int blk_le = static_cast<unsigned int>((rw_elems + 255U) / 256U);
                v72_add_loop_emb_bf16_kernel<<<blk_le, 256U, 0U, stream>>>(
                    attn_in_mut,
                    loop_emb_ptr,
                    R,
                    W
                );
            }
            launch_v72_rmsnorm_fwd(
                {R, W, cfg.rms_eps},
                {attn_in_mut, lp.gamma_pre_attn, ws.ln_attn_out[l], ws.ln_attn_rstd[l]},
                stream
            );
        }
        detail::gemm_fwd_bf16(ws, R, 4 * W, W, ws.ln_attn_out[l], lp.w_qgkv, ws.qgkv[l]);
        launch_v72_qk_rmsnorm_fwd(
            {R, H, cfg.head_dim, cfg.rms_eps},
            {ws.qgkv[l],
             lp.gamma_q,
             lp.gamma_k,
             ws.q_norm[l],
             ws.k_norm[l],
             save_bwd ? ws.rstd_q[l] : nullptr,
             save_bwd ? ws.rstd_k[l] : nullptr},
            stream
        );

        if (use_sm120) {
            sm120::launch_v72_attn_g1_direct_graph_fwd_sm120(
                {B, S, H, cfg.head_dim},
                {ws.q_norm[l],
                 ws.k_norm[l],
                 ws.qgkv[l],
                 (cfg.enable_graph_bias && lp.b_graph != nullptr) ? lp.b_graph : nullptr,
                 save_bwd ? ws.attn_raw[l] : nullptr,
                 ws.attn_gated[l],
                 save_bwd ? ws.attn_lse[l] : nullptr},
                stream
            );
        } else {
            const Bf16* bias_ptr = nullptr;
            if (cfg.enable_graph_bias && lp.b_graph != nullptr) {
                hydra3::kernels::v8::SmolgenBiasConfig bcfg{B, H, S, 0};
                hydra3::kernels::v8::SmolgenBiasFwdViews bfv{
                    nullptr,
                    nullptr,
                    lp.b_graph,
                    ws.b_shared[l]
                };
                hydra3::kernels::v8::launch_v8_smolgen_bias_fwd(bcfg, bfv, stream);
                bias_ptr = ws.b_shared[l];
            }

            launch_v72_attn_g1_graph_fwd(
                {B, S, H, cfg.head_dim},
                {ws.q_norm[l],
                 ws.k_norm[l],
                 ws.qgkv[l],
                 bias_ptr,
                 ws.attn_raw[l],
                 ws.attn_gated[l],
                 ws.attn_lse[l]},
                stream
            );
        }

        // Output projection W_o -> res_hist[sub_a + 1] (fresh block start vs accumulate)
        if (cfg.enable_attn_res && detail::is_attnres_block_start(sub_a)) {
            detail::gemm_fwd_bf16(ws, R, W, W, ws.attn_gated[l], lp.w_o, ws.res_hist[sub_a + 1]);
        } else if (use_sm120) {
            detail::gemm_fwd_bf16_add_res_sm120(
                ws,
                R,
                W,
                W,
                ws.attn_gated[l],
                lp.w_o,
                ws.res_hist[sub_a],
                ws.res_hist[sub_a + 1]
            );
        } else {
            detail::gemm_fwd_bf16(ws, R, W, W, ws.attn_gated[l], lp.w_o, ws.d_tmp_w0);
            launch_v72_bf16_add(
                ws.res_hist[sub_a],
                ws.d_tmp_w0,
                ws.res_hist[sub_a + 1],
                rw_elems,
                stream
            );
        }

        // --- FFN Sub-layer (SwiGLU) ---
        bool fused_ffn_ar = false;
        if (use_sm120 && cfg.enable_attn_res) {
            int slots[kV72MaxAttnResSources]{};
            const int ns = detail::attnres_source_slots(sub_f, eff_d, slots);
            sm120::BlockAttnResRmsNormFwdSm120Views fv{};
            for (int k = 0; k < ns; ++k) {
                fv.sources_bf16[k] = ws.res_hist[slots[k]];
            }
            fv.query_bf16 = params.bf16.attnres_q[sub_f];
            fv.rms_gamma_bf16 = lp.gamma_pre_ffn;
            fv.ar_out_opt = save_bwd ? ws.ar_out[sub_f] : nullptr;
            fv.alpha_out = save_bwd ? ws.ar_alpha[sub_f] : nullptr;
            fv.rstd_out = save_bwd ? ws.ar_rstd[sub_f] : nullptr;
            fv.ln_out_bf16 = ws.ln_ffn_out[l];
            fv.ln_rstd_out = save_bwd ? ws.ln_ffn_rstd[l] : nullptr;
            fused_ffn_ar = sm120::try_launch_v72_block_attnres_rmsnorm_fwd_sm120(
                {R, W, ns, cfg.rms_eps},
                fv,
                stream
            );
        }
        if (!fused_ffn_ar) {
            const Bf16* ffn_in = ws.res_hist[sub_f];
            if (cfg.enable_attn_res) {
                int slots[kV72MaxAttnResSources]{};
                const int ns = detail::attnres_source_slots(sub_f, eff_d, slots);
                BlockAttnResV72FwdViews fv{};
                for (int k = 0; k < ns; ++k) {
                    fv.sources_bf16[k] = ws.res_hist[slots[k]];
                }
                fv.query_bf16 = params.bf16.attnres_q[sub_f];
                fv.out_bf16 = ws.ar_out[sub_f];
                fv.alpha_out = ws.ar_alpha[sub_f];
                fv.rstd_out = ws.ar_rstd[sub_f];
                launch_v72_block_attnres_fwd({R, W, ns, cfg.rms_eps}, fv, stream);
                ffn_in = ws.ar_out[sub_f];
            }

            launch_v72_rmsnorm_fwd(
                {R, W, cfg.rms_eps},
                {ffn_in, lp.gamma_pre_ffn, ws.ln_ffn_out[l], ws.ln_ffn_rstd[l]},
                stream
            );
        }
        detail::gemm_fwd_bf16(ws, R, 2 * F, W, ws.ln_ffn_out[l], lp.w_gate_up, ws.ffn_gu[l]);
        launch_v72_swiglu_fwd({R, F}, {ws.ffn_gu[l], ws.ffn_act[l], nullptr, nullptr}, stream);
        if (use_sm120) {
            detail::gemm_fwd_bf16_add_res_sm120(
                ws,
                R,
                W,
                F,
                ws.ffn_act[l],
                lp.w_down,
                ws.res_hist[sub_f],
                ws.res_hist[sub_f + 1]
            );
        } else {
            detail::gemm_fwd_bf16(ws, R, W, F, ws.ffn_act[l], lp.w_down, ws.d_tmp_w0);
            launch_v72_bf16_add(
                ws.res_hist[sub_f],
                ws.d_tmp_w0,
                ws.res_hist[sub_f + 1],
                rw_elems,
                stream
            );
        }
    }

    // 4. Final Block AttnRes Pull + Final RMSNorm -> encoded [B, 39, W]
    const int sub_fin = 2 * eff_d;
    bool fused_fin_ar = false;
    if (use_sm120 && cfg.enable_attn_res) {
        int slots[kV72MaxAttnResSources]{};
        const int ns = detail::attnres_source_slots(sub_fin, eff_d, slots);
        sm120::BlockAttnResRmsNormFwdSm120Views fv{};
        for (int k = 0; k < ns; ++k) {
            fv.sources_bf16[k] = ws.res_hist[slots[k]];
        }
        fv.query_bf16 = params.bf16.attnres_q[sub_fin];
        fv.rms_gamma_bf16 = params.bf16.gamma_final;
        fv.ar_out_opt = save_bwd ? ws.ar_out[sub_fin] : nullptr;
        fv.alpha_out = save_bwd ? ws.ar_alpha[sub_fin] : nullptr;
        fv.rstd_out = save_bwd ? ws.ar_rstd[sub_fin] : nullptr;
        fv.ln_out_bf16 = ws.encoded;
        fv.ln_rstd_out = save_bwd ? ws.final_rstd : nullptr;
        fused_fin_ar = sm120::try_launch_v72_block_attnres_rmsnorm_fwd_sm120(
            {R, W, ns, cfg.rms_eps},
            fv,
            stream
        );
    }
    if (!fused_fin_ar) {
        const Bf16* fin_in = ws.res_hist[sub_fin];
        if (cfg.enable_attn_res) {
            int slots[kV72MaxAttnResSources]{};
            const int ns = detail::attnres_source_slots(sub_fin, eff_d, slots);
            BlockAttnResV72FwdViews fv{};
            for (int k = 0; k < ns; ++k) {
                fv.sources_bf16[k] = ws.res_hist[slots[k]];
            }
            fv.query_bf16 = params.bf16.attnres_q[sub_fin];
            fv.out_bf16 = ws.ar_out[sub_fin];
            fv.alpha_out = ws.ar_alpha[sub_fin];
            fv.rstd_out = ws.ar_rstd[sub_fin];
            launch_v72_block_attnres_fwd({R, W, ns, cfg.rms_eps}, fv, stream);
            fin_in = ws.ar_out[sub_fin];
        }
        launch_v72_rmsnorm_fwd(
            {R, W, cfg.rms_eps},
            {fin_in, params.bf16.gamma_final, ws.encoded, ws.final_rstd},
            stream
        );
    }
    out.encoded_bf16 = ws.encoded;

    // 5. Extract tile/seat/global slices for Heads (only when scorer or belief heads run)
    const bool run_scorer =
        (TC > 0 && in.desc_i8 != nullptr && in.offsets != nullptr && in.legal_count != nullptr);
    const bool run_belief = (!cfg.is_priv_qcritic && !in.skip_belief_heads);
    if (run_scorer || run_belief) {
        launch_v72_extract_slices(B, W, {ws.encoded, ws.tiles, ws.seats, ws.glob}, stream);
    }

    // 6. Cleaned Edit Scorer Head (Actor policy logits OR PrivQCritic Q-values)
    if (run_scorer) {
        detail::gemm_fwd_bf16(ws, B * 34, W, W, ws.tiles, params.bf16.w_tile_prim, ws.tile_prim);
        detail::gemm_fwd_bf16(ws, B * 34, W, W, ws.tiles, params.bf16.w_tile_edit, ws.tile_edit);
        detail::gemm_fwd_bf16(ws, B * 4, W, W, ws.seats, params.bf16.w_seat, ws.seat_proj);
        detail::gemm_fwd_bf16(ws, B, W, W, ws.glob, params.bf16.w_glob, ws.glob_proj);

        launch_v72_edit_scorer_fwd(
            {B, W},
            {in.desc_i8,
             in.offsets,
             in.legal_count,
             ws.tile_prim,
             ws.tile_edit,
             ws.seat_proj,
             ws.glob_proj,
             params.bf16.kind_emb,
             params.bf16.scal_emb,
             params.bf16.null_prim,
             params.bf16.null_seat,
             params.bf16.edit_cnt_emb,
             params.bf16.edit_red_emb,
             params.bf16.b_scorer,
             ws.sc_hpre,
             ws.sc_hact},
            stream
        );
        // Deep 2nd scorer layer (residual + SiLU)
        detail::gemm_fwd_bf16(ws, TC, W, W, ws.sc_hact, params.bf16.w_scorer_mid, ws.d_sc_mid_pre);
        const unsigned int blk_sc =
            static_cast<unsigned int>((static_cast<Sz>(TC) * wu + 255U) / 256U);
        v72_add_bias_silu_bf16_kernel<<<blk_sc, 256U, 0U, stream>>>(
            ws.d_sc_mid_pre,
            params.bf16.b_scorer_mid,
            ws.sc_hact,
            ws.sc_mid_pre,
            ws.sc_mid_act,
            TC,
            W
        );
        if (cfg.is_priv_qcritic && cfg.enable_dist_q_rank4 && params.bf16.w_q_rank4 != nullptr) {
            detail::gemm_fwd_bf16_to_f32(
                ws,
                TC,
                4,
                W,
                ws.sc_mid_act,
                params.bf16.w_q_rank4,
                ws.q_rank4_logits
            );
            v72_add_bias_f32_kernel<<<
                static_cast<unsigned int>((TC * 4 + 255) / 256),
                256U,
                0U,
                stream>>>(ws.q_rank4_logits, params.f32.b_q_rank4, TC, 4);
            v72_dist_q_rank4_reprice_kernel<<<
                static_cast<unsigned int>((TC + 255) / 256),
                256U,
                0U,
                stream>>>(ws.q_rank4_logits, ws.logits_out, TC, in.q_payoff);
            out.action_logits = ws.logits_out;
            out.q_rank4_logits = ws.q_rank4_logits;
        } else {
            // Output dot -> raw_logits [TC] + b_scorer_out -> softcap
            detail::gemm_fwd_bf16_to_f32(
                ws,
                TC,
                1,
                W,
                ws.sc_mid_act,
                params.bf16.w_scorer_out,
                ws.logits_raw
            );
            const unsigned int blk_lr = static_cast<unsigned int>((TC + 255) / 256);
            v72_add_bias_f32_kernel<<<blk_lr, 256U, 0U, stream>>>(
                ws.logits_raw,
                params.f32.b_scorer_out,
                TC,
                1
            );
            const float cap = cfg.is_priv_qcritic ? 0.0F : cfg.logit_softcap;
            launch_v72_softcap_fwd({TC, cap}, ws.logits_raw, ws.logits_out, stream);
            out.action_logits = ws.logits_out;
            out.q_rank4_logits = nullptr;
        }
    } else {
        out.action_logits = nullptr;
        out.q_rank4_logits = nullptr;
    }

    // 7. PMA-4 + 2-Block SimBaV2 4-Seat Critic (+ HL-Gauss 21-bin head)
    if (!in.skip_value_head) {
        if (!(use_sm120 &&
              sm120::try_launch_v72_pma4_pool_fwd_sm120(
                  {B, S, W, cfg.pma_seeds},
                  {ws.encoded, params.bf16.pma_seeds, ws.pma_pooled, ws.pma_attn_w},
                  stream
              ))) {
            launch_v72_pma4_pool_fwd(
                {B, S, W, cfg.pma_seeds},
                {ws.encoded, params.bf16.pma_seeds, ws.pma_pooled, ws.pma_attn_w},
                stream
            );
        }
        detail::gemm_fwd_bf16(ws, B, W, 4 * W, ws.pma_pooled, params.bf16.w_critic_in, ws.d_cr_h0);
        const unsigned int blk_cr =
            static_cast<unsigned int>((static_cast<Sz>(B) * wu + 255U) / 256U);
        v72_add_bias_silu_bf16_kernel<<<blk_cr, 256U, 0U, stream>>>(
            ws.d_cr_h0,
            params.bf16.b_critic_in,
            nullptr,
            nullptr,
            ws.cr_h0,
            B,
            W
        );
        detail::gemm_fwd_bf16(ws, B, W, W, ws.cr_h0, params.bf16.w_sb1, ws.cr_sb1_res);
        hydra3::kernels::v8::launch_v8_simbav2_block_fwd(
            {B, W, cfg.rms_eps, 0.1F},
            {ws.cr_h0, ws.cr_sb1_res, params.f32.alpha_sb1, ws.cr_h1, ws.cr_sb1_rstd},
            stream
        );
        detail::gemm_fwd_bf16(ws, B, W, W, ws.cr_h1, params.bf16.w_sb2, ws.cr_sb2_res);
        hydra3::kernels::v8::launch_v8_simbav2_block_fwd(
            {B, W, cfg.rms_eps, 0.1F},
            {ws.cr_h1, ws.cr_sb2_res, params.f32.alpha_sb2, ws.cr_h2, ws.cr_sb2_rstd},
            stream
        );
        detail::gemm_fwd_bf16_to_f32(ws, B, 16, W, ws.cr_h2, params.bf16.w_rank4, ws.rank4_logits);
        v72_add_bias_f32_kernel<<<
            static_cast<unsigned int>((B * 16 + 255) / 256),
            256U,
            0U,
            stream>>>(ws.rank4_logits, params.f32.b_rank4, B, 16);
        detail::gemm_fwd_bf16_to_f32(
            ws,
            B,
            cfg.hl_gauss_bins,
            W,
            ws.cr_h2,
            params.bf16.w_hlgauss,
            ws.hlgauss_logits
        );
        v72_add_bias_f32_kernel<<<
            static_cast<unsigned int>((B * cfg.hl_gauss_bins + 255) / 256),
            256U,
            0U,
            stream>>>(ws.hlgauss_logits, params.f32.b_hlgauss, B, cfg.hl_gauss_bins);
        out.rank4_logits = ws.rank4_logits;
        out.hlgauss_logits = ws.hlgauss_logits;
    } else {
        out.rank4_logits = nullptr;
        out.hlgauss_logits = nullptr;
    }

    // 8. Belief Heads (Actor only: B1_CD1 + B2a wait + B2b danger)
    if (run_belief) {
        // Reuse d_seats_bf16 [B, 4, W] for zones (opp1,opp2,opp3,glob) & d_glob_bf16.. for red5 [B,3,W]
        // (Actually d_tiles_bf16 has B*34*W >= B*7*W, so place zones at d_tiles_bf16 and red5 at +B*4*W!)
        Bf16* b1_zones_tok = ws.d_tiles_bf16;
        Bf16* b1_red5_tok = ws.d_tiles_bf16 + static_cast<Sz>(B) * 4U * static_cast<Sz>(W);
        const unsigned int blk_g =
            static_cast<unsigned int>((static_cast<Sz>(B) * 7U * static_cast<Sz>(W) + 255U) / 256U);
        v72_b1_gather_tokens_kernel<<<blk_g, 256U, 0U, stream>>>(
            ws.encoded,
            b1_zones_tok,
            b1_red5_tok,
            B,
            W
        );
        detail::gemm_fwd_bf16_to_f32(
            ws,
            B * 4,
            kV72BeliefRank,
            W,
            b1_zones_tok,
            params.bf16.w_b1_seat,
            ws.b1_seat_p
        );
        // Temporary [B*34, 128] and [B*3, 128] in d_tile_prim_f32 (plenty of space: B*34*W >= B*37*128)
        float* b1_t34 = ws.d_tile_prim_f32;
        float* b1_t3 = ws.d_tile_prim_f32 + static_cast<Sz>(B) * 34U * kV72BeliefRank;
        detail::gemm_fwd_bf16_to_f32(
            ws,
            B * 34,
            kV72BeliefRank,
            W,
            ws.tiles,
            params.bf16.w_b1_tile,
            b1_t34
        );
        // Red5: project each of 3 red-5 tiles [B, W] with its dedicated [128, W] slice of w_b1_red5
        for (int r = 0; r < 3; ++r) {
            // Copy [B, W] stride=3W? Simpler: project b1_red5_tok [B*3, W] with shared slice? No,
            // extract contiguous [B, W] or strided: notice b1_red5_tok has stride 3*W!
            // Project using w_b1_red5[r*128 .. (r+1)*128] on each r via batched/strided gemm:
            const float alpha = 1.0F;
            const float beta = 0.0F;
            detail::ck_blas(
                cublasGemmStridedBatchedEx(
                    ws.cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    kV72BeliefRank,
                    1,
                    W,
                    &alpha,
                    params.bf16.w_b1_red5 + static_cast<Sz>(r) * kV72BeliefRank * wu,
                    CUDA_R_16BF,
                    W,
                    0,
                    b1_red5_tok + static_cast<Sz>(r) * wu,
                    CUDA_R_16BF,
                    W,
                    3LL * W,
                    &beta,
                    b1_t3 + static_cast<Sz>(r) * kV72BeliefRank,
                    CUDA_R_32F,
                    kV72BeliefRank,
                    3LL * kV72BeliefRank,
                    B,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ),
                "v72 b1 red5 fwd"
            );
        }
        const unsigned int blk_p =
            static_cast<unsigned int>((static_cast<Sz>(B) * 37U * kV72BeliefRank + 255U) / 256U);
        v72_b1_pack_tiles37_kernel<<<blk_p, 256U, 0U, stream>>>(b1_t34, b1_t3, ws.b1_tile_p, B);
        v72_b1_bilinear_fwd_kernel<<<static_cast<unsigned int>(B), 128U, 0U, stream>>>(
            ws.b1_seat_p,
            ws.b1_tile_p,
            params.f32.b1_bias,
            ws.b1_logits,
            B
        );
        if (in.cd1_row_sums_4 != nullptr && in.cd1_col_sums_37 != nullptr) {
            hydra3::kernels::v8::launch_v8_cd1_bregman_dykstra_4x37_fwd(
                {B, 20, 1.0e-5F, 1.0e-12F},
                {ws.b1_logits, in.cd1_row_sums_4, in.cd1_col_sums_37, nullptr, ws.b1_probs},
                stream
            );
            out.b1_probs = ws.b1_probs;
        } else {
            out.b1_probs = nullptr;
        }
        out.b1_logits = ws.b1_logits;

        // B2a wait & B2b danger: tiles [B*34, W] @ w_b2[3, W]^T -> transpose [B, 3, 34]
        float* tmp_b2 = ws.d_tile_prim_f32;
        detail::gemm_fwd_bf16_to_f32(ws, B * 34, 3, W, ws.tiles, params.bf16.w_b2_wait, tmp_b2);
        const unsigned int blk_b2 = static_cast<unsigned int>((B * 102 + 255) / 256);
        v72_b2_transpose_bias_kernel<<<blk_b2, 256U, 0U, stream>>>(
            tmp_b2,
            params.f32.b_b2_wait,
            ws.b2_wait_logits,
            B
        );
        detail::gemm_fwd_bf16_to_f32(ws, B * 34, 3, W, ws.tiles, params.bf16.w_b2_danger, tmp_b2);
        v72_b2_transpose_bias_kernel<<<blk_b2, 256U, 0U, stream>>>(
            tmp_b2,
            params.f32.b_b2_danger,
            ws.b2_danger_logits,
            B
        );
        out.b2_wait_logits = ws.b2_wait_logits;
        out.b2_danger_logits = ws.b2_danger_logits;
    } else {
        out.b1_probs = out.b1_logits = out.b2_wait_logits = out.b2_danger_logits = nullptr;
    }
}

}  // namespace hydra3::v72
