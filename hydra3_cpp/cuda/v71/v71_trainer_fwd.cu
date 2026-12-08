#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/g4_profile.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71 {

namespace detail {

struct V71LinearFwdArgs {
    CublasLtContext* cublas = nullptr;
    PrecisionMode precision = PrecisionMode::Fp32;
    int m = 0;
    int n = 0;
    int k = 0;
    const float* x_f32 = nullptr;
    const float* w_f32 = nullptr;
    const __nv_bfloat16* w_bf16 = nullptr;
    const float* bias_f32 = nullptr;
    float* y_f32 = nullptr;
    __nv_bfloat16* bf16_x = nullptr;
    bool accumulate = false;
};

void v71_add_roles_f32(
    float* stem,
    const float* roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t s
);
void v71_add_inplace_f32(float* dst, const float* src, std::size_t numel, cudaStream_t s);
void v71_add_bias_f32(float* y, const float* bias, int rows, int cols, cudaStream_t s);
void v71_linear_fwd(const V71LinearFwdArgs& a, cudaStream_t s);

void v71_linear_fwd_precast_bf16(const V71LinearFwdArgs& a, cudaStream_t s) {
    if (a.m <= 0 || a.n <= 0 || a.k <= 0) {
        return;
    }
    const bool can_bf16 = (a.precision == PrecisionMode::Bf16Sr) && (a.w_bf16 != nullptr) &&
        (a.bf16_x != nullptr) && ((a.n % 8) == 0) && ((a.k % 8) == 0);
    if (can_bf16) {
        const GemmKey key{
            a.m,
            a.n,
            a.k,
            GemmDtype::BF16_OUT_FP32,
            false,
            true,
            GemmEpilogue::Default,
            a.accumulate
        };
        a.cublas->gemm(key, a.bf16_x, a.w_bf16, a.y_f32, nullptr, nullptr, s);
        if (a.bias_f32 != nullptr) {
            v71_add_bias_f32(a.y_f32, a.bias_f32, a.m, a.n, s);
        }
        return;
    }
    v71_linear_fwd(a, s);
}

void v71_gather_token_slice(
    const float* enc_h,
    float* out,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t s
);
void v71_gather_b3_pair(const float* enc_h, float* b3_in, int batch, int width, cudaStream_t s);

}  // namespace detail

void V71PolicyTrainer::forward(
    const V71PolicyParams& params,
    V71TrainWorkspace& ws,
    const V71ForwardInputs& in,
    cudaStream_t stream
) {
    if (in.batch <= 0) {
        return;
    }
    if (params.precision() != ws.precision) {
        throw std::invalid_argument("V71PolicyTrainer::forward precision mismatch");
    }
    if (in.batch > ws.max_batch || in.cand_cap > ws.max_cands || in.total_cands > in.cand_cap) {
        throw std::invalid_argument("V71PolicyTrainer::forward exceeds workspace capacity");
    }
    if (in.tokens_f32 == nullptr) {
        throw std::invalid_argument("V71PolicyTrainer::forward tokens_f32 is null");
    }

    const V71ModelConfig& cfg = params.config();
    const V71ParamIds& ids = params.ids();
    const PrecisionMode prec = params.precision();
    const hydra3::DeviceProfile& dev_prof = hydra3::query_device_profile();
    const bool g4_bf16 = (prec == PrecisionMode::Bf16Sr) && dev_prof.is_g4;
    const bool is_h100 = dev_prof.is_h100;
    const PrecisionMode head_prec = g4_bf16 ? PrecisionMode::Tf32 : PrecisionMode::Fp32;
    const int B = in.batch;
    const int BT = B * kTokenCount;
    const int W = cfg.width;
    const int H = cfg.heads;
    const int HD = cfg.head_dim();
    const int F = cfg.ff;
    const int Q_ar = cfg.attnres_queries();
    const bool g4_w3 = g4_bf16 && ((W % 8) == 0) && ((F % 8) == 0) && (ws.v_bank_bf16 != nullptr) &&
        !ws.blocks.empty() && (ws.blocks[0].ln_attn_bf16 != nullptr);
    const bool g4_w5 = g4_w3 && (HD == 64) && (ws.enc_pre_final_bf16 != nullptr) &&
        (ws.dx_tmp0_bf16 != nullptr) && (ws.blocks[0].x_attn_in_bf16 != nullptr) &&
        (ws.blocks[0].x_ff_in_bf16 != nullptr) && (ws.blocks[0].qgkv_bf16 != nullptr);
    const auto w_sz = static_cast<std::size_t>(W);
    const std::size_t bt_w = static_cast<std::size_t>(BT) * w_sz;
    const std::size_t bt_q = static_cast<std::size_t>(BT) * static_cast<std::size_t>(Q_ar);
    auto pw = [&](int id) noexcept {
        return params.f32_ptr(id);
    };

    auto lin_impl = [&](bool precast,
                        PrecisionMode mode,
                        int m,
                        int n,
                        int k,
                        const float* x,
                        __nv_bfloat16* x_bf16,
                        int w_id,
                        int b_id,
                        float* y) {
        const bool is_bf = (mode == PrecisionMode::Bf16Sr);
        const detail::V71LinearFwdArgs args{
            &cublas_,
            mode,
            m,
            n,
            k,
            x,
            pw(w_id),
            is_bf ? params.bf16_ptr(w_id) : nullptr,
            (b_id >= 0) ? pw(b_id) : nullptr,
            y,
            is_bf ? x_bf16 : nullptr,
            false
        };
        if (precast) {
            detail::v71_linear_fwd_precast_bf16(args, stream);
        } else {
            detail::v71_linear_fwd(args, stream);
        }
    };
    auto lin =
        [&](PrecisionMode mode, int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
            lin_impl(false, mode, m, n, k, x, ws.bf16_b, w_id, b_id, y);
        };
    auto lin_pre_bf = [&](int m,
                          int n,
                          int k,
                          const float* x,
                          __nv_bfloat16* x_bf,
                          int w_id,
                          int b_id,
                          float* y) {
        lin_impl(g4_bf16, prec, m, n, k, x, x_bf, w_id, b_id, y);
    };
    auto lin_pre_bf16_out =
        [&](int m, int n, int k, const __nv_bfloat16* x_bf, int w_id, __nv_bfloat16* y_bf) {
            cublas_.linear_bf16(
                m,
                n,
                k,
                x_bf,
                params.bf16_ptr(w_id),
                nullptr,
                y_bf,
                GemmEpilogue::Default,
                nullptr,
                stream
            );
        };
    auto hd_lin = [&](int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
        lin(head_prec, m, n, k, x, w_id, b_id, y);
    };
    auto f32_lin = [&](int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
        lin(PrecisionMode::Fp32, m, n, k, x, w_id, b_id, y);
    };
    auto rms_impl = [&](bool fuse_bf16,
                        int rows,
                        const float* x,
                        int g_id,
                        float* y,
                        float* rstd,
                        __nv_bfloat16* y_bf = nullptr) {
        const float* g = (g_id >= 0) ? pw(g_id) : nullptr;
        if (fuse_bf16 && g4_bf16) {
            kernels::launch_v71_rmsnorm_fwd_bf16_g4(
                {rows, W, cfg.rms_eps, false},
                {x, g, y, (y_bf != nullptr) ? y_bf : ws.bf16_b, rstd},
                stream
            );
        } else {
            kernels::launch_v71_rmsnorm_fwd({rows, W, cfg.rms_eps, false}, {x, g, y, rstd}, stream);
        }
    };
    auto rms = [&](int rows, const float* x, int g_id, float* y, float* rstd) {
        rms_impl(false, rows, x, g_id, y, rstd);
    };
    auto gelu_fused = [&](int rows,
                          int cols,
                          const float* x,
                          int b_id,
                          float* y,
                          __nv_bfloat16* y_bf16,
                          float* pre_out) {
        const float* b = (b_id >= 0) ? pw(b_id) : nullptr;
        if (g4_bf16) {
            kernels::launch_v71_gelu_erff_fwd_bf16_g4(
                {rows, cols, b != nullptr},
                {x, b, y, y_bf16, pre_out, nullptr, nullptr},
                stream
            );
        } else {
            kernels::launch_v71_gelu_erff_fwd(
                {rows, cols, b != nullptr},
                {x, b, y, pre_out, nullptr, nullptr},
                stream
            );
        }
    };
    const float* ar_q = pw(ids.attnres_q);
    auto attnres_rms = [&](int s_idx,
                           int g_id,
                           float* x_in_f32,
                           __nv_bfloat16* x_in_bf16,
                           float* ln_f32,
                           __nv_bfloat16* ln_bf16,
                           float* ln_rstd,
                           bool is_final) {
        const auto su = static_cast<std::size_t>(s_idx);
        const kernels::SublayerAttnResConfig ac{BT, W, s_idx + 1, Q_ar, cfg.rms_eps};
        float *ab = ws.alpha_bank + su * bt_q, *rb = ws.rstd_bank + su * bt_q;
        if (g4_w3) {
            const bool bf_x = g4_w5 && (x_in_bf16 != nullptr);
            const kernels::AttnResRmsNormBf16G4FwdViews v{
                ws.v_bank_bf16,
                ar_q + su * w_sz,
                pw(g_id),
                bf_x ? nullptr : x_in_f32,
                is_final ? ln_f32 : nullptr,
                is_final ? nullptr : ln_bf16,
                ln_rstd,
                ab,
                rb,
                bf_x ? x_in_bf16 : nullptr
            };
            kernels::launch_v71_attnres_rmsnorm_fwd_bf16_g4(ac, v, stream);
        } else {
            kernels::launch_v71_sublayer_attnres_fwd(
                ac,
                {ws.v_bank, ar_q + su * w_sz, x_in_f32, ab, rb},
                stream
            );
            rms_impl(!is_final, BT, x_in_f32, g_id, ln_f32, ln_rstd);
        }
    };
    auto post_norm =
        [&](const float* x, const __nv_bfloat16* x_bf, int g_id, int bank_idx, float* rstd) {
            const std::size_t off = static_cast<std::size_t>(bank_idx) * bt_w;
            if (g4_w3) {
                kernels::launch_v71_rmsnorm_fwd_bf16_g4(
                    {BT, W, cfg.rms_eps, false},
                    {x, pw(g_id), nullptr, ws.v_bank_bf16 + off, rstd, x_bf},
                    stream
                );
            } else {
                rms(BT, x, g_id, ws.v_bank + off, rstd);
            }
        };

    // 1. Stem: identical sequence to V71PolicyRunner::forward.
    lin(prec, BT, W, cfg.token_width, in.tokens_f32, ids.feat_w, ids.feat_b, ws.stem_pre_norm);
    detail::v71_add_roles_f32(ws.stem_pre_norm, pw(ids.roles), B, kTokenCount, W, stream);
    post_norm(ws.stem_pre_norm, nullptr, ids.stem_norm, 0, ws.stem_rstd);

    // 2. Depth blocks: Full 16-sublayer AttnRes + Peri-LN + Post-Norm G1 + QK-RMSNorm + erff FFN.
    const kernels::AttnG1Config acfg{B, kTokenCount, H, HD, false};
    const kernels::QkRmsNormConfig qk_cfg{BT, H, HD, 4 * W, cfg.rms_eps};
    for (int l = 0; l < cfg.depth; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& b_ids = ids.blocks[lu];
        const auto& ba = ws.blocks[lu];
        const int s_attn = 2 * l, s_ff = 2 * l + 1;
        const bool g4_w4 = g4_w3 && (HD == 64) && (ba.qgkv_bf16 != nullptr);

        // Attention sublayer
        attnres_rms(
            s_attn,
            b_ids.norm_attn,
            ba.x_attn_in,
            ba.x_attn_in_bf16,
            ba.ln_attn,
            ba.ln_attn_bf16,
            ba.ln_attn_rstd,
            false
        );
        if (g4_w4) {
            lin_pre_bf16_out(BT, 4 * W, W, ba.ln_attn_bf16, b_ids.qgkv_w, ba.qgkv_bf16);
            const kernels::AttnG1FusedQkConfig
                fq_cfg{B, kTokenCount, H, HD, 0.125F, cfg.rms_eps, false};
            const kernels::AttnG1FusedQkFwdViews fq_v{
                ba.qgkv_bf16,
                pw(b_ids.q_norm),
                pw(b_ids.k_norm),
                ba.attn_gated_bf16,
                ba.attn_raw_bf16,
                ba.attn_lse,
                ba.q_rstd,
                ba.k_rstd,
                nullptr
            };
            if (!is_h100 ||
                !kernels::try_launch_v71_attn_g1_fused_qk_fwd_h100(fq_cfg, fq_v, stream)) {
                const kernels::QkRmsNormBf16G4FwdViews qv{
                    ba.qgkv_bf16,
                    pw(b_ids.q_norm),
                    pw(b_ids.k_norm),
                    ba.q_norm_bf16,
                    ba.k_norm_bf16,
                    ba.q_rstd,
                    ba.k_rstd
                };
                kernels::launch_v71_qk_rmsnorm_fwd_bf16_g4(qk_cfg, qv, stream);
                const kernels::AttnG1TcG4FwdViews av{
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    ba.attn_gated_bf16,
                    ba.attn_lse,
                    nullptr,
                    nullptr,
                    ba.q_norm_bf16,
                    ba.k_norm_bf16,
                    ba.qgkv_bf16,
                    ba.attn_raw_bf16
                };
                kernels::launch_v71_attn_g1_fwd_tc_g4(acfg, av, stream);
            }
            lin_pre_bf16_out(BT, W, W, ba.attn_gated_bf16, b_ids.attn_out_w, ba.attn_out_pre_bf16);
            post_norm(
                nullptr,
                ba.attn_out_pre_bf16,
                b_ids.post_attn_norm,
                s_attn + 1,
                ba.attn_post_rstd
            );
        } else {
            auto* ln_bf = g4_w3 ? ba.ln_attn_bf16 : ws.bf16_b;
            lin_pre_bf(BT, 4 * W, W, ba.ln_attn, ln_bf, b_ids.qgkv_w, -1, ba.qgkv);
            const kernels::QkRmsNormFwdViews qv{
                ba.qgkv,
                pw(b_ids.q_norm),
                pw(b_ids.k_norm),
                ba.q_norm,
                ba.k_norm,
                ba.q_rstd,
                ba.k_rstd
            };
            kernels::launch_v71_qk_rmsnorm_fwd(qk_cfg, qv, stream);
            if (g4_bf16) {
                const bool precast_attn = (HD == 64), zero_f32 = g4_w3 && precast_attn;
                __nv_bfloat16* ag_bf =
                    zero_f32 ? ba.attn_gated_bf16 : (precast_attn ? ws.bf16_b : nullptr);
                const kernels::AttnG1TcG4FwdViews av{
                    ba.q_norm,
                    ba.k_norm,
                    ba.qgkv,
                    zero_f32 ? nullptr : ba.attn_gated,
                    ag_bf,
                    ba.attn_lse,
                    ba.attn_raw,
                    nullptr
                };
                kernels::launch_v71_attn_g1_fwd_tc_g4(acfg, av, stream);
                lin_impl(
                    precast_attn,
                    prec,
                    BT,
                    W,
                    W,
                    ba.attn_gated,
                    zero_f32 ? ba.attn_gated_bf16 : ws.bf16_b,
                    b_ids.attn_out_w,
                    -1,
                    ba.attn_out_pre
                );
            } else {
                const kernels::AttnG1FwdViews av{
                    ba.q_norm,
                    ba.k_norm,
                    ba.qgkv,
                    ba.attn_gated,
                    ba.attn_lse,
                    ba.attn_raw,
                    nullptr
                };
                kernels::launch_v71_attn_g1_fwd(acfg, av, stream);
                lin(prec, BT, W, W, ba.attn_gated, b_ids.attn_out_w, -1, ba.attn_out_pre);
            }
            post_norm(
                ba.attn_out_pre,
                nullptr,
                b_ids.post_attn_norm,
                s_attn + 1,
                ba.attn_post_rstd
            );
        }

        // FFN sublayer
        attnres_rms(
            s_ff,
            b_ids.norm_ff,
            ba.x_ff_in,
            ba.x_ff_in_bf16,
            ba.ln_ff,
            ba.ln_ff_bf16,
            ba.ln_ff_rstd,
            false
        );
        if (g4_w4) {
            lin_pre_bf16_out(BT, F, W, ba.ln_ff_bf16, b_ids.ff0_w, ba.ff_pre_bf16);
            const kernels::GeluBf16G4Views gv{
                nullptr,
                pw(b_ids.ff0_b),
                nullptr,
                ba.ff_act_bf16,
                nullptr,
                nullptr,
                nullptr,
                ba.ff_pre_bf16,
                nullptr,
                nullptr
            };
            kernels::launch_v71_gelu_erff_fwd_bf16_g4({BT, F, true}, gv, stream);
            lin_pre_bf16_out(BT, W, F, ba.ff_act_bf16, b_ids.ff2_w, ba.ff_out_pre_bf16);
            post_norm(nullptr, ba.ff_out_pre_bf16, b_ids.post_ff_norm, s_ff + 1, ba.ff_post_rstd);
        } else {
            auto* lnf_bf = g4_w3 ? ba.ln_ff_bf16 : ws.bf16_b;
            auto* act_bf = g4_w3 ? ba.ff_act_bf16 : ws.bf16_b;
            lin_pre_bf(BT, F, W, ba.ln_ff, lnf_bf, b_ids.ff0_w, -1, ba.ff_pre);
            gelu_fused(
                BT,
                F,
                ba.ff_pre,
                b_ids.ff0_b,
                g4_w3 ? nullptr : ba.ff_act,
                act_bf,
                ba.ff_pre
            );
            lin_pre_bf(BT, W, F, ba.ff_act, act_bf, b_ids.ff2_w, -1, ba.ff_out_pre);
            post_norm(ba.ff_out_pre, nullptr, b_ids.post_ff_norm, s_ff + 1, ba.ff_post_rstd);
        }
    }

    // 3. Final encoder AttnRes + final RMSNorm.
    attnres_rms(
        cfg.sublayer_count(),
        ids.final_norm,
        ws.enc_pre_final,
        ws.enc_pre_final_bf16,
        ws.enc_final,
        nullptr,
        ws.enc_final_rstd,
        true
    );

    // 4. Cleaned v7.1 Edit Scorer + Gemma-2 Logit Soft-Cap.
    const int eff_cap = std::max(in.cand_cap, in.total_cands);
    const bool sc = g4_bf16 && (ws.edit_in_bf16 != nullptr) && (ws.desc_in_bf16 != nullptr) &&
        (ws.edit_act_bf16 != nullptr) && (ws.score_n0_bf16 != nullptr) && ((W % 8) == 0);
    if (!cfg.is_priv_critic && in.desc_i8 != nullptr && eff_cap > 0) {
        constexpr std::nullptr_t kN = nullptr;
        auto* eb = sc ? ws.edit_in_bf16 : kN;
        auto* db = sc ? ws.desc_in_bf16 : kN;
        auto* eab = sc ? ws.edit_act_bf16 : ws.bf16_b;
        auto* snb = sc ? ws.score_n0_bf16 : ws.bf16_b;
        const float *ke = pw(ids.kind_emb), *nt = pw(ids.null_tile);
        float *eio = sc ? kN : ws.edit_in, *dio = sc ? kN : ws.desc_in;
        const kernels::ScorerEditV71Config
            ecfg{B, in.total_cands, eff_cap, W, cfg.token_width, cfg.logit_softcap, cfg.rms_eps};
        kernels::ScorerEditV71FwdViews ev{
            in.tokens_f32,
            ws.enc_final,
            in.desc_i8,
            in.offsets,
            in.legal_count,
            ke,
            nt,
            eio,
            dio
        };
        ev.edit_in_bf16_out = eb;
        ev.desc_in_bf16_out = db;
        kernels::launch_v71_scorer_edit_gather_fwd(ecfg, ev, stream);
        auto sc_lin = [&](int k, const float* x, __nv_bfloat16* xb, int wid, int bid, float* y) {
            lin_impl(sc, prec, eff_cap, W, k, x, xb, wid, bid, y);
        };
        sc_lin(6 * W, eio, sc ? eb : ws.bf16_b, ids.edit0_w, -1, ws.edit_pre);
        gelu_fused(eff_cap, W, ws.edit_pre, ids.edit0_b, sc ? kN : ws.edit_act, eab, ws.edit_pre);
        lin_pre_bf(eff_cap, W, W, sc ? kN : ws.edit_act, eab, ids.edit2_w, -1, ws.d_cand_w0);
        sc_lin(4 * W, dio, sc ? db : ws.bf16_b, ids.desc_w, ids.desc_b, ws.desc_out);
        const std::size_t cw = static_cast<std::size_t>(eff_cap) * w_sz;
        detail::v71_add_inplace_f32(ws.desc_out, ws.d_cand_w0, cw, stream);
        rms_impl(true, eff_cap, ws.desc_out, -1, sc ? kN : ws.score_n0, ws.score_n0_rstd, snb);
        lin_pre_bf(eff_cap, W, W, sc ? kN : ws.score_n0, snb, ids.score1_w, -1, ws.score_h1_pre);
        kernels::launch_v71_gelu_erff_fwd(
            {eff_cap, W, true},
            {ws.score_h1_pre, pw(ids.score1_b), ws.score_h1, ws.score_h1_pre, kN, kN},
            stream
        );
        kernels::launch_v71_scorer_dot_softcap_fwd(
            {in.total_cands, eff_cap, W, cfg.logit_softcap, cfg.rms_eps},
            {ws.score_h1, pw(ids.score3_w), ws.score_h1_rstd, ws.z_raw, ws.logits},
            stream
        );
    }

    // 5. PMA-4 + SimBaV2 + 4c/21-bin HL-Gauss Critic (+ optional C1 privileged residual).
    hd_lin(BT, W, W, ws.enc_final, ids.pma_k_w, -1, ws.pma_k);
    hd_lin(BT, W, W, ws.enc_final, ids.pma_v_w, -1, ws.pma_v);
    kernels::launch_v71_pma4_fwd(
        {B, kTokenCount, cfg.pma_seeds, H, HD},
        {pw(ids.pma_q), ws.pma_k, ws.pma_v, ws.pma_pool, ws.pma_probs},
        stream
    );
    hd_lin(B, W, cfg.pma_seeds * W, ws.pma_pool, ids.pma_out_w, ids.pma_out_b, ws.critic_h0);
    if (cfg.is_priv_critic && in.priv_feats_f32 != nullptr) {
        hd_lin(B, W, cfg.priv_feat_dim, in.priv_feats_f32, ids.priv_proj_w, -1, ws.d_critic_w0);
        detail::v71_add_inplace_f32(
            ws.critic_h0,
            ws.d_critic_w0,
            static_cast<std::size_t>(B) * w_sz,
            stream
        );
    }
    hd_lin(B, W, W, ws.critic_h0, ids.simba_w1, -1, ws.critic_h1_pre);
    kernels::launch_v71_gelu_erff_fwd(
        {B, W, false},
        {ws.critic_h1_pre, nullptr, ws.critic_h1, nullptr, nullptr, nullptr},
        stream
    );
    hd_lin(B, W, W, ws.critic_h1, ids.simba_w2, -1, ws.critic_res);
    const kernels::SimBaV2V71FwdViews
        sbv{ws.critic_h0, ws.critic_res, pw(ids.simba_alpha), ws.critic_out, ws.critic_inv_norm};
    kernels::launch_v71_simbav2_fwd({B, W, cfg.rms_eps}, sbv, stream);
    f32_lin(B, cfg.critic_classes, W, ws.critic_out, ids.critic_4c_w, ids.critic_4c_b, ws.value_4c);
    if (cfg.is_priv_critic) {
        f32_lin(B, cfg.critic_classes, W, ws.critic_out, ids.priv_delta_w, -1, ws.d_critic_w0);
        const auto v4_n =
            static_cast<std::size_t>(B) * static_cast<std::size_t>(cfg.critic_classes);
        detail::v71_add_inplace_f32(ws.value_4c, ws.d_critic_w0, v4_n, stream);
    }
    if (in.run_value_hl) {
        f32_lin(
            B,
            cfg.hl_gauss_bins,
            W,
            ws.critic_out,
            ids.critic_hl_w,
            ids.critic_hl_b,
            ws.value_hl
        );
    }

    // 6. Separate-Bilinear Belief Heads (B1, B2a, B2b, B3).
    if (!cfg.is_priv_critic && cfg.enable_belief_heads) {
        const int hb = cfg.hl_gauss_bins, bo = cfg.b3_outcome_classes;
        if (in.run_belief_b12) {
            const int R = cfg.belief_rank;
            auto gather_sl = [&](int start, int cnt) {
                detail::v71_gather_token_slice(ws.enc_final, ws.dx_tmp0, B, start, cnt, W, stream);
            };
            gather_sl(0, kTileFaces);
            hd_lin(B * kTileFaces, R, W, ws.dx_tmp0, ids.b1_tile_w, -1, ws.b1_tile);
            hd_lin(B * kTileFaces, R, W, ws.dx_tmp0, ids.b2b_tile_w, -1, ws.b2b_tile);
            gather_sl(kSelfSeatToken, kSeatTokens);
            hd_lin(B * kSeatTokens, R, W, ws.dx_tmp0, ids.b1_seat_w, -1, ws.b1_seat);
            gather_sl(kSelfSeatToken + 1, 3);
            f32_lin(B * 3, 1, W, ws.dx_tmp0, ids.b2a_w, ids.b2a_b, ws.b2a_logits);
            hd_lin(B * 3, R, W, ws.dx_tmp0, ids.b2b_seat_w, -1, ws.b2b_seat);

            const kernels::BeliefV71Config bcfg{B, R, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, hb, bo};
            const float *b1b = pw(ids.b1_bias), *b2b = pw(ids.b2b_bias);
            const kernels::BeliefV71FwdViews bv{
                ws.b1_tile,
                ws.b1_seat,
                b1b,
                ws.b2b_tile,
                ws.b2b_seat,
                b2b,
                ws.b1_logits,
                ws.b2b_logits
            };
            kernels::launch_v71_belief_bilinear_fwd(bcfg, bv, stream);
        }

        if (in.run_belief_b3) {
            detail::v71_gather_b3_pair(ws.enc_final, ws.b3_in, B, W, stream);
            hd_lin(B, 256, 2 * W, ws.b3_in, ids.b3_in_w, -1, ws.b3_pre);
            kernels::launch_v71_gelu_erff_fwd(
                {B, 256, true},
                {ws.b3_pre, pw(ids.b3_in_b), ws.b3_act, ws.b3_pre, nullptr, nullptr},
                stream
            );
            f32_lin(B, hb, 256, ws.b3_act, ids.b3_hl_w, ids.b3_hl_b, ws.b3_hl_logits);
            f32_lin(B, bo, 256, ws.b3_act, ids.b3_cls_w, ids.b3_cls_b, ws.b3_cls_logits);
        }
    }
}

}  // namespace hydra3::v71
