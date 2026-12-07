#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71 {

namespace detail {

struct V71BwdLinearArgs {
    CublasLtContext* cublas = nullptr;
    PrecisionMode mode = PrecisionMode::Fp32;
    int m = 0;
    int n = 0;
    int k = 0;
    const float* dy = nullptr;
    const float* x_or_w_f32 = nullptr;
    const __nv_bfloat16* w_bf16 = nullptr;
    const __nv_bfloat16* x_bf16 = nullptr;
    float* out_f32 = nullptr;
    __nv_bfloat16* bf16_a = nullptr;
    __nv_bfloat16* bf16_b = nullptr;
    bool accumulate = false;
    bool dy_already_bf16 = false;
};

struct V71EncBwdW3Ctx {
    CublasLtContext* cublas = nullptr;
    CublasLtContext* aux_cublas = nullptr;
    const V71PolicyParams* params = nullptr;
    V71TrainWorkspace* ws = nullptr;
    V71OptimState* opt = nullptr;
    cudaStream_t stream = nullptr;
    cudaStream_t aux_stream = nullptr;
    const cudaEvent_t* ev_dy_ready = nullptr;
    const cudaEvent_t* ev_dw_free = nullptr;
};

void v71_backward_encoder_w3_g4(const V71EncBwdW3Ctx& ctx, const V71ForwardInputs& in);

void v71_linear_bwd_dx(const V71BwdLinearArgs& a, cudaStream_t s);
void v71_linear_bwd_dw(const V71BwdLinearArgs& a, cudaStream_t s);
void v71_bias_bwd_accum(const float* dy, float* dbias, int rows, int cols, cudaStream_t s);
void v71_roles_bwd_accum(const float* d, float* r, int b, int t, int w, cudaStream_t s);
void v71_gather_token_slice(const float* e, float* o, int b, int st, int c, int w, cudaStream_t s);
void v71_scatter_add_token_slice(
    const float* d,
    float* e,
    int b,
    int st,
    int c,
    int w,
    cudaStream_t s
);
void v71_scatter_add_b3_pair(const float* d, float* e, int b, int w, cudaStream_t s);

}  // namespace detail

namespace {

struct BwdCtx {
    CublasLtContext& cublas;
    const V71PolicyParams& p;
    V71TrainWorkspace& ws;
    V71OptimState& opt;
    cudaStream_t s;
    bool g4_bf16 = false;
    PrecisionMode head_prec = PrecisionMode::Fp32;

    [[nodiscard]] const float* w(int id) const noexcept {
        return p.f32_ptr(id);
    }

    [[nodiscard]] float* g(int id) const noexcept {
        return opt.grad_ptr(p, id);
    }

    void dx(
        PrecisionMode m,
        int rows,
        int n,
        int k,
        const float* dy,
        int id,
        float* out,
        bool acc,
        bool dy_already_bf16 = false
    ) const {
        detail::V71BwdLinearArgs a{&cublas, m, rows, n, k, dy, w(id)};
        if (m == PrecisionMode::Bf16Sr) {
            a.w_bf16 = p.bf16_ptr(id);
            a.bf16_a = ws.bf16_a;
        }
        a.out_f32 = out;
        a.accumulate = acc;
        a.dy_already_bf16 = dy_already_bf16;
        detail::v71_linear_bwd_dx(a, s);
    }

    void dw(
        PrecisionMode m,
        int rows,
        int n,
        int k,
        const float* dy,
        const float* x,
        int id,
        bool dy_already_bf16 = false
    ) const {
        detail::V71BwdLinearArgs a{&cublas, m, rows, n, k, dy, x};
        if (m == PrecisionMode::Bf16Sr) {
            a.bf16_a = ws.bf16_a;
            a.bf16_b = ws.bf16_b;
        }
        a.out_f32 = g(id);
        a.accumulate = true;
        a.dy_already_bf16 = dy_already_bf16;
        detail::v71_linear_bwd_dw(a, s);
    }

    void hdx(int rows, int n, int k, const float* dy, int id, float* out, bool acc = false) const {
        dx(head_prec, rows, n, k, dy, id, out, acc);
    }

    void hdw(int rows, int n, int k, const float* dy, const float* x, int id) const {
        dw(head_prec, rows, n, k, dy, x, id);
    }

    void fdx(int rows, int n, int k, const float* dy, int id, float* out, bool acc = false) const {
        dx(PrecisionMode::Fp32, rows, n, k, dy, id, out, acc);
    }

    void fdw(int rows, int n, int k, const float* dy, const float* x, int id) const {
        dw(PrecisionMode::Fp32, rows, n, k, dy, x, id);
    }

    void bias(const float* dy, int b_id, int rows, int cols) const {
        detail::v71_bias_bwd_accum(dy, g(b_id), rows, cols, s);
    }

    void rms(
        int r,
        const float* x,
        int gid,
        const float* rs,
        const float* dy,
        float* o,
        float* dxx = nullptr
    ) const {
        const float* gw = (gid >= 0) ? w(gid) : nullptr;
        float* dg = (gid >= 0) ? g(gid) : nullptr;
        const kernels::RmsNormConfig rc{r, p.config().width, p.config().rms_eps, false};
        if (dxx == nullptr && g4_bf16) {
            kernels::launch_v71_rmsnorm_bwd_bf16_g4(
                rc,
                {x, gw, rs, dy, o, ws.bf16_a, dg, nullptr},
                s
            );
        } else {
            kernels::launch_v71_rmsnorm_bwd(rc, {x, gw, rs, dy, o, dg, dxx}, s);
        }
    }

    void gelu(
        int r,
        int c,
        const float* x,
        const float* dy,
        float* o,
        int b,
        bool f = false
    ) const {
        float* db = (b >= 0) ? g(b) : nullptr;
        if (f && g4_bf16) {
            kernels::launch_v71_gelu_erff_bwd_bf16_g4(
                {r, c, false},
                {x, nullptr, o, ws.bf16_a, nullptr, dy, db},
                s
            );
        } else {
            kernels::launch_v71_gelu_erff_bwd({r, c, false}, {x, nullptr, o, nullptr, dy, db}, s);
        }
    }

    void lin_bwd(
        int r,
        int n,
        int k,
        const float* dy,
        const float* x,
        int id,
        float* o,
        bool f
    ) const {
        const PrecisionMode m = p.precision();
        dw(m, r, n, k, dy, x, id, f);
        dx(m, r, n, k, dy, id, o, false, true);
    }

    void slice_bwd(int batch, int start_tok, int count, int n, const float* dy, int w_id) const {
        const int W = p.config().width;
        const PrecisionMode m = (n > 1) ? head_prec : PrecisionMode::Fp32;
        detail::v71_gather_token_slice(ws.enc_final, ws.dx_tmp0, batch, start_tok, count, W, s);
        dw(m, batch * count, n, W, dy, ws.dx_tmp0, w_id);
        dx(m, batch * count, n, W, dy, w_id, ws.dx_tmp1, false);
        detail::v71_scatter_add_token_slice(ws.dx_tmp1, ws.d_enc_h, batch, start_tok, count, W, s);
    }
};

template <typename ViewsT>
ViewsT make_attn_bwd_views(const V71BlockActs& ba, const V71TrainWorkspace& ws) noexcept {
    return {
        ba.q_norm,
        ba.k_norm,
        ba.qgkv,
        ba.attn_raw,
        ba.attn_lse,
        ws.dx_tmp1,
        ws.dq_norm,
        ws.dk_norm,
        ws.dqgkv
    };
}

void backward_scorer(const BwdCtx& c, const V71ForwardInputs& in, const float* d_logits) {
    const V71ModelConfig& cfg = c.p.config();
    const V71ParamIds& ids = c.p.ids();
    const int cap = std::max(in.cand_cap, in.total_cands);
    const int W = cfg.width;

    kernels::launch_v71_scorer_dot_softcap_bwd(
        {in.total_cands, cap, W, cfg.logit_softcap, cfg.rms_eps},
        {c.ws.score_h1,
         c.w(ids.score3_w),
         c.ws.score_h1_rstd,
         c.ws.z_raw,
         d_logits,
         c.ws.d_cand_w0,
         c.g(ids.score3_w)},
        c.s
    );
    const auto& ws = c.ws;
    c.gelu(cap, W, ws.score_h1_pre, ws.d_cand_w0, ws.d_cand_w1, ids.score1_b, true);
    c.lin_bwd(cap, W, W, ws.d_cand_w1, ws.score_n0, ids.score1_w, ws.d_cand_w0, c.g4_bf16);
    c.rms(cap, ws.desc_out, -1, ws.score_n0_rstd, ws.d_cand_w0, ws.d_cand_w1);

    // Desc branch (d_desc_out == ws.d_cand_w1).
    c.bias(ws.d_cand_w1, ids.desc_b, cap, W);
    c.lin_bwd(cap, W, 4 * W, ws.d_cand_w1, ws.desc_in, ids.desc_w, ws.d_desc_in, c.g4_bf16);

    // Edit branch (d_edit_out == ws.d_cand_w1; bf16_a still holds d_cand_w1 from score_n0/desc_w!).
    c.lin_bwd(cap, W, W, ws.d_cand_w1, ws.edit_act, ids.edit2_w, ws.d_cand_w0, true);
    c.gelu(cap, W, ws.edit_pre, ws.d_cand_w0, ws.d_cand_w1, ids.edit0_b, true);
    c.lin_bwd(cap, W, 6 * W, ws.d_cand_w1, ws.edit_in, ids.edit0_w, ws.d_edit_in, c.g4_bf16);

    kernels::launch_v71_scorer_edit_gather_bwd(
        {in.batch, in.total_cands, cap, W, cfg.token_width, cfg.logit_softcap, cfg.rms_eps},
        {in.tokens_f32,
         c.ws.enc_final,
         in.desc_i8,
         in.offsets,
         in.legal_count,
         c.ws.d_edit_in,
         c.ws.d_desc_in,
         c.ws.d_enc_h,
         c.g(ids.kind_emb),
         c.g(ids.null_tile)},
        c.s
    );
}

void backward_critic(const BwdCtx& c, const V71ForwardInputs& in, const V71BackwardGrads& grads) {
    const V71ModelConfig& cfg = c.p.config();
    const V71ParamIds& ids = c.p.ids();
    const int B = in.batch;
    const int BT = B * kTokenCount;
    const int W = cfg.width;

    const auto& ws = c.ws;
    const int C4 = cfg.critic_classes;
    const int HB = cfg.hl_gauss_bins;
    bool has_dc = false;
    if (grads.d_value_4c != nullptr) {
        c.bias(grads.d_value_4c, ids.critic_4c_b, B, C4);
        c.fdw(B, C4, W, grads.d_value_4c, ws.critic_out, ids.critic_4c_w);
        c.fdx(B, C4, W, grads.d_value_4c, ids.critic_4c_w, ws.d_critic_w0, false);
        has_dc = true;
        if (cfg.is_priv_critic) {
            c.fdw(B, C4, W, grads.d_value_4c, ws.critic_out, ids.priv_delta_w);
            c.fdx(B, C4, W, grads.d_value_4c, ids.priv_delta_w, ws.d_critic_w0, true);
        }
    }
    if (grads.d_value_hl != nullptr) {
        c.bias(grads.d_value_hl, ids.critic_hl_b, B, HB);
        c.fdw(B, HB, W, grads.d_value_hl, ws.critic_out, ids.critic_hl_w);
        c.fdx(B, HB, W, grads.d_value_hl, ids.critic_hl_w, ws.d_critic_w0, has_dc);
    }

    kernels::launch_v71_simbav2_bwd(
        {B, W, cfg.rms_eps},
        {ws.critic_h0,
         ws.critic_res,
         c.w(ids.simba_alpha),
         ws.critic_inv_norm,
         ws.d_critic_w0,
         ws.d_critic_w1,
         ws.dx_tmp0,
         c.g(ids.simba_alpha)},
        c.s
    );
    c.hdw(B, W, W, ws.dx_tmp0, ws.critic_h1, ids.simba_w2);
    c.hdx(B, W, W, ws.dx_tmp0, ids.simba_w2, ws.d_critic_w0, false);
    c.gelu(B, W, ws.critic_h1_pre, ws.d_critic_w0, ws.dx_tmp0, -1);
    c.hdw(B, W, W, ws.dx_tmp0, ws.critic_h0, ids.simba_w1);
    c.hdx(B, W, W, ws.dx_tmp0, ids.simba_w1, ws.d_critic_w1, true);

    if (cfg.is_priv_critic && in.priv_feats_f32 != nullptr) {
        c.hdw(B, W, cfg.priv_feat_dim, ws.d_critic_w1, in.priv_feats_f32, ids.priv_proj_w);
    }
    c.bias(ws.d_critic_w1, ids.pma_out_b, B, W);
    c.hdw(B, W, cfg.pma_seeds * W, ws.d_critic_w1, ws.pma_pool, ids.pma_out_w);
    c.hdx(B, W, cfg.pma_seeds * W, ws.d_critic_w1, ids.pma_out_w, ws.d_pma_pool, false);
    kernels::launch_v71_pma4_bwd(
        {B, kTokenCount, cfg.pma_seeds, cfg.heads, cfg.head_dim()},
        {c.w(ids.pma_q),
         ws.pma_k,
         ws.pma_v,
         ws.pma_probs,
         ws.d_pma_pool,
         c.g(ids.pma_q),
         ws.dx_tmp0,
         ws.dx_tmp1},
        c.s
    );
    c.hdw(BT, W, W, ws.dx_tmp0, ws.enc_final, ids.pma_k_w);
    c.hdw(BT, W, W, ws.dx_tmp1, ws.enc_final, ids.pma_v_w);
    if (!grads.detach_critic_enc) {
        c.hdx(BT, W, W, ws.dx_tmp0, ids.pma_k_w, ws.d_enc_h, true);
        c.hdx(BT, W, W, ws.dx_tmp1, ids.pma_v_w, ws.d_enc_h, true);
    }
}

void backward_belief(const BwdCtx& c, const V71ForwardInputs& in, const V71BackwardGrads& grads) {
    const V71ModelConfig& cfg = c.p.config();
    const V71ParamIds& ids = c.p.ids();
    const int B = in.batch;
    const int W = cfg.width;
    const int R = cfg.belief_rank;
    const auto br = static_cast<std::size_t>(B) * static_cast<std::size_t>(R);

    if (grads.d_b1_logits != nullptr || grads.d_b2b_logits != nullptr) {
        float* db1_t = c.ws.dqgkv;
        float* db1_s = db1_t + 34U * br;
        float* db2b_t = db1_s + 4U * br;
        float* db2b_s = db2b_t + 34U * br;
        const bool do_b1 = (grads.d_b1_logits != nullptr);
        const bool do_b2b = (grads.d_b2b_logits != nullptr);

        const kernels::BeliefV71Config bcfg{B, R};
        kernels::launch_v71_belief_bilinear_bwd(
            bcfg,
            {c.ws.b1_tile,
             c.ws.b1_seat,
             c.ws.b2b_tile,
             c.ws.b2b_seat,
             grads.d_b1_logits,
             grads.d_b2b_logits,
             do_b1 ? db1_t : nullptr,
             do_b1 ? db1_s : nullptr,
             do_b1 ? c.g(ids.b1_bias) : nullptr,
             do_b2b ? db2b_t : nullptr,
             do_b2b ? db2b_s : nullptr,
             do_b2b ? c.g(ids.b2b_bias) : nullptr},
            c.s
        );
        if (do_b1) {
            c.slice_bwd(B, 0, kTileFaces, R, db1_t, ids.b1_tile_w);
            c.slice_bwd(B, kSelfSeatToken, kSeatTokens, R, db1_s, ids.b1_seat_w);
        }
        if (do_b2b) {
            c.slice_bwd(B, 0, kTileFaces, R, db2b_t, ids.b2b_tile_w);
            c.slice_bwd(B, kSelfSeatToken + 1, 3, R, db2b_s, ids.b2b_seat_w);
        }
    }
    if (grads.d_b2a_logits != nullptr) {
        c.bias(grads.d_b2a_logits, ids.b2a_b, B * 3, 1);
        c.slice_bwd(B, kSelfSeatToken + 1, 3, 1, grads.d_b2a_logits, ids.b2a_w);
    }
    if (grads.d_b3_hl != nullptr || grads.d_b3_cls != nullptr) {
        const int HB = cfg.hl_gauss_bins;
        const int BO = cfg.b3_outcome_classes;
        bool has_b3 = false;
        if (grads.d_b3_hl != nullptr) {
            c.bias(grads.d_b3_hl, ids.b3_hl_b, B, HB);
            c.fdw(B, HB, 256, grads.d_b3_hl, c.ws.b3_act, ids.b3_hl_w);
            c.fdx(B, HB, 256, grads.d_b3_hl, ids.b3_hl_w, c.ws.dx_tmp0, false);
            has_b3 = true;
        }
        if (grads.d_b3_cls != nullptr) {
            c.bias(grads.d_b3_cls, ids.b3_cls_b, B, BO);
            c.fdw(B, BO, 256, grads.d_b3_cls, c.ws.b3_act, ids.b3_cls_w);
            c.fdx(B, BO, 256, grads.d_b3_cls, ids.b3_cls_w, c.ws.dx_tmp0, has_b3);
        }
        c.gelu(B, 256, c.ws.b3_pre, c.ws.dx_tmp0, c.ws.dx_tmp1, ids.b3_in_b);
        c.hdw(B, 256, 2 * W, c.ws.dx_tmp1, c.ws.b3_in, ids.b3_in_w);
        c.hdx(B, 256, 2 * W, c.ws.dx_tmp1, ids.b3_in_w, c.ws.dx_tmp0, false);
        detail::v71_scatter_add_b3_pair(c.ws.dx_tmp0, c.ws.d_enc_h, B, W, c.s);
    }
}

void backward_encoder(const BwdCtx& c, const V71ForwardInputs& in) {
    const V71ModelConfig& cfg = c.p.config();
    const V71ParamIds& ids = c.p.ids();
    const PrecisionMode pr = c.p.precision();
    const int B = in.batch;
    const int BT = B * kTokenCount;
    const int W = cfg.width;
    const int H = cfg.heads;
    const int HD = cfg.head_dim();
    const int F = cfg.ff;
    const int Q_ar = cfg.attnres_queries();
    const std::size_t bt_sz = static_cast<std::size_t>(BT);
    const std::size_t bt_w = bt_sz * static_cast<std::size_t>(W);

    const auto& ws = c.ws;
    auto dv_at = [&](int idx) {
        return ws.dv_bank + static_cast<std::size_t>(idx) * bt_w;
    };
    auto rms_sub = [&](const float* x, int g_id, const float* rstd, const float* dy, int s_idx) {
        const auto su = static_cast<std::size_t>(s_idx);
        c.rms(BT, x, g_id, rstd, dy, ws.dy_sub_bank + su * bt_w, ws.mean_da_bank + su * bt_sz);
    };

    rms_sub(ws.enc_pre_final, ids.final_norm, ws.enc_final_rstd, ws.d_enc_h, cfg.sublayer_count());

    auto pull = [&](int src_k) {
        kernels::launch_v71_sublayer_attnres_pull_bwd(
            {BT, W, Q_ar, Q_ar, cfg.rms_eps},
            {ws.v_bank,
             c.w(ids.attnres_q),
             ws.dy_sub_bank,
             ws.alpha_bank,
             ws.rstd_bank,
             ws.dv_bank,
             c.g(ids.attnres_q),
             src_k,
             Q_ar,
             false,
             ws.mean_da_bank},
            c.s
        );
    };

    for (int l = cfg.depth - 1; l >= 0; --l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& b_ids = ids.blocks[lu];
        const auto& ba = ws.blocks[lu];
        const int s_ff = 2 * l + 1;
        const int s_attn = 2 * l;

        // FFN sublayer backward.
        pull(s_ff + 1);
        const float* dv_f = dv_at(s_ff + 1);
        c.rms(BT, ba.ff_out_pre, b_ids.post_ff_norm, ba.ff_post_rstd, dv_f, ws.dx_tmp0);
        c.lin_bwd(BT, W, F, ws.dx_tmp0, ba.ff_act, b_ids.ff2_w, ws.dff_tmp, c.g4_bf16);
        c.gelu(BT, F, ba.ff_pre, ws.dff_tmp, ws.dff_tmp, b_ids.ff0_b, true);
        c.lin_bwd(BT, F, W, ws.dff_tmp, ba.ln_ff, b_ids.ff0_w, ws.dx_tmp0, c.g4_bf16);
        rms_sub(ba.x_ff_in, b_ids.norm_ff, ba.ln_ff_rstd, ws.dx_tmp0, s_ff);

        // Attention sublayer backward (routes dG into post-Norm ln_attn, NOT raw x_attn_in).
        pull(s_attn + 1);
        const float* dv_a = dv_at(s_attn + 1);
        c.rms(BT, ba.attn_out_pre, b_ids.post_attn_norm, ba.attn_post_rstd, dv_a, ws.dx_tmp0);
        c.lin_bwd(BT, W, W, ws.dx_tmp0, ba.attn_gated, b_ids.attn_out_w, ws.dx_tmp1, c.g4_bf16);
        const kernels::AttnG1Config acfg{B, kTokenCount, H, HD, false};
        if (c.g4_bf16) {
            kernels::launch_v71_attn_g1_bwd_tc_g4(
                acfg,
                make_attn_bwd_views<kernels::AttnG1TcG4BwdViews>(ba, ws),
                c.s
            );
        } else {
            kernels::launch_v71_attn_g1_bwd(
                acfg,
                make_attn_bwd_views<kernels::AttnG1BwdViews>(ba, ws),
                c.s
            );
        }
        kernels::launch_v71_qk_rmsnorm_bwd(
            {BT, H, HD, 4 * W, cfg.rms_eps},
            {ba.qgkv,
             c.w(b_ids.q_norm),
             c.w(b_ids.k_norm),
             ba.q_rstd,
             ba.k_rstd,
             ws.dq_norm,
             ws.dk_norm,
             ws.dqgkv,
             c.g(b_ids.q_norm),
             c.g(b_ids.k_norm)},
            c.s
        );
        c.lin_bwd(BT, 4 * W, W, ws.dqgkv, ba.ln_attn, b_ids.qgkv_w, ws.dx_tmp0, false);
        rms_sub(ba.x_attn_in, b_ids.norm_attn, ba.ln_attn_rstd, ws.dx_tmp0, s_attn);
    }

    // Stem backward (source 0 -> stem_norm -> roles + feat_b + feat_w).
    pull(0);
    c.rms(BT, ws.stem_pre_norm, ids.stem_norm, ws.stem_rstd, ws.dv_bank, ws.dx_tmp0);
    detail::v71_roles_bwd_accum(ws.dx_tmp0, c.g(ids.roles), B, kTokenCount, W, c.s);
    c.bias(ws.dx_tmp0, ids.feat_b, BT, W);
    c.dw(pr, BT, W, cfg.token_width, ws.dx_tmp0, in.tokens_f32, ids.feat_w, c.g4_bf16);
}

}  // namespace

void V71PolicyTrainer::backward(
    const V71PolicyParams& params,
    V71TrainWorkspace& ws,
    V71OptimState& optim,
    const V71ForwardInputs& in,
    const V71BackwardGrads& grads,
    cudaStream_t stream
) {
    if (in.batch <= 0) {
        return;
    }
    if (params.precision() != ws.precision) {
        throw std::invalid_argument("V71PolicyTrainer::backward precision mismatch");
    }
    if (grads.zero_grad_first) {
        optim.zero_grad(stream);
    }

    const V71ModelConfig& cfg = params.config();
    const std::size_t enc_elems = static_cast<std::size_t>(in.batch) *
        static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(cfg.width);
    cuda_check(
        cudaMemsetAsync(ws.d_enc_h, 0, enc_elems * sizeof(float), stream),
        "V71PolicyTrainer::backward zero d_enc_h"
    );

    const bool g4_bf16 =
        (params.precision() == PrecisionMode::Bf16Sr) && hydra3::query_device_profile().is_g4;
    const PrecisionMode head_prec = g4_bf16 ? PrecisionMode::Tf32 : PrecisionMode::Fp32;
    const BwdCtx ctx{cublas_, params, ws, optim, stream, g4_bf16, head_prec};
    bool has_enc_grad = false;

    const int eff_cap = std::max(in.cand_cap, in.total_cands);
    if (!cfg.is_priv_critic && in.desc_i8 != nullptr && grads.d_logits != nullptr && eff_cap > 0) {
        backward_scorer(ctx, in, grads.d_logits);
        has_enc_grad = true;
    }
    if (grads.d_value_4c != nullptr || grads.d_value_hl != nullptr) {
        backward_critic(ctx, in, grads);
        if (!grads.detach_critic_enc) {
            has_enc_grad = true;
        }
    }
    if (!cfg.is_priv_critic && cfg.enable_belief_heads &&
        (grads.d_b1_logits != nullptr || grads.d_b2a_logits != nullptr ||
         grads.d_b2b_logits != nullptr || grads.d_b3_hl != nullptr || grads.d_b3_cls != nullptr)) {
        backward_belief(ctx, in, grads);
        has_enc_grad = true;
    }
    if (has_enc_grad) {
        const bool g4_w3 = g4_bf16 && ((cfg.width % 8) == 0) && ((cfg.ff % 8) == 0) &&
            (ws.v_bank_bf16 != nullptr) && (ws.dy_sub_bank_bf16 != nullptr) && !ws.blocks.empty() &&
            (ws.blocks[0].ln_attn_bf16 != nullptr);
        if (g4_w3) {
            const detail::V71EncBwdW3Ctx w3{
                &cublas_,
                aux_cublas_.get(),
                &params,
                &ws,
                &optim,
                stream,
                aux_stream_,
                ev_dy_ready_,
                ev_dw_free_
            };
            detail::v71_backward_encoder_w3_g4(w3, in);
        } else {
            backward_encoder(ctx, in);
        }
    }
}

}  // namespace hydra3::v71
