#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "hydra3/arena.hpp"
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
    float* out_f32 = nullptr;
    __nv_bfloat16* bf16_a = nullptr;
    __nv_bfloat16* bf16_b = nullptr;
    bool accumulate = false;
    bool dy_already_bf16 = false;
};

void v71_linear_bwd_dx(const V71BwdLinearArgs& a, cudaStream_t s);
void v71_linear_bwd_dw(const V71BwdLinearArgs& a, cudaStream_t s);
void v71_bias_bwd_accum(const float* dy, float* dbias, int rows, int cols, cudaStream_t s);
void v71_roles_bwd_accum(
    const float* d_stem,
    float* d_roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t s
);
void v71_gather_token_slice(
    const float* enc_h,
    float* out,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t s
);
void v71_scatter_add_token_slice(
    const float* d_slice,
    float* d_enc_h,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t s
);
void v71_scatter_add_b3_pair(
    const float* d_b3_in,
    float* d_enc_h,
    int batch,
    int width,
    cudaStream_t s
);

}  // namespace detail

namespace {

struct BwdCtx {
    CublasLtContext& cublas;
    const V71PolicyParams& p;
    V71TrainWorkspace& ws;
    V71OptimState& opt;
    cudaStream_t s;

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
        const detail::V71BwdLinearArgs a{
            &cublas,
            m,
            rows,
            n,
            k,
            dy,
            w(id),
            (m == PrecisionMode::Bf16Sr) ? p.bf16_ptr(id) : nullptr,
            out,
            (m == PrecisionMode::Bf16Sr) ? ws.bf16_a : nullptr,
            nullptr,
            acc,
            dy_already_bf16
        };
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
        const detail::V71BwdLinearArgs a{
            &cublas,
            m,
            rows,
            n,
            k,
            dy,
            x,
            nullptr,
            g(id),
            (m == PrecisionMode::Bf16Sr) ? ws.bf16_a : nullptr,
            (m == PrecisionMode::Bf16Sr) ? ws.bf16_b : nullptr,
            true,
            dy_already_bf16
        };
        detail::v71_linear_bwd_dw(a, s);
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
        int rows,
        const float* x,
        int g_id,
        const float* rstd,
        const float* dy,
        float* out,
        float* dot_dx_x_out = nullptr
    ) const {
        const float* gw = (g_id >= 0) ? w(g_id) : nullptr;
        float* dg = (g_id >= 0) ? g(g_id) : nullptr;
        kernels::launch_v71_rmsnorm_bwd(
            {rows, p.config().width, p.config().rms_eps, false},
            {x, gw, rstd, dy, out, dg, dot_dx_x_out},
            s
        );
    }

    void gelu(int rows, int cols, const float* pre, const float* dy, float* out, int b_id) const {
        float* db = (b_id >= 0) ? g(b_id) : nullptr;
        kernels::launch_v71_gelu_erff_bwd(
            {rows, cols, false},
            {pre, nullptr, out, nullptr, dy, db},
            s
        );
    }

    void slice_bwd(int batch, int start_tok, int count, int n, const float* dy, int w_id) const {
        const int W = p.config().width;
        detail::v71_gather_token_slice(ws.enc_final, ws.dx_tmp0, batch, start_tok, count, W, s);
        fdw(batch * count, n, W, dy, ws.dx_tmp0, w_id);
        fdx(batch * count, n, W, dy, w_id, ws.dx_tmp1, false);
        detail::v71_scatter_add_token_slice(ws.dx_tmp1, ws.d_enc_h, batch, start_tok, count, W, s);
    }
};

void backward_scorer(const BwdCtx& c, const V71ForwardInputs& in, const float* d_logits) {
    const V71ModelConfig& cfg = c.p.config();
    const V71ParamIds& ids = c.p.ids();
    const PrecisionMode pr = c.p.precision();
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
    c.gelu(cap, W, c.ws.score_h1_pre, c.ws.d_cand_w0, c.ws.d_cand_w1, ids.score1_b);
    c.dw(pr, cap, W, W, c.ws.d_cand_w1, c.ws.score_n0, ids.score1_w);
    c.dx(pr, cap, W, W, c.ws.d_cand_w1, ids.score1_w, c.ws.d_cand_w0, false, true);
    c.rms(cap, c.ws.desc_out, -1, c.ws.score_n0_rstd, c.ws.d_cand_w0, c.ws.d_cand_w1);

    // Desc branch (d_desc_out == ws.d_cand_w1).
    c.bias(c.ws.d_cand_w1, ids.desc_b, cap, W);
    c.dw(pr, cap, W, 4 * W, c.ws.d_cand_w1, c.ws.desc_in, ids.desc_w);
    c.dx(pr, cap, W, 4 * W, c.ws.d_cand_w1, ids.desc_w, c.ws.d_desc_in, false, true);

    // Edit branch (d_edit_out == ws.d_cand_w1; bf16_a still holds d_cand_w1 from desc_w!).
    c.dw(pr, cap, W, W, c.ws.d_cand_w1, c.ws.edit_act, ids.edit2_w, true);
    c.dx(pr, cap, W, W, c.ws.d_cand_w1, ids.edit2_w, c.ws.d_cand_w0, false, true);
    c.gelu(cap, W, c.ws.edit_pre, c.ws.d_cand_w0, c.ws.d_cand_w1, ids.edit0_b);
    c.dw(pr, cap, W, 6 * W, c.ws.d_cand_w1, c.ws.edit_in, ids.edit0_w);
    c.dx(pr, cap, W, 6 * W, c.ws.d_cand_w1, ids.edit0_w, c.ws.d_edit_in, false, true);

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

    const int C4 = cfg.critic_classes;
    const int HB = cfg.hl_gauss_bins;
    bool has_dc = false;
    if (grads.d_value_4c != nullptr) {
        c.bias(grads.d_value_4c, ids.critic_4c_b, B, C4);
        c.fdw(B, C4, W, grads.d_value_4c, c.ws.critic_out, ids.critic_4c_w);
        c.fdx(B, C4, W, grads.d_value_4c, ids.critic_4c_w, c.ws.d_critic_w0, false);
        has_dc = true;
        if (cfg.is_priv_critic) {
            c.fdw(B, C4, W, grads.d_value_4c, c.ws.critic_out, ids.priv_delta_w);
            c.fdx(B, C4, W, grads.d_value_4c, ids.priv_delta_w, c.ws.d_critic_w0, true);
        }
    }
    if (grads.d_value_hl != nullptr) {
        c.bias(grads.d_value_hl, ids.critic_hl_b, B, HB);
        c.fdw(B, HB, W, grads.d_value_hl, c.ws.critic_out, ids.critic_hl_w);
        c.fdx(B, HB, W, grads.d_value_hl, ids.critic_hl_w, c.ws.d_critic_w0, has_dc);
    }

    kernels::launch_v71_simbav2_bwd(
        {B, W, cfg.rms_eps},
        {c.ws.critic_h0,
         c.ws.critic_res,
         c.w(ids.simba_alpha),
         c.ws.critic_inv_norm,
         c.ws.d_critic_w0,
         c.ws.d_critic_w1,
         c.ws.dx_tmp0,
         c.g(ids.simba_alpha)},
        c.s
    );
    c.fdw(B, W, W, c.ws.dx_tmp0, c.ws.critic_h1, ids.simba_w2);
    c.fdx(B, W, W, c.ws.dx_tmp0, ids.simba_w2, c.ws.d_critic_w0, false);
    c.gelu(B, W, c.ws.critic_h1_pre, c.ws.d_critic_w0, c.ws.dx_tmp0, -1);
    c.fdw(B, W, W, c.ws.dx_tmp0, c.ws.critic_h0, ids.simba_w1);
    c.fdx(B, W, W, c.ws.dx_tmp0, ids.simba_w1, c.ws.d_critic_w1, true);

    if (cfg.is_priv_critic && in.priv_feats_f32 != nullptr) {
        c.fdw(B, W, cfg.priv_feat_dim, c.ws.d_critic_w1, in.priv_feats_f32, ids.priv_proj_w);
    }
    c.bias(c.ws.d_critic_w1, ids.pma_out_b, B, W);
    c.fdw(B, W, cfg.pma_seeds * W, c.ws.d_critic_w1, c.ws.pma_pool, ids.pma_out_w);
    c.fdx(B, W, cfg.pma_seeds * W, c.ws.d_critic_w1, ids.pma_out_w, c.ws.d_pma_pool, false);
    kernels::launch_v71_pma4_bwd(
        {B, kTokenCount, cfg.pma_seeds, cfg.heads, cfg.head_dim()},
        {c.w(ids.pma_q),
         c.ws.pma_k,
         c.ws.pma_v,
         c.ws.pma_probs,
         c.ws.d_pma_pool,
         c.g(ids.pma_q),
         c.ws.dx_tmp0,
         c.ws.dx_tmp1},
        c.s
    );
    c.fdw(BT, W, W, c.ws.dx_tmp0, c.ws.enc_final, ids.pma_k_w);
    c.fdw(BT, W, W, c.ws.dx_tmp1, c.ws.enc_final, ids.pma_v_w);
    if (!grads.detach_critic_enc) {
        c.fdx(BT, W, W, c.ws.dx_tmp0, ids.pma_k_w, c.ws.d_enc_h, true);
        c.fdx(BT, W, W, c.ws.dx_tmp1, ids.pma_v_w, c.ws.d_enc_h, true);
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

        kernels::BeliefV71Config bcfg{};
        bcfg.batch = B;
        bcfg.rank = R;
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
        c.fdw(B, 256, 2 * W, c.ws.dx_tmp1, c.ws.b3_in, ids.b3_in_w);
        c.fdx(B, 256, 2 * W, c.ws.dx_tmp1, ids.b3_in_w, c.ws.dx_tmp0, false);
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

    c.rms(
        BT,
        c.ws.enc_pre_final,
        ids.final_norm,
        c.ws.enc_final_rstd,
        c.ws.d_enc_h,
        c.ws.dy_sub_bank + static_cast<std::size_t>(cfg.sublayer_count()) * bt_w,
        c.ws.mean_da_bank + static_cast<std::size_t>(cfg.sublayer_count()) * bt_sz
    );

    auto pull = [&](int src_k) {
        kernels::launch_v71_sublayer_attnres_pull_bwd(
            {BT, W, Q_ar, Q_ar, cfg.rms_eps},
            {c.ws.v_bank,
             c.w(ids.attnres_q),
             c.ws.dy_sub_bank,
             c.ws.alpha_bank,
             c.ws.rstd_bank,
             c.ws.dv_bank,
             c.g(ids.attnres_q),
             src_k,
             Q_ar,
             false,
             c.ws.mean_da_bank},
            c.s
        );
    };

    for (int l = cfg.depth - 1; l >= 0; --l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& b_ids = ids.blocks[lu];
        const auto& ba = c.ws.blocks[lu];
        const int s_ff = 2 * l + 1;
        const int s_attn = 2 * l;

        // FFN sublayer backward.
        pull(s_ff + 1);
        c.rms(
            BT,
            ba.ff_out_pre,
            b_ids.post_ff_norm,
            ba.ff_post_rstd,
            c.ws.dv_bank + static_cast<std::size_t>(s_ff + 1) * bt_w,
            c.ws.dx_tmp0
        );
        c.dw(pr, BT, W, F, c.ws.dx_tmp0, ba.ff_act, b_ids.ff2_w);
        c.dx(pr, BT, W, F, c.ws.dx_tmp0, b_ids.ff2_w, c.ws.dff_tmp, false, true);
        c.gelu(BT, F, ba.ff_pre, c.ws.dff_tmp, c.ws.dff_tmp, b_ids.ff0_b);
        c.dw(pr, BT, F, W, c.ws.dff_tmp, ba.ln_ff, b_ids.ff0_w);
        c.dx(pr, BT, F, W, c.ws.dff_tmp, b_ids.ff0_w, c.ws.dx_tmp0, false, true);
        c.rms(
            BT,
            ba.x_ff_in,
            b_ids.norm_ff,
            ba.ln_ff_rstd,
            c.ws.dx_tmp0,
            c.ws.dy_sub_bank + static_cast<std::size_t>(s_ff) * bt_w,
            c.ws.mean_da_bank + static_cast<std::size_t>(s_ff) * bt_sz
        );

        // Attention sublayer backward (routes dG into post-Norm ln_attn, NOT raw x_attn_in).
        pull(s_attn + 1);
        c.rms(
            BT,
            ba.attn_out_pre,
            b_ids.post_attn_norm,
            ba.attn_post_rstd,
            c.ws.dv_bank + static_cast<std::size_t>(s_attn + 1) * bt_w,
            c.ws.dx_tmp0
        );
        c.dw(pr, BT, W, W, c.ws.dx_tmp0, ba.attn_gated, b_ids.attn_out_w);
        c.dx(pr, BT, W, W, c.ws.dx_tmp0, b_ids.attn_out_w, c.ws.dx_tmp1, false, true);
        kernels::launch_v71_attn_g1_bwd(
            {B, kTokenCount, H, HD, false},
            {ba.q_norm,
             ba.k_norm,
             ba.qgkv,
             ba.attn_raw,
             ba.attn_lse,
             c.ws.dx_tmp1,
             c.ws.dq_norm,
             c.ws.dk_norm,
             c.ws.dqgkv},
            c.s
        );
        kernels::launch_v71_qk_rmsnorm_bwd(
            {BT, H, HD, 4 * W, cfg.rms_eps},
            {ba.qgkv,
             c.w(b_ids.q_norm),
             c.w(b_ids.k_norm),
             ba.q_rstd,
             ba.k_rstd,
             c.ws.dq_norm,
             c.ws.dk_norm,
             c.ws.dqgkv,
             c.g(b_ids.q_norm),
             c.g(b_ids.k_norm)},
            c.s
        );
        c.dw(pr, BT, 4 * W, W, c.ws.dqgkv, ba.ln_attn, b_ids.qgkv_w);
        c.dx(pr, BT, 4 * W, W, c.ws.dqgkv, b_ids.qgkv_w, c.ws.dx_tmp0, false, true);
        c.rms(
            BT,
            ba.x_attn_in,
            b_ids.norm_attn,
            ba.ln_attn_rstd,
            c.ws.dx_tmp0,
            c.ws.dy_sub_bank + static_cast<std::size_t>(s_attn) * bt_w,
            c.ws.mean_da_bank + static_cast<std::size_t>(s_attn) * bt_sz
        );
    }

    // Stem backward (source 0 -> stem_norm -> roles + feat_b + feat_w).
    pull(0);
    c.rms(BT, c.ws.stem_pre_norm, ids.stem_norm, c.ws.stem_rstd, c.ws.dv_bank, c.ws.dx_tmp0);
    detail::v71_roles_bwd_accum(c.ws.dx_tmp0, c.g(ids.roles), B, kTokenCount, W, c.s);
    c.bias(c.ws.dx_tmp0, ids.feat_b, BT, W);
    c.dw(pr, BT, W, cfg.token_width, c.ws.dx_tmp0, in.tokens_f32, ids.feat_w);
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

    const BwdCtx ctx{cublas_, params, ws, optim, stream};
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
        backward_encoder(ctx, in);
    }
}

}  // namespace hydra3::v71
