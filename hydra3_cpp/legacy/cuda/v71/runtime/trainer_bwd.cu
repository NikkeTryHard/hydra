#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "detail/v71_trainer_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/arch/g4_opt.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/arch/h100_tf32.cuh"
#include "hydra3/v71/arch/h100_tf32_gemm.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71 {

namespace {

namespace k = kernels;
using Bf16 = __nv_bfloat16;
using Cf = const float*;
using PM = PrecisionMode;
constexpr std::nullptr_t kN = nullptr;

struct BwdCtx {
    detail::V71EncBwdW3Ctx b;
    bool g4_bf16 = false;
    bool h100_tf32 = false;
    PM head_prec = PM::Fp32;

    [[nodiscard]] const V71PolicyParams& p() const noexcept {
        return *b.params;
    }

    [[nodiscard]] V71TrainWorkspace& ws() const noexcept {
        return *b.ws;
    }

    [[nodiscard]] cudaStream_t s() const noexcept {
        return b.stream;
    }

    [[nodiscard]] const float* w(int id) const noexcept {
        return b.params->f32_ptr(id);
    }

    [[nodiscard]] float* g(int id) const noexcept {
        return b.opt->grad_ptr(*b.params, id);
    }

    [[nodiscard]] bool has_aux() const noexcept {
        return g4_bf16 && (b.aux_cublas != kN) && (b.aux_stream != kN) && (b.ev_dy_ready != kN) &&
            (b.ev_dw_free != kN) && (b.ws->bf16_dy_alt != kN);
    }

    [[nodiscard]] bool has_aux_f32() const noexcept {
        return h100_tf32 && (b.aux_cublas != kN) && (b.aux_stream != kN) && (b.ev_dy_ready != kN) &&
            (b.ev_dw_free != kN);
    }

    void fork_aux(int sl) const {
        cuda_check(cudaEventRecord(b.ev_dy_ready[sl], b.stream), "v71 bwd rec dy_ready");
        cuda_check(cudaStreamWaitEvent(b.aux_stream, b.ev_dy_ready[sl], 0U), "v71 bwd aux wait dy");
    }

    void mark_aux_free(int sl) const {
        cuda_check(cudaEventRecord(b.ev_dw_free[sl], b.aux_stream), "v71 bwd rec dw_free");
    }

    void join_aux(int sl) const {
        cuda_check(cudaStreamWaitEvent(b.stream, b.ev_dw_free[sl], 0U), "v71 bwd wait dw_free");
    }

    void dx(PM m, int r, int n, int kd, Cf dy, int id, float* o, bool acc, bool f = false) const {
        if (h100_tf32 && m == PM::Tf32 && !acc &&
            k::try_launch_v71_tf32_gemm_nn_h100(
                {r,
                 kd,
                 n,
                 dy,
                 w(id),
                 kN,
                 o,
                 false,
                 b.cublas->workspace(),
                 b.cublas->workspace_bytes()},
                b.stream
            )) {
            return;
        }
        const bool bf = (m == PM::Bf16Sr);
        const Bf16* wb = bf ? b.params->bf16_ptr(id) : kN;
        Bf16* ba = bf ? b.ws->bf16_a : kN;
        const detail::V71BwdLinearArgs
            a{b.cublas, m, r, n, kd, dy, w(id), wb, kN, o, ba, kN, acc, f};
        detail::v71_linear_bwd_dx(a, b.stream);
    }

    void dx_bf(int r, int n, int kd, Bf16* dy_b, int id, float* o) const {
        const Bf16* wb = b.params->bf16_ptr(id);
        const detail::V71BwdLinearArgs
            a{b.cublas, PM::Bf16Sr, r, n, kd, kN, w(id), wb, kN, o, dy_b, kN, false, true};
        detail::v71_linear_bwd_dx(a, b.stream);
    }

    void dw(
        PM m,
        int r,
        int n,
        int kd,
        Cf dy,
        Cf x,
        int id,
        bool f = false,
        bool aux = false
    ) const {
        const bool bf = (m == PM::Bf16Sr);
        auto* cb = aux ? b.aux_cublas : b.cublas;
        Bf16 *ba = bf ? b.ws->bf16_a : kN, *bb = bf ? b.ws->bf16_b : kN;
        const detail::V71BwdLinearArgs a{cb, m, r, n, kd, dy, x, kN, kN, g(id), ba, bb, true, f};
        detail::v71_linear_bwd_dw(a, aux ? b.aux_stream : b.stream);
    }

    void dw_bf(bool aux, int r, int n, int kd, Bf16* dy_b, const Bf16* x_b, int id) const {
        auto* cb = aux ? b.aux_cublas : b.cublas;
        const detail::V71BwdLinearArgs
            a{cb, PM::Bf16Sr, r, n, kd, kN, kN, kN, x_b, g(id), dy_b, kN, true, true};
        detail::v71_linear_bwd_dw(a, aux ? b.aux_stream : b.stream);
    }

    void hlin(int r, int n, int kd, Cf dy, Cf x, int id, float* o, bool acc) const {
        dw(head_prec, r, n, kd, dy, x, id);
        dx(head_prec, r, n, kd, dy, id, o, acc);
    }

    void flin(int r, int n, int kd, Cf dy, Cf x, int id, float* o, bool acc) const {
        dw(PM::Fp32, r, n, kd, dy, x, id);
        dx(PM::Fp32, r, n, kd, dy, id, o, acc);
    }

    void bias(Cf dy, int b_id, int r, int cols) const {
        detail::v71_bias_bwd_accum(dy, g(b_id), r, cols, b.stream);
    }

    void rms(int r, Cf x, int gid, Cf rs, Cf dy, float* o, float* dxx = kN) const {
        const float* gw = (gid >= 0) ? w(gid) : kN;
        float* dg = (gid >= 0) ? g(gid) : kN;
        const k::RmsNormConfig rc{r, p().config().width, p().config().rms_eps, false};
        if (dxx == kN && g4_bf16) {
            k::launch_v71_rmsnorm_bwd_bf16_g4(rc, {x, gw, rs, dy, o, b.ws->bf16_a, dg, kN}, s());
        } else if (
            h100_tf32 &&
            k::try_launch_v71_rmsnorm_bwd_bf16_h100(
                rc,
                {x, gw, rs, dy, o, kN, dg, dxx, kN, kN},
                s()
            )
        ) {
            return;
        } else {
            k::launch_v71_rmsnorm_bwd(rc, {x, gw, rs, dy, o, dg, dxx}, s());
        }
    }

    void gelu(int r, int c, Cf x, Cf dy, float* o, int bid, bool f = false) const {
        float* db = (bid >= 0) ? g(bid) : kN;
        if (f && g4_bf16) {
            const k::GeluBf16G4Views gv{x, kN, o, b.ws->bf16_a, kN, dy, db};
            k::launch_v71_gelu_erff_bwd_bf16_g4({r, c, false}, gv, s());
        } else if (h100_tf32) {
            const k::GeluBf16G4Views gv{x, kN, o, kN, kN, dy, db};
            if (!k::try_launch_v71_gelu_erff_bwd_bf16_h100({r, c, false}, gv, s())) {
                k::launch_v71_gelu_erff_bwd({r, c, false}, {x, kN, o, kN, dy, db}, s());
            }
        } else {
            k::launch_v71_gelu_erff_bwd({r, c, false}, {x, kN, o, kN, dy, db}, s());
        }
    }

    void lin_bwd(int r, int n, int kd, Cf dy, Cf x, int id, float* o, bool f) const {
        const PM m = p().precision();
        dw(m, r, n, kd, dy, x, id, f);
        dx(m, r, n, kd, dy, id, o, false, true);
    }

    void slice_bwd(int batch, int st, int cnt, int n, const float* dy, int w_id) const {
        const int W = p().config().width;
        const PM m = (n > 1) ? head_prec : PM::Fp32;
        detail::v71_gather_token_slice(b.ws->enc_final, b.ws->dx_tmp0, batch, st, cnt, W, s());
        dw(m, batch * cnt, n, W, dy, b.ws->dx_tmp0, w_id);
        dx(m, batch * cnt, n, W, dy, w_id, b.ws->dx_tmp1, false);
        detail::v71_scatter_add_token_slice(b.ws->dx_tmp1, b.ws->d_enc_h, batch, st, cnt, W, s());
    }
};

template <typename V>
V mk_av(const V71BlockActs& b, const V71TrainWorkspace& w) noexcept {
    const float *q = b.q_norm, *kn = b.k_norm, *g = b.qgkv, *ar = b.attn_raw, *l = b.attn_lse;
    return {q, kn, g, ar, l, w.dx_tmp1, w.dq_norm, w.dk_norm, w.dqgkv};
}

void backward_scorer(const BwdCtx& c, const V71ForwardInputs& in, const float* d_logits) {
    const V71ModelConfig& cfg = c.p().config();
    const V71ParamIds& ids = c.p().ids();
    const int cap = std::max(in.cand_cap, in.total_cands), W = cfg.width;
    const auto& ws = c.ws();

    const k::SoftCapConfig sc_cfg{in.total_cands, cap, W, cfg.logit_softcap, cfg.rms_eps};
    const float *s3w = c.w(ids.score3_w), *rs = ws.score_h1_rstd;
    float *w0 = ws.d_cand_w0, *ds3 = c.g(ids.score3_w);
    const k::SoftCapBwdViews sc_v{ws.score_h1, s3w, rs, ws.z_raw, d_logits, w0, ds3};
    k::launch_v71_scorer_dot_softcap_bwd(sc_cfg, sc_v, c.s());
    const bool g4_w6_sc = c.g4_bf16 && (ws.edit_in_bf16 != kN) && (ws.desc_in_bf16 != kN) &&
        (ws.edit_act_bf16 != kN) && (ws.score_n0_bf16 != kN) && ((W % 8) == 0);
    const bool dual = g4_w6_sc && c.has_aux();
    if (g4_w6_sc) {
        Bf16* dy_b[2]{ws.bf16_a, dual ? ws.bf16_dy_alt : ws.bf16_a};
        auto sc_lin = [&](int sl, int kdim, const Bf16* x_b, int id, float* dx_o) {
            if (dual) {
                c.fork_aux(sl);
                c.dx_bf(cap, W, kdim, dy_b[sl], id, dx_o);
                c.dw_bf(true, cap, W, kdim, dy_b[sl], x_b, id);
                c.mark_aux_free(sl);
            } else {
                c.dw_bf(false, cap, W, kdim, dy_b[sl], x_b, id);
                c.dx_bf(cap, W, kdim, dy_b[sl], id, dx_o);
            }
        };
        const k::GeluBf16G4Views g0{ws.score_h1_pre, kN, kN, dy_b[0], kN, w0, c.g(ids.score1_b)};
        k::launch_v71_gelu_erff_bwd_bf16_g4({cap, W, false}, g0, c.s());
        sc_lin(0, W, ws.score_n0_bf16, ids.score1_w, w0);
        const k::RmsNormBf16G4BwdViews
            rv{ws.desc_out, kN, ws.score_n0_rstd, w0, ws.d_cand_w1, dy_b[1], kN, kN};
        k::launch_v71_rmsnorm_bwd_bf16_g4({cap, W, cfg.rms_eps, false}, rv, c.s());
        // desc_w and edit2_w share d_cand_w1 in dy_b[1]; sequence both dWs on aux_s before freeing.
        if (dual) {
            c.fork_aux(1);
        }
        c.dw_bf(dual, cap, W, 4 * W, dy_b[1], ws.desc_in_bf16, ids.desc_w);
        c.dw_bf(dual, cap, W, W, dy_b[1], ws.edit_act_bf16, ids.edit2_w);
        if (dual) {
            c.mark_aux_free(1);
        }
        c.bias(ws.d_cand_w1, ids.desc_b, cap, W);
        c.dx_bf(cap, W, 4 * W, dy_b[1], ids.desc_w, ws.d_desc_in);
        c.dx_bf(cap, W, W, dy_b[1], ids.edit2_w, w0);
        if (dual) {
            c.join_aux(0);
        }
        const k::GeluBf16G4Views g1{ws.edit_pre, kN, kN, dy_b[0], kN, w0, c.g(ids.edit0_b)};
        k::launch_v71_gelu_erff_bwd_bf16_g4({cap, W, false}, g1, c.s());
        sc_lin(0, 6 * W, ws.edit_in_bf16, ids.edit0_w, ws.d_edit_in);
    } else {
        c.gelu(cap, W, ws.score_h1_pre, w0, ws.d_cand_w1, ids.score1_b, true);
        c.lin_bwd(cap, W, W, ws.d_cand_w1, ws.score_n0, ids.score1_w, w0, c.g4_bf16);
        c.rms(cap, ws.desc_out, -1, ws.score_n0_rstd, w0, ws.d_cand_w1);
        c.bias(ws.d_cand_w1, ids.desc_b, cap, W);
        c.lin_bwd(cap, W, 4 * W, ws.d_cand_w1, ws.desc_in, ids.desc_w, ws.d_desc_in, c.g4_bf16);
        c.lin_bwd(cap, W, W, ws.d_cand_w1, ws.edit_act, ids.edit2_w, w0, true);
        c.gelu(cap, W, ws.edit_pre, w0, ws.d_cand_w1, ids.edit0_b, true);
        c.lin_bwd(cap, W, 6 * W, ws.d_cand_w1, ws.edit_in, ids.edit0_w, ws.d_edit_in, c.g4_bf16);
    }
    const k::ScorerEditV71Config
        ecfg{in.batch, in.total_cands, cap, W, cfg.token_width, cfg.logit_softcap, cfg.rms_eps};
    k::ScorerEditV71BwdViews
        ev{in.tokens_f32, ws.enc_final, in.desc_i8, in.offsets, in.legal_count};
    ev.d_edit_in = ws.d_edit_in;
    ev.d_desc_in = ws.d_desc_in;
    ev.d_enc_h = ws.d_enc_h;
    ev.d_kind_emb = c.g(ids.kind_emb);
    ev.d_null_tile = c.g(ids.null_tile);
    k::launch_v71_scorer_edit_gather_bwd(ecfg, ev, c.s());
    if (dual) {
        c.join_aux(0);
        c.join_aux(1);
    }
}

[[nodiscard]] bool backward_critic(
    const BwdCtx& c,
    const V71ForwardInputs& in,
    const V71BackwardGrads& grads,
    bool overlap_belief
) {
    const V71ModelConfig& cfg = c.p().config();
    const V71ParamIds& ids = c.p().ids();
    const int B = in.batch, W = cfg.width;
    const int C4 = cfg.critic_classes, HB = cfg.hl_gauss_bins;
    const auto& ws = c.ws();
    bool compact_crit = (in.crit_active_idx != kN) && (in.crit_batch_cap > 0) &&
        (in.crit_batch_cap < B) && (in.crit_batch_cap <= ws.crit_compact_cap) &&
        (ws.enc_crit_compact != kN) && (ws.d_enc_crit_compact != kN) && (ws.d_val4_compact != kN) &&
        !in.run_value_hl && (grads.d_value_hl == kN) && (grads.d_value_4c != kN) &&
        ((W & 3) == 0) && !(cfg.is_priv_critic && in.priv_feats_f32 != kN);
    if (compact_crit) {
        compact_crit = k::try_launch_v71_critic_compact_gather_dval4_h100(
            grads.d_value_4c,
            in.crit_active_idx,
            ws.d_val4_compact,
            in.crit_batch_cap,
            B,
            c.s()
        );
    }
    const int crit_B = compact_crit ? in.crit_batch_cap : B;
    const int crit_BT = crit_B * kTokenCount;
    const float* crit_dval4 = compact_crit ? ws.d_val4_compact : grads.d_value_4c;
    const float* crit_enc_in = compact_crit ? ws.enc_crit_compact : ws.enc_final;

    bool has_dc = false;
    if (grads.d_value_4c != kN) {
        c.bias(crit_dval4, ids.critic_4c_b, crit_B, C4);
        c.flin(crit_B, C4, W, crit_dval4, ws.critic_out, ids.critic_4c_w, ws.d_critic_w0, false);
        has_dc = true;
        if (cfg.is_priv_critic) {
            c.flin(
                crit_B,
                C4,
                W,
                crit_dval4,
                ws.critic_out,
                ids.priv_delta_w,
                ws.d_critic_w0,
                true
            );
        }
    }
    if (grads.d_value_hl != kN) {
        c.bias(grads.d_value_hl, ids.critic_hl_b, B, HB);
        c.flin(B, HB, W, grads.d_value_hl, ws.critic_out, ids.critic_hl_w, ws.d_critic_w0, has_dc);
    }
    const float *sa = c.w(ids.simba_alpha), *inv = ws.critic_inv_norm;
    float *c0 = ws.d_critic_w0, *c1 = ws.d_critic_w1, *dsa = c.g(ids.simba_alpha);
    const k::SimBaV2V71BwdViews sv{ws.critic_h0, ws.critic_res, sa, inv, c0, c1, ws.dx_tmp0, dsa};
    k::launch_v71_simbav2_bwd({crit_B, W, cfg.rms_eps}, sv, c.s());
    c.hlin(crit_B, W, W, ws.dx_tmp0, ws.critic_h1, ids.simba_w2, c0, false);
    c.gelu(crit_B, W, ws.critic_h1_pre, c0, ws.dx_tmp0, -1);
    c.hlin(crit_B, W, W, ws.dx_tmp0, ws.critic_h0, ids.simba_w1, c1, true);

    if (cfg.is_priv_critic && in.priv_feats_f32 != kN) {
        c.dw(c.head_prec, B, W, cfg.priv_feat_dim, c1, in.priv_feats_f32, ids.priv_proj_w);
    }
    c.bias(c1, ids.pma_out_b, crit_B, W);
    c.hlin(crit_B, W, cfg.pma_seeds * W, c1, ws.pma_pool, ids.pma_out_w, ws.d_pma_pool, false);
    // When critic encoder grads are detached and belief backward runs next, route PMA K/V grads
    // into dead [B*T, W] scratch (dq_norm/dk_norm) and overlap pma_k_w/pma_v_w dW on aux_stream
    // (slot 1) with backward_belief on main_stream. Caller joins slot 1 before returning so DDP
    // Bucket 0 AllReduce and encoder backward see completed grads and free scratch.
    const bool dual_dx = !grads.detach_critic_enc && c.has_aux();
    const bool defer_dw = grads.detach_critic_enc && overlap_belief && c.has_aux() &&
        (ws.dq_norm != kN) && (ws.dk_norm != kN);
    float* const dk_buf = defer_dw ? ws.dq_norm : ws.dx_tmp0;
    float* const dv_buf = defer_dw ? ws.dk_norm : ws.dx_tmp1;
    const float* pq = c.w(ids.pma_q);
    float* dpq = c.g(ids.pma_q);
    const k::Pma4BwdViews
        pv{pq, ws.pma_k, ws.pma_v, ws.pma_probs, ws.d_pma_pool, dpq, dk_buf, dv_buf};
    k::launch_v71_pma4_bwd(
        {crit_B, kTokenCount, cfg.pma_seeds, cfg.heads, cfg.head_dim()},
        pv,
        c.s()
    );
    const bool use_aux = dual_dx || defer_dw;
    const int aux_slot = defer_dw ? 1 : 0;
    if (use_aux) {
        c.fork_aux(aux_slot);
    }
    c.dw(c.head_prec, crit_BT, W, W, dk_buf, crit_enc_in, ids.pma_k_w, false, use_aux);
    c.dw(c.head_prec, crit_BT, W, W, dv_buf, crit_enc_in, ids.pma_v_w, false, use_aux);
    if (use_aux) {
        c.mark_aux_free(aux_slot);
    }
    if (!grads.detach_critic_enc) {
        float* crit_denc_out = compact_crit ? ws.d_enc_crit_compact : ws.d_enc_h;
        c.dx(c.head_prec, crit_BT, W, W, dk_buf, ids.pma_k_w, crit_denc_out, !compact_crit);
        c.dx(c.head_prec, crit_BT, W, W, dv_buf, ids.pma_v_w, crit_denc_out, true);
        if (compact_crit) {
            const k::CriticCompactScatterViews scv{
                ws.d_enc_crit_compact,
                in.crit_active_idx,
                ws.d_enc_h,
                B,
                crit_B,
                kTokenCount,
                W
            };
            if (!k::try_launch_v71_critic_compact_scatter_h100(scv, c.s())) {
                throw std::runtime_error(
                    "V71PolicyTrainer::backward_critic compact scatter failed"
                );
            }
        }
    }
    if (dual_dx) {
        c.join_aux(0);
    }
    return defer_dw;
}

void backward_belief(const BwdCtx& c, const V71ForwardInputs& in, const V71BackwardGrads& grads) {
    const V71ModelConfig& cfg = c.p().config();
    const V71ParamIds& ids = c.p().ids();
    const auto& ws = c.ws();
    const int B = in.batch, W = cfg.width, R = cfg.belief_rank;
    const auto br = static_cast<std::size_t>(B) * static_cast<std::size_t>(R);
    const bool do_b1 = (grads.d_b1_logits != kN);
    const bool do_b2b = (grads.d_b2b_logits != kN);
    float* const db1_t = (do_b1 || do_b2b) ? ws.dqgkv : kN;
    float* const db1_s = (do_b1 || do_b2b) ? (db1_t + 34U * br) : kN;
    float* const db2b_t = (do_b1 || do_b2b) ? (db1_s + 4U * br) : kN;
    float* const db2b_s = (do_b1 || do_b2b) ? (db2b_t + 34U * br) : kN;

    if (do_b1 || do_b2b) {
        k::BeliefV71BwdViews bv{ws.b1_tile, ws.b1_seat, ws.b2b_tile, ws.b2b_seat};
        bv.db1_logits = grads.d_b1_logits;
        bv.db2b_logits = grads.d_b2b_logits;
        if (do_b1) {
            bv.db1_tile = db1_t;
            bv.db1_seat = db1_s;
            bv.db1_bias = c.g(ids.b1_bias);
        }
        if (do_b2b) {
            bv.db2b_tile = db2b_t;
            bv.db2b_seat = db2b_s;
            bv.db2b_bias = c.g(ids.b2b_bias);
        }
        k::launch_v71_belief_bilinear_bwd({B, R}, bv, c.s());
        // Run seat slices + B2a + B3 before B1/B2b tile projections fork aux_stream (slot 0) so
        // deferred detached-critic PMA K/V dW on aux_stream (slot 1) finishes fully overlapped.
        // Tokens 34..38 preserve exact scatter-add order; tokens 0..33 are disjoint from 34..38.
        if (do_b1) {
            c.slice_bwd(B, kSelfSeatToken, kSeatTokens, R, db1_s, ids.b1_seat_w);
        }
        if (do_b2b) {
            c.slice_bwd(B, kSelfSeatToken + 1, 3, R, db2b_s, ids.b2b_seat_w);
        }
    }
    if (grads.d_b2a_logits != kN) {
        c.bias(grads.d_b2a_logits, ids.b2a_b, B * 3, 1);
        c.slice_bwd(B, kSelfSeatToken + 1, 3, 1, grads.d_b2a_logits, ids.b2a_w);
    }
    if (grads.d_b3_hl != kN || grads.d_b3_cls != kN) {
        const int HB = cfg.hl_gauss_bins, BO = cfg.b3_outcome_classes;
        bool has_b3 = false;
        if (grads.d_b3_hl != kN) {
            c.bias(grads.d_b3_hl, ids.b3_hl_b, B, HB);
            c.flin(B, HB, 256, grads.d_b3_hl, ws.b3_act, ids.b3_hl_w, ws.dx_tmp0, false);
            has_b3 = true;
        }
        if (grads.d_b3_cls != kN) {
            c.bias(grads.d_b3_cls, ids.b3_cls_b, B, BO);
            c.flin(B, BO, 256, grads.d_b3_cls, ws.b3_act, ids.b3_cls_w, ws.dx_tmp0, has_b3);
        }
        c.gelu(B, 256, ws.b3_pre, ws.dx_tmp0, ws.dx_tmp1, ids.b3_in_b);
        c.hlin(B, 256, 2 * W, ws.dx_tmp1, ws.b3_in, ids.b3_in_w, ws.dx_tmp0, false);
        detail::v71_scatter_add_b3_pair(ws.dx_tmp0, ws.d_enc_h, B, W, c.s());
    }
    if (do_b1 || do_b2b) {
        const int bm = B * kTileFaces;
        const PM tm = (R > 1) ? c.head_prec : PM::Fp32;
        const bool dual = c.has_aux();
        // Gather enc_final[0..33] once and scatter-add once for B1 + B2b tile projections.
        detail::v71_gather_token_slice(ws.enc_final, ws.dx_tmp0, B, 0, kTileFaces, W, c.s());
        if (dual) {
            c.fork_aux(0);
        }
        if (do_b1) {
            c.dw(tm, bm, R, W, db1_t, ws.dx_tmp0, ids.b1_tile_w, false, dual);
        }
        if (do_b2b) {
            c.dw(tm, bm, R, W, db2b_t, ws.dx_tmp0, ids.b2b_tile_w, false, dual);
        }
        if (dual) {
            c.mark_aux_free(0);
        }
        if (do_b1) {
            c.dx(tm, bm, R, W, db1_t, ids.b1_tile_w, ws.dx_tmp1, false);
        }
        if (do_b2b) {
            c.dx(tm, bm, R, W, db2b_t, ids.b2b_tile_w, ws.dx_tmp1, do_b1);
        }
        detail::v71_scatter_add_token_slice(ws.dx_tmp1, ws.d_enc_h, B, 0, kTileFaces, W, c.s());
        if (dual) {
            c.join_aux(0);
        }
    }
}

void backward_encoder_range_generic(
    const BwdCtx& c,
    const V71ForwardInputs& in,
    V71EncBwdRange range
) {
    const V71ModelConfig& cfg = c.p().config();
    const V71ParamIds& ids = c.p().ids();
    const PM pr = c.p().precision();
    const int B = in.batch, BT = B * kTokenCount, W = cfg.width, H = cfg.heads;
    const int HD = cfg.head_dim(), F = cfg.ff, Q_ar = cfg.attnres_queries();
    const auto bt_sz = static_cast<std::size_t>(BT);
    const std::size_t bt_w = bt_sz * static_cast<std::size_t>(W);
    const auto& ws = c.ws();
    auto dv_at = [&](int idx) {
        return ws.dv_bank + static_cast<std::size_t>(idx) * bt_w;
    };
    auto rms_sub = [&](const float* x, int g_id, const float* rs, const float* dy, int s_idx) {
        const auto su = static_cast<std::size_t>(s_idx);
        c.rms(BT, x, g_id, rs, dy, ws.dy_sub_bank + su * bt_w, ws.mean_da_bank + su * bt_sz);
    };
    if (range.run_final_norm) {
        rms_sub(
            ws.enc_pre_final,
            ids.final_norm,
            ws.enc_final_rstd,
            ws.d_enc_h,
            cfg.sublayer_count()
        );
    }
    const bool h100_tf32_ar = c.h100_tf32 && (W <= 512) && ((W & 3) == 0) && (Q_ar <= 17);
    auto pull_postnorm = [&](int src_k,
                             const float* x_post,
                             int g_id,
                             const float* rstd_post,
                             float* dx_out) {
        if (h100_tf32_ar) {
            const int q0 = (src_k > 0) ? src_k : 1;
            const int ndq = Q_ar - q0;
            const k::SublayerAttnResConfig ar_cfg{BT, W, Q_ar, Q_ar, cfg.rms_eps};
            const k::AttnResPullPostNormF32H100Views pv{
                ws.v_bank,
                c.w(ids.attnres_q),
                ws.dy_sub_bank,
                ws.alpha_bank,
                ws.mean_da_bank,
                x_post,
                (g_id >= 0) ? c.w(g_id) : kN,
                rstd_post,
                dx_out,
                (g_id >= 0) ? c.g(g_id) : kN,
                (ndq > 0) ? ws.dv_bank : kN,
                src_k,
                true
            };
            if (!k::try_launch_v71_attnres_pull_postnorm_bwd_f32_h100(ar_cfg, pv, Q_ar, c.s())) {
                throw std::runtime_error(
                    "V71PolicyTrainer::backward h100_tf32 attnres_pull_postnorm_bwd failed"
                );
            }
            if (ndq > 0) {
                const k::AttnResDqF32H100Views dqv{
                    ws.dv_bank,
                    ws.v_bank + static_cast<std::size_t>(src_k) * bt_w,
                    c.g(ids.attnres_q) + static_cast<std::size_t>(q0) * static_cast<std::size_t>(W),
                    ndq
                };
                if (!k::try_launch_v71_attnres_dq_f32_h100(ar_cfg, dqv, c.s())) {
                    throw std::runtime_error(
                        "V71PolicyTrainer::backward h100_tf32 attnres_dq_f32 failed"
                    );
                }
            }
            return;
        }
        const float* aq = c.w(ids.attnres_q);
        float* daq = c.g(ids.attnres_q);
        k::SublayerAttnResBwdViews
            pv{ws.v_bank, aq, ws.dy_sub_bank, ws.alpha_bank, ws.rstd_bank, ws.dv_bank, daq};
        pv.src_index = src_k;
        pv.max_sources = Q_ar;
        pv.mean_da_bank = ws.mean_da_bank;
        k::launch_v71_sublayer_attnres_pull_bwd({BT, W, Q_ar, Q_ar, cfg.rms_eps}, pv, c.s());
        c.rms(BT, x_post, g_id, rstd_post, dv_at(src_k), dx_out);
    };
    const int l_hi =
        (range.block_hi < 0 || range.block_hi >= cfg.depth) ? (cfg.depth - 1) : range.block_hi;
    const int l_lo = std::max(0, range.block_lo);
    const bool dual_f32 = c.has_aux_f32();
    bool qkv_dw_pending = false;
    for (int l = l_hi; l >= l_lo; --l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& b_ids = ids.blocks[lu];
        const auto& ba = ws.blocks[lu];
        const int s_ff = 2 * l + 1, s_attn = 2 * l;

        if (range.run_ffn) {
            pull_postnorm(s_ff + 1, ba.ff_out_pre, b_ids.post_ff_norm, ba.ff_post_rstd, ws.dx_tmp0);
            if (dual_f32) {
                c.fork_aux(0);
                c.dw(pr, BT, W, F, ws.dx_tmp0, ba.ff_act, b_ids.ff2_w, false, true);
                c.mark_aux_free(0);
                if (!k::try_launch_v71_ff2_dx_dgelu_dbias_tf32_h100(
                        {BT,
                         F,
                         W,
                         ws.dx_tmp0,
                         c.w(b_ids.ff2_w),
                         ba.ff_pre,
                         ws.dff_tmp,
                         c.g(b_ids.ff0_b),
                         c.b.cublas->workspace(),
                         c.b.cublas->workspace_bytes(),
                         true},
                        c.s()
                    )) {
                    c.dx(pr, BT, W, F, ws.dx_tmp0, b_ids.ff2_w, ws.dff_tmp, false, true);
                    c.gelu(BT, F, ba.ff_pre, ws.dff_tmp, ws.dff_tmp, b_ids.ff0_b, true);
                }
                c.join_aux(0);

                c.fork_aux(0);
                c.dw(pr, BT, F, W, ws.dff_tmp, ba.ln_ff, b_ids.ff0_w, false, true);
                c.mark_aux_free(0);
                c.dx(pr, BT, F, W, ws.dff_tmp, b_ids.ff0_w, ws.dx_tmp0, false, true);
                rms_sub(ba.x_ff_in, b_ids.norm_ff, ba.ln_ff_rstd, ws.dx_tmp0, s_ff);
                if (range.run_attn) {
                    pull_postnorm(
                        s_attn + 1,
                        ba.attn_out_pre,
                        b_ids.post_attn_norm,
                        ba.attn_post_rstd,
                        ws.dx_tmp0
                    );
                }
                c.join_aux(0);
            } else {
                c.lin_bwd(BT, W, F, ws.dx_tmp0, ba.ff_act, b_ids.ff2_w, ws.dff_tmp, c.g4_bf16);
                c.gelu(BT, F, ba.ff_pre, ws.dff_tmp, ws.dff_tmp, b_ids.ff0_b, true);
                c.lin_bwd(BT, F, W, ws.dff_tmp, ba.ln_ff, b_ids.ff0_w, ws.dx_tmp0, c.g4_bf16);
                rms_sub(ba.x_ff_in, b_ids.norm_ff, ba.ln_ff_rstd, ws.dx_tmp0, s_ff);
            }
        }
        if (!range.run_attn) {
            continue;
        }
        if (dual_f32) {
            if (!range.run_ffn) {
                pull_postnorm(
                    s_attn + 1,
                    ba.attn_out_pre,
                    b_ids.post_attn_norm,
                    ba.attn_post_rstd,
                    ws.dx_tmp0
                );
            }
            c.fork_aux(1);
            c.dw(pr, BT, W, W, ws.dx_tmp0, ba.attn_gated, b_ids.attn_out_w, false, true);
            c.mark_aux_free(1);
            c.dx(pr, BT, W, W, ws.dx_tmp0, b_ids.attn_out_w, ws.dx_tmp1, false, true);
            if (qkv_dw_pending) {
                c.join_aux(2);
                qkv_dw_pending = false;
            }
        } else {
            pull_postnorm(
                s_attn + 1,
                ba.attn_out_pre,
                b_ids.post_attn_norm,
                ba.attn_post_rstd,
                ws.dx_tmp0
            );
            c.lin_bwd(BT, W, W, ws.dx_tmp0, ba.attn_gated, b_ids.attn_out_w, ws.dx_tmp1, c.g4_bf16);
        }
        const k::AttnG1Config acfg{B, kTokenCount, H, HD, false};
        const float *qn = c.w(b_ids.q_norm), *kn = c.w(b_ids.k_norm);
        float *dqn = c.g(b_ids.q_norm), *dkn = c.g(b_ids.k_norm);
        bool fused_tf32_qk = false;
        if (c.h100_tf32) {
            const k::AttnG1FusedQkTf32Config fq_cfg{B, kTokenCount, H, HD, cfg.rms_eps, false};
            const k::AttnG1FusedQkTf32BwdViews fq_v{
                ba.qgkv,
                qn,
                kn,
                ba.q_rstd,
                ba.k_rstd,
                ba.attn_raw,
                ba.attn_lse,
                ws.dx_tmp1,
                ws.dqgkv,
                dqn,
                dkn
            };
            fused_tf32_qk = k::try_launch_v71_attn_g1_fused_qk_bwd_tf32_h100(fq_cfg, fq_v, c.s());
        }
        if (!fused_tf32_qk) {
            if (c.g4_bf16) {
                k::launch_v71_attn_g1_bwd_tc_g4(acfg, mk_av<k::AttnG1TcG4BwdViews>(ba, ws), c.s());
            } else {
                const auto av = mk_av<k::AttnG1BwdViews>(ba, ws);
                if (!c.h100_tf32 || !k::try_launch_v71_attn_g1_bwd_tf32_h100(acfg, av, c.s())) {
                    k::launch_v71_attn_g1_bwd(acfg, av, c.s());
                }
            }
            const k::QkRmsNormBwdViews qkv{
                ba.qgkv,
                qn,
                kn,
                ba.q_rstd,
                ba.k_rstd,
                ws.dq_norm,
                ws.dk_norm,
                ws.dqgkv,
                dqn,
                dkn
            };
            const k::QkRmsNormConfig qk_cfg{BT, H, HD, 4 * W, cfg.rms_eps};
            if (!c.h100_tf32 || !k::try_launch_v71_qk_rmsnorm_bwd_f32_h100(qk_cfg, qkv, c.s())) {
                k::launch_v71_qk_rmsnorm_bwd(qk_cfg, qkv, c.s());
            }
        }
        if (dual_f32) {
            c.join_aux(1);
            c.fork_aux(2);
            c.dw(pr, BT, 4 * W, W, ws.dqgkv, ba.ln_attn, b_ids.qgkv_w, false, true);
            c.mark_aux_free(2);
            qkv_dw_pending = true;
            c.dx(pr, BT, 4 * W, W, ws.dqgkv, b_ids.qgkv_w, ws.dx_tmp0, false, true);
        } else {
            c.lin_bwd(BT, 4 * W, W, ws.dqgkv, ba.ln_attn, b_ids.qgkv_w, ws.dx_tmp0, false);
        }
        rms_sub(ba.x_attn_in, b_ids.norm_attn, ba.ln_attn_rstd, ws.dx_tmp0, s_attn);
    }
    if (qkv_dw_pending) {
        c.join_aux(2);
        qkv_dw_pending = false;
    }
    if (range.run_stem) {
        pull_postnorm(0, ws.stem_pre_norm, ids.stem_norm, ws.stem_rstd, ws.dx_tmp0);
        detail::v71_roles_bwd_accum(ws.dx_tmp0, c.g(ids.roles), B, kTokenCount, W, c.s());
        c.bias(ws.dx_tmp0, ids.feat_b, BT, W);
        c.dw(pr, BT, W, cfg.token_width, ws.dx_tmp0, in.tokens_f32, ids.feat_w, c.g4_bf16);
    }
}

}  // namespace

bool V71PolicyTrainer::backward_heads(
    const V71PolicyParams& params,
    V71TrainWorkspace& ws,
    V71OptimState& optim,
    const V71ForwardInputs& in,
    const V71BackwardGrads& grads,
    cudaStream_t stream
) {
    if (in.batch <= 0) {
        return false;
    }
    if (params.precision() != ws.precision) {
        throw std::invalid_argument("V71PolicyTrainer::backward precision mismatch");
    }
    const V71ModelConfig& cfg = params.config();
    const hydra3::DeviceProfile& dev_prof = hydra3::query_device_profile();
    const bool is_h100 = dev_prof.is_h100;
    const bool g4_bf16 = (params.precision() == PrecisionMode::Bf16Sr) && dev_prof.is_g4;
    const bool g4_w3 = g4_bf16 && ((cfg.width % 8) == 0) && ((cfg.ff % 8) == 0) &&
        (ws.v_bank_bf16 != nullptr) && (ws.dy_sub_bank_bf16 != nullptr) && !ws.blocks.empty() &&
        (ws.blocks[0].ln_attn_bf16 != nullptr);
    const bool g4_w5 = g4_w3 && (cfg.head_dim() == 64) && (ws.enc_pre_final_bf16 != nullptr) &&
        (ws.dx_tmp0_bf16 != nullptr) && (ws.blocks[0].x_attn_in_bf16 != nullptr) &&
        (ws.blocks[0].x_ff_in_bf16 != nullptr) && (ws.blocks[0].qgkv_bf16 != nullptr);

    const int eff_cap = std::max(in.cand_cap, in.total_cands);
    const bool run_scorer =
        !cfg.is_priv_critic && in.desc_i8 != nullptr && grads.d_logits != nullptr && eff_cap > 0;
    const bool run_critic = (grads.d_value_4c != nullptr || grads.d_value_hl != nullptr);
    const bool run_belief = !cfg.is_priv_critic && cfg.enable_belief_heads &&
        (grads.d_b1_logits != nullptr || grads.d_b2a_logits != nullptr ||
         grads.d_b2b_logits != nullptr || grads.d_b3_hl != nullptr || grads.d_b3_cls != nullptr);
    const bool will_run_enc = run_scorer || (run_critic && !grads.detach_critic_enc) || run_belief;

    if (grads.zero_grad_first) {
        const bool use_dw_overwrite = is_h100 && g4_w5 && will_run_enc &&
            (ws.h100_enc_strip_active == 0) && (params.precision() == PrecisionMode::Bf16Sr);
        if (use_dw_overwrite) {
            optim.zero_grad_non_gemm(stream);
            ws.h100_dw_overwrite_active = true;
        } else {
            optim.zero_grad(stream);
            ws.h100_dw_overwrite_active = false;
        }
    } else {
        ws.h100_dw_overwrite_active = false;
    }

    if (ws.d_enc_h_prezeroed && aux_stream_ != nullptr && ev_dw_free_[3] != nullptr) {
        cuda_check(
            cudaStreamWaitEvent(stream, ev_dw_free_[3], 0U),
            "V71PolicyTrainer::backward wait prezeroed d_enc_h"
        );
        ws.d_enc_h_prezeroed = false;
    } else {
        ws.d_enc_h_prezeroed = false;
        const std::size_t enc_elems = static_cast<std::size_t>(in.batch) *
            static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(cfg.width);
        cuda_check(
            cudaMemsetAsync(ws.d_enc_h, 0, enc_elems * sizeof(float), stream),
            "V71PolicyTrainer::backward zero d_enc_h"
        );
    }

    const bool h100_tf32 = is_h100 && (params.precision() == PrecisionMode::Tf32);
    const PrecisionMode head_prec =
        (g4_bf16 || h100_tf32) ? PrecisionMode::Tf32 : PrecisionMode::Fp32;
    auto* acb = aux_cublas_.get();
    const detail::V71EncBwdW3Ctx
        w3{&cublas_, acb, &params, &ws, &optim, stream, aux_stream_, ev_dy_ready_, ev_dw_free_};
    const BwdCtx ctx{w3, g4_bf16, h100_tf32, head_prec};
    bool has_enc_grad = false;

    if (run_scorer) {
        backward_scorer(ctx, in, grads.d_logits);
        has_enc_grad = true;
    }
    bool crit_dw_pending = false;
    if (run_critic) {
        crit_dw_pending = backward_critic(ctx, in, grads, run_belief);
        if (!grads.detach_critic_enc) {
            has_enc_grad = true;
        }
    }
    if (run_belief) {
        backward_belief(ctx, in, grads);
        has_enc_grad = true;
    }
    if (crit_dw_pending) {
        ctx.join_aux(1);
    }
    return has_enc_grad;
}

void V71PolicyTrainer::backward_encoder_range(
    const V71PolicyParams& params,
    V71TrainWorkspace& ws,
    V71OptimState& optim,
    const V71ForwardInputs& in,
    V71EncBwdRange range,
    cudaStream_t stream
) {
    if (in.batch <= 0) {
        return;
    }
    if (params.precision() != ws.precision) {
        throw std::invalid_argument("V71PolicyTrainer::backward precision mismatch");
    }
    const V71ModelConfig& cfg = params.config();
    const hydra3::DeviceProfile& dev_prof = hydra3::query_device_profile();
    const bool g4_bf16 = (params.precision() == PrecisionMode::Bf16Sr) && dev_prof.is_g4;
    const bool h100_tf32 = dev_prof.is_h100 && (params.precision() == PrecisionMode::Tf32);
    const PrecisionMode head_prec =
        (g4_bf16 || h100_tf32) ? PrecisionMode::Tf32 : PrecisionMode::Fp32;
    auto* acb = aux_cublas_.get();
    const detail::V71EncBwdW3Ctx
        w3{&cublas_, acb, &params, &ws, &optim, stream, aux_stream_, ev_dy_ready_, ev_dw_free_};
    const bool g4_w3 = g4_bf16 && ((cfg.width % 8) == 0) && ((cfg.ff % 8) == 0) &&
        (ws.v_bank_bf16 != nullptr) && (ws.dy_sub_bank_bf16 != nullptr) && !ws.blocks.empty() &&
        (ws.blocks[0].ln_attn_bf16 != nullptr);
    if (g4_w3) {
        detail::v71_backward_encoder_w3_g4_range(w3, in, range);
    } else {
        const BwdCtx ctx{w3, g4_bf16, h100_tf32, head_prec};
        backward_encoder_range_generic(ctx, in, range);
    }
}

void V71PolicyTrainer::backward(
    const V71PolicyParams& params,
    V71TrainWorkspace& ws,
    V71OptimState& optim,
    const V71ForwardInputs& in,
    const V71BackwardGrads& grads,
    cudaStream_t stream
) {
    if (backward_heads(params, ws, optim, in, grads, stream)) {
        backward_encoder_range(params, ws, optim, in, V71EncBwdRange{-1, 0, true, true}, stream);
    }
}

}  // namespace hydra3::v71
