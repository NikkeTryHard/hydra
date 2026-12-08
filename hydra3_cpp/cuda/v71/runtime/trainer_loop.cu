#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

#include "detail/v71_trainer_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/arch/g4_opt.cuh"
#include "hydra3/v71/arch/h100_ffn_evt.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71 {

namespace detail {

void v71_linear_bwd_dx(const V71BwdLinearArgs& a, cudaStream_t s) {
    if (a.m <= 0 || a.n <= 0 || a.k <= 0) {
        return;
    }
    const bool bf16 = (a.mode == PrecisionMode::Bf16Sr) && (a.w_bf16 != nullptr) &&
        (a.bf16_a != nullptr) && ((a.n % 8) == 0) && ((a.k % 8) == 0);
    if (bf16) {
        if (!a.dy_already_bf16) {
            const auto n_dy = static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.n);
            kernels::launch_v71_cast_f32_to_bf16(a.dy, a.bf16_a, n_dy, false, 0ULL, 0U, s);
        }
        constexpr auto kDt = GemmDtype::BF16_OUT_FP32;
        constexpr auto kEp = GemmEpilogue::Default;
        const GemmKey key{a.m, a.k, a.n, kDt, false, false, kEp, a.accumulate};
        a.cublas->gemm(key, a.bf16_a, a.w_bf16, a.out_f32, nullptr, nullptr, s);
        return;
    }
    if (a.mode == PrecisionMode::Tf32) {
        a.cublas->linear_bwd_dx_tf32(a.m, a.n, a.k, a.dy, a.x_or_w_f32, a.out_f32, a.accumulate, s);
    } else {
        a.cublas->linear_bwd_dx_fp32(a.m, a.n, a.k, a.dy, a.x_or_w_f32, a.out_f32, a.accumulate, s);
    }
}

void v71_linear_bwd_dw(const V71BwdLinearArgs& a, cudaStream_t s) {
    if (a.m <= 0 || a.n <= 0 || a.k <= 0) {
        return;
    }
    const bool has_x_bf16 = (a.x_bf16 != nullptr) || (a.bf16_b != nullptr);
    const bool bf16 = (a.mode == PrecisionMode::Bf16Sr) && (a.bf16_a != nullptr) && has_x_bf16 &&
        ((a.n % 8) == 0) && ((a.k % 8) == 0);
    if (bf16) {
        if (!a.dy_already_bf16) {
            const auto n_dy = static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.n);
            kernels::launch_v71_cast_f32_to_bf16(a.dy, a.bf16_a, n_dy, false, 0ULL, 0U, s);
        }
        const __nv_bfloat16* x_ptr = a.x_bf16;
        if (x_ptr == nullptr) {
            const auto n_x = static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.k);
            kernels::launch_v71_cast_f32_to_bf16(a.x_or_w_f32, a.bf16_b, n_x, false, 0ULL, 0U, s);
            x_ptr = a.bf16_b;
        }
        a.cublas
            ->linear_bwd_dw_bf16_f32(a.m, a.n, a.k, a.bf16_a, x_ptr, a.out_f32, a.accumulate, s);
        return;
    }
    if (a.mode == PrecisionMode::Tf32) {
        a.cublas->linear_bwd_dw_tf32(a.m, a.n, a.k, a.dy, a.x_or_w_f32, a.out_f32, a.accumulate, s);
    } else {
        a.cublas->linear_bwd_dw_fp32(a.m, a.n, a.k, a.dy, a.x_or_w_f32, a.out_f32, a.accumulate, s);
    }
}

void v71_backward_encoder_w3_g4_range(
    const V71EncBwdW3Ctx& ctx,
    const V71ForwardInputs& in,
    V71EncBwdRange range
) {
    const V71PolicyParams& p = *ctx.params;
    const V71ModelConfig& cfg = p.config();
    const V71ParamIds& ids = p.ids();
    V71TrainWorkspace& ws = *ctx.ws;
    V71OptimState& opt = *ctx.opt;
    cudaStream_t s = ctx.stream;
    const bool is_h100 = hydra3::query_device_profile().is_h100;
    const int B = in.batch, W = cfg.width, H = cfg.heads;
    const int HD = cfg.head_dim(), F = cfg.ff, Q_ar = cfg.attnres_queries();
    const int strip = ws.h100_enc_strip_active;
    const bool use_strip = (strip > 0) && (strip < B) && ((B % strip) == 0);
    const int num_strips = use_strip ? (B / strip) : 1;
    const int B_s = use_strip ? strip : B;
    const int BT_s = B_s * kTokenCount;
    const auto bt_s_sz = static_cast<std::size_t>(BT_s), w_sz = static_cast<std::size_t>(W);
    const std::size_t bt_w_s = bt_s_sz * w_sz;
    const std::size_t bt_q_s = bt_s_sz * static_cast<std::size_t>(Q_ar);
    using Bf16 = __nv_bfloat16;
    constexpr std::nullptr_t kN = nullptr;
    const bool use_dual = (ctx.aux_cublas != kN) && (ctx.aux_stream != kN) &&
        (ctx.ev_dy_ready != kN) && (ctx.ev_dw_free != kN) && (ws.bf16_dy_alt != kN);
    const bool use_coeff_gemm = (ws.ar_coeff_bf16 != kN) && (W <= 512);
    const cudaEvent_t* ev_cr = (ctx.ev_dy_ready != kN) ? (ctx.ev_dy_ready + 2) : kN;
    const cudaEvent_t* ev_cf = (ctx.ev_dw_free != kN) ? (ctx.ev_dw_free + 2) : kN;
    const bool use_async_dq = use_coeff_gemm && use_dual && (ws.ar_coeff_bf16_alt != kN) &&
        (ev_cr != kN) && (ev_cf != kN) && (ev_cr[0] != kN) && (ev_cr[1] != kN) &&
        (ev_cf[0] != kN) && (ev_cf[1] != kN);
    const bool g4_w5 = (HD == 64) && (ws.enc_pre_final_bf16 != kN) && (ws.dx_tmp0_bf16 != kN) &&
        !ws.blocks.empty() && (ws.blocks[0].x_attn_in_bf16 != kN) &&
        (ws.blocks[0].x_ff_in_bf16 != kN) && (ws.blocks[0].qgkv_bf16 != kN);
    const bool dw_overwrite = ws.h100_dw_overwrite_active && !use_strip;
    const bool h100_ar_fast =
        is_h100 && g4_w5 && !use_strip && (W <= 512) && (Q_ar <= 17) && (ws.ar_coeff_bf16 != kN);
    auto w = [&](int id) noexcept {
        return p.f32_ptr(id);
    };
    auto g = [&](int id) noexcept {
        return opt.grad_ptr(p, id);
    };
    auto off_p = [](auto* ptr, std::size_t off) noexcept {
        return (ptr != kN) ? (ptr + off) : kN;
    };
    Bf16* dy_buf[2]{ws.bf16_a, use_dual ? ws.bf16_dy_alt : ws.bf16_a};
    Bf16* coeff_buf[2]{ws.ar_coeff_bf16, use_async_dq ? ws.ar_coeff_bf16_alt : ws.ar_coeff_bf16};
    bool slot_busy[2]{false, false}, coeff_busy[2]{false, false};
    int cur_slot = 0, c_slot = 0;

    auto wait_ev = [&](bool& busy, cudaEvent_t ev) {
        if (busy) {
            cuda_check(cudaStreamWaitEvent(s, ev, 0U), "v71 bwd wait aux_free");
            busy = false;
        }
    };
    auto take_slot = [&]() {
        const int slot = cur_slot;
        cur_slot ^= 1;
        if (use_dual) {
            wait_ev(slot_busy[slot], ctx.ev_dw_free[slot]);
        }
        return slot;
    };
    constexpr auto kBf = PrecisionMode::Bf16Sr;
    auto run_dw = [&](CublasLtContext* cb,
                      cudaStream_t st,
                      int r,
                      int n,
                      int k,
                      const float* x_fb,
                      const Bf16* x_bf,
                      int id,
                      Bf16* dy_bf,
                      bool accumulate) {
        auto* bb = (x_bf == kN) ? ws.bf16_b : kN;
        v71_linear_bwd_dw(
            {cb, kBf, r, n, k, kN, x_fb, kN, x_bf, g(id), dy_bf, bb, accumulate, true},
            st
        );
    };
    auto enc_lin = [&](int n,
                       int k,
                       int sl,
                       const Bf16* x_bf,
                       const float* x_fb,
                       int id,
                       float* dx,
                       Bf16* dx_bf = nullptr) {
        Bf16* dy_bf = dy_buf[sl];
        const bool acc_dw = !dw_overwrite;
        auto run_dx = [&]() {
            if (dx_bf != kN) {
                ctx.cublas->linear_bwd_dx_bf16(BT_s, n, k, dy_bf, p.bf16_ptr(id), dx_bf, false, s);
                return;
            }
            const auto* wb = p.bf16_ptr(id);
            v71_linear_bwd_dx(
                {ctx.cublas, kBf, BT_s, n, k, kN, w(id), wb, kN, dx, dy_bf, kN, false, true},
                s
            );
        };
        if (use_dual && x_bf != nullptr) {
            cuda_check(cudaEventRecord(ctx.ev_dy_ready[sl], s), "v71 bwd rec dy_ready");
            run_dx();
            cuda_check(cudaStreamWaitEvent(ctx.aux_stream, ctx.ev_dy_ready[sl], 0U), "aux wait dy");
            run_dw(ctx.aux_cublas, ctx.aux_stream, BT_s, n, k, nullptr, x_bf, id, dy_bf, acc_dw);
            cuda_check(cudaEventRecord(ctx.ev_dw_free[sl], ctx.aux_stream), "v71 bwd rec dw_free");
            slot_busy[sl] = true;
        } else {
            run_dw(ctx.cublas, s, BT_s, n, k, x_fb, x_bf, id, dy_bf, acc_dw);
            run_dx();
        }
    };

    const kernels::SublayerAttnResConfig pull_cfg{BT_s, W, Q_ar, Q_ar, cfg.rms_eps};
    const kernels::AttnG1Config acfg{B_s, kTokenCount, H, HD, false};
    const kernels::QkRmsNormConfig qk_cfg{BT_s, H, HD, 4 * W, cfg.rms_eps};
    float* dx0_f = g4_w5 ? nullptr : ws.dx_tmp0;
    Bf16* dx0_b = g4_w5 ? ws.dx_tmp0_bf16 : nullptr;

    const int l_hi =
        (range.block_hi < 0 || range.block_hi >= cfg.depth) ? (cfg.depth - 1) : range.block_hi;
    const int l_lo = std::max(0, range.block_lo);
    const int slice_lo = range.run_stem ? 0 : std::clamp(2 * l_lo, 0, Q_ar - 1);

    for (int strip_i = 0; strip_i < num_strips; ++strip_i) {
        const auto su_strip = static_cast<std::size_t>(strip_i);
        const std::size_t off_bt = su_strip * bt_s_sz;
        const std::size_t off_bt_w = off_bt * w_sz;
        const std::size_t bank_w_off = su_strip * (static_cast<std::size_t>(Q_ar) * bt_w_s);
        const std::size_t bank_q_off = su_strip * (static_cast<std::size_t>(Q_ar) * bt_q_s);
        const std::size_t bank_m_off = su_strip * (static_cast<std::size_t>(Q_ar) * bt_s_sz);
        const Bf16* v_bank_bf_s = ws.v_bank_bf16 + bank_w_off;
        Bf16* dy_sub_bf_s = ws.dy_sub_bank_bf16 + bank_w_off;
        const float* alpha_bank_s = ws.alpha_bank + bank_q_off;
        const float* rstd_bank_s = ws.rstd_bank + bank_q_off;
        float* mean_da_bank_s = ws.mean_da_bank + bank_m_off;
        const float* d_enc_h_s = off_p(ws.d_enc_h, off_bt_w);
        const float* enc_pre_s = off_p(ws.enc_pre_final, off_bt_w);
        const Bf16* enc_pre_bf_s = off_p(ws.enc_pre_final_bf16, off_bt_w);
        const float* enc_rstd_s = off_p(ws.enc_final_rstd, off_bt);
        const float* stem_pre_s = off_p(ws.stem_pre_norm, off_bt_w);
        const float* stem_rstd_s = off_p(ws.stem_rstd, off_bt);
        const float* tok_s =
            off_p(in.tokens_f32, off_bt * static_cast<std::size_t>(cfg.token_width));

        if (use_strip) {
            v71_pin_h100_l2_window(
                s,
                dy_sub_bf_s + static_cast<std::size_t>(slice_lo) * bt_w_s,
                static_cast<std::size_t>(Q_ar - slice_lo) * bt_w_s * sizeof(Bf16),
                is_h100
            );
        }

        auto rms_sub = [&](const float* xf,
                           const Bf16* xb,
                           int gid,
                           const float* rs,
                           const float* df,
                           const Bf16* db,
                           int si) {
            const auto su = static_cast<std::size_t>(si);
            auto* dbf = dy_sub_bf_s + su * bt_w_s;
            float* mda = mean_da_bank_s + su * bt_s_sz;
            const float *x_in = (xb != kN) ? kN : xf, *dy_in = (db != kN) ? kN : df;
            const kernels::RmsNormConfig rc{BT_s, W, cfg.rms_eps, false};
            const kernels::RmsNormBf16G4BwdViews
                rv{x_in, w(gid), rs, dy_in, kN, dbf, g(gid), mda, xb, db};
            kernels::launch_v71_rmsnorm_bwd_bf16_g4(rc, rv, s);
        };
        auto pull_post = [&](int sk,
                             const float* xp,
                             const Bf16* xb,
                             int gid,
                             const float* rs,
                             int sl,
                             float* df = nullptr) {
            const int q0 = (sk > 0) ? sk : 1, ndq = Q_ar - q0;
            const bool do_dq = use_coeff_gemm && (ndq > 0), async_dq = do_dq && use_async_dq;
            int cs = 0;
            if (async_dq) {
                cs = c_slot;
                c_slot ^= 1;
                wait_ev(coeff_busy[cs], ev_cf[cs]);
            }
            float* dqb = use_coeff_gemm ? kN : g(ids.attnres_q);
            const float* pxf = (xb != kN) ? kN : xp;
            auto* cbf = use_coeff_gemm ? coeff_buf[cs] : kN;
            const kernels::AttnResPullPostNormBf16G4BwdViews v{
                v_bank_bf_s,
                w(ids.attnres_q),
                dy_sub_bf_s,
                alpha_bank_s,
                h100_ar_fast ? kN : rstd_bank_s,
                mean_da_bank_s,
                dqb,
                sk,
                Q_ar,
                pxf,
                w(gid),
                rs,
                df,
                dy_buf[sl],
                g(gid),
                xb,
                cbf,
                h100_ar_fast
            };
            kernels::launch_v71_attnres_pull_postnorm_bwd_bf16_g4(pull_cfg, v, s);
            if (do_dq) {
                const auto* vbk = v_bank_bf_s + static_cast<std::size_t>(sk) * bt_w_s;
                float* dqd = g(ids.attnres_q) + static_cast<std::size_t>(q0) * w_sz;
                const kernels::AttnResDqBf16G4Views dqv{cbf, vbk, dqd, ndq};
                const kernels::SublayerAttnResConfig dq_cfg{BT_s, W, ndq, Q_ar, cfg.rms_eps};
                if (async_dq) {
                    cuda_check(cudaEventRecord(ev_cr[cs], s), "v71 bwd rec coeff_ready");
                    cuda_check(
                        cudaStreamWaitEvent(ctx.aux_stream, ev_cr[cs], 0U),
                        "aux wait coeff"
                    );
                    kernels::launch_v71_attnres_dq_bf16_g4(dq_cfg, dqv, ctx.aux_stream);
                    cuda_check(
                        cudaEventRecord(ev_cf[cs], ctx.aux_stream),
                        "v71 bwd rec coeff_free"
                    );
                    coeff_busy[cs] = true;
                } else {
                    kernels::launch_v71_attnres_dq_bf16_g4(dq_cfg, dqv, s);
                }
            }
        };

        if (range.run_final_norm) {
            const Bf16* epf_b = g4_w5 ? enc_pre_bf_s : nullptr;
            const int sc = cfg.sublayer_count();
            rms_sub(enc_pre_s, epf_b, ids.final_norm, enc_rstd_s, d_enc_h_s, nullptr, sc);
        }

        for (int l = l_hi; l >= l_lo; --l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& b_ids = ids.blocks[lu];
            const V71BlockActs ba = v71_slice_block_acts(ws.blocks[lu], strip_i, B_s, W, H, F);
            const int s_ff = 2 * l + 1, s_attn = 2 * l;
            const bool g4_w4 = (HD == 64) && (ba.qgkv_bf16 != nullptr);

            if (range.run_ffn) {
                const int s0 = take_slot();
                auto* ffp_bf = g4_w4 ? ba.ff_out_pre_bf16 : nullptr;
                float* dff_f = g4_w4 ? nullptr : ws.dff_tmp;
                auto* dff_b = g4_w4 ? ws.dff_tmp_bf16 : nullptr;
                pull_post(s_ff + 1, ba.ff_out_pre, ffp_bf, b_ids.post_ff_norm, ba.ff_post_rstd, s0);
                bool used_ff2_evt = false;
                int s1 = -1;
                if (g4_w4 && is_h100 && ba.h100_ff_pre_has_bias && (dy_buf[0] != dy_buf[1])) {
                    s1 = take_slot();
                    const bool dual_ff2 = use_dual && (ba.ff_act_bf16 != nullptr);
                    if (dual_ff2) {
                        cuda_check(
                            cudaEventRecord(ctx.ev_dy_ready[s0], s),
                            "v71 bwd rec ff2 dy_ready"
                        );
                    }
                    const kernels::H100Ff2DgeluEvtArgs ff2_args{
                        BT_s,
                        F,
                        W,
                        dy_buf[s0],
                        p.bf16_ptr(b_ids.ff2_w),
                        ba.ff_pre_bf16,
                        dy_buf[s1],
                        g(b_ids.ff0_b),
                        ctx.cublas->workspace(),
                        ctx.cublas->workspace_bytes(),
                        true
                    };
                    used_ff2_evt = kernels::try_launch_v71_ff2_dx_dgelu_dbias_h100(ff2_args, s);
                    if (used_ff2_evt) {
                        const bool acc_dw = !dw_overwrite;
                        if (dual_ff2) {
                            cuda_check(
                                cudaStreamWaitEvent(ctx.aux_stream, ctx.ev_dy_ready[s0], 0U),
                                "aux wait ff2 dy"
                            );
                            run_dw(
                                ctx.aux_cublas,
                                ctx.aux_stream,
                                BT_s,
                                W,
                                F,
                                nullptr,
                                ba.ff_act_bf16,
                                b_ids.ff2_w,
                                dy_buf[s0],
                                acc_dw
                            );
                            cuda_check(
                                cudaEventRecord(ctx.ev_dw_free[s0], ctx.aux_stream),
                                "v71 bwd rec ff2 dw_free"
                            );
                            slot_busy[s0] = true;
                        } else {
                            run_dw(
                                ctx.cublas,
                                s,
                                BT_s,
                                W,
                                F,
                                ba.ff_act,
                                ba.ff_act_bf16,
                                b_ids.ff2_w,
                                dy_buf[s0],
                                acc_dw
                            );
                        }
                    }
                }
                if (!used_ff2_evt) {
                    enc_lin(W, F, s0, ba.ff_act_bf16, ba.ff_act, b_ids.ff2_w, dff_f, dff_b);
                    if (s1 < 0) {
                        s1 = take_slot();
                    }
                    const bool need_bias = g4_w4 && !ba.h100_ff_pre_has_bias;
                    const float* fpre_f = g4_w4 ? kN : ba.ff_pre;
                    const float* fb = need_bias ? w(b_ids.ff0_b) : kN;
                    const Bf16* fpre_b = g4_w4 ? ba.ff_pre_bf16 : kN;
                    const kernels::GeluBf16G4Views gv{
                        fpre_f,
                        fb,
                        kN,
                        dy_buf[s1],
                        kN,
                        dff_f,
                        g(b_ids.ff0_b),
                        fpre_b,
                        kN,
                        dff_b
                    };
                    kernels::launch_v71_gelu_erff_bwd_bf16_g4({BT_s, F, need_bias}, gv, s);
                }
                enc_lin(F, W, s1, ba.ln_ff_bf16, ba.ln_ff, b_ids.ff0_w, dx0_f, dx0_b);
                const Bf16* xff_b = g4_w5 ? ba.x_ff_in_bf16 : kN;
                rms_sub(ba.x_ff_in, xff_b, b_ids.norm_ff, ba.ln_ff_rstd, dx0_f, dx0_b, s_ff);
            }

            if (range.run_attn) {
                const int s2 = take_slot();
                auto* atp_bf = g4_w4 ? ba.attn_out_pre_bf16 : kN;
                float* dx1_f = g4_w4 ? kN : ws.dx_tmp1;
                auto* dx1_b = g4_w4 ? ws.dx_tmp1_bf16 : kN;
                pull_post(
                    s_attn + 1,
                    ba.attn_out_pre,
                    atp_bf,
                    b_ids.post_attn_norm,
                    ba.attn_post_rstd,
                    s2
                );
                const auto* ag_bf = (HD == 64) ? ba.attn_gated_bf16 : kN;
                enc_lin(W, W, s2, ag_bf, ba.attn_gated, b_ids.attn_out_w, dx1_f, dx1_b);
                const int s3_pre = g4_w4 ? take_slot() : -1;
                const float *qw = w(b_ids.q_norm), *kw = w(b_ids.k_norm);
                float *dqg = g(b_ids.q_norm), *dkg = g(b_ids.k_norm);
                bool fused_qk_bwd = false;
                if (g4_w4 && is_h100) {
                    const kernels::AttnG1FusedQkConfig
                        fq_cfg{B_s, kTokenCount, H, HD, 0.125F, cfg.rms_eps, false};
                    const kernels::AttnG1FusedQkBwdViews fq_v{
                        ba.qgkv_bf16,
                        h100_attn_store_raw() ? ba.attn_raw_bf16 : nullptr,
                        dx1_b,
                        qw,
                        kw,
                        ba.q_rstd,
                        ba.k_rstd,
                        ba.attn_lse,
                        dy_buf[s3_pre],
                        dqg,
                        dkg,
                        (is_h100 && !use_strip) ? ws.attn_work_ctr : nullptr
                    };
                    fused_qk_bwd =
                        kernels::try_launch_v71_attn_g1_fused_qk_bwd_h100(fq_cfg, fq_v, s);
                }
                int s3 = s3_pre;
                if (!fused_qk_bwd) {
                    const bool g4_w6_qk =
                        g4_w4 && (ws.dq_norm_bf16 != kN) && (ws.dk_norm_bf16 != kN);
                    float *dqn = g4_w6_qk ? kN : ws.dq_norm, *dkn = g4_w6_qk ? kN : ws.dk_norm;
                    Bf16 *dqn_b = g4_w6_qk ? ws.dq_norm_bf16 : kN,
                         *dkn_b = g4_w6_qk ? ws.dk_norm_bf16 : kN;
                    const float* ls = ba.attn_lse;
                    const Bf16 *qn = ba.q_norm_bf16, *kn = ba.k_norm_bf16,
                               *qb = g4_w4 ? ba.qgkv_bf16 : kN;
                    kernels::AttnG1TcG4BwdViews av{};
                    if (g4_w4) {
                        const Bf16* rb = ba.attn_raw_bf16;
                        Bf16* dyg = dy_buf[s3_pre];
                        av = {
                            kN,
                            kN,
                            kN,
                            kN,
                            ls,
                            kN,
                            dqn,
                            dkn,
                            kN,
                            qn,
                            kn,
                            qb,
                            rb,
                            dx1_b,
                            dyg,
                            dqn_b,
                            dkn_b
                        };
                    } else {
                        av = {
                            ba.q_norm,
                            ba.k_norm,
                            ba.qgkv,
                            ba.attn_raw,
                            ls,
                            dx1_f,
                            dqn,
                            dkn,
                            ws.dqgkv
                        };
                    }
                    kernels::launch_v71_attn_g1_bwd_tc_g4(acfg, av, s);
                    s3 = g4_w4 ? s3_pre : take_slot();
                    const float *qf = g4_w4 ? kN : ba.qgkv, *gv_in = g4_w4 ? kN : ws.dqgkv;
                    kernels::QkRmsNormBf16G4BwdViews qkv{};
                    qkv = {
                        qf,
                        qw,
                        kw,
                        ba.q_rstd,
                        ba.k_rstd,
                        dqn,
                        dkn,
                        gv_in,
                        kN,
                        dy_buf[s3],
                        dqg,
                        dkg,
                        qb
                    };
                    qkv.dq_norm_bf16 = dqn_b;
                    qkv.dk_norm_bf16 = dkn_b;
                    kernels::launch_v71_qk_rmsnorm_bwd_bf16_g4(qk_cfg, qkv, s);
                }
                enc_lin(4 * W, W, s3, ba.ln_attn_bf16, ba.ln_attn, b_ids.qgkv_w, dx0_f, dx0_b);
                const Bf16* xat_b = g4_w5 ? ba.x_attn_in_bf16 : kN;
                rms_sub(
                    ba.x_attn_in,
                    xat_b,
                    b_ids.norm_attn,
                    ba.ln_attn_rstd,
                    dx0_f,
                    dx0_b,
                    s_attn
                );
            }
        }

        if (range.run_stem) {
            const int ss = take_slot();
            if (is_h100 && ((W % 8) == 0)) {
                pull_post(0, stem_pre_s, nullptr, ids.stem_norm, stem_rstd_s, ss, nullptr);
                if (!kernels::try_launch_v71_roles_and_bias_bwd_accum_bf16_h100(
                        dy_buf[ss],
                        g(ids.roles),
                        g(ids.feat_b),
                        B_s,
                        kTokenCount,
                        W,
                        s
                    )) {
                    kernels::launch_v71_cast_bf16_to_f32(dy_buf[ss], ws.dx_tmp0, bt_w_s, s);
                    v71_roles_bwd_accum(ws.dx_tmp0, g(ids.roles), B_s, kTokenCount, W, s);
                    v71_bias_bwd_accum(ws.dx_tmp0, g(ids.feat_b), BT_s, W, s);
                }
            } else {
                pull_post(0, stem_pre_s, nullptr, ids.stem_norm, stem_rstd_s, ss, ws.dx_tmp0);
                v71_roles_bwd_accum(ws.dx_tmp0, g(ids.roles), B_s, kTokenCount, W, s);
                v71_bias_bwd_accum(ws.dx_tmp0, g(ids.feat_b), BT_s, W, s);
            }
            run_dw(
                ctx.cublas,
                s,
                BT_s,
                W,
                cfg.token_width,
                tok_s,
                nullptr,
                ids.feat_w,
                dy_buf[ss],
                true
            );
        }
    }
    if (range.run_stem) {
        ws.h100_dw_overwrite_active = false;
    }
    if (use_strip) {
        v71_pin_h100_l2_window(s, nullptr, 0U, is_h100);
    }
    if (use_dual) {
        wait_ev(slot_busy[0], ctx.ev_dw_free[0]);
        wait_ev(slot_busy[1], ctx.ev_dw_free[1]);
    }
    if (use_async_dq) {
        wait_ev(coeff_busy[0], ev_cf[0]);
        wait_ev(coeff_busy[1], ev_cf[1]);
    }
}

void v71_backward_encoder_w3_g4(const V71EncBwdW3Ctx& ctx, const V71ForwardInputs& in) {
    v71_backward_encoder_w3_g4_range(ctx, in, V71EncBwdRange{-1, 0, true, true});
}

}  // namespace detail

namespace {

[[nodiscard]] float lr_for_group(const V71OptimConfig& cfg, LrGroup grp) noexcept {
    return (grp == LrGroup::Encoder) ? cfg.lr_enc
                                     : ((grp == LrGroup::Scorer) ? cfg.lr_scorer : cfg.lr_critic);
}

void finalize_accumulated_step(
    V71PolicyTrainer& trainer,
    V71PolicyParams& params,
    V71OptimState& optim,
    const V71OptimConfig& opt_cfg,
    const V71PolicyParams* anchor_params,
    int& accum_count,
    V71MinibatchStepStats& stats,
    cudaStream_t stream
) {
    if (accum_count <= 0) {
        return;
    }
    V71OptimConfig step_cfg = opt_cfg;
    if (accum_count > 1) {
        const float inv_accum = 1.0F / static_cast<float>(accum_count);
        if (hydra3::query_device_profile().is_h100) {
            step_cfg.grad_scale = opt_cfg.grad_scale * inv_accum;
        } else {
            detail::v71_scale_f32_inplace(
                optim.grad_base(),
                params.total_numel(),
                inv_accum,
                stream
            );
        }
    }

    const std::uint32_t prev_step = optim.step();
    trainer.optimizer_step(params, optim, step_cfg, anchor_params, stream);

    float h_norm_sq = 0.0F;
    std::uint32_t h_nonfinite = 0U;
    constexpr auto kD2H = cudaMemcpyDeviceToHost;
    auto* d_nsq = optim.grad_norm_sq();
    auto* d_nf = optim.nonfinite_flag();
    cuda_check(cudaMemcpyAsync(&h_norm_sq, d_nsq, sizeof(float), kD2H, stream), "nsq");
    cuda_check(cudaMemcpyAsync(&h_nonfinite, d_nf, sizeof(std::uint32_t), kD2H, stream), "nf");
    cuda_check(cudaStreamSynchronize(stream), "V71GraphedMinibatchTrainer step sync");

    if (h_nonfinite != 0U || !std::isfinite(h_norm_sq)) {
        // Sticky-NaN quarantine: roll back step counter and clear poisoned gradients.
        optim.set_step(prev_step);
        optim.zero_grad(stream);
        stats.skipped_nonfinite = true;
        stats.stepped = false;
        stats.grad_norm = 0.0F;
        stats.opt_step = prev_step;
    } else {
        stats.skipped_nonfinite = false;
        stats.stepped = true;
        stats.grad_norm = std::sqrt(std::max(h_norm_sq, 0.0F));
        stats.opt_step = optim.step();
    }
    accum_count = 0;
}

}  // namespace

void V71PolicyTrainer::ensure_aux_ready() {
    const hydra3::DeviceProfile& prof = hydra3::query_device_profile();
    if (!prof.is_g4) {
        return;
    }
    try {
        if (!aux_cublas_) {
            const std::size_t aux_ws =
                std::min<std::size_t>(prof.cublas_ws_bytes, std::size_t{64U} * 1024U * 1024U);
            aux_cublas_ = std::make_unique<CublasLtContext>(aux_ws, allow_inplace_reduction_);
        }
        if (aux_stream_ == nullptr) {
            int least_pri = 0;
            int greatest_pri = 0;
            cuda_check(
                cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri),
                "V71PolicyTrainer::ensure_aux_ready stream priority range"
            );
            const int aux_pri = aux_train_stream_priority(least_pri, greatest_pri);
            cuda_check(
                cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, aux_pri),
                "V71PolicyTrainer::ensure_aux_ready create aux_stream"
            );
        }
        for (int i = 0; i < 4; ++i) {
            if (ev_dy_ready_[i] == nullptr) {
                cuda_check(
                    cudaEventCreateWithFlags(&ev_dy_ready_[i], cudaEventDisableTiming),
                    "V71PolicyTrainer::ensure_aux_ready create ev_dy_ready"
                );
            }
            if (ev_dw_free_[i] == nullptr) {
                cuda_check(
                    cudaEventCreateWithFlags(&ev_dw_free_[i], cudaEventDisableTiming),
                    "V71PolicyTrainer::ensure_aux_ready create ev_dw_free"
                );
            }
        }
    } catch (...) {
        release_aux_resources();
        throw;
    }
}

void V71PolicyTrainer::optimizer_step(
    V71PolicyParams& params,
    V71OptimState& optim,
    const V71OptimConfig& opt_cfg,
    const V71PolicyParams* anchor_params,
    cudaStream_t stream
) {
    const std::size_t total = params.total_numel();
    if (total == 0U) {
        return;
    }
    if (opt_cfg.kind == OptimizerKind::MuonClipPion && opt_cfg.anchor_wd > 0.0F &&
        anchor_params != nullptr) {
        throw std::invalid_argument(
            "MuonClipPion does not support anchor_wd > 0 (use CautiousAdamW or set anchor_wd = 0)"
        );
    }
    kernels::launch_v71_grad_norm_sq(
        optim.grad_base(),
        total,
        optim.grad_norm_sq(),
        optim.nonfinite_flag(),
        stream,
        opt_cfg.grad_scale
    );
    optim.inc_step();

    const bool fair_sr = (params.precision() == PrecisionMode::Bf16Sr);
    const float* anchor_base = (anchor_params != nullptr) ? anchor_params->f32_base() : nullptr;

    auto run_adamw_span = [&](std::size_t off, std::size_t count) {
        if (count == 0U) {
            return;
        }
        const kernels::CautiousAdamWConfig acfg{
            count,
            optim.step(),
            opt_cfg.lr_enc,
            opt_cfg.lr_scorer,
            opt_cfg.lr_critic,
            opt_cfg.beta1,
            opt_cfg.beta2,
            opt_cfg.eps,
            opt_cfg.weight_decay,
            opt_cfg.anchor_wd,
            opt_cfg.max_grad_norm,
            opt_cfg.cautious,
            fair_sr,
            opt_cfg.sr_seed ^ static_cast<std::uint64_t>(off),
            opt_cfg.weight_decay_critic,
            opt_cfg.norm_wd,
            opt_cfg.cautious_wd,
            opt_cfg.grad_scale
        };
        const bool use_meta_spans = (off == 0U) && (count == total) &&
            (optim.meta_spans() != nullptr) && (optim.num_meta_spans() > 0);
        const kernels::CautiousAdamWViews av{
            params.f32_base() + off,
            (params.bf16_base() != nullptr) ? (params.bf16_base() + off) : nullptr,
            optim.grad_base() + off,
            optim.m_base() + off,
            optim.v_base() + off,
            (anchor_base != nullptr) ? (anchor_base + off) : nullptr,
            params.apply_wd_mask() + off,
            params.lr_group_id() + off,
            optim.grad_norm_sq(),
            optim.nonfinite_flag(),
            use_meta_spans ? optim.meta_spans() : nullptr,
            use_meta_spans ? optim.num_meta_spans() : 0
        };
        kernels::launch_v71_cautious_adamw_step(acfg, av, stream);
    };

    if (opt_cfg.kind == OptimizerKind::CautiousAdamW) {
        run_adamw_span(0U, total);
    } else {
        const auto& specs = params.specs();
        std::size_t span_start = 0U;
        std::size_t span_len = 0U;
        for (std::size_t i = 0U; i < specs.size(); ++i) {
            const auto& sp = specs[i];
            if (!sp.is_2d_muon || sp.shape.size() != 2U) {
                if (span_len == 0U) {
                    span_start = sp.offset_elems;
                }
                span_len += sp.numel;
                continue;
            }
            if (span_len > 0U) {
                run_adamw_span(span_start, span_len);
                span_len = 0U;
            }
            const int id = static_cast<int>(i);
            const float grp_wd =
                (sp.lr_group == LrGroup::Critic && opt_cfg.weight_decay_critic >= 0.0F)
                ? opt_cfg.weight_decay_critic
                : opt_cfg.weight_decay;
            const kernels::MuonPionConfig mcfg{
                static_cast<int>(sp.shape[0]),
                static_cast<int>(sp.shape[1]),
                5,
                lr_for_group(opt_cfg, sp.lr_group),
                opt_cfg.beta1,
                sp.apply_wd ? grp_wd : 0.0F,
                0.2F,
                opt_cfg.cautious,
                fair_sr,
                opt_cfg.sr_seed ^ static_cast<std::uint64_t>(i),
                optim.step(),
                opt_cfg.grad_scale
            };
            const kernels::MuonPionViews mv{
                params.f32_ptr(id),
                params.bf16_ptr(id),
                optim.grad_ptr(params, id),
                optim.m_base() + sp.offset_elems,
                optim.muon_scratch(),
                optim.grad_norm_sq(),
                opt_cfg.max_grad_norm,
                optim.nonfinite_flag()
            };
            kernels::launch_v71_muon_pion_step(mcfg, mv, stream);
        }
        if (span_len > 0U) {
            run_adamw_span(span_start, span_len);
        }
    }

    // Post-step unit-L2 row projection for SimBaV2 weight matrices (both AdamW and Muon).
    if (opt_cfg.lr_critic > 0.0F) {
        const int w_dim = params.config().width;
        const auto& ids = params.ids();
        const bool dual_h100 = hydra3::query_device_profile().is_h100 && (ids.simba_w1 >= 0) &&
            (ids.simba_w2 >= 0) &&
            kernels::try_launch_v71_simbav2_weight_l2_proj_dual_h100(
                                   {w_dim, w_dim, 1.0e-8F},
                                   {params.f32_ptr(ids.simba_w1),
                                    params.bf16_ptr(ids.simba_w1),
                                    optim.grad_ptr(params, ids.simba_w1),
                                    params.f32_ptr(ids.simba_w2),
                                    params.bf16_ptr(ids.simba_w2),
                                    optim.grad_ptr(params, ids.simba_w2),
                                    optim.nonfinite_flag()},
                                   stream
            );
        if (!dual_h100) {
            const kernels::SimBaV2WeightProjConfig pcfg{w_dim, w_dim, 1.0e-8F};
            for (const int id : {ids.simba_w1, ids.simba_w2}) {
                if (id >= 0) {
                    const kernels::SimBaV2WeightProjViews pv{
                        params.f32_ptr(id),
                        params.bf16_ptr(id),
                        optim.nonfinite_flag(),
                        optim.grad_ptr(params, id)
                    };
                    kernels::launch_v71_simbav2_weight_l2_proj(pcfg, pv, stream);
                }
            }
        }
    }
}

V71GraphedMinibatchTrainer::V71GraphedMinibatchTrainer(
    V71PolicyTrainer& trainer,
    V71TrainWorkspace& ws,
    V71OptimState& optim
)
    : trainer_(&trainer), ws_(&ws), optim_(&optim) {}

V71MinibatchStepStats V71GraphedMinibatchTrainer::run_microbatch(
    V71PolicyParams& params,
    const V71ForwardInputs& in,
    const V71BackwardGrads& grads,
    const V71OptimConfig& opt_cfg,
    int micro_idx,
    bool force_step,
    const V71PolicyParams* anchor_params,
    cudaStream_t stream
) {
    (void)micro_idx;
    V71MinibatchStepStats stats{};
    stats.opt_step = optim_->step();
    const int target_accum = std::max(opt_cfg.grad_accum, 1);

    auto finish = [&]() {
        finalize_accumulated_step(
            *trainer_,
            params,
            *optim_,
            opt_cfg,
            anchor_params,
            accum_count_,
            stats,
            stream
        );
    };

    if (in.batch <= 0) {
        if (force_step && accum_count_ > 0) {
            finish();
        }
        return stats;
    }

    const int cap_limit = std::min(in.cand_cap, ws_->max_cands);
    const bool cand_overflow = (in.total_cands > cap_limit) || (in.cand_cap > ws_->max_cands);
    const bool batch_overflow = (in.batch > ws_->max_batch);
    if (cand_overflow || batch_overflow) {
        const int over = cand_overflow ? std::max(1, in.total_cands - cap_limit) : 1;
        stats.cand_overflow_count = static_cast<std::uint32_t>(over);
        if (force_step && accum_count_ > 0) {
            finish();
        }
        return stats;
    }

    if (grads.zero_grad_first) {
        accum_count_ = 0;
    }
    V71BackwardGrads mb_grads = grads;
    mb_grads.zero_grad_first = (accum_count_ == 0);

    trainer_->forward(params, *ws_, in, stream);
    trainer_->backward(params, *ws_, *optim_, in, mb_grads, stream);
    ++accum_count_;

    if (accum_count_ >= target_accum || force_step) {
        finish();
    }
    return stats;
}

}  // namespace hydra3::v71
