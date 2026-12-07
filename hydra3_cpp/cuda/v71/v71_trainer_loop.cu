#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/arena.hpp"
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

void v71_linear_bwd_dx(const V71BwdLinearArgs& a, cudaStream_t s) {
    if (a.m <= 0 || a.n <= 0 || a.k <= 0) {
        return;
    }
    const bool bf16 = (a.mode == PrecisionMode::Bf16Sr) && (a.w_bf16 != nullptr) &&
        (a.bf16_a != nullptr) && ((a.n % 8) == 0) && ((a.k % 8) == 0);
    if (bf16) {
        if (!a.dy_already_bf16) {
            const std::size_t dy_elems =
                static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.n);
            kernels::launch_v71_cast_f32_to_bf16(a.dy, a.bf16_a, dy_elems, false, 0ULL, 0U, s);
        }
        const GemmKey key{
            a.m,
            a.k,
            a.n,
            GemmDtype::BF16_OUT_FP32,
            false,
            false,
            GemmEpilogue::Default,
            a.accumulate
        };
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
            const std::size_t dy_elems =
                static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.n);
            kernels::launch_v71_cast_f32_to_bf16(a.dy, a.bf16_a, dy_elems, false, 0ULL, 0U, s);
        }
        const __nv_bfloat16* x_ptr = a.x_bf16;
        if (x_ptr == nullptr) {
            const std::size_t x_elems =
                static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.k);
            kernels::launch_v71_cast_f32_to_bf16(
                a.x_or_w_f32,
                a.bf16_b,
                x_elems,
                false,
                0ULL,
                0U,
                s
            );
            x_ptr = a.bf16_b;
        }
        a.cublas->linear_bwd_dw_bf16_f32(a.m, a.n, a.k, a.bf16_a, x_ptr, a.out_f32, true, s);
        return;
    }
    if (a.mode == PrecisionMode::Tf32) {
        a.cublas->linear_bwd_dw_tf32(a.m, a.n, a.k, a.dy, a.x_or_w_f32, a.out_f32, true, s);
    } else {
        a.cublas->linear_bwd_dw_fp32(a.m, a.n, a.k, a.dy, a.x_or_w_f32, a.out_f32, true, s);
    }
}

void v71_bias_bwd_accum(const float* dy, float* dbias, int rows, int cols, cudaStream_t s);
void v71_roles_bwd_accum(const float* d, float* r, int b, int t, int w, cudaStream_t s);
void v71_scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s);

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

void v71_backward_encoder_w3_g4(const V71EncBwdW3Ctx& ctx, const V71ForwardInputs& in) {
    const V71PolicyParams& p = *ctx.params;
    const V71ModelConfig& cfg = p.config();
    const V71ParamIds& ids = p.ids();
    const V71TrainWorkspace& ws = *ctx.ws;
    V71OptimState& opt = *ctx.opt;
    cudaStream_t s = ctx.stream;
    const int B = in.batch;
    const int BT = B * kTokenCount;
    const int W = cfg.width;
    const int H = cfg.heads;
    const int HD = cfg.head_dim();
    const int F = cfg.ff;
    const int Q_ar = cfg.attnres_queries();
    const auto bt_sz = static_cast<std::size_t>(BT);
    const std::size_t bt_w = bt_sz * static_cast<std::size_t>(W);
    const bool use_dual = (ctx.aux_cublas != nullptr) && (ctx.aux_stream != nullptr) &&
        (ctx.ev_dy_ready != nullptr) && (ctx.ev_dw_free != nullptr) && (ws.bf16_dy_alt != nullptr);

    auto w = [&](int id) noexcept {
        return p.f32_ptr(id);
    };
    auto g = [&](int id) noexcept {
        return opt.grad_ptr(p, id);
    };
    __nv_bfloat16* dy_buf[2]{ws.bf16_a, use_dual ? ws.bf16_dy_alt : ws.bf16_a};
    bool slot_busy[2]{false, false};
    int cur_slot = 0;

    auto wait_slot = [&](int slot) {
        if (use_dual && slot_busy[slot]) {
            cuda_check(cudaStreamWaitEvent(s, ctx.ev_dw_free[slot], 0U), "v71 bwd wait dw_free");
            slot_busy[slot] = false;
        }
    };
    auto take_slot = [&]() {
        const int slot = cur_slot;
        cur_slot ^= 1;
        wait_slot(slot);
        return slot;
    };
    auto rms_sub = [&](const float* x, int gid, const float* rs, const float* dy, int si) {
        const auto su = static_cast<std::size_t>(si);
        auto* dbf = ws.dy_sub_bank_bf16 + su * bt_w;
        float* mda = ws.mean_da_bank + su * bt_sz;
        kernels::launch_v71_rmsnorm_bwd_bf16_g4(
            {BT, W, cfg.rms_eps, false},
            {x, w(gid), rs, dy, nullptr, dbf, g(gid), mda},
            s
        );
    };
    auto pull_post = [&](int sk, const float* xp, int gid, const float* rs, float* df, int sl) {
        kernels::AttnResPullPostNormBf16G4BwdViews v{};
        v.v_bank_bf16 = ws.v_bank_bf16;
        v.queries = w(ids.attnres_q);
        v.dy_bank_bf16 = ws.dy_sub_bank_bf16;
        v.alpha_bank = ws.alpha_bank;
        v.rstd_bank = ws.rstd_bank;
        v.mean_da_bank = ws.mean_da_bank;
        v.dq_bank = g(ids.attnres_q);
        v.src_index = sk;
        v.total_queries = Q_ar;
        v.post_x_in = xp;
        v.post_gamma = w(gid);
        v.post_rstd = rs;
        v.dx_f32_out = df;
        v.dx_bf16_out = dy_buf[sl];
        v.dgamma_post = g(gid);
        kernels::launch_v71_attnres_pull_postnorm_bwd_bf16_g4(
            {BT, W, Q_ar, Q_ar, cfg.rms_eps},
            v,
            s
        );
    };
    auto run_dw = [&](CublasLtContext* cb,
                      cudaStream_t st,
                      int r,
                      int n,
                      int k,
                      const float* x_fb,
                      const __nv_bfloat16* x_bf,
                      int id,
                      __nv_bfloat16* dy_bf) {
        V71BwdLinearArgs a{cb, PrecisionMode::Bf16Sr, r, n, k};
        a.x_or_w_f32 = x_fb;
        a.x_bf16 = x_bf;
        a.out_f32 = g(id);
        a.bf16_a = dy_bf;
        a.bf16_b = (x_bf == nullptr) ? ws.bf16_b : nullptr;
        a.accumulate = true;
        a.dy_already_bf16 = true;
        v71_linear_bwd_dw(a, st);
    };
    auto enc_lin =
        [&](int n, int k, int sl, const __nv_bfloat16* x_bf, const float* x_fb, int id, float* dx) {
            __nv_bfloat16* dy_bf = dy_buf[sl];
            V71BwdLinearArgs dx_a{ctx.cublas, PrecisionMode::Bf16Sr, BT, n, k};
            dx_a.x_or_w_f32 = w(id);
            dx_a.w_bf16 = p.bf16_ptr(id);
            dx_a.out_f32 = dx;
            dx_a.bf16_a = dy_bf;
            dx_a.dy_already_bf16 = true;
            if (use_dual && x_bf != nullptr) {
                cuda_check(cudaEventRecord(ctx.ev_dy_ready[sl], s), "v71 bwd rec dy_ready");
                v71_linear_bwd_dx(dx_a, s);
                cuda_check(
                    cudaStreamWaitEvent(ctx.aux_stream, ctx.ev_dy_ready[sl], 0U),
                    "v71 bwd aux wait dy_ready"
                );
                run_dw(ctx.aux_cublas, ctx.aux_stream, BT, n, k, nullptr, x_bf, id, dy_bf);
                cuda_check(
                    cudaEventRecord(ctx.ev_dw_free[sl], ctx.aux_stream),
                    "v71 bwd rec dw_free"
                );
                slot_busy[sl] = true;
            } else {
                run_dw(ctx.cublas, s, BT, n, k, x_fb, x_bf, id, dy_bf);
                v71_linear_bwd_dx(dx_a, s);
            }
        };

    rms_sub(ws.enc_pre_final, ids.final_norm, ws.enc_final_rstd, ws.d_enc_h, cfg.sublayer_count());

    for (int l = cfg.depth - 1; l >= 0; --l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& b_ids = ids.blocks[lu];
        const auto& ba = ws.blocks[lu];
        const int s_ff = 2 * l + 1;
        const int s_attn = 2 * l;

        const int s0 = take_slot();
        pull_post(s_ff + 1, ba.ff_out_pre, b_ids.post_ff_norm, ba.ff_post_rstd, nullptr, s0);
        enc_lin(W, F, s0, ba.ff_act_bf16, ba.ff_act, b_ids.ff2_w, ws.dff_tmp);
        const int s1 = take_slot();
        kernels::launch_v71_gelu_erff_bwd_bf16_g4(
            {BT, F, false},
            {ba.ff_pre, nullptr, nullptr, dy_buf[s1], nullptr, ws.dff_tmp, g(b_ids.ff0_b)},
            s
        );
        enc_lin(F, W, s1, ba.ln_ff_bf16, ba.ln_ff, b_ids.ff0_w, ws.dx_tmp0);
        rms_sub(ba.x_ff_in, b_ids.norm_ff, ba.ln_ff_rstd, ws.dx_tmp0, s_ff);

        const int s2 = take_slot();
        pull_post(
            s_attn + 1,
            ba.attn_out_pre,
            b_ids.post_attn_norm,
            ba.attn_post_rstd,
            nullptr,
            s2
        );
        const auto* ag_bf = (HD == 64) ? ba.attn_gated_bf16 : nullptr;
        enc_lin(W, W, s2, ag_bf, ba.attn_gated, b_ids.attn_out_w, ws.dx_tmp1);
        const kernels::AttnG1TcG4BwdViews av{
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
        kernels::launch_v71_attn_g1_bwd_tc_g4({B, kTokenCount, H, HD, false}, av, s);
        const int s3 = take_slot();
        const kernels::QkRmsNormBf16G4BwdViews qkv{
            ba.qgkv,
            w(b_ids.q_norm),
            w(b_ids.k_norm),
            ba.q_rstd,
            ba.k_rstd,
            ws.dq_norm,
            ws.dk_norm,
            ws.dqgkv,
            nullptr,
            dy_buf[s3],
            g(b_ids.q_norm),
            g(b_ids.k_norm)
        };
        kernels::launch_v71_qk_rmsnorm_bwd_bf16_g4({BT, H, HD, 4 * W, cfg.rms_eps}, qkv, s);
        enc_lin(4 * W, W, s3, ba.ln_attn_bf16, ba.ln_attn, b_ids.qgkv_w, ws.dx_tmp0);
        rms_sub(ba.x_attn_in, b_ids.norm_attn, ba.ln_attn_rstd, ws.dx_tmp0, s_attn);
    }

    const int ss = take_slot();
    pull_post(0, ws.stem_pre_norm, ids.stem_norm, ws.stem_rstd, ws.dx_tmp0, ss);
    v71_roles_bwd_accum(ws.dx_tmp0, g(ids.roles), B, kTokenCount, W, s);
    v71_bias_bwd_accum(ws.dx_tmp0, g(ids.feat_b), BT, W, s);
    run_dw(ctx.cublas, s, BT, W, cfg.token_width, in.tokens_f32, nullptr, ids.feat_w, dy_buf[ss]);
    wait_slot(0);
    wait_slot(1);
}

}  // namespace detail

namespace {

[[nodiscard]] float lr_for_group(const V71OptimConfig& cfg, LrGroup grp) noexcept {
    if (grp == LrGroup::Encoder) {
        return cfg.lr_enc;
    }
    if (grp == LrGroup::Scorer) {
        return cfg.lr_scorer;
    }
    return cfg.lr_critic;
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
    if (accum_count > 1) {
        detail::v71_scale_f32_inplace(
            optim.grad_base(),
            params.total_numel(),
            1.0F / static_cast<float>(accum_count),
            stream
        );
    }

    const std::uint32_t prev_step = optim.step();
    trainer.optimizer_step(params, optim, opt_cfg, anchor_params, stream);

    float h_norm_sq = 0.0F;
    std::uint32_t h_nonfinite = 0U;
    cuda_check(
        cudaMemcpyAsync(
            &h_norm_sq,
            optim.grad_norm_sq(),
            sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "V71GraphedMinibatchTrainer read grad_norm_sq"
    );
    cuda_check(
        cudaMemcpyAsync(
            &h_nonfinite,
            optim.nonfinite_flag(),
            sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "V71GraphedMinibatchTrainer read nonfinite_flag"
    );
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
    kernels::launch_v71_grad_norm_sq(
        optim.grad_base(),
        total,
        optim.grad_norm_sq(),
        optim.nonfinite_flag(),
        stream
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
            opt_cfg.sr_seed ^ static_cast<std::uint64_t>(off)
        };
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
            optim.nonfinite_flag()
        };
        kernels::launch_v71_cautious_adamw_step(acfg, av, stream);
    };

    if (opt_cfg.kind == OptimizerKind::CautiousAdamW) {
        run_adamw_span(0U, total);
        return;
    }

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
        const kernels::MuonPionConfig mcfg{
            static_cast<int>(sp.shape[0]),
            static_cast<int>(sp.shape[1]),
            5,
            lr_for_group(opt_cfg, sp.lr_group),
            opt_cfg.beta1,
            sp.apply_wd ? opt_cfg.weight_decay : 0.0F,
            0.2F,
            opt_cfg.cautious,
            fair_sr,
            opt_cfg.sr_seed ^ static_cast<std::uint64_t>(i),
            optim.step()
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

    if (in.batch <= 0) {
        if (force_step && accum_count_ > 0) {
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
    }
    return stats;
}

}  // namespace hydra3::v71
