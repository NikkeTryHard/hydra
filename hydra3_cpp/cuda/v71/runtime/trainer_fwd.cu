#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

#include "detail/v71_trainer_internal.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/arch/g4_opt.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/arch/h100_tf32.cuh"
#include "hydra3/v71/arch/h100_tf32_gemm.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71 {

namespace detail {

void v71_linear_fwd_precast_bf16(const V71LinearFwdArgs& a, cudaStream_t s) {
    if (a.m <= 0 || a.n <= 0 || a.k <= 0) {
        return;
    }
    const bool can_bf16 = (a.precision == PrecisionMode::Bf16Sr) && (a.w_bf16 != nullptr) &&
        (a.bf16_x != nullptr) && ((a.n % 8) == 0) && ((a.k % 8) == 0);
    if (can_bf16) {
        const GemmKey def_key{
            a.m,
            a.n,
            a.k,
            GemmDtype::BF16_OUT_FP32,
            false,
            true,
            GemmEpilogue::Default,
            a.accumulate
        };
        if (a.bias_f32 != nullptr && !a.accumulate && hydra3::query_device_profile().is_h100) {
            const GemmKey bias_key{
                a.m,
                a.n,
                a.k,
                GemmDtype::BF16_OUT_FP32,
                false,
                true,
                GemmEpilogue::Bias,
                false
            };
            bool use_bias_ep = a.cublas->is_prepared(bias_key);
            if (!use_bias_ep && !a.cublas->is_prepared(def_key)) {
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess) &&
                    (cap != cudaStreamCaptureStatusNone);
                if (!capturing) {
                    use_bias_ep = a.cublas->try_prepare(bias_key, s);
                }
            }
            if (use_bias_ep) {
                a.cublas->gemm(bias_key, a.bf16_x, a.w_bf16, a.y_f32, a.bias_f32, nullptr, s);
                return;
            }
        }
        a.cublas->gemm(def_key, a.bf16_x, a.w_bf16, a.y_f32, nullptr, nullptr, s);
        if (a.bias_f32 != nullptr) {
            v71_add_bias_f32(a.y_f32, a.bias_f32, a.m, a.n, s);
        }
        return;
    }
    v71_linear_fwd(a, s);
}

void v71_trainer_lin_fwd(const V71TrainerLinFwdArgs& a, cudaStream_t s) {
    const float* const w_f32 = a.params->f32_ptr(a.w_id);
    const float* const b_f32 = (a.b_id >= 0) ? a.params->f32_ptr(a.b_id) : nullptr;
    if (a.h100_tf32 && a.mode == PrecisionMode::Tf32 &&
        kernels::try_launch_v71_tf32_gemm_tn_h100(
            {a.m, a.n, a.k, a.x, w_f32, b_f32, a.y, false, nullptr, 0U},
            s
        )) {
        return;
    }
    if (a.h100_fp32 && a.mode == PrecisionMode::Fp32 &&
        kernels::try_launch_v71_sgemm_tn_fp32_h100(
            {a.m, a.n, a.k, a.x, w_f32, b_f32, a.y, nullptr},
            false,
            s
        )) {
        return;
    }
    const bool is_bf = (a.mode == PrecisionMode::Bf16Sr);
    const V71LinearFwdArgs args{
        a.cublas,
        a.mode,
        a.m,
        a.n,
        a.k,
        a.x,
        w_f32,
        is_bf ? a.params->bf16_ptr(a.w_id) : nullptr,
        b_f32,
        a.y,
        is_bf ? a.x_bf16 : nullptr,
        false
    };
    if (a.precast) {
        v71_linear_fwd_precast_bf16(args, s);
    } else {
        v71_linear_fwd(args, s);
    }
}

void v71_pin_h100_l2_window(
    cudaStream_t stream,
    void* base_ptr,
    std::size_t num_bytes,
    bool is_h100
) noexcept {
    if (!is_h100) {
        return;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void)cudaGetLastError();
        return;
    }
    const hydra3::DeviceProfile& prof = hydra3::query_device_profile();
    static std::array<std::atomic<bool>, 16U> limit_done{};
    static std::array<std::atomic<std::size_t>, 16U> dev_persist_max{};
    static std::array<std::atomic<std::size_t>, 16U> dev_window_max{};

    const auto du = static_cast<std::size_t>(dev);
    std::size_t persist_max = dev_persist_max[du].load(std::memory_order_relaxed);
    std::size_t window_max = dev_window_max[du].load(std::memory_order_relaxed);
    if (!limit_done[du].load(std::memory_order_relaxed)) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            int p_raw = 0;
            int w_raw = 0;
            if (cudaDeviceGetAttribute(&p_raw, cudaDevAttrMaxPersistingL2CacheSize, dev) ==
                    cudaSuccess &&
                cudaDeviceGetAttribute(&w_raw, cudaDevAttrMaxAccessPolicyWindowSize, dev) ==
                    cudaSuccess &&
                p_raw > 0 && w_raw > 0) {
                persist_max = static_cast<std::size_t>(p_raw);
                window_max = static_cast<std::size_t>(w_raw);
                dev_persist_max[du].store(persist_max, std::memory_order_relaxed);
                dev_window_max[du].store(window_max, std::memory_order_relaxed);
                (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_max);
            }
            (void)cudaGetLastError();
            limit_done[du].store(true, std::memory_order_relaxed);
        }
    }
    if (persist_max == 0U) {
        persist_max = prof.max_persist_l2_bytes;
    }
    if (window_max == 0U) {
        window_max = prof.max_window_bytes;
    }
    if (persist_max == 0U || window_max == 0U) {
        return;
    }
    cudaStreamAttrValue attr{};
    if (base_ptr == nullptr || num_bytes == 0U) {
        attr.accessPolicyWindow.base_ptr = nullptr;
        attr.accessPolicyWindow.num_bytes = 0U;
        attr.accessPolicyWindow.hitRatio = 0.0F;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    } else {
        const std::size_t win_bytes = std::min(num_bytes, window_max);
        const float ratio = (win_bytes <= persist_max)
            ? 1.0F
            : (static_cast<float>(persist_max) / static_cast<float>(win_bytes));
        attr.accessPolicyWindow.base_ptr = base_ptr;
        attr.accessPolicyWindow.num_bytes = win_bytes;
        attr.accessPolicyWindow.hitRatio = std::min(1.0F, ratio);
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    }
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) !=
        cudaSuccess) {
        (void)cudaGetLastError();
    }
}

[[nodiscard]] bool h100_attn_store_raw() noexcept {
    static const bool kEnabled = []() noexcept -> bool {
        const char* const env = std::getenv("HYDRA3_H100_ATTN_STORE_RAW");
        return (env != nullptr) && (env[0] == '1') && (env[1] == '\0');
    }();
    return kEnabled;
}

[[nodiscard]] V71BlockActs v71_slice_block_acts(
    const V71BlockActs& src,
    int strip_idx,
    int strip_b,
    int width,
    int heads,
    int ff
) noexcept {
    if (strip_idx <= 0) {
        return src;
    }
    auto off_p = [](auto* p, std::size_t off) noexcept {
        return (p != nullptr) ? (p + off) : nullptr;
    };
    const auto sb = static_cast<std::size_t>(strip_idx) * static_cast<std::size_t>(strip_b);
    const std::size_t off_bt = sb * static_cast<std::size_t>(kTokenCount);
    const std::size_t off_w = off_bt * static_cast<std::size_t>(width);
    const std::size_t off_4w = off_w * 4U;
    const std::size_t off_f = off_bt * static_cast<std::size_t>(ff);
    const std::size_t off_h = off_bt * static_cast<std::size_t>(heads);
    const std::size_t off_bht =
        sb * static_cast<std::size_t>(heads) * static_cast<std::size_t>(kTokenCount);
    V71BlockActs dst = src;
    dst.x_attn_in = off_p(src.x_attn_in, off_w);
    dst.ln_attn = off_p(src.ln_attn, off_w);
    dst.ln_attn_rstd = off_p(src.ln_attn_rstd, off_bt);
    dst.qgkv = off_p(src.qgkv, off_4w);
    dst.q_norm = off_p(src.q_norm, off_w);
    dst.k_norm = off_p(src.k_norm, off_w);
    dst.q_rstd = off_p(src.q_rstd, off_h);
    dst.k_rstd = off_p(src.k_rstd, off_h);
    dst.attn_raw = off_p(src.attn_raw, off_w);
    dst.attn_lse = off_p(src.attn_lse, off_bht);
    dst.attn_gated = off_p(src.attn_gated, off_w);
    dst.attn_out_pre = off_p(src.attn_out_pre, off_w);
    dst.attn_post_rstd = off_p(src.attn_post_rstd, off_bt);
    dst.x_ff_in = off_p(src.x_ff_in, off_w);
    dst.ln_ff = off_p(src.ln_ff, off_w);
    dst.ln_ff_rstd = off_p(src.ln_ff_rstd, off_bt);
    dst.ff_pre = off_p(src.ff_pre, off_f);
    dst.ff_act = off_p(src.ff_act, off_f);
    dst.ff_out_pre = off_p(src.ff_out_pre, off_w);
    dst.ff_post_rstd = off_p(src.ff_post_rstd, off_bt);
    dst.ln_attn_bf16 = off_p(src.ln_attn_bf16, off_w);
    dst.attn_gated_bf16 = off_p(src.attn_gated_bf16, off_w);
    dst.ln_ff_bf16 = off_p(src.ln_ff_bf16, off_w);
    dst.ff_act_bf16 = off_p(src.ff_act_bf16, off_f);
    dst.qgkv_bf16 = off_p(src.qgkv_bf16, off_4w);
    dst.q_norm_bf16 = off_p(src.q_norm_bf16, off_w);
    dst.k_norm_bf16 = off_p(src.k_norm_bf16, off_w);
    dst.attn_raw_bf16 = off_p(src.attn_raw_bf16, off_w);
    dst.attn_out_pre_bf16 = off_p(src.attn_out_pre_bf16, off_w);
    dst.ff_pre_bf16 = off_p(src.ff_pre_bf16, off_f);
    dst.ff_out_pre_bf16 = off_p(src.ff_out_pre_bf16, off_w);
    dst.x_attn_in_bf16 = off_p(src.x_attn_in_bf16, off_w);
    dst.x_ff_in_bf16 = off_p(src.x_ff_in_bf16, off_w);
    return dst;
}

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

    // 1-3. Stem, depth encoder blocks, and final AttnRes + RMSNorm.
    const detail::V71TrainerFwdEncCtx
        enc_ctx{&cublas_, &params, &ws, stream, aux_stream_, ev_dy_ready_, ev_dw_free_};
    detail::v71_trainer_forward_encoder(enc_ctx, in);

    const V71ModelConfig& cfg = params.config();
    const V71ParamIds& ids = params.ids();
    const PrecisionMode prec = params.precision();
    const hydra3::DeviceProfile& dev_prof = hydra3::query_device_profile();
    const bool g4_bf16 = (prec == PrecisionMode::Bf16Sr) && dev_prof.is_g4;
    const bool is_h100 = dev_prof.is_h100;
    const bool h100_tf32 = is_h100 && (prec == PrecisionMode::Tf32);
    const bool h100_fp32 = is_h100 && (prec == PrecisionMode::Fp32);
    const bool h100_f32_ops = h100_tf32 || h100_fp32;
    const PrecisionMode head_prec =
        (g4_bf16 || h100_tf32) ? PrecisionMode::Tf32 : PrecisionMode::Fp32;
    const int B = in.batch;
    const int W = cfg.width;
    const int H = cfg.heads;
    const int HD = cfg.head_dim();
    const int F = cfg.ff;
    const auto w_sz = static_cast<std::size_t>(W);
    const bool g4_w3 = g4_bf16 && ((W % 8) == 0) && ((F % 8) == 0) && (ws.v_bank_bf16 != nullptr) &&
        !ws.blocks.empty() && (ws.blocks[0].ln_attn_bf16 != nullptr);
    const bool g4_w5 = g4_w3 && (HD == 64) && (ws.enc_pre_final_bf16 != nullptr) &&
        (ws.dx_tmp0_bf16 != nullptr) && (ws.blocks[0].x_attn_in_bf16 != nullptr) &&
        (ws.blocks[0].x_ff_in_bf16 != nullptr) && (ws.blocks[0].qgkv_bf16 != nullptr);
    const bool use_strip = (ws.h100_enc_strip_active > 0);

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
        detail::v71_trainer_lin_fwd(
            {&cublas_,
             &params,
             precast,
             h100_tf32,
             h100_fp32,
             mode,
             m,
             n,
             k,
             x,
             x_bf16,
             w_id,
             b_id,
             y},
            stream
        );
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
        } else if (
            h100_f32_ops &&
            kernels::try_launch_v71_rmsnorm_fwd_f32_h100(
                {rows, W, cfg.rms_eps, false},
                {x, g, y, rstd},
                stream
            )
        ) {
            return;
        } else {
            kernels::launch_v71_rmsnorm_fwd({rows, W, cfg.rms_eps, false}, {x, g, y, rstd}, stream);
        }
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
        } else if (
            h100_f32_ops &&
            kernels::try_launch_v71_gelu_erff_fwd_f32_h100(
                {rows, cols, b != nullptr},
                {x, b, y, pre_out, nullptr, nullptr},
                stream
            )
        ) {
            return;
        } else {
            kernels::launch_v71_gelu_erff_fwd(
                {rows, cols, b != nullptr},
                {x, b, y, pre_out, nullptr, nullptr},
                stream
            );
        }
    };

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
        bool fused_sc_norm = false;
        if (is_h100 && ((g4_w5 && !use_strip) || h100_f32_ops)) {
            const kernels::ScorerAddNormH100Views anv{
                ws.desc_out,
                ws.d_cand_w0,
                nullptr,
                sc ? kN : ws.score_n0,
                h100_f32_ops ? kN : snb,
                ws.score_n0_rstd,
                eff_cap,
                W,
                cfg.rms_eps
            };
            fused_sc_norm = kernels::try_launch_v71_scorer_add_rmsnorm_fwd_h100(anv, stream);
        }
        if (!fused_sc_norm) {
            const std::size_t cw = static_cast<std::size_t>(eff_cap) * w_sz;
            detail::v71_add_inplace_f32(ws.desc_out, ws.d_cand_w0, cw, stream);
            rms_impl(true, eff_cap, ws.desc_out, -1, sc ? kN : ws.score_n0, ws.score_n0_rstd, snb);
        }
        lin_pre_bf(eff_cap, W, W, sc ? kN : ws.score_n0, snb, ids.score1_w, -1, ws.score_h1_pre);
        const kernels::GeluErffViews
            sc_gv{ws.score_h1_pre, pw(ids.score1_b), ws.score_h1, ws.score_h1_pre, kN, kN};
        if (!h100_f32_ops ||
            !kernels::try_launch_v71_gelu_erff_fwd_f32_h100({eff_cap, W, true}, sc_gv, stream)) {
            kernels::launch_v71_gelu_erff_fwd({eff_cap, W, true}, sc_gv, stream);
        }
        kernels::launch_v71_scorer_dot_softcap_fwd(
            {in.total_cands, eff_cap, W, cfg.logit_softcap, cfg.rms_eps},
            {ws.score_h1, pw(ids.score3_w), ws.score_h1_rstd, ws.z_raw, ws.logits},
            stream
        );
    }

    // 5. PMA-4 + SimBaV2 + 4c/21-bin HL-Gauss Critic (+ optional C1 privileged residual).
    if (in.run_critic) {
        bool compact_crit = (in.crit_active_idx != nullptr) && (in.crit_batch_cap > 0) &&
            (in.crit_batch_cap < B) && (in.crit_batch_cap <= ws.crit_compact_cap) &&
            (ws.enc_crit_compact != nullptr) && (ws.value_4c_compact != nullptr) &&
            !in.run_value_hl && ((W & 3) == 0) &&
            !(cfg.is_priv_critic && in.priv_feats_f32 != nullptr);
        if (compact_crit) {
            const kernels::CriticCompactEncViews cv{
                ws.enc_final,
                in.crit_active_idx,
                ws.enc_crit_compact,
                B,
                in.crit_batch_cap,
                kTokenCount,
                W
            };
            compact_crit = kernels::try_launch_v71_critic_compact_gather_h100(cv, stream);
        }
        const int crit_B = compact_crit ? in.crit_batch_cap : B;
        const int crit_BT = crit_B * kTokenCount;
        const float* crit_enc_in = compact_crit ? ws.enc_crit_compact : ws.enc_final;
        float* crit_val4_out = compact_crit ? ws.value_4c_compact : ws.value_4c;

        hd_lin(crit_BT, W, W, crit_enc_in, ids.pma_k_w, -1, ws.pma_k);
        hd_lin(crit_BT, W, W, crit_enc_in, ids.pma_v_w, -1, ws.pma_v);
        kernels::launch_v71_pma4_fwd(
            {crit_B, kTokenCount, cfg.pma_seeds, H, HD},
            {pw(ids.pma_q), ws.pma_k, ws.pma_v, ws.pma_pool, ws.pma_probs},
            stream
        );
        hd_lin(
            crit_B,
            W,
            cfg.pma_seeds * W,
            ws.pma_pool,
            ids.pma_out_w,
            ids.pma_out_b,
            ws.critic_h0
        );
        if (cfg.is_priv_critic && in.priv_feats_f32 != nullptr) {
            hd_lin(B, W, cfg.priv_feat_dim, in.priv_feats_f32, ids.priv_proj_w, -1, ws.d_critic_w0);
            detail::v71_add_inplace_f32(
                ws.critic_h0,
                ws.d_critic_w0,
                static_cast<std::size_t>(B) * w_sz,
                stream
            );
        }
        hd_lin(crit_B, W, W, ws.critic_h0, ids.simba_w1, -1, ws.critic_h1_pre);
        const kernels::GeluErffViews
            crit_gv{ws.critic_h1_pre, nullptr, ws.critic_h1, nullptr, nullptr, nullptr};
        if (!h100_f32_ops ||
            !kernels::try_launch_v71_gelu_erff_fwd_f32_h100({crit_B, W, false}, crit_gv, stream)) {
            kernels::launch_v71_gelu_erff_fwd({crit_B, W, false}, crit_gv, stream);
        }
        hd_lin(crit_B, W, W, ws.critic_h1, ids.simba_w2, -1, ws.critic_res);
        const kernels::SimBaV2V71FwdViews sbv{
            ws.critic_h0,
            ws.critic_res,
            pw(ids.simba_alpha),
            ws.critic_out,
            ws.critic_inv_norm
        };
        kernels::launch_v71_simbav2_fwd({crit_B, W, cfg.rms_eps}, sbv, stream);
        f32_lin(
            crit_B,
            cfg.critic_classes,
            W,
            ws.critic_out,
            ids.critic_4c_w,
            ids.critic_4c_b,
            crit_val4_out
        );
        if (cfg.is_priv_critic) {
            f32_lin(
                crit_B,
                cfg.critic_classes,
                W,
                ws.critic_out,
                ids.priv_delta_w,
                -1,
                ws.d_critic_w0
            );
            const auto v4_n =
                static_cast<std::size_t>(crit_B) * static_cast<std::size_t>(cfg.critic_classes);
            detail::v71_add_inplace_f32(crit_val4_out, ws.d_critic_w0, v4_n, stream);
        }
        if (compact_crit) {
            if (!kernels::try_launch_v71_critic_compact_scatter_val4_h100(
                    ws.value_4c_compact,
                    in.crit_active_idx,
                    ws.value_4c,
                    crit_B,
                    B,
                    stream
                )) {
                throw std::runtime_error(
                    "V71PolicyTrainer::forward critic compact scatter_val4 failed"
                );
            }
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

void V71PolicyTrainer::forward_belief_from_enc(
    const V71PolicyParams& params,
    V71TrainWorkspace& ws,
    const float* enc_final,
    int batch,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    if (params.precision() != ws.precision) {
        throw std::invalid_argument("V71PolicyTrainer::forward_belief_from_enc precision mismatch");
    }
    if (batch > ws.max_batch || enc_final == nullptr) {
        throw std::invalid_argument("V71PolicyTrainer::forward_belief_from_enc invalid inputs");
    }
    const V71ModelConfig& cfg = params.config();
    if (cfg.is_priv_critic || !cfg.enable_belief_heads) {
        return;
    }
    const V71ParamIds& ids = params.ids();
    const PrecisionMode prec = params.precision();
    const hydra3::DeviceProfile& dev_prof = hydra3::query_device_profile();
    const bool g4_bf16 = (prec == PrecisionMode::Bf16Sr) && dev_prof.is_g4;
    const bool h100_tf32 = dev_prof.is_h100 && (prec == PrecisionMode::Tf32);
    const bool h100_fp32 = dev_prof.is_h100 && (prec == PrecisionMode::Fp32);
    const PrecisionMode head_prec =
        (g4_bf16 || h100_tf32) ? PrecisionMode::Tf32 : PrecisionMode::Fp32;
    const int W = cfg.width;
    const int R = cfg.belief_rank;
    const int hb = cfg.hl_gauss_bins;
    const int bo = cfg.b3_outcome_classes;
    auto pw = [&](int id) noexcept {
        return params.f32_ptr(id);
    };
    auto lin =
        [&](PrecisionMode mode, int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
            detail::v71_trainer_lin_fwd(
                {&cublas_,
                 &params,
                 false,
                 h100_tf32,
                 h100_fp32,
                 mode,
                 m,
                 n,
                 k,
                 x,
                 nullptr,
                 w_id,
                 b_id,
                 y},
                stream
            );
        };
    auto hd_lin = [&](int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
        lin(head_prec, m, n, k, x, w_id, b_id, y);
    };
    auto f32_lin = [&](int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
        lin(PrecisionMode::Fp32, m, n, k, x, w_id, b_id, y);
    };

    auto gather_sl = [&](int start, int cnt) {
        detail::v71_gather_token_slice(enc_final, ws.dx_tmp0, batch, start, cnt, W, stream);
    };
    gather_sl(0, kTileFaces);
    hd_lin(batch * kTileFaces, R, W, ws.dx_tmp0, ids.b1_tile_w, -1, ws.b1_tile);
    hd_lin(batch * kTileFaces, R, W, ws.dx_tmp0, ids.b2b_tile_w, -1, ws.b2b_tile);
    gather_sl(kSelfSeatToken, kSeatTokens);
    hd_lin(batch * kSeatTokens, R, W, ws.dx_tmp0, ids.b1_seat_w, -1, ws.b1_seat);
    gather_sl(kSelfSeatToken + 1, 3);
    f32_lin(batch * 3, 1, W, ws.dx_tmp0, ids.b2a_w, ids.b2a_b, ws.b2a_logits);
    hd_lin(batch * 3, R, W, ws.dx_tmp0, ids.b2b_seat_w, -1, ws.b2b_seat);

    const kernels::BeliefV71Config bcfg{batch, R, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, hb, bo};
    const kernels::BeliefV71FwdViews bv{
        ws.b1_tile,
        ws.b1_seat,
        pw(ids.b1_bias),
        ws.b2b_tile,
        ws.b2b_seat,
        pw(ids.b2b_bias),
        ws.b1_logits,
        ws.b2b_logits
    };
    kernels::launch_v71_belief_bilinear_fwd(bcfg, bv, stream);

    detail::v71_gather_b3_pair(enc_final, ws.b3_in, batch, W, stream);
    hd_lin(batch, 256, 2 * W, ws.b3_in, ids.b3_in_w, -1, ws.b3_pre);
    if (!(dev_prof.is_h100 && (h100_tf32 || h100_fp32) &&
          kernels::try_launch_v71_gelu_erff_fwd_f32_h100(
              {batch, 256, true},
              {ws.b3_pre, pw(ids.b3_in_b), ws.b3_act, ws.b3_pre, nullptr, nullptr},
              stream
          ))) {
        kernels::launch_v71_gelu_erff_fwd(
            {batch, 256, true},
            {ws.b3_pre, pw(ids.b3_in_b), ws.b3_act, ws.b3_pre, nullptr, nullptr},
            stream
        );
    }
    f32_lin(batch, hb, 256, ws.b3_act, ids.b3_hl_w, ids.b3_hl_b, ws.b3_hl_logits);
    f32_lin(batch, bo, 256, ws.b3_act, ids.b3_cls_w, ids.b3_cls_b, ws.b3_cls_logits);
}

}  // namespace hydra3::v71
