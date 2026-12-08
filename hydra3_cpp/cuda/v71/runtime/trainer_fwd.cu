#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

#include "detail/v71_trainer_internal.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/arch/g4_opt.cuh"
#include "hydra3/v71/arch/h100_ffn_evt.cuh"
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

namespace {

[[nodiscard]] int resolve_h100_enc_strip(int batch, const hydra3::DeviceProfile& prof) noexcept {
    int strip = prof.h100_enc_strip_batch;
    if (const char* const env = std::getenv("HYDRA3_H100_ENC_STRIP");
        env != nullptr && env[0] != '\0') {
        const std::string_view sv(env);
        int parsed = -1;
        const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed);
        if (ec == std::errc{} && ptr == sv.data() + sv.size() && parsed >= 0) {
            strip = parsed;
        }
    }
    if (strip <= 0 || strip >= batch || (batch % strip) != 0) {
        return 0;
    }
    if (strip * kTokenCount < kTokenCount) {
        return 0;
    }
    return strip;
}

}  // namespace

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
    const int Q_ar = cfg.attnres_queries();
    const bool g4_w3 = g4_bf16 && ((W % 8) == 0) && ((F % 8) == 0) && (ws.v_bank_bf16 != nullptr) &&
        !ws.blocks.empty() && (ws.blocks[0].ln_attn_bf16 != nullptr);
    const bool g4_w5 = g4_w3 && (HD == 64) && (ws.enc_pre_final_bf16 != nullptr) &&
        (ws.dx_tmp0_bf16 != nullptr) && (ws.blocks[0].x_attn_in_bf16 != nullptr) &&
        (ws.blocks[0].x_ff_in_bf16 != nullptr) && (ws.blocks[0].qgkv_bf16 != nullptr);
    const int enc_strip = g4_w5 ? resolve_h100_enc_strip(B, dev_prof) : 0;
    const bool use_strip = (enc_strip > 0);
    ws.h100_enc_strip_active = enc_strip;
    for (V71BlockActs& blk : ws.blocks) {
        blk.h100_ff_pre_has_bias = false;
    }
    const bool store_attn_raw = is_h100 && detail::h100_attn_store_raw();
    const int num_strips = use_strip ? (B / enc_strip) : 1;
    const int B_s = use_strip ? enc_strip : B;
    const int BT_s = B_s * kTokenCount;
    const auto w_sz = static_cast<std::size_t>(W);
    const auto bt_s_sz = static_cast<std::size_t>(BT_s);
    const std::size_t bt_w_s = bt_s_sz * w_sz;
    const std::size_t bt_q_s = bt_s_sz * static_cast<std::size_t>(Q_ar);
    const bool h100_ar_fast = is_h100 && g4_w5 && !use_strip && (W <= 512) && (Q_ar <= 17) &&
        (ws.ar_coeff_bf16 != nullptr);
    const bool h100_tf32_ar =
        h100_tf32 && !use_strip && (W <= 512) && ((W & 3) == 0) && (Q_ar <= 17);
    const bool h100_fp32_ar =
        h100_fp32 && !use_strip && (W <= 512) && ((W & 3) == 0) && (Q_ar <= 17);

    // Overlap d_enc_h zeroing on aux_stream with encoder forward on Hopper (joined in backward_heads).
    const bool async_zero_dench = in.expect_backward && is_h100 && (g4_w5 || h100_tf32) &&
        !use_strip && (aux_stream_ != nullptr) && (ev_dy_ready_[3] != nullptr) &&
        (ev_dw_free_[3] != nullptr);
    if (async_zero_dench) {
        const std::size_t enc_elems =
            static_cast<std::size_t>(B) * static_cast<std::size_t>(kTokenCount) * w_sz;
        cuda_check(cudaEventRecord(ev_dy_ready_[3], stream), "v71 fwd rec d_enc_h fork");
        cuda_check(cudaStreamWaitEvent(aux_stream_, ev_dy_ready_[3], 0U), "v71 fwd aux wait fork");
        cuda_check(
            cudaMemsetAsync(ws.d_enc_h, 0, enc_elems * sizeof(float), aux_stream_),
            "v71 fwd async zero d_enc_h"
        );
        cuda_check(cudaEventRecord(ev_dw_free_[3], aux_stream_), "v71 fwd rec d_enc_h done");
        ws.d_enc_h_prezeroed = true;
    } else {
        ws.d_enc_h_prezeroed = false;
    }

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
        if (h100_tf32 && mode == PrecisionMode::Tf32 &&
            kernels::try_launch_v71_tf32_gemm_tn_h100(
                {m, n, k, x, pw(w_id), (b_id >= 0) ? pw(b_id) : nullptr, y, false, nullptr, 0U},
                stream
            )) {
            return;
        }
        if (h100_fp32 && mode == PrecisionMode::Fp32 &&
            kernels::try_launch_v71_sgemm_tn_fp32_h100(
                {m, n, k, x, pw(w_id), (b_id >= 0) ? pw(b_id) : nullptr, y, nullptr},
                false,
                stream
            )) {
            return;
        }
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
    const float* ar_q = pw(ids.attnres_q);
    auto run_encoder_strip = [&](int strip_i) {
        const auto su_strip = static_cast<std::size_t>(strip_i);
        const std::size_t off_bt = su_strip * bt_s_sz;
        const std::size_t off_bt_w = off_bt * w_sz;
        const std::size_t bank_w_off = su_strip * (static_cast<std::size_t>(Q_ar) * bt_w_s);
        const std::size_t bank_q_off = su_strip * (static_cast<std::size_t>(Q_ar) * bt_q_s);
        const float* tok_s = in.tokens_f32 + off_bt * static_cast<std::size_t>(cfg.token_width);
        float* stem_pre_s = ws.stem_pre_norm + off_bt_w;
        float* stem_rstd_s = ws.stem_rstd + off_bt;
        float* enc_pre_s = ws.enc_pre_final + off_bt_w;
        __nv_bfloat16* enc_pre_bf_s =
            (ws.enc_pre_final_bf16 != nullptr) ? (ws.enc_pre_final_bf16 + off_bt_w) : nullptr;
        float* enc_rstd_s = ws.enc_final_rstd + off_bt;
        float* enc_fin_s = ws.enc_final + off_bt_w;
        __nv_bfloat16* v_bank_bf_s =
            (ws.v_bank_bf16 != nullptr) ? (ws.v_bank_bf16 + bank_w_off) : nullptr;
        float* alpha_bank_s = ws.alpha_bank + bank_q_off;
        float* rstd_bank_s = ws.rstd_bank + bank_q_off;

        if (use_strip) {
            detail::v71_pin_h100_l2_window(
                stream,
                v_bank_bf_s,
                static_cast<std::size_t>(Q_ar) * bt_w_s * sizeof(__nv_bfloat16),
                is_h100
            );
        }

        auto attnres_rms = [&](int s_idx,
                               int g_id,
                               float* x_in_f32,
                               __nv_bfloat16* x_in_bf16,
                               float* ln_f32,
                               __nv_bfloat16* ln_bf16,
                               float* ln_rstd,
                               bool is_final) {
            const auto su = static_cast<std::size_t>(s_idx);
            const kernels::SublayerAttnResConfig ac{BT_s, W, s_idx + 1, Q_ar, cfg.rms_eps};
            float *ab = alpha_bank_s + su * bt_q_s, *rb = rstd_bank_s + su * bt_q_s;
            if (g4_w3) {
                const bool bf_x = g4_w5 && (x_in_bf16 != nullptr);
                const kernels::AttnResRmsNormBf16G4FwdViews v{
                    v_bank_bf_s,
                    ar_q + su * w_sz,
                    pw(g_id),
                    bf_x ? nullptr : x_in_f32,
                    is_final ? ln_f32 : nullptr,
                    is_final ? nullptr : ln_bf16,
                    ln_rstd,
                    ab,
                    h100_ar_fast ? nullptr : rb,
                    bf_x ? x_in_bf16 : nullptr,
                    h100_ar_fast
                };
                kernels::launch_v71_attnres_rmsnorm_fwd_bf16_g4(ac, v, stream);
            } else if (h100_tf32_ar || h100_fp32_ar) {
                const kernels::AttnResRmsNormF32H100Views v{
                    ws.v_bank,
                    ar_q + su * w_sz,
                    pw(g_id),
                    x_in_f32,
                    ln_f32,
                    ln_rstd,
                    ab,
                    h100_tf32_ar ? nullptr : rb,
                    h100_tf32_ar
                };
                if (!kernels::try_launch_v71_attnres_rmsnorm_fwd_f32_h100(ac, v, stream)) {
                    throw std::runtime_error(
                        "V71PolicyTrainer::forward h100_f32 attnres_rmsnorm_fwd failed"
                    );
                }
            } else {
                kernels::launch_v71_sublayer_attnres_fwd(
                    ac,
                    {ws.v_bank, ar_q + su * w_sz, x_in_f32, ab, rb},
                    stream
                );
                rms_impl(!is_final, BT_s, x_in_f32, g_id, ln_f32, ln_rstd);
            }
        };
        auto post_norm =
            [&](const float* x, const __nv_bfloat16* x_bf, int g_id, int bank_idx, float* rstd) {
                const std::size_t off = static_cast<std::size_t>(bank_idx) * bt_w_s;
                if (g4_w3) {
                    kernels::launch_v71_rmsnorm_fwd_bf16_g4(
                        {BT_s, W, cfg.rms_eps, false},
                        {x, pw(g_id), nullptr, v_bank_bf_s + off, rstd, x_bf},
                        stream
                    );
                } else {
                    rms(BT_s, x, g_id, ws.v_bank + off, rstd);
                }
            };

        // 1. Stem: identical sequence to V71PolicyRunner::forward.
        lin(prec, BT_s, W, cfg.token_width, tok_s, ids.feat_w, ids.feat_b, stem_pre_s);
        bool fused_stem = false;
        if (is_h100 && g4_w5 && !use_strip) {
            const kernels::StemRolesNormH100Views sv{
                stem_pre_s,
                pw(ids.roles),
                pw(ids.stem_norm),
                v_bank_bf_s,
                stem_rstd_s,
                B_s,
                kTokenCount,
                W,
                cfg.rms_eps
            };
            fused_stem = kernels::try_launch_v71_stem_roles_rmsnorm_fwd_h100(sv, stream);
        }
        if (!fused_stem) {
            detail::v71_add_roles_f32(stem_pre_s, pw(ids.roles), B_s, kTokenCount, W, stream);
            post_norm(stem_pre_s, nullptr, ids.stem_norm, 0, stem_rstd_s);
        }

        // 2. Depth blocks: Full 16-sublayer AttnRes + Peri-LN + Post-Norm G1 + QK-RMSNorm + erff FFN.
        const kernels::AttnG1Config acfg{B_s, kTokenCount, H, HD, false};
        const kernels::QkRmsNormConfig qk_cfg{BT_s, H, HD, 4 * W, cfg.rms_eps};
        for (int l = 0; l < cfg.depth; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& b_ids = ids.blocks[lu];
            const V71BlockActs ba =
                detail::v71_slice_block_acts(ws.blocks[lu], strip_i, B_s, W, H, F);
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
                lin_pre_bf16_out(BT_s, 4 * W, W, ba.ln_attn_bf16, b_ids.qgkv_w, ba.qgkv_bf16);
                const kernels::AttnG1FusedQkConfig
                    fq_cfg{B_s, kTokenCount, H, HD, 0.125F, cfg.rms_eps, false};
                const kernels::AttnG1FusedQkFwdViews fq_v{
                    ba.qgkv_bf16,
                    pw(b_ids.q_norm),
                    pw(b_ids.k_norm),
                    ba.attn_gated_bf16,
                    store_attn_raw ? ba.attn_raw_bf16 : nullptr,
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
                lin_pre_bf16_out(
                    BT_s,
                    W,
                    W,
                    ba.attn_gated_bf16,
                    b_ids.attn_out_w,
                    ba.attn_out_pre_bf16
                );
                post_norm(
                    nullptr,
                    ba.attn_out_pre_bf16,
                    b_ids.post_attn_norm,
                    s_attn + 1,
                    ba.attn_post_rstd
                );
            } else {
                auto* ln_bf = g4_w3 ? ba.ln_attn_bf16 : ws.bf16_b;
                lin_pre_bf(BT_s, 4 * W, W, ba.ln_attn, ln_bf, b_ids.qgkv_w, -1, ba.qgkv);
                bool fused_f32_qk = false;
                if (h100_tf32) {
                    const kernels::AttnG1FusedQkTf32Config
                        fq_cfg{B_s, kTokenCount, H, HD, cfg.rms_eps, false};
                    const kernels::AttnG1FusedQkTf32FwdViews fq_v{
                        ba.qgkv,
                        pw(b_ids.q_norm),
                        pw(b_ids.k_norm),
                        ba.attn_gated,
                        ba.attn_lse,
                        ba.attn_raw,
                        ba.q_rstd,
                        ba.k_rstd,
                        nullptr
                    };
                    fused_f32_qk = kernels::try_launch_v71_attn_g1_fused_qk_fwd_tf32_h100(
                        fq_cfg,
                        fq_v,
                        stream
                    );
                } else if (h100_fp32) {
                    const kernels::AttnG1FusedQkTf32Config
                        fq_cfg{B_s, kTokenCount, H, HD, cfg.rms_eps, false};
                    const kernels::AttnG1FusedQkFp32FwdViews fq_v{
                        ba.qgkv,
                        pw(b_ids.q_norm),
                        pw(b_ids.k_norm),
                        ba.attn_gated,
                        ba.q_norm,
                        ba.k_norm,
                        ba.attn_lse,
                        ba.attn_raw,
                        ba.q_rstd,
                        ba.k_rstd,
                        nullptr
                    };
                    fused_f32_qk = kernels::try_launch_v71_attn_g1_fused_qk_fwd_fp32_h100(
                        fq_cfg,
                        fq_v,
                        stream
                    );
                }
                if (fused_f32_qk) {
                    lin(prec, BT_s, W, W, ba.attn_gated, b_ids.attn_out_w, -1, ba.attn_out_pre);
                } else {
                    const kernels::QkRmsNormFwdViews qv{
                        ba.qgkv,
                        pw(b_ids.q_norm),
                        pw(b_ids.k_norm),
                        ba.q_norm,
                        ba.k_norm,
                        ba.q_rstd,
                        ba.k_rstd
                    };
                    if (!h100_f32_ops ||
                        !kernels::try_launch_v71_qk_rmsnorm_fwd_f32_h100(qk_cfg, qv, stream)) {
                        kernels::launch_v71_qk_rmsnorm_fwd(qk_cfg, qv, stream);
                    }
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
                            BT_s,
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
                        if (!h100_tf32 ||
                            !kernels::try_launch_v71_attn_g1_fwd_tf32_h100(acfg, av, stream)) {
                            kernels::launch_v71_attn_g1_fwd(acfg, av, stream);
                        }
                        lin(prec, BT_s, W, W, ba.attn_gated, b_ids.attn_out_w, -1, ba.attn_out_pre);
                    }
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
                bool used_evt = false;
                if (is_h100 && (strip_i == 0 || ws.blocks[lu].h100_ff_pre_has_bias)) {
                    const kernels::H100Ff0GeluEvtArgs ff0_args{
                        BT_s,
                        F,
                        W,
                        ba.ln_ff_bf16,
                        params.bf16_ptr(b_ids.ff0_w),
                        pw(b_ids.ff0_b),
                        ba.ff_pre_bf16,
                        ba.ff_act_bf16
                    };
                    used_evt = kernels::try_launch_v71_ff0_fwd_bias_gelu_h100(ff0_args, stream);
                }
                if (strip_i == 0) {
                    ws.blocks[lu].h100_ff_pre_has_bias = used_evt;
                }
                if (!used_evt) {
                    lin_pre_bf16_out(BT_s, F, W, ba.ln_ff_bf16, b_ids.ff0_w, ba.ff_pre_bf16);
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
                    kernels::launch_v71_gelu_erff_fwd_bf16_g4({BT_s, F, true}, gv, stream);
                }
                lin_pre_bf16_out(BT_s, W, F, ba.ff_act_bf16, b_ids.ff2_w, ba.ff_out_pre_bf16);
                post_norm(
                    nullptr,
                    ba.ff_out_pre_bf16,
                    b_ids.post_ff_norm,
                    s_ff + 1,
                    ba.ff_post_rstd
                );
            } else {
                auto* lnf_bf = g4_w3 ? ba.ln_ff_bf16 : ws.bf16_b;
                auto* act_bf = g4_w3 ? ba.ff_act_bf16 : ws.bf16_b;
                const bool used_f32_evt = (h100_tf32 &&
                                           kernels::try_launch_v71_ff0_fwd_bias_gelu_tf32_h100(
                                               {BT_s,
                                                F,
                                                W,
                                                ba.ln_ff,
                                                pw(b_ids.ff0_w),
                                                pw(b_ids.ff0_b),
                                                ba.ff_pre,
                                                ba.ff_act},
                                               stream
                                           )) ||
                    (h100_fp32 &&
                     kernels::try_launch_v71_sgemm_tn_fp32_h100(
                         {BT_s,
                          F,
                          W,
                          ba.ln_ff,
                          pw(b_ids.ff0_w),
                          pw(b_ids.ff0_b),
                          ba.ff_act,
                          ba.ff_pre},
                         true,
                         stream
                     ));
                if (!used_f32_evt) {
                    lin_pre_bf(BT_s, F, W, ba.ln_ff, lnf_bf, b_ids.ff0_w, -1, ba.ff_pre);
                    gelu_fused(
                        BT_s,
                        F,
                        ba.ff_pre,
                        b_ids.ff0_b,
                        g4_w3 ? nullptr : ba.ff_act,
                        act_bf,
                        ba.ff_pre
                    );
                }
                lin_pre_bf(BT_s, W, F, ba.ff_act, act_bf, b_ids.ff2_w, -1, ba.ff_out_pre);
                post_norm(ba.ff_out_pre, nullptr, b_ids.post_ff_norm, s_ff + 1, ba.ff_post_rstd);
            }
        }

        // 3. Final encoder AttnRes + final RMSNorm.
        attnres_rms(
            cfg.sublayer_count(),
            ids.final_norm,
            enc_pre_s,
            enc_pre_bf_s,
            enc_fin_s,
            nullptr,
            enc_rstd_s,
            true
        );
    };
    for (int strip_i = 0; strip_i < num_strips; ++strip_i) {
        run_encoder_strip(strip_i);
    }
    if (use_strip) {
        detail::v71_pin_h100_l2_window(stream, nullptr, 0U, is_h100);
    }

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
            if (h100_tf32 && mode == PrecisionMode::Tf32 &&
                kernels::try_launch_v71_tf32_gemm_tn_h100(
                    {m, n, k, x, pw(w_id), (b_id >= 0) ? pw(b_id) : nullptr, y, false, nullptr, 0U},
                    stream
                )) {
                return;
            }
            if (h100_fp32 && mode == PrecisionMode::Fp32 &&
                kernels::try_launch_v71_sgemm_tn_fp32_h100(
                    {m, n, k, x, pw(w_id), (b_id >= 0) ? pw(b_id) : nullptr, y, nullptr},
                    false,
                    stream
                )) {
                return;
            }
            const detail::V71LinearFwdArgs args{
                &cublas_,
                mode,
                m,
                n,
                k,
                x,
                pw(w_id),
                nullptr,
                (b_id >= 0) ? pw(b_id) : nullptr,
                y,
                nullptr,
                false
            };
            detail::v71_linear_fwd(args, stream);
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
