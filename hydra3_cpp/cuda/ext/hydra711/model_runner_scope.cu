#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/v71_trainer_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/arch/g4_opt.cuh"
#include "hydra3/v71/arch/h100_ffn_evt.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/arch/h100_tf32.cuh"
#include "hydra3/v71/arch/h100_tf32_gemm.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "model_runner_scope.cuh"

namespace hydra3::v71 {

V71RunnerScope::V71RunnerScope(
    const V71PolicyParams& params_in,
    V71ForwardWorkspace& ws_in,
    CublasLtContext& cublas_in,
    int batch,
    cudaStream_t stream_in
)
    : params(params_in),
      ws(ws_in),
      cublas_(cublas_in),
      stream(stream_in),
      cfg(params_in.config()),
      ids(params_in.ids()),
      prec(params_in.precision()) {
    const auto& dev_prof = hydra3::query_device_profile();
    g4_bf16 = (prec == PrecisionMode::Bf16Sr) &&
        (dev_prof.is_g4 || (ws.prefer_bf16_vbank_inference && dev_prof.cc_major >= 9));
    is_h100 = dev_prof.is_h100;
    h100_tf32 = is_h100 && (prec == PrecisionMode::Tf32);
    h100_fp32 = is_h100 && (prec == PrecisionMode::Fp32);
    h100_f32_ops = h100_tf32 || h100_fp32;
    head_prec = (g4_bf16 || h100_tf32) ? PrecisionMode::Tf32 : PrecisionMode::Fp32;
    B = batch;
    BT = B * kTokenCount;
    W = cfg.width;
    H = cfg.heads;
    HD = cfg.head_dim();
    F = cfg.ff;
    Q_ar = cfg.attnres_queries();
    g4_w3 = g4_bf16 && ((W % 8) == 0) && ((F % 8) == 0) && (ws.v_bank_bf16 != nullptr);
    g4_w4 = g4_w3 && (HD == 64) && (ws.qgkv_bf16 != nullptr);
    w_sz = static_cast<std::size_t>(W);
    bt_w = static_cast<std::size_t>(BT) * w_sz;
    ar_q = pw(ids.attnres_q);
}

const float* V71RunnerScope::pw(int id) const noexcept {
    return params.f32_ptr(id);
}

void V71RunnerScope::lin_impl(
    bool precast,
    PrecisionMode mode,
    int m,
    int n,
    int k,
    const float* x,
    int w_id,
    int b_id,
    float* y
) {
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
        is_bf ? ws.bf16_act_a : nullptr,
        false
    };
    if (precast) {
        detail::v71_linear_fwd_precast_bf16(args, stream);
    } else {
        detail::v71_linear_fwd(args, stream);
    }
}

void V71RunnerScope::lin(
    PrecisionMode mode,
    int m,
    int n,
    int k,
    const float* x,
    int w_id,
    int b_id,
    float* y
) {
    lin_impl(false, mode, m, n, k, x, w_id, b_id, y);
}

void V71RunnerScope::lin_pre(int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
    lin_impl(g4_bf16, prec, m, n, k, x, w_id, b_id, y);
}

void V71RunnerScope::lin_pre_bf16_out(
    int m,
    int n,
    int k,
    const __nv_bfloat16* x_bf,
    int w_id,
    __nv_bfloat16* y_bf
) {
    constexpr auto kDef = GemmEpilogue::Default;
    const auto* wb = params.bf16_ptr(w_id);
    cublas_.linear_bf16(m, n, k, x_bf, wb, nullptr, y_bf, kDef, nullptr, stream);
}

void V71RunnerScope::f32_lin(int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
    lin(PrecisionMode::Fp32, m, n, k, x, w_id, b_id, y);
}

void V71RunnerScope::hd_lin(int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
    lin(head_prec, m, n, k, x, w_id, b_id, y);
}

void V71RunnerScope::rms(int rows, const float* x, int g_id, float* y, float* rstd, bool fuse) {
    const float* g = (g_id >= 0) ? pw(g_id) : nullptr;
    if (fuse && g4_bf16) {
        kernels::launch_v71_rmsnorm_fwd_bf16_g4(
            {rows, W, cfg.rms_eps, false},
            {x, g, y, ws.bf16_act_a, rstd},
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
}

void V71RunnerScope::gelu(int rows, int cols, const float* x, int b_id, float* y, bool fuse) {
    const float* b = (b_id >= 0) ? pw(b_id) : nullptr;
    if (fuse && g4_bf16) {
        kernels::launch_v71_gelu_erff_fwd_bf16_g4(
            {rows, cols, b != nullptr},
            {x, b, y, ws.bf16_act_a, nullptr, nullptr, nullptr},
            stream
        );
    } else if (
        h100_f32_ops &&
        kernels::try_launch_v71_gelu_erff_fwd_f32_h100(
            {rows, cols, b != nullptr},
            {x, b, y, nullptr, nullptr, nullptr},
            stream
        )
    ) {
        return;
    } else {
        kernels::launch_v71_gelu_erff_fwd(
            {rows, cols, b != nullptr},
            {x, b, y, nullptr, nullptr, nullptr},
            stream
        );
    }
}

void V71RunnerScope::attnres_rms(int s_idx, int g_id, float* ln_f32, bool is_final) {
    const auto su = static_cast<std::size_t>(s_idx);
    const kernels::SublayerAttnResConfig ac{BT, W, s_idx + 1, Q_ar, cfg.rms_eps};
    if (g4_w3) {
        const kernels::AttnResRmsNormBf16G4FwdViews v{
            ws.v_bank_bf16,
            ar_q + su * w_sz,
            pw(g_id),
            nullptr,
            is_final ? ln_f32 : nullptr,
            is_final ? nullptr : ws.bf16_act_a
        };
        kernels::launch_v71_attnres_rmsnorm_fwd_bf16_g4(ac, v, stream);
    } else if (h100_f32_ops) {
        const kernels::AttnResRmsNormF32H100Views v{
            ws.v_bank,
            ar_q + su * w_sz,
            pw(g_id),
            nullptr,
            ln_f32,
            nullptr,
            nullptr,
            nullptr,
            false
        };
        if (!kernels::try_launch_v71_attnres_rmsnorm_fwd_f32_h100(ac, v, stream)) {
            kernels::launch_v71_sublayer_attnres_fwd(
                ac,
                {ws.v_bank, ar_q + su * w_sz, ws.sub_out, nullptr, nullptr},
                stream
            );
            rms(BT, ws.sub_out, g_id, ln_f32, ws.rstd_tmp, !is_final);
        }
    } else {
        kernels::launch_v71_sublayer_attnres_fwd(
            ac,
            {ws.v_bank, ar_q + su * w_sz, ws.sub_out, nullptr, nullptr},
            stream
        );
        rms(BT, ws.sub_out, g_id, ln_f32, ws.rstd_tmp, !is_final);
    }
}

void V71RunnerScope::post_norm(const float* x, const __nv_bfloat16* x_bf, int g_id, int bank_idx) {
    const std::size_t off = static_cast<std::size_t>(bank_idx) * bt_w;
    if (g4_w3) {
        kernels::launch_v71_rmsnorm_fwd_bf16_g4(
            {BT, W, cfg.rms_eps, false},
            {x, pw(g_id), nullptr, ws.v_bank_bf16 + off, nullptr, x_bf},
            stream
        );
    } else {
        rms(BT, x, g_id, ws.v_bank + off, ws.rstd_tmp);
    }
}

}  // namespace hydra3::v71
