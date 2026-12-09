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

namespace hydra3::v71 {

namespace detail {

namespace {

constexpr int kHelperThreads = 256;
constexpr unsigned int kMaxHelperBlocks = 1024U;
using Sz = std::size_t;

__device__ __forceinline__ Sz g_tid() noexcept {
    return static_cast<Sz>(blockIdx.x) * static_cast<Sz>(blockDim.x) + static_cast<Sz>(threadIdx.x);
}

__device__ __forceinline__ Sz g_stride() noexcept {
    return static_cast<Sz>(gridDim.x) * static_cast<Sz>(blockDim.x);
}

__global__ void __launch_bounds__(kHelperThreads, 4) v71_add_bias_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int rows,
    int cols
) {
    const Sz cols_sz = static_cast<Sz>(cols), total = static_cast<Sz>(rows) * cols_sz;
    for (Sz i = g_tid(), st = g_stride(); i < total; i += st) {
        y[i] += bias[i % cols_sz];
    }
}

__global__ void __launch_bounds__(kHelperThreads, 4) v71_add_roles_f32_kernel(
    float* __restrict__ stem,
    const float* __restrict__ roles,
    int batch,
    int seq_len,
    int width
) {
    const Sz sw = static_cast<Sz>(seq_len) * static_cast<Sz>(width);
    const Sz total = static_cast<Sz>(batch) * sw;
    for (Sz i = g_tid(), st = g_stride(); i < total; i += st) {
        stem[i] += roles[i % sw];
    }
}

__global__ void __launch_bounds__(
    kHelperThreads,
    4
) v71_add_inplace_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, Sz numel) {
    for (Sz i = g_tid(), st = g_stride(); i < numel; i += st) {
        dst[i] += src[i];
    }
}

__global__ void __launch_bounds__(kHelperThreads, 4) v71_gather_token_slice_kernel(
    const float* __restrict__ enc_h,
    float* __restrict__ out,
    int batch,
    int start_tok,
    int count,
    int width
) {
    const Sz w_sz = static_cast<Sz>(width), cnt_sz = static_cast<Sz>(count);
    const Sz total = static_cast<Sz>(batch) * cnt_sz * w_sz;
    for (Sz i = g_tid(), st = g_stride(); i < total; i += st) {
        const Sz col = i % w_sz, bt = i / w_sz, b = bt / cnt_sz, t = bt - b * cnt_sz;
        const Sz src_idx =
            (b * static_cast<Sz>(kTokenCount) + static_cast<Sz>(start_tok) + t) * w_sz + col;
        out[i] = enc_h[src_idx];
    }
}

__global__ void __launch_bounds__(kHelperThreads, 4) v71_gather_b3_pair_kernel(
    const float* __restrict__ enc_h,
    float* __restrict__ b3_in,
    int batch,
    int width
) {
    const Sz w_sz = static_cast<Sz>(width), two_w = 2U * w_sz;
    const Sz total = static_cast<Sz>(batch) * two_w;
    for (Sz i = g_tid(), st = g_stride(); i < total; i += st) {
        const Sz b = i / two_w, off = i - b * two_w;
        const Sz tok = static_cast<Sz>((off < w_sz) ? kSelfSeatToken : kMatchToken);
        const Sz col = (off < w_sz) ? off : (off - w_sz);
        b3_in[i] = enc_h[(b * static_cast<Sz>(kTokenCount) + tok) * w_sz + col];
    }
}

[[nodiscard]] unsigned int helper_grid(Sz total) noexcept {
    const Sz need =
        (total + static_cast<Sz>(kHelperThreads) - 1U) / static_cast<Sz>(kHelperThreads);
    return static_cast<unsigned int>(std::min<Sz>(need, kMaxHelperBlocks));
}

}  // namespace

void v71_gather_token_slice(
    const float* enc_h,
    float* out,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t s
) {
    if (batch <= 0 || count <= 0 || width <= 0) {
        return;
    }
    if (hydra3::query_device_profile().arch_tier == hydra3::GpuArchTier::HopperH100 &&
        kernels::try_launch_v71_gather_token_slice_h100(
            enc_h,
            out,
            batch,
            start_tok,
            count,
            width,
            s
        )) {
        return;
    }
    const Sz n = static_cast<Sz>(batch) * static_cast<Sz>(count) * static_cast<Sz>(width);
    v71_gather_token_slice_kernel<<<helper_grid(n), kHelperThreads, 0U, s>>>(
        enc_h,
        out,
        batch,
        start_tok,
        count,
        width
    );
}

void v71_gather_b3_pair(const float* enc_h, float* b3_in, int batch, int width, cudaStream_t s) {
    if (batch <= 0 || width <= 0) {
        return;
    }
    const Sz n = static_cast<Sz>(batch) * 2U * static_cast<Sz>(width);
    v71_gather_b3_pair_kernel<<<helper_grid(n), kHelperThreads, 0U, s>>>(
        enc_h,
        b3_in,
        batch,
        width
    );
}

void v71_add_bias_f32(float* y, const float* bias, int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || y == nullptr || bias == nullptr) {
        return;
    }
    const Sz n = static_cast<Sz>(rows) * static_cast<Sz>(cols);
    v71_add_bias_f32_kernel<<<helper_grid(n), kHelperThreads, 0U, s>>>(y, bias, rows, cols);
}

void v71_add_roles_f32(
    float* stem,
    const float* roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t s
) {
    if (batch <= 0 || seq_len <= 0 || width <= 0 || stem == nullptr || roles == nullptr) {
        return;
    }
    if (hydra3::query_device_profile().arch_tier == hydra3::GpuArchTier::HopperH100 &&
        kernels::try_launch_v71_add_roles_f32_h100(stem, roles, batch, seq_len, width, s)) {
        return;
    }
    const Sz n = static_cast<Sz>(batch) * static_cast<Sz>(seq_len) * static_cast<Sz>(width);
    v71_add_roles_f32_kernel<<<helper_grid(n), kHelperThreads, 0U, s>>>(
        stem,
        roles,
        batch,
        seq_len,
        width
    );
}

void v71_add_inplace_f32(float* dst, const float* src, Sz numel, cudaStream_t s) {
    if (numel == 0U || dst == nullptr || src == nullptr) {
        return;
    }
    v71_add_inplace_f32_kernel<<<helper_grid(numel), kHelperThreads, 0U, s>>>(dst, src, numel);
}

void v71_linear_fwd(const V71LinearFwdArgs& a, cudaStream_t s) {
    if (a.m <= 0 || a.n <= 0 || a.k <= 0) {
        return;
    }
    const bool can_bf16 = (a.precision == PrecisionMode::Bf16Sr) && (a.w_bf16 != nullptr) &&
        (a.bf16_x != nullptr) && ((a.n % 8) == 0) && ((a.k % 8) == 0);
    if (can_bf16) {
        const Sz x_elems = static_cast<Sz>(a.m) * static_cast<Sz>(a.k);
        kernels::launch_v71_cast_f32_to_bf16(a.x_f32, a.bf16_x, x_elems, false, 0ULL, 0U, s);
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

    const GemmDtype dt = (a.precision == PrecisionMode::Tf32) ? GemmDtype::TF32 : GemmDtype::FP32;
    if (a.bias_f32 != nullptr && !a.accumulate) {
        const GemmKey key{a.m, a.n, a.k, dt, false, true, GemmEpilogue::Bias, false};
        a.cublas->gemm(key, a.x_f32, a.w_f32, a.y_f32, a.bias_f32, nullptr, s);
    } else {
        const GemmKey key{a.m, a.n, a.k, dt, false, true, GemmEpilogue::Default, a.accumulate};
        a.cublas->gemm(key, a.x_f32, a.w_f32, a.y_f32, nullptr, nullptr, s);
        if (a.bias_f32 != nullptr) {
            v71_add_bias_f32(a.y_f32, a.bias_f32, a.m, a.n, s);
        }
    }
}

}  // namespace detail

V71PolicyRunner::V71PolicyRunner(std::size_t cublas_ws_bytes, bool allow_inplace_reduction)
    : cublas_(cublas_ws_bytes, allow_inplace_reduction) {}

void V71PolicyRunner::forward(
    const V71PolicyParams& params,
    V71ForwardWorkspace& ws,
    const V71ForwardInputs& in,
    const V71ForwardOutputs& out,
    cudaStream_t stream
) {
    if (in.batch <= 0) {
        return;
    }
    if (params.precision() != ws.precision) {
        throw std::invalid_argument("V71PolicyRunner::forward precision mismatch");
    }
    if (in.batch > ws.max_batch || in.cand_cap > ws.max_cands || in.total_cands > in.cand_cap) {
        throw std::invalid_argument("V71PolicyRunner::forward exceeds workspace capacity");
    }
    if (in.tokens_f32 == nullptr) {
        throw std::invalid_argument("V71PolicyRunner::forward tokens_f32 is null");
    }

    const V71ModelConfig& cfg = params.config();
    const V71ParamIds& ids = params.ids();
    const PrecisionMode prec = params.precision();
    const auto& dev_prof = hydra3::query_device_profile();
    const bool g4_bf16 = (prec == PrecisionMode::Bf16Sr) &&
        (dev_prof.is_g4 || (ws.prefer_bf16_vbank_inference && dev_prof.cc_major >= 9));
    const bool is_h100 = dev_prof.is_h100;
    const bool h100_tf32 = is_h100 && (prec == PrecisionMode::Tf32);
    const bool h100_fp32 = is_h100 && (prec == PrecisionMode::Fp32);
    const bool h100_f32_ops = h100_tf32 || h100_fp32;
    const PrecisionMode head_prec =
        (g4_bf16 || h100_tf32) ? PrecisionMode::Tf32 : PrecisionMode::Fp32;
    const int B = in.batch, BT = B * kTokenCount, W = cfg.width, H = cfg.heads;
    const int HD = cfg.head_dim(), F = cfg.ff, Q_ar = cfg.attnres_queries();
    const bool g4_w3 = g4_bf16 && ((W % 8) == 0) && ((F % 8) == 0) && (ws.v_bank_bf16 != nullptr);
    const bool g4_w4 = g4_w3 && (HD == 64) && (ws.qgkv_bf16 != nullptr);
    const auto w_sz = static_cast<std::size_t>(W);
    const std::size_t bt_w = static_cast<std::size_t>(BT) * w_sz;
    auto pw = [&](int id) noexcept {
        return params.f32_ptr(id);
    };

    auto lin_impl = [&](bool precast,
                        PrecisionMode mode,
                        int m,
                        int n,
                        int k,
                        const float* x,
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
            is_bf ? ws.bf16_act_a : nullptr,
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
            lin_impl(false, mode, m, n, k, x, w_id, b_id, y);
        };
    auto lin_pre = [&](int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
        lin_impl(g4_bf16, prec, m, n, k, x, w_id, b_id, y);
    };
    auto lin_pre_bf16_out =
        [&](int m, int n, int k, const __nv_bfloat16* x_bf, int w_id, __nv_bfloat16* y_bf) {
            constexpr auto kDef = GemmEpilogue::Default;
            const auto* wb = params.bf16_ptr(w_id);
            cublas_.linear_bf16(m, n, k, x_bf, wb, nullptr, y_bf, kDef, nullptr, stream);
        };
    auto f32_lin = [&](int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
        lin(PrecisionMode::Fp32, m, n, k, x, w_id, b_id, y);
    };
    auto hd_lin = [&](int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
        lin(head_prec, m, n, k, x, w_id, b_id, y);
    };
    auto rms = [&](int rows, const float* x, int g_id, float* y, float* rstd, bool fuse = false) {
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
    };
    auto gelu = [&](int rows, int cols, const float* x, int b_id, float* y, bool fuse = false) {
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
    };
    const float* ar_q = pw(ids.attnres_q);
    auto attnres_rms = [&](int s_idx, int g_id, float* ln_f32, bool is_final) {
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
    };
    auto post_norm = [&](const float* x, const __nv_bfloat16* x_bf, int g_id, int bank_idx) {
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
    };

    // 1. Stem: linear + roles + stem RMSNorm -> v_bank[0] (or v_bank_bf16[0]).
    lin(prec, BT, W, cfg.token_width, in.tokens_f32, ids.feat_w, ids.feat_b, ws.sub_out);
    bool fused_stem = false;
    if (is_h100 && g4_w3) {
        const kernels::StemRolesNormH100Views sv{
            ws.sub_out,
            pw(ids.roles),
            pw(ids.stem_norm),
            ws.v_bank_bf16,
            nullptr,
            B,
            kTokenCount,
            W,
            cfg.rms_eps
        };
        fused_stem = kernels::try_launch_v71_stem_roles_rmsnorm_fwd_h100(sv, stream);
    }
    if (!fused_stem) {
        detail::v71_add_roles_f32(ws.sub_out, pw(ids.roles), B, kTokenCount, W, stream);
        post_norm(ws.sub_out, nullptr, ids.stem_norm, 0);
    }

    // 2. Depth blocks: Full 16-sublayer AttnRes + Peri-LN + Post-Norm G1 + QK-RMSNorm + erff FFN.
    const kernels::AttnG1Config acfg{B, kTokenCount, H, HD, false};
    const kernels::QkRmsNormConfig qk_cfg{BT, H, HD, 4 * W, cfg.rms_eps};
    for (int l = 0; l < cfg.depth; ++l) {
        const auto& b_ids = ids.blocks[static_cast<std::size_t>(l)];
        const int s_attn = 2 * l, s_ff = 2 * l + 1;

        attnres_rms(s_attn, b_ids.norm_attn, ws.x_norm, false);
        if (g4_w4) {
            lin_pre_bf16_out(BT, 4 * W, W, ws.bf16_act_a, b_ids.qgkv_w, ws.qgkv_bf16);
            const kernels::AttnG1FusedQkConfig
                fq_cfg{B, kTokenCount, H, HD, 0.125F, cfg.rms_eps, false};
            const kernels::AttnG1FusedQkFwdViews fq_v{
                ws.qgkv_bf16,
                pw(b_ids.q_norm),
                pw(b_ids.k_norm),
                ws.bf16_act_a,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr
            };
            if (!is_h100 ||
                !kernels::try_launch_v71_attn_g1_fused_qk_fwd_h100(fq_cfg, fq_v, stream)) {
                const kernels::QkRmsNormBf16G4FwdViews qv{
                    ws.qgkv_bf16,
                    pw(b_ids.q_norm),
                    pw(b_ids.k_norm),
                    ws.q_norm_bf16,
                    ws.k_norm_bf16
                };
                kernels::launch_v71_qk_rmsnorm_fwd_bf16_g4(qk_cfg, qv, stream);
                kernels::AttnG1TcG4FwdViews av{};
                av.out_gated_bf16 = ws.bf16_act_a;
                av.q_norm_bf16 = ws.q_norm_bf16;
                av.k_norm_bf16 = ws.k_norm_bf16;
                av.qgkv_bf16 = ws.qgkv_bf16;
                kernels::launch_v71_attn_g1_fwd_tc_g4(acfg, av, stream);
            }
            lin_pre_bf16_out(BT, W, W, ws.bf16_act_a, b_ids.attn_out_w, ws.act_bf16_out);
            post_norm(nullptr, ws.act_bf16_out, b_ids.post_attn_norm, s_attn + 1);
        } else {
            lin_pre(BT, 4 * W, W, ws.x_norm, b_ids.qgkv_w, -1, ws.qgkv);
            bool fused_f32_qk = false;
            if (h100_tf32) {
                const kernels::AttnG1FusedQkTf32Config
                    fq_cfg{B, kTokenCount, H, HD, cfg.rms_eps, false};
                const kernels::AttnG1FusedQkTf32FwdViews fq_v{
                    ws.qgkv,
                    pw(b_ids.q_norm),
                    pw(b_ids.k_norm),
                    ws.attn_gated,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr
                };
                fused_f32_qk =
                    kernels::try_launch_v71_attn_g1_fused_qk_fwd_tf32_h100(fq_cfg, fq_v, stream);
            } else if (h100_fp32) {
                const kernels::AttnG1FusedQkTf32Config
                    fq_cfg{B, kTokenCount, H, HD, cfg.rms_eps, false};
                const kernels::AttnG1FusedQkFp32FwdViews fq_v{
                    ws.qgkv,
                    pw(b_ids.q_norm),
                    pw(b_ids.k_norm),
                    ws.attn_gated
                };
                fused_f32_qk =
                    kernels::try_launch_v71_attn_g1_fused_qk_fwd_fp32_h100(fq_cfg, fq_v, stream);
            }
            if (fused_f32_qk) {
                lin(prec, BT, W, W, ws.attn_gated, b_ids.attn_out_w, -1, ws.sub_out);
            } else {
                const kernels::QkRmsNormFwdViews qv{
                    ws.qgkv,
                    pw(b_ids.q_norm),
                    pw(b_ids.k_norm),
                    ws.q_norm,
                    ws.k_norm,
                    ws.q_rstd,
                    ws.k_rstd
                };
                if (!h100_f32_ops ||
                    !kernels::try_launch_v71_qk_rmsnorm_fwd_f32_h100(qk_cfg, qv, stream)) {
                    kernels::launch_v71_qk_rmsnorm_fwd(qk_cfg, qv, stream);
                }
                if (g4_bf16) {
                    const bool precast_attn = (HD == 64), zero_f32 = g4_w3 && precast_attn;
                    const kernels::AttnG1TcG4FwdViews av{
                        ws.q_norm,
                        ws.k_norm,
                        ws.qgkv,
                        zero_f32 ? nullptr : ws.attn_gated,
                        precast_attn ? ws.bf16_act_a : nullptr
                    };
                    kernels::launch_v71_attn_g1_fwd_tc_g4(acfg, av, stream);
                    lin_impl(
                        precast_attn,
                        prec,
                        BT,
                        W,
                        W,
                        ws.attn_gated,
                        b_ids.attn_out_w,
                        -1,
                        ws.sub_out
                    );
                } else {
                    const kernels::AttnG1FwdViews av{ws.q_norm, ws.k_norm, ws.qgkv, ws.attn_gated};
                    if (!h100_tf32 ||
                        !kernels::try_launch_v71_attn_g1_fwd_tf32_h100(acfg, av, stream)) {
                        kernels::launch_v71_attn_g1_fwd(acfg, av, stream);
                    }
                    lin(prec, BT, W, W, ws.attn_gated, b_ids.attn_out_w, -1, ws.sub_out);
                }
            }
            post_norm(ws.sub_out, nullptr, b_ids.post_attn_norm, s_attn + 1);
        }

        attnres_rms(s_ff, b_ids.norm_ff, ws.x_norm, false);
        if (g4_w4) {
            const bool used_evt = is_h100 &&
                kernels::try_launch_v71_ff0_fwd_bias_gelu_h100(
                                      {BT,
                                       F,
                                       W,
                                       ws.bf16_act_a,
                                       params.bf16_ptr(b_ids.ff0_w),
                                       pw(b_ids.ff0_b),
                                       nullptr,
                                       ws.act_bf16_out},
                                      stream
                );
            if (used_evt) {
                lin_pre_bf16_out(BT, W, F, ws.act_bf16_out, b_ids.ff2_w, ws.bf16_act_a);
                post_norm(nullptr, ws.bf16_act_a, b_ids.post_ff_norm, s_ff + 1);
            } else {
                lin_pre_bf16_out(BT, F, W, ws.bf16_act_a, b_ids.ff0_w, ws.act_bf16_out);
                kernels::GeluBf16G4Views gv{};
                gv.bias = pw(b_ids.ff0_b);
                gv.y_bf16_out = ws.bf16_act_a;
                gv.x_bf16_in = ws.act_bf16_out;
                kernels::launch_v71_gelu_erff_fwd_bf16_g4({BT, F, true}, gv, stream);
                lin_pre_bf16_out(BT, W, F, ws.bf16_act_a, b_ids.ff2_w, ws.act_bf16_out);
                post_norm(nullptr, ws.act_bf16_out, b_ids.post_ff_norm, s_ff + 1);
            }
        } else {
            const bool used_f32_evt =
                (h100_tf32 &&
                 kernels::try_launch_v71_ff0_fwd_bias_gelu_tf32_h100(
                     {BT, F, W, ws.x_norm, pw(b_ids.ff0_w), pw(b_ids.ff0_b), nullptr, ws.ff_act},
                     stream
                 )) ||
                (h100_fp32 &&
                 kernels::try_launch_v71_sgemm_tn_fp32_h100(
                     {BT, F, W, ws.x_norm, pw(b_ids.ff0_w), pw(b_ids.ff0_b), ws.ff_act, nullptr},
                     true,
                     stream
                 ));
            if (!used_f32_evt) {
                lin_pre(BT, F, W, ws.x_norm, b_ids.ff0_w, -1, ws.ff_pre);
                gelu(BT, F, ws.ff_pre, b_ids.ff0_b, g4_w3 ? nullptr : ws.ff_act, true);
            }
            lin_pre(BT, W, F, ws.ff_act, b_ids.ff2_w, -1, ws.sub_out);
            post_norm(ws.sub_out, nullptr, b_ids.post_ff_norm, s_ff + 1);
        }
    }

    // 3. Final encoder AttnRes + final RMSNorm.
    attnres_rms(cfg.sublayer_count(), ids.final_norm, ws.enc_final, true);
    if (out.enc_final_out != nullptr && out.enc_final_out != ws.enc_final) {
        cuda_check(
            cudaMemcpyAsync(
                out.enc_final_out,
                ws.enc_final,
                bt_w * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ),
            "V71PolicyRunner copy enc_final"
        );
    }

    // 4. Cleaned v7.1 Edit Scorer + Gemma-2 Logit Soft-Cap.
    const int eff_cap = std::max(in.cand_cap, in.total_cands);
    if (!cfg.is_priv_critic && in.desc_i8 != nullptr && out.logits_out != nullptr && eff_cap > 0) {
        kernels::launch_v71_scorer_edit_gather_fwd(
            {B, in.total_cands, eff_cap, W, cfg.token_width, cfg.logit_softcap, cfg.rms_eps},
            {in.tokens_f32,
             ws.enc_final,
             in.desc_i8,
             in.offsets,
             in.legal_count,
             params.f32_ptr(ids.kind_emb),
             params.f32_ptr(ids.null_tile),
             ws.edit_in,
             ws.desc_in},
            stream
        );
        if (!(h100_fp32 &&
              kernels::try_launch_v71_sgemm_tn_fp32_h100(
                  {eff_cap,
                   W,
                   6 * W,
                   ws.edit_in,
                   pw(ids.edit0_w),
                   pw(ids.edit0_b),
                   ws.edit_h,
                   nullptr},
                  true,
                  stream
              ))) {
            lin(prec, eff_cap, W, 6 * W, ws.edit_in, ids.edit0_w, -1, ws.edit_out);
            gelu(eff_cap, W, ws.edit_out, ids.edit0_b, ws.edit_h, true);
        }
        lin_pre(eff_cap, W, W, ws.edit_h, ids.edit2_w, -1, ws.edit_out);
        lin(prec, eff_cap, W, 4 * W, ws.desc_in, ids.desc_w, ids.desc_b, ws.desc_out);
        bool fused_sc_n0 = false;
        if (is_h100 && (g4_bf16 || h100_f32_ops)) {
            const kernels::ScorerAddNormH100Views scv{
                ws.desc_out,
                ws.edit_out,
                nullptr,
                ws.score_n0,
                g4_bf16 ? ws.bf16_act_a : nullptr,
                ws.score_rstd,
                eff_cap,
                W,
                cfg.rms_eps
            };
            fused_sc_n0 = kernels::try_launch_v71_scorer_add_rmsnorm_fwd_h100(scv, stream);
        }
        if (!fused_sc_n0) {
            detail::v71_add_inplace_f32(
                ws.desc_out,
                ws.edit_out,
                static_cast<std::size_t>(eff_cap) * w_sz,
                stream
            );
            rms(eff_cap, ws.desc_out, -1, ws.score_n0, ws.score_rstd, true);
        }
        if (!(h100_fp32 &&
              kernels::try_launch_v71_sgemm_tn_fp32_h100(
                  {eff_cap,
                   W,
                   W,
                   ws.score_n0,
                   pw(ids.score1_w),
                   pw(ids.score1_b),
                   ws.score_h1,
                   nullptr},
                  true,
                  stream
              ))) {
            lin_pre(eff_cap, W, W, ws.score_n0, ids.score1_w, -1, ws.edit_out);
            gelu(eff_cap, W, ws.edit_out, ids.score1_b, ws.score_h1);
        }
        kernels::launch_v71_scorer_dot_softcap_fwd(
            {in.total_cands, eff_cap, W, cfg.logit_softcap, cfg.rms_eps},
            {ws.score_h1, params.f32_ptr(ids.score3_w), ws.score_rstd, ws.z_raw, out.logits_out},
            stream
        );
    }

    // 5. PMA-4 + SimBaV2 + 4c/21-bin HL-Gauss Critic (+ optional C1 privileged residual),
    // strictly IEEE FP32 across all PrecisionModes.
    if (out.value_4c_out != nullptr || out.value_hl_out != nullptr) {
        hd_lin(BT, W, W, ws.enc_final, ids.pma_k_w, -1, ws.pma_k);
        hd_lin(BT, W, W, ws.enc_final, ids.pma_v_w, -1, ws.pma_v);
        kernels::launch_v71_pma4_fwd(
            {B, kTokenCount, cfg.pma_seeds, H, HD},
            {params.f32_ptr(ids.pma_q), ws.pma_k, ws.pma_v, ws.pma_pool, nullptr},
            stream
        );
        hd_lin(B, W, cfg.pma_seeds * W, ws.pma_pool, ids.pma_out_w, ids.pma_out_b, ws.critic_h0);
        if (cfg.is_priv_critic && in.priv_feats_f32 != nullptr) {
            const int pd = cfg.priv_feat_dim;
            hd_lin(B, W, pd, in.priv_feats_f32, ids.priv_proj_w, -1, ws.priv_proj_out);
            detail::v71_add_inplace_f32(
                ws.critic_h0,
                ws.priv_proj_out,
                static_cast<std::size_t>(B) * w_sz,
                stream
            );
        }
        hd_lin(B, W, W, ws.critic_h0, ids.simba_w1, -1, ws.critic_res);
        gelu(B, W, ws.critic_res, -1, ws.critic_h1);
        hd_lin(B, W, W, ws.critic_h1, ids.simba_w2, -1, ws.critic_res);
        kernels::launch_v71_simbav2_fwd(
            {B, W, cfg.rms_eps},
            {ws.critic_h0, ws.critic_res, pw(ids.simba_alpha), ws.critic_out, nullptr},
            stream
        );
        const int c4 = cfg.critic_classes, hb = cfg.hl_gauss_bins;
        if (out.value_4c_out != nullptr) {
            f32_lin(B, c4, W, ws.critic_out, ids.critic_4c_w, ids.critic_4c_b, out.value_4c_out);
            if (cfg.is_priv_critic) {
                f32_lin(B, c4, W, ws.critic_out, ids.priv_delta_w, -1, ws.priv_proj_out);
                const auto v4_n = static_cast<std::size_t>(B) * static_cast<std::size_t>(c4);
                detail::v71_add_inplace_f32(out.value_4c_out, ws.priv_proj_out, v4_n, stream);
            }
        }
        if (out.value_hl_out != nullptr) {
            f32_lin(B, hb, W, ws.critic_out, ids.critic_hl_w, ids.critic_hl_b, out.value_hl_out);
        }
    }

    // 6. Optional Separate-Bilinear Belief Heads (B1, B2a, B2b) for test-time search.
    // Reuses finished encoder/critic workspace buffers (x_norm, pma_k, pma_v, sub_out) -> 0 extra VRAM.
    const bool want_b1 = (out.b1_logits_out != nullptr);
    const bool want_b2a = (out.b2a_logits_out != nullptr);
    const bool want_b2b = (out.b2b_logits_out != nullptr);
    if ((want_b1 || want_b2a || want_b2b) && cfg.enable_belief_heads && !cfg.is_priv_critic) {
        const int R = cfg.belief_rank;
        if (R > 0 && (kTileFaces * R) <= (kTokenCount * W)) {
            auto gather_sl = [&](int start, int cnt) {
                detail::v71_gather_token_slice(ws.enc_final, ws.x_norm, B, start, cnt, W, stream);
            };
            float* b1_tile = ws.pma_k;
            float* b2b_tile = ws.pma_v;
            float* b1_seat = ws.sub_out;
            float* b2b_seat = ws.sub_out +
                static_cast<std::size_t>(B) * static_cast<std::size_t>(kSeatTokens) *
                    static_cast<std::size_t>(R);
            if (want_b1 || want_b2b) {
                gather_sl(0, kTileFaces);
                if (want_b1) {
                    hd_lin(B * kTileFaces, R, W, ws.x_norm, ids.b1_tile_w, -1, b1_tile);
                }
                if (want_b2b) {
                    hd_lin(B * kTileFaces, R, W, ws.x_norm, ids.b2b_tile_w, -1, b2b_tile);
                }
            }
            if (want_b1) {
                gather_sl(kSelfSeatToken, kSeatTokens);
                hd_lin(B * kSeatTokens, R, W, ws.x_norm, ids.b1_seat_w, -1, b1_seat);
            }
            if (want_b2a || want_b2b) {
                gather_sl(kSelfSeatToken + 1, 3);
                if (want_b2a) {
                    f32_lin(B * 3, 1, W, ws.x_norm, ids.b2a_w, ids.b2a_b, out.b2a_logits_out);
                }
                if (want_b2b) {
                    hd_lin(B * 3, R, W, ws.x_norm, ids.b2b_seat_w, -1, b2b_seat);
                }
            }
            if (want_b1 || want_b2b) {
                const kernels::BeliefV71Config bcfg{
                    B,
                    R,
                    0.0F,
                    0.0F,
                    0.0F,
                    0.0F,
                    0.0F,
                    cfg.hl_gauss_bins,
                    cfg.b3_outcome_classes
                };
                const kernels::BeliefV71FwdViews bv{
                    want_b1 ? b1_tile : nullptr,
                    want_b1 ? b1_seat : nullptr,
                    want_b1 ? pw(ids.b1_bias) : nullptr,
                    want_b2b ? b2b_tile : nullptr,
                    want_b2b ? b2b_seat : nullptr,
                    want_b2b ? pw(ids.b2b_bias) : nullptr,
                    out.b1_logits_out,
                    out.b2b_logits_out
                };
                kernels::launch_v71_belief_bilinear_fwd(bcfg, bv, stream);
            }
        }
    }
}

}  // namespace hydra3::v71
