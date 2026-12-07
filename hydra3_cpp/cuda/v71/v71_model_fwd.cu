#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"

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

void v71_linear_fwd_precast_bf16(const V71LinearFwdArgs& a, cudaStream_t s);

namespace {

constexpr int kHelperThreads = 256;
constexpr unsigned int kMaxHelperBlocks = 1024U;

__global__ void __launch_bounds__(kHelperThreads, 4) v71_add_bias_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int rows,
    int cols
) {
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const auto cols_sz = static_cast<std::size_t>(cols);
    for (std::size_t i = tid; i < total; i += stride) {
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
    const std::size_t sw = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(width);
    const std::size_t total = static_cast<std::size_t>(batch) * sw;
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = tid; i < total; i += stride) {
        stem[i] += roles[i % sw];
    }
}

__global__ void __launch_bounds__(kHelperThreads, 4) v71_add_inplace_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    std::size_t numel
) {
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = tid; i < numel; i += stride) {
        dst[i] += src[i];
    }
}

[[nodiscard]] unsigned int helper_grid(std::size_t total) noexcept {
    const std::size_t need = (total + static_cast<std::size_t>(kHelperThreads) - 1U) /
        static_cast<std::size_t>(kHelperThreads);
    return static_cast<unsigned int>(std::min<std::size_t>(need, kMaxHelperBlocks));
}

}  // namespace

void v71_add_bias_f32(float* y, const float* bias, int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || y == nullptr || bias == nullptr) {
        return;
    }
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    v71_add_bias_f32_kernel<<<helper_grid(total), kHelperThreads, 0U, s>>>(y, bias, rows, cols);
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
    const std::size_t total = static_cast<std::size_t>(batch) * static_cast<std::size_t>(seq_len) *
        static_cast<std::size_t>(width);
    v71_add_roles_f32_kernel<<<helper_grid(total), kHelperThreads, 0U, s>>>(
        stem,
        roles,
        batch,
        seq_len,
        width
    );
}

void v71_add_inplace_f32(float* dst, const float* src, std::size_t numel, cudaStream_t s) {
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
        const std::size_t x_elems = static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.k);
        kernels::launch_v71_cast_f32_to_bf16(a.x_f32, a.bf16_x, x_elems, false, 0ULL, 0U, s);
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

V71ForwardWorkspace::V71ForwardWorkspace(
    V71ModelConfig cfg_in,
    int max_batch_in,
    int max_cands_in,
    PrecisionMode precision_in
)
    : cfg(cfg_in), precision(precision_in), max_batch(max_batch_in), max_cands(max_cands_in) {
    cfg.validate();
    if (max_batch <= 0) {
        throw std::invalid_argument("V71ForwardWorkspace max_batch must be positive");
    }
    if (max_cands < 0) {
        throw std::invalid_argument("V71ForwardWorkspace max_cands must be non-negative");
    }

    const auto b = static_cast<std::size_t>(max_batch);
    const auto bt = b * static_cast<std::size_t>(kTokenCount);
    const auto w = static_cast<std::size_t>(cfg.width);
    const auto h = static_cast<std::size_t>(cfg.heads);
    const auto f = static_cast<std::size_t>(cfg.ff);
    const auto q_ar = static_cast<std::size_t>(cfg.attnres_queries());
    const auto mc = static_cast<std::size_t>(max_cands);
    const auto ps = static_cast<std::size_t>(cfg.pma_seeds);

    ArenaPlanner p;
    const std::size_t o_vbank = p.reserve<float>(q_ar * bt * w, 64U);
    const std::size_t o_xnorm = p.reserve<float>(bt * w, 64U);
    const std::size_t o_rstd = p.reserve<float>(bt, 64U);
    const std::size_t o_qgkv = p.reserve<float>(bt * 4U * w, 64U);
    const std::size_t o_qnorm = p.reserve<float>(bt * w, 64U);
    const std::size_t o_knorm = p.reserve<float>(bt * w, 64U);
    const std::size_t o_qrstd = p.reserve<float>(bt * h, 64U);
    const std::size_t o_krstd = p.reserve<float>(bt * h, 64U);
    const std::size_t o_agated = p.reserve<float>(bt * w, 64U);
    const std::size_t o_subout = p.reserve<float>(bt * w, 64U);
    const std::size_t o_ffpre = p.reserve<float>(bt * f, 64U);
    const std::size_t o_ffact = p.reserve<float>(bt * f, 64U);
    const std::size_t o_encfin = p.reserve<float>(bt * w, 64U);

    const bool has_scorer = (!cfg.is_priv_critic && mc > 0U);
    const std::size_t o_ein = has_scorer ? p.reserve<float>(mc * 6U * w, 64U) : 0U;
    const std::size_t o_eh = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_eout = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_din = has_scorer ? p.reserve<float>(mc * 4U * w, 64U) : 0U;
    const std::size_t o_dout = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_sn0 = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_sh1 = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_srstd = has_scorer ? p.reserve<float>(mc, 64U) : 0U;
    const std::size_t o_zraw = has_scorer ? p.reserve<float>(mc, 64U) : 0U;

    const std::size_t o_pmak = p.reserve<float>(bt * w, 64U);
    const std::size_t o_pmav = p.reserve<float>(bt * w, 64U);
    const std::size_t o_pmap = p.reserve<float>(b * ps * w, 64U);
    const std::size_t o_ch0 = p.reserve<float>(b * w, 64U);
    const std::size_t o_ch1 = p.reserve<float>(b * w, 64U);
    const std::size_t o_cres = p.reserve<float>(b * w, 64U);
    const std::size_t o_cout = p.reserve<float>(b * w, 64U);
    const std::size_t o_priv = cfg.is_priv_critic ? p.reserve<float>(b * w, 64U) : 0U;

    f32_arena.allocate(p.total_bytes(256U));
    v_bank = f32_arena.at<float>(o_vbank);
    x_norm = f32_arena.at<float>(o_xnorm);
    rstd_tmp = f32_arena.at<float>(o_rstd);
    qgkv = f32_arena.at<float>(o_qgkv);
    q_norm = f32_arena.at<float>(o_qnorm);
    k_norm = f32_arena.at<float>(o_knorm);
    q_rstd = f32_arena.at<float>(o_qrstd);
    k_rstd = f32_arena.at<float>(o_krstd);
    attn_gated = f32_arena.at<float>(o_agated);
    sub_out = f32_arena.at<float>(o_subout);
    ff_pre = f32_arena.at<float>(o_ffpre);
    ff_act = f32_arena.at<float>(o_ffact);
    enc_final = f32_arena.at<float>(o_encfin);

    if (has_scorer) {
        edit_in = f32_arena.at<float>(o_ein);
        edit_h = f32_arena.at<float>(o_eh);
        edit_out = f32_arena.at<float>(o_eout);
        desc_in = f32_arena.at<float>(o_din);
        desc_out = f32_arena.at<float>(o_dout);
        score_n0 = f32_arena.at<float>(o_sn0);
        score_h1 = f32_arena.at<float>(o_sh1);
        score_rstd = f32_arena.at<float>(o_srstd);
        z_raw = f32_arena.at<float>(o_zraw);
    }

    pma_k = f32_arena.at<float>(o_pmak);
    pma_v = f32_arena.at<float>(o_pmav);
    pma_pool = f32_arena.at<float>(o_pmap);
    critic_h0 = f32_arena.at<float>(o_ch0);
    critic_h1 = f32_arena.at<float>(o_ch1);
    critic_res = f32_arena.at<float>(o_cres);
    critic_out = f32_arena.at<float>(o_cout);
    priv_proj_out = cfg.is_priv_critic ? f32_arena.at<float>(o_priv) : nullptr;

    if (precision == PrecisionMode::Bf16Sr) {
        const auto tw = static_cast<std::size_t>(cfg.token_width);
        const std::size_t enc_max = bt * std::max({tw, w, f});
        const std::size_t sc_max = has_scorer ? (mc * 6U * w) : 0U;
        const std::size_t need = std::max(enc_max, sc_max);
        ArenaPlanner bp;
        const std::size_t o_ba = bp.reserve<__nv_bfloat16>(need, 64U);
        bf16_arena.allocate(bp.total_bytes(256U));
        bf16_act_a = bf16_arena.at<__nv_bfloat16>(o_ba);
        bf16_act_b = nullptr;
    } else {
        bf16_act_a = nullptr;
        bf16_act_b = nullptr;
    }
}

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
    const bool g4_bf16 = (prec == PrecisionMode::Bf16Sr) && hydra3::query_device_profile().is_g4;
    const PrecisionMode head_prec = g4_bf16 ? PrecisionMode::Tf32 : PrecisionMode::Fp32;
    const int B = in.batch;
    const int BT = B * kTokenCount;
    const int W = cfg.width;
    const int H = cfg.heads;
    const int HD = cfg.head_dim();
    const int F = cfg.ff;
    const int Q_ar = cfg.attnres_queries();
    const auto w_sz = static_cast<std::size_t>(W);
    const std::size_t bt_w = static_cast<std::size_t>(BT) * w_sz;

    auto lin_impl = [&](bool precast,
                        PrecisionMode mode,
                        int m,
                        int n,
                        int k,
                        const float* x,
                        int w_id,
                        int b_id,
                        float* y) {
        const detail::V71LinearFwdArgs args{
            &cublas_,
            mode,
            m,
            n,
            k,
            x,
            params.f32_ptr(w_id),
            (mode == PrecisionMode::Bf16Sr) ? params.bf16_ptr(w_id) : nullptr,
            (b_id >= 0) ? params.f32_ptr(b_id) : nullptr,
            y,
            (mode == PrecisionMode::Bf16Sr) ? ws.bf16_act_a : nullptr,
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
    auto f32_lin = [&](int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
        lin(PrecisionMode::Fp32, m, n, k, x, w_id, b_id, y);
    };
    auto hd_lin = [&](int m, int n, int k, const float* x, int w_id, int b_id, float* y) {
        lin(head_prec, m, n, k, x, w_id, b_id, y);
    };
    auto rms = [&](int rows, const float* x, int g_id, float* y, float* rstd, bool fuse = false) {
        const float* g = (g_id >= 0) ? params.f32_ptr(g_id) : nullptr;
        if (fuse && g4_bf16) {
            kernels::launch_v71_rmsnorm_fwd_bf16_g4(
                {rows, W, cfg.rms_eps, false},
                {x, g, y, ws.bf16_act_a, rstd},
                stream
            );
        } else {
            kernels::launch_v71_rmsnorm_fwd({rows, W, cfg.rms_eps, false}, {x, g, y, rstd}, stream);
        }
    };
    auto gelu = [&](int rows, int cols, const float* x, int b_id, float* y, bool fuse = false) {
        const float* b = (b_id >= 0) ? params.f32_ptr(b_id) : nullptr;
        if (fuse && g4_bf16) {
            kernels::launch_v71_gelu_erff_fwd_bf16_g4(
                {rows, cols, b != nullptr},
                {x, b, y, ws.bf16_act_a, nullptr, nullptr, nullptr},
                stream
            );
        } else {
            kernels::launch_v71_gelu_erff_fwd(
                {rows, cols, b != nullptr},
                {x, b, y, nullptr, nullptr, nullptr},
                stream
            );
        }
    };
    const float* ar_q = params.f32_ptr(ids.attnres_q);
    auto attnres = [&](int s) {
        kernels::launch_v71_sublayer_attnres_fwd(
            {BT, W, s + 1, Q_ar, cfg.rms_eps},
            {ws.v_bank, ar_q + static_cast<std::size_t>(s) * w_sz, ws.sub_out, nullptr, nullptr},
            stream
        );
    };

    // 1. Stem: linear + roles + stem RMSNorm -> v_bank[0].
    lin(prec, BT, W, cfg.token_width, in.tokens_f32, ids.feat_w, ids.feat_b, ws.sub_out);
    detail::v71_add_roles_f32(ws.sub_out, params.f32_ptr(ids.roles), B, kTokenCount, W, stream);
    rms(BT, ws.sub_out, ids.stem_norm, ws.v_bank, ws.rstd_tmp);

    // 2. Depth blocks: Full 16-sublayer AttnRes + Peri-LN + Post-Norm G1 + QK-RMSNorm + erff FFN.
    for (int l = 0; l < cfg.depth; ++l) {
        const auto& b_ids = ids.blocks[static_cast<std::size_t>(l)];
        const int s_attn = 2 * l;
        const int s_ff = 2 * l + 1;

        attnres(s_attn);
        rms(BT, ws.sub_out, b_ids.norm_attn, ws.x_norm, ws.rstd_tmp, true);
        lin_pre(BT, 4 * W, W, ws.x_norm, b_ids.qgkv_w, -1, ws.qgkv);
        kernels::launch_v71_qk_rmsnorm_fwd(
            {BT, H, HD, 4 * W, cfg.rms_eps},
            {ws.qgkv,
             params.f32_ptr(b_ids.q_norm),
             params.f32_ptr(b_ids.k_norm),
             ws.q_norm,
             ws.k_norm,
             ws.q_rstd,
             ws.k_rstd},
            stream
        );
        if (g4_bf16) {
            const bool precast_attn = (HD == 64);
            kernels::launch_v71_attn_g1_fwd_tc_g4(
                {B, kTokenCount, H, HD, false},
                {ws.q_norm,
                 ws.k_norm,
                 ws.qgkv,
                 ws.attn_gated,
                 precast_attn ? ws.bf16_act_a : nullptr,
                 nullptr,
                 nullptr,
                 nullptr},
                stream
            );
            lin_impl(precast_attn, prec, BT, W, W, ws.attn_gated, b_ids.attn_out_w, -1, ws.sub_out);
        } else {
            kernels::launch_v71_attn_g1_fwd(
                {B, kTokenCount, H, HD, false},
                {ws.q_norm, ws.k_norm, ws.qgkv, ws.attn_gated, nullptr, nullptr, nullptr},
                stream
            );
            lin(prec, BT, W, W, ws.attn_gated, b_ids.attn_out_w, -1, ws.sub_out);
        }
        rms(BT,
            ws.sub_out,
            b_ids.post_attn_norm,
            ws.v_bank + static_cast<std::size_t>(s_attn + 1) * bt_w,
            ws.rstd_tmp);

        attnres(s_ff);
        rms(BT, ws.sub_out, b_ids.norm_ff, ws.x_norm, ws.rstd_tmp, true);
        lin_pre(BT, F, W, ws.x_norm, b_ids.ff0_w, -1, ws.ff_pre);
        gelu(BT, F, ws.ff_pre, b_ids.ff0_b, ws.ff_act, true);
        lin_pre(BT, W, F, ws.ff_act, b_ids.ff2_w, -1, ws.sub_out);
        rms(BT,
            ws.sub_out,
            b_ids.post_ff_norm,
            ws.v_bank + static_cast<std::size_t>(s_ff + 1) * bt_w,
            ws.rstd_tmp);
    }

    // 3. Final encoder AttnRes + final RMSNorm.
    attnres(cfg.sublayer_count());
    rms(BT, ws.sub_out, ids.final_norm, ws.enc_final, ws.rstd_tmp);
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
        lin(prec, eff_cap, W, 6 * W, ws.edit_in, ids.edit0_w, -1, ws.edit_out);
        gelu(eff_cap, W, ws.edit_out, ids.edit0_b, ws.edit_h, true);
        lin_pre(eff_cap, W, W, ws.edit_h, ids.edit2_w, -1, ws.edit_out);
        lin(prec, eff_cap, W, 4 * W, ws.desc_in, ids.desc_w, ids.desc_b, ws.desc_out);
        detail::v71_add_inplace_f32(
            ws.desc_out,
            ws.edit_out,
            static_cast<std::size_t>(eff_cap) * w_sz,
            stream
        );
        rms(eff_cap, ws.desc_out, -1, ws.score_n0, ws.score_rstd, true);
        lin_pre(eff_cap, W, W, ws.score_n0, ids.score1_w, -1, ws.edit_out);
        gelu(eff_cap, W, ws.edit_out, ids.score1_b, ws.score_h1);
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
            hd_lin(
                B,
                W,
                cfg.priv_feat_dim,
                in.priv_feats_f32,
                ids.priv_proj_w,
                -1,
                ws.priv_proj_out
            );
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
            {ws.critic_h0, ws.critic_res, params.f32_ptr(ids.simba_alpha), ws.critic_out, nullptr},
            stream
        );
        if (out.value_4c_out != nullptr) {
            f32_lin(
                B,
                cfg.critic_classes,
                W,
                ws.critic_out,
                ids.critic_4c_w,
                ids.critic_4c_b,
                out.value_4c_out
            );
            if (cfg.is_priv_critic) {
                f32_lin(
                    B,
                    cfg.critic_classes,
                    W,
                    ws.critic_out,
                    ids.priv_delta_w,
                    -1,
                    ws.priv_proj_out
                );
                const auto v4_n =
                    static_cast<std::size_t>(B) * static_cast<std::size_t>(cfg.critic_classes);
                detail::v71_add_inplace_f32(out.value_4c_out, ws.priv_proj_out, v4_n, stream);
            }
        }
        if (out.value_hl_out != nullptr) {
            f32_lin(
                B,
                cfg.hl_gauss_bins,
                W,
                ws.critic_out,
                ids.critic_hl_w,
                ids.critic_hl_b,
                out.value_hl_out
            );
        }
    }
}

}  // namespace hydra3::v71
