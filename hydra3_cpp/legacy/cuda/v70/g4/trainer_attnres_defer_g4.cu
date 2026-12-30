#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/trainer_internal.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/trainer_bwd_g4.hpp"
#include "hydra3/kernels/g4/v7_attnres_defer_g4.cuh"

namespace hydra3::detail {

namespace {

struct DeferSlotView {
    __nv_bfloat16* dh = nullptr;
    float* dr = nullptr;
    float* c = nullptr;
};

[[nodiscard]] DeferSlotView final_slot(
    const PolicyTrainWorkspace& ws,
    std::size_t row_off,
    std::size_t stat_off
) noexcept {
    return {
        ws.attnres_g4_dh_final + row_off,
        ws.attnres_g4_dr_final + stat_off * 4U,
        ws.attnres_g4_c_final + stat_off * 4U,
    };
}

[[nodiscard]] DeferSlotView chunk_slot(const PolicyTrainWorkspace& ws, std::size_t idx) noexcept {
    return {
        ws.attnres_g4_dh_ch[idx],
        ws.attnres_g4_dr_ch[idx],
        ws.attnres_g4_c_ch[idx],
    };
}

void build_sources(
    const PolicyTrainWorkspace& ws,
    int l,
    int r_seglen,
    std::size_t row_off,
    kernels::AttnResPtrs<__nv_bfloat16>& sources,
    int& n_src
) noexcept {
    const int r_s = l / r_seglen;
    for (int i = 0; i <= r_s; ++i) {
        sources.ptr[i] = ws.res_summaries[static_cast<std::size_t>(i)] + row_off;
    }
    n_src = r_s + 1;
    if ((l % r_seglen) != 0) {
        sources.ptr[n_src] = ws.res_partial[static_cast<std::size_t>(l - 1)] + row_off;
        ++n_src;
    }
}

void fill_defer_common(
    const PolicyParams& params,
    PolicyOptimState& optim,
    const PolicyTrainWorkspace& ws,
    int l,
    std::size_t row_off,
    std::size_t stat_off,
    const G4DeferredAttnResNext& next,
    kernels::AttnResBwdDeferG4Params& p
) noexcept {
    const auto lu = static_cast<std::size_t>(l);
    const auto& cfg = params.config();
    const auto& ids = params.ids();
    const auto& b = ids.blocks[lu];
    build_sources(ws, l, cfg.attn_res_seg_len(), row_off, p.sources, p.num_sources);
    p.dy_ln = ws.d_branch;
    p.d_res_in = ws.d_lnff_tmp + row_off;
    p.ln_gamma = params.bf16(b.norm_attn_w);
    p.ln_mean = ws.ln_attn_mean[lu] + stat_off;
    p.ln_rstd = ws.ln_attn_rstd[lu] + stat_off;
    p.d_ln_gamma_f32 = optim.grad(params, b.norm_attn_w);
    p.d_ln_beta_f32 = optim.grad(params, b.norm_attn_b);
    p.gate_dz = cfg.gated_attn ? (ws.attn_gate_dz + stat_off * static_cast<std::size_t>(cfg.heads))
                               : nullptr;
    p.w_gate = cfg.gated_attn ? params.bf16(b.attn_gate_w) : nullptr;
    p.heads = cfg.gated_attn ? cfg.heads : 0;
    p.query = params.bf16(ids.attn_res_q) + lu * static_cast<std::size_t>(cfg.width);
    p.alpha = ws.res_alpha[lu] + stat_off * 5U;
    p.rms_inv = ws.res_rms_inv[lu] + stat_off * 5U;
    p.d_query_f32 = optim.grad(params, ids.attn_res_q) + lu * static_cast<std::size_t>(cfg.width);
    p.next_fp8_e5m2 = next.next_fp8;
    p.next_bgrad_f32 = next.prev_ff2_b;
    p.next_d_inv_scale = next.next_inv;
    p.next_d_amax_cur = next.next_amax;
}

void attach_ext(
    const PolicyParams& params,
    const PolicyTrainWorkspace& ws,
    int dst_idx,
    int src_layer,
    const DeferSlotView& slot,
    std::size_t stat_off,
    kernels::AttnResBwdDeferG4Params& p
) noexcept {
    const auto ql = static_cast<std::size_t>(src_layer);
    p.ext_dh[dst_idx] = slot.dh;
    p.ext_query[dst_idx] =
        params.bf16(params.ids().attn_res_q) + ql * static_cast<std::size_t>(params.config().width);
    p.ext_alpha[dst_idx] = ws.res_alpha[ql] + stat_off * 5U;
    p.ext_dr[dst_idx] = slot.dr;
    p.ext_c[dst_idx] = slot.c;
}

void attach_flush_def(
    const PolicyParams& params,
    const PolicyTrainWorkspace& ws,
    int dst_idx,
    int src_layer,
    const DeferSlotView& slot,
    std::size_t stat_off,
    kernels::AttnResBwdFlushG4Params& p
) noexcept {
    const auto ql = static_cast<std::size_t>(src_layer);
    p.def_dh[dst_idx] = slot.dh;
    p.def_query[dst_idx] =
        params.bf16(params.ids().attn_res_q) + ql * static_cast<std::size_t>(params.config().width);
    p.def_alpha[dst_idx] = ws.res_alpha[ql] + stat_off * 5U;
    p.def_dr[dst_idx] = slot.dr;
    p.def_c[dst_idx] = slot.c;
}

}  // namespace

bool g4_deferred_attnres_eligible(
    const ModelConfig& cfg,
    const PolicyTrainWorkspace& ws,
    int bs_ch,
    bool run_fp8,
    bool run_mxfp8_fused,
    bool can_fork,
    const G4EncBwdEvents* g4_ev
) noexcept {
    return cfg.attn_res && run_fp8 && !run_mxfp8_fused && query_device_profile().is_g4 &&
        can_fork && g4_ev != nullptr && cfg.width == 512 && cfg.depth == 8 &&
        cfg.attn_res_seg_len() == 2 && bs_ch > 0 && ws.attnres_g4_dh_final != nullptr &&
        ws.attnres_g4_dh_ch[0] != nullptr &&
        static_cast<std::size_t>(bs_ch) <= ws.attnres_g4_ch_rows && ws.fp8_grad_res != nullptr &&
        ws.fp8_grad_res_g4_alt != nullptr && ws.fp8_grad_a != nullptr &&
        ws.fp8_grad_a_g4_alt != nullptr;
}

bool launch_g4_deferred_attnres_final_bwd(
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    int chunk_idx,
    int bs_ch,
    bool top_fp8,
    cudaStream_t stream
) {
    const auto& cfg = params.config();
    const auto& ids = params.ids();
    const auto& sc = ws.fp8_scales;
    const auto du = static_cast<std::size_t>(cfg.depth);
    const std::size_t bs_u = static_cast<std::size_t>(bs_ch);
    const std::size_t row_off = static_cast<std::size_t>(chunk_idx) * bs_u * 512U;
    const std::size_t stat_off = static_cast<std::size_t>(chunk_idx) * bs_u;
    const int num_segs = (cfg.depth + cfg.attn_res_seg_len() - 1) / cfg.attn_res_seg_len();
    const int s_last_ff = fp8_bwd_slot(cfg.depth, cfg.depth - 1, Fp8BwdSlot::DResFf);
    const DeferSlotView fin = final_slot(ws, row_off, stat_off);

    kernels::AttnResBwdDeferG4Params p{};
    p.dy_ln = ws.d_encoded + row_off;
    p.ln_gamma = params.bf16(ids.norm_out_w);
    p.ln_mean = ws.norm_out_mean + stat_off;
    p.ln_rstd = ws.norm_out_rstd + stat_off;
    p.d_ln_gamma_f32 = optim.grad(params, ids.norm_out_w);
    p.d_ln_beta_f32 = optim.grad(params, ids.norm_out_b);
    p.num_sources = num_segs + 1;
    for (int i = 0; i <= num_segs; ++i) {
        p.sources.ptr[i] = ws.res_summaries[static_cast<std::size_t>(i)] + row_off;
    }
    p.query = params.bf16(ids.attn_res_q) + du * 512U;
    p.alpha = ws.res_alpha[du] + stat_off * 5U;
    p.rms_inv = ws.res_rms_inv[du] + stat_off * 5U;
    p.d_h_out = fin.dh;
    p.d_dr_out = fin.dr;
    p.d_c_out = fin.c;
    p.d_top_out = ws.d_res_summaries_bf16[static_cast<std::size_t>(num_segs)] + row_off;
    p.overwrite_top = true;
    p.d_query_f32 = optim.grad(params, ids.attn_res_q) + du * 512U;
    p.next_fp8_e5m2 = top_fp8 ? (ws.fp8_grad_res + row_off) : nullptr;
    p.next_bgrad_f32 = optim.grad(params, ids.blocks[du - 1U].ff2_b);
    p.next_d_inv_scale = top_fp8 ? (sc.inv_scale + s_last_ff) : nullptr;
    p.next_d_amax_cur = top_fp8 ? (sc.amax_cur + s_last_ff) : nullptr;
    p.rows = bs_ch;
    return kernels::launch_ln_bwd_attnres_bwd_defer_w512_g4(p, stream);
}

bool launch_g4_deferred_attnres_layer_bwd(
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    int layer,
    int chunk_idx,
    int bs_ch,
    const G4DeferredAttnResNext& next,
    cudaStream_t stream
) {
    if (layer < 2 || layer > 7) {
        return false;
    }
    const auto lu = static_cast<std::size_t>(layer);
    const auto& cfg = params.config();
    const auto& ids = params.ids();
    const auto& b = ids.blocks[lu];
    const std::size_t bs_u = static_cast<std::size_t>(bs_ch);
    const std::size_t row_off = static_cast<std::size_t>(chunk_idx) * bs_u * 512U;
    const std::size_t stat_off = static_cast<std::size_t>(chunk_idx) * bs_u;
    const DeferSlotView fin = final_slot(ws, row_off, stat_off);

    if (layer == 4 || layer == 2) {
        kernels::AttnResBwdFlushG4Params p{};
        build_sources(ws, layer, cfg.attn_res_seg_len(), row_off, p.sources, p.num_sources);
        for (int i = 0; i < p.num_sources; ++i) {
            p.d_sources_bf16.ptr[i] =
                ws.d_res_summaries_bf16[static_cast<std::size_t>(i)] + row_off;
        }
        p.dy_ln = ws.d_branch;
        p.d_res_in = ws.d_lnff_tmp + row_off;
        p.ln_gamma = params.bf16(b.norm_attn_w);
        p.ln_mean = ws.ln_attn_mean[lu] + stat_off;
        p.ln_rstd = ws.ln_attn_rstd[lu] + stat_off;
        p.d_ln_gamma_f32 = optim.grad(params, b.norm_attn_w);
        p.d_ln_beta_f32 = optim.grad(params, b.norm_attn_b);
        p.gate_dz = cfg.gated_attn
            ? (ws.attn_gate_dz + stat_off * static_cast<std::size_t>(cfg.heads))
            : nullptr;
        p.w_gate = cfg.gated_attn ? params.bf16(b.attn_gate_w) : nullptr;
        p.heads = cfg.gated_attn ? cfg.heads : 0;
        p.query = params.bf16(ids.attn_res_q) + lu * 512U;
        p.alpha = ws.res_alpha[lu] + stat_off * 5U;
        p.rms_inv = ws.res_rms_inv[lu] + stat_off * 5U;
        p.d_query_f32 = optim.grad(params, ids.attn_res_q) + lu * 512U;
        p.next_fp8_e5m2 = next.next_fp8;
        p.next_bgrad_f32 = next.prev_ff2_b;
        p.next_d_inv_scale = next.next_inv;
        p.next_d_amax_cur = next.next_amax;
        p.rows = bs_ch;
        if (layer == 4) {
            p.def_cnt = 4;
            p.overwrite = true;
            attach_flush_def(params, ws, 0, 8, fin, stat_off, p);
            attach_flush_def(params, ws, 1, 7, chunk_slot(ws, 0U), stat_off, p);
            attach_flush_def(params, ws, 2, 6, chunk_slot(ws, 1U), stat_off, p);
            attach_flush_def(params, ws, 3, 5, chunk_slot(ws, 2U), stat_off, p);
        } else {
            p.def_cnt = 1;
            p.overwrite = false;
            attach_flush_def(params, ws, 0, 3, chunk_slot(ws, 0U), stat_off, p);
        }
        return kernels::launch_ln_bwd_attnres_bwd_flush_w512_g4(p, stream);
    }

    kernels::AttnResBwdDeferG4Params p{};
    fill_defer_common(params, optim, ws, layer, row_off, stat_off, next, p);
    p.rows = bs_ch;
    const DeferSlotView dst =
        (layer == 7 || layer == 3) ? chunk_slot(ws, 0U) : chunk_slot(ws, (layer == 6) ? 1U : 2U);
    p.d_h_out = dst.dh;
    p.d_dr_out = dst.dr;
    p.d_c_out = dst.c;
    const int r_s = layer / 2;
    const int top_s = (layer == 6) ? r_s : (r_s + 1);
    p.d_top_out = ws.d_res_summaries_bf16[static_cast<std::size_t>(top_s)] + row_off;
    p.overwrite_top = (layer == 6);
    if (layer == 6) {
        p.ext_top_cnt = 2;
        attach_ext(params, ws, 0, 8, fin, stat_off, p);
        attach_ext(params, ws, 1, 7, chunk_slot(ws, 0U), stat_off, p);
    }
    return kernels::launch_ln_bwd_attnres_bwd_defer_w512_g4(p, stream);
}

}  // namespace hydra3::detail
