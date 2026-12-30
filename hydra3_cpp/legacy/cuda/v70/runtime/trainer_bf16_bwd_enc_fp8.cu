#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/trainer_internal.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/mxfp8_ffn_g4.cuh"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

namespace hydra3::detail {

bool backward_bf16_encoder_fp8_layer(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    int l,
    int c,
    int b_ch,
    int bs_ch,
    bool run_qkv_fp8,
    bool run_mxfp8_fused,
    bool use_ff0_pre_i8,
    cudaStream_t stream,
    cudaStream_t aux_stream,
    cudaEvent_t ev_fork,
    cudaEvent_t ev_join
) {
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int W = cfg.width;
    const int F = cfg.ff;
    const auto lu = static_cast<std::size_t>(l);
    const auto& b = ids.blocks[lu];
    const auto& fb = params.fp8().blocks[lu];
    const auto& sc = ws.fp8_scales;

    const std::size_t row_off =
        static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) * static_cast<std::size_t>(W);
    const std::size_t stat_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch);
    const std::size_t gate_off = stat_off * static_cast<std::size_t>(cfg.heads);
    const std::size_t qkv_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
        static_cast<std::size_t>(3 * W);
    const std::size_t ff_off =
        static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) * static_cast<std::size_t>(F);
    const std::size_t lse_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(b_ch) *
        static_cast<std::size_t>(cfg.heads * kTokenCount);
    __nv_bfloat16* d_res_c = ws.d_res + row_off;
    std::uint8_t* fp8_grad_res_c = ws.fp8_grad_res + row_off;

    const bool can_fork = (aux_stream != nullptr) && (ev_fork != nullptr) && (ev_join != nullptr);
    const bool has_aux_cublas = can_fork && (ws.cublas_aux_ptr != nullptr);
    CublasLtContext& cublas_dw = has_aux_cublas ? *ws.cublas_aux_ptr : cublas;
    const bool acc_dw = !(ws.overwrite_enc_dw_on_c0 && (c == 0));
    auto fork_aux = [&]() {
        cuda_check(cudaEventRecord(ev_fork, stream), "enc_bwd fork record");
        cuda_check(cudaStreamWaitEvent(aux_stream, ev_fork, 0), "enc_bwd fork wait");
    };
    auto join_aux = [&]() {
        cuda_check(cudaEventRecord(ev_join, aux_stream), "enc_bwd join record");
        cuda_check(cudaStreamWaitEvent(stream, ev_join, 0), "enc_bwd join wait");
    };

    // FFN backward in FP8 E5M2 x E4M3 (zero separate quantize passes).
    // Launch main-stream dX / elementwise consumers BEFORE low-priority aux_stream
    // dW GEMMs so the critical path claims SMs and reads L2-hot inputs first.
    // When ws.cublas_aux_ptr is provided, dW uses its own CublasLtContext and
    // overlaps concurrently with both dX and elementwise kernels on stream.
    const bool fork_dw = run_mxfp8_fused && can_fork;
    const bool use_sm120a_ffn =
        !run_mxfp8_fused && use_ff0_pre_i8 && kernels::sm120a_ffn_fused_supported(bs_ch, W, F);
    if (run_mxfp8_fused) {
        if (fork_dw) {
            fork_aux();
        }
        kernels::launch_mxfp8_ff1_dx_dgelu_bgrad_e5m2(
            fp8_grad_res_c,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResFf),
            fb.ff2_wt,
            fb.s_ff2_w,
            ws.ff0_pre_i8[lu] + ff_off,
            ws.fp8_grad_a,
            optim.grad(params, b.ff0_b),
            sc.inv_scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0),
            sc.amax_cur + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0),
            bs_ch,
            F,
            stream
        );
        kernels::launch_mxfp8_dw_fp32(
            fp8_grad_res_c,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResFf),
            ws.ff0_act_fp8[lu] + ff_off,
            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
            optim.grad(params, b.ff2_w),
            bs_ch,
            W,
            F,
            true,
            fork_dw ? aux_stream : stream
        );
        if (fork_dw) {
            join_aux();
        }
        if (fork_dw) {
            fork_aux();
        }
    } else if (use_sm120a_ffn) {
        if (can_fork) {
            fork_aux();
        }
        const int s_dres_ff = fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResFf);
        const int s_dff0 = fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0);
        if (query_device_profile().is_g4 && fb.ff2_wt != nullptr) {
            const kernels::Mxfp8FfnDxG4Params dx_p{
                fp8_grad_res_c,
                sc.scale + s_dres_ff,
                fb.ff2_wt,
                fb.s_ff2_w,
                ws.ff0_pre_i8[lu] + ff_off,
                ws.fp8_grad_a,
                optim.grad(params, b.ff0_b),
                sc.inv_scale + s_dff0,
                sc.amax_cur + s_dff0,
                bs_ch,
                W,
                F,
            };
            kernels::launch_mxfp8_ff2_dx_dgelu_bgrad_e5m2_sm120a_g4(dx_p, stream);
        } else {
            kernels::launch_mxfp8_ff2_dx_dgelu_bgrad_e5m2_sm120a(
                fp8_grad_res_c,
                sc.scale + s_dres_ff,
                fb.ff2_w,
                fb.s_ff2_w,
                ws.ff0_pre_i8[lu] + ff_off,
                ws.fp8_grad_a,
                optim.grad(params, b.ff0_b),
                sc.inv_scale + s_dff0,
                sc.amax_cur + s_dff0,
                bs_ch,
                W,
                F,
                stream
            );
        }
        cublas_dw.linear_bwd_dw_fp8_f32(
            bs_ch,
            W,
            F,
            fp8_grad_res_c,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResFf),
            ws.ff0_act_fp8[lu] + ff_off,
            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
            optim.grad(params, b.ff2_w),
            acc_dw,
            can_fork ? aux_stream : stream
        );
        if (can_fork) {
            join_aux();
        }
    } else {
        if (has_aux_cublas) {
            fork_aux();
        }
        cublas.linear_bwd_dx_fp8(
            bs_ch,
            W,
            F,
            fp8_grad_res_c,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResFf),
            fb.ff2_w,
            fb.s_ff2_w,
            ws.buf_3d_a,
            false,
            stream
        );
        if (!has_aux_cublas && can_fork) {
            fork_aux();
        }
        if (use_ff0_pre_i8) {
            kernels::launch_dgelu_bgrad_i8_to_fp8_e5m2(
                ws.buf_3d_a,
                ws.ff0_pre_i8[lu] + ff_off,
                ws.fp8_grad_a,
                optim.grad(params, b.ff0_b),
                sc.inv_scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0),
                sc.amax_cur + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0),
                bs_ch,
                F,
                stream
            );
        } else {
            kernels::launch_dgelu_bgrad_bf16_to_fp8_e5m2(
                ws.buf_3d_a,
                ws.ff0_pre[lu] + ff_off,
                ws.fp8_grad_a,
                optim.grad(params, b.ff0_b),
                sc.inv_scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0),
                sc.amax_cur + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0),
                bs_ch,
                F,
                stream
            );
        }
        cublas_dw.linear_bwd_dw_fp8_f32(
            bs_ch,
            W,
            F,
            fp8_grad_res_c,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResFf),
            ws.ff0_act_fp8[lu] + ff_off,
            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
            optim.grad(params, b.ff2_w),
            acc_dw,
            can_fork ? aux_stream : stream
        );
        if (can_fork) {
            join_aux();
        }
    }
    if (run_mxfp8_fused && F == 384) {
        kernels::launch_mxfp8_k384_dx_ln_bwd(
            ws.fp8_grad_a,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0),
            fb.ff0_wt,
            fb.s_ff0_w,
            ws.x_mid_blk[lu] + row_off,
            params.bf16(b.norm_ff_w),
            ws.ln_ff_mean[lu] + stat_off,
            ws.ln_ff_rstd[lu] + stat_off,
            d_res_c,
            optim.grad(params, b.norm_ff_w),
            optim.grad(params, b.norm_ff_b),
            optim.grad(params, b.attn_out_b),
            fp8_grad_res_c,
            sc.inv_scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResAttn),
            sc.amax_cur + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResAttn),
            bs_ch,
            stream
        );
        kernels::launch_mxfp8_dw_fp32(
            ws.fp8_grad_a,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0),
            ws.ln_ff_fp8[lu] + row_off,
            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
            optim.grad(params, b.ff0_w),
            bs_ch,
            F,
            W,
            true,
            fork_dw ? aux_stream : stream
        );
        if (fork_dw) {
            join_aux();
        }
    } else {
        if (!run_mxfp8_fused && has_aux_cublas) {
            fork_aux();
        }
        cublas.linear_bwd_dx_fp8(
            bs_ch,
            F,
            W,
            ws.fp8_grad_a,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0),
            fb.ff0_w,
            fb.s_ff0_w,
            ws.d_branch,
            false,
            stream
        );
        if (run_mxfp8_fused) {
            kernels::launch_mxfp8_dw_fp32(
                ws.fp8_grad_a,
                sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0),
                ws.ln_ff_fp8[lu] + row_off,
                sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                optim.grad(params, b.ff0_w),
                bs_ch,
                F,
                W,
                true,
                fork_dw ? aux_stream : stream
            );
            if (fork_dw) {
                join_aux();
            }
        } else if (!has_aux_cublas && can_fork) {
            fork_aux();
        }
        if (cfg.attn_res) {
            const int r_seglen = cfg.attn_res_seg_len();
            const int r_s = l / r_seglen;
            const __nv_bfloat16* d_res_sum_c =
                ws.d_res_summaries_bf16[static_cast<std::size_t>(r_s + 1)] + row_off;
            kernels::launch_ln_bwd_attnres_normff_bf16(
                ws.d_branch,
                ws.x_mid_blk[lu] + row_off,
                params.bf16(b.norm_ff_w),
                ws.ln_ff_mean[lu] + stat_off,
                ws.ln_ff_rstd[lu] + stat_off,
                ws.d_lnff_tmp + row_off,
                d_res_sum_c,
                nullptr,
                optim.grad(params, b.norm_ff_w),
                optim.grad(params, b.norm_ff_b),
                optim.grad(params, b.attn_out_b),
                fp8_grad_res_c,
                sc.inv_scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResAttn),
                sc.amax_cur + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResAttn),
                bs_ch,
                W,
                stream,
                ws.ln_bwd_partial
            );
        } else {
            kernels::launch_ln_bwd_bf16(
                ws.d_branch,
                ws.x_mid_blk[lu] + row_off,
                params.bf16(b.norm_ff_w),
                ws.ln_ff_mean[lu] + stat_off,
                ws.ln_ff_rstd[lu] + stat_off,
                d_res_c,
                optim.grad(params, b.norm_ff_w),
                optim.grad(params, b.norm_ff_b),
                bs_ch,
                W,
                true,
                stream,
                optim.grad(params, b.attn_out_b),
                fp8_grad_res_c,
                sc.inv_scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResAttn),
                sc.amax_cur + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResAttn),
                ws.ln_bwd_partial
            );
        }
        if (!run_mxfp8_fused) {
            cublas_dw.linear_bwd_dw_fp8_f32(
                bs_ch,
                F,
                W,
                ws.fp8_grad_a,
                sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0),
                ws.ln_ff_fp8[lu] + row_off,
                sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                optim.grad(params, b.ff0_w),
                acc_dw,
                can_fork ? aux_stream : stream
            );
            if (can_fork) {
                join_aux();
            }
        }
    }

    // Attention backward in FP8 E5M2 x E4M3 (zero separate quantize passes).
    if (run_mxfp8_fused) {
        if (fork_dw) {
            fork_aux();
        }
        kernels::launch_mxfp8_k128_dx_bf16(
            fp8_grad_res_c,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResAttn),
            fb.attn_out_wt,
            fb.s_attn_out_w,
            ws.d_branch,
            bs_ch,
            stream
        );
    } else {
        if (has_aux_cublas) {
            fork_aux();
        }
        cublas.linear_bwd_dx_fp8(
            bs_ch,
            W,
            W,
            fp8_grad_res_c,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResAttn),
            fb.attn_out_w,
            fb.s_attn_out_w,
            ws.d_branch,
            false,
            stream
        );
        if (!has_aux_cublas && can_fork) {
            fork_aux();
        }
    }
    if (run_qkv_fp8) {
        const int s_qkv = fp8_qkv_slot(cfg.depth, l);
        kernels::launch_attn_bwd_qkv_fp8_e4m3_g1_to_fp8_e5m2(
            ws.qkv_fp8[lu] + qkv_off,
            sc.scale + s_qkv,
            ws.d_branch,
            cfg.gated_attn ? (ws.attn_gate_probs[lu] + gate_off) : nullptr,
            ws.attn_lse[lu] + lse_off,
            ws.fp8_grad_a,
            sc.inv_scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DQkv),
            sc.amax_cur + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DQkv),
            cfg.gated_attn ? (ws.attn_gate_dz + gate_off) : nullptr,
            cfg.gated_attn ? optim.grad(params, b.attn_gate_b) : nullptr,
            b_ch,
            kTokenCount,
            cfg.heads,
            cfg.head_dim(),
            stream,
            optim.grad(params, b.qkv_b)
        );
    } else {
        if (cfg.gated_attn) {
            kernels::launch_g1_attn_gate_bwd_bf16(
                ws.d_branch,
                ws.attn_o[lu] + row_off,
                ws.attn_gate_probs[lu] + gate_off,
                ws.d_branch,
                ws.attn_gate_dz + gate_off,
                optim.grad(params, b.attn_gate_b),
                bs_ch,
                W,
                cfg.heads,
                stream
            );
        }
        kernels::launch_attn_bwd_qkv_bf16_to_fp8_e5m2(
            ws.qkv_saved[lu] + qkv_off,
            ws.d_branch,
            ws.attn_lse[lu] + lse_off,
            ws.fp8_grad_a,
            sc.inv_scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DQkv),
            sc.amax_cur + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DQkv),
            b_ch,
            kTokenCount,
            cfg.heads,
            cfg.head_dim(),
            stream,
            optim.grad(params, b.qkv_b),
            params.bf16(b.qkv_b)
        );
    }
    if (run_mxfp8_fused) {
        kernels::launch_mxfp8_dw_fp32(
            fp8_grad_res_c,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResAttn),
            ws.attn_o_fp8[lu] + row_off,
            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
            optim.grad(params, b.attn_out_w),
            bs_ch,
            W,
            W,
            true,
            fork_dw ? aux_stream : stream
        );
        if (fork_dw) {
            join_aux();
        }
    } else {
        cublas_dw.linear_bwd_dw_fp8_f32(
            bs_ch,
            W,
            W,
            fp8_grad_res_c,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResAttn),
            ws.attn_o_fp8[lu] + row_off,
            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
            optim.grad(params, b.attn_out_w),
            acc_dw,
            can_fork ? aux_stream : stream
        );
        if (can_fork) {
            join_aux();
        }
    }
    const int s_next_ff = fp8_bwd_slot(cfg.depth, l - 1, Fp8BwdSlot::DResFf);
    if (run_mxfp8_fused) {
        if (fork_dw) {
            fork_aux();
        }
        kernels::launch_mxfp8_k384_dx_ln_bwd(
            ws.fp8_grad_a,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DQkv),
            fb.qkv_wt,
            fb.s_qkv_w,
            ws.x_in_blk[lu] + row_off,
            params.bf16(b.norm_attn_w),
            ws.ln_attn_mean[lu] + stat_off,
            ws.ln_attn_rstd[lu] + stat_off,
            d_res_c,
            optim.grad(params, b.norm_attn_w),
            optim.grad(params, b.norm_attn_b),
            (l > 0) ? optim.grad(params, ids.blocks[lu - 1U].ff2_b) : nullptr,
            (l > 0) ? fp8_grad_res_c : nullptr,
            (l > 0) ? (sc.inv_scale + s_next_ff) : nullptr,
            (l > 0) ? (sc.amax_cur + s_next_ff) : nullptr,
            bs_ch,
            stream
        );
        kernels::launch_mxfp8_dw_fp32(
            ws.fp8_grad_a,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DQkv),
            ws.ln_attn_fp8[lu] + row_off,
            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn),
            optim.grad(params, b.qkv_w),
            bs_ch,
            3 * W,
            W,
            true,
            fork_dw ? aux_stream : stream
        );
        if (fork_dw) {
            join_aux();
        }
    } else {
        if (has_aux_cublas) {
            fork_aux();
        }
        cublas.linear_bwd_dx_fp8(
            bs_ch,
            3 * W,
            W,
            ws.fp8_grad_a,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DQkv),
            fb.qkv_w,
            fb.s_qkv_w,
            ws.d_branch,
            false,
            stream
        );
        if (!has_aux_cublas && can_fork) {
            fork_aux();
        }
        if (!cfg.attn_res) {
            if (cfg.gated_attn) {
                kernels::launch_g1_gate_proj_bwd_bf16(
                    ws.attn_gate_dz + gate_off,
                    ws.x_in_blk[lu] + row_off,
                    params.bf16(b.attn_gate_w),
                    d_res_c,
                    optim.grad(params, b.attn_gate_w),
                    bs_ch,
                    W,
                    cfg.heads,
                    stream
                );
            }
            kernels::launch_ln_bwd_bf16(
                ws.d_branch,
                ws.x_in_blk[lu] + row_off,
                params.bf16(b.norm_attn_w),
                ws.ln_attn_mean[lu] + stat_off,
                ws.ln_attn_rstd[lu] + stat_off,
                d_res_c,
                optim.grad(params, b.norm_attn_w),
                optim.grad(params, b.norm_attn_b),
                bs_ch,
                W,
                true,
                stream,
                (l > 0) ? optim.grad(params, ids.blocks[lu - 1U].ff2_b) : nullptr,
                (l > 0) ? fp8_grad_res_c : nullptr,
                (l > 0) ? (sc.inv_scale + s_next_ff) : nullptr,
                (l > 0) ? (sc.amax_cur + s_next_ff) : nullptr,
                ws.ln_bwd_partial
            );
        }
        // Launch QKV_dW on aux_stream; caller joins aux_stream after fused norm_attn + attnres_bwd.
        cublas_dw.linear_bwd_dw_fp8_f32(
            bs_ch,
            3 * W,
            W,
            ws.fp8_grad_a,
            sc.scale + fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DQkv),
            ws.ln_attn_fp8[lu] + row_off,
            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn),
            optim.grad(params, b.qkv_w),
            acc_dw,
            can_fork ? aux_stream : stream
        );
    }
    return false;
}

}  // namespace hydra3::detail
