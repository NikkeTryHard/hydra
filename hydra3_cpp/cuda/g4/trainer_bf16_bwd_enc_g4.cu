#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/trainer_internal.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/mxfp8_dw_g4.cuh"
#include "hydra3/kernels/g4/mxfp8_ffn_g4.cuh"
#include "hydra3/kernels/g4/trainer_bwd_g4.hpp"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

namespace hydra3::detail {

namespace {

struct G4ChunkState {
    CublasLtContext& cublas;
    CublasLtContext& cublas_aux;
    const PolicyParams& params;
    PolicyOptimState& optim;
    PolicyTrainWorkspace& ws;
    int chunk_idx;
    int b_ch;
    int bs_ch;
    int w;
    int f;
    bool run_qkv_fp8;
    bool use_ff0_pre_i8;
    bool use_sm120a_ffn;
    bool acc_dw;
    std::size_t row_off;
    std::size_t stat_off;
    std::size_t gate_off;
    std::size_t qkv_off;
    std::size_t ff_off;
    std::size_t lse_off;
    std::uint8_t* res_ping[2];
    std::uint8_t* a_ping[2];
    cudaStream_t stream;
    cudaStream_t aux_stream;
    const G4EncBwdEvents& ev;
    bool res_busy[2]{false, false};
    bool a_busy[2]{false, false};
    bool dz_busy = false;

    [[nodiscard]] float* grad(int id) const noexcept {
        return optim.grad(params, id);
    }

    void fork_aux() const {
        cuda_check(cudaEventRecord(ev.ev_fork, stream), "g4_enc_bwd fork record");
        cuda_check(cudaStreamWaitEvent(aux_stream, ev.ev_fork, 0), "g4_enc_bwd fork wait");
    }

    void wait_ev(bool& busy, cudaEvent_t e, const char* tag) const {
        if (busy) {
            cuda_check(cudaStreamWaitEvent(stream, e, 0), tag);
            busy = false;
        }
    }

    void mark_ev(bool& busy, cudaEvent_t e, const char* tag) const {
        cuda_check(cudaEventRecord(e, aux_stream), tag);
        busy = true;
    }

    void dx_fp8(
        int n,
        int k,
        const std::uint8_t* dy,
        int s_dy,
        const std::uint8_t* w_e4m3,
        const std::uint8_t* w_e4m3_t,
        const float* s_w,
        __nv_bfloat16* dx
    ) const {
        if (w_e4m3_t != nullptr) {
            cublas.linear_bwd_dx_fp8_wt(
                bs_ch,
                n,
                k,
                dy,
                ws.fp8_scales.scale + s_dy,
                w_e4m3_t,
                s_w,
                dx,
                false,
                stream
            );
            return;
        }
        cublas.linear_bwd_dx_fp8(
            bs_ch,
            n,
            k,
            dy,
            ws.fp8_scales.scale + s_dy,
            w_e4m3,
            s_w,
            dx,
            false,
            stream
        );
    }

    void dw_fp8(
        int n,
        int k,
        const std::uint8_t* dy,
        int s_dy,
        const std::uint8_t* x,
        int s_x,
        int id
    ) const {
        float* const g_out = grad(id);
        const float* const s_dy_ptr = ws.fp8_scales.scale + s_dy;
        const float* const s_x_ptr = ws.fp8_scales.scale + s_x;
        if (kernels::mxfp8_dw_g4_supported(bs_ch, n, k, dy, x, g_out)) {
            const kernels::Mxfp8DwG4Params p{
                dy,
                s_dy_ptr,
                x,
                s_x_ptr,
                g_out,
                bs_ch,
                n,
                k,
                acc_dw,
            };
            kernels::launch_mxfp8_dw_fp32_g4(p, aux_stream);
            return;
        }
        cublas_aux.linear_bwd_dw_fp8_f32(
            bs_ch,
            n,
            k,
            dy,
            s_dy_ptr,
            x,
            s_x_ptr,
            g_out,
            acc_dw,
            aux_stream
        );
    }
};

void run_ff2_step(G4ChunkState& st, int l, int cur_res, int a_w) {
    const auto lu = static_cast<std::size_t>(l);
    const auto& cfg = st.params.config();
    const auto& b = st.params.ids().blocks[lu];
    const auto& fb = st.params.fp8().blocks[lu];
    const auto& sc = st.ws.fp8_scales;
    const int s_dres_ff = fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResFf);
    const int s_dff0 = fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0);
    std::uint8_t* dy = st.res_ping[cur_res];
    std::uint8_t* dst = st.a_ping[a_w];

    st.wait_ev(st.a_busy[a_w], st.ev.ev_a_done[a_w], "g4_enc_bwd wait_a");
    st.fork_aux();
    if (st.use_sm120a_ffn && fb.ff2_wt != nullptr) {
        const kernels::Mxfp8FfnDxG4Params dx_p{
            dy,
            sc.scale + s_dres_ff,
            fb.ff2_wt,
            fb.s_ff2_w,
            st.ws.ff0_pre_i8[lu] + st.ff_off,
            dst,
            st.grad(b.ff0_b),
            sc.inv_scale + s_dff0,
            sc.amax_cur + s_dff0,
            st.bs_ch,
            st.w,
            st.f,
        };
        kernels::launch_mxfp8_ff2_dx_dgelu_bgrad_e5m2_sm120a_g4(dx_p, st.stream);
    } else if (st.use_sm120a_ffn) {
        kernels::launch_mxfp8_ff2_dx_dgelu_bgrad_e5m2_sm120a(
            dy,
            sc.scale + s_dres_ff,
            fb.ff2_w,
            fb.s_ff2_w,
            st.ws.ff0_pre_i8[lu] + st.ff_off,
            dst,
            st.grad(b.ff0_b),
            sc.inv_scale + s_dff0,
            sc.amax_cur + s_dff0,
            st.bs_ch,
            st.w,
            st.f,
            st.stream
        );
    } else {
        st.dx_fp8(st.w, st.f, dy, s_dres_ff, fb.ff2_w, fb.ff2_wt, fb.s_ff2_w, st.ws.buf_3d_a);
        if (st.use_ff0_pre_i8) {
            kernels::launch_dgelu_bgrad_i8_to_fp8_e5m2(
                st.ws.buf_3d_a,
                st.ws.ff0_pre_i8[lu] + st.ff_off,
                dst,
                st.grad(b.ff0_b),
                sc.inv_scale + s_dff0,
                sc.amax_cur + s_dff0,
                st.bs_ch,
                st.f,
                st.stream
            );
        } else {
            kernels::launch_dgelu_bgrad_bf16_to_fp8_e5m2(
                st.ws.buf_3d_a,
                st.ws.ff0_pre[lu] + st.ff_off,
                dst,
                st.grad(b.ff0_b),
                sc.inv_scale + s_dff0,
                sc.amax_cur + s_dff0,
                st.bs_ch,
                st.f,
                st.stream
            );
        }
    }
    const int s_ff_act = fp8_fwd_slot(l, Fp8FwdSlot::FfAct);
    st.dw_fp8(st.w, st.f, dy, s_dres_ff, st.ws.ff0_act_fp8[lu] + st.ff_off, s_ff_act, b.ff2_w);
    st.mark_ev(st.res_busy[cur_res], st.ev.ev_res_done[cur_res], "g4_enc_bwd mark_res");
}

void run_ff0_normff_step(G4ChunkState& st, int l, int a_w, int next_res) {
    const auto lu = static_cast<std::size_t>(l);
    const auto& cfg = st.params.config();
    const auto& b = st.params.ids().blocks[lu];
    const auto& fb = st.params.fp8().blocks[lu];
    const auto& sc = st.ws.fp8_scales;
    const int s_dff0 = fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DFf0);
    const int s_dres_attn = fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResAttn);
    std::uint8_t* dy = st.a_ping[a_w];

    st.wait_ev(st.res_busy[next_res], st.ev.ev_res_done[next_res], "g4_enc_bwd wait_res");
    st.fork_aux();
    st.dx_fp8(st.f, st.w, dy, s_dff0, fb.ff0_w, fb.ff0_wt, fb.s_ff0_w, st.ws.d_branch);
    if (cfg.attn_res) {
        const int r_s = l / cfg.attn_res_seg_len();
        const __nv_bfloat16* d_res_sum_c =
            st.ws.d_res_summaries_bf16[static_cast<std::size_t>(r_s + 1)] + st.row_off;
        kernels::launch_ln_bwd_attnres_normff_bf16(
            st.ws.d_branch,
            st.ws.x_mid_blk[lu] + st.row_off,
            st.params.bf16(b.norm_ff_w),
            st.ws.ln_ff_mean[lu] + st.stat_off,
            st.ws.ln_ff_rstd[lu] + st.stat_off,
            st.ws.d_lnff_tmp + st.row_off,
            d_res_sum_c,
            nullptr,
            st.grad(b.norm_ff_w),
            st.grad(b.norm_ff_b),
            st.grad(b.attn_out_b),
            st.res_ping[next_res],
            sc.inv_scale + s_dres_attn,
            sc.amax_cur + s_dres_attn,
            st.bs_ch,
            st.w,
            st.stream,
            st.ws.ln_bwd_partial
        );
    } else {
        kernels::launch_ln_bwd_bf16(
            st.ws.d_branch,
            st.ws.x_mid_blk[lu] + st.row_off,
            st.params.bf16(b.norm_ff_w),
            st.ws.ln_ff_mean[lu] + st.stat_off,
            st.ws.ln_ff_rstd[lu] + st.stat_off,
            st.ws.d_res + st.row_off,
            st.grad(b.norm_ff_w),
            st.grad(b.norm_ff_b),
            st.bs_ch,
            st.w,
            true,
            st.stream,
            st.grad(b.attn_out_b),
            st.res_ping[next_res],
            sc.inv_scale + s_dres_attn,
            sc.amax_cur + s_dres_attn,
            st.ws.ln_bwd_partial
        );
    }
    const int s_ln_ff = fp8_fwd_slot(l, Fp8FwdSlot::LnFf);
    st.dw_fp8(st.f, st.w, dy, s_dff0, st.ws.ln_ff_fp8[lu] + st.row_off, s_ln_ff, b.ff0_w);
    st.mark_ev(st.a_busy[a_w], st.ev.ev_a_done[a_w], "g4_enc_bwd mark_a");
}

void run_attn_out_bwd_step(G4ChunkState& st, int l, int cur_res, int next_a) {
    const auto lu = static_cast<std::size_t>(l);
    const auto& cfg = st.params.config();
    const auto& b = st.params.ids().blocks[lu];
    const auto& fb = st.params.fp8().blocks[lu];
    const auto& sc = st.ws.fp8_scales;
    const int s_dres_attn = fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DResAttn);
    const int s_dqkv = fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DQkv);
    std::uint8_t* dy = st.res_ping[cur_res];

    st.wait_ev(st.a_busy[next_a], st.ev.ev_a_done[next_a], "g4_enc_bwd wait_a");
    if (cfg.gated_attn) {
        st.wait_ev(st.dz_busy, st.ev.ev_dz_done, "g4_enc_bwd wait_dz");
    }
    st.fork_aux();
    st.dx_fp8(
        st.w,
        st.w,
        dy,
        s_dres_attn,
        fb.attn_out_w,
        fb.attn_out_wt,
        fb.s_attn_out_w,
        st.ws.d_branch
    );
    if (st.run_qkv_fp8) {
        const int s_qkv = fp8_qkv_slot(cfg.depth, l);
        kernels::launch_attn_bwd_qkv_fp8_e4m3_g1_to_fp8_e5m2(
            st.ws.qkv_fp8[lu] + st.qkv_off,
            sc.scale + s_qkv,
            st.ws.d_branch,
            cfg.gated_attn ? (st.ws.attn_gate_probs[lu] + st.gate_off) : nullptr,
            st.ws.attn_lse[lu] + st.lse_off,
            st.a_ping[next_a],
            sc.inv_scale + s_dqkv,
            sc.amax_cur + s_dqkv,
            cfg.gated_attn ? (st.ws.attn_gate_dz + st.gate_off) : nullptr,
            cfg.gated_attn ? st.grad(b.attn_gate_b) : nullptr,
            st.b_ch,
            kTokenCount,
            cfg.heads,
            cfg.head_dim(),
            st.stream,
            st.grad(b.qkv_b)
        );
    } else {
        if (cfg.gated_attn) {
            kernels::launch_g1_attn_gate_bwd_bf16(
                st.ws.d_branch,
                st.ws.attn_o[lu] + st.row_off,
                st.ws.attn_gate_probs[lu] + st.gate_off,
                st.ws.d_branch,
                st.ws.attn_gate_dz + st.gate_off,
                st.grad(b.attn_gate_b),
                st.bs_ch,
                st.w,
                cfg.heads,
                st.stream
            );
        }
        kernels::launch_attn_bwd_qkv_bf16_to_fp8_e5m2(
            st.ws.qkv_saved[lu] + st.qkv_off,
            st.ws.d_branch,
            st.ws.attn_lse[lu] + st.lse_off,
            st.a_ping[next_a],
            sc.inv_scale + s_dqkv,
            sc.amax_cur + s_dqkv,
            st.b_ch,
            kTokenCount,
            cfg.heads,
            cfg.head_dim(),
            st.stream,
            st.grad(b.qkv_b),
            st.params.bf16(b.qkv_b)
        );
    }
    const int s_ao = fp8_fwd_slot(l, Fp8FwdSlot::AttnOut);
    st.dw_fp8(st.w, st.w, dy, s_dres_attn, st.ws.attn_o_fp8[lu] + st.row_off, s_ao, b.attn_out_w);
    st.mark_ev(st.res_busy[cur_res], st.ev.ev_res_done[cur_res], "g4_enc_bwd mark_res");
}

void run_qkv_normattn_step(G4ChunkState& st, int l, int next_a, int next_res) {
    const auto lu = static_cast<std::size_t>(l);
    const auto& cfg = st.params.config();
    const auto& ids = st.params.ids();
    const auto& b = ids.blocks[lu];
    const auto& fb = st.params.fp8().blocks[lu];
    const auto& sc = st.ws.fp8_scales;
    const int s_dqkv = fp8_bwd_slot(cfg.depth, l, Fp8BwdSlot::DQkv);
    const bool has_prev = (l > 0);
    const int s_prev_ff = has_prev ? fp8_bwd_slot(cfg.depth, l - 1, Fp8BwdSlot::DResFf) : 0;
    std::uint8_t* dy = st.a_ping[next_a];
    float* prev_ff2_b = has_prev ? st.grad(ids.blocks[lu - 1U].ff2_b) : nullptr;
    std::uint8_t* next_fp8 = has_prev ? st.res_ping[next_res] : nullptr;
    const float* next_inv = has_prev ? (sc.inv_scale + s_prev_ff) : nullptr;
    std::uint32_t* next_amax = has_prev ? (sc.amax_cur + s_prev_ff) : nullptr;

    if (has_prev) {
        st.wait_ev(st.res_busy[next_res], st.ev.ev_res_done[next_res], "g4_enc_bwd wait_res");
    }
    st.fork_aux();
    st.dx_fp8(3 * st.w, st.w, dy, s_dqkv, fb.qkv_w, fb.qkv_wt, fb.s_qkv_w, st.ws.d_branch);
    if (cfg.attn_res) {
        const G4DeferredAttnResNext next{next_fp8, prev_ff2_b, next_inv, next_amax};
        if (!(st.ws.g4_defer_attnres_active &&
              launch_g4_deferred_attnres_layer_bwd(
                  st.params,
                  st.optim,
                  st.ws,
                  l,
                  st.chunk_idx,
                  st.bs_ch,
                  next,
                  st.stream
              ))) {
            const int r_seglen = cfg.attn_res_seg_len();
            const int r_s = l / r_seglen;
            __nv_bfloat16* d_res_sum_c =
                st.ws.d_res_summaries_bf16[static_cast<std::size_t>(r_s + 1)] + st.row_off;
            kernels::AttnResPtrs<__nv_bfloat16> res_ptrs{};
            kernels::AttnResGradBf16Ptrs d_res_ptrs{};
            for (int i = 0; i <= r_s; ++i) {
                res_ptrs.ptr[i] = st.ws.res_summaries[static_cast<std::size_t>(i)] + st.row_off;
                d_res_ptrs.ptr[i] =
                    st.ws.d_res_summaries_bf16[static_cast<std::size_t>(i)] + st.row_off;
            }
            int n_src = r_s + 1;
            if ((l % r_seglen) != 0) {
                res_ptrs.ptr[n_src] = st.ws.res_partial[lu - 1U] + st.row_off;
                d_res_ptrs.ptr[n_src] = d_res_sum_c;
                ++n_src;
            }
            const std::size_t q_off = lu * static_cast<std::size_t>(st.w);
            kernels::launch_ln_bwd_attnres_bwd_bf16(
                st.ws.d_branch,
                st.ws.d_lnff_tmp + st.row_off,
                st.params.bf16(b.norm_attn_w),
                st.ws.ln_attn_mean[lu] + st.stat_off,
                st.ws.ln_attn_rstd[lu] + st.stat_off,
                st.grad(b.norm_attn_w),
                st.grad(b.norm_attn_b),
                cfg.gated_attn ? (st.ws.attn_gate_dz + st.gate_off) : nullptr,
                cfg.gated_attn ? st.params.bf16(b.attn_gate_w) : nullptr,
                cfg.gated_attn ? cfg.heads : 0,
                res_ptrs,
                n_src,
                st.params.bf16(ids.attn_res_q) + q_off,
                st.ws.res_alpha[lu] + st.stat_off * 5U,
                st.ws.res_rms_inv[lu] + st.stat_off * 5U,
                d_res_ptrs,
                st.grad(ids.attn_res_q) + q_off,
                st.bs_ch,
                st.w,
                false,
                st.stream,
                next_fp8,
                prev_ff2_b,
                next_inv,
                next_amax
            );
        }
    } else {
        if (cfg.gated_attn) {
            kernels::launch_g1_gate_proj_bwd_bf16(
                st.ws.attn_gate_dz + st.gate_off,
                st.ws.x_in_blk[lu] + st.row_off,
                st.params.bf16(b.attn_gate_w),
                st.ws.d_res + st.row_off,
                st.grad(b.attn_gate_w),
                st.bs_ch,
                st.w,
                cfg.heads,
                st.stream
            );
        }
        kernels::launch_ln_bwd_bf16(
            st.ws.d_branch,
            st.ws.x_in_blk[lu] + st.row_off,
            st.params.bf16(b.norm_attn_w),
            st.ws.ln_attn_mean[lu] + st.stat_off,
            st.ws.ln_attn_rstd[lu] + st.stat_off,
            st.ws.d_res + st.row_off,
            st.grad(b.norm_attn_w),
            st.grad(b.norm_attn_b),
            st.bs_ch,
            st.w,
            true,
            st.stream,
            prev_ff2_b,
            next_fp8,
            next_inv,
            next_amax,
            st.ws.ln_bwd_partial
        );
    }
    const int s_la = fp8_fwd_slot(l, Fp8FwdSlot::LnAttn);
    st.dw_fp8(3 * st.w, st.w, dy, s_dqkv, st.ws.ln_attn_fp8[lu] + st.row_off, s_la, b.qkv_w);
    st.mark_ev(st.a_busy[next_a], st.ev.ev_a_done[next_a], "g4_enc_bwd mark_a");
    if (cfg.attn_res && cfg.gated_attn) {
        kernels::launch_g1_gate_proj_dw_bf16(
            st.ws.attn_gate_dz + st.gate_off,
            (l == 0) ? (st.ws.res_summaries[0] + st.row_off) : (st.ws.x_in_blk[lu] + st.row_off),
            st.grad(b.attn_gate_w),
            st.bs_ch,
            st.w,
            cfg.heads,
            st.aux_stream
        );
        st.mark_ev(st.dz_busy, st.ev.ev_dz_done, "g4_enc_bwd mark_dz");
    }
}

}  // namespace

bool backward_bf16_encoder_fp8_chunk_g4(
    CublasLtContext& cublas,
    CublasLtContext& cublas_aux,
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    int chunk_idx,
    int b_ch,
    int bs_ch,
    bool run_qkv_fp8,
    bool use_ff0_pre_i8,
    cudaStream_t stream,
    cudaStream_t aux_stream,
    const G4EncBwdEvents& ev
) {
    if (!query_device_profile().is_g4 || (&cublas_aux == &cublas)) {
        return false;
    }
    if (aux_stream == nullptr || ev.ev_fork == nullptr || ev.ev_join == nullptr ||
        ev.ev_res_done[0] == nullptr || ev.ev_res_done[1] == nullptr ||
        ev.ev_a_done[0] == nullptr || ev.ev_a_done[1] == nullptr || ev.ev_dz_done == nullptr) {
        return false;
    }
    if (ws.fp8_grad_res == nullptr || ws.fp8_grad_res_g4_alt == nullptr ||
        ws.fp8_grad_a == nullptr || ws.fp8_grad_a_g4_alt == nullptr) {
        return false;
    }

    const ModelConfig& cfg = params.config();
    if (cfg.depth <= 0) {
        return true;
    }
    const int w = cfg.width;
    const int f = cfg.ff;
    const auto c_u = static_cast<std::size_t>(chunk_idx);
    const auto bs_u = static_cast<std::size_t>(bs_ch);
    const std::size_t row_off = c_u * bs_u * static_cast<std::size_t>(w);
    const std::size_t stat_off = c_u * bs_u;
    G4ChunkState st{
        cublas,
        cublas_aux,
        params,
        optim,
        ws,
        chunk_idx,
        b_ch,
        bs_ch,
        w,
        f,
        run_qkv_fp8,
        use_ff0_pre_i8,
        use_ff0_pre_i8 && kernels::sm120a_ffn_fused_supported(bs_ch, w, f),
        !(ws.overwrite_enc_dw_on_c0 && (chunk_idx == 0)),
        row_off,
        stat_off,
        stat_off * static_cast<std::size_t>(cfg.heads),
        c_u * bs_u * static_cast<std::size_t>(3 * w),
        c_u * bs_u * static_cast<std::size_t>(f),
        c_u * static_cast<std::size_t>(b_ch) * static_cast<std::size_t>(cfg.heads * kTokenCount),
        {ws.fp8_grad_res + row_off, ws.fp8_grad_res_g4_alt + row_off},
        {ws.fp8_grad_a, ws.fp8_grad_a_g4_alt},
        stream,
        aux_stream,
        ev,
        {false, false},
        {false, false},
        false,
    };

    int cur_res = 0;
    int cur_a = 0;
    for (int l = cfg.depth - 1; l >= 0; --l) {
        const int a_w = cur_a;
        run_ff2_step(st, l, cur_res, a_w);

        const int mid_res = cur_res ^ 1;
        run_ff0_normff_step(st, l, a_w, mid_res);
        cur_res = mid_res;

        const int next_a = a_w ^ 1;
        run_attn_out_bwd_step(st, l, cur_res, next_a);

        const int next_res = cur_res ^ 1;
        run_qkv_normattn_step(st, l, next_a, next_res);
        cur_res = next_res;
        cur_a = next_a ^ 1;
    }

    cuda_check(cudaEventRecord(ev.ev_join, aux_stream), "g4_enc_bwd join record");
    cuda_check(cudaStreamWaitEvent(stream, ev.ev_join, 0), "g4_enc_bwd join wait");
    return true;
}

}  // namespace hydra3::detail
