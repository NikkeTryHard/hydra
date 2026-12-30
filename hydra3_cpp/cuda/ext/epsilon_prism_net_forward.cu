// Clean-room 100% GPU CUDA/cuBLAS Epsilon-Prism v760 (`epsilon-prism-v2`) host forward driver.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "epsilon_net_types.cuh"
#include "epsilon_net_workspace.cuh"
#include "ext/epsilon_prism_net_internal.cuh"

namespace hydra3::ext::epsilon_detail {

void run_epsilon_net_forward(
    const EpsilonNetWeights& w,
    EpsilonNetWorkspace& ws,
    const EpsilonForwardArgs& a,
    cudaStream_t stream
) {
    const int B = a.active_b;
    const int max_ev = a.max_ev;
    const int S = kFixed + max_ev;
    const int T_tot = a.total_trans;
    const int A_tot = a.total_act;
    if (B <= 0)
        return;
    const auto& buf = *a.buf;
    const bool bf16 = (ws.prec == EpsilonPrecision::Bf16);
    eps_ck_bl(cublasSetStream(ws.cublas, stream), "eps setStream");

    auto bias_act_res = [&](float* y,
                            const float* bias,
                            float* res,
                            Bf16* out_bf,
                            int rows,
                            int cols,
                            bool silu,
                            bool write_to_res = false) {
        launch_eps_bias_act_res(
            {y, bias, res, out_bf, rows, cols, silu, bf16, write_to_res},
            stream
        );
    };

    // 1. State Token Embeddings (ROUND, SEAT, TILE, EVENT -> H0[B, S, 256])
    launch_eps_pack_tokens(
        {buf.round_cat,
         w.tabG,
         buf.round_scalar,
         nullptr,
         ws.pack_f32,
         ws.pack_bf16,
         B,
         0,
         0,
         nullptr},
        256U,
        stream
    );
    ws.gemm(kHidden, B, kProjInG, w.projG, ws.pack_f32, ws.pack_bf16, ws.g_out);

    launch_eps_pack_tokens(
        {buf.seat_cat,
         w.tabP,
         buf.seat_scalar,
         nullptr,
         ws.pack_f32,
         ws.pack_bf16,
         B * 4,
         1,
         0,
         nullptr},
        256U,
        stream
    );
    ws.gemm(kHidden, B * 4, kProjInP, w.projP, ws.pack_f32, ws.pack_bf16, ws.p_out);

    launch_eps_pack_tokens(
        {buf.tile_cat, w.tabT, nullptr, nullptr, ws.pack_f32, ws.pack_bf16, B * 34, 2, 0, nullptr},
        128U,
        stream
    );
    ws.gemm(kHidden, B * 34, kProjInT, w.projT, ws.pack_f32, ws.pack_bf16, ws.t_out);

    if (max_ev > 0) {
        launch_eps_pack_tokens(
            {buf.event_cat,
             w.tabE,
             buf.event_scalar,
             nullptr,
             ws.pack_f32,
             ws.pack_bf16,
             B * max_ev,
             3,
             max_ev,
             buf.event_count},
            128U,
            stream
        );
        ws.gemm(kHidden, B * max_ev, kProjInE, w.projE, ws.pack_f32, ws.pack_bf16, ws.e_out);
    }

    launch_eps_scatter_h0(
        {ws.g_out,
         ws.p_out,
         ws.t_out,
         ws.e_out,
         w.projG.bias,
         w.projP.bias,
         w.projT.bias,
         w.projE.bias,
         buf.event_count,
         ws.h0,
         B,
         max_ev,
         bf16},
        stream
    );

    // 2. encoder0 (8xQ SMEM Flash K/V + fused bias+res+RMSNorm + fixed-39 extract!)
    {
        const auto& e0 = w.enc[0];
        const auto& e1 = w.enc[1];
        launch_eps_rmsnorm_256(
            {ws.h0, e0.attn_norm, ws.h_norm, ws.h_norm_bf16, B * S, false},
            stream
        );
        ws.gemm(384, B * S, kHidden, e0.qkv, ws.h_norm, ws.h_norm_bf16, ws.qkv);
        launch_eps_rel_attn(
            {ws.qkv,
             e0.qkv.bias,
             e0.rel,
             buf.rel_codes,
             buf.event_count,
             ws.attn_f32,
             ws.attn_bf16,
             B,
             S,
             S},
            stream
        );
        ws.gemm(kHidden, B * S, kAttnDim, e0.out, ws.attn_f32, ws.attn_bf16, ws.h_norm);
        launch_eps_bias_res_rmsnorm_256(
            {ws.h_norm,
             e0.out.bias,
             ws.h0,
             e0.ffn_norm,
             ws.h_norm,
             ws.h_norm_bf16,
             nullptr,
             B * S,
             0,
             true},
            stream
        );
        ws.gemm(kFfn, B * S, kHidden, e0.up, ws.h_norm, ws.h_norm_bf16, ws.ffn_mid);
        bias_act_res(ws.ffn_mid, e0.up.bias, nullptr, ws.ffn_mid_bf16, B * S, kFfn, true);
        ws.gemm(kHidden, B * S, kFfn, e0.down, ws.ffn_mid, ws.ffn_mid_bf16, ws.h_norm);
        launch_eps_bias_res_rmsnorm_256(
            {ws.h_norm,
             e0.down.bias,
             ws.h0,
             e1.attn_norm,
             ws.h_norm,
             ws.h_norm_bf16,
             ws.h_fixed,
             B * S,
             S,
             true},
            stream
        );
    }

    // 3. encoder1 (queries = 39 fixed ONLY, keys/vals = ALL S tokens; 8xQ SMEM Flash + fused norms!)
    {
        const auto& e1 = w.enc[1];
        ws.gemm(384, B * S, kHidden, e1.qkv, ws.h_norm, ws.h_norm_bf16, ws.qkv);
        launch_eps_rel_attn(
            {ws.qkv,
             e1.qkv.bias,
             e1.rel,
             buf.rel_codes,
             buf.event_count,
             ws.attn_f32,
             ws.attn_bf16,
             B,
             kFixed,
             S},
            stream
        );
        ws.gemm(kHidden, B * kFixed, kAttnDim, e1.out, ws.attn_f32, ws.attn_bf16, ws.h_norm);
        launch_eps_bias_res_rmsnorm_256(
            {ws.h_norm,
             e1.out.bias,
             ws.h_fixed,
             e1.ffn_norm,
             ws.h_norm,
             ws.h_norm_bf16,
             nullptr,
             B * kFixed,
             0,
             true},
            stream
        );
        ws.gemm(kFfn, B * kFixed, kHidden, e1.up, ws.h_norm, ws.h_norm_bf16, ws.ffn_mid);
        bias_act_res(ws.ffn_mid, e1.up.bias, nullptr, ws.ffn_mid_bf16, B * kFixed, kFfn, true);
        ws.gemm(kHidden, B * kFixed, kFfn, e1.down, ws.ffn_mid, ws.ffn_mid_bf16, ws.h_norm);
        // 4. finalNorm fused with residual add -> states[B, 39, 256]
        launch_eps_bias_res_rmsnorm_256(
            {ws.h_norm,
             e1.down.bias,
             ws.h_fixed,
             w.final_gain,
             ws.states,
             ws.states_bf16,
             nullptr,
             B * kFixed,
             0,
             false},
            stream
        );
    }

    // 5. CandidateLayer (ragged T_tot transitions x 39 fixed tokens, fused res+RMSNorm!)
    if (T_tot > 0 && A_tot > 0) {
        launch_eps_pack_tokens(
            {buf.trans_cat,
             w.cand_tab,
             buf.trans_scalar,
             buf.discard_exact,
             ws.pack_f32,
             ws.pack_bf16,
             T_tot,
             4,
             0,
             nullptr},
            256U,
            stream
        );
        ws.gemm(kHidden, T_tot, kProjInC, w.cand_proj, ws.pack_f32, ws.pack_bf16, ws.cand_start);
        bias_act_res(ws.cand_start, w.cand_proj.bias, nullptr, nullptr, T_tot, kHidden, false);

        launch_eps_gather_tile_state(
            {ws.states, buf.trans_cat, buf.trans_batch, ws.cand_tile, ws.cand_tile_bf16, T_tot},
            stream
        );
        ws.gemm(
            kHidden,
            T_tot,
            kHidden,
            w.cand_tile_entry,
            ws.cand_tile,
            ws.cand_tile_bf16,
            ws.h_norm
        );
        launch_eps_bias_res_rmsnorm_256(
            {ws.h_norm,
             nullptr,
             ws.cand_start,
             w.cand_qnorm,
             ws.h_norm,
             ws.h_norm_bf16,
             nullptr,
             T_tot,
             0,
             true},
            stream
        );
        ws.gemm(kAttnDim, T_tot, kHidden, w.cand_q, ws.h_norm, ws.h_norm_bf16, ws.cand_q);
        ws.gemm(256, B * kFixed, kHidden, w.cand_kv, ws.states, ws.states_bf16, ws.cand_kv);

        launch_eps_cand_cross_attn(
            {ws.cand_q,
             w.cand_q.bias,
             ws.cand_kv,
             w.cand_kv.bias,
             w.cand_code_k,
             w.cand_code_v,
             buf.trans_code,
             buf.trans_batch,
             ws.cand_attn,
             ws.cand_attn_bf16,
             T_tot,
             false},
            stream
        );
        ws.gemm(kHidden, T_tot, kAttnDim, w.cand_out, ws.cand_attn, ws.cand_attn_bf16, ws.h_norm);
        launch_eps_bias_res_rmsnorm_256(
            {ws.h_norm,
             w.cand_out.bias,
             ws.cand_start,
             w.cand_ffn_norm,
             ws.h_norm,
             ws.h_norm_bf16,
             nullptr,
             T_tot,
             0,
             true},
            stream
        );
        ws.gemm(kFfn, T_tot, kHidden, w.cand_up, ws.h_norm, ws.h_norm_bf16, ws.cand_ffn);
        bias_act_res(ws.cand_ffn, w.cand_up.bias, nullptr, ws.cand_ffn_bf16, T_tot, kFfn, true);
        ws.gemm(kHidden, T_tot, kFfn, w.cand_down, ws.cand_ffn, ws.cand_ffn_bf16, ws.cand_z);
        // 6. DiscardValue -> B_val[T_tot] (always FP32/TF32 head for tight value margins!)
        launch_eps_bias_res_rmsnorm_256(
            {ws.cand_z,
             w.cand_down.bias,
             ws.cand_start,
             w.dv_norm,
             ws.h_norm,
             nullptr,
             nullptr,
             T_tot,
             0,
             true},
            stream
        );
        ws.gemm(kHidden, T_tot, kHidden, w.dv_hid, ws.h_norm, nullptr, ws.cand_tile);
        launch_eps_discard_value(
            {ws.cand_tile,
             w.dv_hid.bias,
             w.dv_out,
             w.dv_exact,
             buf.discard_exact,
             ws.B_val,
             T_tot,
             false},
            stream
        );

        // 7. ValueGraphHead -> Delta[A_tot] (always FP32/TF32 head!) -> Greedy.argmax!
        launch_eps_prep_gates(
            {ws.cand_start,
             ws.B_val,
             ws.states,
             w.g_norm,
             buf.trans_off,
             buf.act_off,
             buf.act_cnt,
             buf.action_col,
             ws.g_in_f32,
             nullptr,
             B,
             false},
            stream
        );
        ws.gemm(kHidden, A_tot, 768, w.g_hid, ws.g_in_f32, nullptr, ws.g_hid);
        launch_eps_gate_delta(
            {ws.g_hid,
             w.g_hid.bias,
             w.g_kind_off,
             w.g_exact_proj,
             w.g_out,
             w.g_out_bias,
             w.g_exact_out,
             buf.action_col,
             buf.action_exact,
             ws.delta_val,
             A_tot,
             false},
            stream
        );
    }

    launch_eps_compose_greedy(
        {ws.B_val,
         ws.delta_val,
         buf.prior,
         buf.trans_off,
         buf.act_off,
         buf.act_cnt,
         buf.action_col,
         buf.act_mahcu_id,
         buf.active_lanes,
         buf.is_trivial,
         buf.trivial_mahcu_act,
         buf.act_scores,
         buf.chosen_idx,
         a.mahcu_actions_out,
         B},
        stream
    );
}

}  // namespace hydra3::ext::epsilon_detail
