#pragma once

#include "bwd_kernel_decls.cuh"

namespace hydra3::v72 {

struct V72BwdBackboneConfig {
    int eff_d = 0;
    int sub_fin = 0;
    Sz hu = 0U;
    Sz fu = 0U;
    bool has_eg = false;
    bool fast_ar_bwd = false;
    int chunk_b = 0;
    bool allow_gh200_graph = false;
    int min_graph_warmup = 0;
    bool gh200_multi_subchunk = false;
};

struct V72BwdSubchunkState {
    int b0 = 0;
    int bc = 0;
    int rc = 0;
    Sz rw_c = 0U;
    Sz r0 = 0U;
    Bf16* d_stem_pre_dst = nullptr;
    bool has_pending_d2f = false;
    bool has_pending_d4w = false;
    bool dw_stream_used = false;
};

struct V72BwdContext {
    V72ModelParams& params;
    V72ModelWorkspace& ws;
    const V72ForwardInput& in;
    const V72LossTargets& tgt;
    float* d_loss_slots7;
    cudaStream_t stream;
    const V72ModelConfig& cfg;
    int B = 0;
    int TC = 0;
    int S = 0;
    int R = 0;
    int W = 0;
    int H = 0;
    int F = 0;
    Sz wu = 0U;
    Sz rw_elems = 0U;
    bool use_sm120 = false;
    bool use_gh200 = false;
    int cur_dev = 0;
    bool use_stream_dw = false;
    cudaStream_t dw_stream = nullptr;
    ScopedDwStreamJoin dw_join_guard;

    bool has_ext_dl = false;
    bool has_pol_loss = false;
    bool has_q_loss = false;
    bool has_q_rk4 = false;
    bool has_q_rk4_opp = false;
    bool has_q_pair = false;
    bool has_regret_grad = false;
    bool has_cand_target = false;
    bool has_q_pub_rank4 = false;
    bool has_action_head = false;
    bool has_scorer_trunk_grad = false;
    bool gh200_direct_store_d_enc = false;
    bool wrote_d_sc_mid = false;
    int tc_gemm = 0;

    V72BwdBackboneConfig bb;

    V72BwdContext(
        V72ModelParams& params_in,
        V72ModelWorkspace& ws_in,
        const V72ForwardInput& in_in,
        const V72LossTargets& tgt_in,
        float* d_loss_slots7_in,
        cudaStream_t stream_in,
        const V72ModelConfig& cfg_in
    )
        : params(params_in),
          ws(ws_in),
          in(in_in),
          tgt(tgt_in),
          d_loss_slots7(d_loss_slots7_in),
          stream(stream_in),
          cfg(cfg_in) {}

    void run_dw_gemm(
        int m_rows,
        int n_out,
        int k_in,
        const Bf16* dy,
        const Bf16* x,
        float* dw_f32,
        cudaStream_t target_stream
    ) {
        if (use_stream_dw && target_stream == dw_stream) {
            dw_join_guard.pending = true;
        }
        if (use_gh200) {
            gh200::lt_gemm_bf16_gh200(
                ws,
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                k_in,
                n_out,
                m_rows,
                x,
                k_in,
                dy,
                n_out,
                dw_f32,
                dw_f32,
                k_in,
                CUDA_R_32F,
                1.0F,
                target_stream
            );
        } else {
            detail::gemm_dw_bf16_accum_f32(ws, m_rows, n_out, k_in, dy, x, dw_f32);
        }
    }

    void run_f32_to_bf16(const float* src_f32, Bf16* dst_bf16, Sz numel) {
        if (use_gh200 &&
            gh200::try_launch_v72_f32_to_bf16_gh200(src_f32, dst_bf16, numel, stream)) {
            return;
        }
        launch_v72_f32_to_bf16(src_f32, dst_bf16, numel, stream);
    }

    void run_silu_bias_bwd(
        const Bf16* pre,
        const Bf16* d_act,
        Bf16* d_pre_out,
        float* d_bias_f32_io,
        int rows,
        int cols
    ) {
        if (use_gh200 &&
            gh200::try_launch_v72_silu_bias_bwd_gh200(
                {rows, cols},
                {pre, d_act, d_pre_out, d_bias_f32_io},
                stream
            )) {
            return;
        }
        launch_silu_bias_bwd(pre, d_act, d_pre_out, d_bias_f32_io, rows, cols, stream);
    }
};

void v72_bwd_action_heads(V72BwdContext& ctx);
void v72_bwd_scorer_layer(V72BwdContext& ctx);
void v72_bwd_critic(V72BwdContext& ctx);
void v72_bwd_belief(V72BwdContext& ctx);
void v72_bwd_heads(V72BwdContext& ctx);
void v72_bwd_backbone_and_stem(V72BwdContext& ctx);
void v72_bwd_init_backbone(V72BwdContext& ctx);
void v72_bwd_run_rmsnorm_bwd(
    V72BwdContext& ctx,
    const RmsNormV72Config& rcfg,
    const RmsNormV72BwdViews& rv
);
void v72_bwd_run_attnres_bwd(
    V72BwdContext& ctx,
    const BlockAttnResV72Config& acfg,
    const BlockAttnResV72BwdBf16Views& av,
    const Bf16* skip_src = nullptr,
    bool overwrite_all = false
);
void v72_bwd_final_norm(V72BwdContext& ctx, V72BwdSubchunkState& st);
void v72_bwd_layer_reverse(V72BwdContext& ctx, V72BwdSubchunkState& st);
void v72_bwd_ffn_sublayer(V72BwdContext& ctx, V72BwdSubchunkState& st, int l);
void v72_bwd_attn_sublayer(V72BwdContext& ctx, V72BwdSubchunkState& st, int l);
void v72_bwd_stem_subchunk(V72BwdContext& ctx, V72BwdSubchunkState& st);
void v72_bwd_run_subchunk(V72BwdContext& ctx, int b0, int bc, Bf16* d_stem_pre_dst);
V72Gh200ChunkGraphKey v72_bwd_make_graph_key(
    V72BwdContext& ctx,
    int kb0,
    int kbc,
    int kchunk_b,
    std::uint16_t extra_flags
);
void v72_bwd_run_or_capture_graph(
    V72BwdContext& ctx,
    const V72Gh200ChunkGraphKey& gkey,
    int warmup_target,
    bool multi_subchunk,
    int b0,
    int bc
);

}  // namespace hydra3::v72
