#pragma once

#include "fwd_common_detail.cuh"

namespace hydra3::v72 {

struct V72FwdContext {
    const V72ModelParams& params;
    V72ModelWorkspace& ws;
    const V72ForwardInput& in;
    V72ForwardOutput& out;
    bool train_mode = false;
    cudaStream_t stream = nullptr;
    const V72ModelConfig& cfg;
    int B = 0;
    int TC = 0;
    int S = 0;
    int R = 0;
    int W = 0;
    int H = 0;
    int F = 0;
    Sz wu = 0U;
    Sz hu = 0U;
    Sz fu = 0U;
    bool use_sm120 = false;
    bool use_gh200 = false;
    bool save_bwd = false;
    bool run_scorer = false;
    bool run_belief = false;
    bool has_ext = false;
    bool has_hero = false;
    bool gh200_multi_subchunk = false;
    bool extract_in_graph = false;
    bool extract_hero_in_graph = false;
    int eff_d = 0;
    int sub_fin = 0;
    int chunk_b = 0;
    int cur_dev = 0;
    bool allow_gh200_graph = false;
    const Bf16* eg_proj_base = nullptr;
    int min_wo_reps = 0;
    int min_graph_warmup = 0;
};

struct V72FwdSubchunkArgs {
    int b0 = 0;
    int bc = 0;
    const Bf16* stem_sp_c = nullptr;
    const Bf16* ext_proj_c = nullptr;
    bool* chunk_used_df1b = nullptr;
    bool* chunk_used_zero_ar = nullptr;
};

void v72_fwd_event_gru(V72FwdContext& ctx);
void v72_fwd_stem_norm(
    V72FwdContext& ctx,
    int b0,
    int bc,
    const Bf16* stem_sp_c,
    const Bf16* ext_proj_c
);
void v72_fwd_attn_layer(
    V72FwdContext& ctx,
    int b0,
    int bc,
    int l,
    bool& chunk_used_df1b,
    bool& chunk_used_zero_ar
);
void v72_fwd_ffn_layer(V72FwdContext& ctx, int b0, int bc, int l, bool& chunk_used_zero_ar);
void v72_fwd_final_norm(V72FwdContext& ctx, int b0, int bc, bool& chunk_used_zero_ar);
void v72_fwd_run_subchunk(V72FwdContext& ctx, V72FwdSubchunkArgs a);
void v72_fwd_scorer_heads(V72FwdContext& ctx);
void v72_fwd_dist_q_privq(V72FwdContext& ctx, int tc_gemm);
void v72_fwd_value_head(V72FwdContext& ctx);
void v72_fwd_belief_heads(V72FwdContext& ctx);

}  // namespace hydra3::v72
