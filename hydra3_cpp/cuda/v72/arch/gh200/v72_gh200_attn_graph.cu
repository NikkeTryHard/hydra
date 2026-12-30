#include "v72_gh200_attn_graph_launch.cuh"

namespace hydra3::v72::gh200 {

bool try_launch_v72_attn_g1_fused_qk_graph_fwd_gh200(
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphFwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    const int ne = (cfg.num_edges > 0) ? cfg.num_edges : kEdges;
    if (cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0 ||
        (ne != kEdges && ne != kEdgesDirected) || v.qgkv_bf16 == nullptr ||
        v.out_gated_bf16 == nullptr || !ptx::al16(v.qgkv_bf16) || !ptx::al16(v.out_gated_bf16) ||
        !ptx::al16(v.attn_raw_bf16_out)) {
        return false;
    }
    const int occ = ptx::query_cur_is_hopper() ? 6 : 2;
    const dim3 grid =
        make_sm_aligned_persistent_grid(cfg.batch, cfg.heads, occ, ptx::query_cur_sm_count());
    const cudaError_t err =
        launch_v72_attn_g1_fused_qk_graph_fwd_gh200_impl(ne, grid, cfg, v, stream);
    return err == cudaSuccess;
}

bool try_launch_v72_attn_g1_fused_qk_graph_bwd_gh200(
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphBwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    const int ne = (cfg.num_edges > 0) ? cfg.num_edges : kEdges;
    if (cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0 ||
        (ne != kEdges && ne != kEdgesDirected) || v.qgkv_bf16 == nullptr ||
        v.d_out_gated_bf16 == nullptr || v.lse == nullptr || v.dqgkv_bf16_out == nullptr ||
        !ptx::al16(v.qgkv_bf16) || !ptx::al16(v.attn_raw_bf16) || !ptx::al16(v.d_out_gated_bf16) ||
        !ptx::al16(v.dqgkv_bf16_out) || !ptx::al16(v.dgamma_q_f32_io) ||
        !ptx::al16(v.dgamma_k_f32_io) || !ptx::al16(v.d_b_graph_f32_io)) {
        return false;
    }
    const int occ = ptx::query_cur_is_hopper() ? 4 : 1;
    const dim3 grid =
        make_sm_aligned_persistent_grid(cfg.batch, cfg.heads, occ, ptx::query_cur_sm_count());
    const cudaError_t err =
        launch_v72_attn_g1_fused_qk_graph_bwd_gh200_impl(ne, grid, cfg, v, stream);
    return err == cudaSuccess;
}

}  // namespace hydra3::v72::gh200
