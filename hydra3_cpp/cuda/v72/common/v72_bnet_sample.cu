#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_block_ops.hpp"
#include "hydra3/v72/v72_bnet.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "v72_bnet_host_detail.cuh"
#include "v72_bnet_kernels.cuh"

namespace hydra3::v72 {
using namespace bnet_detail;

void v72_bnet_sample_worlds(
    const BNetV72Params& p,
    BNetV72Workspace& ws,
    const BNetSampleInput& in,
    cudaStream_t stream
) {
    const int K = in.num_worlds;
    if (K <= 0) {
        return;
    }
    const float inv_temp = (in.temperature > 1.0e-4F) ? (1.0F / in.temperature) : 1.0F;
    v72_bnet_set_sample_params_kernel<<<1U, 32U, 0U, stream>>>(
        ws.d_sample_seed,
        ws.d_sample_inv_temp,
        in.rng_seed,
        inv_temp
    );

    const bool cache_hit = (ws.sample_graph_exec != nullptr) &&
        (ws.cg_params_ptr == p.weight_bf16) && (ws.cg_enc_ptr == in.enc_final_bf16) &&
        (ws.cg_rows_ptr == in.row_sums_4) && (ws.cg_cols_ptr == in.col_sums_37) &&
        (ws.cg_forbid_ptr == in.forbid_4x37_opt) && (ws.cg_worlds_ptr == in.worlds_out_4x37) &&
        (ws.cg_num_worlds == K) && (ws.cg_broadcast == in.broadcast_single_state);

    if (!cache_hit) {
        if (ws.sample_graph_exec != nullptr) {
            (void)cudaGraphExecDestroy(ws.sample_graph_exec);
            ws.sample_graph_exec = nullptr;
        }
        const int D = p.cfg.width;
        const int F = p.cfg.swiglu_ff;
        const int H = p.cfg.heads;
        const int b_cond = in.broadcast_single_state ? 1 : K;
        const Sz ne = static_cast<Sz>(b_cond) * static_cast<Sz>(p.cfg.enc_width);
        const unsigned int blk_k32 = static_cast<unsigned int>((K + 31) / 32);
        const unsigned int blk_ctx =
            static_cast<unsigned int>((static_cast<Sz>(K) * 152U + 255U) / 256U);
        const unsigned int blk_rms = static_cast<unsigned int>((K + 3) / 4);
        const unsigned int blk_kh = static_cast<unsigned int>((K * H + 3) / 4);

        cudaStream_t cs = ws.capture_stream;
        BNetCublasStreamGuard cublas_guard(ws.cublas, cs, stream, "bnet cap cublas stream");
        BNetGraphGuard graph_guard;
        {
            BNetCaptureGuard cap_guard(cs, "bnet begin cap");

            // 1. Project detached enc_final ONCE (B_cond = 1 if broadcast, else K) & init step_ctx
            v72_bnet_pool_enc_kernel<<<
                static_cast<unsigned int>((ne + 255U) / 256U),
                256U,
                0U,
                cs>>>({in.enc_final_bf16, ws.enc_mean_bf16, b_cond, p.cfg.enc_width, 0.0F, 0ULL});
            gemm_fwd(
                ws.cublas,
                b_cond,
                D,
                p.cfg.enc_width,
                ws.enc_mean_bf16,
                p.weight_bf16 + p.o_enc_proj,
                ws.cond_bf16
            );
            v72_bnet_init_sample_ctx_kernel<<<blk_ctx, 256U, 0U, cs>>>(
                in.row_sums_4,
                ws.sample_rem_row,
                ws.step_ctx_bf16,
                K,
                in.broadcast_single_state
            );
            const float* sf_res_sample = nullptr;
            if (p.cfg.enable_seat_face_res) {
                const Sz n_sf = static_cast<Sz>(b_cond) * 38U * static_cast<Sz>(p.cfg.enc_width);
                v72_bnet_sf_gather_kernel<<<
                    static_cast<unsigned int>((n_sf + 255U) / 256U),
                    256U,
                    0U,
                    cs>>>(
                    {in.enc_final_bf16,
                     ws.sf_zones_bf16,
                     ws.sf_tiles_bf16,
                     b_cond,
                     p.cfg.enc_width,
                     0.0F,
                     0ULL}
                );
                gemm_fwd_f32(
                    ws.cublas,
                    b_cond * 4,
                    kBNetSfRank,
                    p.cfg.enc_width,
                    ws.sf_zones_bf16,
                    p.weight_bf16 + p.o_sf_ws,
                    ws.sf_seat_p
                );
                gemm_fwd_f32(
                    ws.cublas,
                    b_cond * 34,
                    kBNetSfRank,
                    p.cfg.enc_width,
                    ws.sf_tiles_bf16,
                    p.weight_bf16 + p.o_sf_wt,
                    ws.sf_tile_p
                );
                const unsigned int blk_sff = static_cast<unsigned int>((b_cond * 148 + 255) / 256);
                v72_bnet_sf_bilinear_fwd_kernel<<<blk_sff, 256U, 0U, cs>>>(
                    {ws.sf_seat_p, ws.sf_tile_p, p.master_f32 + p.o_sf_bred, ws.sf_res_4x37, b_cond}
                );
                sf_res_sample = ws.sf_res_4x37;
            }

            // 2. 12 KV-cached Autoregressive Suit-Block Steps with fused Add+RMSNorm epilogues
            for (int s = 0; s < kBNetBlocks; ++s) {
                gemm_fwd(
                    ws.cublas,
                    K,
                    D,
                    152,
                    ws.step_ctx_bf16,
                    p.weight_bf16 + p.o_ctx_proj,
                    ws.d_tmp_d
                );
                // Fused combine_tok + layer-0 pre-attn RMSNorm (4 warps/CTA -> full 48-SM occupancy)
                v72_bnet_combine_rmsnorm_fwd_kernel<<<blk_rms, 128U, 0U, cs>>>(
                    {ws.cond_bf16,
                     ws.d_tmp_d,
                     p.weight_bf16 + p.o_blk_pos + static_cast<Sz>(s) * static_cast<Sz>(D),
                     p.weight_bf16 + p.o_ln1_g[0],
                     ws.step_tok_bf16,
                     ws.ln1_out[0],
                     K,
                     D,
                     p.cfg.rms_eps,
                     in.broadcast_single_state}
                );

                for (int l = 0; l < p.cfg.depth; ++l) {
                    gemm_fwd(
                        ws.cublas,
                        K,
                        3 * D,
                        D,
                        ws.ln1_out[l],
                        p.weight_bf16 + p.o_wqkv[l],
                        ws.qkv[l]
                    );
                    v72_bnet_step_attn_kernel<<<blk_kh, 128U, 0U, cs>>>(
                        {ws.qkv[l], ws.kv_cache_k[l], ws.kv_cache_v[l], ws.attn_out[l], K, D, H, s}
                    );
                    gemm_fwd(
                        ws.cublas,
                        K,
                        D,
                        D,
                        ws.attn_out[l],
                        p.weight_bf16 + p.o_wo[l],
                        ws.d_tmp_d
                    );
                    // Fused residual-add + pre-FFN RMSNorm
                    v72_bnet_add_rmsnorm_fwd_kernel<<<blk_rms, 128U, 0U, cs>>>(
                        {ws.step_tok_bf16,
                         ws.d_tmp_d,
                         p.weight_bf16 + p.o_ln2_g[l],
                         ws.ln2_out[l],
                         K,
                         D,
                         p.cfg.rms_eps}
                    );

                    gemm_fwd(
                        ws.cublas,
                        K,
                        2 * F,
                        D,
                        ws.ln2_out[l],
                        p.weight_bf16 + p.o_wup[l],
                        ws.ffn_gu[l]
                    );
                    launch_v72_swiglu_fwd(
                        {K, F},
                        {ws.ffn_gu[l], ws.ffn_act[l], nullptr, nullptr},
                        cs
                    );
                    gemm_fwd(
                        ws.cublas,
                        K,
                        D,
                        F,
                        ws.ffn_act[l],
                        p.weight_bf16 + p.o_wdown[l],
                        ws.d_tmp_d
                    );
                    // Fused residual-add + next-layer pre-attn RMSNorm (or final RMSNorm on last layer!)
                    const Bf16* next_gamma = (l + 1 < p.cfg.depth)
                        ? (p.weight_bf16 + p.o_ln1_g[l + 1])
                        : (p.weight_bf16 + p.o_lnf_g);
                    Bf16* next_norm = (l + 1 < p.cfg.depth) ? ws.ln1_out[l + 1] : ws.x_final;
                    v72_bnet_add_rmsnorm_fwd_kernel<<<blk_rms, 128U, 0U, cs>>>(
                        {ws.step_tok_bf16, ws.d_tmp_d, next_gamma, next_norm, K, D, p.cfg.rms_eps}
                    );
                }

                gemm_fwd_f32(
                    ws.cublas,
                    K,
                    16,
                    D,
                    ws.x_final,
                    p.weight_bf16 + p.o_wout,
                    ws.step_logits16
                );
                v72_bnet_sample_block_kernel<<<blk_k32, 32U, 0U, cs>>>(
                    {ws.step_logits16,
                     p.master_f32 + p.o_bout,
                     sf_res_sample,
                     in.col_sums_37,
                     in.forbid_4x37_opt,
                     ws.step_ctx_bf16,
                     ws.sample_rem_row,
                     in.worlds_out_4x37,
                     ws.d_sample_inv_temp,
                     ws.d_sample_seed,
                     K,
                     s,
                     in.broadcast_single_state}
                );
            }

            graph_guard.graph = cap_guard.end("bnet end cap");
        }
        ck_c(
            cudaGraphInstantiate(&ws.sample_graph_exec, graph_guard.graph, 0ULL),
            "bnet graph inst"
        );
        cublas_guard.restore("bnet restore cublas stream");

        ws.cg_params_ptr = p.weight_bf16;
        ws.cg_enc_ptr = in.enc_final_bf16;
        ws.cg_rows_ptr = in.row_sums_4;
        ws.cg_cols_ptr = in.col_sums_37;
        ws.cg_forbid_ptr = in.forbid_4x37_opt;
        ws.cg_worlds_ptr = in.worlds_out_4x37;
        ws.cg_num_worlds = K;
        ws.cg_broadcast = in.broadcast_single_state;
    }

    ck_c(cudaGraphLaunch(ws.sample_graph_exec, stream), "bnet graph launch");
}

}  // namespace hydra3::v72
