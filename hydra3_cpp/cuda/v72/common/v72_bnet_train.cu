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

float v72_bnet_train_step(
    BNetV72Params& p,
    BNetV72Workspace& ws,
    const BNetTrainBatch& batch,
    bool sync_return_nll,
    cudaStream_t stream
) {
    const int B = batch.batch;
    const int R = B * kBNetBlocks;
    const int D = p.cfg.width;
    const int F = p.cfg.swiglu_ff;
    const int H = p.cfg.heads;
    const Sz RD = static_cast<Sz>(R) * static_cast<Sz>(D);
    ck_b(cublasSetStream(ws.cublas, stream), "bnet setStream");
    p.zero_grad(stream);
    ck_c(cudaMemsetAsync(ws.d_loss_out, 0, 2U * 4U, stream), "bnet zl");

    // 1. Conditioning pool + dropout & causal prefix [B*12, 152]
    const Sz ne = static_cast<Sz>(B) * static_cast<Sz>(p.cfg.enc_width);
    v72_bnet_pool_enc_kernel<<<static_cast<unsigned int>((ne + 255U) / 256U), 256U, 0U, stream>>>(
        {batch.enc_final_bf16,
         ws.enc_mean_bf16,
         B,
         p.cfg.enc_width,
         p.cfg.cond_dropout,
         batch.dropout_seed}
    );
    gemm_fwd(
        ws.cublas,
        B,
        D,
        p.cfg.enc_width,
        ws.enc_mean_bf16,
        p.weight_bf16 + p.o_enc_proj,
        ws.cond_bf16
    );
    v72_bnet_build_prefix_kernel<<<static_cast<unsigned int>(R), 256U, 0U, stream>>>(
        {batch.target_counts_4x37, batch.row_sums_4, ws.ctx_in_bf16, B}
    );
    gemm_fwd(ws.cublas, R, D, 152, ws.ctx_in_bf16, p.weight_bf16 + p.o_ctx_proj, ws.d_tmp_d);
    v72_bnet_combine_tok_kernel<<<
        static_cast<unsigned int>((RD + 255U) / 256U),
        256U,
        0U,
        stream>>>(
        {ws.cond_bf16,
         ws.d_tmp_d,
         p.weight_bf16 + p.o_blk_pos,
         ws.x_blk[0],
         B,
         kBNetBlocks,
         0,
         D,
         false}
    );

    // 2. Causal Suit-Block Transformer forward
    for (int l = 0; l < p.cfg.depth; ++l) {
        launch_v72_rmsnorm_fwd(
            {R, D, p.cfg.rms_eps},
            {ws.x_blk[l], p.weight_bf16 + p.o_ln1_g[l], ws.ln1_out[l], ws.ln1_rstd[l]},
            stream
        );
        gemm_fwd(ws.cublas, R, 3 * D, D, ws.ln1_out[l], p.weight_bf16 + p.o_wqkv[l], ws.qkv[l]);
        const unsigned int ab = static_cast<unsigned int>((B * H * kBNetBlocks + 3) / 4);
        v72_bnet_causal_attn_fwd_kernel<<<ab, 128U, 0U, stream>>>(
            {ws.qkv[l], ws.attn_out[l], ws.attn_probs[l], B, D, H}
        );
        gemm_fwd(ws.cublas, R, D, D, ws.attn_out[l], p.weight_bf16 + p.o_wo[l], ws.d_tmp_d);
        launch_v72_bf16_add(ws.x_blk[l], ws.d_tmp_d, ws.x_mid[l], RD, stream);

        launch_v72_rmsnorm_fwd(
            {R, D, p.cfg.rms_eps},
            {ws.x_mid[l], p.weight_bf16 + p.o_ln2_g[l], ws.ln2_out[l], ws.ln2_rstd[l]},
            stream
        );
        gemm_fwd(ws.cublas, R, 2 * F, D, ws.ln2_out[l], p.weight_bf16 + p.o_wup[l], ws.ffn_gu[l]);
        launch_v72_swiglu_fwd({R, F}, {ws.ffn_gu[l], ws.ffn_act[l], nullptr, nullptr}, stream);
        gemm_fwd(ws.cublas, R, D, F, ws.ffn_act[l], p.weight_bf16 + p.o_wdown[l], ws.d_tmp_d);
        launch_v72_bf16_add(ws.x_mid[l], ws.d_tmp_d, ws.x_blk[l + 1], RD, stream);
    }

    launch_v72_rmsnorm_fwd(
        {R, D, p.cfg.rms_eps},
        {ws.x_blk[p.cfg.depth], p.weight_bf16 + p.o_lnf_g, ws.x_final, ws.lnf_rstd},
        stream
    );
    gemm_fwd_f32(ws.cublas, R, 16, D, ws.x_final, p.weight_bf16 + p.o_wout, ws.block_logits);

    // 2b. Optional Seat x Tile-Face rank-16 bilinear residual logit [B, 4, 37]
    const float* sf_res_ptr = nullptr;
    if (p.cfg.enable_seat_face_res) {
        const Sz n_sf = static_cast<Sz>(B) * 38U * static_cast<Sz>(p.cfg.enc_width);
        v72_bnet_sf_gather_kernel<<<
            static_cast<unsigned int>((n_sf + 255U) / 256U),
            256U,
            0U,
            stream>>>(
            {batch.enc_final_bf16,
             ws.sf_zones_bf16,
             ws.sf_tiles_bf16,
             B,
             p.cfg.enc_width,
             p.cfg.cond_dropout,
             batch.dropout_seed}
        );
        gemm_fwd_f32(
            ws.cublas,
            B * 4,
            kBNetSfRank,
            p.cfg.enc_width,
            ws.sf_zones_bf16,
            p.weight_bf16 + p.o_sf_ws,
            ws.sf_seat_p
        );
        gemm_fwd_f32(
            ws.cublas,
            B * 34,
            kBNetSfRank,
            p.cfg.enc_width,
            ws.sf_tiles_bf16,
            p.weight_bf16 + p.o_sf_wt,
            ws.sf_tile_p
        );
        const unsigned int blk_sff = static_cast<unsigned int>((B * 148 + 255) / 256);
        v72_bnet_sf_bilinear_fwd_kernel<<<blk_sff, 256U, 0U, stream>>>(
            {ws.sf_seat_p, ws.sf_tile_p, p.master_f32 + p.o_sf_bred, ws.sf_res_4x37, B}
        );
        sf_res_ptr = ws.sf_res_4x37;
    }

    // 3. Capacity-weighted sequential CE loss & backward
    v72_bnet_loss_bwd_kernel<<<static_cast<unsigned int>((R + 255) / 256), 256U, 0U, stream>>>(
        {ws.block_logits,
         p.master_f32 + p.o_bout,
         sf_res_ptr,
         batch.target_counts_4x37,
         batch.row_sums_4,
         ws.d_block_logits,
         p.grad_f32 + p.o_bout,
         ws.d_loss_out,
         B}
    );
    if (p.cfg.enable_seat_face_res) {
        const unsigned int blk_sfb = static_cast<unsigned int>((B * 38 * kBNetSfRank + 255) / 256);
        v72_bnet_sf_bilinear_bwd_kernel<<<blk_sfb, 256U, 0U, stream>>>(
            {ws.d_block_logits,
             ws.sf_seat_p,
             ws.sf_tile_p,
             ws.d_sf_seat_p,
             ws.d_sf_tile_p,
             p.grad_f32 + p.o_sf_bred,
             B}
        );
        launch_v72_f32_to_bf16(
            ws.d_sf_seat_p,
            ws.d_tmp_d,
            static_cast<Sz>(B) * 4U * static_cast<Sz>(kBNetSfRank),
            stream
        );
        gemm_dw_accum(
            ws.cublas,
            B * 4,
            kBNetSfRank,
            p.cfg.enc_width,
            ws.d_tmp_d,
            ws.sf_zones_bf16,
            p.grad_f32 + p.o_sf_ws
        );
        launch_v72_f32_to_bf16(
            ws.d_sf_tile_p,
            ws.d_tmp_d,
            static_cast<Sz>(B) * 34U * static_cast<Sz>(kBNetSfRank),
            stream
        );
        gemm_dw_accum(
            ws.cublas,
            B * 34,
            kBNetSfRank,
            p.cfg.enc_width,
            ws.d_tmp_d,
            ws.sf_tiles_bf16,
            p.grad_f32 + p.o_sf_wt
        );
    }
    Bf16* dbl_b = ws.d_tmp_d;  // R*D >= R*16
    launch_v72_f32_to_bf16(ws.d_block_logits, dbl_b, static_cast<Sz>(R) * 16U, stream);
    gemm_dw_accum(ws.cublas, R, 16, D, dbl_b, ws.x_final, p.grad_f32 + p.o_wout);
    gemm_dx(ws.cublas, R, 16, D, dbl_b, p.weight_bf16 + p.o_wout, ws.d_x_cur);

    launch_v72_rmsnorm_bwd(
        {R, D, p.cfg.rms_eps},
        {ws.d_x_cur,
         ws.x_blk[p.cfg.depth],
         p.weight_bf16 + p.o_lnf_g,
         ws.lnf_rstd,
         ws.d_x_cur,
         p.grad_f32 + p.o_lnf_g},
        stream
    );

    for (int l = p.cfg.depth - 1; l >= 0; --l) {
        // FFN backward
        gemm_dw_accum(ws.cublas, R, D, F, ws.d_x_cur, ws.ffn_act[l], p.grad_f32 + p.o_wdown[l]);
        gemm_dx(ws.cublas, R, D, F, ws.d_x_cur, p.weight_bf16 + p.o_wdown[l], ws.d_ffn_act);
        launch_v72_swiglu_bwd({R, F}, {ws.ffn_gu[l], nullptr, ws.d_ffn_act, ws.d_ffn_gu}, stream);
        gemm_dw_accum(ws.cublas, R, 2 * F, D, ws.d_ffn_gu, ws.ln2_out[l], p.grad_f32 + p.o_wup[l]);
        gemm_dx(ws.cublas, R, 2 * F, D, ws.d_ffn_gu, p.weight_bf16 + p.o_wup[l], ws.d_tmp_d);
        launch_v72_rmsnorm_bwd(
            {R, D, p.cfg.rms_eps},
            {ws.d_tmp_d,
             ws.x_mid[l],
             p.weight_bf16 + p.o_ln2_g[l],
             ws.ln2_rstd[l],
             ws.d_tmp_d,
             p.grad_f32 + p.o_ln2_g[l]},
            stream
        );
        launch_v72_bf16_add(ws.d_x_cur, ws.d_tmp_d, ws.d_x_cur, RD, stream);

        // Attention backward
        gemm_dw_accum(ws.cublas, R, D, D, ws.d_x_cur, ws.attn_out[l], p.grad_f32 + p.o_wo[l]);
        gemm_dx(ws.cublas, R, D, D, ws.d_x_cur, p.weight_bf16 + p.o_wo[l], ws.d_tmp_d);
        const unsigned int ab = static_cast<unsigned int>((B * H * kBNetBlocks + 3) / 4);
        v72_bnet_causal_attn_bwd_kernel<<<ab, 128U, 0U, stream>>>(
            {ws.qkv[l], ws.attn_out[l], ws.attn_probs[l], ws.d_tmp_d, ws.d_qkv, B, D, H}
        );
        gemm_dw_accum(ws.cublas, R, 3 * D, D, ws.d_qkv, ws.ln1_out[l], p.grad_f32 + p.o_wqkv[l]);
        gemm_dx(ws.cublas, R, 3 * D, D, ws.d_qkv, p.weight_bf16 + p.o_wqkv[l], ws.d_tmp_d);
        launch_v72_rmsnorm_bwd(
            {R, D, p.cfg.rms_eps},
            {ws.d_tmp_d,
             ws.x_blk[l],
             p.weight_bf16 + p.o_ln1_g[l],
             ws.ln1_rstd[l],
             ws.d_tmp_d,
             p.grad_f32 + p.o_ln1_g[l]},
            stream
        );
        launch_v72_bf16_add(ws.d_x_cur, ws.d_tmp_d, ws.d_x_cur, RD, stream);
    }

    // Stem projections backward (blk_pos, ctx_proj, enc_proj)
    const Sz bpos_n = static_cast<Sz>(kBNetBlocks) * static_cast<Sz>(D);
    v72_bnet_blk_pos_bwd_kernel<<<
        static_cast<unsigned int>((bpos_n + 255U) / 256U),
        256U,
        0U,
        stream>>>(ws.d_x_cur, p.grad_f32 + p.o_blk_pos, B, D);
    gemm_dw_accum(ws.cublas, R, D, 152, ws.d_x_cur, ws.ctx_in_bf16, p.grad_f32 + p.o_ctx_proj);
    const Sz bd = static_cast<Sz>(B) * static_cast<Sz>(D);
    v72_bnet_sum_blocks_bwd_kernel<<<
        static_cast<unsigned int>((bd + 255U) / 256U),
        256U,
        0U,
        stream>>>(ws.d_x_cur, ws.d_tmp_d, B, D);
    gemm_dw_accum(
        ws.cublas,
        B,
        D,
        p.cfg.enc_width,
        ws.d_tmp_d,
        ws.enc_mean_bf16,
        p.grad_f32 + p.o_enc_proj
    );

    // 4. Cautious-AdamW step
    hydra3::kernels::v8::launch_v8_component_gradnorm3(
        p.grad_f32,
        0U,
        p.total_numel,
        p.total_numel,
        p.total_numel,
        p.d_gnorm_sq4,
        p.d_nonfinite,
        stream
    );
    const int st = std::max(1, batch.step_idx);
    RlAdamWAnchorConfig ac{};
    ac.numel = p.total_numel;
    ac.lr = batch.lr;
    ac.anchor_wd = batch.weight_decay;
    ac.max_grad_norm = 1.0F;
    ac.bc1_inv = 1.0F / (1.0F - std::pow(0.9F, static_cast<float>(st)));
    ac.bc2_inv = 1.0F / (1.0F - std::pow(0.95F, static_cast<float>(st)));
    launch_v72_rl_cautious_adamw_anchor(
        ac,
        {p.master_f32,
         p.weight_bf16,
         nullptr,
         p.adam_m,
         p.adam_v,
         p.grad_f32,
         p.d_gnorm_sq4,
         p.d_nonfinite},
        stream
    );

    if (!sync_return_nll) {
        return 0.0F;
    }
    float h2[2]{};
    ck_c(cudaMemcpyAsync(h2, ws.d_loss_out, 8U, cudaMemcpyDeviceToHost, stream), "bnet d2h l");
    ck_c(cudaStreamSynchronize(stream), "bnet sync l");
    return (h2[1] > 0.0F) ? (h2[0] / h2[1]) : 0.0F;
}

}  // namespace hydra3::v72
