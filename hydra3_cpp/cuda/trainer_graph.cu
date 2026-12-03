#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/trainer.hpp"

namespace hydra3 {

// Optimizer state for the policy parameters.

PolicyOptimState::PolicyOptimState(const PolicyParams& params)
    : padded_numel_(params.padded_numel()) {
    ArenaPlanner p;
    const std::size_t o_g = p.reserve<float>(padded_numel_, 64U);
    const std::size_t o_m = p.reserve<float>(padded_numel_, 64U);
    const std::size_t o_v = p.reserve<float>(padded_numel_, 64U);
    const std::size_t o_sc = p.reserve<std::uint32_t>(4U, 64U);
    arena_.allocate(p.total_bytes(256U));
    arena_.zero_async(nullptr);

    grad_base_ = arena_.at<float>(o_g);
    m_base_ = arena_.at<float>(o_m);
    v_base_ = arena_.at<float>(o_v);
    auto* scalars = arena_.at<std::uint32_t>(o_sc);
    d_sum_sq_ = reinterpret_cast<float*>(scalars + 0);
    d_step_nonfinite_ = scalars + 1;
    d_epoch_nonfinite_ = scalars + 2;
    d_step_t_ = scalars + 3;
}

void PolicyOptimState::zero_grads_async(cudaStream_t stream) const {
    cuda_check(
        cudaMemsetAsync(grad_base_, 0, padded_numel_ * sizeof(float), stream),
        "PolicyOptimState::zero_grads_async"
    );
}

void PolicyOptimState::reset_optimizer_async(cudaStream_t stream) const {
    arena_.zero_async(stream);
}

std::uint32_t PolicyOptimState::download_step(cudaStream_t stream) const {
    std::uint32_t v = 0U;
    cuda_check(
        cudaMemcpyAsync(&v, d_step_t_, sizeof(v), cudaMemcpyDeviceToHost, stream),
        "download_step memcpy"
    );
    cuda_check(cudaStreamSynchronize(stream), "download_step sync");
    return v;
}

std::uint32_t PolicyOptimState::download_epoch_nonfinite(cudaStream_t stream) const {
    std::uint32_t v = 0U;
    cuda_check(
        cudaMemcpyAsync(&v, d_epoch_nonfinite_, sizeof(v), cudaMemcpyDeviceToHost, stream),
        "download_epoch_nonfinite memcpy"
    );
    cuda_check(cudaStreamSynchronize(stream), "download_epoch_nonfinite sync");
    return v;
}

void PolicyOptimState::reset_epoch_nonfinite_async(cudaStream_t stream) const {
    cuda_check(
        cudaMemsetAsync(d_epoch_nonfinite_, 0, sizeof(std::uint32_t), stream),
        "reset_epoch_nonfinite"
    );
}

// Training workspace for one policy update.

PolicyTrainWorkspace::PolicyTrainWorkspace(
    const ModelConfig& cfg,
    int max_batch,
    int max_cand_rows,
    bool enable_fp32
)
    : max_batch_(max_batch), max_cand_rows_(max_cand_rows) {
    const auto B = static_cast<std::size_t>(max_batch);
    const auto N = static_cast<std::size_t>(max_cand_rows);
    const auto S = static_cast<std::size_t>(kTokenCount);
    const auto W = static_cast<std::size_t>(cfg.width);
    const auto F = static_cast<std::size_t>(cfg.ff);
    const auto H = static_cast<std::size_t>(cfg.heads);
    const auto L = static_cast<std::size_t>(cfg.depth);
    const std::size_t tile_mult = (cfg.scorer == ScorerKind::Edit) ? 3U : 2U;

    const std::size_t bs_elems = B * S * W;
    const std::size_t enc_3d_elems = B * S * std::max(3U * W, F);
    const std::size_t tile_all_tot_elems = B *
        (static_cast<std::size_t>(kTileFaces) * tile_mult + static_cast<std::size_t>(kSeatTokens) +
         1U) *
        W;
    const std::size_t buf3d_elems = std::max(enc_3d_elems, tile_all_tot_elems);
    const std::size_t res_elems = std::max(B * 40U, 2U * N) * W;
    const std::size_t aux_elems = std::max(B * S, 2U * N) * W;

    // 1. Plan the BF16 activation arena with exact lifetime aliasing. This keeps
    //    the arena at or below 300 MiB at B = 1024 and N = 12288, while saving QKV
    //    for the top two encoder layers so two full QKV recompute GEMMs disappear.
    {
        ArenaPlanner p;
        std::vector<std::size_t> o_xin(L), o_xmid(L), o_ao(L), o_qkv(L, 0U);
        const std::size_t qkv_keep_from = (L > 2U) ? (L - 2U) : 0U;
        for (std::size_t l = 0; l < L; ++l) {
            o_xin[l] = p.reserve<__nv_bfloat16>(bs_elems);
            o_xmid[l] = p.reserve<__nv_bfloat16>(bs_elems);
            o_ao[l] = p.reserve<__nv_bfloat16>(bs_elems);
            if (l >= qkv_keep_from) {
                o_qkv[l] = p.reserve<__nv_bfloat16>(B * S * 3U * W);
            }
        }

        // The stage_pool buffers share memory over time:
        // - Encoder forward: buf_3d_a at offset 0.
        // - Scorer forward and backward: x_final, encoded or d_encoded,
        //   desc_pre/hid/delta, critic, tile_all, and finally the larger of the
        //   pub_out..score_h1 range and d_tile_all_buf.
        // - Encoder backward: buf_3d_a and buf_3d_b, once the norm_out backward
        //   has finished reading x_final and d_encoded.
        ArenaPlanner sp;
        const std::size_t so_xfin = sp.reserve<__nv_bfloat16>(bs_elems);
        const std::size_t so_enc = sp.reserve<__nv_bfloat16>(bs_elems);
        const std::size_t so_dpre = sp.reserve<__nv_bfloat16>(N * W);
        const std::size_t so_dhid = sp.reserve<__nv_bfloat16>(N * W);
        const std::size_t so_dlh = sp.reserve<__nv_bfloat16>(N * W);
        const std::size_t so_cln = sp.reserve<__nv_bfloat16>(B * 2U * W);
        const std::size_t so_ch1p = sp.reserve<__nv_bfloat16>(B * W);
        const std::size_t so_ch1 = sp.reserve<__nv_bfloat16>(B * W);
        const std::size_t so_tall = sp.reserve<__nv_bfloat16>(tile_all_tot_elems);

        // Tail of stage_pool for pub_out..score_h1. All of it is dead by the time
        // fused_desc_edit_bwd writes d_tile_all_buf.
        ArenaPlanner sp_tail;
        const std::size_t st_base = sp.total_bytes(64U);
        const std::size_t to_pub = sp_tail.reserve<__nv_bfloat16>(N * W);
        const std::size_t to_priv = sp_tail.reserve<__nv_bfloat16>(N * W);
        const std::size_t to_fln = sp_tail.reserve<__nv_bfloat16>(N * 2U * W);
        const std::size_t to_fh1p = sp_tail.reserve<__nv_bfloat16>(N * W);
        const std::size_t to_fh1 = sp_tail.reserve<__nv_bfloat16>(N * W);
        const std::size_t to_fout = sp_tail.reserve<__nv_bfloat16>(N * W);
        const std::size_t to_sln = sp_tail.reserve<__nv_bfloat16>(N * W);
        const std::size_t to_sh1p = sp_tail.reserve<__nv_bfloat16>(N * W);
        const std::size_t to_sh1 = sp_tail.reserve<__nv_bfloat16>(N * W);
        const std::size_t tail_bytes =
            std::max(sp_tail.total_bytes(64U), tile_all_tot_elems * sizeof(__nv_bfloat16));
        const std::size_t scorer_pool_bytes = st_base + tail_bytes;

        ArenaPlanner ep;
        const std::size_t eo_3a = ep.reserve<__nv_bfloat16>(enc_3d_elems);
        const std::size_t eo_3b = ep.reserve<__nv_bfloat16>(enc_3d_elems);
        const std::size_t enc_pool_bytes = ep.total_bytes(64U);

        // The encoder forward 3D scratch sits strictly after x_final and encoded,
        // so a multi-chunk L2-resident forward pass never overwrites chunk 0's
        // x_final or encoded buffers while it runs chunk 1.
        ArenaPlanner efp;
        (void)efp.reserve<__nv_bfloat16>(bs_elems);  // x_final
        (void)efp.reserve<__nv_bfloat16>(bs_elems);  // encoded
        const std::size_t eo_fwd_3a = efp.reserve<__nv_bfloat16>(enc_3d_elems);
        const std::size_t enc_fwd_pool_bytes = efp.total_bytes(64U);

        const std::size_t stage_pool_bytes =
            std::max(std::max(scorer_pool_bytes, enc_pool_bytes), enc_fwd_pool_bytes);
        const std::size_t o_stage = p.reserve<std::byte>(stage_pool_bytes, 64U);

        const std::size_t o_dr = p.reserve<__nv_bfloat16>(res_elems);
        const std::size_t o_db = p.reserve<__nv_bfloat16>(res_elems);
        const std::size_t o_da = p.reserve<__nv_bfloat16>(aux_elems);
        const std::size_t o_bg = p.reserve<__nv_bfloat16>(std::max(F, 3U * W), 64U);

        // FP32 statistics and loss buffers.
        const std::size_t o_nim = p.reserve<float>(B * S);
        const std::size_t o_nir = p.reserve<float>(B * S);
        const std::size_t o_nom = p.reserve<float>(B * S);
        const std::size_t o_nor = p.reserve<float>(B * S);
        std::vector<std::size_t> o_lam(L), o_lar(L), o_lfm(L), o_lfr(L), o_lse(L);
        for (std::size_t l = 0; l < L; ++l) {
            o_lam[l] = p.reserve<float>(B * S);
            o_lar[l] = p.reserve<float>(B * S);
            o_lfm[l] = p.reserve<float>(B * S);
            o_lfr[l] = p.reserve<float>(B * S);
            o_lse[l] = p.reserve<float>(B * H * S);
        }
        const std::size_t o_fm = p.reserve<float>(N);
        const std::size_t o_fr = p.reserve<float>(N);
        const std::size_t o_sm = p.reserve<float>(N);
        const std::size_t o_sr = p.reserve<float>(N);
        const std::size_t o_cm = p.reserve<float>(B);
        const std::size_t o_cr = p.reserve<float>(B);
        const std::size_t o_log = p.reserve<float>(N);
        const std::size_t o_val = p.reserve<float>(B);
        const std::size_t o_dlog = p.reserve<float>(N);
        const std::size_t o_dval = p.reserve<float>(B);
        const std::size_t o_met = p.reserve<float>(6U);
        const std::size_t o_act = p.reserve<std::uint32_t>(1U);

        // Contiguous block for shared_grads (cleared with one cudaMemsetAsync!)
        const std::size_t sg_begin = p.reserve<float>(tile_mult * W * W, 64U);
        const std::size_t o_sg_seat = p.reserve<float>(W * W, 64U);
        const std::size_t o_sg_glob = p.reserve<float>(2U * W * W, 64U);
        const std::size_t o_sg_ktab =
            p.reserve<float>(static_cast<std::size_t>(kActionKindCount) * W, 64U);
        const std::size_t o_sg_ns = p.reserve<float>(W, 64U);
        const std::size_t o_sg_np = p.reserve<float>(W, 64U);
        const std::size_t o_sg_sc = p.reserve<float>(14U * W, 64U);
        const std::size_t o_sg_wc = p.reserve<float>(W, 64U);
        const std::size_t o_sg_wr = p.reserve<float>(W, 64U);
        const std::size_t o_sg_be = p.reserve<float>(W, 64U);
        const std::size_t sg_end = p.total_bytes(64U);

        bf16_arena_.allocate(p.total_bytes(256U));
        bf16_arena_.zero_async(nullptr);

        x_in_blk.resize(L);
        x_mid_blk.resize(L);
        attn_o.resize(L);
        qkv_saved.assign(L, nullptr);
        ln_attn_mean.resize(L);
        ln_attn_rstd.resize(L);
        ln_ff_mean.resize(L);
        ln_ff_rstd.resize(L);
        attn_lse.resize(L);
        for (std::size_t l = 0; l < L; ++l) {
            x_in_blk[l] = bf16_arena_.at<__nv_bfloat16>(o_xin[l]);
            x_mid_blk[l] = bf16_arena_.at<__nv_bfloat16>(o_xmid[l]);
            attn_o[l] = bf16_arena_.at<__nv_bfloat16>(o_ao[l]);
            if (l >= qkv_keep_from) {
                qkv_saved[l] = bf16_arena_.at<__nv_bfloat16>(o_qkv[l]);
            }
            ln_attn_mean[l] = bf16_arena_.at<float>(o_lam[l]);
            ln_attn_rstd[l] = bf16_arena_.at<float>(o_lar[l]);
            ln_ff_mean[l] = bf16_arena_.at<float>(o_lfm[l]);
            ln_ff_rstd[l] = bf16_arena_.at<float>(o_lfr[l]);
            attn_lse[l] = bf16_arena_.at<float>(o_lse[l]);
        }

        x_final = bf16_arena_.at<__nv_bfloat16>(o_stage + so_xfin);
        encoded = bf16_arena_.at<__nv_bfloat16>(o_stage + so_enc);
        d_encoded = encoded;  // written in place after the critic backward pass

        desc_pre = bf16_arena_.at<__nv_bfloat16>(o_stage + so_dpre);
        desc_hid = bf16_arena_.at<__nv_bfloat16>(o_stage + so_dhid);
        delta_hid = bf16_arena_.at<__nv_bfloat16>(o_stage + so_dlh);
        critic_ln = bf16_arena_.at<__nv_bfloat16>(o_stage + so_cln);
        critic_h1_pre = bf16_arena_.at<__nv_bfloat16>(o_stage + so_ch1p);
        critic_h1 = bf16_arena_.at<__nv_bfloat16>(o_stage + so_ch1);
        tile_all_buf = bf16_arena_.at<__nv_bfloat16>(o_stage + so_tall);

        const std::size_t pub_base = o_stage + st_base;
        pub_out = bf16_arena_.at<__nv_bfloat16>(pub_base + to_pub);
        priv_out = bf16_arena_.at<__nv_bfloat16>(pub_base + to_priv);
        fuse_ln = bf16_arena_.at<__nv_bfloat16>(pub_base + to_fln);
        fuse_h1_pre = bf16_arena_.at<__nv_bfloat16>(pub_base + to_fh1p);
        fuse_h1 = bf16_arena_.at<__nv_bfloat16>(pub_base + to_fh1);
        fuse_out = bf16_arena_.at<__nv_bfloat16>(pub_base + to_fout);
        score_ln = bf16_arena_.at<__nv_bfloat16>(pub_base + to_sln);
        score_h1_pre = bf16_arena_.at<__nv_bfloat16>(pub_base + to_sh1p);
        score_h1 = bf16_arena_.at<__nv_bfloat16>(pub_base + to_sh1);
        d_tile_all_buf = bf16_arena_.at<__nv_bfloat16>(pub_base);

        buf_3d_fwd = bf16_arena_.at<__nv_bfloat16>(o_stage + eo_fwd_3a);
        buf_3d_a = bf16_arena_.at<__nv_bfloat16>(o_stage + eo_3a);
        buf_3d_b = bf16_arena_.at<__nv_bfloat16>(o_stage + eo_3b);
        d_res = bf16_arena_.at<__nv_bfloat16>(o_dr);
        d_branch = bf16_arena_.at<__nv_bfloat16>(o_db);
        d_aux = bf16_arena_.at<__nv_bfloat16>(o_da);
        d_bgrad_bf16 = bf16_arena_.at<__nv_bfloat16>(o_bg);

        norm_in_mean = bf16_arena_.at<float>(o_nim);
        norm_in_rstd = bf16_arena_.at<float>(o_nir);
        norm_out_mean = bf16_arena_.at<float>(o_nom);
        norm_out_rstd = bf16_arena_.at<float>(o_nor);
        fuse_mean = bf16_arena_.at<float>(o_fm);
        fuse_rstd = bf16_arena_.at<float>(o_fr);
        score_mean = bf16_arena_.at<float>(o_sm);
        score_rstd = bf16_arena_.at<float>(o_sr);
        critic_mean = bf16_arena_.at<float>(o_cm);
        critic_rstd = bf16_arena_.at<float>(o_cr);
        logits_f32 = bf16_arena_.at<float>(o_log);
        values_f32 = bf16_arena_.at<float>(o_val);
        d_logits_f32 = bf16_arena_.at<float>(o_dlog);
        d_values_f32 = bf16_arena_.at<float>(o_dval);
        d_metrics6 = bf16_arena_.at<float>(o_met);
        d_actor_rows = bf16_arena_.at<std::uint32_t>(o_act);

        shared_grads_raw = bf16_arena_.at<std::byte>(sg_begin);
        shared_grads_bytes = sg_end - sg_begin;
        shared_grads.d_w_tile_all = bf16_arena_.at<float>(sg_begin);
        shared_grads.d_w_seat = bf16_arena_.at<float>(o_sg_seat);
        shared_grads.d_w_global = bf16_arena_.at<float>(o_sg_glob);
        shared_grads.d_kind_table = bf16_arena_.at<float>(o_sg_ktab);
        shared_grads.d_null_seat_proj = bf16_arena_.at<float>(o_sg_ns);
        shared_grads.d_null_prim = bf16_arena_.at<float>(o_sg_np);
        shared_grads.d_w_scal_t = bf16_arena_.at<float>(o_sg_sc);
        shared_grads.d_w_count = bf16_arena_.at<float>(o_sg_wc);
        shared_grads.d_w_red = bf16_arena_.at<float>(o_sg_wr);
        shared_grads.d_b_edit = bf16_arena_.at<float>(o_sg_be);
    }

    // 2. Optional FP32 activation arena, used for exact FP32 parity checks and
    //    finite-difference gradient checks.
    if (enable_fp32) {
        ArenaPlanner p;
        const std::size_t o_xpre = p.reserve<float>(bs_elems);
        std::vector<std::size_t> o_xin(L), o_xmid(L), o_ao(L);
        for (std::size_t l = 0; l < L; ++l) {
            o_xin[l] = p.reserve<float>(bs_elems);
            o_xmid[l] = p.reserve<float>(bs_elems);
            o_ao[l] = p.reserve<float>(bs_elems);
        }
        const std::size_t o_xfin = p.reserve<float>(bs_elems);
        const std::size_t o_enc = p.reserve<float>(bs_elems);
        const std::size_t o_denc = p.reserve<float>(bs_elems);
        const std::size_t o_dpre = p.reserve<float>(N * W);
        const std::size_t o_dhid = p.reserve<float>(N * W);
        const std::size_t o_dlh = p.reserve<float>(N * W);
        const std::size_t o_pub = p.reserve<float>(N * W);
        const std::size_t o_priv = p.reserve<float>(N * W);
        const std::size_t o_fln = p.reserve<float>(N * 2U * W);
        const std::size_t o_fh1p = p.reserve<float>(N * W);
        const std::size_t o_fh1 = p.reserve<float>(N * W);
        const std::size_t o_fout = p.reserve<float>(N * W);
        const std::size_t o_sln = p.reserve<float>(N * W);
        const std::size_t o_sh1p = p.reserve<float>(N * W);
        const std::size_t o_sh1 = p.reserve<float>(N * W);
        const std::size_t o_cln = p.reserve<float>(B * 2U * W);
        const std::size_t o_ch1p = p.reserve<float>(B * W);
        const std::size_t o_ch1 = p.reserve<float>(B * W);
        const std::size_t o_3a = p.reserve<float>(buf3d_elems);
        const std::size_t o_3b = p.reserve<float>(buf3d_elems);
        const std::size_t o_dr = p.reserve<float>(res_elems);
        const std::size_t o_db = p.reserve<float>(res_elems);
        const std::size_t o_da = p.reserve<float>(aux_elems);

        fp32_arena_.allocate(p.total_bytes(256U));
        fp32_arena_.zero_async(nullptr);

        fx_pre_in = fp32_arena_.at<float>(o_xpre);
        fx_in_blk.resize(L);
        fx_mid_blk.resize(L);
        fattn_o.resize(L);
        for (std::size_t l = 0; l < L; ++l) {
            fx_in_blk[l] = fp32_arena_.at<float>(o_xin[l]);
            fx_mid_blk[l] = fp32_arena_.at<float>(o_xmid[l]);
            fattn_o[l] = fp32_arena_.at<float>(o_ao[l]);
        }
        fx_final = fp32_arena_.at<float>(o_xfin);
        fencoded = fp32_arena_.at<float>(o_enc);
        fd_encoded = fp32_arena_.at<float>(o_denc);
        fdesc_pre = fp32_arena_.at<float>(o_dpre);
        fdesc_hid = fp32_arena_.at<float>(o_dhid);
        fdelta_hid = fp32_arena_.at<float>(o_dlh);
        fpub_out = fp32_arena_.at<float>(o_pub);
        fpriv_out = fp32_arena_.at<float>(o_priv);
        ffuse_ln = fp32_arena_.at<float>(o_fln);
        ffuse_h1_pre = fp32_arena_.at<float>(o_fh1p);
        ffuse_h1 = fp32_arena_.at<float>(o_fh1);
        ffuse_out = fp32_arena_.at<float>(o_fout);
        fscore_ln = fp32_arena_.at<float>(o_sln);
        fscore_h1_pre = fp32_arena_.at<float>(o_sh1p);
        fscore_h1 = fp32_arena_.at<float>(o_sh1);
        fcritic_ln = fp32_arena_.at<float>(o_cln);
        fcritic_h1_pre = fp32_arena_.at<float>(o_ch1p);
        fcritic_h1 = fp32_arena_.at<float>(o_ch1);
        fbuf_3d_a = fp32_arena_.at<float>(o_3a);
        fbuf_3d_b = fp32_arena_.at<float>(o_3b);
        fd_res = fp32_arena_.at<float>(o_dr);
        fd_branch = fp32_arena_.at<float>(o_db);
        fd_aux = fp32_arena_.at<float>(o_da);
    }
}

// Policy trainer.

void PolicyTrainer::prepare_bf16(
    const ModelConfig& cfg,
    int batch,
    int cand_rows,
    cudaStream_t stream
) {
    const int enc_chunks = (batch >= 768 && (batch % 2) == 0) ? 2 : 1;
    const int bs_enc = (batch / enc_chunks) * kTokenCount;
    const int W = cfg.width;
    const int F = cfg.ff;
    const int tile_cols = (cfg.scorer == ScorerKind::Edit) ? (3 * W) : (2 * W);

    auto prep_fwd = [&](int m, int n, int k, GemmEpilogue ep) {
        if (m > 0 && n > 0 && k > 0) {
            cublas_.prepare(GemmKey{m, n, k, GemmDtype::BF16, false, true, ep, false}, stream);
        }
    };
    auto prep_dx = [&](int m, int n, int k) {
        if (m > 0 && n > 0 && k > 0) {
            cublas_.prepare(
                GemmKey{m, k, n, GemmDtype::BF16, false, false, GemmEpilogue::Default, false},
                stream
            );
        }
    };
    auto prep_dw = [&](int m, int n, int k, bool acc) {
        if (m > 0 && n > 0 && k > 0) {
            cublas_.prepare(
                GemmKey{n, k, m, GemmDtype::BF16_OUT_FP32, true, false, GemmEpilogue::Default, acc},
                stream
            );
        }
    };

    // Forward GEMMs (encoder uses L2-resident bs_enc chunks)
    prep_fwd(bs_enc, W, kTokenWidth, GemmEpilogue::Bias);
    prep_fwd(bs_enc, 3 * W, W, GemmEpilogue::Bias);
    prep_fwd(bs_enc, W, W, GemmEpilogue::Default);  // attn_out (bias fused into add_ln_fwd)
    prep_fwd(bs_enc, F, W, GemmEpilogue::GeluBias);
    prep_fwd(bs_enc, F, W, GemmEpilogue::GeluAuxBias);  // recomputed during the backward pass
    prep_fwd(bs_enc, W, F, GemmEpilogue::Default);  // ff.2 (bias fused into add_ln_fwd)
    prep_fwd(batch * kTileFaces, tile_cols, W, GemmEpilogue::Default);
    prep_fwd(batch * kSeatTokens, W, W, GemmEpilogue::Default);
    prep_fwd(batch, W, 2 * W, GemmEpilogue::Bias);
    prep_fwd(batch, W, 2 * W, GemmEpilogue::GeluAuxBias);
    prep_fwd(cand_rows, W, W, GemmEpilogue::Bias);
    prep_fwd(cand_rows, W, W, GemmEpilogue::Default);
    prep_fwd(cand_rows, W, 2 * W, GemmEpilogue::GeluAuxBias);
    prep_fwd(cand_rows, W, W, GemmEpilogue::GeluAuxBias);

    // Backward dX GEMMs
    prep_dx(bs_enc, W, F);
    (void)cublas_.try_prepare(
        GemmKey{bs_enc, F, W, GemmDtype::BF16, false, false, GemmEpilogue::DgeluBgrad, false},
        stream
    );
    prep_dx(bs_enc, F, W);
    prep_dx(bs_enc, W, W);
    prep_dx(bs_enc, 3 * W, W);
    prep_dx(batch * kTileFaces, tile_cols, W);
    prep_dx(batch * kSeatTokens, W, W);
    prep_dx(batch, W, 2 * W);
    prep_dx(cand_rows, W, W);
    prep_dx(cand_rows, W, 2 * W);

    // Backward dW GEMMs: BF16 inputs with FP32 output.
    prep_dw(bs_enc, W, kTokenWidth, true);
    prep_dw(bs_enc, 3 * W, W, true);
    prep_dw(bs_enc, W, W, true);
    prep_dw(bs_enc, F, W, true);
    prep_dw(bs_enc, W, F, true);
    prep_dw(batch * kTileFaces, tile_cols, W, false);
    prep_dw(batch * kSeatTokens, W, W, false);
    prep_dw(batch, W, 2 * W, false);
    prep_dw(batch, W, 2 * W, true);
    prep_dw(cand_rows, W, W, true);
    prep_dw(cand_rows, W, 2 * W, true);
}

void PolicyTrainer::forward_backward_bf16(
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::uint8_t* chosen_idx,
    const float* target,
    const float* old_logp,
    const float* old_value,
    int batch,
    int cand_rows,
    const PpoConfig& ppo_cfg,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    if (batch > ws.max_batch() || cand_rows > ws.max_cand_rows()) {
        throw std::invalid_argument("PolicyTrainer::forward_backward_bf16 exceeds workspace");
    }
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int BS = batch * kTokenCount;
    const int W = cfg.width;
    const int F = cfg.ff;
    const bool is_edit = (cfg.scorer == ScorerKind::Edit);
    const int tile_cols = is_edit ? (3 * W) : (2 * W);

    // 1. Forward pass with the activation cache. Batches of 512 or more are split
    //    into two chunks that stay resident in L2.
    const int enc_chunks = (batch >= 768 && (batch % 2) == 0) ? 2 : 1;
    const int b_ch = batch / enc_chunks;
    const int bs_ch = b_ch * kTokenCount;

    for (int c = 0; c < enc_chunks; ++c) {
        const std::size_t tok_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(kTokenWidth);
        const std::size_t row_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(W);
        const std::size_t stat_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch);
        const std::size_t qkv_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(3 * W);
        const std::size_t lse_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(b_ch) *
            static_cast<std::size_t>(cfg.heads * kTokenCount);

        cublas_.linear_bf16(
            bs_ch,
            W,
            kTokenWidth,
            tokens_bf16 + tok_off,
            params.bf16(ids.features_w),
            params.bf16(ids.features_b),
            ws.d_branch,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        kernels::launch_add_role_ln_fwd_bf16(
            ws.d_branch,
            params.role_table_bf16(),
            params.bf16(ids.norm_in_w),
            params.bf16(ids.norm_in_b),
            nullptr,
            ws.x_in_blk[0] + row_off,
            ws.norm_in_mean + stat_off,
            ws.norm_in_rstd + stat_off,
            b_ch,
            kTokenCount,
            W,
            stream
        );

        kernels::launch_ln_fwd_bf16(
            ws.x_in_blk[0] + row_off,
            params.bf16(ids.blocks[0].norm_attn_w),
            params.bf16(ids.blocks[0].norm_attn_b),
            ws.d_aux,
            ws.ln_attn_mean[0] + stat_off,
            ws.ln_attn_rstd[0] + stat_off,
            bs_ch,
            W,
            stream
        );

        for (int l = 0; l < cfg.depth; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& b = ids.blocks[lu];
            __nv_bfloat16* qkv_dst =
                (ws.qkv_saved[lu] != nullptr) ? (ws.qkv_saved[lu] + qkv_off) : ws.buf_3d_fwd;
            cublas_.linear_bf16(
                bs_ch,
                3 * W,
                W,
                ws.d_aux,
                params.bf16(b.qkv_w),
                params.bf16(b.qkv_b),
                qkv_dst,
                GemmEpilogue::Bias,
                nullptr,
                stream
            );
            kernels::launch_attn_fwd_qkv_bf16(
                qkv_dst,
                ws.attn_o[lu] + row_off,
                ws.attn_lse[lu] + lse_off,
                b_ch,
                kTokenCount,
                cfg.heads,
                cfg.head_dim(),
                stream
            );
            cublas_.linear_bf16(
                bs_ch,
                W,
                W,
                ws.attn_o[lu] + row_off,
                params.bf16(b.attn_out_w),
                nullptr,
                ws.d_branch,
                GemmEpilogue::Default,
                nullptr,
                stream
            );
            kernels::launch_add_ln_fwd_bf16(
                ws.x_in_blk[lu] + row_off,
                ws.d_branch,
                ws.x_mid_blk[lu] + row_off,
                params.bf16(b.norm_ff_w),
                params.bf16(b.norm_ff_b),
                ws.d_aux,
                ws.ln_ff_mean[lu] + stat_off,
                ws.ln_ff_rstd[lu] + stat_off,
                bs_ch,
                W,
                stream,
                params.bf16(b.attn_out_b)
            );
            cublas_.linear_bf16(
                bs_ch,
                F,
                W,
                ws.d_aux,
                params.bf16(b.ff0_w),
                params.bf16(b.ff0_b),
                ws.buf_3d_fwd,
                GemmEpilogue::GeluBias,
                nullptr,
                stream
            );
            cublas_.linear_bf16(
                bs_ch,
                W,
                F,
                ws.buf_3d_fwd,
                params.bf16(b.ff2_w),
                nullptr,
                ws.d_branch,
                GemmEpilogue::Default,
                nullptr,
                stream
            );
            if (l + 1 < cfg.depth) {
                const auto& nb = ids.blocks[lu + 1U];
                kernels::launch_add_ln_fwd_bf16(
                    ws.x_mid_blk[lu] + row_off,
                    ws.d_branch,
                    ws.x_in_blk[lu + 1U] + row_off,
                    params.bf16(nb.norm_attn_w),
                    params.bf16(nb.norm_attn_b),
                    ws.d_aux,
                    ws.ln_attn_mean[lu + 1U] + stat_off,
                    ws.ln_attn_rstd[lu + 1U] + stat_off,
                    bs_ch,
                    W,
                    stream,
                    params.bf16(b.ff2_b)
                );
            } else {
                kernels::launch_add_ln_fwd_bf16(
                    ws.x_mid_blk[lu] + row_off,
                    ws.d_branch,
                    ws.x_final + row_off,
                    params.bf16(ids.norm_out_w),
                    params.bf16(ids.norm_out_b),
                    ws.encoded + row_off,
                    ws.norm_out_mean + stat_off,
                    ws.norm_out_rstd + stat_off,
                    bs_ch,
                    W,
                    stream,
                    params.bf16(b.ff2_b)
                );
            }
        }
    }

    // Critic forward (always run in PPO mode; skip or zero in BC mode)
    if (!ppo_cfg.bc_mode) {
        kernels::launch_gather_pair_ln_fwd_bf16(
            ws.encoded,
            params.bf16(ids.critic_ln_w),
            params.bf16(ids.critic_ln_b),
            ws.critic_ln,
            ws.critic_mean,
            ws.critic_rstd,
            batch,
            kTokenCount,
            kMatchToken,
            kSelfSeatToken,
            W,
            stream
        );
        cublas_.linear_bf16(
            batch,
            W,
            2 * W,
            ws.critic_ln,
            params.bf16(ids.critic1_w),
            params.bf16(ids.critic1_b),
            ws.critic_h1,
            GemmEpilogue::GeluAuxBias,
            ws.critic_h1_pre,
            stream
        );
        kernels::launch_dot1_bias_bf16(
            ws.critic_h1,
            params.bf16(ids.critic3_w),
            params.bf16(ids.critic3_b),
            ws.values_f32,
            batch,
            W,
            stream
        );
    }

    // Scorer forward. The tiles_in, seats_in, and global_in buffers live in ws.d_res;
    // tile_all, seat_proj, and global_term live in ws.buf_3d_a.
    const std::size_t tiles_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kTileFaces) * static_cast<std::size_t>(W);
    const std::size_t seats_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kSeatTokens) * static_cast<std::size_t>(W);
    __nv_bfloat16* tiles_in = ws.d_res;
    __nv_bfloat16* seats_in = tiles_in + tiles_elems;
    __nv_bfloat16* global_in = seats_in + seats_elems;

    const std::size_t tile_all_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kTileFaces) * static_cast<std::size_t>(tile_cols);
    __nv_bfloat16* tile_all = ws.tile_all_buf;
    __nv_bfloat16* seat_proj = tile_all + tile_all_elems;
    __nv_bfloat16* global_term = seat_proj + seats_elems;

    kernels::launch_extract_tiles_and_seats_bf16(ws.encoded, tiles_in, seats_in, batch, W, stream);
    kernels::launch_gather_pair_bf16(
        ws.encoded,
        global_in,
        batch,
        kTokenCount,
        kMatchToken,
        kSelfSeatToken,
        W,
        stream
    );

    const auto& pk = params.packed_bf16();
    cublas_.linear_bf16(
        batch * kTileFaces,
        tile_cols,
        W,
        tiles_in,
        pk.w_tile_all,
        nullptr,
        tile_all,
        GemmEpilogue::Default,
        nullptr,
        stream
    );
    cublas_.linear_bf16(
        batch * kSeatTokens,
        W,
        W,
        seats_in,
        pk.w_seat,
        nullptr,
        seat_proj,
        GemmEpilogue::Default,
        nullptr,
        stream
    );
    cublas_.linear_bf16(
        batch,
        W,
        2 * W,
        global_in,
        pk.w_global,
        params.bf16(ids.desc_p0_b),
        global_term,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );

    kernels::launch_fused_desc_edit_fwd_bf16(
        desc_i8,
        offsets,
        legal_count,
        tokens_bf16,
        pk.kind_table,
        seat_proj,
        pk.null_seat_proj,
        tile_all,
        pk.null_prim,
        global_term,
        pk.w_scal_t,
        pk.w_count,
        pk.w_red,
        is_edit ? params.bf16(ids.edit0_b) : nullptr,
        ws.desc_pre,
        ws.desc_hid,
        ws.delta_hid,
        is_edit,
        batch,
        W,
        stream
    );

    cublas_.linear_bf16(
        cand_rows,
        W,
        W,
        ws.desc_hid,
        params.bf16(ids.desc_p2_w),
        params.bf16(ids.desc_p2_b),
        ws.pub_out,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );
    const __nv_bfloat16* rep = ws.pub_out;
    if (is_edit) {
        cublas_.linear_bf16(
            cand_rows,
            W,
            W,
            ws.delta_hid,
            params.bf16(ids.edit2_w),
            nullptr,
            ws.priv_out,
            GemmEpilogue::Default,
            nullptr,
            stream
        );
        kernels::launch_cat2_ln_fwd_bf16(
            ws.priv_out,
            ws.pub_out,
            params.bf16(ids.fuse_ln_w),
            params.bf16(ids.fuse_ln_b),
            ws.fuse_ln,
            ws.fuse_mean,
            ws.fuse_rstd,
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bf16(
            cand_rows,
            W,
            2 * W,
            ws.fuse_ln,
            params.bf16(ids.fuse1_w),
            params.bf16(ids.fuse1_b),
            ws.fuse_h1,
            GemmEpilogue::GeluAuxBias,
            ws.fuse_h1_pre,
            stream
        );
        cublas_.linear_bf16(
            cand_rows,
            W,
            W,
            ws.fuse_h1,
            params.bf16(ids.fuse3_w),
            params.bf16(ids.fuse3_b),
            ws.fuse_out,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        rep = ws.fuse_out;
    }

    kernels::launch_ln_fwd_bf16(
        rep,
        params.bf16(ids.score_ln_w),
        params.bf16(ids.score_ln_b),
        ws.score_ln,
        ws.score_mean,
        ws.score_rstd,
        cand_rows,
        W,
        stream
    );
    cublas_.linear_bf16(
        cand_rows,
        W,
        W,
        ws.score_ln,
        params.bf16(ids.score1_w),
        params.bf16(ids.score1_b),
        ws.score_h1,
        GemmEpilogue::GeluAuxBias,
        ws.score_h1_pre,
        stream
    );
    kernels::launch_dot1_bias_bf16(
        ws.score_h1,
        params.bf16(ids.score3_w),
        params.bf16(ids.score3_b),
        ws.logits_f32,
        cand_rows,
        W,
        stream
    );

    // 2. Loss and the full backward pass.
    optim.zero_grads_async(stream);
    cuda_check(
        cudaMemsetAsync(ws.shared_grads_raw, 0, ws.shared_grads_bytes, stream),
        "zero shared_grads"
    );

    kernels::launch_ppo_or_bc_loss_bwd(
        ws.logits_f32,
        ppo_cfg.bc_mode ? nullptr : ws.values_f32,
        offsets,
        legal_count,
        chosen_idx,
        target,
        old_logp,
        old_value,
        ws.d_logits_f32,
        ws.d_values_f32,
        ws.d_metrics6,
        ws.d_actor_rows,
        batch,
        cand_rows,
        ppo_cfg.bc_mode,
        ppo_cfg.clip,
        ppo_cfg.value_coef,
        ppo_cfg.entropy_coef,
        stream
    );

    // Critic backward. It initializes ws.d_encoded on tokens 34 and 38.
    if (!ppo_cfg.bc_mode) {
        kernels::launch_dot1_bias_bwd_bf16(
            ws.d_values_f32,
            ws.critic_h1,
            params.bf16(ids.critic3_w),
            ws.d_aux,
            optim.grad(params, ids.critic3_w),
            optim.grad(params, ids.critic3_b),
            batch,
            W,
            stream
        );
        kernels::launch_dgelu_bgrad_bf16(
            ws.d_aux,
            ws.critic_h1_pre,
            ws.d_branch,
            optim.grad(params, ids.critic1_b),
            batch,
            W,
            stream
        );
        cublas_.linear_bwd_dw_bf16_f32(
            batch,
            W,
            2 * W,
            ws.d_branch,
            ws.critic_ln,
            optim.grad(params, ids.critic1_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_bf16(
            batch,
            W,
            2 * W,
            ws.d_branch,
            params.bf16(ids.critic1_w),
            ws.d_aux,
            false,
            stream
        );
        kernels::launch_gather_pair_ln_bwd_bf16(
            ws.d_aux,
            ws.encoded,
            params.bf16(ids.critic_ln_w),
            ws.critic_mean,
            ws.critic_rstd,
            ws.d_encoded,
            optim.grad(params, ids.critic_ln_w),
            optim.grad(params, ids.critic_ln_b),
            batch,
            kTokenCount,
            kMatchToken,
            kSelfSeatToken,
            W,
            false,
            stream
        );
    } else {
        cuda_check(
            cudaMemsetAsync(
                ws.d_encoded,
                0,
                static_cast<std::size_t>(BS) * static_cast<std::size_t>(W) * sizeof(__nv_bfloat16),
                stream
            ),
            "zero d_encoded bc"
        );
    }

    // Score head backward
    kernels::launch_dot1_bias_bwd_bf16(
        ws.d_logits_f32,
        ws.score_h1,
        params.bf16(ids.score3_w),
        ws.d_aux,
        optim.grad(params, ids.score3_w),
        optim.grad(params, ids.score3_b),
        cand_rows,
        W,
        stream
    );
    kernels::launch_dgelu_bgrad_bf16(
        ws.d_aux,
        ws.score_h1_pre,
        ws.d_branch,
        optim.grad(params, ids.score1_b),
        cand_rows,
        W,
        stream
    );
    cublas_.linear_bwd_dw_bf16_f32(
        cand_rows,
        W,
        W,
        ws.d_branch,
        ws.score_ln,
        optim.grad(params, ids.score1_w),
        true,
        stream
    );
    cublas_.linear_bwd_dx_bf16(
        cand_rows,
        W,
        W,
        ws.d_branch,
        params.bf16(ids.score1_w),
        ws.d_aux,
        false,
        stream
    );
    kernels::launch_ln_bwd_bf16(
        ws.d_aux,
        rep,
        params.bf16(ids.score_ln_w),
        ws.score_mean,
        ws.score_rstd,
        ws.d_branch,
        optim.grad(params, ids.score_ln_w),
        optim.grad(params, ids.score_ln_b),
        cand_rows,
        W,
        false,
        stream,
        is_edit ? optim.grad(params, ids.fuse3_b) : optim.grad(params, ids.desc_p2_b)
    );

    // Fused, edit, and descriptor backward.
    const std::size_t cand_w = static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W);
    __nv_bfloat16* d_desc_hid = ws.d_aux;
    __nv_bfloat16* d_delta_hid = ws.d_aux + cand_w;
    if (is_edit) {
        cublas_.linear_bwd_dw_bf16_f32(
            cand_rows,
            W,
            W,
            ws.d_branch,
            ws.fuse_h1,
            optim.grad(params, ids.fuse3_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_bf16(
            cand_rows,
            W,
            W,
            ws.d_branch,
            params.bf16(ids.fuse3_w),
            ws.d_aux,
            false,
            stream
        );
        kernels::launch_dgelu_bgrad_bf16(
            ws.d_aux,
            ws.fuse_h1_pre,
            ws.d_branch,
            optim.grad(params, ids.fuse1_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_bf16_f32(
            cand_rows,
            W,
            2 * W,
            ws.d_branch,
            ws.fuse_ln,
            optim.grad(params, ids.fuse1_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_bf16(
            cand_rows,
            W,
            2 * W,
            ws.d_branch,
            params.bf16(ids.fuse1_w),
            ws.d_aux,
            false,
            stream
        );
        __nv_bfloat16* d_priv = ws.d_branch;
        __nv_bfloat16* d_pub = ws.d_branch + cand_w;
        kernels::launch_cat2_ln_bwd_bf16(
            ws.d_aux,
            ws.priv_out,
            ws.pub_out,
            params.bf16(ids.fuse_ln_w),
            ws.fuse_mean,
            ws.fuse_rstd,
            d_priv,
            d_pub,
            optim.grad(params, ids.fuse_ln_w),
            optim.grad(params, ids.fuse_ln_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_bf16_f32(
            cand_rows,
            W,
            W,
            d_priv,
            ws.delta_hid,
            optim.grad(params, ids.edit2_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_bf16(
            cand_rows,
            W,
            W,
            d_priv,
            params.bf16(ids.edit2_w),
            d_delta_hid,
            false,
            stream
        );
        kernels::launch_bias_grad_bf16(
            d_pub,
            optim.grad(params, ids.desc_p2_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_bf16_f32(
            cand_rows,
            W,
            W,
            d_pub,
            ws.desc_hid,
            optim.grad(params, ids.desc_p2_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_bf16(
            cand_rows,
            W,
            W,
            d_pub,
            params.bf16(ids.desc_p2_w),
            d_desc_hid,
            false,
            stream
        );
    } else {
        __nv_bfloat16* d_pub = ws.d_branch;
        cublas_.linear_bwd_dw_bf16_f32(
            cand_rows,
            W,
            W,
            d_pub,
            ws.desc_hid,
            optim.grad(params, ids.desc_p2_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_bf16(
            cand_rows,
            W,
            W,
            d_pub,
            params.bf16(ids.desc_p2_w),
            d_desc_hid,
            false,
            stream
        );
    }

    __nv_bfloat16* d_tile_all = ws.d_tile_all_buf;
    __nv_bfloat16* d_seat_proj = d_tile_all + tile_all_elems;
    __nv_bfloat16* d_global_term = d_seat_proj + seats_elems;
    kernels::launch_fused_desc_edit_bwd_bf16(
        desc_i8,
        offsets,
        legal_count,
        tokens_bf16,
        tile_all,
        pk.w_count,
        pk.w_red,
        is_edit ? params.bf16(ids.edit0_b) : nullptr,
        ws.desc_pre,
        d_desc_hid,
        d_delta_hid,
        d_tile_all,
        d_seat_proj,
        d_global_term,
        ws.shared_grads,
        is_edit,
        batch,
        W,
        stream
    );

    __nv_bfloat16* d_tiles = ws.d_branch;
    __nv_bfloat16* d_seats = d_tiles + tiles_elems;
    __nv_bfloat16* d_global_in = d_seats + seats_elems;

    cublas_.linear_bwd_dw_bf16_f32(
        batch * kTileFaces,
        tile_cols,
        W,
        d_tile_all,
        tiles_in,
        ws.shared_grads.d_w_tile_all,
        false,
        stream
    );
    cublas_.linear_bwd_dx_bf16(
        batch * kTileFaces,
        tile_cols,
        W,
        d_tile_all,
        pk.w_tile_all,
        d_tiles,
        false,
        stream
    );
    cublas_.linear_bwd_dw_bf16_f32(
        batch * kSeatTokens,
        W,
        W,
        d_seat_proj,
        seats_in,
        ws.shared_grads.d_w_seat,
        false,
        stream
    );
    cublas_.linear_bwd_dx_bf16(
        batch * kSeatTokens,
        W,
        W,
        d_seat_proj,
        pk.w_seat,
        d_seats,
        false,
        stream
    );
    kernels::launch_bias_grad_bf16(
        d_global_term,
        optim.grad(params, ids.desc_p0_b),
        batch,
        W,
        stream
    );
    cublas_.linear_bwd_dw_bf16_f32(
        batch,
        W,
        2 * W,
        d_global_term,
        global_in,
        ws.shared_grads.d_w_global,
        false,
        stream
    );
    cublas_.linear_bwd_dx_bf16(
        batch,
        W,
        2 * W,
        d_global_term,
        pk.w_global,
        d_global_in,
        false,
        stream
    );

    kernels::launch_unpack_scorer_grads_f32(
        ws.shared_grads,
        params.fp32(ids.desc_p0_w),
        params.fp32(ids.desc_kind),
        params.fp32(ids.desc_null_seat),
        params.fp32(ids.desc_null_tile),
        optim.grad(params, ids.desc_p0_w),
        optim.grad(params, ids.desc_kind),
        optim.grad(params, ids.desc_null_seat),
        optim.grad(params, ids.desc_null_tile),
        is_edit ? optim.grad(params, ids.edit0_w) : nullptr,
        is_edit ? optim.grad(params, ids.edit0_b) : nullptr,
        is_edit,
        W,
        stream
    );

    kernels::launch_scatter_scorer_d_encoded_bf16(
        d_tiles,
        d_seats,
        d_global_in,
        ws.d_encoded,
        batch,
        W,
        stream
    );

    // 3. Encoder backward: L2-resident chunking, the top two QKV layers saved, and
    //    the fused dGELU and bias-gradient kernel.
    const bool use_fused_dgelu_bgrad = cublas_.is_prepared(
        GemmKey{bs_ch, F, W, GemmDtype::BF16, false, false, GemmEpilogue::DgeluBgrad, false}
    );

    // Run the norm_out backward once across the full batch, so x_final and
    // d_encoded in stage_pool are completely dead before buf_3d_a and buf_3d_b
    // reuse that memory.
    kernels::launch_ln_bwd_bf16(
        ws.d_encoded,
        ws.x_final,
        params.bf16(ids.norm_out_w),
        ws.norm_out_mean,
        ws.norm_out_rstd,
        ws.d_res,
        optim.grad(params, ids.norm_out_w),
        optim.grad(params, ids.norm_out_b),
        BS,
        W,
        false,
        stream,
        (cfg.depth > 0)
            ? optim.grad(params, ids.blocks[static_cast<std::size_t>(cfg.depth - 1)].ff2_b)
            : nullptr
    );

    for (int c = 0; c < enc_chunks; ++c) {
        const std::size_t tok_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(kTokenWidth);
        const std::size_t row_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(W);
        const std::size_t stat_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch);
        const std::size_t qkv_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(3 * W);
        const std::size_t lse_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(b_ch) *
            static_cast<std::size_t>(cfg.heads * kTokenCount);
        __nv_bfloat16* d_res_c = ws.d_res + row_off;

        for (int l = cfg.depth - 1; l >= 0; --l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& b = ids.blocks[lu];

            // Recompute ln_ff without a reduction, using the saved mean and rstd plus
            // ff_h1 and ff_h1_pre.
            kernels::launch_ln_apply_stats_bf16(
                ws.x_mid_blk[lu] + row_off,
                params.bf16(b.norm_ff_w),
                params.bf16(b.norm_ff_b),
                ws.ln_ff_mean[lu] + stat_off,
                ws.ln_ff_rstd[lu] + stat_off,
                ws.d_aux,
                bs_ch,
                W,
                stream
            );
            cublas_.linear_bf16(
                bs_ch,
                F,
                W,
                ws.d_aux,
                params.bf16(b.ff0_w),
                params.bf16(b.ff0_b),
                ws.buf_3d_a,
                GemmEpilogue::GeluAuxBias,
                ws.buf_3d_b,
                stream
            );

            // FFN backward. One cuBLASLt DGELU_BGRAD call fuses dX_ff2, the dGELU
            // step, and the ff0_b gradient.
            cublas_.linear_bwd_dw_bf16_f32(
                bs_ch,
                W,
                F,
                d_res_c,
                ws.buf_3d_a,
                optim.grad(params, b.ff2_w),
                true,
                stream
            );
            __nv_bfloat16* d_h1_pre = nullptr;
            if (use_fused_dgelu_bgrad) {
                cublas_.linear_bwd_dx_dgelu_bgrad_bf16(
                    bs_ch,
                    W,
                    F,
                    d_res_c,
                    params.bf16(b.ff2_w),
                    ws.buf_3d_b,
                    ws.buf_3d_a,
                    ws.d_bgrad_bf16,
                    stream
                );
                kernels::launch_bf16_add_to_fp32(
                    ws.d_bgrad_bf16,
                    optim.grad(params, b.ff0_b),
                    static_cast<std::size_t>(F),
                    stream
                );
                d_h1_pre = ws.buf_3d_a;
            } else {
                cublas_.linear_bwd_dx_bf16(
                    bs_ch,
                    W,
                    F,
                    d_res_c,
                    params.bf16(b.ff2_w),
                    ws.buf_3d_a,
                    false,
                    stream
                );
                kernels::launch_dgelu_bgrad_bf16(
                    ws.buf_3d_a,
                    ws.buf_3d_b,
                    ws.buf_3d_b,
                    optim.grad(params, b.ff0_b),
                    bs_ch,
                    F,
                    stream
                );
                d_h1_pre = ws.buf_3d_b;
            }
            cublas_.linear_bwd_dw_bf16_f32(
                bs_ch,
                F,
                W,
                d_h1_pre,
                ws.d_aux,
                optim.grad(params, b.ff0_w),
                true,
                stream
            );
            cublas_.linear_bwd_dx_bf16(
                bs_ch,
                F,
                W,
                d_h1_pre,
                params.bf16(b.ff0_w),
                ws.d_branch,
                false,
                stream
            );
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
                optim.grad(params, b.attn_out_b)
            );

            // Attention backward (attn_out_b fused above; qkv_b fused into attn_bwd!)
            cublas_.linear_bwd_dw_bf16_f32(
                bs_ch,
                W,
                W,
                d_res_c,
                ws.attn_o[lu] + row_off,
                optim.grad(params, b.attn_out_w),
                true,
                stream
            );
            cublas_.linear_bwd_dx_bf16(
                bs_ch,
                W,
                W,
                d_res_c,
                params.bf16(b.attn_out_w),
                ws.d_branch,
                false,
                stream
            );

            kernels::launch_ln_apply_stats_bf16(
                ws.x_in_blk[lu] + row_off,
                params.bf16(b.norm_attn_w),
                params.bf16(b.norm_attn_b),
                ws.ln_attn_mean[lu] + stat_off,
                ws.ln_attn_rstd[lu] + stat_off,
                ws.d_aux,
                bs_ch,
                W,
                stream
            );
            const __nv_bfloat16* qkv_src =
                (ws.qkv_saved[lu] != nullptr) ? (ws.qkv_saved[lu] + qkv_off) : nullptr;
            if (qkv_src == nullptr) {
                cublas_.linear_bf16(
                    bs_ch,
                    3 * W,
                    W,
                    ws.d_aux,
                    params.bf16(b.qkv_w),
                    params.bf16(b.qkv_b),
                    ws.buf_3d_a,
                    GemmEpilogue::Bias,
                    nullptr,
                    stream
                );
                qkv_src = ws.buf_3d_a;
            }
            kernels::launch_attn_bwd_qkv_bf16(
                qkv_src,
                ws.d_branch,
                ws.attn_lse[lu] + lse_off,
                ws.buf_3d_b,
                b_ch,
                kTokenCount,
                cfg.heads,
                cfg.head_dim(),
                stream,
                optim.grad(params, b.qkv_b)
            );
            cublas_.linear_bwd_dw_bf16_f32(
                bs_ch,
                3 * W,
                W,
                ws.buf_3d_b,
                ws.d_aux,
                optim.grad(params, b.qkv_w),
                true,
                stream
            );
            cublas_.linear_bwd_dx_bf16(
                bs_ch,
                3 * W,
                W,
                ws.buf_3d_b,
                params.bf16(b.qkv_w),
                ws.d_branch,
                false,
                stream
            );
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
                (l > 0) ? optim.grad(params, ids.blocks[lu - 1U].ff2_b) : nullptr
            );
        }

        // Recompute x_pre_in (features of the tokens plus the role table) into
        // ws.d_aux, then run the norm_in, role, and features backward passes.
        cublas_.linear_bf16(
            bs_ch,
            W,
            kTokenWidth,
            tokens_bf16 + tok_off,
            params.bf16(ids.features_w),
            params.bf16(ids.features_b),
            ws.d_branch,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        kernels::launch_add_role_ln_fwd_bf16(
            ws.d_branch,
            params.role_table_bf16(),
            params.bf16(ids.norm_in_w),
            params.bf16(ids.norm_in_b),
            ws.d_aux,
            nullptr,
            nullptr,
            nullptr,
            b_ch,
            kTokenCount,
            W,
            stream
        );
        kernels::launch_ln_bwd_bf16(
            d_res_c,
            ws.d_aux,
            params.bf16(ids.norm_in_w),
            ws.norm_in_mean + stat_off,
            ws.norm_in_rstd + stat_off,
            ws.d_branch,
            optim.grad(params, ids.norm_in_w),
            optim.grad(params, ids.norm_in_b),
            bs_ch,
            W,
            false,
            stream,
            optim.grad(params, ids.features_b)
        );
        kernels::launch_role_table_bwd_bf16(
            ws.d_branch,
            optim.grad(params, ids.role_suit),
            optim.grad(params, ids.role_rank),
            optim.grad(params, ids.role_honor),
            optim.grad(params, ids.role_seat),
            optim.grad(params, ids.role_match),
            b_ch,
            W,
            stream
        );
        cublas_.linear_bwd_dw_bf16_f32(
            bs_ch,
            W,
            kTokenWidth,
            ws.d_branch,
            tokens_bf16 + tok_off,
            optim.grad(params, ids.features_w),
            true,
            stream
        );
    }
}

void PolicyTrainer::forward_backward_fp32(
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    const float* tokens_fp32,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::uint8_t* chosen_idx,
    const float* target,
    const float* old_logp,
    const float* old_value,
    int batch,
    int cand_rows,
    const PpoConfig& ppo_cfg,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    if (ws.fx_pre_in == nullptr) {
        throw std::runtime_error("PolicyTrainWorkspace constructed without enable_fp32=true");
    }
    if (batch > ws.max_batch() || cand_rows > ws.max_cand_rows()) {
        throw std::invalid_argument("PolicyTrainer::forward_backward_fp32 exceeds workspace");
    }
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int BS = batch * kTokenCount;
    const int W = cfg.width;
    const int F = cfg.ff;
    const bool is_edit = (cfg.scorer == ScorerKind::Edit);
    const int tile_cols = is_edit ? (3 * W) : (2 * W);

    // 1. FP32 Forward
    cublas_.linear_fp32(
        BS,
        W,
        kTokenWidth,
        tokens_fp32,
        params.fp32(ids.features_w),
        params.fp32(ids.features_b),
        ws.fd_branch,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );
    kernels::launch_add_role_ln_fwd_fp32(
        ws.fd_branch,
        params.role_table_fp32(),
        params.fp32(ids.norm_in_w),
        params.fp32(ids.norm_in_b),
        ws.fx_pre_in,
        ws.fx_in_blk[0],
        ws.norm_in_mean,
        ws.norm_in_rstd,
        batch,
        kTokenCount,
        W,
        stream
    );
    kernels::launch_ln_fwd_fp32(
        ws.fx_in_blk[0],
        params.fp32(ids.blocks[0].norm_attn_w),
        params.fp32(ids.blocks[0].norm_attn_b),
        ws.fd_aux,
        ws.ln_attn_mean[0],
        ws.ln_attn_rstd[0],
        BS,
        W,
        stream
    );

    for (int l = 0; l < cfg.depth; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& b = ids.blocks[lu];
        cublas_.linear_fp32(
            BS,
            3 * W,
            W,
            ws.fd_aux,
            params.fp32(b.qkv_w),
            params.fp32(b.qkv_b),
            ws.fbuf_3d_a,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        kernels::launch_attn_fwd_qkv_fp32(
            ws.fbuf_3d_a,
            ws.fattn_o[lu],
            ws.attn_lse[lu],
            batch,
            kTokenCount,
            cfg.heads,
            cfg.head_dim(),
            stream
        );
        cublas_.linear_fp32(
            BS,
            W,
            W,
            ws.fattn_o[lu],
            params.fp32(b.attn_out_w),
            params.fp32(b.attn_out_b),
            ws.fd_branch,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        kernels::launch_add_ln_fwd_fp32(
            ws.fx_in_blk[lu],
            ws.fd_branch,
            ws.fx_mid_blk[lu],
            params.fp32(b.norm_ff_w),
            params.fp32(b.norm_ff_b),
            ws.fd_aux,
            ws.ln_ff_mean[lu],
            ws.ln_ff_rstd[lu],
            BS,
            W,
            stream
        );
        cublas_.linear_fp32(
            BS,
            F,
            W,
            ws.fd_aux,
            params.fp32(b.ff0_w),
            params.fp32(b.ff0_b),
            ws.fbuf_3d_a,
            GemmEpilogue::GeluBias,
            nullptr,
            stream
        );
        cublas_.linear_fp32(
            BS,
            W,
            F,
            ws.fbuf_3d_a,
            params.fp32(b.ff2_w),
            params.fp32(b.ff2_b),
            ws.fd_branch,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        if (l + 1 < cfg.depth) {
            const auto& nb = ids.blocks[lu + 1U];
            kernels::launch_add_ln_fwd_fp32(
                ws.fx_mid_blk[lu],
                ws.fd_branch,
                ws.fx_in_blk[lu + 1U],
                params.fp32(nb.norm_attn_w),
                params.fp32(nb.norm_attn_b),
                ws.fd_aux,
                ws.ln_attn_mean[lu + 1U],
                ws.ln_attn_rstd[lu + 1U],
                BS,
                W,
                stream
            );
        } else {
            kernels::launch_add_ln_fwd_fp32(
                ws.fx_mid_blk[lu],
                ws.fd_branch,
                ws.fx_final,
                params.fp32(ids.norm_out_w),
                params.fp32(ids.norm_out_b),
                ws.fencoded,
                ws.norm_out_mean,
                ws.norm_out_rstd,
                BS,
                W,
                stream
            );
        }
    }

    if (!ppo_cfg.bc_mode) {
        kernels::launch_gather_pair_ln_fwd_fp32(
            ws.fencoded,
            params.fp32(ids.critic_ln_w),
            params.fp32(ids.critic_ln_b),
            ws.fcritic_ln,
            ws.critic_mean,
            ws.critic_rstd,
            batch,
            kTokenCount,
            kMatchToken,
            kSelfSeatToken,
            W,
            stream
        );
        cublas_.linear_fp32(
            batch,
            W,
            2 * W,
            ws.fcritic_ln,
            params.fp32(ids.critic1_w),
            params.fp32(ids.critic1_b),
            ws.fcritic_h1,
            GemmEpilogue::GeluAuxBias,
            ws.fcritic_h1_pre,
            stream
        );
        kernels::launch_dot1_bias_fp32(
            ws.fcritic_h1,
            params.fp32(ids.critic3_w),
            params.fp32(ids.critic3_b),
            ws.values_f32,
            batch,
            W,
            stream
        );
    }

    const std::size_t tiles_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kTileFaces) * static_cast<std::size_t>(W);
    const std::size_t seats_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kSeatTokens) * static_cast<std::size_t>(W);
    float* tiles_in = ws.fd_res;
    float* seats_in = tiles_in + tiles_elems;
    float* global_in = seats_in + seats_elems;

    const std::size_t tile_all_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kTileFaces) * static_cast<std::size_t>(tile_cols);
    float* tile_all = ws.fbuf_3d_a;
    float* seat_proj = tile_all + tile_all_elems;
    float* global_term = seat_proj + seats_elems;

    kernels::launch_extract_tiles_and_seats_fp32(ws.fencoded, tiles_in, seats_in, batch, W, stream);
    kernels::launch_gather_pair_fp32(
        ws.fencoded,
        global_in,
        batch,
        kTokenCount,
        kMatchToken,
        kSelfSeatToken,
        W,
        stream
    );

    const auto& pk = params.packed_fp32();
    cublas_.linear_fp32(
        batch * kTileFaces,
        tile_cols,
        W,
        tiles_in,
        pk.w_tile_all,
        nullptr,
        tile_all,
        GemmEpilogue::Default,
        nullptr,
        stream
    );
    cublas_.linear_fp32(
        batch * kSeatTokens,
        W,
        W,
        seats_in,
        pk.w_seat,
        nullptr,
        seat_proj,
        GemmEpilogue::Default,
        nullptr,
        stream
    );
    cublas_.linear_fp32(
        batch,
        W,
        2 * W,
        global_in,
        pk.w_global,
        params.fp32(ids.desc_p0_b),
        global_term,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );

    kernels::launch_fused_desc_edit_fwd_fp32(
        desc_i8,
        offsets,
        legal_count,
        tokens_fp32,
        pk.kind_table,
        seat_proj,
        pk.null_seat_proj,
        tile_all,
        pk.null_prim,
        global_term,
        pk.w_scal_t,
        pk.w_count,
        pk.w_red,
        is_edit ? params.fp32(ids.edit0_b) : nullptr,
        ws.fdesc_pre,
        ws.fdesc_hid,
        ws.fdelta_hid,
        is_edit,
        batch,
        W,
        stream
    );

    cublas_.linear_fp32(
        cand_rows,
        W,
        W,
        ws.fdesc_hid,
        params.fp32(ids.desc_p2_w),
        params.fp32(ids.desc_p2_b),
        ws.fpub_out,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );
    const float* rep = ws.fpub_out;
    if (is_edit) {
        cublas_.linear_fp32(
            cand_rows,
            W,
            W,
            ws.fdelta_hid,
            params.fp32(ids.edit2_w),
            nullptr,
            ws.fpriv_out,
            GemmEpilogue::Default,
            nullptr,
            stream
        );
        kernels::launch_cat2_ln_fwd_fp32(
            ws.fpriv_out,
            ws.fpub_out,
            params.fp32(ids.fuse_ln_w),
            params.fp32(ids.fuse_ln_b),
            ws.ffuse_ln,
            ws.fuse_mean,
            ws.fuse_rstd,
            cand_rows,
            W,
            stream
        );
        cublas_.linear_fp32(
            cand_rows,
            W,
            2 * W,
            ws.ffuse_ln,
            params.fp32(ids.fuse1_w),
            params.fp32(ids.fuse1_b),
            ws.ffuse_h1,
            GemmEpilogue::GeluAuxBias,
            ws.ffuse_h1_pre,
            stream
        );
        cublas_.linear_fp32(
            cand_rows,
            W,
            W,
            ws.ffuse_h1,
            params.fp32(ids.fuse3_w),
            params.fp32(ids.fuse3_b),
            ws.ffuse_out,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        rep = ws.ffuse_out;
    }

    kernels::launch_ln_fwd_fp32(
        rep,
        params.fp32(ids.score_ln_w),
        params.fp32(ids.score_ln_b),
        ws.fscore_ln,
        ws.score_mean,
        ws.score_rstd,
        cand_rows,
        W,
        stream
    );
    cublas_.linear_fp32(
        cand_rows,
        W,
        W,
        ws.fscore_ln,
        params.fp32(ids.score1_w),
        params.fp32(ids.score1_b),
        ws.fscore_h1,
        GemmEpilogue::GeluAuxBias,
        ws.fscore_h1_pre,
        stream
    );
    kernels::launch_dot1_bias_fp32(
        ws.fscore_h1,
        params.fp32(ids.score3_w),
        params.fp32(ids.score3_b),
        ws.logits_f32,
        cand_rows,
        W,
        stream
    );

    // 2. Loss and the FP32 backward pass.
    optim.zero_grads_async(stream);
    cuda_check(
        cudaMemsetAsync(ws.shared_grads_raw, 0, ws.shared_grads_bytes, stream),
        "zero shared_grads fp32"
    );

    kernels::launch_ppo_or_bc_loss_bwd(
        ws.logits_f32,
        ppo_cfg.bc_mode ? nullptr : ws.values_f32,
        offsets,
        legal_count,
        chosen_idx,
        target,
        old_logp,
        old_value,
        ws.d_logits_f32,
        ws.d_values_f32,
        ws.d_metrics6,
        ws.d_actor_rows,
        batch,
        cand_rows,
        ppo_cfg.bc_mode,
        ppo_cfg.clip,
        ppo_cfg.value_coef,
        ppo_cfg.entropy_coef,
        stream
    );

    if (!ppo_cfg.bc_mode) {
        kernels::launch_dot1_bias_bwd_fp32(
            ws.d_values_f32,
            ws.fcritic_h1,
            params.fp32(ids.critic3_w),
            ws.fd_aux,
            optim.grad(params, ids.critic3_w),
            optim.grad(params, ids.critic3_b),
            batch,
            W,
            stream
        );
        kernels::launch_dgelu_bgrad_fp32(
            ws.fd_aux,
            ws.fcritic_h1_pre,
            ws.fd_branch,
            optim.grad(params, ids.critic1_b),
            batch,
            W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            batch,
            W,
            2 * W,
            ws.fd_branch,
            ws.fcritic_ln,
            optim.grad(params, ids.critic1_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            batch,
            W,
            2 * W,
            ws.fd_branch,
            params.fp32(ids.critic1_w),
            ws.fd_aux,
            false,
            stream
        );
        kernels::launch_gather_pair_ln_bwd_fp32(
            ws.fd_aux,
            ws.fencoded,
            params.fp32(ids.critic_ln_w),
            ws.critic_mean,
            ws.critic_rstd,
            ws.fd_encoded,
            optim.grad(params, ids.critic_ln_w),
            optim.grad(params, ids.critic_ln_b),
            batch,
            kTokenCount,
            kMatchToken,
            kSelfSeatToken,
            W,
            false,
            stream
        );
    } else {
        cuda_check(
            cudaMemsetAsync(
                ws.fd_encoded,
                0,
                static_cast<std::size_t>(BS) * static_cast<std::size_t>(W) * sizeof(float),
                stream
            ),
            "zero fd_encoded bc"
        );
    }

    kernels::launch_dot1_bias_bwd_fp32(
        ws.d_logits_f32,
        ws.fscore_h1,
        params.fp32(ids.score3_w),
        ws.fd_aux,
        optim.grad(params, ids.score3_w),
        optim.grad(params, ids.score3_b),
        cand_rows,
        W,
        stream
    );
    kernels::launch_dgelu_bgrad_fp32(
        ws.fd_aux,
        ws.fscore_h1_pre,
        ws.fd_branch,
        optim.grad(params, ids.score1_b),
        cand_rows,
        W,
        stream
    );
    cublas_.linear_bwd_dw_fp32(
        cand_rows,
        W,
        W,
        ws.fd_branch,
        ws.fscore_ln,
        optim.grad(params, ids.score1_w),
        true,
        stream
    );
    cublas_.linear_bwd_dx_fp32(
        cand_rows,
        W,
        W,
        ws.fd_branch,
        params.fp32(ids.score1_w),
        ws.fd_aux,
        false,
        stream
    );
    kernels::launch_ln_bwd_fp32(
        ws.fd_aux,
        rep,
        params.fp32(ids.score_ln_w),
        ws.score_mean,
        ws.score_rstd,
        ws.fd_branch,
        optim.grad(params, ids.score_ln_w),
        optim.grad(params, ids.score_ln_b),
        cand_rows,
        W,
        false,
        stream
    );

    const std::size_t cand_w = static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W);
    float* d_desc_hid = ws.fd_aux;
    float* d_delta_hid = ws.fd_aux + cand_w;
    if (is_edit) {
        kernels::launch_bias_grad_fp32(
            ws.fd_branch,
            optim.grad(params, ids.fuse3_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            cand_rows,
            W,
            W,
            ws.fd_branch,
            ws.ffuse_h1,
            optim.grad(params, ids.fuse3_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            cand_rows,
            W,
            W,
            ws.fd_branch,
            params.fp32(ids.fuse3_w),
            ws.fd_aux,
            false,
            stream
        );
        kernels::launch_dgelu_bgrad_fp32(
            ws.fd_aux,
            ws.ffuse_h1_pre,
            ws.fd_branch,
            optim.grad(params, ids.fuse1_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            cand_rows,
            W,
            2 * W,
            ws.fd_branch,
            ws.ffuse_ln,
            optim.grad(params, ids.fuse1_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            cand_rows,
            W,
            2 * W,
            ws.fd_branch,
            params.fp32(ids.fuse1_w),
            ws.fd_aux,
            false,
            stream
        );
        float* d_priv = ws.fd_branch;
        float* d_pub = ws.fd_branch + cand_w;
        kernels::launch_cat2_ln_bwd_fp32(
            ws.fd_aux,
            ws.fpriv_out,
            ws.fpub_out,
            params.fp32(ids.fuse_ln_w),
            ws.fuse_mean,
            ws.fuse_rstd,
            d_priv,
            d_pub,
            optim.grad(params, ids.fuse_ln_w),
            optim.grad(params, ids.fuse_ln_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            cand_rows,
            W,
            W,
            d_priv,
            ws.fdelta_hid,
            optim.grad(params, ids.edit2_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            cand_rows,
            W,
            W,
            d_priv,
            params.fp32(ids.edit2_w),
            d_delta_hid,
            false,
            stream
        );
        kernels::launch_bias_grad_fp32(
            d_pub,
            optim.grad(params, ids.desc_p2_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            cand_rows,
            W,
            W,
            d_pub,
            ws.fdesc_hid,
            optim.grad(params, ids.desc_p2_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            cand_rows,
            W,
            W,
            d_pub,
            params.fp32(ids.desc_p2_w),
            d_desc_hid,
            false,
            stream
        );
    } else {
        float* d_pub = ws.fd_branch;
        kernels::launch_bias_grad_fp32(
            d_pub,
            optim.grad(params, ids.desc_p2_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            cand_rows,
            W,
            W,
            d_pub,
            ws.fdesc_hid,
            optim.grad(params, ids.desc_p2_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            cand_rows,
            W,
            W,
            d_pub,
            params.fp32(ids.desc_p2_w),
            d_desc_hid,
            false,
            stream
        );
    }

    float* d_tile_all = ws.fbuf_3d_b;
    float* d_seat_proj = d_tile_all + tile_all_elems;
    float* d_global_term = d_seat_proj + seats_elems;
    kernels::launch_fused_desc_edit_bwd_fp32(
        desc_i8,
        offsets,
        legal_count,
        tokens_fp32,
        tile_all,
        pk.w_count,
        pk.w_red,
        is_edit ? params.fp32(ids.edit0_b) : nullptr,
        ws.fdesc_pre,
        d_desc_hid,
        d_delta_hid,
        d_tile_all,
        d_seat_proj,
        d_global_term,
        ws.shared_grads,
        is_edit,
        batch,
        W,
        stream
    );

    float* d_tiles = ws.fd_branch;
    float* d_seats = d_tiles + tiles_elems;
    float* d_global_in = d_seats + seats_elems;

    cublas_.linear_bwd_dw_fp32(
        batch * kTileFaces,
        tile_cols,
        W,
        d_tile_all,
        tiles_in,
        ws.shared_grads.d_w_tile_all,
        false,
        stream
    );
    cublas_.linear_bwd_dx_fp32(
        batch * kTileFaces,
        tile_cols,
        W,
        d_tile_all,
        pk.w_tile_all,
        d_tiles,
        false,
        stream
    );
    cublas_.linear_bwd_dw_fp32(
        batch * kSeatTokens,
        W,
        W,
        d_seat_proj,
        seats_in,
        ws.shared_grads.d_w_seat,
        false,
        stream
    );
    cublas_.linear_bwd_dx_fp32(
        batch * kSeatTokens,
        W,
        W,
        d_seat_proj,
        pk.w_seat,
        d_seats,
        false,
        stream
    );
    kernels::launch_bias_grad_fp32(
        d_global_term,
        optim.grad(params, ids.desc_p0_b),
        batch,
        W,
        stream
    );
    cublas_.linear_bwd_dw_fp32(
        batch,
        W,
        2 * W,
        d_global_term,
        global_in,
        ws.shared_grads.d_w_global,
        false,
        stream
    );
    cublas_.linear_bwd_dx_fp32(
        batch,
        W,
        2 * W,
        d_global_term,
        pk.w_global,
        d_global_in,
        false,
        stream
    );

    kernels::launch_unpack_scorer_grads_f32(
        ws.shared_grads,
        params.fp32(ids.desc_p0_w),
        params.fp32(ids.desc_kind),
        params.fp32(ids.desc_null_seat),
        params.fp32(ids.desc_null_tile),
        optim.grad(params, ids.desc_p0_w),
        optim.grad(params, ids.desc_kind),
        optim.grad(params, ids.desc_null_seat),
        optim.grad(params, ids.desc_null_tile),
        is_edit ? optim.grad(params, ids.edit0_w) : nullptr,
        is_edit ? optim.grad(params, ids.edit0_b) : nullptr,
        is_edit,
        W,
        stream
    );

    kernels::launch_scatter_scorer_d_encoded_fp32(
        d_tiles,
        d_seats,
        d_global_in,
        ws.fd_encoded,
        batch,
        W,
        stream
    );

    // 3. Encoder FP32 Backward
    kernels::launch_ln_bwd_fp32(
        ws.fd_encoded,
        ws.fx_final,
        params.fp32(ids.norm_out_w),
        ws.norm_out_mean,
        ws.norm_out_rstd,
        ws.fd_res,
        optim.grad(params, ids.norm_out_w),
        optim.grad(params, ids.norm_out_b),
        BS,
        W,
        false,
        stream
    );

    for (int l = cfg.depth - 1; l >= 0; --l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& b = ids.blocks[lu];

        kernels::launch_ln_fwd_fp32(
            ws.fx_mid_blk[lu],
            params.fp32(b.norm_ff_w),
            params.fp32(b.norm_ff_b),
            ws.fd_aux,
            nullptr,
            nullptr,
            BS,
            W,
            stream
        );
        cublas_.linear_fp32(
            BS,
            F,
            W,
            ws.fd_aux,
            params.fp32(b.ff0_w),
            params.fp32(b.ff0_b),
            ws.fbuf_3d_a,
            GemmEpilogue::GeluAuxBias,
            ws.fbuf_3d_b,
            stream
        );

        kernels::launch_bias_grad_fp32(ws.fd_res, optim.grad(params, b.ff2_b), BS, W, stream);
        cublas_.linear_bwd_dw_fp32(
            BS,
            W,
            F,
            ws.fd_res,
            ws.fbuf_3d_a,
            optim.grad(params, b.ff2_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            BS,
            W,
            F,
            ws.fd_res,
            params.fp32(b.ff2_w),
            ws.fbuf_3d_a,
            false,
            stream
        );
        kernels::launch_dgelu_bgrad_fp32(
            ws.fbuf_3d_a,
            ws.fbuf_3d_b,
            ws.fbuf_3d_b,
            optim.grad(params, b.ff0_b),
            BS,
            F,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            BS,
            F,
            W,
            ws.fbuf_3d_b,
            ws.fd_aux,
            optim.grad(params, b.ff0_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            BS,
            F,
            W,
            ws.fbuf_3d_b,
            params.fp32(b.ff0_w),
            ws.fd_branch,
            false,
            stream
        );
        kernels::launch_ln_bwd_fp32(
            ws.fd_branch,
            ws.fx_mid_blk[lu],
            params.fp32(b.norm_ff_w),
            ws.ln_ff_mean[lu],
            ws.ln_ff_rstd[lu],
            ws.fd_res,
            optim.grad(params, b.norm_ff_w),
            optim.grad(params, b.norm_ff_b),
            BS,
            W,
            true,
            stream
        );

        kernels::launch_bias_grad_fp32(ws.fd_res, optim.grad(params, b.attn_out_b), BS, W, stream);
        cublas_.linear_bwd_dw_fp32(
            BS,
            W,
            W,
            ws.fd_res,
            ws.fattn_o[lu],
            optim.grad(params, b.attn_out_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            BS,
            W,
            W,
            ws.fd_res,
            params.fp32(b.attn_out_w),
            ws.fd_branch,
            false,
            stream
        );

        kernels::launch_ln_fwd_fp32(
            ws.fx_in_blk[lu],
            params.fp32(b.norm_attn_w),
            params.fp32(b.norm_attn_b),
            ws.fd_aux,
            nullptr,
            nullptr,
            BS,
            W,
            stream
        );
        cublas_.linear_fp32(
            BS,
            3 * W,
            W,
            ws.fd_aux,
            params.fp32(b.qkv_w),
            params.fp32(b.qkv_b),
            ws.fbuf_3d_a,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        kernels::launch_attn_bwd_qkv_fp32(
            ws.fbuf_3d_a,
            ws.fd_branch,
            ws.attn_lse[lu],
            ws.fbuf_3d_b,
            batch,
            kTokenCount,
            cfg.heads,
            cfg.head_dim(),
            stream
        );
        kernels::launch_bias_grad_fp32(
            ws.fbuf_3d_b,
            optim.grad(params, b.qkv_b),
            BS,
            3 * W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            BS,
            3 * W,
            W,
            ws.fbuf_3d_b,
            ws.fd_aux,
            optim.grad(params, b.qkv_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            BS,
            3 * W,
            W,
            ws.fbuf_3d_b,
            params.fp32(b.qkv_w),
            ws.fd_branch,
            false,
            stream
        );
        kernels::launch_ln_bwd_fp32(
            ws.fd_branch,
            ws.fx_in_blk[lu],
            params.fp32(b.norm_attn_w),
            ws.ln_attn_mean[lu],
            ws.ln_attn_rstd[lu],
            ws.fd_res,
            optim.grad(params, b.norm_attn_w),
            optim.grad(params, b.norm_attn_b),
            BS,
            W,
            true,
            stream
        );
    }

    kernels::launch_ln_bwd_fp32(
        ws.fd_res,
        ws.fx_pre_in,
        params.fp32(ids.norm_in_w),
        ws.norm_in_mean,
        ws.norm_in_rstd,
        ws.fd_branch,
        optim.grad(params, ids.norm_in_w),
        optim.grad(params, ids.norm_in_b),
        BS,
        W,
        false,
        stream
    );
    kernels::launch_role_table_bwd_fp32(
        ws.fd_branch,
        optim.grad(params, ids.role_suit),
        optim.grad(params, ids.role_rank),
        optim.grad(params, ids.role_honor),
        optim.grad(params, ids.role_seat),
        optim.grad(params, ids.role_match),
        batch,
        W,
        stream
    );
    kernels::launch_bias_grad_fp32(ws.fd_branch, optim.grad(params, ids.features_b), BS, W, stream);
    cublas_.linear_bwd_dw_fp32(
        BS,
        W,
        kTokenWidth,
        ws.fd_branch,
        tokens_fp32,
        optim.grad(params, ids.features_w),
        true,
        stream
    );
}

void PolicyTrainer::step_optimizer_bf16(
    PolicyParams& params,
    PolicyOptimState& optim,
    const OptimizerConfig& opt_cfg,
    cudaStream_t stream
) {
    kernels::launch_gradnorm_and_adamw_vec4(
        params.fp32_base(),
        optim.m_base(),
        optim.v_base(),
        optim.grad_base(),
        params.bf16_base(),
        optim.padded_numel(),
        opt_cfg.lr,
        opt_cfg.beta1,
        opt_cfg.beta2,
        opt_cfg.eps,
        opt_cfg.weight_decay,
        opt_cfg.max_grad_norm,
        optim.d_sum_sq(),
        optim.d_step_nonfinite(),
        optim.d_epoch_nonfinite(),
        optim.d_step_t(),
        stream
    );
    // Refresh the packed role table and scorer views directly from the updated
    // BF16 base weights.
    const auto& ids = params.ids();
    const auto& cfg = params.config();
    const bool is_edit = (cfg.scorer == ScorerKind::Edit);
    kernels::launch_build_role_table_bf16(
        params.bf16(ids.role_suit),
        params.bf16(ids.role_rank),
        params.bf16(ids.role_honor),
        params.bf16(ids.role_seat),
        params.bf16(ids.role_match),
        const_cast<__nv_bfloat16*>(params.role_table_bf16()),
        cfg.width,
        stream
    );
    kernels::launch_pack_scorer_weights_bf16(
        params.bf16(ids.desc_p0_w),
        params.bf16(ids.desc_kind),
        params.bf16(ids.desc_null_seat),
        params.bf16(ids.desc_null_tile),
        is_edit ? params.bf16(ids.edit0_w) : nullptr,
        is_edit,
        cfg.width,
        params.packed_bf16(),
        stream
    );
}

void PolicyTrainer::step_optimizer_fp32(
    PolicyParams& params,
    PolicyOptimState& optim,
    const OptimizerConfig& opt_cfg,
    cudaStream_t stream
) {
    kernels::launch_gradnorm_and_adamw_vec4(
        params.fp32_base(),
        optim.m_base(),
        optim.v_base(),
        optim.grad_base(),
        params.bf16_base(),
        optim.padded_numel(),
        opt_cfg.lr,
        opt_cfg.beta1,
        opt_cfg.beta2,
        opt_cfg.eps,
        opt_cfg.weight_decay,
        opt_cfg.max_grad_norm,
        optim.d_sum_sq(),
        optim.d_step_nonfinite(),
        optim.d_epoch_nonfinite(),
        optim.d_step_t(),
        stream
    );
    params.sync_fp32_derived(stream);
}

TrainStepMetrics PolicyTrainer::download_metrics(
    const PolicyTrainWorkspace& ws,
    cudaStream_t stream
) {
    float h[6]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    cuda_check(
        cudaMemcpyAsync(h, ws.d_metrics6, sizeof(h), cudaMemcpyDeviceToHost, stream),
        "download_metrics memcpy"
    );
    cuda_check(cudaStreamSynchronize(stream), "download_metrics sync");
    return TrainStepMetrics{h[0], h[1], h[2], h[3], h[4], h[5]};
}

// Minibatch trainer built on CUDA Graphs.

GraphedMinibatchTrainer::GraphedMinibatchTrainer(
    const ModelConfig& cfg,
    int batch_size,
    int cand_cap
)
    : cfg_(cfg),
      batch_size_(batch_size),
      cand_cap_(cand_cap),
      ws_(cfg, batch_size, cand_cap, false) {
    // Three 256-aligned candidate buckets for the Tensor Core GEMMs:
    // - Tier 0 holds 8,448 rows, which is 33 blocks of 256, and catches about 98% of
    //   trained-policy minibatches, whose mean is around 8,038.
    // - Tier 1 holds 9,216 rows, which is 36 blocks of 256, and catches more than
    //   99.9% of untrained-policy minibatches, whose mean is around 8,725.
    // - Tier 2 holds 12,288 rows, which is 48 blocks of 256, and handles outliers
    //   beyond 22 standard deviations with no drops.
    const auto align256 = [](int v) {
        return ((v + 255) / 256) * 256;
    };
    const int t0 = std::min(cand_cap_, align256(std::max(batch_size_ * 8 + batch_size_ / 4, 1024)));
    const int t1 = std::min(cand_cap_, align256(std::max(batch_size_ * 9, t0)));
    tier_caps_ = {t0, t1, cand_cap_};

    const auto B = static_cast<std::size_t>(batch_size_);
    const auto N = static_cast<std::size_t>(cand_cap_);
    const std::size_t tok_elems =
        static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);

    ArenaPlanner p;
    const std::size_t o_cur = p.reserve<std::uint32_t>(1U);
    const std::size_t o_tok = p.reserve<std::uint16_t>(B * tok_elems);
    const std::size_t o_desc = p.reserve<std::int8_t>(N * static_cast<std::size_t>(kActionWidth));
    const std::size_t o_off = p.reserve<std::uint32_t>(B);
    const std::size_t o_lc = p.reserve<std::uint8_t>(B);
    const std::size_t o_ch = p.reserve<std::uint8_t>(B);
    const std::size_t o_tgt = p.reserve<float>(B);
    const std::size_t o_olp = p.reserve<float>(B);
    const std::size_t o_oval = p.reserve<float>(B);
    const std::size_t o_cnt = p.reserve<std::uint32_t>(1U);
    const std::size_t o_em = p.reserve<float>(6U);
    const std::size_t o_ea = p.reserve<std::uint64_t>(1U);

    mb_arena_.allocate(p.total_bytes(256U));
    mb_arena_.zero_async(nullptr);

    d_mb_cursor_ = mb_arena_.at<std::uint32_t>(o_cur);
    mb_dst_.tokens = mb_arena_.at<std::uint16_t>(o_tok);
    mb_dst_.desc_i8 = mb_arena_.at<std::int8_t>(o_desc);
    mb_dst_.offsets = mb_arena_.at<std::uint32_t>(o_off);
    mb_dst_.legal_count = mb_arena_.at<std::uint8_t>(o_lc);
    mb_dst_.chosen_idx = mb_arena_.at<std::uint8_t>(o_ch);
    mb_dst_.target = mb_arena_.at<float>(o_tgt);
    mb_dst_.old_logp = mb_arena_.at<float>(o_olp);
    mb_dst_.old_value = mb_arena_.at<float>(o_oval);
    mb_dst_.d_total_cands = mb_arena_.at<std::uint32_t>(o_cnt);
    d_epoch_metrics6_ = mb_arena_.at<float>(o_em);
    d_epoch_actor_rows_ = mb_arena_.at<std::uint64_t>(o_ea);
    ensure_perm_capacity(2U * 1024U * 1024U);
    cuda_check(
        cudaStreamCreateWithFlags(&own_stream_, cudaStreamNonBlocking),
        "GraphedMinibatchTrainer stream create"
    );
}

GraphedMinibatchTrainer::~GraphedMinibatchTrainer() {
    destroy_graphs();
    if (d_perm_ != nullptr) {
        (void)cudaFree(d_perm_);
        d_perm_ = nullptr;
        d_perm_cap_ = 0U;
    }
    if (own_stream_ != nullptr) {
        (void)cudaStreamDestroy(own_stream_);
        own_stream_ = nullptr;
    }
}

void GraphedMinibatchTrainer::destroy_graphs() noexcept {
    for (int t = 0; t < kTiers; ++t) {
        if (graphs_[static_cast<std::size_t>(t)] != nullptr) {
            (void)cudaGraphExecDestroy(graphs_[static_cast<std::size_t>(t)]);
            graphs_[static_cast<std::size_t>(t)] = nullptr;
        }
    }
    cap_params_ = nullptr;
    cap_archive_ = nullptr;
    cap_perm_ = nullptr;
}

void GraphedMinibatchTrainer::ensure_perm_capacity(std::size_t count) {
    if (count <= d_perm_cap_) {
        return;
    }
    if (d_perm_ != nullptr) {
        (void)cudaFree(d_perm_);
        d_perm_ = nullptr;
        d_perm_cap_ = 0U;
    }
    cuda_check(cudaMalloc(&d_perm_, count * sizeof(std::uint32_t)), "epoch perm cudaMalloc");
    d_perm_cap_ = count;
}

GraphedMinibatchTrainer::EpochStats GraphedMinibatchTrainer::run_epoch_bf16(
    PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainer& trainer,
    const kernels::ArchiveGatherSrc& archive,
    const std::uint32_t* h_perm,
    int total_decisions,
    const PpoConfig& ppo_cfg,
    const OptimizerConfig& opt_cfg,
    cudaStream_t stream,
    const std::uint8_t* h_legal_count,
    bool include_tail
) {
    if (total_decisions <= 0) {
        return EpochStats{};
    }
    const int num_full_mb = total_decisions / batch_size_;
    const int tail_n = include_tail ? (total_decisions - num_full_mb * batch_size_) : 0;
    if (num_full_mb <= 0 && tail_n <= 0) {
        return EpochStats{};
    }
    if (stream == nullptr) {
        stream = own_stream_;
    }

    const int upload_n = num_full_mb * batch_size_ + tail_n;
    ensure_perm_capacity(static_cast<std::size_t>(upload_n));

    const bool use_tiers = (h_legal_count != nullptr && tier_caps_[0] < cand_cap_);
    if (num_full_mb > 0) {
        trainer.prepare_bf16(cfg_, batch_size_, tier_caps_[2], stream);
        if (use_tiers) {
            trainer.prepare_bf16(cfg_, batch_size_, tier_caps_[0], stream);
            if (tier_caps_[1] != tier_caps_[0] && tier_caps_[1] != tier_caps_[2]) {
                trainer.prepare_bf16(cfg_, batch_size_, tier_caps_[1], stream);
            }
        }
    }

    auto capture_tier = [&](int tier_cands) -> cudaGraphExec_t {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cuda_check(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            "train_graph begin capture"
        );
        kernels::launch_gather_minibatch_bf16(
            archive,
            d_perm_,
            mb_dst_,
            batch_size_,
            tier_cands,
            stream,
            d_mb_cursor_
        );
        trainer.forward_backward_bf16(
            params,
            optim,
            ws_,
            reinterpret_cast<const __nv_bfloat16*>(mb_dst_.tokens),
            mb_dst_.desc_i8,
            mb_dst_.offsets,
            mb_dst_.legal_count,
            mb_dst_.chosen_idx,
            mb_dst_.target,
            mb_dst_.old_logp,
            mb_dst_.old_value,
            batch_size_,
            tier_cands,
            ppo_cfg,
            stream
        );
        kernels::launch_accum_epoch_metrics(
            ws_.d_metrics6,
            ws_.d_actor_rows,
            d_epoch_metrics6_,
            d_epoch_actor_rows_,
            stream,
            d_mb_cursor_
        );
        trainer.step_optimizer_bf16(params, optim, opt_cfg, stream);
        cuda_check(cudaStreamEndCapture(stream, &graph), "train_graph end capture");
        cuda_check(cudaGraphInstantiate(&exec, graph, 0), "train_graph instantiate");
        (void)cudaGraphDestroy(graph);
        return exec;
    };

    if (num_full_mb > 0 &&
        (graphs_[2] == nullptr || (use_tiers && graphs_[0] == nullptr) ||
         cap_params_ != params.bf16_base() || cap_archive_ != archive.tokens ||
         cap_perm_ != d_perm_ || cap_lr_ != opt_cfg.lr || cap_bc_ != ppo_cfg.bc_mode)) {
        destroy_graphs();
        graphs_[2] = capture_tier(tier_caps_[2]);
        if (use_tiers) {
            graphs_[0] = capture_tier(tier_caps_[0]);
            if (tier_caps_[1] != tier_caps_[0] && tier_caps_[1] != tier_caps_[2]) {
                graphs_[1] = capture_tier(tier_caps_[1]);
            }
        }
        cap_params_ = params.bf16_base();
        cap_archive_ = archive.tokens;
        cap_perm_ = d_perm_;
        cap_lr_ = opt_cfg.lr;
        cap_bc_ = ppo_cfg.bc_mode;
    }

    // Start the permutation upload and the counter resets asynchronously, then
    // build the CPU tier schedule while the host-to-device copy is still running.
    const std::size_t perm_bytes = static_cast<std::size_t>(upload_n) * sizeof(std::uint32_t);
    cuda_check(
        cudaMemcpyAsync(d_perm_, h_perm, perm_bytes, cudaMemcpyHostToDevice, stream),
        "epoch perm H2D"
    );
    cuda_check(cudaMemsetAsync(d_mb_cursor_, 0, sizeof(std::uint32_t), stream), "zero mb cursor");
    optim.reset_epoch_nonfinite_async(stream);
    cuda_check(
        cudaMemsetAsync(d_epoch_metrics6_, 0, 6U * sizeof(float), stream),
        "zero epoch metrics6"
    );
    cuda_check(
        cudaMemsetAsync(d_epoch_actor_rows_, 0, sizeof(std::uint64_t), stream),
        "zero epoch actor_rows"
    );

    std::vector<std::uint8_t> mb_tier(static_cast<std::size_t>(num_full_mb), 2U);
    if (use_tiers) {
        for (int mb = 0; mb < num_full_mb; ++mb) {
            int sum_c = 0;
            const std::size_t base =
                static_cast<std::size_t>(mb) * static_cast<std::size_t>(batch_size_);
            for (int i = 0; i < batch_size_; ++i) {
                sum_c +=
                    static_cast<int>(h_legal_count[h_perm[base + static_cast<std::size_t>(i)]]);
            }
            if (sum_c <= tier_caps_[0]) {
                mb_tier[static_cast<std::size_t>(mb)] = 0U;
            } else if (sum_c <= tier_caps_[1]) {
                mb_tier[static_cast<std::size_t>(mb)] = (graphs_[1] != nullptr) ? 1U : 2U;
            } else {
                mb_tier[static_cast<std::size_t>(mb)] = 2U;
            }
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int mb = 0; mb < num_full_mb; ++mb) {
        cudaGraphExec_t exec = graphs_[mb_tier[static_cast<std::size_t>(mb)]];
        cuda_check(cudaGraphLaunch(exec, stream), "launch train_graph");
    }

    int total_mb = num_full_mb;
    if (tail_n > 0) {
        int tail_cands = cand_cap_;
        if (h_legal_count != nullptr) {
            int sum_c = 0;
            const std::size_t base =
                static_cast<std::size_t>(num_full_mb) * static_cast<std::size_t>(batch_size_);
            for (int i = 0; i < tail_n; ++i) {
                sum_c +=
                    static_cast<int>(h_legal_count[h_perm[base + static_cast<std::size_t>(i)]]);
            }
            tail_cands = std::min(cand_cap_, std::max(sum_c, 1));
        }
        const std::uint32_t* d_tail_idx =
            d_perm_ + static_cast<std::size_t>(num_full_mb) * static_cast<std::size_t>(batch_size_);

        struct FastProbeGuard {
            CublasLtContext& ctx;

            explicit FastProbeGuard(CublasLtContext& c) noexcept : ctx(c) {
                ctx.set_fast_probe(true);
            }

            ~FastProbeGuard() {
                ctx.set_fast_probe(false);
            }
        } fast_guard(trainer.cublas());

        kernels::launch_gather_minibatch_bf16(
            archive,
            d_tail_idx,
            mb_dst_,
            tail_n,
            tail_cands,
            stream
        );
        trainer.forward_backward_bf16(
            params,
            optim,
            ws_,
            reinterpret_cast<const __nv_bfloat16*>(mb_dst_.tokens),
            mb_dst_.desc_i8,
            mb_dst_.offsets,
            mb_dst_.legal_count,
            mb_dst_.chosen_idx,
            mb_dst_.target,
            mb_dst_.old_logp,
            mb_dst_.old_value,
            tail_n,
            tail_cands,
            ppo_cfg,
            stream
        );
        kernels::launch_accum_epoch_metrics(
            ws_.d_metrics6,
            ws_.d_actor_rows,
            d_epoch_metrics6_,
            d_epoch_actor_rows_,
            stream
        );
        trainer.step_optimizer_bf16(params, optim, opt_cfg, stream);
        ++total_mb;
    }

    float h_m[6]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    std::uint64_t h_actor_rows = 0U;
    cuda_check(
        cudaMemcpyAsync(h_m, d_epoch_metrics6_, sizeof(h_m), cudaMemcpyDeviceToHost, stream),
        "download epoch metrics6"
    );
    cuda_check(
        cudaMemcpyAsync(
            &h_actor_rows,
            d_epoch_actor_rows_,
            sizeof(h_actor_rows),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "download epoch actor_rows"
    );
    cuda_check(cudaStreamSynchronize(stream), "epoch sync");
    const auto t1 = std::chrono::steady_clock::now();

    EpochStats st{};
    st.minibatches = total_mb;
    st.decisions_processed = static_cast<std::uint64_t>(upload_n);
    st.trainable_decisions = h_actor_rows;
    st.nonfinite_skips = optim.download_epoch_nonfinite(stream);
    if (h_actor_rows > 0U) {
        const double inv_a = 1.0 / static_cast<double>(h_actor_rows);
        st.policy_loss = static_cast<double>(h_m[1]) * inv_a;
        st.entropy = static_cast<double>(h_m[2]) * inv_a;
        st.approx_kl = static_cast<double>(h_m[4]) * inv_a;
        st.clip_fraction = static_cast<double>(h_m[5]) * inv_a;
    }
    if (st.decisions_processed > 0U) {
        st.value_loss = static_cast<double>(h_m[3]) / static_cast<double>(st.decisions_processed);
    }
    st.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    st.dec_per_sec = static_cast<double>(st.decisions_processed) / (st.elapsed_ms * 1e-3);
    return st;
}

}  // namespace hydra3
