#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "detail/trainer_internal.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/mxfp8_dw_g4.cuh"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"
#include "hydra3/trainer.hpp"

namespace hydra3 {

// Training workspace for one policy update.

PolicyTrainWorkspace::PolicyTrainWorkspace(
    const ModelConfig& cfg,
    int max_batch,
    int max_cand_rows,
    bool enable_fp32,
    bool enable_fp8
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

    // 1. Plan the BF16 activation arena. All encoder activations (pre-norm input,
    //    layer-normed inputs, QKV projections, attention outputs, and FFN
    //    pre/post-GELU tensors) are retained across the backward pass so no
    //    recompute GEMMs or LayerNorm stats passes run during backpropagation.
    fp8_only_acts = enable_fp8 && !enable_fp32 && ((cfg.width % 16) == 0) &&
        ((max_batch % 16) == 0) && ((cfg.ff % 16) == 0);
    const bool ws_qkv_fp8 = fp8_only_acts && detail::should_use_qkv_fp8(cfg, true);
    const bool need_attn_o_bf16 = !fp8_only_acts || (cfg.gated_attn && !ws_qkv_fp8);
    {
        ArenaPlanner p;
        const std::size_t o_xpre = p.reserve<__nv_bfloat16>(bs_elems);
        std::vector<std::size_t> o_xin(L), o_xmid(L), o_lna(L), o_lnf(L), o_ao(L);
        std::vector<std::size_t> o_qkv(L), o_ffp(L), o_ffa(L);
        for (std::size_t l = 0; l < L; ++l) {
            o_xin[l] = p.reserve<__nv_bfloat16>(bs_elems);
            o_xmid[l] = p.reserve<__nv_bfloat16>(bs_elems);
            o_lna[l] = fp8_only_acts ? p.reserve<std::uint8_t>(bs_elems)
                                     : p.reserve<__nv_bfloat16>(bs_elems);
            o_lnf[l] = fp8_only_acts ? p.reserve<std::uint8_t>(bs_elems)
                                     : p.reserve<__nv_bfloat16>(bs_elems);
            o_ao[l] = need_attn_o_bf16 ? p.reserve<__nv_bfloat16>(bs_elems)
                                       : p.reserve<std::uint8_t>(bs_elems);
            o_qkv[l] = ws_qkv_fp8 ? p.reserve<std::uint8_t>(B * S * 3U * W)
                                  : p.reserve<__nv_bfloat16>(B * S * 3U * W);
            o_ffp[l] = (fp8_only_acts && l > 0U) ? p.reserve<std::int8_t>(B * S * F)
                                                 : p.reserve<__nv_bfloat16>(B * S * F);
            o_ffa[l] = fp8_only_acts ? p.reserve<std::uint8_t>(B * S * F)
                                     : p.reserve<__nv_bfloat16>(B * S * F);
        }

        // The stage_pool buffers share memory over time:
        // - Scorer forward and backward: x_final, encoded or d_encoded,
        //   desc_pre/hid/delta, critic, tile_all, and finally the larger of the
        //   pub_out..score_h1 range and d_tile_all_buf.
        // - Encoder backward: buf_3d_a, once the norm_out backward has finished
        //   reading x_final and d_encoded.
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
        const std::size_t enc_pool_bytes = ep.total_bytes(64U);

        const std::size_t stage_pool_bytes = std::max(scorer_pool_bytes, enc_pool_bytes);
        const std::size_t o_stage = p.reserve<std::byte>(stage_pool_bytes, 64U);

        // Pack hot recurring backward buffers contiguously for hardware L2 persistence
        // (<= 30 MiB at B=1024, fitting inside RTX 5070's 30 MiB persisting L2 cap).
        // In FP8 mode, fp8_grad_a has the highest per-layer traffic (43.9 MiB/layer),
        // so it is placed adjacent to ln_bwd_partial, fp8_grad_res, and d_res.
        const std::size_t fp8_ga_elems = enable_fp8
            ? std::max(enc_3d_elems, B * static_cast<std::size_t>(kTileFaces) * tile_mult * W)
            : 0U;
        const std::size_t o_ln_part = p.reserve<float>(
            3U * static_cast<std::size_t>(kernels::kLnBwdMaxPartialBlocks) *
                std::max<std::size_t>(W, 128U),
            256U
        );
        const std::size_t o_fp8_gr = enable_fp8 ? p.reserve<std::uint8_t>(bs_elems, 256U) : 0U;
        const std::size_t o_dr = p.reserve<__nv_bfloat16>(res_elems, 256U);
        const std::size_t o_fp8_ga = enable_fp8 ? p.reserve<std::uint8_t>(fp8_ga_elems, 256U) : 0U;
        const std::size_t o_l2_end_fp8 = p.total_bytes(256U);
        const std::size_t o_db = p.reserve<__nv_bfloat16>(res_elems, 256U);
        const std::size_t o_l2_end = enable_fp8 ? o_l2_end_fp8 : p.total_bytes(256U);
        const bool alloc_g4_fp8_alt = enable_fp8 && query_device_profile().is_g4;
        const std::size_t o_fp8_gr_g4_alt =
            alloc_g4_fp8_alt ? p.reserve<std::uint8_t>(bs_elems, 256U) : 0U;
        const std::size_t o_fp8_ga_g4_alt =
            alloc_g4_fp8_alt ? p.reserve<std::uint8_t>(fp8_ga_elems, 256U) : 0U;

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
        const std::size_t o_val =
            p.reserve<float>(B * static_cast<std::size_t>(cfg.critic_classes));
        const std::size_t o_dlog = p.reserve<float>(N);
        const std::size_t o_dval =
            p.reserve<float>(B * static_cast<std::size_t>(cfg.critic_classes));
        const std::size_t o_met = p.reserve<float>(slot_idx(LossMetricSlot::Count));
        const std::size_t o_ekl = p.reserve<float>(slot_idx(ExactKlStatSlot::Count));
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

        std::size_t o_fp8_ti = 0U;
        std::size_t o_fp8_sc = 0U;
        std::size_t o_fp8_isc = 0U;
        std::size_t o_fp8_am = 0U;
        std::size_t o_fp8_hist = 0U;
        std::size_t o_fp8_cur = 0U;
        std::size_t o_fp8_frz = 0U;
        std::size_t o_fp8_cam = 0U;
        const std::size_t fp8_slots = static_cast<std::size_t>(fp8_total_train_slots(cfg.depth));
        if (enable_fp8) {
            o_fp8_ti = p.reserve<std::uint8_t>(B * static_cast<std::size_t>(kTileFaces) * W, 64U);
            o_fp8_sc = p.reserve<float>(fp8_slots, 64U);
            o_fp8_isc = p.reserve<float>(fp8_slots, 64U);
            o_fp8_am = p.reserve<std::uint32_t>(fp8_slots, 64U);
            o_fp8_hist = p.reserve<float>(
                fp8_slots * static_cast<std::size_t>(kernels::kFp8AmaxHistLen),
                64U
            );
            o_fp8_cur = p.reserve<std::uint32_t>(1U, 64U);
            o_fp8_frz = p.reserve<std::uint32_t>(1U, 64U);
            o_fp8_cam = p.reserve<float>(1U, 64U);
        }

        std::vector<std::size_t> o_ao_fp8;
        if (enable_fp8 && need_attn_o_bf16 && cfg.gated_attn) {
            o_ao_fp8.resize(L);
            for (std::size_t l = 0; l < L; ++l) {
                o_ao_fp8[l] = p.reserve<std::uint8_t>(bs_elems, 64U);
            }
        }
        std::vector<std::size_t> o_gate_p;
        std::size_t o_gate_dz = 0U;
        if (cfg.gated_attn) {
            o_gate_p.resize(L);
            for (std::size_t l = 0; l < L; ++l) {
                o_gate_p[l] = p.reserve<float>(B * S * H, 64U);
            }
            o_gate_dz = p.reserve<float>(B * S * H, 64U);
        }
        std::array<std::size_t, 5> o_rsum{};
        std::vector<std::size_t> o_rpart;
        std::vector<std::size_t> o_ralpha, o_rrms;
        std::array<std::size_t, 5> o_drsum_bf16{};
        std::size_t o_dlnfft = 0U;
        const int r_segs = cfg.attn_res_segments();
        const int r_seglen = cfg.attn_res_seg_len();
        const bool alloc_g4_ar_defer =
            alloc_g4_fp8_alt && (cfg.width == 512) && (cfg.depth == 8) && (r_seglen == 2);
        std::size_t o_ar_dh_fin = 0U, o_ar_dr_fin = 0U, o_ar_c_fin = 0U;
        std::array<std::size_t, 3> o_ar_dh_ch{}, o_ar_dr_ch{}, o_ar_c_ch{};
        std::size_t ar_ch_rows = 0U;
        if (cfg.attn_res) {
            for (std::size_t i = 0; i < 5U; ++i) {
                o_rsum[i] = p.reserve<__nv_bfloat16>(bs_elems, 64U);
            }
            o_rpart.resize(L);
            for (int l = 0; l < cfg.depth; ++l) {
                const bool seg_end = ((l + 1) % r_seglen == 0) || (l == cfg.depth - 1);
                const int s = l / r_seglen;
                o_rpart[static_cast<std::size_t>(l)] = seg_end
                    ? o_rsum[static_cast<std::size_t>(s + 1)]
                    : p.reserve<__nv_bfloat16>(bs_elems, 64U);
            }
            o_ralpha.resize(L + 1U);
            o_rrms.resize(L + 1U);
            for (std::size_t l = 0; l <= L; ++l) {
                o_ralpha[l] = p.reserve<float>(B * S * 5U, 64U);
                o_rrms[l] = p.reserve<float>(B * S * 5U, 64U);
            }
            for (int s = 0; s <= r_segs; ++s) {
                o_drsum_bf16[static_cast<std::size_t>(s)] = p.reserve<__nv_bfloat16>(bs_elems, 64U);
            }
            o_dlnfft = p.reserve<__nv_bfloat16>(bs_elems, 64U);
            if (alloc_g4_ar_defer) {
                const int enc_ch =
                    std::max(1, detail::encoder_chunk_count(cfg, max_batch, enable_fp8, true));
                const std::size_t ch_b = std::min<std::size_t>(
                    B,
                    std::max<std::size_t>(
                        1024U,
                        (B + static_cast<std::size_t>(enc_ch) - 1U) /
                            static_cast<std::size_t>(enc_ch)
                    )
                );
                ar_ch_rows = ch_b * S;
                o_ar_dh_fin = p.reserve<__nv_bfloat16>(bs_elems, 256U);
                o_ar_dr_fin = p.reserve<float>(B * S * 4U, 64U);
                o_ar_c_fin = p.reserve<float>(B * S * 4U, 64U);
                for (std::size_t i = 0U; i < 3U; ++i) {
                    o_ar_dh_ch[i] = p.reserve<__nv_bfloat16>(ar_ch_rows * W, 256U);
                    o_ar_dr_ch[i] = p.reserve<float>(ar_ch_rows * 4U, 64U);
                    o_ar_c_ch[i] = p.reserve<float>(ar_ch_rows * 4U, 64U);
                }
            }
        }

        bf16_arena_.allocate(p.total_bytes(256U));
        bf16_arena_.zero_async(nullptr);

        x_pre_in = bf16_arena_.at<__nv_bfloat16>(o_xpre);
        x_in_blk.resize(L);
        x_mid_blk.resize(L);
        ln_attn_out.resize(L);
        ln_ff_out.resize(L);
        attn_o.resize(L);
        qkv_saved.resize(L);
        ff0_pre.resize(L);
        ff0_act.resize(L);
        ln_attn_mean.resize(L);
        ln_attn_rstd.resize(L);
        ln_ff_mean.resize(L);
        ln_ff_rstd.resize(L);
        attn_lse.resize(L);
        for (std::size_t l = 0; l < L; ++l) {
            x_in_blk[l] = bf16_arena_.at<__nv_bfloat16>(o_xin[l]);
            x_mid_blk[l] = bf16_arena_.at<__nv_bfloat16>(o_xmid[l]);
            ln_attn_out[l] = bf16_arena_.at<__nv_bfloat16>(o_lna[l]);
            ln_ff_out[l] = bf16_arena_.at<__nv_bfloat16>(o_lnf[l]);
            attn_o[l] = bf16_arena_.at<__nv_bfloat16>(o_ao[l]);
            qkv_saved[l] = bf16_arena_.at<__nv_bfloat16>(o_qkv[l]);
            ff0_pre[l] = bf16_arena_.at<__nv_bfloat16>(o_ffp[l]);
            ff0_act[l] = bf16_arena_.at<__nv_bfloat16>(o_ffa[l]);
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

        buf_3d_a = bf16_arena_.at<__nv_bfloat16>(o_stage + eo_3a);
        d_res = bf16_arena_.at<__nv_bfloat16>(o_dr);
        d_branch = bf16_arena_.at<__nv_bfloat16>(o_db);
        ln_bwd_partial = bf16_arena_.at<float>(o_ln_part);
        l2_persist_base = ln_bwd_partial;
        // Pin ln_bwd_partial + fp8_grad_res + active chunk of d_res (~10.4 MiB at
        // B=1024) so >37 MiB of normal L2 remains available for forward activations.
        // Wide attn_res leaves RTX 5070's 48 MiB L2 dynamic, while G4's larger L2
        // pins the active backward chunk up to half of persisting L2 / window cap.
        const std::size_t raw_l2_bytes = o_l2_end - o_ln_part;
        if (cfg.width >= 512 && cfg.attn_res) {
            const auto& prof = query_device_profile();
            if (!prof.enable_w512_attnres_l2_persist) {
                l2_persist_bytes = 0U;
            } else {
                const int enc_chunks_est =
                    detail::encoder_chunk_count(cfg, max_batch, enable_fp8, true);
                const std::size_t active_bytes = (o_dr - o_ln_part) +
                    (res_elems / static_cast<std::size_t>(std::max(enc_chunks_est, 1))) *
                        sizeof(__nv_bfloat16);
                const auto persist_cap = static_cast<std::size_t>(prof.max_persist_l2_bytes) / 2U;
                std::size_t cap = std::min(std::min(raw_l2_bytes, active_bytes), persist_cap);
                const auto window_cap = static_cast<std::size_t>(prof.max_window_bytes);
                if (window_cap > 0U) {
                    cap = std::min(cap, window_cap);
                }
                l2_persist_bytes = cap;
            }
        } else {
            const std::size_t chunk_dres_bytes = (res_elems / 2U) * sizeof(__nv_bfloat16);
            const std::size_t tight_fp8_bytes = (o_dr - o_ln_part) + chunk_dres_bytes;
            l2_persist_bytes = enable_fp8
                ? std::min(raw_l2_bytes, tight_fp8_bytes)
                : std::min(raw_l2_bytes, std::size_t{12U} * 1024U * 1024U);
        }
        if (l2_persist_bytes == 0U) {
            l2_persist_base = nullptr;
        }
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
        d_exact_kl_sum = bf16_arena_.at<float>(o_ekl);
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

        if (enable_fp8) {
            ln_attn_fp8.resize(L);
            qkv_fp8.resize(L);
            ln_ff_fp8.resize(L);
            attn_o_fp8.resize(L);
            ff0_act_fp8.resize(L);
            ff0_pre_i8.resize(L);
            for (std::size_t l = 0; l < L; ++l) {
                ln_attn_fp8[l] = reinterpret_cast<std::uint8_t*>(ln_attn_out[l]);
                qkv_fp8[l] = reinterpret_cast<std::uint8_t*>(qkv_saved[l]);
                ln_ff_fp8[l] = reinterpret_cast<std::uint8_t*>(ln_ff_out[l]);
                attn_o_fp8[l] = (need_attn_o_bf16 && cfg.gated_attn)
                    ? bf16_arena_.at<std::uint8_t>(o_ao_fp8[l])
                    : reinterpret_cast<std::uint8_t*>(attn_o[l]);
                ff0_act_fp8[l] = reinterpret_cast<std::uint8_t*>(ff0_act[l]);
                ff0_pre_i8[l] = reinterpret_cast<std::int8_t*>(ff0_pre[l]);
            }
            ff0_pre_scratch = (L > 0U) ? (ff0_pre[0] + (B * S * F) / 2U) : nullptr;
            tiles_in_fp8 = bf16_arena_.at<std::uint8_t>(o_fp8_ti);
            fp8_grad_a = bf16_arena_.at<std::uint8_t>(o_fp8_ga);
            fp8_grad_res = bf16_arena_.at<std::uint8_t>(o_fp8_gr);
            if (alloc_g4_fp8_alt) {
                fp8_grad_a_g4_alt = bf16_arena_.at<std::uint8_t>(o_fp8_ga_g4_alt);
                fp8_grad_res_g4_alt = bf16_arena_.at<std::uint8_t>(o_fp8_gr_g4_alt);
            }
            fp8_chunk_amax = bf16_arena_.at<float>(o_fp8_cam);
            fp8_scales.scale = bf16_arena_.at<float>(o_fp8_sc);
            fp8_scales.inv_scale = bf16_arena_.at<float>(o_fp8_isc);
            fp8_scales.amax_cur = bf16_arena_.at<std::uint32_t>(o_fp8_am);
            fp8_scales.amax_hist = bf16_arena_.at<float>(o_fp8_hist);
            fp8_scales.hist_cursor = bf16_arena_.at<std::uint32_t>(o_fp8_cur);
            fp8_scales.freeze_flag = bf16_arena_.at<std::uint32_t>(o_fp8_frz);
            fp8_scales.num_e4m3 = fp8_e4m3_slots(cfg.depth);
            fp8_scales.total_slots = fp8_total_train_slots(cfg.depth);
            kernels::launch_fp8_init_delayed_scales(fp8_scales, nullptr);
        }
        if (cfg.gated_attn) {
            attn_gate_probs.resize(L);
            for (std::size_t l = 0; l < L; ++l) {
                attn_gate_probs[l] = bf16_arena_.at<float>(o_gate_p[l]);
            }
            attn_gate_dz = bf16_arena_.at<float>(o_gate_dz);
        }
        if (cfg.attn_res) {
            for (std::size_t i = 0; i < 5U; ++i) {
                res_summaries[i] = bf16_arena_.at<__nv_bfloat16>(o_rsum[i]);
            }
            res_partial.resize(L);
            for (std::size_t l = 0; l < L; ++l) {
                res_partial[l] = bf16_arena_.at<__nv_bfloat16>(o_rpart[l]);
            }
            res_alpha.resize(L + 1U);
            res_rms_inv.resize(L + 1U);
            for (std::size_t l = 0; l <= L; ++l) {
                res_alpha[l] = bf16_arena_.at<float>(o_ralpha[l]);
                res_rms_inv[l] = bf16_arena_.at<float>(o_rrms[l]);
            }
            for (int s = 0; s <= r_segs; ++s) {
                d_res_summaries_bf16[static_cast<std::size_t>(s)] =
                    bf16_arena_.at<__nv_bfloat16>(o_drsum_bf16[static_cast<std::size_t>(s)]);
            }
            d_lnff_tmp = bf16_arena_.at<__nv_bfloat16>(o_dlnfft);
            if (alloc_g4_ar_defer) {
                attnres_g4_dh_final = bf16_arena_.at<__nv_bfloat16>(o_ar_dh_fin);
                attnres_g4_dr_final = bf16_arena_.at<float>(o_ar_dr_fin);
                attnres_g4_c_final = bf16_arena_.at<float>(o_ar_c_fin);
                for (std::size_t i = 0U; i < 3U; ++i) {
                    attnres_g4_dh_ch[i] = bf16_arena_.at<__nv_bfloat16>(o_ar_dh_ch[i]);
                    attnres_g4_dr_ch[i] = bf16_arena_.at<float>(o_ar_dr_ch[i]);
                    attnres_g4_c_ch[i] = bf16_arena_.at<float>(o_ar_c_ch[i]);
                }
                attnres_g4_ch_rows = ar_ch_rows;
            }
        }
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
        std::array<std::size_t, 5> o_frsum{};
        std::vector<std::size_t> o_frpart;
        std::array<std::size_t, 5> o_drsum{};
        std::size_t o_drpart = 0U;
        std::size_t o_fdlnfft = 0U;
        const int r_segs = cfg.attn_res_segments();
        const int r_seglen = cfg.attn_res_seg_len();
        if (cfg.attn_res) {
            for (std::size_t i = 0; i < 5U; ++i) {
                o_frsum[i] = p.reserve<float>(bs_elems);
            }
            o_frpart.resize(L);
            for (int l = 0; l < cfg.depth; ++l) {
                const bool seg_end = ((l + 1) % r_seglen == 0) || (l == cfg.depth - 1);
                const int s = l / r_seglen;
                o_frpart[static_cast<std::size_t>(l)] =
                    seg_end ? o_frsum[static_cast<std::size_t>(s + 1)] : p.reserve<float>(bs_elems);
            }
            for (int s = 0; s <= r_segs; ++s) {
                o_drsum[static_cast<std::size_t>(s)] = p.reserve<float>(bs_elems);
            }
            o_drpart = p.reserve<float>(bs_elems);
            o_fdlnfft = p.reserve<float>(bs_elems);
        }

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
        if (cfg.attn_res) {
            for (std::size_t i = 0; i < 5U; ++i) {
                fres_summaries[i] = fp32_arena_.at<float>(o_frsum[i]);
            }
            fres_partial.resize(L);
            for (std::size_t l = 0; l < L; ++l) {
                fres_partial[l] = fp32_arena_.at<float>(o_frpart[l]);
            }
            for (int s = 0; s <= r_segs; ++s) {
                d_res_summaries[static_cast<std::size_t>(s)] =
                    fp32_arena_.at<float>(o_drsum[static_cast<std::size_t>(s)]);
            }
            d_res_partial = fp32_arena_.at<float>(o_drpart);
            fd_lnff_tmp = fp32_arena_.at<float>(o_fdlnfft);
        }
    }
}

// Policy trainer.

PolicyTrainer::PolicyTrainer(std::size_t cublas_ws_bytes, bool use_fp8)
    : cublas_(cublas_ws_bytes, true), cublas_aux_(cublas_ws_bytes, true), use_fp8_(use_fp8) {
    int least_pri = 0;
    int greatest_pri = 0;
    cuda_check(
        cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri),
        "PolicyTrainer stream priority range"
    );
    const int aux_pri = query_device_profile().is_g4 ? greatest_pri : least_pri;
    cuda_check(
        cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, aux_pri),
        "PolicyTrainer aux_stream create"
    );
    cuda_check(
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming),
        "PolicyTrainer ev_fork create"
    );
    cuda_check(
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming),
        "PolicyTrainer ev_join create"
    );
    for (int i = 0; i < 2; ++i) {
        cuda_check(
            cudaEventCreateWithFlags(&ev_res_done_g4_[i], cudaEventDisableTiming),
            "PolicyTrainer ev_res_done_g4 create"
        );
        cuda_check(
            cudaEventCreateWithFlags(&ev_a_done_g4_[i], cudaEventDisableTiming),
            "PolicyTrainer ev_a_done_g4 create"
        );
    }
    cuda_check(
        cudaEventCreateWithFlags(&ev_dz_done_g4_, cudaEventDisableTiming),
        "PolicyTrainer ev_dz_done_g4 create"
    );
}

PolicyTrainer::~PolicyTrainer() {
    if (ev_dz_done_g4_ != nullptr) {
        (void)cudaEventDestroy(ev_dz_done_g4_);
        ev_dz_done_g4_ = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (ev_a_done_g4_[i] != nullptr) {
            (void)cudaEventDestroy(ev_a_done_g4_[i]);
            ev_a_done_g4_[i] = nullptr;
        }
        if (ev_res_done_g4_[i] != nullptr) {
            (void)cudaEventDestroy(ev_res_done_g4_[i]);
            ev_res_done_g4_[i] = nullptr;
        }
    }
    if (ev_join_ != nullptr) {
        (void)cudaEventDestroy(ev_join_);
        ev_join_ = nullptr;
    }
    if (ev_fork_ != nullptr) {
        (void)cudaEventDestroy(ev_fork_);
        ev_fork_ = nullptr;
    }
    if (aux_stream_ != nullptr) {
        (void)cudaStreamDestroy(aux_stream_);
        aux_stream_ = nullptr;
    }
}

void PolicyTrainer::prepare_bf16(
    const ModelConfig& cfg,
    int batch,
    int cand_rows,
    cudaStream_t stream,
    bool bc_mode
) {
    const int W = cfg.width;
    const int F = cfg.ff;
    (void)bc_mode;
    const bool run_fp8 = use_fp8_ && ((W % 16) == 0) && ((batch % 16) == 0) && ((F % 16) == 0);
    const int enc_chunks = detail::encoder_chunk_count(cfg, batch, run_fp8, true);
    const int bs_enc = (batch / enc_chunks) * kTokenCount;
    const int tile_cols = (cfg.scorer == ScorerKind::Edit) ? (3 * W) : (2 * W);
    const bool run_qkv_fp8 = detail::should_use_qkv_fp8(cfg, run_fp8);
    const bool run_mxfp8_fused = run_qkv_fp8 && (cfg.heads == 4) && (cfg.head_dim() == 32) &&
        !cfg.gated_attn && (W == 128) && (F > 0) && ((F % 128) == 0) && !cfg.attn_res &&
        kernels::mxfp8_fused_gemm_available();
    const bool use_sm120a_ffn =
        run_fp8 && !run_mxfp8_fused && kernels::sm120a_ffn_fused_supported(bs_enc, W, F);
    const bool is_g4 = query_device_profile().is_g4;
    const bool use_g4_wt_dx = is_g4 && !run_mxfp8_fused && ((W % 64) == 0) && ((F % 64) == 0);
    const bool use_g4_tma_dw = is_g4 && !run_mxfp8_fused && kernels::mxfp8_dw_g4_available() &&
        ((W % 128) == 0) && ((F % 128) == 0);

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
    auto prep_fp8_fwd = [&](int m, int n, int k, GemmEpilogue ep) {
        if (m > 0 && n > 0 && k > 0) {
            cublas_.prepare(
                GemmKey{m, n, k, GemmDtype::FP8_E4M3_BF16, false, true, ep, false},
                stream
            );
        }
    };
    auto prep_fp8_dx = [&](int m, int n, int k) {
        if (m > 0 && n > 0 && k > 0) {
            cublas_.prepare(
                GemmKey{
                    m,
                    k,
                    n,
                    GemmDtype::FP8_E5M2_E4M3_BF16,
                    false,
                    use_g4_wt_dx,
                    GemmEpilogue::Default,
                    false
                },
                stream
            );
        }
    };
    auto prep_fp8_dw = [&](CublasLtContext& ctx, int m, int n, int k, bool acc) {
        if (m > 0 && n > 0 && k > 0) {
            ctx.prepare(
                GemmKey{
                    n,
                    k,
                    m,
                    GemmDtype::FP8_E5M2_E4M3_FP32,
                    true,
                    false,
                    GemmEpilogue::Default,
                    acc
                },
                stream
            );
        }
    };

    // Forward GEMMs (encoder uses L2-resident bs_enc chunks; qkv_b is fused into
    // attn_fwd/attn_bwd so qkv uses the faster Default epilogue).
    if (W == 128 && !cfg.attn_res) {
        kernels::prepare_embed_ln_kernels();
    } else {
        prep_fwd(bs_enc, W, kTokenWidth, GemmEpilogue::Bias);
    }
    if (run_fp8) {
        if (run_mxfp8_fused) {
            kernels::prepare_mxfp8_gemm_kernels();
        } else {
            if (run_qkv_fp8) {
                cublas_.prepare(
                    GemmKey{
                        bs_enc,
                        3 * W,
                        W,
                        GemmDtype::FP8_E4M3_E4M3,
                        false,
                        true,
                        GemmEpilogue::Bias,
                        false
                    },
                    stream
                );
            } else {
                prep_fp8_fwd(bs_enc, 3 * W, W, GemmEpilogue::Default);
            }
            prep_fp8_fwd(bs_enc, W, W, GemmEpilogue::Default);
            if (use_sm120a_ffn) {
                kernels::prepare_mxfp8_ffn_sm120a_kernels();
            } else {
                prep_fp8_fwd(bs_enc, F, W, GemmEpilogue::Bias);
            }
        }
        if (!(run_mxfp8_fused && F == 384)) {
            prep_fp8_fwd(bs_enc, W, F, GemmEpilogue::Default);
        }
        if (!(run_mxfp8_fused && (tile_cols % 128) == 0)) {
            prep_fp8_fwd(batch * kTileFaces, tile_cols, W, GemmEpilogue::Default);
        }
    } else {
        prep_fwd(bs_enc, 3 * W, W, GemmEpilogue::Default);
        prep_fwd(bs_enc, W, W, GemmEpilogue::Default);  // attn_out (bias fused into add_ln_fwd)
        prep_fwd(bs_enc, F, W, GemmEpilogue::GeluAuxBias);
        prep_fwd(bs_enc, W, F, GemmEpilogue::Default);  // ff.2 (bias fused into add_ln_fwd)
        prep_fwd(batch * kTileFaces, tile_cols, W, GemmEpilogue::Default);
    }
    // Final logit head (score3/dot1) and seat/critic heads stay BF16 for precision.
    prep_fwd(batch * kSeatTokens, W, W, GemmEpilogue::Default);
    prep_fwd(batch, W, 2 * W, GemmEpilogue::Bias);
    if (W == 128) {
        kernels::prepare_scorer_mlp_kernels();
    }
    if (W != 128 || cfg.critic_classes > 1) {
        prep_fwd(batch, W, 2 * W, GemmEpilogue::GeluAuxBias);
    }

    // Backward dX GEMMs
    if (run_fp8) {
        if (!run_mxfp8_fused) {
            if (!use_sm120a_ffn) {
                prep_fp8_dx(bs_enc, W, F);
            }
            prep_fp8_dx(bs_enc, W, W);
            prep_fp8_dx(bs_enc, 3 * W, W);
        }
        if (!(run_mxfp8_fused && F == 384)) {
            prep_fp8_dx(bs_enc, F, W);
        }
        if (!(run_mxfp8_fused && tile_cols == 384)) {
            prep_fp8_dx(batch * kTileFaces, tile_cols, W);
        }
    } else {
        prep_dx(bs_enc, W, F);
        (void)cublas_.try_prepare(
            GemmKey{bs_enc, F, W, GemmDtype::BF16, false, false, GemmEpilogue::DgeluBgrad, false},
            stream
        );
        prep_dx(bs_enc, F, W);
        prep_dx(bs_enc, W, W);
        prep_dx(bs_enc, 3 * W, W);
        prep_dx(batch * kTileFaces, tile_cols, W);
    }
    prep_dx(batch * kSeatTokens, W, W);
    prep_dx(batch, W, 2 * W);

    // Backward dW GEMMs: custom MXFP8 split-K on sm_120a, cuBLASLt fallback otherwise.
    prep_dw(bs_enc, W, kTokenWidth, true);
    if (run_fp8) {
        if (use_g4_tma_dw) {
            kernels::prepare_mxfp8_dw_g4_kernels();
        }
        if (!run_mxfp8_fused && !use_g4_tma_dw) {
            for (int acc_i = 0; acc_i < 2; ++acc_i) {
                const bool acc = (acc_i != 0);
                prep_fp8_dw(cublas_, bs_enc, 3 * W, W, acc);
                prep_fp8_dw(cublas_, bs_enc, W, W, acc);
                prep_fp8_dw(cublas_, bs_enc, F, W, acc);
                prep_fp8_dw(cublas_, bs_enc, W, F, acc);
            }
        }
        if (!(run_mxfp8_fused && (tile_cols % 128) == 0) &&
            !(use_g4_tma_dw && (tile_cols % 128) == 0)) {
            prep_fp8_dw(cublas_, batch * kTileFaces, tile_cols, W, false);
            prep_fp8_dw(cublas_, batch * kTileFaces, tile_cols, W, true);
        }
    } else {
        for (int acc_i = 0; acc_i < 2; ++acc_i) {
            const bool acc = (acc_i != 0);
            prep_dw(bs_enc, 3 * W, W, acc);
            prep_dw(bs_enc, W, W, acc);
            prep_dw(bs_enc, F, W, acc);
            prep_dw(bs_enc, W, F, acc);
        }
        prep_dw(batch * kTileFaces, tile_cols, W, false);
        prep_dw(batch * kTileFaces, tile_cols, W, true);
    }
    if (W != 128) {
        prep_dw(batch * kSeatTokens, W, W, false);
        prep_dw(batch * kSeatTokens, W, W, true);
        prep_dw(batch, W, 2 * W, false);
        prep_dw(batch, W, 2 * W, true);
    }
    if (W != 128 || cfg.critic_classes > 1) {
        prep_dw(batch, W, 2 * W, true);
    }
    if (!(cfg.scorer == ScorerKind::Edit && W == 128)) {
        prep_fwd(cand_rows, W, W, GemmEpilogue::Bias);
        prep_fwd(cand_rows, W, W, GemmEpilogue::Default);
        prep_fwd(cand_rows, W, 2 * W, GemmEpilogue::GeluAuxBias);
        prep_fwd(cand_rows, W, W, GemmEpilogue::GeluAuxBias);
        prep_dx(cand_rows, W, W);
        prep_dx(cand_rows, W, 2 * W);
        prep_dw(cand_rows, W, W, true);
        prep_dw(cand_rows, W, 2 * W, true);
    }
    // Clone every probed GEMM plan (encoder, scorer, critic, Edit MLP) into cublas_aux_
    // once with zero re-probing so concurrent G4 aux dW GEMMs never miss the plan cache.
    cublas_aux_.copy_plan_cache_from(cublas_);
}

}  // namespace hydra3
