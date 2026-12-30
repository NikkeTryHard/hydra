#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "params_internal.hpp"

namespace hydra3::v72 {

void V72ModelWorkspace::allocate(
    const V72ModelConfig& config,
    int max_b,
    int max_c,
    bool infer_only,
    bool enable_qboost_4seat_opt
) {
    free_all();
    cfg = config;
    enable_qboost_4seat = enable_qboost_4seat_opt && cfg.is_priv_qcritic && cfg.enable_dist_q_rank4;
    max_batch = max_b;
    max_cands = max_c;
    inference_only = infer_only;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("V72ModelWorkspace: cublasCreate failed");
    }
    if (cublasLtCreate(&cublas_lt) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("V72ModelWorkspace: cublasLtCreate failed");
    }
    cublas_ws_bytes =
        gh200::v72_use_gh200_opt() ? gh200::v72_gh200_cublas_ws_bytes() : (32U * 1024U * 1024U);
    ck(cudaMalloc(&cublas_ws, cublas_ws_bytes), "V72ModelWorkspace cublas_ws");
    ck(cudaMemset(cublas_ws, 0, cublas_ws_bytes), "v72 zero cublas_ws");
    (void)cublasSetWorkspace(cublas, cublas_ws, cublas_ws_bytes);
    (void)cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH);
    const int max_ev = cfg.effective_max_events();
    if (cfg.enable_event_gru) {
        EventGruConfig ecfg{max_b, max_ev, cfg.event_dim, cfg.event_conv_k, false};
        eg_ws_floats = v72_event_gru_workspace_floats(ecfg, !inference_only);
        ck(cudaMalloc(&eg_ws_buf, eg_ws_floats * sizeof(float)), "v72 eg_ws_buf");
        ck(cudaMemset(eg_ws_buf, 0, eg_ws_floats * sizeof(float)), "v72 zero eg_ws_buf");
    }

    const Sz B = static_cast<Sz>(max_b);
    const Sz R = B * 39U;
    const Sz W = static_cast<Sz>(cfg.width);
    const Sz H = static_cast<Sz>(cfg.heads);
    const Sz F = static_cast<Sz>(cfg.swiglu_ff);
    const Sz C = static_cast<Sz>(max_c);
    const Sz De = static_cast<Sz>(cfg.event_dim);

    Sz bytes = 0U;
    auto reserve = [&](Sz n_elems, Sz elem_sz) -> Sz {
        bytes = align_up(bytes, 256U);
        const Sz off = bytes;
        bytes += n_elems * elem_sz;
        return off;
    };

    const Sz o_xwire = reserve(R * static_cast<Sz>(cfg.wire_width), 2U);
    const Sz o_xext = cfg.is_v73_wire() ? reserve(R * static_cast<Sz>(cfg.tok_ext_cols()), 2U) : 0U;
    const Sz o_stsp = reserve(R * W, 2U);
    const Sz o_stpre = reserve(R * W, 2U);
    const Sz o_stnorm = reserve(R * W, 2U);
    const Sz o_strstd = reserve(R, 4U);
    const Sz o_egtok_f = reserve(R * 2U * De, 4U);
    const Sz o_egtok_b = reserve(R * 2U * De, 2U);
    const Sz o_egproj = reserve(R * W, 2U);
    const bool save_eg = cfg.enable_event_gru && !inference_only;
    const Sz eg_tbd = static_cast<Sz>(max_ev) * B * De;
    const Sz o_eg_x0 = save_eg ? reserve(eg_tbd, 4U) : 0U;
    const Sz o_eg_c1 = save_eg ? reserve(eg_tbd, 4U) : 0U;
    const Sz o_eg_c2 = save_eg ? reserve(eg_tbd, 4U) : 0U;
    const Sz o_eg_h = save_eg ? reserve(eg_tbd, 4U) : 0U;
    const Sz o_eg_g = save_eg ? reserve(3U * eg_tbd, 4U) : 0U;

    const int eff_d = cfg.effective_depth();
    Sz o_resh[2 * kV72MaxDepth + 1]{}, o_arout[2 * kV72MaxDepth + 1]{};
    Sz o_aral[2 * kV72MaxDepth + 1]{}, o_arrs[2 * kV72MaxDepth + 1]{};
    const bool need_ar_out = cfg.enable_attn_res || (cfg.rec_core_len > 0 && cfg.rec_loops > 1);
    if (!inference_only) {
        for (int s = 0; s < 2 * eff_d + 1; ++s) {
            o_resh[s] = reserve(R * W, 2U);
            o_arout[s] = reserve(R * W, 2U);
            o_aral[s] = reserve(R * 8U, 4U);
            o_arrs[s] = reserve(R * 8U, 4U);
        }
    } else {
        // Inference-only aliasing: non-boundary residual slots ping-pong across 2 buffers;
        // Block-AttnRes boundary checkpoints (s % 4 == 0) keep dedicated slots (<= 9 total).
        const Sz o_pp[2] = {reserve(R * W, 2U), reserve(R * W, 2U)};
        const Sz o_ar_shared = need_ar_out ? reserve(R * W, 2U) : 0U;
        const Sz o_al_shared = cfg.enable_attn_res ? reserve(R * 8U, 4U) : 0U;
        const Sz o_rs_shared = cfg.enable_attn_res ? reserve(R * 8U, 4U) : 0U;
        constexpr int kSubsPerBlk = 2 * kV72LayersPerAttnResBlock;
        for (int s = 0; s < 2 * eff_d + 1; ++s) {
            if (cfg.enable_attn_res && (s % kSubsPerBlk) == 0) {
                o_resh[s] = reserve(R * W, 2U);
            } else {
                o_resh[s] = o_pp[s & 1];
            }
            o_arout[s] = o_ar_shared;
            o_aral[s] = o_al_shared;
            o_arrs[s] = o_rs_shared;
        }
    }
    const Sz o_dresh_base =
        !inference_only ? reserve(static_cast<Sz>(2 * eff_d + 1) * R * W, 2U) : 0U;

    Sz o_lna[kV72MaxDepth]{}, o_lnar[kV72MaxDepth]{}, o_qgkv[kV72MaxDepth]{};
    Sz o_qn[kV72MaxDepth]{}, o_kn[kV72MaxDepth]{}, o_rq[kV72MaxDepth]{}, o_rk[kV72MaxDepth]{};
    Sz o_araw[kV72MaxDepth]{}, o_agat[kV72MaxDepth]{}, o_alse[kV72MaxDepth]{};
    Sz o_bsh[kV72MaxDepth]{}, o_lnf[kV72MaxDepth]{}, o_lnfr[kV72MaxDepth]{};
    Sz o_gu[kV72MaxDepth]{}, o_act[kV72MaxDepth]{};
    const int n_layer_slots = inference_only ? 1 : eff_d;
    for (int l = 0; l < n_layer_slots; ++l) {
        o_lna[l] = reserve(R * W, 2U);
        o_lnar[l] = reserve(R, 4U);
        o_qgkv[l] = reserve(R * 4U * W, 2U);
        o_qn[l] = reserve(R * W, 2U);
        o_kn[l] = reserve(R * W, 2U);
        o_rq[l] = reserve(R * H, 4U);
        o_rk[l] = reserve(R * H, 4U);
        o_araw[l] = reserve(R * W, 2U);
        o_agat[l] = reserve(R * W, 2U);
        o_alse[l] = reserve(R * H, 4U);
        o_bsh[l] = cfg.enable_graph_bias ? reserve(B * H * 39U * 39U, 2U) : 0U;
        o_lnf[l] = reserve(R * W, 2U);
        o_lnfr[l] = reserve(R, 4U);
        o_gu[l] = reserve(R * 2U * F, 2U);
        o_act[l] = reserve(R * F, 2U);
    }
    if (inference_only) {
        for (int l = 1; l < eff_d; ++l) {
            o_lna[l] = o_lna[0];
            o_lnar[l] = o_lnar[0];
            o_qgkv[l] = o_qgkv[0];
            o_qn[l] = o_qn[0];
            o_kn[l] = o_kn[0];
            o_rq[l] = o_rq[0];
            o_rk[l] = o_rk[0];
            o_araw[l] = o_araw[0];
            o_agat[l] = o_agat[0];
            o_alse[l] = o_alse[0];
            o_bsh[l] = o_bsh[0];
            o_lnf[l] = o_lnf[0];
            o_lnfr[l] = o_lnfr[0];
            o_gu[l] = o_gu[0];
            o_act[l] = o_act[0];
        }
    }

    const Sz o_enc = reserve(R * W, 2U);
    const Sz o_frstd = reserve(R, 4U);
    const Sz o_tiles = reserve(B * 34U * W, 2U);
    const Sz o_seats = reserve(B * 4U * W, 2U);
    const Sz o_glob = reserve(B * W, 2U);

    const Sz o_tprim = reserve(B * 34U * W, 2U);
    const Sz o_tedit = reserve(B * 34U * W, 2U);
    const Sz o_sproj = reserve(B * 4U * W, 2U);
    const Sz o_gproj = reserve(B * W, 2U);
    const Sz o_hsproj = cfg.is_v73_wire() ? reserve(B * W, 2U) : 0U;
    const Sz o_shpre = reserve(C * W, 2U);
    const Sz o_shact = reserve(C * W, 2U);
    const Sz o_smpre = reserve(C * W, 2U);
    const Sz o_smact = reserve(C * W, 2U);
    const Sz o_lraw = reserve(C, 4U);
    const Sz o_lout = reserve(C, 4U);
    const bool has_ct = (!cfg.is_priv_qcritic && cfg.enable_cand_target);
    const Sz o_ctlog = has_ct ? reserve(C * static_cast<Sz>(kV73CandTargetDim), 4U) : 0U;
    const bool has_qpub = (!cfg.is_priv_qcritic && cfg.enable_actor_q_pub_rank4);
    const Sz o_qpub = has_qpub ? reserve(C * 4U, 4U) : 0U;
    const bool has_dq = (cfg.is_priv_qcritic && cfg.enable_dist_q_rank4);
    const bool has_dq_opp = has_dq && enable_qboost_4seat;
    const Sz o_qrk4 = has_dq ? reserve(C * 4U, 4U) : 0U;
    const Sz o_qrk4_opp = has_dq_opp ? reserve(C * 12U, 4U) : 0U;
    const Sz o_aq4 = has_dq_opp ? reserve(C * 4U, 4U) : 0U;

    const Sz o_pmap = reserve(B * 4U * W, 2U);
    const Sz o_pmaw = reserve(B * 4U * 39U, 4U);
    const Sz o_crh0 = reserve(B * W, 2U);
    const Sz o_sb1r = reserve(B * W, 2U);
    const Sz o_crh1 = reserve(B * W, 2U);
    const Sz o_sb1rs = reserve(B, 4U);
    const Sz o_sb2r = reserve(B * W, 2U);
    const Sz o_crh2 = reserve(B * W, 2U);
    const Sz o_sb2rs = reserve(B, 4U);
    const Sz o_rk4 = reserve(B * 16U, 4U);
    const Sz o_hlg = reserve(B * static_cast<Sz>(cfg.hl_gauss_bins), 4U);

    const Sz o_b1s = reserve(B * 4U * kV72BeliefRank, 4U);
    const Sz o_b1t = reserve(B * 37U * kV72BeliefRank, 4U);
    const Sz o_b1l = reserve(B * 4U * 37U, 4U);
    const Sz o_b1p = reserve(B * 4U * 37U, 4U);
    const Sz o_b2w = reserve(B * 3U * 34U, 4U);
    const Sz o_b2d = reserve(B * 3U * 34U, 4U);
    const bool has_rd = (!cfg.is_priv_qcritic && cfg.enable_reading_heads);
    const Sz o_rd_opp = has_rd ? reserve(B * 3U * static_cast<Sz>(kV73ReadingOppDim), 4U) : 0U;
    const Sz o_rd_tile = has_rd ? reserve(B * 34U * static_cast<Sz>(kV73ReadingTileDim), 4U) : 0U;

    const bool tr = !inference_only;
    const bool need_b_scratch = tr || !cfg.is_priv_qcritic;
    const Sz o_denc = tr ? reserve(R * W, 4U) : 0U;
    const Sz o_dw0 = reserve(R * W, 2U);  // also forward W_o/W_down/ext_proj/hero_seat scratch
    const Sz o_dw1 = tr ? reserve(R * W, 2U) : 0U;
    const Sz o_d4w = tr ? reserve(R * 4U * W, 2U) : 0U;
    const Sz o_d2f = tr ? reserve(R * 2U * F, 2U) : 0U;
    const Sz o_df = tr ? reserve(R * F, 2U) : 0U;
    const Sz o_dbsh = (tr && cfg.enable_graph_bias) ? reserve(B * H * 39U * 39U, 4U) : 0U;

    const Sz o_dl = tr ? reserve(C, 4U) : 0U;
    const Sz o_dlr = tr ? reserve(C, 4U) : 0U;
    const Sz o_dqrk4 = (tr && has_dq) ? reserve(C * 4U, 4U) : 0U;
    const Sz o_dqrk4_opp = (tr && has_dq_opp) ? reserve(C * 12U, 4U) : 0U;
    const Sz o_dsma = tr ? reserve(C * W, 2U) : 0U;
    const Sz o_dsmp = reserve(C * W, 2U);  // also forward scorer mid pre-act scratch
    const Sz o_dsha = tr ? reserve(C * W, 2U) : 0U;
    // Also forward/backward B1/B2 scratch: must hold at least B*37*kV72BeliefRank floats for W < 192.
    const Sz o_dtpf = need_b_scratch
        ? reserve(std::max<Sz>(B * 34U * W, B * 37U * static_cast<Sz>(kV72BeliefRank)), 4U)
        : 0U;
    const Sz o_dtef = tr ? reserve(B * 34U * W, 4U) : 0U;
    const Sz o_dspf = tr ? reserve(B * 4U * W, 4U) : 0U;
    const Sz o_dgpf = tr ? reserve(B * W, 4U) : 0U;
    const Sz o_dhspf = (tr && cfg.is_v73_wire()) ? reserve(B * W, 4U) : 0U;
    const Sz o_dtpb = tr ? reserve(B * 34U * W, 2U) : 0U;
    const Sz o_dteb = tr ? reserve(B * 34U * W, 2U) : 0U;
    const Sz o_dspb = tr ? reserve(B * 4U * W, 2U) : 0U;
    const Sz o_dgpb = tr ? reserve(B * W, 2U) : 0U;
    const Sz o_dhspb = (tr && cfg.is_v73_wire()) ? reserve(B * W, 2U) : 0U;
    const Sz o_dct = (tr && has_ct) ? reserve(C * static_cast<Sz>(kV73CandTargetDim), 4U) : 0U;
    const Sz o_dqpub = (tr && has_qpub) ? reserve(C * 4U, 4U) : 0U;
    const Sz o_drd_opp =
        (tr && has_rd) ? reserve(B * 3U * static_cast<Sz>(kV73ReadingOppDim), 4U) : 0U;
    const Sz o_drd_tile =
        (tr && has_rd) ? reserve(B * 34U * static_cast<Sz>(kV73ReadingTileDim), 4U) : 0U;
    const Sz o_dtib =
        need_b_scratch ? reserve(B * 34U * W, 2U) : 0U;  // also forward B1 tok scratch
    const Sz o_dseb = tr ? reserve(B * 4U * W, 2U) : 0U;
    const Sz o_dglb = tr ? reserve(B * W, 2U) : 0U;

    const Sz o_drk4 = tr ? reserve(B * 16U, 4U) : 0U;
    const Sz o_dhlg = tr ? reserve(B * static_cast<Sz>(cfg.hl_gauss_bins), 4U) : 0U;
    const Sz o_dch2 = tr ? reserve(B * W, 2U) : 0U;
    const Sz o_dch1 = tr ? reserve(B * W, 2U) : 0U;
    const Sz o_dsbr = tr ? reserve(B * W, 2U) : 0U;
    const Sz o_dch0 = reserve(B * W, 2U);  // also forward critic h0 pre-act scratch
    const Sz o_dpmp = tr ? reserve(B * 4U * W, 2U) : 0U;

    const Sz o_db1l = tr ? reserve(B * 4U * 37U, 4U) : 0U;
    const Sz o_db1s = tr ? reserve(B * 4U * kV72BeliefRank, 4U) : 0U;
    const Sz o_db1t = tr ? reserve(B * 37U * kV72BeliefRank, 4U) : 0U;
    const Sz o_db2w = tr ? reserve(B * 3U * 34U, 4U) : 0U;
    const Sz o_db2d = tr ? reserve(B * 3U * 34U, 4U) : 0U;
    const Sz o_degs = tr ? reserve(R * 2U * De, 4U) : 0U;
    const Sz o_bwd_sc = tr ? reserve(8U, 4U) : 0U;

    arena_bytes = align_up(bytes, 256U);
    ck(cudaMalloc(&arena, arena_bytes), "V72ModelWorkspace malloc arena");
    ck(cudaMemset(arena, 0, arena_bytes), "V72ModelWorkspace zero arena");

    auto* base = static_cast<std::uint8_t*>(arena);
    auto ptr_b = [&](Sz off) {
        return reinterpret_cast<Bf16*>(base + off);
    };
    auto ptr_f = [&](Sz off) {
        return reinterpret_cast<float*>(base + off);
    };

    x_wire_bf16 = ptr_b(o_xwire);
    x_ext_bf16 = cfg.is_v73_wire() ? ptr_b(o_xext) : nullptr;
    stem_spatial = ptr_b(o_stsp);
    stem_pre = ptr_b(o_stpre);
    stem_norm = ptr_b(o_stnorm);
    stem_rstd = ptr_f(o_strstd);
    eg_tokens_2d_f32 = ptr_f(o_egtok_f);
    eg_tokens_2d_bf16 = ptr_b(o_egtok_b);
    eg_proj_bf16 = ptr_b(o_egproj);
    eg_cache_x0 = save_eg ? ptr_f(o_eg_x0) : nullptr;
    eg_cache_c1 = save_eg ? ptr_f(o_eg_c1) : nullptr;
    eg_cache_c2 = save_eg ? ptr_f(o_eg_c2) : nullptr;
    eg_cache_h = save_eg ? ptr_f(o_eg_h) : nullptr;
    eg_cache_gates = save_eg ? ptr_f(o_eg_g) : nullptr;
    d_res_hist_base = tr ? ptr_b(o_dresh_base) : nullptr;
    for (int s = 0; s < 2 * eff_d + 1; ++s) {
        res_hist[s] = ptr_b(o_resh[s]);
        ar_out[s] = need_ar_out ? ptr_b(o_arout[s]) : nullptr;
        ar_alpha[s] = cfg.enable_attn_res ? ptr_f(o_aral[s]) : nullptr;
        ar_rstd[s] = cfg.enable_attn_res ? ptr_f(o_arrs[s]) : nullptr;
        d_res_hist[s] = tr ? (d_res_hist_base + static_cast<Sz>(s) * R * W) : nullptr;
    }
    for (int l = 0; l < eff_d; ++l) {
        ln_attn_out[l] = ptr_b(o_lna[l]);
        ln_attn_rstd[l] = ptr_f(o_lnar[l]);
        qgkv[l] = ptr_b(o_qgkv[l]);
        q_norm[l] = ptr_b(o_qn[l]);
        k_norm[l] = ptr_b(o_kn[l]);
        rstd_q[l] = ptr_f(o_rq[l]);
        rstd_k[l] = ptr_f(o_rk[l]);
        attn_raw[l] = ptr_b(o_araw[l]);
        attn_gated[l] = ptr_b(o_agat[l]);
        attn_lse[l] = ptr_f(o_alse[l]);
        b_shared[l] = cfg.enable_graph_bias ? ptr_b(o_bsh[l]) : nullptr;
        ln_ffn_out[l] = ptr_b(o_lnf[l]);
        ln_ffn_rstd[l] = ptr_f(o_lnfr[l]);
        ffn_gu[l] = ptr_b(o_gu[l]);
        ffn_act[l] = ptr_b(o_act[l]);
    }
    encoded = ptr_b(o_enc);
    final_rstd = ptr_f(o_frstd);
    tiles = ptr_b(o_tiles);
    seats = ptr_b(o_seats);
    glob = ptr_b(o_glob);
    tile_prim = ptr_b(o_tprim);
    tile_edit = ptr_b(o_tedit);
    seat_proj = ptr_b(o_sproj);
    glob_proj = ptr_b(o_gproj);
    hero_seat_proj = cfg.is_v73_wire() ? ptr_b(o_hsproj) : nullptr;
    sc_hpre = ptr_b(o_shpre);
    sc_hact = ptr_b(o_shact);
    sc_mid_pre = ptr_b(o_smpre);
    sc_mid_act = ptr_b(o_smact);
    logits_raw = ptr_f(o_lraw);
    logits_out = ptr_f(o_lout);
    cand_target_logits = has_ct ? ptr_f(o_ctlog) : nullptr;
    actor_q_pub_rank4_logits = has_qpub ? ptr_f(o_qpub) : nullptr;
    q_rank4_logits = has_dq ? ptr_f(o_qrk4) : nullptr;
    q_rank4_opp_logits = has_dq_opp ? ptr_f(o_qrk4_opp) : nullptr;
    action_q4_rel = has_dq_opp ? ptr_f(o_aq4) : nullptr;
    pma_pooled = ptr_b(o_pmap);
    pma_attn_w = ptr_f(o_pmaw);
    cr_h0 = ptr_b(o_crh0);
    cr_sb1_res = ptr_b(o_sb1r);
    cr_h1 = ptr_b(o_crh1);
    cr_sb1_rstd = ptr_f(o_sb1rs);
    cr_sb2_res = ptr_b(o_sb2r);
    cr_h2 = ptr_b(o_crh2);
    cr_sb2_rstd = ptr_f(o_sb2rs);
    rank4_logits = ptr_f(o_rk4);
    hlgauss_logits = ptr_f(o_hlg);
    b1_seat_p = ptr_f(o_b1s);
    b1_tile_p = ptr_f(o_b1t);
    b1_logits = ptr_f(o_b1l);
    b1_probs = ptr_f(o_b1p);
    b2_wait_logits = ptr_f(o_b2w);
    b2_danger_logits = ptr_f(o_b2d);
    read_opp_logits = has_rd ? ptr_f(o_rd_opp) : nullptr;
    read_tile_logits = has_rd ? ptr_f(o_rd_tile) : nullptr;
    d_encoded_f32 = tr ? ptr_f(o_denc) : nullptr;
    d_tmp_w0 = ptr_b(o_dw0);
    d_tmp_w1 = tr ? ptr_b(o_dw1) : nullptr;
    d_tmp_4w = tr ? ptr_b(o_d4w) : nullptr;
    d_tmp_2f = tr ? ptr_b(o_d2f) : nullptr;
    d_tmp_f = tr ? ptr_b(o_df) : nullptr;
    d_b_shared_f32 = (tr && cfg.enable_graph_bias) ? ptr_f(o_dbsh) : nullptr;
    d_logits_f32 = tr ? ptr_f(o_dl) : nullptr;
    d_logits_raw_f32 = tr ? ptr_f(o_dlr) : nullptr;
    d_q_rank4_f32 = (tr && has_dq) ? ptr_f(o_dqrk4) : nullptr;
    d_q_rank4_opp_f32 = (tr && has_dq_opp) ? ptr_f(o_dqrk4_opp) : nullptr;
    d_sc_mid_act = tr ? ptr_b(o_dsma) : nullptr;
    d_sc_mid_pre = ptr_b(o_dsmp);
    d_sc_hact = tr ? ptr_b(o_dsha) : nullptr;
    d_tile_prim_f32 = need_b_scratch ? ptr_f(o_dtpf) : nullptr;
    d_tile_edit_f32 = tr ? ptr_f(o_dtef) : nullptr;
    d_seat_proj_f32 = tr ? ptr_f(o_dspf) : nullptr;
    d_glob_proj_f32 = tr ? ptr_f(o_dgpf) : nullptr;
    d_hero_seat_proj_f32 = (tr && cfg.is_v73_wire()) ? ptr_f(o_dhspf) : nullptr;
    d_tile_prim_bf16 = tr ? ptr_b(o_dtpb) : nullptr;
    d_tile_edit_bf16 = tr ? ptr_b(o_dteb) : nullptr;
    d_seat_proj_bf16 = tr ? ptr_b(o_dspb) : nullptr;
    d_glob_proj_bf16 = tr ? ptr_b(o_dgpb) : nullptr;
    d_hero_seat_proj_bf16 = (tr && cfg.is_v73_wire()) ? ptr_b(o_dhspb) : nullptr;
    d_cand_target_f32 = (tr && has_ct) ? ptr_f(o_dct) : nullptr;
    d_actor_q_pub_rank4_f32 = (tr && has_qpub) ? ptr_f(o_dqpub) : nullptr;
    d_read_opp_f32 = (tr && has_rd) ? ptr_f(o_drd_opp) : nullptr;
    d_read_tile_f32 = (tr && has_rd) ? ptr_f(o_drd_tile) : nullptr;
    d_tiles_bf16 = need_b_scratch ? ptr_b(o_dtib) : nullptr;
    d_seats_bf16 = tr ? ptr_b(o_dseb) : nullptr;
    d_glob_bf16 = tr ? ptr_b(o_dglb) : nullptr;
    d_rank4_f32 = tr ? ptr_f(o_drk4) : nullptr;
    d_hlgauss_f32 = tr ? ptr_f(o_dhlg) : nullptr;
    d_cr_h2 = tr ? ptr_b(o_dch2) : nullptr;
    d_cr_h1 = tr ? ptr_b(o_dch1) : nullptr;
    d_cr_sb_res = tr ? ptr_b(o_dsbr) : nullptr;
    d_cr_h0 = ptr_b(o_dch0);
    d_pma_pooled = tr ? ptr_b(o_dpmp) : nullptr;
    d_b1_logits_f32 = tr ? ptr_f(o_db1l) : nullptr;
    d_b1_seat_p_f32 = tr ? ptr_f(o_db1s) : nullptr;
    d_b1_tile_p_f32 = tr ? ptr_f(o_db1t) : nullptr;
    d_b2_wait_f32 = tr ? ptr_f(o_db2w) : nullptr;
    d_b2_danger_f32 = tr ? ptr_f(o_db2d) : nullptr;
    d_eg_tokens_2d_f32 = tr ? ptr_f(o_degs) : nullptr;
    bwd_scalar_scratch = tr ? ptr_f(o_bwd_sc) : nullptr;
}

}  // namespace hydra3::v72
