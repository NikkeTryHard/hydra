#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71 {

V71OptimState::V71OptimState(const V71PolicyParams& params) : total_numel_(params.total_numel()) {
    std::size_t muon_scratch_elems = 256U;
    for (const auto& sp : params.specs()) {
        if (sp.is_2d_muon && sp.shape.size() == 2U) {
            const std::size_t rows = sp.shape[0];
            const std::size_t cols = sp.shape[1];
            const std::size_t s_dim = std::min(rows, cols);
            const std::size_t need = 2U * rows * cols + s_dim * s_dim;
            muon_scratch_elems = std::max(muon_scratch_elems, need);
        }
    }

    ArenaPlanner p;
    const std::size_t o_grad = p.reserve<float>(total_numel_, 64U);
    const std::size_t o_m = p.reserve<float>(total_numel_, 64U);
    const std::size_t o_v = p.reserve<float>(total_numel_, 64U);
    const std::size_t o_norm = p.reserve<float>(1U, 64U);
    const std::size_t o_nf = p.reserve<std::uint32_t>(1U, 64U);
    const std::size_t o_muon = p.reserve<float>(muon_scratch_elems, 64U);

    arena_.allocate(p.total_bytes(256U));
    arena_.zero_async(nullptr);

    d_grad_ = arena_.at<float>(o_grad);
    d_m_ = arena_.at<float>(o_m);
    d_v_ = arena_.at<float>(o_v);
    d_norm_sq_ = arena_.at<float>(o_norm);
    d_nonfinite_ = arena_.at<std::uint32_t>(o_nf);
    d_muon_scratch_ = arena_.at<float>(o_muon);
}

void V71OptimState::zero_grad(cudaStream_t stream) {
    if (d_grad_ != nullptr && total_numel_ > 0U) {
        cuda_check(
            cudaMemsetAsync(d_grad_, 0, total_numel_ * sizeof(float), stream),
            "V71OptimState::zero_grad"
        );
    }
}

void V71OptimState::reset_moments(cudaStream_t stream) {
    step_ = 0U;
    if (total_numel_ > 0U) {
        if (d_m_ != nullptr) {
            cuda_check(
                cudaMemsetAsync(d_m_, 0, total_numel_ * sizeof(float), stream),
                "V71OptimState::reset_moments m"
            );
        }
        if (d_v_ != nullptr) {
            cuda_check(
                cudaMemsetAsync(d_v_, 0, total_numel_ * sizeof(float), stream),
                "V71OptimState::reset_moments v"
            );
        }
    }
    if (d_norm_sq_ != nullptr) {
        cuda_check(
            cudaMemsetAsync(d_norm_sq_, 0, sizeof(float), stream),
            "V71OptimState::reset_moments norm_sq"
        );
    }
    if (d_nonfinite_ != nullptr) {
        cuda_check(
            cudaMemsetAsync(d_nonfinite_, 0, sizeof(std::uint32_t), stream),
            "V71OptimState::reset_moments nonfinite"
        );
    }
}

V71TrainWorkspace::V71TrainWorkspace(
    V71ModelConfig cfg_in,
    int max_batch_in,
    int max_cands_in,
    PrecisionMode precision_in
)
    : cfg(cfg_in),
      precision(precision_in),
      max_batch(max_batch_in),
      max_cands(max_cands_in),
      save_gemm_acts(true) {
    cfg.validate();
    if (max_batch <= 0) {
        throw std::invalid_argument("V71TrainWorkspace max_batch must be positive");
    }
    if (max_cands < 0) {
        throw std::invalid_argument("V71TrainWorkspace max_cands must be non-negative");
    }

    const auto b = static_cast<std::size_t>(max_batch);
    const auto t = static_cast<std::size_t>(kTokenCount);
    const auto bt = b * t;
    const auto w = static_cast<std::size_t>(cfg.width);
    const auto h = static_cast<std::size_t>(cfg.heads);
    const auto f = static_cast<std::size_t>(cfg.ff);
    const auto d = static_cast<std::size_t>(cfg.depth);
    const auto q_ar = static_cast<std::size_t>(cfg.attnres_queries());
    const auto mc = static_cast<std::size_t>(max_cands);
    const auto ps = static_cast<std::size_t>(cfg.pma_seeds);
    const auto c = static_cast<std::size_t>(cfg.critic_classes);
    const auto hb = static_cast<std::size_t>(cfg.hl_gauss_bins);
    const auto r = static_cast<std::size_t>(cfg.belief_rank);
    const auto bo = static_cast<std::size_t>(cfg.b3_outcome_classes);

    const bool has_scorer = (!cfg.is_priv_critic && mc > 0U);
    const bool has_belief = (!cfg.is_priv_critic && cfg.enable_belief_heads);

    ArenaPlanner p;
    const std::size_t o_stem_pre = p.reserve<float>(bt * w, 64U);
    const std::size_t o_stem_rstd = p.reserve<float>(bt, 64U);
    const std::size_t o_vbank = p.reserve<float>(q_ar * bt * w, 64U);
    const std::size_t o_abank = p.reserve<float>(q_ar * bt * q_ar, 64U);
    const std::size_t o_rbank = p.reserve<float>(q_ar * bt * q_ar, 64U);
    const std::size_t o_enc_pre = p.reserve<float>(bt * w, 64U);
    const std::size_t o_enc_rstd = p.reserve<float>(bt, 64U);
    const std::size_t o_enc_fin = p.reserve<float>(bt * w, 64U);

    struct BlkOffs {
        std::size_t x_ai, ln_a, ln_ar, qgkv, qn, kn, qr, kr, araw, alse, agat, aout, apr;
        std::size_t x_fi, ln_f, ln_fr, ff_pre, ff_act, ff_out, fpr;
    };

    std::vector<BlkOffs> boffs(d);
    for (std::size_t l = 0U; l < d; ++l) {
        auto& o = boffs[l];
        o.x_ai = p.reserve<float>(bt * w, 64U);
        o.ln_a = p.reserve<float>(bt * w, 64U);
        o.ln_ar = p.reserve<float>(bt, 64U);
        o.qgkv = p.reserve<float>(bt * 4U * w, 64U);
        o.qn = p.reserve<float>(bt * w, 64U);
        o.kn = p.reserve<float>(bt * w, 64U);
        o.qr = p.reserve<float>(bt * h, 64U);
        o.kr = p.reserve<float>(bt * h, 64U);
        o.araw = p.reserve<float>(bt * w, 64U);
        o.alse = p.reserve<float>(b * h * t, 64U);
        o.agat = p.reserve<float>(bt * w, 64U);
        o.aout = p.reserve<float>(bt * w, 64U);
        o.apr = p.reserve<float>(bt, 64U);

        o.x_fi = p.reserve<float>(bt * w, 64U);
        o.ln_f = p.reserve<float>(bt * w, 64U);
        o.ln_fr = p.reserve<float>(bt, 64U);
        o.ff_pre = p.reserve<float>(bt * f, 64U);
        o.ff_act = p.reserve<float>(bt * f, 64U);
        o.ff_out = p.reserve<float>(bt * w, 64U);
        o.fpr = p.reserve<float>(bt, 64U);
    }

    const std::size_t o_ein = has_scorer ? p.reserve<float>(mc * 6U * w, 64U) : 0U;
    const std::size_t o_epre = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_eact = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_din = has_scorer ? p.reserve<float>(mc * 4U * w, 64U) : 0U;
    const std::size_t o_dout = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_sn0 = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_sn0r = has_scorer ? p.reserve<float>(mc, 64U) : 0U;
    const std::size_t o_sh1p = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_sh1 = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_sh1r = has_scorer ? p.reserve<float>(mc, 64U) : 0U;
    const std::size_t o_zraw = has_scorer ? p.reserve<float>(mc, 64U) : 0U;
    const std::size_t o_logits = has_scorer ? p.reserve<float>(mc, 64U) : 0U;

    const std::size_t o_pmak = p.reserve<float>(bt * w, 64U);
    const std::size_t o_pmav = p.reserve<float>(bt * w, 64U);
    const std::size_t o_pmapr = p.reserve<float>(b * h * ps * t, 64U);
    const std::size_t o_pmap = p.reserve<float>(b * ps * w, 64U);
    const std::size_t o_ch0 = p.reserve<float>(b * w, 64U);
    const std::size_t o_ch1p = p.reserve<float>(b * w, 64U);
    const std::size_t o_ch1 = p.reserve<float>(b * w, 64U);
    const std::size_t o_cres = p.reserve<float>(b * w, 64U);
    const std::size_t o_cinv = p.reserve<float>(b, 64U);
    const std::size_t o_cout = p.reserve<float>(b * w, 64U);
    const std::size_t o_v4c = p.reserve<float>(b * c, 64U);
    const std::size_t o_vhl = p.reserve<float>(b * hb, 64U);

    const std::size_t o_b1t = has_belief ? p.reserve<float>(b * 34U * r, 64U) : 0U;
    const std::size_t o_b1s = has_belief ? p.reserve<float>(b * 4U * r, 64U) : 0U;
    const std::size_t o_b1l = has_belief ? p.reserve<float>(b * 34U * 4U, 64U) : 0U;
    const std::size_t o_b2al = has_belief ? p.reserve<float>(b * 3U, 64U) : 0U;
    const std::size_t o_b2bt = has_belief ? p.reserve<float>(b * 34U * r, 64U) : 0U;
    const std::size_t o_b2bs = has_belief ? p.reserve<float>(b * 3U * r, 64U) : 0U;
    const std::size_t o_b2bl = has_belief ? p.reserve<float>(b * 3U * 34U, 64U) : 0U;
    const std::size_t o_b3in = has_belief ? p.reserve<float>(b * 2U * w, 64U) : 0U;
    const std::size_t o_b3pre = has_belief ? p.reserve<float>(b * 256U, 64U) : 0U;
    const std::size_t o_b3act = has_belief ? p.reserve<float>(b * 256U, 64U) : 0U;
    const std::size_t o_b3hl = has_belief ? p.reserve<float>(b * hb, 64U) : 0U;
    const std::size_t o_b3cls = has_belief ? p.reserve<float>(b * bo, 64U) : 0U;

    const std::size_t dx_tmp_elems = std::max(bt * w, b * 256U);
    const std::size_t dqgkv_elems =
        std::max(bt * 4U * w, has_belief ? (b * 75U * r) : std::size_t{0U});
    const std::size_t o_dvbank = p.reserve<float>(q_ar * bt * w, 64U);
    const std::size_t o_dysub = p.reserve<float>(q_ar * bt * w, 64U);
    const std::size_t o_meanda = p.reserve<float>(q_ar * bt, 64U);
    const std::size_t o_dx0 = p.reserve<float>(dx_tmp_elems, 64U);
    const std::size_t o_dx1 = p.reserve<float>(dx_tmp_elems, 64U);
    const std::size_t o_dqgkv = p.reserve<float>(dqgkv_elems, 64U);
    const std::size_t o_dqn = p.reserve<float>(bt * w, 64U);
    const std::size_t o_dkn = p.reserve<float>(bt * w, 64U);
    const std::size_t o_dff = p.reserve<float>(bt * f, 64U);
    const std::size_t o_dein = has_scorer ? p.reserve<float>(mc * 6U * w, 64U) : 0U;
    const std::size_t o_ddin = has_scorer ? p.reserve<float>(mc * 4U * w, 64U) : 0U;
    const std::size_t o_dcw0 = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_dcw1 = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_dench = p.reserve<float>(bt * w, 64U);
    const std::size_t o_dpmap = p.reserve<float>(b * ps * w, 64U);
    const std::size_t o_dcr0 = p.reserve<float>(b * w, 64U);
    const std::size_t o_dcr1 = p.reserve<float>(b * w, 64U);

    f32_arena.allocate(p.total_bytes(256U));

    stem_pre_norm = f32_arena.at<float>(o_stem_pre);
    stem_rstd = f32_arena.at<float>(o_stem_rstd);
    v_bank = f32_arena.at<float>(o_vbank);
    alpha_bank = f32_arena.at<float>(o_abank);
    rstd_bank = f32_arena.at<float>(o_rbank);
    enc_pre_final = f32_arena.at<float>(o_enc_pre);
    enc_final_rstd = f32_arena.at<float>(o_enc_rstd);
    enc_final = f32_arena.at<float>(o_enc_fin);

    blocks.resize(d);
    for (std::size_t l = 0U; l < d; ++l) {
        const auto& o = boffs[l];
        auto& ba = blocks[l];
        ba.x_attn_in = f32_arena.at<float>(o.x_ai);
        ba.ln_attn = f32_arena.at<float>(o.ln_a);
        ba.ln_attn_rstd = f32_arena.at<float>(o.ln_ar);
        ba.qgkv = f32_arena.at<float>(o.qgkv);
        ba.q_norm = f32_arena.at<float>(o.qn);
        ba.k_norm = f32_arena.at<float>(o.kn);
        ba.q_rstd = f32_arena.at<float>(o.qr);
        ba.k_rstd = f32_arena.at<float>(o.kr);
        ba.attn_raw = f32_arena.at<float>(o.araw);
        ba.attn_lse = f32_arena.at<float>(o.alse);
        ba.attn_gated = f32_arena.at<float>(o.agat);
        ba.attn_out_pre = f32_arena.at<float>(o.aout);
        ba.attn_post_rstd = f32_arena.at<float>(o.apr);
        ba.x_ff_in = f32_arena.at<float>(o.x_fi);
        ba.ln_ff = f32_arena.at<float>(o.ln_f);
        ba.ln_ff_rstd = f32_arena.at<float>(o.ln_fr);
        ba.ff_pre = f32_arena.at<float>(o.ff_pre);
        ba.ff_act = f32_arena.at<float>(o.ff_act);
        ba.ff_out_pre = f32_arena.at<float>(o.ff_out);
        ba.ff_post_rstd = f32_arena.at<float>(o.fpr);
    }

    if (has_scorer) {
        edit_in = f32_arena.at<float>(o_ein);
        edit_pre = f32_arena.at<float>(o_epre);
        edit_act = f32_arena.at<float>(o_eact);
        desc_in = f32_arena.at<float>(o_din);
        desc_out = f32_arena.at<float>(o_dout);
        score_n0 = f32_arena.at<float>(o_sn0);
        score_n0_rstd = f32_arena.at<float>(o_sn0r);
        score_h1_pre = f32_arena.at<float>(o_sh1p);
        score_h1 = f32_arena.at<float>(o_sh1);
        score_h1_rstd = f32_arena.at<float>(o_sh1r);
        z_raw = f32_arena.at<float>(o_zraw);
        logits = f32_arena.at<float>(o_logits);
        d_edit_in = f32_arena.at<float>(o_dein);
        d_desc_in = f32_arena.at<float>(o_ddin);
        d_cand_w0 = f32_arena.at<float>(o_dcw0);
        d_cand_w1 = f32_arena.at<float>(o_dcw1);
    }

    pma_k = f32_arena.at<float>(o_pmak);
    pma_v = f32_arena.at<float>(o_pmav);
    pma_probs = f32_arena.at<float>(o_pmapr);
    pma_pool = f32_arena.at<float>(o_pmap);
    critic_h0 = f32_arena.at<float>(o_ch0);
    critic_h1_pre = f32_arena.at<float>(o_ch1p);
    critic_h1 = f32_arena.at<float>(o_ch1);
    critic_res = f32_arena.at<float>(o_cres);
    critic_inv_norm = f32_arena.at<float>(o_cinv);
    critic_out = f32_arena.at<float>(o_cout);
    value_4c = f32_arena.at<float>(o_v4c);
    value_hl = f32_arena.at<float>(o_vhl);

    if (has_belief) {
        b1_tile = f32_arena.at<float>(o_b1t);
        b1_seat = f32_arena.at<float>(o_b1s);
        b1_logits = f32_arena.at<float>(o_b1l);
        b2a_logits = f32_arena.at<float>(o_b2al);
        b2b_tile = f32_arena.at<float>(o_b2bt);
        b2b_seat = f32_arena.at<float>(o_b2bs);
        b2b_logits = f32_arena.at<float>(o_b2bl);
        b3_in = f32_arena.at<float>(o_b3in);
        b3_pre = f32_arena.at<float>(o_b3pre);
        b3_act = f32_arena.at<float>(o_b3act);
        b3_hl_logits = f32_arena.at<float>(o_b3hl);
        b3_cls_logits = f32_arena.at<float>(o_b3cls);
    }

    dv_bank = f32_arena.at<float>(o_dvbank);
    dy_sub_bank = f32_arena.at<float>(o_dysub);
    mean_da_bank = f32_arena.at<float>(o_meanda);
    dx_tmp0 = f32_arena.at<float>(o_dx0);
    dx_tmp1 = f32_arena.at<float>(o_dx1);
    dqgkv = f32_arena.at<float>(o_dqgkv);
    dq_norm = f32_arena.at<float>(o_dqn);
    dk_norm = f32_arena.at<float>(o_dkn);
    dff_tmp = f32_arena.at<float>(o_dff);
    d_enc_h = f32_arena.at<float>(o_dench);
    d_pma_pool = f32_arena.at<float>(o_dpmap);
    d_critic_w0 = f32_arena.at<float>(o_dcr0);
    d_critic_w1 = f32_arena.at<float>(o_dcr1);

    if (precision == PrecisionMode::Bf16Sr) {
        const auto tw = static_cast<std::size_t>(cfg.token_width);
        const std::size_t need_a = std::max(bt * std::max(4U * w, f), has_scorer ? (mc * w) : 0U);
        const std::size_t need_b =
            std::max(bt * std::max({tw, w, f}), has_scorer ? (mc * 6U * w) : 0U);
        const bool is_g4 = hydra3::query_device_profile().is_g4;
        ArenaPlanner bp;
        const std::size_t o_ba = bp.reserve<__nv_bfloat16>(need_a, 64U);
        const std::size_t o_bb = bp.reserve<__nv_bfloat16>(need_b, 64U);

        struct BlkBfOffs {
            std::size_t ln_a = 0U, agat = 0U, ln_f = 0U, ff_act = 0U;
            std::size_t qgkv = 0U, qn = 0U, kn = 0U, araw = 0U, aout = 0U, ff_pre = 0U, ff_out = 0U;
            std::size_t x_ai = 0U, x_fi = 0U;
        };

        std::size_t o_dy_alt = 0U, o_vbf = 0U, o_dybf = 0U;
        std::size_t o_arc = 0U, o_arc_alt = 0U, o_enc_pre_bf = 0U;
        std::size_t o_dx0_bf = 0U, o_dff_bf = 0U, o_dx1_bf = 0U;
        std::vector<BlkBfOffs> bbf_offs;
        if (is_g4) {
            o_dy_alt = bp.reserve<__nv_bfloat16>(need_a, 64U);
            o_vbf = bp.reserve<__nv_bfloat16>(q_ar * bt * w, 64U);
            o_dybf = bp.reserve<__nv_bfloat16>(q_ar * bt * w, 64U);
            o_arc = bp.reserve<__nv_bfloat16>(q_ar * bt, 64U);
            o_arc_alt = bp.reserve<__nv_bfloat16>(q_ar * bt, 64U);
            o_enc_pre_bf = bp.reserve<__nv_bfloat16>(bt * w, 64U);
            o_dx0_bf = bp.reserve<__nv_bfloat16>(bt * w, 64U);
            o_dff_bf = bp.reserve<__nv_bfloat16>(bt * f, 64U);
            o_dx1_bf = bp.reserve<__nv_bfloat16>(bt * w, 64U);
            bbf_offs.resize(d);
            for (std::size_t l = 0U; l < d; ++l) {
                auto& bfo = bbf_offs[l];
                bfo.ln_a = bp.reserve<__nv_bfloat16>(bt * w, 64U);
                bfo.agat = bp.reserve<__nv_bfloat16>(bt * w, 64U);
                bfo.ln_f = bp.reserve<__nv_bfloat16>(bt * w, 64U);
                bfo.ff_act = bp.reserve<__nv_bfloat16>(bt * f, 64U);
                bfo.qgkv = bp.reserve<__nv_bfloat16>(bt * 4U * w, 64U);
                bfo.qn = bp.reserve<__nv_bfloat16>(bt * w, 64U);
                bfo.kn = bp.reserve<__nv_bfloat16>(bt * w, 64U);
                bfo.araw = bp.reserve<__nv_bfloat16>(bt * w, 64U);
                bfo.aout = bp.reserve<__nv_bfloat16>(bt * w, 64U);
                bfo.ff_pre = bp.reserve<__nv_bfloat16>(bt * f, 64U);
                bfo.ff_out = bp.reserve<__nv_bfloat16>(bt * w, 64U);
                bfo.x_ai = bp.reserve<__nv_bfloat16>(bt * w, 64U);
                bfo.x_fi = bp.reserve<__nv_bfloat16>(bt * w, 64U);
            }
        }
        bf16_arena.allocate(bp.total_bytes(256U));
        bf16_a = bf16_arena.at<__nv_bfloat16>(o_ba);
        bf16_b = bf16_arena.at<__nv_bfloat16>(o_bb);
        if (is_g4) {
            bf16_dy_alt = bf16_arena.at<__nv_bfloat16>(o_dy_alt);
            v_bank_bf16 = bf16_arena.at<__nv_bfloat16>(o_vbf);
            dy_sub_bank_bf16 = bf16_arena.at<__nv_bfloat16>(o_dybf);
            ar_coeff_bf16 = bf16_arena.at<__nv_bfloat16>(o_arc);
            ar_coeff_bf16_alt = bf16_arena.at<__nv_bfloat16>(o_arc_alt);
            enc_pre_final_bf16 = bf16_arena.at<__nv_bfloat16>(o_enc_pre_bf);
            dx_tmp0_bf16 = bf16_arena.at<__nv_bfloat16>(o_dx0_bf);
            dff_tmp_bf16 = bf16_arena.at<__nv_bfloat16>(o_dff_bf);
            dx_tmp1_bf16 = bf16_arena.at<__nv_bfloat16>(o_dx1_bf);
            for (std::size_t l = 0U; l < d; ++l) {
                const auto& bfo = bbf_offs[l];
                auto& ba = blocks[l];
                ba.ln_attn_bf16 = bf16_arena.at<__nv_bfloat16>(bfo.ln_a);
                ba.attn_gated_bf16 = bf16_arena.at<__nv_bfloat16>(bfo.agat);
                ba.ln_ff_bf16 = bf16_arena.at<__nv_bfloat16>(bfo.ln_f);
                ba.ff_act_bf16 = bf16_arena.at<__nv_bfloat16>(bfo.ff_act);
                ba.qgkv_bf16 = bf16_arena.at<__nv_bfloat16>(bfo.qgkv);
                ba.q_norm_bf16 = bf16_arena.at<__nv_bfloat16>(bfo.qn);
                ba.k_norm_bf16 = bf16_arena.at<__nv_bfloat16>(bfo.kn);
                ba.attn_raw_bf16 = bf16_arena.at<__nv_bfloat16>(bfo.araw);
                ba.attn_out_pre_bf16 = bf16_arena.at<__nv_bfloat16>(bfo.aout);
                ba.ff_pre_bf16 = bf16_arena.at<__nv_bfloat16>(bfo.ff_pre);
                ba.ff_out_pre_bf16 = bf16_arena.at<__nv_bfloat16>(bfo.ff_out);
                ba.x_attn_in_bf16 = bf16_arena.at<__nv_bfloat16>(bfo.x_ai);
                ba.x_ff_in_bf16 = bf16_arena.at<__nv_bfloat16>(bfo.x_fi);
            }
        }
    } else {
        bf16_a = nullptr;
        bf16_b = nullptr;
    }
}

void V71PolicyTrainer::release_aux_resources() noexcept {
    for (int i = 0; i < 4; ++i) {
        if (ev_dw_free_[i] != nullptr) {
            (void)cudaEventDestroy(ev_dw_free_[i]);
            ev_dw_free_[i] = nullptr;
        }
        if (ev_dy_ready_[i] != nullptr) {
            (void)cudaEventDestroy(ev_dy_ready_[i]);
            ev_dy_ready_[i] = nullptr;
        }
    }
    if (aux_stream_ != nullptr) {
        (void)cudaStreamDestroy(aux_stream_);
        aux_stream_ = nullptr;
    }
    aux_cublas_.reset();
}

V71PolicyTrainer::V71PolicyTrainer(std::size_t cublas_ws_bytes, bool allow_inplace_reduction)
    : cublas_(cublas_ws_bytes, allow_inplace_reduction) {
    if (!hydra3::query_device_profile().is_g4) {
        return;
    }
    try {
        const std::size_t aux_ws =
            std::min<std::size_t>(cublas_ws_bytes, std::size_t{64U} * 1024U * 1024U);
        aux_cublas_ = std::make_unique<CublasLtContext>(aux_ws, allow_inplace_reduction);
        int least_pri = 0;
        int greatest_pri = 0;
        cuda_check(
            cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri),
            "V71PolicyTrainer stream priority range"
        );
        (void)least_pri;
        cuda_check(
            cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, greatest_pri),
            "V71PolicyTrainer create aux_stream"
        );
        for (int i = 0; i < 4; ++i) {
            cuda_check(
                cudaEventCreateWithFlags(&ev_dy_ready_[i], cudaEventDisableTiming),
                "V71PolicyTrainer create ev_dy_ready"
            );
            cuda_check(
                cudaEventCreateWithFlags(&ev_dw_free_[i], cudaEventDisableTiming),
                "V71PolicyTrainer create ev_dw_free"
            );
        }
    } catch (...) {
        release_aux_resources();
        throw;
    }
}

V71PolicyTrainer::~V71PolicyTrainer() {
    release_aux_resources();
}

namespace detail {

namespace {

constexpr int kAuxThreads = 256;
constexpr unsigned int kMaxAuxBlocks = 1024U;

__global__ void __launch_bounds__(kAuxThreads, 4) v71_scatter_add_token_slice_kernel(
    const float* __restrict__ d_slice,
    float* __restrict__ d_enc_h,
    int batch,
    int start_tok,
    int count,
    int width
) {
    const std::size_t w_sz = static_cast<std::size_t>(width);
    const std::size_t cnt_sz = static_cast<std::size_t>(count);
    const std::size_t total = static_cast<std::size_t>(batch) * cnt_sz * w_sz;
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = tid; i < total; i += stride) {
        const std::size_t col = i % w_sz;
        const std::size_t bt = i / w_sz;
        const std::size_t b = bt / cnt_sz;
        const std::size_t t = bt - b * cnt_sz;
        const std::size_t dst =
            (b * static_cast<std::size_t>(kTokenCount) + static_cast<std::size_t>(start_tok) + t) *
                w_sz +
            col;
        d_enc_h[dst] += d_slice[i];
    }
}

__global__ void __launch_bounds__(kAuxThreads, 4) v71_scatter_add_b3_pair_kernel(
    const float* __restrict__ d_b3_in,
    float* __restrict__ d_enc_h,
    int batch,
    int width
) {
    const std::size_t w_sz = static_cast<std::size_t>(width);
    const std::size_t two_w = 2U * w_sz;
    const std::size_t total = static_cast<std::size_t>(batch) * two_w;
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = tid; i < total; i += stride) {
        const std::size_t b = i / two_w;
        const std::size_t off = i - b * two_w;
        const std::size_t tok = (off < w_sz) ? static_cast<std::size_t>(kSelfSeatToken)
                                             : static_cast<std::size_t>(kMatchToken);
        const std::size_t col = (off < w_sz) ? off : (off - w_sz);
        d_enc_h[(b * static_cast<std::size_t>(kTokenCount) + tok) * w_sz + col] += d_b3_in[i];
    }
}

[[nodiscard]] unsigned int aux_grid(std::size_t total) noexcept {
    const std::size_t need = (total + static_cast<std::size_t>(kAuxThreads) - 1U) /
        static_cast<std::size_t>(kAuxThreads);
    return static_cast<unsigned int>(std::min<std::size_t>(need, kMaxAuxBlocks));
}

}  // namespace

void v71_scatter_add_token_slice(
    const float* d_slice,
    float* d_enc_h,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t s
) {
    if (batch <= 0 || count <= 0 || width <= 0) {
        return;
    }
    const std::size_t total = static_cast<std::size_t>(batch) * static_cast<std::size_t>(count) *
        static_cast<std::size_t>(width);
    v71_scatter_add_token_slice_kernel<<<aux_grid(total), kAuxThreads, 0U, s>>>(
        d_slice,
        d_enc_h,
        batch,
        start_tok,
        count,
        width
    );
}

void v71_scatter_add_b3_pair(
    const float* d_b3_in,
    float* d_enc_h,
    int batch,
    int width,
    cudaStream_t s
) {
    if (batch <= 0 || width <= 0) {
        return;
    }
    const std::size_t total =
        static_cast<std::size_t>(batch) * 2U * static_cast<std::size_t>(width);
    v71_scatter_add_b3_pair_kernel<<<aux_grid(total), kAuxThreads, 0U, s>>>(
        d_b3_in,
        d_enc_h,
        batch,
        width
    );
}

}  // namespace detail

}  // namespace hydra3::v71
