#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "detail/v71_trainer_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/arch/h100_opt.cuh"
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

    // Build merged piecewise-constant (wd_mode, lr_group) span table matching V71PolicyParams.
    std::vector<kernels::AdamWMetaSpan> h_spans;
    bool spans_valid = (total_numel_ > 0U) &&
        (total_numel_ <= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()));
    std::size_t span_cursor = 0U;
    if (spans_valid) {
        for (const auto& sp : params.specs()) {
            if (sp.numel == 0U) {
                continue;
            }
            if (sp.offset_elems != span_cursor) {
                spans_valid = false;
                break;
            }
            span_cursor += sp.numel;
            const std::uint8_t wd_val = sp.wd_mode;
            const auto lr_val = static_cast<std::uint8_t>(sp.lr_group);
            const auto end_u32 = static_cast<std::uint32_t>(span_cursor);
            if (!h_spans.empty() && h_spans.back().wd_mode == wd_val &&
                h_spans.back().lr_group == lr_val) {
                h_spans.back().end_elem = end_u32;
            } else {
                h_spans.push_back(kernels::AdamWMetaSpan{end_u32, wd_val, lr_val, 0U});
            }
        }
        if (span_cursor != total_numel_ || h_spans.empty() || h_spans.size() > 256U) {
            spans_valid = false;
        }
    }

    // Build merged non-GEMM grad spans excluding the 32 encoder block 2D weights
    // (blocks[l].{qgkv_w, attn_out_w, ff0_w, ff2_w}), which overwrite with beta = 0.0F.
    const V71ParamIds& ids = params.ids();
    std::vector<bool> skip_zero(params.specs().size(), false);
    auto mark_skip = [&](int id) noexcept {
        if (id >= 0 && static_cast<std::size_t>(id) < skip_zero.size()) {
            skip_zero[static_cast<std::size_t>(id)] = true;
        }
    };
    for (const auto& blk : ids.blocks) {
        mark_skip(blk.qgkv_w);
        mark_skip(blk.attn_out_w);
        mark_skip(blk.ff0_w);
        mark_skip(blk.ff2_w);
    }
    non_gemm_grad_spans_.clear();
    for (std::size_t i = 0U; i < params.specs().size(); ++i) {
        if (skip_zero[i]) {
            continue;
        }
        const auto& sp = params.specs()[i];
        if (sp.numel == 0U) {
            continue;
        }
        if (!non_gemm_grad_spans_.empty() &&
            (non_gemm_grad_spans_.back().first + non_gemm_grad_spans_.back().second) ==
                sp.offset_elems) {
            non_gemm_grad_spans_.back().second += sp.numel;
        } else {
            non_gemm_grad_spans_.emplace_back(sp.offset_elems, sp.numel);
        }
    }

    ArenaPlanner p;
    const std::size_t o_grad = p.reserve<float>(total_numel_, 64U);
    const std::size_t o_m = p.reserve<float>(total_numel_, 64U);
    const std::size_t o_v = p.reserve<float>(total_numel_, 64U);
    const std::size_t o_norm = p.reserve<float>(1U, 64U);
    const std::size_t o_nf = p.reserve<std::uint32_t>(1U, 64U);
    const std::size_t o_muon = p.reserve<float>(muon_scratch_elems, 64U);
    const std::size_t o_meta =
        spans_valid ? p.reserve<kernels::AdamWMetaSpan>(h_spans.size(), 64U) : 0U;

    arena_.allocate(p.total_bytes(256U));
    arena_.zero_async(nullptr);

    d_grad_ = arena_.at<float>(o_grad);
    d_m_ = arena_.at<float>(o_m);
    d_v_ = arena_.at<float>(o_v);
    d_norm_sq_ = arena_.at<float>(o_norm);
    d_nonfinite_ = arena_.at<std::uint32_t>(o_nf);
    d_muon_scratch_ = arena_.at<float>(o_muon);
    if (spans_valid) {
        d_meta_spans_ = arena_.at<kernels::AdamWMetaSpan>(o_meta);
        num_meta_spans_ = static_cast<int>(h_spans.size());
        cuda_check(
            cudaMemcpy(
                d_meta_spans_,
                h_spans.data(),
                h_spans.size() * sizeof(kernels::AdamWMetaSpan),
                cudaMemcpyHostToDevice
            ),
            "V71OptimState copy meta_spans"
        );
    }
}

void V71OptimState::zero_grad(cudaStream_t stream) {
    if (d_grad_ != nullptr && total_numel_ > 0U) {
        cuda_check(
            cudaMemsetAsync(d_grad_, 0, total_numel_ * sizeof(float), stream),
            "V71OptimState::zero_grad"
        );
    }
}

void V71OptimState::zero_grad_non_gemm(cudaStream_t stream) {
    if (d_grad_ == nullptr || total_numel_ == 0U) {
        return;
    }
    if (non_gemm_grad_spans_.empty()) {
        zero_grad(stream);
        return;
    }
    for (const auto& [off, count] : non_gemm_grad_spans_) {
        if (count > 0U) {
            cuda_check(
                cudaMemsetAsync(d_grad_ + off, 0, count * sizeof(float), stream),
                "V71OptimState::zero_grad_non_gemm"
            );
        }
    }
}

void V71OptimState::reset_moments(cudaStream_t stream) {
    step_ = 0U;
    auto zero_buf = [&](void* ptr, std::size_t bytes, const char* tag) {
        if (ptr != nullptr && bytes > 0U) {
            cuda_check(cudaMemsetAsync(ptr, 0, bytes, stream), tag);
        }
    };
    zero_buf(d_m_, total_numel_ * sizeof(float), "V71OptimState::reset_moments m");
    zero_buf(d_v_, total_numel_ * sizeof(float), "V71OptimState::reset_moments v");
    zero_buf(d_norm_sq_, sizeof(float), "V71OptimState::reset_moments norm_sq");
    zero_buf(d_nonfinite_, sizeof(std::uint32_t), "V71OptimState::reset_moments nonfinite");
}

V71TrainWorkspace::V71TrainWorkspace(
    V71ModelConfig cfg_in,
    int max_batch_in,
    int max_cands_in,
    PrecisionMode precision_in,
    bool force_crit_compact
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
    const hydra3::DeviceProfile& dev_prof = hydra3::query_device_profile();
    const bool alloc_crit_compact = dev_prof.is_h100 || force_crit_compact;
    crit_compact_cap =
        alloc_crit_compact ? ((max_batch_in >= 128) ? (max_batch_in / 2) : max_batch_in) : 0;
    const auto cc = static_cast<std::size_t>(crit_compact_cap);

    ArenaPlanner p;
    auto res_f = [&](std::size_t n) {
        return p.reserve<float>(n, 64U);
    };
    const std::size_t o_stem_pre = res_f(bt * w), o_stem_rstd = res_f(bt);
    const std::size_t o_vbank = res_f(q_ar * bt * w), o_abank = res_f(q_ar * bt * q_ar);
    const std::size_t o_rbank = res_f(q_ar * bt * q_ar), o_enc_pre = res_f(bt * w);
    const std::size_t o_enc_rstd = res_f(bt), o_enc_fin = res_f(bt * w);

    struct BlkOffs {
        std::size_t x_ai, ln_a, ln_ar, qgkv, qn, kn, qr, kr, araw, alse, agat, aout, apr;
        std::size_t x_fi, ln_f, ln_fr, ff_pre, ff_act, ff_out, fpr;
    };

    std::vector<BlkOffs> boffs(d);
    for (std::size_t l = 0U; l < d; ++l) {
        auto& o = boffs[l];
        o.x_ai = res_f(bt * w);
        o.ln_a = res_f(bt * w);
        o.ln_ar = res_f(bt);
        o.qgkv = res_f(bt * 4U * w);
        o.qn = res_f(bt * w);
        o.kn = res_f(bt * w);
        o.qr = res_f(bt * h);
        o.kr = res_f(bt * h);
        o.araw = res_f(bt * w);
        o.alse = res_f(b * h * t);
        o.agat = res_f(bt * w);
        o.aout = res_f(bt * w);
        o.apr = res_f(bt);
        o.x_fi = res_f(bt * w);
        o.ln_f = res_f(bt * w);
        o.ln_fr = res_f(bt);
        o.ff_pre = res_f(bt * f);
        o.ff_act = res_f(bt * f);
        o.ff_out = res_f(bt * w);
        o.fpr = res_f(bt);
    }

    const std::size_t o_ein = has_scorer ? res_f(mc * 6U * w) : 0U;
    const std::size_t o_epre = has_scorer ? res_f(mc * w) : 0U;
    const std::size_t o_eact = has_scorer ? res_f(mc * w) : 0U;
    const std::size_t o_din = has_scorer ? res_f(mc * 4U * w) : 0U;
    const std::size_t o_dout = has_scorer ? res_f(mc * w) : 0U;
    const std::size_t o_sn0 = has_scorer ? res_f(mc * w) : 0U;
    const std::size_t o_sn0r = has_scorer ? res_f(mc) : 0U;
    const std::size_t o_sh1p = has_scorer ? res_f(mc * w) : 0U;
    const std::size_t o_sh1 = has_scorer ? res_f(mc * w) : 0U;
    const std::size_t o_sh1r = has_scorer ? res_f(mc) : 0U;
    const std::size_t o_zraw = has_scorer ? res_f(mc) : 0U;
    const std::size_t o_logits = has_scorer ? res_f(mc) : 0U;

    const std::size_t o_pmak = res_f(bt * w), o_pmav = res_f(bt * w);
    const std::size_t o_pmapr = res_f(b * h * ps * t), o_pmap = res_f(b * ps * w);
    const std::size_t o_ch0 = res_f(b * w), o_ch1p = res_f(b * w), o_ch1 = res_f(b * w);
    const std::size_t o_cres = res_f(b * w), o_cinv = res_f(b), o_cout = res_f(b * w);
    const std::size_t o_v4c = res_f(b * c), o_vhl = res_f(b * hb);

    const std::size_t o_b1t = has_belief ? res_f(b * 34U * r) : 0U;
    const std::size_t o_b1s = has_belief ? res_f(b * 4U * r) : 0U;
    const std::size_t o_b1l = has_belief ? res_f(b * 34U * 4U) : 0U;
    const std::size_t o_b2al = has_belief ? res_f(b * 3U) : 0U;
    const std::size_t o_b2bt = has_belief ? res_f(b * 34U * r) : 0U;
    const std::size_t o_b2bs = has_belief ? res_f(b * 3U * r) : 0U;
    const std::size_t o_b2bl = has_belief ? res_f(b * 3U * 34U) : 0U;
    const std::size_t o_b3in = has_belief ? res_f(b * 2U * w) : 0U;
    const std::size_t o_b3pre = has_belief ? res_f(b * 256U) : 0U;
    const std::size_t o_b3act = has_belief ? res_f(b * 256U) : 0U;
    const std::size_t o_b3hl = has_belief ? res_f(b * hb) : 0U;
    const std::size_t o_b3cls = has_belief ? res_f(b * bo) : 0U;

    const std::size_t dx_tmp_elems = std::max(bt * w, b * 256U);
    const std::size_t dqgkv_elems =
        std::max(bt * 4U * w, has_belief ? (b * 75U * r) : std::size_t{0U});
    const std::size_t o_dvbank = res_f(q_ar * bt * w), o_dysub = res_f(q_ar * bt * w);
    const std::size_t o_meanda = res_f(q_ar * bt), o_dx0 = res_f(dx_tmp_elems);
    const std::size_t o_dx1 = res_f(dx_tmp_elems), o_dqgkv = res_f(dqgkv_elems);
    const std::size_t o_dqn = res_f(bt * w), o_dkn = res_f(bt * w), o_dff = res_f(bt * f);
    const std::size_t o_dein = has_scorer ? res_f(mc * 6U * w) : 0U;
    const std::size_t o_ddin = has_scorer ? res_f(mc * 4U * w) : 0U;
    const std::size_t o_dcw0 = has_scorer ? res_f(mc * w) : 0U;
    const std::size_t o_dcw1 = has_scorer ? res_f(mc * w) : 0U;
    const std::size_t o_dench = res_f(bt * w), o_dpmap = res_f(b * ps * w);
    const std::size_t o_dcr0 = res_f(b * w), o_dcr1 = res_f(b * w);
    const std::size_t o_enc_cc = (crit_compact_cap > 0) ? res_f(cc * t * w) : 0U;
    const std::size_t o_denc_cc = (crit_compact_cap > 0) ? res_f(cc * t * w) : 0U;
    const std::size_t o_v4_cc = (crit_compact_cap > 0) ? res_f(cc * c) : 0U;
    const std::size_t o_dv4_cc = (crit_compact_cap > 0) ? res_f(cc * c) : 0U;
    const std::size_t attn_ctr_elems = std::max<std::size_t>(16U, 2U * h);
    const std::size_t o_attn_ctr = p.reserve<std::uint32_t>(attn_ctr_elems, 64U);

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
    if (crit_compact_cap > 0) {
        enc_crit_compact = f32_arena.at<float>(o_enc_cc);
        d_enc_crit_compact = f32_arena.at<float>(o_denc_cc);
        value_4c_compact = f32_arena.at<float>(o_v4_cc);
        d_val4_compact = f32_arena.at<float>(o_dv4_cc);
    }
    attn_work_ctr = f32_arena.at<std::uint32_t>(o_attn_ctr);
    cuda_check(
        cudaMemset(attn_work_ctr, 0, attn_ctr_elems * sizeof(std::uint32_t)),
        "V71TrainWorkspace zero attn_work_ctr"
    );

    if (precision == PrecisionMode::Bf16Sr) {
        const auto tw = static_cast<std::size_t>(cfg.token_width);
        const std::size_t need_a = std::max(bt * std::max(4U * w, f), has_scorer ? (mc * w) : 0U);
        const std::size_t need_b =
            std::max(bt * std::max({tw, w, f}), has_scorer ? (mc * 6U * w) : 0U);
        const bool is_g4 = dev_prof.is_g4;
        ArenaPlanner bp;
        auto res_bf = [&](std::size_t n) {
            return bp.reserve<__nv_bfloat16>(n, 64U);
        };
        const std::size_t o_ba = res_bf(need_a);
        const std::size_t o_bb = res_bf(need_b);

        struct BlkBfOffs {
            std::size_t ln_a = 0U, agat = 0U, ln_f = 0U, ff_act = 0U;
            std::size_t qgkv = 0U, qn = 0U, kn = 0U, araw = 0U, aout = 0U, ff_pre = 0U, ff_out = 0U;
            std::size_t x_ai = 0U, x_fi = 0U;
        };

        std::size_t o_dy_alt = 0U, o_vbf = 0U, o_dybf = 0U;
        std::size_t o_arc = 0U, o_arc_alt = 0U, o_enc_pre_bf = 0U;
        std::size_t o_dx0_bf = 0U, o_dff_bf = 0U, o_dx1_bf = 0U;
        std::size_t o_dqn_bf = 0U, o_dkn_bf = 0U;
        std::size_t o_ein_bf = 0U, o_din_bf = 0U, o_eact_bf = 0U, o_sn0_bf = 0U;
        std::vector<BlkBfOffs> bbf_offs;
        if (is_g4) {
            o_dy_alt = res_bf(need_a);
            o_vbf = res_bf(q_ar * bt * w);
            o_dybf = res_bf(q_ar * bt * w);
            o_arc = res_bf(q_ar * bt);
            o_arc_alt = res_bf(q_ar * bt);
            o_enc_pre_bf = res_bf(bt * w);
            o_dx0_bf = res_bf(bt * w);
            o_dff_bf = res_bf(bt * f);
            o_dx1_bf = res_bf(bt * w);
            o_dqn_bf = res_bf(bt * w);
            o_dkn_bf = res_bf(bt * w);
            if (has_scorer) {
                o_ein_bf = res_bf(mc * 6U * w);
                o_din_bf = res_bf(mc * 4U * w);
                o_eact_bf = res_bf(mc * w);
                o_sn0_bf = res_bf(mc * w);
            }
            bbf_offs.resize(d);
            for (std::size_t l = 0U; l < d; ++l) {
                auto& bfo = bbf_offs[l];
                bfo.ln_a = res_bf(bt * w);
                bfo.agat = res_bf(bt * w);
                bfo.ln_f = res_bf(bt * w);
                bfo.ff_act = res_bf(bt * f);
                bfo.qgkv = res_bf(bt * 4U * w);
                bfo.qn = res_bf(bt * w);
                bfo.kn = res_bf(bt * w);
                bfo.araw = res_bf(bt * w);
                bfo.aout = res_bf(bt * w);
                bfo.ff_pre = res_bf(bt * f);
                bfo.ff_out = res_bf(bt * w);
                bfo.x_ai = res_bf(bt * w);
                bfo.x_fi = res_bf(bt * w);
            }
        }
        bf16_arena.allocate(bp.total_bytes(256U));
        auto at_bf = [&](std::size_t off) noexcept {
            return bf16_arena.at<__nv_bfloat16>(off);
        };
        bf16_a = at_bf(o_ba);
        bf16_b = at_bf(o_bb);
        if (is_g4) {
            bf16_dy_alt = at_bf(o_dy_alt);
            v_bank_bf16 = at_bf(o_vbf);
            dy_sub_bank_bf16 = at_bf(o_dybf);
            ar_coeff_bf16 = at_bf(o_arc);
            ar_coeff_bf16_alt = at_bf(o_arc_alt);
            enc_pre_final_bf16 = at_bf(o_enc_pre_bf);
            dx_tmp0_bf16 = at_bf(o_dx0_bf);
            dff_tmp_bf16 = at_bf(o_dff_bf);
            dx_tmp1_bf16 = at_bf(o_dx1_bf);
            dq_norm_bf16 = at_bf(o_dqn_bf);
            dk_norm_bf16 = at_bf(o_dkn_bf);
            if (has_scorer) {
                edit_in_bf16 = at_bf(o_ein_bf);
                desc_in_bf16 = at_bf(o_din_bf);
                edit_act_bf16 = at_bf(o_eact_bf);
                score_n0_bf16 = at_bf(o_sn0_bf);
            }
            for (std::size_t l = 0U; l < d; ++l) {
                const auto& bfo = bbf_offs[l];
                auto& ba = blocks[l];
                ba.ln_attn_bf16 = at_bf(bfo.ln_a);
                ba.attn_gated_bf16 = at_bf(bfo.agat);
                ba.ln_ff_bf16 = at_bf(bfo.ln_f);
                ba.ff_act_bf16 = at_bf(bfo.ff_act);
                ba.qgkv_bf16 = at_bf(bfo.qgkv);
                ba.q_norm_bf16 = at_bf(bfo.qn);
                ba.k_norm_bf16 = at_bf(bfo.kn);
                ba.attn_raw_bf16 = at_bf(bfo.araw);
                ba.attn_out_pre_bf16 = at_bf(bfo.aout);
                ba.ff_pre_bf16 = at_bf(bfo.ff_pre);
                ba.ff_out_pre_bf16 = at_bf(bfo.ff_out);
                ba.x_attn_in_bf16 = at_bf(bfo.x_ai);
                ba.x_ff_in_bf16 = at_bf(bfo.x_fi);
            }
        }
    } else {
        bf16_a = nullptr;
        bf16_b = nullptr;
    }
}

void V71PolicyTrainer::release_aux_resources() noexcept {
    if (aux_stream_ != nullptr) {
        (void)cudaStreamSynchronize(aux_stream_);
    }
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
    : cublas_(cublas_ws_bytes, allow_inplace_reduction),
      allow_inplace_reduction_(allow_inplace_reduction) {
    if (!hydra3::query_device_profile().is_g4) {
        return;
    }
    try {
        const std::size_t aux_ws =
            std::min<std::size_t>(cublas_ws_bytes, std::size_t{64U} * 1024U * 1024U);
        aux_cublas_ = std::make_unique<CublasLtContext>(aux_ws, allow_inplace_reduction_);
        int least_pri = 0;
        int greatest_pri = 0;
        cuda_check(
            cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri),
            "V71PolicyTrainer stream priority range"
        );
        const int aux_pri = aux_train_stream_priority(least_pri, greatest_pri);
        cuda_check(
            cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, aux_pri),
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

template <bool kVec4>
__device__ __forceinline__ void add_elem(
    const float* __restrict__ src,
    float* __restrict__ dst,
    std::size_t si,
    std::size_t di
) {
    if constexpr (kVec4) {
        const float4 a = reinterpret_cast<const float4*>(src)[si];
        auto* d4 = reinterpret_cast<float4*>(dst);
        float4 v = d4[di];
        v.x += a.x;
        v.y += a.y;
        v.z += a.z;
        v.w += a.w;
        d4[di] = v;
    } else {
        dst[di] += src[si];
    }
}

template <bool kVec4>
__global__ void __launch_bounds__(kAuxThreads, 4) v71_scatter_add_token_slice_kernel(
    const float* __restrict__ d_slice,
    float* __restrict__ d_enc_h,
    int batch,
    int start_tok,
    int count,
    int width
) {
    const auto w_sz = static_cast<std::size_t>(kVec4 ? (width >> 2) : width);
    const auto cnt_sz = static_cast<std::size_t>(count);
    const std::size_t total = static_cast<std::size_t>(batch) * cnt_sz * w_sz;
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = tid; i < total; i += stride) {
        const std::size_t col = i % w_sz, bt = i / w_sz, b = bt / cnt_sz, t = bt - b * cnt_sz;
        const std::size_t dst =
            (b * static_cast<std::size_t>(kTokenCount) + static_cast<std::size_t>(start_tok) + t) *
                w_sz +
            col;
        add_elem<kVec4>(d_slice, d_enc_h, i, dst);
    }
}

template <bool kVec4>
__global__ void __launch_bounds__(kAuxThreads, 4) v71_scatter_add_b3_pair_kernel(
    const float* __restrict__ d_b3_in,
    float* __restrict__ d_enc_h,
    int batch,
    int width
) {
    const auto w_sz = static_cast<std::size_t>(kVec4 ? (width >> 2) : width);
    const std::size_t two_w = 2U * w_sz;
    const std::size_t total = static_cast<std::size_t>(batch) * two_w;
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = tid; i < total; i += stride) {
        const std::size_t b = i / two_w, off = i - b * two_w;
        const std::size_t tok = (off < w_sz) ? static_cast<std::size_t>(kSelfSeatToken)
                                             : static_cast<std::size_t>(kMatchToken);
        const std::size_t col = (off < w_sz) ? off : (off - w_sz);
        add_elem<kVec4>(
            d_b3_in,
            d_enc_h,
            i,
            (b * static_cast<std::size_t>(kTokenCount) + tok) * w_sz + col
        );
    }
}

[[nodiscard]] bool vec4_ok(const void* a, const void* b, int width) noexcept {
    const auto pa = reinterpret_cast<std::uintptr_t>(a), pb = reinterpret_cast<std::uintptr_t>(b);
    return ((width & 3) == 0) && (((pa | pb) & std::uintptr_t{15U}) == 0U);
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
    if (hydra3::query_device_profile().arch_tier == hydra3::GpuArchTier::HopperH100 &&
        kernels::try_launch_v71_scatter_add_token_slice_h100(
            d_slice,
            d_enc_h,
            batch,
            start_tok,
            count,
            width,
            s
        )) {
        return;
    }
    const bool v4 = vec4_ok(d_slice, d_enc_h, width);
    const std::size_t total = static_cast<std::size_t>(batch) * static_cast<std::size_t>(count) *
        static_cast<std::size_t>(v4 ? (width >> 2) : width);
    auto* const fn =
        v4 ? v71_scatter_add_token_slice_kernel<true> : v71_scatter_add_token_slice_kernel<false>;
    fn<<<aux_grid(total), kAuxThreads, 0U, s>>>(d_slice, d_enc_h, batch, start_tok, count, width);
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
    const bool v4 = vec4_ok(d_b3_in, d_enc_h, width);
    const std::size_t total =
        static_cast<std::size_t>(batch) * 2U * static_cast<std::size_t>(v4 ? (width >> 2) : width);
    auto* const fn =
        v4 ? v71_scatter_add_b3_pair_kernel<true> : v71_scatter_add_b3_pair_kernel<false>;
    fn<<<aux_grid(total), kAuxThreads, 0U, s>>>(d_b3_in, d_enc_h, batch, width);
}

}  // namespace detail

}  // namespace hydra3::v71
