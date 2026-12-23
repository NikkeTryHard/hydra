#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"

namespace hydra3::v71 {

namespace {

enum class InitKind : std::uint8_t {
    Normal002 = 0,
    ResidualOutProj = 1,
    Zeros = 2,
    Ones = 3,
    Half = 4,
};

[[nodiscard]] InitKind classify_init(const V71ParamIds& ids, int id) noexcept {
    if (id == ids.feat_b || id == ids.attnres_q || id == ids.edit0_b || id == ids.desc_b ||
        id == ids.score1_b || id == ids.pma_out_b || id == ids.critic_4c_b ||
        id == ids.critic_hl_b || id == ids.priv_proj_w || id == ids.priv_delta_w ||
        id == ids.b1_bias || id == ids.b2a_b || id == ids.b2b_bias || id == ids.b3_in_b ||
        id == ids.b3_hl_b || id == ids.b3_cls_b) {
        return InitKind::Zeros;
    }
    if (id == ids.stem_norm || id == ids.final_norm) {
        return InitKind::Ones;
    }
    if (id == ids.simba_alpha) {
        return InitKind::Half;
    }
    for (const auto& blk : ids.blocks) {
        if (id == blk.ff0_b) {
            return InitKind::Zeros;
        }
        if (id == blk.norm_attn || id == blk.q_norm || id == blk.k_norm ||
            id == blk.post_attn_norm || id == blk.norm_ff || id == blk.post_ff_norm) {
            return InitKind::Ones;
        }
        if (id == blk.attn_out_w || id == blk.ff2_w) {
            return InitKind::ResidualOutProj;
        }
    }
    return InitKind::Normal002;
}

}  // namespace

V71PolicyParams::V71PolicyParams(V71ModelConfig cfg, PrecisionMode precision)
    : cfg_(cfg), precision_(precision) {
    cfg_.validate();

    constexpr std::uint8_t kWdNone = 0U;
    constexpr std::uint8_t kWdZero = 1U;
    constexpr std::uint8_t kWdNorm = 2U;
    auto add_param = [&](std::string name,
                         std::vector<std::size_t> shape,
                         LrGroup grp,
                         std::uint8_t wd_mode,
                         bool is_2d_muon) -> int {
        std::size_t n = 1U;
        for (const std::size_t dim : shape) {
            n *= dim;
        }
        const int id = static_cast<int>(specs_.size());
        specs_.push_back(
            V71ParamSpec{
                std::move(name),
                std::move(shape),
                total_numel_,
                n,
                grp,
                wd_mode == kWdZero,
                is_2d_muon,
                wd_mode
            }
        );
        total_numel_ += n;
        return id;
    };

    const auto w = static_cast<std::size_t>(cfg_.width);
    const auto f = static_cast<std::size_t>(cfg_.ff);
    const auto h = static_cast<std::size_t>(cfg_.heads);
    const auto hd = static_cast<std::size_t>(cfg_.head_dim());
    const auto tw = static_cast<std::size_t>(cfg_.token_width);
    const auto d = static_cast<std::size_t>(cfg_.depth);
    const auto c = static_cast<std::size_t>(cfg_.critic_classes);
    const auto ps = static_cast<std::size_t>(cfg_.pma_seeds);
    const auto hb = static_cast<std::size_t>(cfg_.hl_gauss_bins);
    const auto r = static_cast<std::size_t>(cfg_.belief_rank);
    const auto bo = static_cast<std::size_t>(cfg_.b3_outcome_classes);
    const auto pd = static_cast<std::size_t>(cfg_.priv_feat_dim);

    // Stem (all sizes are multiples of W so every matrix stays 64-elem aligned).
    ids_.feat_w = add_param("encoder.features.weight", {w, tw}, LrGroup::Encoder, kWdZero, false);
    ids_.feat_b = add_param("encoder.features.bias", {w}, LrGroup::Encoder, kWdNone, false);
    ids_.roles = add_param(
        "encoder.roles.weight",
        {static_cast<std::size_t>(kTokenCount), w},
        LrGroup::Encoder,
        kWdNone,
        false
    );
    ids_.stem_norm = add_param("encoder.stem_norm.weight", {w}, LrGroup::Encoder, kWdNorm, false);

    // Transformer blocks (Peri-LN + fused QGKV [4W, W] + QK-RMSNorm + exact erff FFN).
    ids_.blocks.resize(d);
    for (int l = 0; l < cfg_.depth; ++l) {
        const std::string p = "encoder.blocks." + std::to_string(l) + ".";
        auto& b = ids_.blocks[static_cast<std::size_t>(l)];
        b.norm_attn = add_param(p + "norm_attention.weight", {w}, LrGroup::Encoder, kWdNorm, false);
        b.qgkv_w = add_param(p + "qgkv.weight", {4U * w, w}, LrGroup::Encoder, kWdZero, true);
        b.q_norm = add_param(p + "q_norm.weight", {h, hd}, LrGroup::Encoder, kWdNorm, false);
        b.k_norm = add_param(p + "k_norm.weight", {h, hd}, LrGroup::Encoder, kWdNorm, false);
        b.attn_out_w =
            add_param(p + "attention_out.weight", {w, w}, LrGroup::Encoder, kWdZero, true);
        b.post_attn_norm =
            add_param(p + "post_attn_norm.weight", {w}, LrGroup::Encoder, kWdNorm, false);
        b.norm_ff = add_param(p + "norm_ff.weight", {w}, LrGroup::Encoder, kWdNorm, false);
        b.ff0_w = add_param(p + "ff.0.weight", {f, w}, LrGroup::Encoder, kWdZero, true);
        b.ff0_b = add_param(p + "ff.0.bias", {f}, LrGroup::Encoder, kWdNone, false);
        b.ff2_w = add_param(p + "ff.2.weight", {w, f}, LrGroup::Encoder, kWdZero, true);
        b.post_ff_norm =
            add_param(p + "post_ff_norm.weight", {w}, LrGroup::Encoder, kWdNorm, false);
    }

    ids_.attnres_q = add_param(
        "encoder.attn_res.query",
        {static_cast<std::size_t>(cfg_.attnres_queries()), w},
        LrGroup::Encoder,
        kWdZero,
        false
    );
    ids_.final_norm = add_param("encoder.final_norm.weight", {w}, LrGroup::Encoder, kWdNorm, false);

    // PMA-4 + SimBaV2 + 4c/21-bin HL-Gauss Critic (small biases registered at the very end
    // so every 2D GEMM matrix stays cleanly aligned with zero padding gaps).
    ids_.pma_q = add_param("critic.pma.queries", {ps, w}, LrGroup::Critic, kWdNone, false);
    ids_.pma_k_w = add_param("critic.pma.k.weight", {w, w}, LrGroup::Critic, kWdZero, true);
    ids_.pma_v_w = add_param("critic.pma.v.weight", {w, w}, LrGroup::Critic, kWdZero, true);
    ids_.pma_out_w =
        add_param("critic.pma.out.weight", {w, ps * w}, LrGroup::Critic, kWdZero, true);
    ids_.pma_out_b = add_param("critic.pma.out.bias", {w}, LrGroup::Critic, kWdNone, false);
    ids_.simba_w1 = add_param("critic.simba.w1.weight", {w, w}, LrGroup::Critic, kWdNone, true);
    ids_.simba_w2 = add_param("critic.simba.w2.weight", {w, w}, LrGroup::Critic, kWdNone, true);
    ids_.simba_alpha = add_param("critic.simba.alpha", {w}, LrGroup::Critic, kWdNone, false);
    ids_.critic_4c_w = add_param("critic.out_4c.weight", {c, w}, LrGroup::Critic, kWdZero, false);
    ids_.critic_hl_w = add_param("critic.out_hl.weight", {hb, w}, LrGroup::Critic, kWdZero, false);

    if (cfg_.is_priv_critic) {
        ids_.priv_proj_w =
            add_param("critic.priv_proj.weight", {w, pd}, LrGroup::Critic, kWdZero, false);
        ids_.priv_delta_w =
            add_param("critic.priv_delta.weight", {c, w}, LrGroup::Critic, kWdZero, false);
    } else {
        // Cleaned v7.1 Edit Scorer (deleted edit2_b, score3_b, null_seat).
        ids_.kind_emb = add_param(
            "scorer.descriptor.kind.weight",
            {static_cast<std::size_t>(kActionKindCount), w},
            LrGroup::Scorer,
            kWdZero,
            false
        );
        ids_.null_tile =
            add_param("scorer.descriptor.null_tile", {w}, LrGroup::Scorer, kWdZero, false);
        ids_.edit0_w =
            add_param("scorer.edit.0.weight", {w, 6U * w}, LrGroup::Scorer, kWdZero, true);
        ids_.edit0_b = add_param("scorer.edit.0.bias", {w}, LrGroup::Scorer, kWdNone, false);
        ids_.edit2_w = add_param("scorer.edit.2.weight", {w, w}, LrGroup::Scorer, kWdZero, true);
        ids_.desc_w = add_param("scorer.desc.weight", {w, 4U * w}, LrGroup::Scorer, kWdZero, true);
        ids_.desc_b = add_param("scorer.desc.bias", {w}, LrGroup::Scorer, kWdNone, false);
        ids_.score1_w = add_param("score.net.1.weight", {w, w}, LrGroup::Scorer, kWdZero, true);
        ids_.score1_b = add_param("score.net.1.bias", {w}, LrGroup::Scorer, kWdNone, false);
        ids_.score3_w = add_param("score.net.3.weight", {1U, w}, LrGroup::Scorer, kWdZero, false);

        if (cfg_.enable_belief_heads) {
            ids_.b1_tile_w =
                add_param("belief.b1.tile.weight", {r, w}, LrGroup::Encoder, kWdZero, false);
            ids_.b1_seat_w =
                add_param("belief.b1.seat.weight", {r, w}, LrGroup::Encoder, kWdZero, false);
            ids_.b2a_w =
                add_param("belief.b2a.tenpai.weight", {1U, w}, LrGroup::Encoder, kWdZero, false);
            ids_.b2b_tile_w =
                add_param("belief.b2b.tile.weight", {r, w}, LrGroup::Encoder, kWdZero, false);
            ids_.b2b_seat_w =
                add_param("belief.b2b.seat.weight", {r, w}, LrGroup::Encoder, kWdZero, false);
            ids_.b3_in_w =
                add_param("belief.b3.in.weight", {256U, 2U * w}, LrGroup::Encoder, kWdZero, false);
            ids_.b3_in_b = add_param("belief.b3.in.bias", {256U}, LrGroup::Encoder, kWdNone, false);
            ids_.b3_hl_w =
                add_param("belief.b3.hl.weight", {hb, 256U}, LrGroup::Encoder, kWdZero, false);
            ids_.b3_cls_w =
                add_param("belief.b3.cls.weight", {bo, 256U}, LrGroup::Encoder, kWdZero, false);
        }
    }

    // Trailing small-dimension biases (non-64-aligned sizes) so no matrix follows them.
    ids_.critic_4c_b = add_param("critic.out_4c.bias", {c}, LrGroup::Critic, kWdNone, false);
    ids_.critic_hl_b = add_param("critic.out_hl.bias", {hb}, LrGroup::Critic, kWdNone, false);
    if (!cfg_.is_priv_critic && cfg_.enable_belief_heads) {
        ids_.b1_bias = add_param("belief.b1.bias", {4U}, LrGroup::Encoder, kWdNone, false);
        ids_.b2a_b = add_param("belief.b2a.tenpai.bias", {1U}, LrGroup::Encoder, kWdNone, false);
        ids_.b2b_bias = add_param("belief.b2b.wait.bias", {1U}, LrGroup::Encoder, kWdNone, false);
        ids_.b3_hl_b = add_param("belief.b3.hl.bias", {hb}, LrGroup::Encoder, kWdNone, false);
        ids_.b3_cls_b = add_param("belief.b3.cls.bias", {bo}, LrGroup::Encoder, kWdNone, false);
    }

    if (total_numel_ != cfg_.parameter_count()) {
        throw std::logic_error(
            "V71PolicyParams total_numel (" + std::to_string(total_numel_) +
            ") != V71ModelConfig::parameter_count() (" + std::to_string(cfg_.parameter_count()) +
            ")"
        );
    }

    f32_arena_.allocate(align_up(total_numel_ * sizeof(float), 256U));
    f32_arena_.zero_async(nullptr);
    d_f32_ = f32_arena_.at<float>(0U);

    if (precision_ == PrecisionMode::Bf16Sr) {
        bf16_arena_.allocate(align_up(total_numel_ * sizeof(__nv_bfloat16), 256U));
        bf16_arena_.zero_async(nullptr);
        d_bf16_ = bf16_arena_.at<__nv_bfloat16>(0U);
    } else {
        d_bf16_ = nullptr;
    }

    ArenaPlanner meta_p;
    const std::size_t off_wd = meta_p.reserve<std::uint8_t>(total_numel_, 64U);
    const std::size_t off_lr = meta_p.reserve<std::uint8_t>(total_numel_, 64U);
    meta_arena_.allocate(meta_p.total_bytes(256U));
    d_apply_wd_ = meta_arena_.at<std::uint8_t>(off_wd);
    d_lr_group_ = meta_arena_.at<std::uint8_t>(off_lr);

    std::vector<std::uint8_t> h_wd(total_numel_, 0U);
    std::vector<std::uint8_t> h_lr(total_numel_, 0U);
    for (const auto& sp : specs_) {
        const std::uint8_t wd_val = sp.wd_mode;
        const auto lr_val = static_cast<std::uint8_t>(sp.lr_group);
        for (std::size_t i = 0U; i < sp.numel; ++i) {
            h_wd[sp.offset_elems + i] = wd_val;
            h_lr[sp.offset_elems + i] = lr_val;
        }
    }
    cuda_check(
        cudaMemcpy(d_apply_wd_, h_wd.data(), total_numel_, cudaMemcpyHostToDevice),
        "V71PolicyParams copy apply_wd mask"
    );
    cuda_check(
        cudaMemcpy(d_lr_group_, h_lr.data(), total_numel_, cudaMemcpyHostToDevice),
        "V71PolicyParams copy lr_group mask"
    );
}

void V71PolicyParams::init_seeded(std::uint64_t seed, cudaStream_t stream) {
    std::vector<float> host(total_numel_, 0.0F);
    const float base_std = 0.02F;
    const float res_std = base_std / std::sqrt(2.0F * static_cast<float>(cfg_.depth));

    for (std::size_t idx = 0U; idx < specs_.size(); ++idx) {
        const auto& sp = specs_[idx];
        const int id = static_cast<int>(idx);
        const InitKind kind = classify_init(ids_, id);
        float* dst = host.data() + sp.offset_elems;
        if (kind == InitKind::Zeros) {
            continue;
        }
        if (kind == InitKind::Ones) {
            for (std::size_t i = 0U; i < sp.numel; ++i) {
                dst[i] = 1.0F;
            }
            continue;
        }
        if (kind == InitKind::Half) {
            for (std::size_t i = 0U; i < sp.numel; ++i) {
                dst[i] = 0.5F;
            }
            continue;
        }
        const float std_dev = (kind == InitKind::ResidualOutProj) ? res_std : base_std;
        std::mt19937_64 rng(derive_seed(seed, sp.name, idx));
        std::normal_distribution<float> dist(0.0F, std_dev);
        for (std::size_t i = 0U; i < sp.numel; ++i) {
            dst[i] = dist(rng);
        }
        if (id == ids_.simba_w1 || id == ids_.simba_w2) {
            const auto w = static_cast<std::size_t>(cfg_.width);
            for (std::size_t r = 0U; r < w; ++r) {
                float* row = dst + r * w;
                double sq = 0.0;
                for (std::size_t c = 0U; c < w; ++c) {
                    const double v = static_cast<double>(row[c]);
                    sq += v * v;
                }
                const float denom = std::max(static_cast<float>(std::sqrt(sq)), 1.0e-8F);
                for (std::size_t c = 0U; c < w; ++c) {
                    row[c] /= denom;
                }
            }
        }
    }
    copy_f32_from_host(host, stream);
}

void V71PolicyParams::sync_bf16_from_f32(
    bool stochastic_round,
    std::uint64_t sr_seed,
    std::uint32_t step,
    cudaStream_t stream
) {
    if (precision_ != PrecisionMode::Bf16Sr || d_bf16_ == nullptr || total_numel_ == 0U) {
        return;
    }
    kernels::launch_v71_cast_f32_to_bf16(
        d_f32_,
        d_bf16_,
        total_numel_,
        stochastic_round,
        sr_seed,
        step,
        stream
    );
}

void V71PolicyParams::copy_f32_to_host(std::vector<float>& dst, cudaStream_t stream) const {
    dst.resize(total_numel_);
    if (total_numel_ == 0U) {
        return;
    }
    cuda_check(
        cudaMemcpyAsync(
            dst.data(),
            d_f32_,
            total_numel_ * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "V71PolicyParams::copy_f32_to_host"
    );
    cuda_check(cudaStreamSynchronize(stream), "V71PolicyParams::copy_f32_to_host sync");
}

void V71PolicyParams::copy_f32_from_host(const std::vector<float>& src, cudaStream_t stream) {
    if (src.size() != total_numel_) {
        throw std::invalid_argument("V71PolicyParams::copy_f32_from_host size mismatch");
    }
    if (total_numel_ == 0U) {
        return;
    }
    cuda_check(
        cudaMemcpyAsync(
            d_f32_,
            src.data(),
            total_numel_ * sizeof(float),
            cudaMemcpyHostToDevice,
            stream
        ),
        "V71PolicyParams::copy_f32_from_host"
    );
    cuda_check(cudaStreamSynchronize(stream), "V71PolicyParams::copy_f32_from_host sync");
    sync_bf16_from_f32(false, 0ULL, 0U, stream);
}

V71ForwardWorkspace::V71ForwardWorkspace(
    V71ModelConfig cfg_in,
    int max_batch_in,
    int max_cands_in,
    PrecisionMode precision_in,
    bool prefer_bf16_vbank_inference_in
)
    : cfg(cfg_in),
      precision(precision_in),
      max_batch(max_batch_in),
      max_cands(max_cands_in),
      prefer_bf16_vbank_inference(prefer_bf16_vbank_inference_in) {
    cfg.validate();
    if (max_batch <= 0) {
        throw std::invalid_argument("V71ForwardWorkspace max_batch must be positive");
    }
    if (max_cands < 0) {
        throw std::invalid_argument("V71ForwardWorkspace max_cands must be non-negative");
    }

    const auto b = static_cast<std::size_t>(max_batch);
    const auto bt = b * static_cast<std::size_t>(kTokenCount);
    const auto w = static_cast<std::size_t>(cfg.width);
    const auto h = static_cast<std::size_t>(cfg.heads);
    const auto f = static_cast<std::size_t>(cfg.ff);
    const auto q_ar = static_cast<std::size_t>(cfg.attnres_queries());
    const auto mc = static_cast<std::size_t>(max_cands);
    const auto ps = static_cast<std::size_t>(cfg.pma_seeds);

    ArenaPlanner p;
    const std::size_t o_vbank = p.reserve<float>(q_ar * bt * w, 64U);
    const std::size_t o_xnorm = p.reserve<float>(bt * w, 64U);
    const std::size_t o_rstd = p.reserve<float>(bt, 64U);
    const std::size_t o_qgkv = p.reserve<float>(bt * 4U * w, 64U);
    const std::size_t o_qnorm = p.reserve<float>(bt * w, 64U);
    const std::size_t o_knorm = p.reserve<float>(bt * w, 64U);
    const std::size_t o_qrstd = p.reserve<float>(bt * h, 64U);
    const std::size_t o_krstd = p.reserve<float>(bt * h, 64U);
    const std::size_t o_agated = p.reserve<float>(bt * w, 64U);
    const std::size_t o_subout = p.reserve<float>(bt * w, 64U);
    const std::size_t o_ffpre = p.reserve<float>(bt * f, 64U);
    const std::size_t o_ffact = p.reserve<float>(bt * f, 64U);
    const std::size_t o_encfin = p.reserve<float>(bt * w, 64U);

    const bool has_scorer = (!cfg.is_priv_critic && mc > 0U);
    const std::size_t o_ein = has_scorer ? p.reserve<float>(mc * 6U * w, 64U) : 0U;
    const std::size_t o_eh = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_eout = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_din = has_scorer ? p.reserve<float>(mc * 4U * w, 64U) : 0U;
    const std::size_t o_dout = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_sn0 = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_sh1 = has_scorer ? p.reserve<float>(mc * w, 64U) : 0U;
    const std::size_t o_srstd = has_scorer ? p.reserve<float>(mc, 64U) : 0U;
    const std::size_t o_zraw = has_scorer ? p.reserve<float>(mc, 64U) : 0U;

    const std::size_t o_pmak = p.reserve<float>(bt * w, 64U);
    const std::size_t o_pmav = p.reserve<float>(bt * w, 64U);
    const std::size_t o_pmap = p.reserve<float>(b * ps * w, 64U);
    const std::size_t o_ch0 = p.reserve<float>(b * w, 64U);
    const std::size_t o_ch1 = p.reserve<float>(b * w, 64U);
    const std::size_t o_cres = p.reserve<float>(b * w, 64U);
    const std::size_t o_cout = p.reserve<float>(b * w, 64U);
    const std::size_t o_priv = cfg.is_priv_critic ? p.reserve<float>(b * w, 64U) : 0U;

    f32_arena.allocate(p.total_bytes(256U));
    f32_arena.zero_async(nullptr);
    v_bank = f32_arena.at<float>(o_vbank);
    x_norm = f32_arena.at<float>(o_xnorm);
    rstd_tmp = f32_arena.at<float>(o_rstd);
    qgkv = f32_arena.at<float>(o_qgkv);
    q_norm = f32_arena.at<float>(o_qnorm);
    k_norm = f32_arena.at<float>(o_knorm);
    q_rstd = f32_arena.at<float>(o_qrstd);
    k_rstd = f32_arena.at<float>(o_krstd);
    attn_gated = f32_arena.at<float>(o_agated);
    sub_out = f32_arena.at<float>(o_subout);
    ff_pre = f32_arena.at<float>(o_ffpre);
    ff_act = f32_arena.at<float>(o_ffact);
    enc_final = f32_arena.at<float>(o_encfin);

    if (has_scorer) {
        edit_in = f32_arena.at<float>(o_ein);
        edit_h = f32_arena.at<float>(o_eh);
        edit_out = f32_arena.at<float>(o_eout);
        desc_in = f32_arena.at<float>(o_din);
        desc_out = f32_arena.at<float>(o_dout);
        score_n0 = f32_arena.at<float>(o_sn0);
        score_h1 = f32_arena.at<float>(o_sh1);
        score_rstd = f32_arena.at<float>(o_srstd);
        z_raw = f32_arena.at<float>(o_zraw);
    }

    pma_k = f32_arena.at<float>(o_pmak);
    pma_v = f32_arena.at<float>(o_pmav);
    pma_pool = f32_arena.at<float>(o_pmap);
    critic_h0 = f32_arena.at<float>(o_ch0);
    critic_h1 = f32_arena.at<float>(o_ch1);
    critic_res = f32_arena.at<float>(o_cres);
    critic_out = f32_arena.at<float>(o_cout);
    priv_proj_out = cfg.is_priv_critic ? f32_arena.at<float>(o_priv) : nullptr;

    if (precision == PrecisionMode::Bf16Sr) {
        const auto tw = static_cast<std::size_t>(cfg.token_width);
        const std::size_t enc_max = bt * std::max({tw, w, f});
        const std::size_t sc_max = has_scorer ? (mc * 6U * w) : 0U;
        const std::size_t need = std::max(enc_max, sc_max);
        const auto& dev_prof = hydra3::query_device_profile();
        const bool use_bf16_vbank =
            dev_prof.is_g4 || (prefer_bf16_vbank_inference && dev_prof.cc_major >= 9);
        ArenaPlanner bp;
        const std::size_t o_ba = bp.reserve<__nv_bfloat16>(need, 64U);
        std::size_t o_vbf = 0U, o_qgkv_bf = 0U, o_qn_bf = 0U, o_kn_bf = 0U, o_act_bf = 0U;
        if (use_bf16_vbank) {
            o_vbf = bp.reserve<__nv_bfloat16>(q_ar * bt * w, 64U);
            o_qgkv_bf = bp.reserve<__nv_bfloat16>(bt * 4U * w, 64U);
            o_qn_bf = bp.reserve<__nv_bfloat16>(bt * w, 64U);
            o_kn_bf = bp.reserve<__nv_bfloat16>(bt * w, 64U);
            o_act_bf = bp.reserve<__nv_bfloat16>(bt * std::max(w, f), 64U);
        }
        bf16_arena.allocate(bp.total_bytes(256U));
        bf16_arena.zero_async(nullptr);
        bf16_act_a = bf16_arena.at<__nv_bfloat16>(o_ba);
        if (use_bf16_vbank) {
            v_bank_bf16 = bf16_arena.at<__nv_bfloat16>(o_vbf);
            qgkv_bf16 = bf16_arena.at<__nv_bfloat16>(o_qgkv_bf);
            q_norm_bf16 = bf16_arena.at<__nv_bfloat16>(o_qn_bf);
            k_norm_bf16 = bf16_arena.at<__nv_bfloat16>(o_kn_bf);
            act_bf16_out = bf16_arena.at<__nv_bfloat16>(o_act_bf);
        }
    }
}

namespace detail {

namespace {

constexpr int kRoleBwdThreads = 256;
constexpr unsigned int kMaxScaleBlocks = 1024U;

__global__ void __launch_bounds__(kRoleBwdThreads, 4) v71_roles_bwd_accum_kernel(
    const float* __restrict__ d_stem,
    float* __restrict__ d_roles,
    int batch,
    int seq_len,
    int width
) {
    const std::size_t sw = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(width);
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx >= sw) {
        return;
    }
    float acc = 0.0F;
    for (int b = 0; b < batch; ++b) {
        acc += d_stem[static_cast<std::size_t>(b) * sw + idx];
    }
    d_roles[idx] += acc;
}

__global__ void __launch_bounds__(kRoleBwdThreads, 4) v71_bias_bwd_accum_kernel(
    const float* __restrict__ dy,
    float* __restrict__ dbias,
    int rows,
    int cols
) {
    const int col = static_cast<int>(blockIdx.x) * kRoleBwdThreads + static_cast<int>(threadIdx.x);
    if (col >= cols) {
        return;
    }
    const auto cols_sz = static_cast<std::size_t>(cols);
    const auto col_sz = static_cast<std::size_t>(col);
    float acc = 0.0F;
    for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
        acc += dy[static_cast<std::size_t>(r) * cols_sz + col_sz];
    }
    if (acc != 0.0F) {
        atomicAdd(dbias + col, acc);
    }
}

__global__ void __launch_bounds__(
    kRoleBwdThreads,
    4
) v71_scale_f32_kernel(float* __restrict__ data, std::size_t numel, float scale) {
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = tid; i < numel; i += stride) {
        data[i] *= scale;
    }
}

}  // namespace

void v71_bias_bwd_accum(const float* dy, float* dbias, int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || dy == nullptr || dbias == nullptr) {
        return;
    }
    if (hydra3::query_device_profile().arch_tier == hydra3::GpuArchTier::HopperH100 &&
        kernels::try_launch_v71_bias_bwd_accum_h100(dy, dbias, rows, cols, s)) {
        return;
    }
    const dim3 grid(
        static_cast<unsigned int>((cols + kRoleBwdThreads - 1) / kRoleBwdThreads),
        static_cast<unsigned int>(std::min(rows, 64))
    );
    v71_bias_bwd_accum_kernel<<<grid, kRoleBwdThreads, 0U, s>>>(dy, dbias, rows, cols);
}

void v71_scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s) {
    if (data == nullptr || numel == 0U || scale == 1.0F) {
        return;
    }
    const std::size_t need = (numel + static_cast<std::size_t>(kRoleBwdThreads) - 1U) /
        static_cast<std::size_t>(kRoleBwdThreads);
    const unsigned int grid =
        static_cast<unsigned int>(std::min<std::size_t>(need, kMaxScaleBlocks));
    v71_scale_f32_kernel<<<grid, kRoleBwdThreads, 0U, s>>>(data, numel, scale);
}

void v71_roles_bwd_accum(
    const float* d_stem,
    float* d_roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t s
) {
    if (batch <= 0 || seq_len <= 0 || width <= 0) {
        return;
    }
    if (hydra3::query_device_profile().arch_tier == hydra3::GpuArchTier::HopperH100 &&
        kernels::try_launch_v71_roles_bwd_accum_h100(d_stem, d_roles, batch, seq_len, width, s)) {
        return;
    }
    const std::size_t sw = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(width);
    const unsigned int blocks = static_cast<unsigned int>(
        (sw + static_cast<std::size_t>(kRoleBwdThreads) - 1U) /
        static_cast<std::size_t>(kRoleBwdThreads)
    );
    v71_roles_bwd_accum_kernel<<<blocks, kRoleBwdThreads, 0U, s>>>(
        d_stem,
        d_roles,
        batch,
        seq_len,
        width
    );
}

}  // namespace detail

}  // namespace hydra3::v71
