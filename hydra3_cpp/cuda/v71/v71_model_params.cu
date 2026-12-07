#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/seed.hpp"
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

    auto add_param = [&](std::string name,
                         std::vector<std::size_t> shape,
                         LrGroup grp,
                         bool apply_wd,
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
                apply_wd,
                is_2d_muon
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
    ids_.feat_w = add_param("encoder.features.weight", {w, tw}, LrGroup::Encoder, true, false);
    ids_.feat_b = add_param("encoder.features.bias", {w}, LrGroup::Encoder, false, false);
    ids_.roles = add_param(
        "encoder.roles.weight",
        {static_cast<std::size_t>(kTokenCount), w},
        LrGroup::Encoder,
        false,
        false
    );
    ids_.stem_norm = add_param("encoder.stem_norm.weight", {w}, LrGroup::Encoder, false, false);

    // Transformer blocks (Peri-LN + fused QGKV [4W, W] + QK-RMSNorm + exact erff FFN).
    ids_.blocks.resize(d);
    for (int l = 0; l < cfg_.depth; ++l) {
        const std::string p = "encoder.blocks." + std::to_string(l) + ".";
        auto& b = ids_.blocks[static_cast<std::size_t>(l)];
        b.norm_attn = add_param(p + "norm_attention.weight", {w}, LrGroup::Encoder, false, false);
        b.qgkv_w = add_param(p + "qgkv.weight", {4U * w, w}, LrGroup::Encoder, true, true);
        b.q_norm = add_param(p + "q_norm.weight", {h, hd}, LrGroup::Encoder, false, false);
        b.k_norm = add_param(p + "k_norm.weight", {h, hd}, LrGroup::Encoder, false, false);
        b.attn_out_w = add_param(p + "attention_out.weight", {w, w}, LrGroup::Encoder, true, true);
        b.post_attn_norm =
            add_param(p + "post_attn_norm.weight", {w}, LrGroup::Encoder, false, false);
        b.norm_ff = add_param(p + "norm_ff.weight", {w}, LrGroup::Encoder, false, false);
        b.ff0_w = add_param(p + "ff.0.weight", {f, w}, LrGroup::Encoder, true, true);
        b.ff0_b = add_param(p + "ff.0.bias", {f}, LrGroup::Encoder, false, false);
        b.ff2_w = add_param(p + "ff.2.weight", {w, f}, LrGroup::Encoder, true, true);
        b.post_ff_norm = add_param(p + "post_ff_norm.weight", {w}, LrGroup::Encoder, false, false);
    }

    ids_.attnres_q = add_param(
        "encoder.attn_res.query",
        {static_cast<std::size_t>(cfg_.attnres_queries()), w},
        LrGroup::Encoder,
        false,
        false
    );
    ids_.final_norm = add_param("encoder.final_norm.weight", {w}, LrGroup::Encoder, false, false);

    // PMA-4 + SimBaV2 + 4c/21-bin HL-Gauss Critic (small biases registered at the very end
    // so every 2D GEMM matrix stays cleanly aligned with zero padding gaps).
    ids_.pma_q = add_param("critic.pma.queries", {ps, w}, LrGroup::Critic, false, false);
    ids_.pma_k_w = add_param("critic.pma.k.weight", {w, w}, LrGroup::Critic, true, true);
    ids_.pma_v_w = add_param("critic.pma.v.weight", {w, w}, LrGroup::Critic, true, true);
    ids_.pma_out_w = add_param("critic.pma.out.weight", {w, ps * w}, LrGroup::Critic, true, true);
    ids_.pma_out_b = add_param("critic.pma.out.bias", {w}, LrGroup::Critic, false, false);
    ids_.simba_w1 = add_param("critic.simba.w1.weight", {w, w}, LrGroup::Critic, true, true);
    ids_.simba_w2 = add_param("critic.simba.w2.weight", {w, w}, LrGroup::Critic, true, true);
    ids_.simba_alpha = add_param("critic.simba.alpha", {w}, LrGroup::Critic, false, false);
    ids_.critic_4c_w = add_param("critic.out_4c.weight", {c, w}, LrGroup::Critic, true, false);
    ids_.critic_hl_w = add_param("critic.out_hl.weight", {hb, w}, LrGroup::Critic, true, false);

    if (cfg_.is_priv_critic) {
        ids_.priv_proj_w =
            add_param("critic.priv_proj.weight", {w, pd}, LrGroup::Critic, true, false);
        ids_.priv_delta_w =
            add_param("critic.priv_delta.weight", {c, w}, LrGroup::Critic, true, false);
    } else {
        // Cleaned v7.1 Edit Scorer (deleted edit2_b, score3_b, null_seat).
        ids_.kind_emb = add_param(
            "scorer.descriptor.kind.weight",
            {static_cast<std::size_t>(kActionKindCount), w},
            LrGroup::Scorer,
            false,
            false
        );
        ids_.null_tile =
            add_param("scorer.descriptor.null_tile", {w}, LrGroup::Scorer, false, false);
        ids_.edit0_w = add_param("scorer.edit.0.weight", {w, 6U * w}, LrGroup::Scorer, true, true);
        ids_.edit0_b = add_param("scorer.edit.0.bias", {w}, LrGroup::Scorer, false, false);
        ids_.edit2_w = add_param("scorer.edit.2.weight", {w, w}, LrGroup::Scorer, true, true);
        ids_.desc_w = add_param("scorer.desc.weight", {w, 4U * w}, LrGroup::Scorer, true, true);
        ids_.desc_b = add_param("scorer.desc.bias", {w}, LrGroup::Scorer, false, false);
        ids_.score1_w = add_param("score.net.1.weight", {w, w}, LrGroup::Scorer, true, true);
        ids_.score1_b = add_param("score.net.1.bias", {w}, LrGroup::Scorer, false, false);
        ids_.score3_w = add_param("score.net.3.weight", {1U, w}, LrGroup::Scorer, true, false);

        if (cfg_.enable_belief_heads) {
            ids_.b1_tile_w =
                add_param("belief.b1.tile.weight", {r, w}, LrGroup::Encoder, true, false);
            ids_.b1_seat_w =
                add_param("belief.b1.seat.weight", {r, w}, LrGroup::Encoder, true, false);
            ids_.b2a_w =
                add_param("belief.b2a.tenpai.weight", {1U, w}, LrGroup::Encoder, true, false);
            ids_.b2b_tile_w =
                add_param("belief.b2b.tile.weight", {r, w}, LrGroup::Encoder, true, false);
            ids_.b2b_seat_w =
                add_param("belief.b2b.seat.weight", {r, w}, LrGroup::Encoder, true, false);
            ids_.b3_in_w =
                add_param("belief.b3.in.weight", {256U, 2U * w}, LrGroup::Encoder, true, false);
            ids_.b3_in_b = add_param("belief.b3.in.bias", {256U}, LrGroup::Encoder, false, false);
            ids_.b3_hl_w =
                add_param("belief.b3.hl.weight", {hb, 256U}, LrGroup::Encoder, true, false);
            ids_.b3_cls_w =
                add_param("belief.b3.cls.weight", {bo, 256U}, LrGroup::Encoder, true, false);
        }
    }

    // Trailing small-dimension biases (non-64-aligned sizes) so no matrix follows them.
    ids_.critic_4c_b = add_param("critic.out_4c.bias", {c}, LrGroup::Critic, false, false);
    ids_.critic_hl_b = add_param("critic.out_hl.bias", {hb}, LrGroup::Critic, false, false);
    if (!cfg_.is_priv_critic && cfg_.enable_belief_heads) {
        ids_.b1_bias = add_param("belief.b1.bias", {4U}, LrGroup::Encoder, false, false);
        ids_.b2a_b = add_param("belief.b2a.tenpai.bias", {1U}, LrGroup::Encoder, false, false);
        ids_.b2b_bias = add_param("belief.b2b.wait.bias", {1U}, LrGroup::Encoder, false, false);
        ids_.b3_hl_b = add_param("belief.b3.hl.bias", {hb}, LrGroup::Encoder, false, false);
        ids_.b3_cls_b = add_param("belief.b3.cls.bias", {bo}, LrGroup::Encoder, false, false);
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
        const std::uint8_t wd_val = sp.apply_wd ? 1U : 0U;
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
        const InitKind kind = classify_init(ids_, static_cast<int>(idx));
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

namespace detail {

namespace {

constexpr int kRoleBwdThreads = 256;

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

}  // namespace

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
