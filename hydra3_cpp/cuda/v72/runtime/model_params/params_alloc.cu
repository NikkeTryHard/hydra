#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "params_internal.hpp"

namespace hydra3::v72 {

void V72ModelParams::allocate_and_init(
    const V72ModelConfig& config,
    std::uint64_t seed,
    bool init_ema,
    bool enable_qboost_4seat_opt
) {
    free_all();
    cfg = config;
    enable_qboost_4seat = enable_qboost_4seat_opt && cfg.is_priv_qcritic && cfg.enable_dist_q_rank4;
    LayoutBuilder lb{};
    const LayoutOffsets o = build_layout(cfg, enable_qboost_4seat, lb);
    muon_numel = o.muon_numel;
    adamw_numel = o.adamw_numel;
    total_numel = o.total_numel;
    slices = std::move(lb.slices);
    muon_specs = std::move(lb.muon_specs);
    hyperball_radii_count = lb.radii_cur;

    ck(cudaMalloc(&master_f32, total_numel * sizeof(float)), "v72 malloc master_f32");
    ck(cudaMalloc(&weight_bf16, total_numel * sizeof(Bf16)), "v72 malloc weight_bf16");
    ck(cudaMalloc(&grad_f32, total_numel * sizeof(float)), "v72 malloc grad_f32");
    ck(cudaMemset(grad_f32, 0, total_numel * sizeof(float)), "v72 zero grad");
    if (init_ema) {
        ck(cudaMalloc(&ema_f32, total_numel * sizeof(float)), "v72 malloc ema_f32");
    }
    if (adamw_numel > 0U) {
        const Sz adam_n4 = adamw_numel / 4U;
        std::vector<std::uint8_t> h_live(adam_n4, 0U);
        std::vector<std::uint8_t> h_wd(adam_n4, 0U);
        std::vector<std::uint8_t> h_v73(adam_n4, 0U);
        for (const auto& sl : slices) {
            if (sl.offset < muon_numel) {
                continue;
            }
            const bool allow_wd = !is_no_wd_region_b_param(sl);
            const bool is_v73 = is_v73_new_layer_region_b_param(sl.name);
            const Sz rel0 = sl.offset - muon_numel;
            for (Sz k = 0U; k < sl.numel; ++k) {
                const Sz idx = rel0 + k;
                const Sz q = idx >> 2U;
                const unsigned int lane = static_cast<unsigned int>(idx & 3U);
                if (q < adam_n4) {
                    const auto bit = static_cast<std::uint8_t>(1U << lane);
                    h_live[q] |= bit;
                    if (allow_wd) {
                        h_wd[q] |= bit;
                    }
                    if (is_v73) {
                        h_v73[q] |= bit;
                    }
                }
            }
        }
        ck(cudaMalloc(&adam_live_lane_mask4, adam_n4), "v72 malloc adam_live_lane_mask4");
        ck(cudaMalloc(&adam_wd_lane_mask4, adam_n4), "v72 malloc adam_wd_lane_mask4");
        ck(cudaMalloc(&adam_v73_lane_mask4, adam_n4), "v72 malloc adam_v73_lane_mask4");
        ck(cudaMemcpy(adam_live_lane_mask4, h_live.data(), adam_n4, cudaMemcpyHostToDevice),
           "v72 upload adam_live_lane_mask4");
        ck(cudaMemcpy(adam_wd_lane_mask4, h_wd.data(), adam_n4, cudaMemcpyHostToDevice),
           "v72 upload adam_wd_lane_mask4");
        ck(cudaMemcpy(adam_v73_lane_mask4, h_v73.data(), adam_n4, cudaMemcpyHostToDevice),
           "v72 upload adam_v73_lane_mask4");
    }
    if (hyperball_radii_count > 0U) {
        ck(cudaMalloc(&hyperball_radii_f32, hyperball_radii_count * sizeof(float)),
           "v72 malloc hyperball_radii_f32");
    }

    std::vector<float> h(total_numel, 0.0F);
    std::mt19937_64 rng(seed);
    auto fill_norm = [&](Sz off, Sz n, float stddev) {
        std::normal_distribution<float> nd(0.0F, stddev);
        for (Sz i = 0U; i < n; ++i) {
            h[off + i] = nd(rng);
        }
    };
    auto fill_const = [&](Sz off, Sz n, float val) {
        std::fill(
            h.begin() + static_cast<std::ptrdiff_t>(off),
            h.begin() + static_cast<std::ptrdiff_t>(off + n),
            val
        );
    };

    auto is_zero_init_param = [](const std::string& name) -> bool {
        if (name.find("b_graph") != std::string::npos ||
            name.find("attnres.q.") != std::string::npos ||
            name.find("rec.loop_emb.") != std::string::npos || name == "belief.b1_bias" ||
            name == "belief.b_b2_wait" || name == "belief.b_b2_danger" ||
            name == "event_gru.dw1_b" || name == "event_gru.dw2_b" || name == "event_gru.gru_bx" ||
            name == "event_gru.gru_bh" || name == "stem.w_ext" || name == "scorer.w_hero_seat" ||
            name == "scorer.chi_geom_emb" || name == "scorer.w_cand_feat" ||
            name == "scorer.w_cand_direct" || name == "scorer.w_q_pub_rank4" ||
            name == "scorer.b_q_pub_rank4" || name == "cand_target.w" || name == "cand_target.b" ||
            name == "reading.w_opp_seat" || name == "reading.b_opp_seat" ||
            name == "reading.w_tile_dpts" || name == "reading.b_tile_dpts") {
            return true;
        }
        // Match explicit bias names whose suffix after '.' starts with 'b' (e.g. scorer.b,
        // scorer.b_mid, scorer.b_out, critic.b_in, critic.b_rank4, critic.b_hlgauss),
        // NEVER weight matrices like belief.w_b1_seat / belief.w_b2_wait!
        const Sz dot = name.rfind('.');
        if (dot != std::string::npos && dot + 1U < name.size()) {
            const std::string leaf = name.substr(dot + 1U);
            return (leaf == "b" || leaf.rfind("b_", 0U) == 0U);
        }
        return false;
    };

    const float res_scale = 1.0F / std::sqrt(2.0F * static_cast<float>(cfg.effective_depth()));
    for (const auto& s : slices) {
        if (s.name.find("gamma") != std::string::npos) {
            fill_const(s.offset, s.numel, 1.0F);
        } else if (s.name.find("alpha_sb") != std::string::npos) {
            fill_const(s.offset, s.numel, 0.1F);
        } else if (is_zero_init_param(s.name)) {
            // Zero-init per Block AttnRes / Graph-bias / bias specs (never 2D belief weights!)
        } else if (
            cfg.is_priv_qcritic &&
            (s.name == "scorer.w_out" || s.name == "scorer.w_q_rank4" ||
             s.name == "scorer.w_q_rank4_opp")
        ) {
            // Zero-init privileged Q-head output vector / distributional 4-rank head per v7.2 spec
        } else if (s.name == "event_gru.dw1_w" || s.name == "event_gru.dw2_w") {
            // Causal-Dirac init: N(0, 0.08) across k = 0..K-1 plus +sqrt(2) on newest causal tap
            // k = K - 1 (k = 4 for K = 5), preventing SiLU attenuation and AdamW freeze.
            fill_norm(s.offset, s.numel, 0.08F);
            if (s.shape.size() == 2U && s.shape[0] > 0U && s.shape[1] > 0U) {
                constexpr float kSqrt2 = 1.4142135623730950488F;
                const Sz tap_off = s.offset + (s.shape[0] - 1U) * s.shape[1];
                for (Sz c = 0U; c < s.shape[1]; ++c) {
                    h[tap_off + c] += kSqrt2;
                }
            }
        } else if (s.name == "event_gru.gru_wx" || s.name == "event_gru.gru_wh") {
            // GRU weights are stored [D_e, 3*D_e] (row-major fan_in x fan_out): use fan_in=D_e.
            const float fan_in = static_cast<float>(std::max<Sz>(1U, s.shape[0]));
            fill_norm(s.offset, s.numel, 1.0F / std::sqrt(fan_in));
        } else if (s.name == "scorer.w_out") {
            // Near-uniform PPO small output-head init (std = 0.02F, matching TPU safetensors_io.py).
            fill_norm(s.offset, s.numel, 0.02F);
        } else if (s.shape.size() == 2U) {
            const float fan_in = static_cast<float>(s.shape[1]);
            float sd = 1.0F / std::sqrt(fan_in);
            if (s.name.find("w_o") != std::string::npos ||
                s.name.find("w_down") != std::string::npos ||
                s.name.find("w_out_proj") != std::string::npos) {
                sd *= res_scale;
            } else if (s.name.find("w_tile_edit") != std::string::npos) {
                sd *= 0.25F;
            }
            fill_norm(s.offset, s.numel, sd);
            if (s.name == "critic.w_sb1" || s.name == "critic.w_sb2") {
                const Sz rows = s.shape[0];
                const Sz cols = s.shape[1];
                for (Sz r = 0U; r < rows; ++r) {
                    float* row_p = h.data() + s.offset + r * cols;
                    double sq = 0.0;
                    for (Sz c = 0U; c < cols; ++c) {
                        const double v = static_cast<double>(row_p[c]);
                        sq += v * v;
                    }
                    const auto inv_n = static_cast<float>(1.0 / std::sqrt(sq + 1.0e-12));
                    for (Sz c = 0U; c < cols; ++c) {
                        row_p[c] *= inv_n;
                    }
                }
            }
        } else {
            fill_norm(s.offset, s.numel, 0.02F);
        }
    }

    ck(cudaMemcpy(master_f32, h.data(), total_numel * sizeof(float), cudaMemcpyHostToDevice),
       "v72 upload master_f32");

    f32 = bind_ptrs(master_f32, cfg, enable_qboost_4seat, o);
    bf16 = bind_ptrs(weight_bf16, cfg, enable_qboost_4seat, o);
    grad = bind_ptrs(grad_f32, cfg, enable_qboost_4seat, o);
    ema = bind_ptrs(ema_f32, cfg, enable_qboost_4seat, o);
    if (ema_f32 != nullptr) {
        ck(cudaMemcpy(ema_f32, master_f32, total_numel * sizeof(float), cudaMemcpyDeviceToDevice),
           "v72 init ema");
    }
    if (cfg.enable_s3_equiv) {
        v72_project_s3_equiv(*this, nullptr);
    }
    refresh_hyperball_radii(nullptr);
    sync_bf16_from_f32(nullptr);
    ck(cudaDeviceSynchronize(), "v72 sync init");
}

void V72ModelParams::snapshot_init_f32(cudaStream_t stream) {
    if (master_f32 == nullptr || total_numel == 0U) {
        return;
    }
    if (init_f32 == nullptr) {
        ck(cudaMalloc(&init_f32, total_numel * sizeof(float)), "v72 malloc init_f32");
    }
    ck(cudaMemcpyAsync(
           init_f32,
           master_f32,
           total_numel * sizeof(float),
           cudaMemcpyDeviceToDevice,
           stream
       ),
       "v72 snapshot init_f32");
}

}  // namespace hydra3::v72
