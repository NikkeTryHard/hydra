#include "v72_search_r34_state.cuh"

namespace hydra3::v72 {

void SearchR34Run::detect_agari_cert_indices() {
    cert_top_idx = -1;
    cert_bottom_idx = -1;
    if (cfg.enable_agari_certified) {
        if (tsumo_idx >= 0 &&
            stg.oorasu.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
            cert_top_idx = tsumo_idx;
        } else if (
            ron_idx >= 0 && stg.oorasu.ron_cert == static_cast<std::uint8_t>(AgariCert::CertTop)
        ) {
            cert_top_idx = ron_idx;
        }
        if (cert_top_idx < 0 && A >= 2 && tsumo_idx >= 0 && stg.oorasu.live_wall > 0U &&
            stg.oorasu.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertBottom)) {
            cert_bottom_idx = tsumo_idx;
        }
    }
}

void SearchR34Run::apply_cert_bottom_mask(V72SearchR34Result& out_res) {
    if (cert_bottom_idx < 0 || A < 2) {
        return;
    }
    out_res.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertBottom);
    out_res.base.sigma_star[cert_bottom_idx] = 0.0F;
    float sm = 0.0F;
    int best_i = (cert_bottom_idx == 0) ? 1 : 0;
    float best_p = -1.0F;
    for (int i = 0; i < A; ++i) {
        if (i == cert_bottom_idx) {
            continue;
        }
        sm += out_res.base.sigma_star[i];
        if (out_res.base.sigma_star[i] > best_p) {
            best_p = out_res.base.sigma_star[i];
            best_i = i;
        }
    }
    if (sm > 1.0e-30F) {
        const float inv = 1.0F / sm;
        for (int i = 0; i < A; ++i) {
            out_res.base.sigma_star[i] *= inv;
        }
    } else {
        best_i = (cert_bottom_idx == 0) ? 1 : 0;
        float best_l = -1.0e30F;
        for (int i = 0; i < A; ++i) {
            if (i != cert_bottom_idx && out_res.base.actor_logits[i] > best_l) {
                best_l = out_res.base.actor_logits[i];
                best_i = i;
            }
        }
        out_res.base.sigma_star[best_i] = 1.0F;
    }
    out_res.base.best_idx = best_i;
    out_res.base.best_mahcu_action = cand_mahcu_all[best_i];
}

bool SearchR34Run::try_cert_top_early(V72SearchR34Result& out) {
    if (cert_top_idx < 0) {
        return false;
    }
    out.base.num_actions = A;
    out.base.best_idx = cert_top_idx;
    out.base.best_mahcu_action = cand_mahcu_all[cert_top_idx];
    out.base.sigma_star[cert_top_idx] = 1.0F;
    out.base.q_bar[cert_top_idx] = payoff_vec.u[0];
    out.base.v_god = payoff_vec.u[0];
    out.base.v_clairvoyant = payoff_vec.u[0];
    out.q_r3[cert_top_idx] = payoff_vec.u[0];
    out.q_r4[cert_top_idx] = payoff_vec.u[0];
    out.oorasu_active = is_oorasu;
    out.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertTop);
    fill_override_diag(out, cert_top_idx, 0, 0, 0, cfg.tau, false, false, 0.0F, 0.0F);
    return true;
}

bool SearchR34Run::run_rung3_oorasu() {
    // 5. Rung-3: Unpack valid B-Net/B1 worlds -> GPU-tile root1 -> inject -> exact DealInTable34!
    v72_r3_unpack_bnet_worlds_kernel<<<static_cast<unsigned int>(K_eff), 128U, 0U, stream>>>(
        {base_.last_worlds_dev(),
         d_valid_perm,
         d_opp_hands_,
         d_opp_aka_,
         d_wall_bag_,
         d_wall_aka_,
         d_world_seeds_,
         K_eff,
         cfg.rng_seed ^ 0x517CC1B727220A95ULL}
    );
    batch_worlds_->tile_worlds_from_async(*batch_root1_, 1, K_eff, stream);
    iv = {};
    iv.opp_hands_3x34 = d_opp_hands_;
    iv.opp_aka_3x3 = d_opp_aka_;
    iv.wall_bag_34 = d_wall_bag_;
    iv.wall_aka_3 = d_wall_aka_;
    iv.world_seeds = d_world_seeds_;
    iv.hero_seat = hero_seat_i;
    iv.num_worlds = K_eff;
    batch_worlds_->inject_belief_worlds_async(iv, stream);
    mahcu::OorasuDealInSpec oo_spec{};
    oo_spec.enabled = is_oorasu;
    for (int r = 0; r < 4; ++r) {
        oo_spec.payoff[r] = payoff_vec.u[r];
    }
    batch_worlds_
        ->compute_analytical_dealin_table_async(hero_seat_i, K_eff, d_dealin34_, stream, &oo_spec);

    std::memcpy(stg.q_in, res.base.q_bar, static_cast<Sz>(A) * 4U);
    std::memcpy(stg.actor_in, res.base.actor_logits, static_cast<Sz>(A) * 4U);
    ck(cudaMemcpyAsync(
           d_oorasu_,
           &stg.oorasu,
           sizeof(V72OorasuState),
           cudaMemcpyHostToDevice,
           stream
       ),
       "r34 oo");
    ck(cudaMemcpyAsync(
           d_r3_q_in_,
           stg.q_in,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyHostToDevice,
           stream
       ),
       "r34 qin");
    ck(cudaMemcpyAsync(
           d_r3_actor_in_,
           stg.actor_in,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyHostToDevice,
           stream
       ),
       "r34 ain");
    v72_r3_apply_dealin_and_oorasu_kernel<<<1U, 128U, 0U, stream>>>(
        {d_oorasu_,
         d_dealin34_,
         d_r3_q_in_,
         d_r3_actor_in_,
         d_eq_root_opt,
         d_root_desc_c_,
         d_r3_q_out_,
         d_r3_sigma_out_,
         d_r3_meta_out_,
         payoff_vec,
         A,
         cfg.dealin_blend,
         cfg.tau,
         cfg.beta,
         cfg.oorasu_tau,
         cfg.enable_agari_certified}
    );
    ck(cudaMemcpyAsync(
           &stg.dealin34,
           d_dealin34_,
           sizeof(mahcu::DealInTable34),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "r34 di d2h");
    ck(cudaMemcpyAsync(
           stg.q_out,
           d_r3_q_out_,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyDeviceToHost,
           stream
       ),
       "r34 q3 d2h");
    ck(cudaMemcpyAsync(
           stg.sigma_out,
           d_r3_sigma_out_,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyDeviceToHost,
           stream
       ),
       "r34 s3 d2h");
    ck(cudaMemcpyAsync(stg.meta4, d_r3_meta_out_, 16U, cudaMemcpyDeviceToHost, stream),
       "r34 m3 d2h");
    ck(cudaStreamSynchronize(stream), "r34 r3 sync");

    res.dealin34 = stg.dealin34;
    for (int i = 0; i < A; ++i) {
        res.q_r3[i] = stg.q_out[i];
        res.base.q_bar[i] = stg.q_out[i];
        res.base.sigma_star[i] = stg.sigma_out[i];
    }
    res.base.best_idx = static_cast<int>(stg.meta4[0] + 0.5F);
    res.base.best_mahcu_action = static_cast<int>(stg.meta4[1] + 0.5F);
    res.base.v_god = stg.meta4[2];
    if (cert_bottom_idx >= 0) {
        res.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertBottom);
    }

    eff_tau = (is_oorasu && cfg.oorasu_tau >= 0.0F) ? cfg.oorasu_tau : cfg.tau;
    rollout_model = (fast_opt != nullptr) ? fast_opt : (cfg.ataraxos_core ? &actor : nullptr);
    if (cfg.rung == V72Rung::Rung3DealInOorasu || rollout_model == nullptr ||
        cfg.rollout_depth <= 0) {
        apply_cert_bottom_mask(res);
        fill_override_diag(
            res,
            res.base.best_idx,
            worlds_valid_reported,
            K,
            0,
            eff_tau,
            true,
            false,
            0.0F,
            0.0F
        );
        return true;
    }
    if (cfg.ataraxos_core) {
        const auto& rc = rollout_model->cfg;
        if (rc.width != fast_cfg_.width || rc.depth != fast_cfg_.depth ||
            rc.heads != fast_cfg_.heads || rc.head_dim != fast_cfg_.head_dim ||
            rc.swiglu_ff != fast_cfg_.swiglu_ff ||
            rc.enable_attn_res != fast_cfg_.enable_attn_res ||
            rc.enable_event_gru != fast_cfg_.enable_event_gru ||
            rc.enable_graph_bias != fast_cfg_.enable_graph_bias ||
            rc.enable_smolgen != fast_cfg_.enable_smolgen ||
            rc.rec_core_start != fast_cfg_.rec_core_start ||
            rc.rec_core_len != fast_cfg_.rec_core_len || rc.rec_loops != fast_cfg_.rec_loops) {
            throw std::invalid_argument(
                "V72SearchR34Engine::search_state: rollout_model->cfg does not match fast_cfg_"
            );
        }
    }
    return false;
}

}  // namespace hydra3::v72
