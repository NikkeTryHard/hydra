#include "v72_search_r34_state.cuh"

namespace hydra3::v72 {

SearchR34Run::SearchR34Run(
    int& max_worlds__in,
    int& max_roll_lanes__in,
    mahcu::Tables& host_tables_view__in,
    V72ModelConfig& fast_cfg__in,
    V72SearchEngine& base__in,
    std::unique_ptr<mahcu::CudaBatch>& batch_root1__in,
    std::unique_ptr<mahcu::CudaBatch>& batch_worlds__in,
    std::unique_ptr<mahcu::CudaBatch>& batch_roll__in,
    V72ModelWorkspace& ws_fast__in,
    V72ModelWorkspace& ws_leaf_q__in,
    std::uint16_t*& d_root_tok71__in,
    std::uint16_t*& d_root_tok72__in,
    std::int8_t*& d_root_desc_d__in,
    std::int8_t*& d_root_desc_c__in,
    std::uint32_t*& d_root_ev__in,
    std::int32_t*& d_root_evl__in,
    float*& d_root_rows4__in,
    float*& d_root_cols37__in,
    std::uint8_t*& d_root_forbid__in,
    float*& d_root_eq_logits__in,
    std::uint8_t*& d_opp_hands__in,
    std::uint8_t*& d_opp_aka__in,
    std::uint8_t*& d_wall_bag__in,
    std::uint8_t*& d_wall_aka__in,
    std::uint64_t*& d_world_seeds__in,
    int*& d_world_perm__in,
    std::uint8_t*& h_world_valid_pin__in,
    mahcu::DealInTable34*& d_dealin34__in,
    V72OorasuState*& d_oorasu__in,
    float*& d_r3_q_in__in,
    float*& d_r3_actor_in__in,
    float*& d_r3_q_out__in,
    float*& d_r3_sigma_out__in,
    float*& d_r3_meta_out__in,
    std::uint16_t*& d_roll_tok71__in,
    std::uint16_t*& d_roll_tok72__in,
    std::uint16_t*& d_roll_priv__in,
    std::int8_t*& d_roll_desc_d__in,
    std::int8_t*& d_roll_desc_c__in,
    std::uint32_t*& d_roll_offs__in,
    std::uint8_t*& d_roll_lc__in,
    std::uint32_t*& d_roll_tc2__in,
    std::uint32_t*& d_roll_ev__in,
    std::int32_t*& d_roll_evl__in,
    std::int32_t*& d_roll_acts__in,
    std::int32_t*& d_cand_mahcu__in,
    mahcu::LaneRolloutMeta*& d_roll_meta__in,
    std::uint16_t*& d_latched_priv__in,
    mahcu::LaneRolloutMeta*& d_latched_meta__in,
    std::uint32_t*& d_latched_ev__in,
    std::int32_t*& d_latched_evl__in,
    std::uint8_t*& d_lane_latched__in,
    std::uint8_t*& d_roll_done__in,
    int*& d_roll_world_orig__in,
    std::uint32_t*& d_latch_cnt__in,
    float*& d_leaf_util__in,
    float*& d_bayes_ll__in,
    float*& d_bayes_w__in,
    float*& d_bayes_meta2__in,
    std::int32_t*& d_bayes_tgt_act__in,
    int*& d_bayes_world_idx__in,
    std::uint32_t*& h_tc2_pin__in,
    std::uint32_t*& h_latch_cnt_pin__in,
    float*& h_leaf_util_pin__in,
    float*& h_q_kxa_pin__in,
    float*& h_bayes_w_pin__in,
    float*& h_bayes_meta2_pin__in,
    std::uint8_t*& h_worlds_pin__in,
    const V72ModelParams& actor_in,
    const V72ModelParams* privq_opt_in,
    const BNetV72Params* bnet_opt_in,
    const V72ModelParams* fast_opt_in,
    const mahcu::State& root_state_in,
    const V72SearchR34Config& cfg_in,
    cudaStream_t stream_in,
    R34PinStage& stg_in
)
    : max_worlds_(max_worlds__in),
      max_roll_lanes_(max_roll_lanes__in),
      host_tables_view_(host_tables_view__in),
      fast_cfg_(fast_cfg__in),
      base_(base__in),
      batch_root1_(batch_root1__in),
      batch_worlds_(batch_worlds__in),
      batch_roll_(batch_roll__in),
      ws_fast_(ws_fast__in),
      ws_leaf_q_(ws_leaf_q__in),
      d_root_tok71_(d_root_tok71__in),
      d_root_tok72_(d_root_tok72__in),
      d_root_desc_d_(d_root_desc_d__in),
      d_root_desc_c_(d_root_desc_c__in),
      d_root_ev_(d_root_ev__in),
      d_root_evl_(d_root_evl__in),
      d_root_rows4_(d_root_rows4__in),
      d_root_cols37_(d_root_cols37__in),
      d_root_forbid_(d_root_forbid__in),
      d_root_eq_logits_(d_root_eq_logits__in),
      d_opp_hands_(d_opp_hands__in),
      d_opp_aka_(d_opp_aka__in),
      d_wall_bag_(d_wall_bag__in),
      d_wall_aka_(d_wall_aka__in),
      d_world_seeds_(d_world_seeds__in),
      d_world_perm_(d_world_perm__in),
      h_world_valid_pin_(h_world_valid_pin__in),
      d_dealin34_(d_dealin34__in),
      d_oorasu_(d_oorasu__in),
      d_r3_q_in_(d_r3_q_in__in),
      d_r3_actor_in_(d_r3_actor_in__in),
      d_r3_q_out_(d_r3_q_out__in),
      d_r3_sigma_out_(d_r3_sigma_out__in),
      d_r3_meta_out_(d_r3_meta_out__in),
      d_roll_tok71_(d_roll_tok71__in),
      d_roll_tok72_(d_roll_tok72__in),
      d_roll_priv_(d_roll_priv__in),
      d_roll_desc_d_(d_roll_desc_d__in),
      d_roll_desc_c_(d_roll_desc_c__in),
      d_roll_offs_(d_roll_offs__in),
      d_roll_lc_(d_roll_lc__in),
      d_roll_tc2_(d_roll_tc2__in),
      d_roll_ev_(d_roll_ev__in),
      d_roll_evl_(d_roll_evl__in),
      d_roll_acts_(d_roll_acts__in),
      d_cand_mahcu_(d_cand_mahcu__in),
      d_roll_meta_(d_roll_meta__in),
      d_latched_priv_(d_latched_priv__in),
      d_latched_meta_(d_latched_meta__in),
      d_latched_ev_(d_latched_ev__in),
      d_latched_evl_(d_latched_evl__in),
      d_lane_latched_(d_lane_latched__in),
      d_roll_done_(d_roll_done__in),
      d_roll_world_orig_(d_roll_world_orig__in),
      d_latch_cnt_(d_latch_cnt__in),
      d_leaf_util_(d_leaf_util__in),
      d_bayes_ll_(d_bayes_ll__in),
      d_bayes_w_(d_bayes_w__in),
      d_bayes_meta2_(d_bayes_meta2__in),
      d_bayes_tgt_act_(d_bayes_tgt_act__in),
      d_bayes_world_idx_(d_bayes_world_idx__in),
      h_tc2_pin_(h_tc2_pin__in),
      h_latch_cnt_pin_(h_latch_cnt_pin__in),
      h_leaf_util_pin_(h_leaf_util_pin__in),
      h_q_kxa_pin_(h_q_kxa_pin__in),
      h_bayes_w_pin_(h_bayes_w_pin__in),
      h_bayes_meta2_pin_(h_bayes_meta2_pin__in),
      h_worlds_pin_(h_worlds_pin__in),
      actor(actor_in),
      privq_opt(privq_opt_in),
      bnet_opt(bnet_opt_in),
      fast_opt(fast_opt_in),
      root_state(root_state_in),
      cfg(cfg_in),
      stream(stream_in),
      stg(stg_in) {}

bool SearchR34Run::try_voi_shortcuts(V72SearchR34Result& out) {
    if (A == 1 || cfg.rung == V72Rung::Rung0 || privq_opt == nullptr) {
        V72SearchConfig bc{
            V72SearchMode::Rung0,
            0,
            cfg.tau,
            cfg.beta,
            cfg.world_temp,
            cfg.rng_seed,
            payoff_vec
        };
        out.base = base_.search_decision(actor, nullptr, nullptr, st_in, bc, stream);
        out.voi_skipped = (A == 1 && cfg.rung != V72Rung::Rung0);
        out.oorasu_active = is_oorasu;
        apply_cert_bottom_mask(out);
        fill_override_diag(out, out.base.best_idx, 0, 0, 0, cfg.tau, false, false, 0.0F, 0.0F);
        return true;
    }

    if (cfg.rung > V72Rung::Rung2BNet && !is_oorasu && cert_bottom_idx < 0 &&
        cfg.voi_skip_prob <= 1.0F) {
        V72SearchConfig r0_cfg{
            V72SearchMode::Rung0,
            0,
            cfg.tau,
            cfg.beta,
            cfg.world_temp,
            cfg.rng_seed,
            payoff_vec
        };
        const V72SearchResult r0 =
            base_.search_decision(actor, nullptr, nullptr, st_in, r0_cfg, stream);
        float mx = r0.actor_logits[0];
        for (int i = 1; i < A; ++i) {
            mx = std::max(mx, r0.actor_logits[i]);
        }
        float sm = 0.0F;
        for (int i = 0; i < A; ++i) {
            sm += std::exp(r0.actor_logits[i] - mx);
        }
        const float max_prior_p = 1.0F / std::max(sm, 1.0e-30F);
        if (max_prior_p >= cfg.voi_skip_prob) {
            out = V72SearchR34Result{};
            out.base = r0;
            out.voi_skipped = true;
            out.oorasu_active = false;
            fill_override_diag(out, out.base.best_idx, 0, 0, 0, cfg.tau, false, false, 0.0F, 0.0F);
            return true;
        }
    }
    return false;
}

V72SearchR34Result V72SearchR34Engine::search_state(
    const V72ModelParams& actor,
    const V72ModelParams* privq_opt,
    const BNetV72Params* bnet_opt,
    const V72ModelParams* fast_opt,
    const mahcu::State& root_state,
    const V72SearchR34Config& cfg,
    cudaStream_t stream
) {
    auto& stg = *static_cast<R34PinStage*>(h_stage_pin_);

    // Propagate VR-1B privq_factorization_a across ALL Rung-1/2/3/4 privileged encodings.
    const bool eff_fact_a = cfg.privq_factorization_a ||
        mahcu::cuda_detail::get_packet_v72_priv_factorization_a_tls() ||
        model_cfg_has_fact_a_r34(privq_opt);
    const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA fact_a_guard(eff_fact_a);

    SearchR34Run run(
        max_worlds_,
        max_roll_lanes_,
        host_tables_view_,
        fast_cfg_,
        base_,
        batch_root1_,
        batch_worlds_,
        batch_roll_,
        ws_fast_,
        ws_leaf_q_,
        d_root_tok71_,
        d_root_tok72_,
        d_root_desc_d_,
        d_root_desc_c_,
        d_root_ev_,
        d_root_evl_,
        d_root_rows4_,
        d_root_cols37_,
        d_root_forbid_,
        d_root_eq_logits_,
        d_opp_hands_,
        d_opp_aka_,
        d_wall_bag_,
        d_wall_aka_,
        d_world_seeds_,
        d_world_perm_,
        h_world_valid_pin_,
        d_dealin34_,
        d_oorasu_,
        d_r3_q_in_,
        d_r3_actor_in_,
        d_r3_q_out_,
        d_r3_sigma_out_,
        d_r3_meta_out_,
        d_roll_tok71_,
        d_roll_tok72_,
        d_roll_priv_,
        d_roll_desc_d_,
        d_roll_desc_c_,
        d_roll_offs_,
        d_roll_lc_,
        d_roll_tc2_,
        d_roll_ev_,
        d_roll_evl_,
        d_roll_acts_,
        d_cand_mahcu_,
        d_roll_meta_,
        d_latched_priv_,
        d_latched_meta_,
        d_latched_ev_,
        d_latched_evl_,
        d_lane_latched_,
        d_roll_done_,
        d_roll_world_orig_,
        d_latch_cnt_,
        d_leaf_util_,
        d_bayes_ll_,
        d_bayes_w_,
        d_bayes_meta2_,
        d_bayes_tgt_act_,
        d_bayes_world_idx_,
        h_tc2_pin_,
        h_latch_cnt_pin_,
        h_leaf_util_pin_,
        h_q_kxa_pin_,
        h_bayes_w_pin_,
        h_bayes_meta2_pin_,
        h_worlds_pin_,
        actor,
        privq_opt,
        bnet_opt,
        fast_opt,
        root_state,
        cfg,
        stream,
        stg
    );

    run.prepare_root_workspace();
    run.detect_agari_cert_indices();

    V72SearchR34Result cert_out{};
    if (run.try_cert_top_early(cert_out)) {
        return cert_out;
    }
    V72SearchR34Result voi_out{};
    if (run.try_voi_shortcuts(voi_out)) {
        return voi_out;
    }

    run.run_base_search();
    if (run.worlds_valid_reported == 0) {
        run.apply_cert_bottom_mask(run.res);
        run.fill_override_diag(
            run.res,
            run.res.base.best_idx,
            0,
            run.K,
            0,
            cfg.tau,
            false,
            false,
            0.0F,
            0.0F
        );
        return run.res;
    }

    run.init_world_tracking();
    run.run_bayes_reweight();
    run.compact_invalid_worlds();

    if (cfg.rung <= V72Rung::Rung2BNet) {
        run.apply_cert_bottom_mask(run.res);
        run.fill_override_diag(
            run.res,
            run.res.base.best_idx,
            run.worlds_valid_reported,
            run.K,
            0,
            cfg.tau,
            false,
            false,
            0.0F,
            0.0F
        );
        return run.res;
    }

    if (run.run_rung3_oorasu()) {
        return run.res;
    }

    run.prepare_rollout_plan();
    run.run_halving();
    return run.finalize_selection();
}

}  // namespace hydra3::v72
