#include "v72_search_r34_state.cuh"

namespace hydra3::v72 {

void SearchR34Run::prepare_root_workspace() {
    A = 0;
    ron_idx = -1;
    tsumo_idx = -1;
    std::memset(cand_mahcu_all, 0, sizeof(cand_mahcu_all));
    d_eq_root_opt = nullptr;
    st_in = {};
    // 1. Extract public-only Oorasu metadata + exact unseen conservation row/col sums (ZERO leakage!)
    v72_extract_public_search_state(
        root_state,
        host_tables_view_,
        stg.oorasu,
        stg.rows4,
        stg.cols37
    );
    is_oorasu = (stg.oorasu.round_num >= 7U);

    // Populate hard public forbid_4x37_opt from unseen[f] == 0 and empty-zone constraints.
    for (int z = 0; z < 4; ++z) {
        const bool z_empty = (stg.rows4[z] <= 0.5F);
        for (int f = 0; f < 37; ++f) {
            stg.forbid[z * 37 + f] = (z_empty || stg.cols37[f] <= 0.5F) ? 1U : 0U;
        }
    }

    // 2. Encode root public [39, 128] wire + legal descriptors + public events on GPU (B=1)
    batch_root1_->upload_state_broadcast_async(root_state, 1, stream);
    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = d_root_tok71_;
    pv.desc_i8 = d_root_desc_d_;
    pv.tok_v72_pub_bf16 = d_root_tok72_;
    pv.events_u32 = actor.cfg.enable_event_gru ? d_root_ev_ : nullptr;
    pv.event_lens = actor.cfg.enable_event_gru ? d_root_evl_ : nullptr;
    batch_root1_->encode_packet_v72_dense_async(pv, stream);
    ck(cudaMemcpyAsync(d_root_rows4_, stg.rows4, 16U, cudaMemcpyHostToDevice, stream), "r34 rows");
    ck(cudaMemcpyAsync(d_root_cols37_, stg.cols37, 148U, cudaMemcpyHostToDevice, stream),
       "r34 cols");
    ck(cudaMemcpyAsync(d_root_forbid_, stg.forbid, 148U, cudaMemcpyHostToDevice, stream),
       "r34 forbid");

    ck(cudaMemcpyAsync(
           stg.desc_d,
           d_root_desc_d_,
           sizeof(stg.desc_d),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "r34 dd");
    ck(cudaMemcpyAsync(&stg.evl, d_root_evl_, 4U, cudaMemcpyDeviceToHost, stream), "r34 evl");
    ck(cudaStreamSynchronize(stream), "r34 root sync");

    for (int a = 0; a < kMaxAct; ++a) {
        if (stg.desc_d[a * 16] >= 0) {
            std::memcpy(stg.desc_c + A * 16, stg.desc_d + a * 16, 16U);
            const int ma = static_cast<int>(stg.desc_d[a * 16]);
            cand_mahcu_all[A] = ma;
            if (ma == mahcu::kActionRon) {
                ron_idx = A;
            } else if (ma == mahcu::kActionTsumo) {
                tsumo_idx = A;
            }
            ++A;
        }
    }
    A = std::max(1, A);
    ck(cudaMemcpyAsync(
           d_root_desc_c_,
           stg.desc_c,
           static_cast<Sz>(A) * 16U,
           cudaMemcpyHostToDevice,
           stream
       ),
       "r34 dc h2d");

    if (cfg.beta > 0.0F && cfg.eq_logits_host_opt != nullptr) {
        ck(cudaMemcpyAsync(
               d_root_eq_logits_,
               cfg.eq_logits_host_opt,
               static_cast<Sz>(A) * 4U,
               cudaMemcpyHostToDevice,
               stream
           ),
           "r34 eq h2d");
        d_eq_root_opt = d_root_eq_logits_;
    }

    root_ev_len = std::clamp(static_cast<int>(stg.evl), 0, kV72MaxEvents);
    st_in.tok_v72_pub_bf16 = reinterpret_cast<const Bf16*>(d_root_tok72_);
    st_in.desc_i8 = d_root_desc_c_;
    st_in.legal_count = A;
    st_in.events_u32 = d_root_ev_;
    st_in.event_len = root_ev_len;
    st_in.row_sums_4 = d_root_rows4_;
    st_in.col_sums_37 = d_root_cols37_;
    st_in.forbid_4x37_opt = d_root_forbid_;
    st_in.eq_logits_opt = d_eq_root_opt;

    payoff_vec = v72_payoff_vec(cfg.utility_mode, cfg.uma_lambda);

    hero_seat_i = static_cast<int>(stg.oorasu.hero_seat) & 3;
    root_sc4 = Scores4{
        stg.oorasu.scores[0],
        stg.oorasu.scores[1],
        stg.oorasu.scores[2],
        stg.oorasu.scores[3]
    };
    root_iw_pack = static_cast<U32>(stg.oorasu.init_wind[0] & 3U) |
        (static_cast<U32>(stg.oorasu.init_wind[1] & 3U) << 8U) |
        (static_cast<U32>(stg.oorasu.init_wind[2] & 3U) << 16U) |
        (static_cast<U32>(stg.oorasu.init_wind[3] & 3U) << 24U);
    root_hero_rank = compute_rank_s4(root_sc4, root_iw_pack, hero_seat_i);
    root_opp_riichi_cnt = 0;
    for (int rel = 1; rel <= 3; ++rel) {
        if (root_state.players.riichi[(hero_seat_i + rel) & 3] != 0) {
            ++root_opp_riichi_cnt;
        }
    }
}

void SearchR34Run::fill_override_diag(
    V72SearchR34Result& out_res,
    int chall_idx_arg,
    int worlds_valid_arg,
    int worlds_total_arg,
    int r_depth_arg,
    float tau_arg,
    bool has_r3,
    bool has_r4,
    float paired_se_arg,
    float paired_z_raw_arg
) {
    V72OverrideGateRecord rec{};
    int p_idx = 0;
    float mp_a = out_res.base.actor_logits[0];
    for (int i = 1; i < A; ++i) {
        if (out_res.base.actor_logits[i] > mp_a) {
            mp_a = out_res.base.actor_logits[i];
            p_idx = i;
        }
    }
    float sum_e = 0.0F;
    for (int i = 0; i < A; ++i) {
        sum_e += std::exp(out_res.base.actor_logits[i] - mp_a);
    }
    const float lzp_a = mp_a + std::log(std::max(sum_e, 1.0e-30F));
    const float inv_s = 1.0F / std::max(sum_e, 1.0e-30F);
    float top2_p = 0.0F;
    float second_logit = -1.0e30F;
    float ent = 0.0F;
    for (int i = 0; i < A; ++i) {
        const float lp = out_res.base.actor_logits[i] - lzp_a;
        const float pi = std::exp(out_res.base.actor_logits[i] - mp_a) * inv_s;
        if (pi > 1.0e-30F) {
            ent -= pi * lp;
        }
        if (i != p_idx && out_res.base.actor_logits[i] > second_logit) {
            second_logit = out_res.base.actor_logits[i];
            top2_p = pi;
        }
    }
    const int c_idx = std::clamp(chall_idx_arg, 0, A - 1);
    const int f_idx = std::clamp(out_res.base.best_idx, 0, A - 1);
    auto kind_of = [&](int idx) -> int {
        return static_cast<int>(
            stg.desc_c[static_cast<Sz>(idx) * 16U + mahcu::token_wire_detail::kActionKind]
        );
    };
    auto dealin_of = [&](int idx) -> float {
        if (!has_r3) {
            return 0.0F;
        }
        const std::int8_t* d = stg.desc_c + static_cast<Sz>(idx) * 16U;
        const int kind = static_cast<int>(d[mahcu::token_wire_detail::kActionKind]);
        const int face = static_cast<int>(d[mahcu::token_wire_detail::kActionPrimaryFace]);
        const bool disc_like =
            (kind == mahcu::token_wire_detail::kKindDiscard ||
             kind == mahcu::token_wire_detail::kKindTsumogiri ||
             kind == mahcu::token_wire_detail::kKindRiichiDiscard);
        return (disc_like && face >= 0 && face < 34) ? out_res.dealin34.deal_in_prob[face] : 0.0F;
    };

    rec.prior_idx = p_idx;
    rec.prior_mahcu_action = cand_mahcu_all[p_idx];
    rec.challenger_idx = c_idx;
    rec.challenger_mahcu_action = cand_mahcu_all[c_idx];
    rec.final_mahcu_action = cand_mahcu_all[f_idx];
    rec.action_kind_prior = kind_of(p_idx);
    rec.action_kind_challenger = kind_of(c_idx);
    rec.would_override = (c_idx != p_idx);
    rec.did_override = (f_idx != p_idx);
    rec.prior_top1_prob = inv_s;
    rec.prior_top2_prob = (A >= 2) ? top2_p : 0.0F;
    rec.prior_entropy = std::max(0.0F, ent);
    rec.prior_log_gap = (A >= 2) ? std::max(0.0F, mp_a - second_logit) : 0.0F;
    rec.num_legal_actions = A;
    rec.q_r3_gap = has_r3 ? (out_res.q_r3[c_idx] - out_res.q_r3[p_idx])
                          : (out_res.base.q_bar[c_idx] - out_res.base.q_bar[p_idx]);
    rec.q_r4_gap = has_r4 ? (out_res.q_r4[c_idx] - out_res.q_r4[p_idx]) : 0.0F;
    const float q_gap_use = has_r4 ? rec.q_r4_gap : rec.q_r3_gap;
    const float lp_c = out_res.base.actor_logits[c_idx] - lzp_a;
    const float lp_p = out_res.base.actor_logits[p_idx] - lzp_a;
    rec.god_score_gap = (tau_arg > 1.0e-5F) ? (tau_arg * (lp_c - lp_p) + q_gap_use) : q_gap_use;
    rec.paired_se = paired_se_arg;
    rec.paired_z_raw = paired_z_raw_arg;
    rec.sparta_z_vs_prior = out_res.sparta_z_vs_prior;
    rec.jensen_gap = out_res.base.jensen_gap;
    rec.worlds_valid = worlds_valid_arg;
    rec.worlds_total = worlds_total_arg;
    rec.rollout_depth = r_depth_arg;
    rec.rollout_plies = out_res.total_rollout_plies;
    rec.tau_used = tau_arg;
    rec.round_num = static_cast<int>(stg.oorasu.round_num);
    rec.honba = static_cast<int>(stg.oorasu.honba);
    rec.kyotaku = static_cast<int>(stg.oorasu.kyotaku);
    rec.live_wall = static_cast<int>(stg.oorasu.live_wall);
    rec.hero_rank = root_hero_rank;
    rec.is_oorasu = is_oorasu;
    rec.opp_riichi_count = root_opp_riichi_cnt;
    rec.hero_riichi = (stg.oorasu.hero_riichi != 0U);
    rec.dealin_prob_prior = dealin_of(p_idx);
    rec.dealin_prob_challenger = dealin_of(c_idx);
    rec.agari_cert_applied = out_res.agari_cert_applied;
    rec.bayes_beta_star = out_res.bayes_beta_star;
    rec.bayes_ess_ratio = out_res.bayes_ess_ratio;
    rec.bayes_n_events = out_res.bayes_n_events;
    rec.bayes_ms = out_res.bayes_ms;
    out_res.override_diag = rec;
}

bool SearchR34Run::cfg_matches_fast(const V72ModelConfig& rc) noexcept {
    return rc.width == fast_cfg_.width && rc.depth == fast_cfg_.depth &&
        rc.heads == fast_cfg_.heads && rc.head_dim == fast_cfg_.head_dim &&
        rc.swiglu_ff == fast_cfg_.swiglu_ff && rc.enable_attn_res == fast_cfg_.enable_attn_res &&
        rc.enable_event_gru == fast_cfg_.enable_event_gru &&
        rc.enable_graph_bias == fast_cfg_.enable_graph_bias &&
        rc.enable_smolgen == fast_cfg_.enable_smolgen &&
        rc.rec_core_start == fast_cfg_.rec_core_start &&
        rc.rec_core_len == fast_cfg_.rec_core_len && rc.rec_loops == fast_cfg_.rec_loops;
}

}  // namespace hydra3::v72
