#include "rl_internal.cuh"

namespace hydra3::v72::rl {

void RlRolloutArena::allocate(
    int horizon,
    int games,
    int pmult,
    bool alloc_bc_logp,
    int ev_s_in,
    bool wire_v7,
    bool alloc_reading,
    bool alloc_cand_target,
    bool alloc_actor_qpub,
    bool alloc_actor_vh_priv,
    int hl_bins
) {
    T = horizon;
    B = games;
    pack_mult = std::max(1, pmult);
    ev_stride = (ev_s_in > 0) ? ev_s_in : kV72MaxEvents;
    is_v73 = wire_v7;
    cap_cands = static_cast<U32>(B) * 64U;
    const Sz t = static_cast<Sz>(T);
    const Sz b = static_cast<Sz>(B);
    const Sz cc = static_cast<Sz>(cap_cands);
    const Sz pm = static_cast<Sz>(pack_mult);
    const Sz ev_s = static_cast<Sz>(ev_stride);
    auto mal = [](auto*& p, Sz n) {
        ck(cudaMalloc(&p, n * sizeof(*p)), "rl malloc");
        ck(cudaMemset(p, 0, n * sizeof(*p)), "rl memset");
    };
    mal(tok71_tmp, b * 39U * 64U);
    mal(desc_dense_tmp, b * static_cast<Sz>(kMaxActV71) * 16U);
    mal(b2_wait_u64_tmp, b * 3U);
    mal(b2_danger_u64_tmp, b * 3U);
    mal(boot_pub_tmp, b * static_cast<Sz>(kV72PublicWireFloats));
    mal(boot_priv_tmp, b * static_cast<Sz>(kV72PrivWireFloats));
    mal(boot_ev_tmp, b * ev_s);
    mal(boot_evl_tmp, b);
    mal(boot_cur_player, b);
    mal(boot_rank4_abs, b * 16U);
    mal(d_tc_tmp, 2U);
    mal(actions_tmp, b);
    mal(meta_pre, b);
    mal(meta_post, b);

    mal(tok_pub, t * b * static_cast<Sz>(kV72PublicWireFloats));
    mal(tok_priv, t * b * static_cast<Sz>(kV72PrivWireFloats));
    if (is_v73) {
        constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
        constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
        mal(tok_ext, t * b * kExtFloats);
        mal(boot_tok_ext, b * kExtFloats);
        mal(cand_feat_d, b * static_cast<Sz>(kMaxActV71) * kCfCols);
        mal(cand_feat_c, t * cc * kCfCols);
        if (pack_mult > 1) {
            mal(pack_cand_feat, cc * pm * kCfCols);
        }
    }
    mal(events_u32, t * b * ev_s);
    mal(event_lens, t * b);
    mal(desc_compact, t * cc * 16U);
    if (alloc_reading) {
        mal(reading_opp, t * b * 3U * static_cast<Sz>(kV73ReadingOppDim));
        mal(reading_tile, t * b * 34U * static_cast<Sz>(kV73ReadingTileDim));
    }
    if (alloc_cand_target) {
        mal(cand_target_mb, cc * pm * static_cast<Sz>(kV73CandTargetDim));
        mal(cand_target_mask_mb, cc * pm);
    }
    if (alloc_actor_qpub) {
        mal(priv_q_rk4_bf16, t * cc * 4U);
        if (pack_mult > 1) {
            mal(pack_priv_q_rk4_bf16, cc * pm * 4U);
        }
        mal(d_q_pub_mb, cc * pm * 4U);
    }
    if (alloc_actor_vh_priv) {
        mal(priv_v_rk4_bf16, t * b * 16U);
        mal(priv_v_hlg_bf16, t * b * static_cast<Sz>(std::max(1, hl_bins)));
        mal(actor_rk4_blend_mb, b * pm * 16U);
    }
    mal(offsets, t * b);
    mal(lc, t * b);
    mal(old_logp, t * cc);
    mal(ema_logp, t * cc);
    if (alloc_bc_logp) {
        mal(bc_logp, t * cc);
    }
    mal(q_priv, t * cc);
    mal(chosen_idx, t * b);
    mal(cat_win, t * b);
    mal(v_exp, t * b);
    mal(q_chosen, t * b);
    mal(v_rk4_act, t * b * 4U);
    mal(actor_seat, t * b);
    mal(valid_step, t * b);
    mal(round_id, t * b);
    mal(rewards4, t * b * 4U);
    mal(ds4_pts, t * b * 4U);
    mal(term_done, t * b);
    mal(kyoku_done, t * b);
    mal(term_rank4_abs, t * b * 4U);
    mal(adv, t * b);
    mal(ret, t * b);
    mal(b1_counts, t * b * 148U);
    mal(b1_rows, t * b * 4U);
    mal(b1_cols, t * b * 37U);
    mal(b2_wait, t * b * 102U);
    mal(b2_danger, t * b * 102U);
    mal(rank4_soft_tgt, t * b * 16U);
    mal(hlgauss_tgt, t * b);
    mal(hlgauss_mask, t * b);

    if (pack_mult > 1) {
        mal(pack_offsets, b * pm);
        mal(pack_desc, cc * pm * 16U);
        mal(pack_old_logp, cc * pm);
        mal(pack_ema_logp, cc * pm);
        if (alloc_bc_logp) {
            mal(pack_bc_logp, cc * pm);
        }
        mal(pack_q_priv, cc * pm);
    }
    mal(d_logits_ext, cc * pm);
    mal(q_tgt_mb, cc * pm);
    mal(q_mask_mb, cc * pm);
    mal(q_rk4_tgt_mb, cc * pm * 4U);
    mal(q_rk4_mask_mb, cc * pm);
    mal(q_pair_grad_mb, cc * pm);
    mal(rl_loss2, 2U);
    mal(ppo_diag6, 6U);
    mal(reg_metrics6, 6U);
    mal(actor_loss7, 7U);
    mal(critic_loss7, 7U);
    mal(replay_loss7, 7U);
    mal(critic_ev_stats6, 6U);
    mal(ema_rel_diff2, 2U);
    mal(stage_critic_ev15, 15U);
    mal(cat_ent_stats8, 8U);
    mal(eg_norm_stats3, 3U);
    mal(style_stats7, 7U);
    mal(game_stats4, 4U);
    mal(lane_lid, b);
    mal(lane_lambda, b * pm);
    mal(opp_seat_model, b * 4U);
    mal(opp_actions_tmp, b);
    mal(hero_mask, t * b);
    mal(voi_tmp, b);
    mal(voi_stats3, 3U);
    mal(sd_count, 1U);

    ck(cudaMallocHost(&h_tc_pinned, 2U * sizeof(U32)), "rl host tc2");
    ck(cudaMallocHost(&h_metrics_pinned, 56U * sizeof(float)), "rl host metrics");
    ck(cudaMallocHost(&h_sd_pinned, 20U * sizeof(U32)), "rl host sd");
    ck(cudaMallocHost(&h_diag_f64_pinned, 34U * sizeof(double)), "rl host f64");
}

void RlRolloutArena::allocate_league(int slice_start, int slice_len, U32 opp_cap) {
    const Sz t = static_cast<Sz>(T);
    const Sz b = static_cast<Sz>(B);
    const Sz cc = static_cast<Sz>(cap_cands);
    auto mal = [](auto*& p, Sz n) {
        ck(cudaMalloc(&p, n * sizeof(*p)), "rl league malloc");
        ck(cudaMemset(p, 0, n * sizeof(*p)), "rl league memset");
    };
    mal(opp_chosen_idx_tmp, b);
    mal(opp_logp_tmp, cc);
    mal(beh_logp, t * cc);
    mal(hero_cnt_t_dev, t);
    ck(cudaMallocHost(&h_hero_cnt_t, t * sizeof(U32)), "rl league pin hero_cnt");
    ck(cudaEventCreateWithFlags(&hero_cnt_ev, cudaEventDisableTiming), "rl hero_cnt_ev");
    league_slice_start = slice_start;
    league_slice_len = slice_len;
    use_league_slice = (slice_start > 0 && slice_len >= 256);
    opp_cap_cands = (use_league_slice && opp_cap > 0U) ? opp_cap : cap_cands;
    if (use_league_slice) {
        const Sz occ = static_cast<Sz>(opp_cap_cands);
        const Sz sl = static_cast<Sz>(league_slice_len);
        mal(opp_desc_c, occ * 16U);
        if (is_v73) {
            mal(opp_cand_feat_c, occ * static_cast<Sz>(kV73CandFeatCols));
        }
        mal(opp_offsets, sl);
        mal(d_tc_opp, 1U);
        ck(cudaMallocHost(&h_tc_opp_pin, sizeof(U32)), "rl league pin tc_opp");
        ck(cudaEventCreateWithFlags(&league_tc_ev, cudaEventDisableTiming), "rl league_tc_ev");
    }
}

void RlRolloutArena::allocate_vr(
    bool qboost4,
    bool unify_trunc,
    bool adaptive_cstar,
    int tv_batch_sz
) {
    const Sz t = static_cast<Sz>(T);
    const Sz b = static_cast<Sz>(B);
    const Sz cc = static_cast<Sz>(cap_cands);
    const Sz pm = static_cast<Sz>(pack_mult);
    auto mal = [](auto*& p, Sz n) {
        ck(cudaMalloc(&p, n * sizeof(*p)), "rl vr malloc");
        ck(cudaMemset(p, 0, n * sizeof(*p)), "rl vr memset");
    };
    if (qboost4) {
        mal(v_exp4_rel, t * b * 4U);
        mal(q_chosen4_rel, t * b * 4U);
        mal(adv_raw, t * b);
        mal(opp_cv_unit, t * b);
        mal(cstar_opp_stats5, 5U);
        ck(cudaMallocHost(&h_cstar_opp5, 5U * sizeof(double)), "rl host cstar_opp5");
        ck(cudaEventCreateWithFlags(&cstar_opp_ev, cudaEventDisableTiming), "rl cstar_opp_ev");
        mal(q_rk4_opp_tgt_mb, cc * pm * 12U);
        mal(q_rk4_opp_mask_mb, cc * pm);
        if (tv_batch_sz > 0) {
            mal(tv_q_rk4_opp_mb, static_cast<Sz>(tv_batch_sz) * 12U);
        }
    }
    if (unify_trunc) {
        mal(boot_desc_c, cc * 16U);
        if (is_v73) {
            mal(boot_cand_feat_c, cc * static_cast<Sz>(kV73CandFeatCols));
        }
        mal(boot_offs, b);
        mal(boot_lc, b);
        mal(boot_beh_logp, cc);
        mal(boot_v_exp_abs, b * 4U);
    }
    if (adaptive_cstar) {
        mal(cstar_stats8, 8U);
        ck(cudaMallocHost(&h_cstar_pinned, 8U * sizeof(float)), "rl host cstar8");
    }
}

void RlRolloutArena::allocate_vr2(bool aivat_in_rl, bool dual_aivat_batch, int imag_cap_in) {
    if (!aivat_in_rl && imag_cap_in <= 0) {
        return;
    }
    const Sz t = static_cast<Sz>(T);
    const Sz b = static_cast<Sz>(B);
    auto mal = [](auto*& p, Sz n) {
        ck(cudaMalloc(&p, n * sizeof(*p)), "rl vr2 malloc");
        ck(cudaMemset(p, 0, n * sizeof(*p)), "rl vr2 memset");
    };
    mal(chance_cv4, t * b * 4U);
    mal(score_wt, t * b);
    mal(aivat_delta_ch, t * b * 4U * static_cast<Sz>(kV72Vr2RidgeDim));
    mal(aivat_w_lag, static_cast<Sz>(kV72Vr2RidgeDim));
    mal(aivat_gram463, static_cast<Sz>(kV72Vr2GramDoubles));
    ck(cudaMallocHost(&h_aivat_gram_pinned, static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double)),
       "rl host vr2 gram");
    ck(cudaMallocHost(&h_aivat_w_pinned, static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float)),
       "rl host vr2 w");
    ck(cudaEventCreateWithFlags(&aivat_gram_ev, cudaEventDisableTiming), "rl vr2 ev");
    if (aivat_in_rl) {
        mal(aivat_states, 4U * b);
        if (dual_aivat_batch) {
            mal(aivat_states_b, 4U * b);
        }
    }
    if (imag_cap_in > 0) {
        imag_cap = imag_cap_in;
        const Sz ic = static_cast<Sz>(imag_cap);
        mal(kd_t, ic);
        mal(kd_g, ic);
        mal(kd_dealer, ic);
        mal(kd_cnt, 1U);
        ck(cudaMallocHost(&h_kd_cnt_pinned, sizeof(U32)), "rl host kd_cnt");
        mal(imag_tok71, ic * 39U * 64U);
        mal(imag_desc_dense, ic * static_cast<Sz>(kMaxActV71) * 16U);
        mal(imag_tok_pub, ic * static_cast<Sz>(kV72PublicWireFloats));
        mal(imag_tok_priv, ic * static_cast<Sz>(kV72PrivWireFloats));
        if (is_v73) {
            mal(imag_tok_ext, ic * static_cast<Sz>(kV72SeqLen * kV73TokExtCols));
        }
        mal(imag_v_real, ic * 4U);
        mal(imag_v_sum, ic * 4U);
    }
}

void RlRolloutArena::allocate_regret(int num_f, bool need_blend) {
    const Sz t = static_cast<Sz>(T);
    const Sz cc = static_cast<Sz>(cap_cands);
    const Sz pm = static_cast<Sz>(pack_mult);
    auto mal = [](auto*& p, Sz n) {
        ck(cudaMalloc(&p, n * sizeof(*p)), "rl regret malloc");
        ck(cudaMemset(p, 0, n * sizeof(*p)), "rl regret memset");
    };
    mal(regret_priv, t * cc);
    mal(regret_grad_mb, cc * pm);
    mal(regret_metrics2, 2U);
    if (need_blend) {
        mal(dr_blend_buf, t * cc);
    }
    if (num_f > 0) {
        mal(fork_d_a, static_cast<Sz>(num_f));
        mal(fork_d_b, static_cast<Sz>(num_f));
    }
}

}  // namespace hydra3::v72::rl
