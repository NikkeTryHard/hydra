#include "rl_internal.cuh"

namespace hydra3::v72::rl {

void RlRolloutArena::allocate_forks(int num_f, int games_b) {
    if (num_f <= 0) {
        return;
    }
    fork_cap = num_f;
    const Sz f = static_cast<Sz>(num_f);
    const Sz f2 = 2U * f;
    auto mal = [](auto*& p, Sz n) {
        ck(cudaMalloc(&p, n * sizeof(*p)), "rl fork malloc");
        ck(cudaMemset(p, 0, n * sizeof(*p)), "rl fork memset");
    };
    mal(fork_keys_b, static_cast<Sz>(games_b));
    mal(fork_src_lane, f);
    mal(fork_src_t, f);
    mal(fork_is_unif, f);
    mal(fork_valid, f);
    mal(fork_alt_idx, f);
    mal(fork_alt_qprob, f);
    mal(fork_root_seat, f);
    mal(fork_c_a, f);
    mal(fork_c_b, f);
    mal(fork_g_a, f);
    mal(fork_g_b, f);
    mal(fork_rk4_a, f * 4U);
    mal(fork_rk4_b, f * 4U);
    mal(fork_actions_2f, f2);
    mal(fork_done_2f, f2);
    mal(fork_acc_r_2f, f2);
    mal(fork_steps_2f, f2);
    mal(fork_term_rk4_2f, f2 * 4U);
    mal(fork_meta_pre, f2);
    mal(fork_meta_post, f2);
    mal(fork_cur_p, f2);
    mal(fork_boot_rk4, f2 * 16U);
    mal(fork_desc_c, f2 * 64U * 16U);
    if (is_v73) {
        mal(fork_cand_feat_c, f2 * 64U * static_cast<Sz>(kV73CandFeatCols));
    }
    mal(fork_offs, f2);
    mal(fork_lc, f2);
}

RlRolloutArena::~RlRolloutArena() {
    auto fr = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    fr(tok71_tmp);
    fr(desc_dense_tmp);
    fr(b2_wait_u64_tmp);
    fr(b2_danger_u64_tmp);
    fr(boot_pub_tmp);
    fr(boot_priv_tmp);
    fr(boot_ev_tmp);
    fr(boot_evl_tmp);
    fr(boot_cur_player);
    fr(boot_rank4_abs);
    fr(d_tc_tmp);
    fr(actions_tmp);
    fr(meta_pre);
    fr(meta_post);
    fr(tok_pub);
    fr(tok_priv);
    fr(tok_ext);
    fr(boot_tok_ext);
    fr(cand_feat_d);
    fr(cand_feat_c);
    fr(boot_cand_feat_c);
    fr(fork_cand_feat_c);
    fr(pack_cand_feat);
    fr(events_u32);
    fr(event_lens);
    fr(desc_compact);
    fr(offsets);
    fr(lc);
    fr(old_logp);
    fr(ema_logp);
    fr(bc_logp);
    fr(q_priv);
    fr(chosen_idx);
    fr(cat_win);
    fr(v_exp);
    fr(q_chosen);
    fr(v_rk4_act);
    fr(actor_seat);
    fr(valid_step);
    fr(round_id);
    fr(rewards4);
    fr(ds4_pts);
    fr(term_done);
    fr(kyoku_done);
    fr(term_rank4_abs);
    fr(adv);
    fr(ret);
    fr(b1_counts);
    fr(b1_rows);
    fr(b1_cols);
    fr(b2_wait);
    fr(b2_danger);
    fr(reading_opp);
    fr(reading_tile);
    fr(cand_target_mb);
    fr(cand_target_mask_mb);
    fr(priv_q_rk4_bf16);
    fr(pack_priv_q_rk4_bf16);
    fr(d_q_pub_mb);
    fr(priv_v_rk4_bf16);
    fr(priv_v_hlg_bf16);
    fr(actor_rk4_blend_mb);
    fr(rank4_soft_tgt);
    fr(hlgauss_tgt);
    fr(hlgauss_mask);
    fr(pack_offsets);
    fr(pack_desc);
    fr(pack_old_logp);
    fr(pack_ema_logp);
    fr(pack_bc_logp);
    fr(pack_q_priv);
    fr(d_logits_ext);
    fr(q_tgt_mb);
    fr(q_mask_mb);
    fr(q_rk4_tgt_mb);
    fr(q_rk4_mask_mb);
    fr(q_pair_grad_mb);
    fr(regret_priv);
    fr(regret_grad_mb);
    fr(regret_metrics2);
    fr(dr_blend_buf);
    fr(fork_d_a);
    fr(fork_d_b);
    fr(rl_loss2);
    fr(ppo_diag6);
    fr(reg_metrics6);
    fr(actor_loss7);
    fr(critic_loss7);
    fr(replay_loss7);
    fr(critic_ev_stats6);
    fr(ema_rel_diff2);
    fr(stage_critic_ev15);
    fr(cat_ent_stats8);
    fr(eg_norm_stats3);
    fr(style_stats7);
    fr(game_stats4);
    fr(fork_keys_b);
    fr(fork_src_lane);
    fr(fork_src_t);
    fr(fork_is_unif);
    fr(fork_valid);
    fr(fork_alt_idx);
    fr(fork_alt_qprob);
    fr(fork_root_seat);
    fr(fork_c_a);
    fr(fork_c_b);
    fr(fork_g_a);
    fr(fork_g_b);
    fr(fork_rk4_a);
    fr(fork_rk4_b);
    fr(fork_actions_2f);
    fr(fork_done_2f);
    fr(fork_acc_r_2f);
    fr(fork_steps_2f);
    fr(fork_term_rk4_2f);
    fr(fork_meta_pre);
    fr(fork_meta_post);
    fr(fork_cur_p);
    fr(fork_boot_rk4);
    fr(fork_desc_c);
    fr(fork_offs);
    fr(fork_lc);
    fr(lane_lid);
    fr(lane_lambda);
    fr(opp_seat_model);
    fr(opp_actions_tmp);
    fr(opp_chosen_idx_tmp);
    fr(opp_logp_tmp);
    fr(beh_logp);
    fr(hero_mask);
    fr(hero_cnt_t_dev);
    if (h_hero_cnt_t != nullptr) {
        (void)cudaFreeHost(h_hero_cnt_t);
        h_hero_cnt_t = nullptr;
    }
    if (hero_cnt_ev != nullptr) {
        (void)cudaEventDestroy(hero_cnt_ev);
        hero_cnt_ev = nullptr;
    }
    fr(opp_desc_c);
    fr(opp_cand_feat_c);
    fr(opp_offsets);
    fr(d_tc_opp);
    if (h_tc_opp_pin != nullptr) {
        (void)cudaFreeHost(h_tc_opp_pin);
        h_tc_opp_pin = nullptr;
    }
    if (league_tc_ev != nullptr) {
        (void)cudaEventDestroy(league_tc_ev);
        league_tc_ev = nullptr;
    }
    fr(voi_tmp);
    fr(voi_stats3);
    fr(sd_count);
    fr(v_exp4_rel);
    fr(q_chosen4_rel);
    fr(adv_raw);
    fr(opp_cv_unit);
    fr(cstar_opp_stats5);
    if (h_cstar_opp5 != nullptr) {
        (void)cudaFreeHost(h_cstar_opp5);
        h_cstar_opp5 = nullptr;
    }
    if (cstar_opp_ev != nullptr) {
        (void)cudaEventDestroy(cstar_opp_ev);
        cstar_opp_ev = nullptr;
    }
    fr(q_rk4_opp_tgt_mb);
    fr(q_rk4_opp_mask_mb);
    fr(tv_q_rk4_opp_mb);
    fr(boot_desc_c);
    fr(boot_offs);
    fr(boot_lc);
    fr(boot_beh_logp);
    fr(boot_v_exp_abs);
    fr(cstar_stats8);
    if (h_cstar_pinned != nullptr) {
        (void)cudaFreeHost(h_cstar_pinned);
        h_cstar_pinned = nullptr;
    }
    fr(chance_cv4);
    fr(score_wt);
    fr(aivat_states);
    fr(aivat_states_b);
    fr(aivat_delta_ch);
    fr(aivat_w_lag);
    fr(aivat_gram463);
    if (h_aivat_gram_pinned != nullptr) {
        (void)cudaFreeHost(h_aivat_gram_pinned);
        h_aivat_gram_pinned = nullptr;
    }
    if (h_aivat_w_pinned != nullptr) {
        (void)cudaFreeHost(h_aivat_w_pinned);
        h_aivat_w_pinned = nullptr;
    }
    if (aivat_gram_ev != nullptr) {
        (void)cudaEventDestroy(aivat_gram_ev);
        aivat_gram_ev = nullptr;
    }
    fr(kd_t);
    fr(kd_g);
    fr(kd_dealer);
    fr(kd_cnt);
    if (h_kd_cnt_pinned != nullptr) {
        (void)cudaFreeHost(h_kd_cnt_pinned);
        h_kd_cnt_pinned = nullptr;
    }
    fr(imag_tok71);
    fr(imag_desc_dense);
    fr(imag_tok_pub);
    fr(imag_tok_priv);
    fr(imag_tok_ext);
    fr(imag_v_real);
    fr(imag_v_sum);
    if (h_tc_pinned != nullptr) {
        (void)cudaFreeHost(h_tc_pinned);
        h_tc_pinned = nullptr;
    }
    if (h_metrics_pinned != nullptr) {
        (void)cudaFreeHost(h_metrics_pinned);
        h_metrics_pinned = nullptr;
    }
    if (h_sd_pinned != nullptr) {
        (void)cudaFreeHost(h_sd_pinned);
        h_sd_pinned = nullptr;
    }
    if (h_diag_f64_pinned != nullptr) {
        (void)cudaFreeHost(h_diag_f64_pinned);
        h_diag_f64_pinned = nullptr;
    }
}

}  // namespace hydra3::v72::rl
