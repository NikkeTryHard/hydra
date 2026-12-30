#include "ddp_internal.cuh"

namespace hydra3::v72::ddp {

RlRank::~RlRank() {
    (void)cudaSetDevice(dev);
    if (stream != nullptr) {
        (void)cudaStreamSynchronize(stream);
    }
    ws_a.free_all();
    ws_q.free_all();
    if (ws_league != nullptr) {
        ws_league->free_all();
    }
    tv_ring.release();
    replay_ring.release();
    auto fr = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    fr(am);
    fr(av);
    fr(agn);
    fr(anf);
    fr(qm);
    fr(qv);
    fr(qgn);
    fr(qnf);
    fr(a_wd_mask);
    fr(q_wd_mask);
    fr(tok71);
    fr(tok_pub);
    fr(tok_priv);
    fr(tok_ext);
    fr(boot_tok_ext);
    fr(cand_feat_d);
    fr(cand_feat_c);
    fr(boot_cand_feat_c);
    fr(fork_cand_feat_c);
    fr(pack_cand_feat);
    fr(boot_pub);
    fr(boot_priv);
    fr(desc_d);
    fr(desc_c);
    fr(offs);
    fr(d_tc);
    fr(ev_u32);
    fr(boot_ev);
    fr(lc);
    fr(ch);
    fr(cw);
    fr(actor_seat);
    fr(valid_step);
    fr(round_id);
    fr(term_done);
    fr(kyoku_done);
    fr(term_rk4_abs);
    fr(boot_cur_p);
    fr(evl);
    fr(boot_evl);
    fr(acts);
    fr(b2_wait_u64);
    fr(b2_danger_u64);
    fr(m_pre);
    fr(m_post);
    fr(old_lp);
    fr(ema_lp);
    fr(bc_lp);
    fr(qp);
    fr(ve);
    fr(q_ch);
    fr(v_rk4_act);
    fr(rew4);
    fr(ds4_pts);
    fr(adv);
    fr(ret);
    fr(boot_rk4_abs);
    fr(rk4_soft);
    fr(hlg);
    fr(hlg_mask);
    fr(b1c);
    fr(b1r);
    fr(b1k);
    fr(b2w);
    fr(b2d);
    fr(reading_opp);
    fr(reading_tile);
    fr(cand_target_mb);
    fr(cand_target_mask_mb);
    fr(dl_ext);
    fr(qt_mb);
    fr(qm_mb);
    fr(qrk4_t_mb);
    fr(qrk4_m_mb);
    fr(v_exp4_rel);
    fr(q_ch4_rel);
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
    fr(qrk4_opp_t_mb);
    fr(qrk4_opp_m_mb);
    fr(tv_qrk4_opp_mb);
    fr(boot_desc_c);
    fr(boot_offs);
    fr(boot_lc);
    fr(boot_beh_lp);
    fr(boot_v_exp_abs);
    fr(cstar_stats8);
    if (h_cstar8 != nullptr) {
        (void)cudaFreeHost(h_cstar8);
        h_cstar8 = nullptr;
    }
    fr(chance_cv4);
    fr(score_wt);
    fr(aivat_states);
    fr(aivat_delta_ch);
    fr(aivat_w_lag);
    fr(aivat_gram463);
    fr(eval_ema_f32);
    fr(actor_edm2_0_f32);
    fr(actor_edm2_1_f32);
    fr(actor_gpa_z_f32);
    fr(actor_gpa_tmp_f32);
    fr(priv_q_rk4_bf16);
    fr(pack_priv_q_rk4_bf16);
    fr(d_q_pub_mb);
    fr(priv_v_rk4_bf16);
    fr(priv_v_hlg_bf16);
    fr(actor_rk4_blend_mb);
    fr(lane_lid);
    fr(lane_lambda);
    if (h_aivat_gram_pin != nullptr) {
        (void)cudaFreeHost(h_aivat_gram_pin);
        h_aivat_gram_pin = nullptr;
    }
    if (h_aivat_w_pin != nullptr) {
        (void)cudaFreeHost(h_aivat_w_pin);
        h_aivat_w_pin = nullptr;
    }
    if (aivat_gram_ev != nullptr) {
        (void)cudaEventDestroy(aivat_gram_ev);
        aivat_gram_ev = nullptr;
    }
    imag_batch.reset();
    fr(kd_t);
    fr(kd_g);
    fr(kd_dealer);
    fr(kd_cnt);
    if (h_kd_cnt_pin != nullptr) {
        (void)cudaFreeHost(h_kd_cnt_pin);
        h_kd_cnt_pin = nullptr;
    }
    fr(imag_tok71);
    fr(imag_desc_dense);
    fr(imag_tok_pub);
    fr(imag_tok_priv);
    fr(imag_tok_ext);
    fr(imag_v_real);
    fr(imag_v_sum);
    fr(pack_offsets);
    fr(pack_desc);
    fr(pack_old_lp);
    fr(pack_ema_lp);
    fr(pack_bc_lp);
    fr(pack_qp);
    fr(pack_tmp_lp);
    fr(rll2);
    fr(ppod6);
    fr(reg6);
    fr(cl7);
    fr(al7);
    fr(replay_cl7);
    fr(critic_ev6);
    fr(ema_rd2);
    fr(stage_critic_ev15);
    fr(cat_ent_stats8);
    fr(eg_norm_stats3);
    fr(style7);
    fr(game4);
    fr(opp_seat_model);
    fr(hero_mask);
    fr(hero_cnt_t_dev);
    fr(opp_actions_tmp);
    fr(opp_ch_tmp);
    fr(opp_lp_tmp);
    fr(beh_lp);
    fr(opp_desc_c);
    fr(opp_cand_feat_c);
    fr(opp_offsets);
    fr(d_tc_opp);
    fr(fork_keys_b);
    fr(fork_src_lane);
    fr(fork_src_t);
    fr(fork_is_unif);
    fr(fork_valid);
    fr(fork_alt_idx);
    fr(fork_root_seat);
    fr(fork_done_2f);
    fr(fork_steps_2f);
    fr(fork_lc);
    fr(fork_cur_p);
    fr(fork_alt_qprob);
    fr(fork_c_a);
    fr(fork_c_b);
    fr(fork_acc_r_2f);
    fr(fork_term_rk4_2f);
    fr(fork_boot_rk4);
    fr(fork_g_a);
    fr(fork_g_b);
    fr(fork_rk4_a);
    fr(fork_rk4_b);
    fr(q_pair_grad_mb);
    fr(regret_priv);
    fr(regret_grad_mb);
    fr(dr_blend_buf);
    fr(fork_d_a);
    fr(fork_d_b);
    fr(fork_actions_2f);
    fr(fork_desc_c);
    fr(fork_offs);
    fr(fork_meta_pre);
    fr(fork_meta_post);
    if (h_tc != nullptr) {
        (void)cudaFreeHost(h_tc);
    }
    if (h_m16 != nullptr) {
        (void)cudaFreeHost(h_m16);
    }
    if (h_u16 != nullptr) {
        (void)cudaFreeHost(h_u16);
    }
    if (h_diag_f64 != nullptr) {
        (void)cudaFreeHost(h_diag_f64);
    }
    auto de = [](cudaEvent_t& e) {
        if (e != nullptr) {
            (void)cudaEventDestroy(e);
            e = nullptr;
        }
    };
    auto fh = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFreeHost(p);
            p = nullptr;
        }
    };
    de(gh_tc_ev);
    de(gh_fork_ev);
    de(gh_tv_ev);
    de(gh_ep0_ev);
    de(gh_kd_cnt_ev);
    de(hero_cnt_ev);
    de(league_tc_ev);
    fh(gh_ep0_pin);
    fh(h_hero_cnt_t);
    fh(h_tc_opp_pin);
    fh(gh_tv_pin);
    fh(gh_tv_loss_pin);
    fh(gh_fork_u8_pin);
    fh(gh_fork_f32_pin);
    if (stream != nullptr) {
        (void)cudaStreamDestroy(stream);
    }
}

}  // namespace hydra3::v72::ddp
