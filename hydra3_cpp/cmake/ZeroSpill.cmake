string(JOIN "," _mahcu_req_csv ${MAHCU_SPILL_REQUIRED_ARCHS})
string(JOIN "," _hydra3_req_csv ${HYDRA3_SPILL_REQUIRED_ARCHS})
string(JOIN "," _forbid_csv ${HYDRA3_SPILL_FORBID_ARCHS})
set(_mahcu_spill_flags "--require-archs=${_mahcu_req_csv}")
set(_hydra3_spill_flags "--require-archs=${_hydra3_req_csv}")
if(NOT "${_forbid_csv}" STREQUAL "")
    list(APPEND _mahcu_spill_flags "--forbid-archs=${_forbid_csv}")
    list(APPEND _hydra3_spill_flags "--forbid-archs=${_forbid_csv}")
endif()

add_test(NAME mahcu_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_mahcu_spill_flags} $<TARGET_FILE:hydra3_test_phase1>
        self_play_hot_kernel
        observe_warp_kernel
        packet_warp_kernel
        lookahead_kernel
        fast_yaku_discard_kernel
        fast_init_reset_kernel
        fast_round_reset_kernel
        fast_kan_kernel
)
set_tests_properties(mahcu_zero_spill PROPERTIES LABELS "cpu;spill")

add_test(NAME mahcu_v71_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_mahcu_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_wire>
        packet_v71_shanten_kernel
        packet_v71_core_kernel
        extract_v71_priv_and_belief_kernel
)
set_tests_properties(mahcu_v71_zero_spill PROPERTIES LABELS "cpu;spill;v71")

add_test(NAME mahcu_search_primitives_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_mahcu_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_phase5>
        tile_worlds_for_actions_kernel
        inject_belief_worlds_kernel
        enable_per_seat_queues_kernel
        compute_analytical_dealin_table_kernel
        finalize_dealin_table_kernel
        extract_v72_b2_wait_danger_kernel
        extract_v72_b2_wait_danger_state_kernel
)
set_tests_properties(mahcu_search_primitives_zero_spill PROPERTIES LABELS "cpu;spill;v71")

add_test(NAME hydra3_v71_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_kernels>
        v71_rmsnorm_fwd_kernel
        v71_rmsnorm_bwd_kernel
        v71_gelu_erff_fwd_kernel
        v71_gelu_erff_bwd_kernel
        v71_qk_rmsnorm_fwd_kernel
        v71_qk_rmsnorm_bwd_kernel
        v71_attn_g1_fwd_fp32_kernel
        v71_attn_g1_bwd_fp32_kernel
        v71_sublayer_attnres_fwd_kernel
        v71_sublayer_attnres_bwd_kernel
        v71_sublayer_attnres_pull_bwd_kernel
        v71_sublayer_attnres_pull_bwd_fast_kernel
        v71_scorer_edit_gather_fwd_kernel
        v71_scorer_edit_gather_bwd_kernel
        v71_scorer_dot_softcap_fwd_kernel
        v71_scorer_dot_softcap_bwd_kernel
        v71_pma4_fwd_kernel
        v71_pma4_bwd_kernel
        v71_simbav2_fwd_kernel
        v71_simbav2_bwd_kernel
        v71_simbav2_weight_l2_proj_kernel
        v71_hl_gauss_loss_bwd_kernel
        v71_belief_bilinear_fwd_kernel
        v71_belief_bilinear_bwd_kernel
        v71_belief_loss_bwd_kernel
        v71_grad_norm_sq_kernel
        v71_cautious_adamw_step_kernel
        v71_cast_f32_to_bf16_kernel
        v71_cast_bf16_to_f32_kernel
        v71_muon_prep_kernel
        v71_muon_frob_norm_kernel
        v71_muon_gram_kernel
        v71_muon_ax_kernel
        v71_muon_ns_combine_kernel
        v71_muon_apply_kernel
)
set_tests_properties(hydra3_v71_zero_spill PROPERTIES LABELS "cpu;spill;v71")

add_test(NAME hydra3_v71_bc_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_bc_loss>
        v71_bc_loss_bwd_kernel
        v71_bc_eval_metrics_kernel
        v71_bc_gather_offsets_kernel
        v71_bc_gather_payload_kernel
)
set_tests_properties(hydra3_v71_bc_zero_spill PROPERTIES LABELS "cpu;spill;v71")

add_test(NAME hydra3_v71_rl_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_rl>
        v71_semi_mdp_gae_grp_kernel
        v71_kyoku_crn_loo_shrink_kernel
        v71_dr_grpo_norm_kernel
        v71_rl_dapo_cispo_kl_loss_kernel
        v71_ema_update_vec4_kernel
        v71_gather_unpack_mb_kernel
        v71_extract_kyoku_summary_kernel
        v71_league_pfsp_scatter_kernel
        v71_pfsp_unified_part_k
        v71_critic_fifo_pack_kernel
        v71_critic_fifo_gather_kernel
        v71_eval_partition_kernel
        v71_eval_argmax_combat_kernel
        v71_token_pack_64_kernel
        v71_token_unpack_64_kernel
)
set_tests_properties(hydra3_v71_rl_zero_spill PROPERTIES LABELS "cpu;spill;v71")

add_test(NAME hydra3_v71_phase5_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_phase5>
        v71_vrpo_expected_sarsa_adv_kernel
        v71_vrpo_q_head_fwd_kernel
        v71_vrpo_q_head_bwd_kernel
        v71_vrpo_recompute_v_exp_kernel
        v71_pikl_rerank_kernel
        v71_all_last_pmcpa_kernel
        v71_pikl_rerank_h100_kernel
        v71_all_last_pmcpa_h100_kernel
        v71_vrpo_q_head_fwd_h100_kernel
        v71_vrpo_q_head_bwd_h100_kernel
)
set_tests_properties(hydra3_v71_phase5_zero_spill PROPERTIES LABELS "cpu;spill;v71")

add_test(NAME hydra3_v72_phase0_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_phase0>
        v72_event_conv_fwd_kernel
        v72_event_gru_tstep_fwd_kernel
        v72_event_mean_finalize_kernel
        v72_event_step_conv_kernel
        v72_event_step_epilogue_kernel
        v72_event_prescan_bwd_kernel
        v72_event_gru_tstep_bwd_kernel
        v72_event_bias_reduce_bwd_kernel
        v72_event_conv_bwd_kernel
        v72_all_actions_qpriv_loss_kernel
)
set_tests_properties(hydra3_v72_phase0_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_v72_wire_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_mahcu_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_wire_gpu>
        v72_wire_extend_public_kernel
        v72_tenpai_dama_yaku_kernel
        v72_wire_extend_priv_kernel
        v73_sanitize_s3_kernel
        v73_tok_ext_public_kernel
        v73_tok_ext_priv_kernel
        v73_cand_feat_kernel
        v73_reading_targets_kernel
)
set_tests_properties(hydra3_v72_wire_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_v72_opt_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_wire_gpu>
        v72_muon_prep_kernel
        v72_muon_frob_norm_kernel
        v72_muon_prep_frob_1cta_kernel
        v72_muon_apply_kernel
        v72_muon_row_tangent_proj_kernel
        v72_muon_zero_wsq_kernel
        v72_muon_hb_stats_kernel
        v72_muon_hb_step_kernel
        v72_muon_hb_proj_kernel
        v72_muon_hb_fused_1cta_kernel
)
set_tests_properties(hydra3_v72_opt_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_v72_blocks_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_blocks>
        v72_attn_g1_graph_fwd_kernel
        v72_attn_g1_graph_bwd_kernel
        v72_rmsnorm_fwd_kernel
        v72_rmsnorm_bwd_kernel
        v72_swiglu_fwd_kernel
        v72_swiglu_bwd_kernel
        v72_swiglu_fwd_vec8_kernel
        v72_swiglu_bwd_vec8_kernel
        v72_swiglu_fwd_f512_kernel
        v72_swiglu_bwd_f512_kernel
        v72_stem_fuse_add_kernel
        v72_stem_fuse_add_vec8_kernel
        v72_distill_kl_loss_bwd_kernel
)
set_tests_properties(hydra3_v72_blocks_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_v72_heads_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_heads>
        v72_qk_rmsnorm_fwd_kernel
        v72_qk_rmsnorm_bwd_kernel
        v72_block_attnres_fwd_kernel
        v72_block_attnres_bwd_kernel
        v72_block_attnres_bwd_bf16_kernel
        v72_bf16_add_kernel
        v72_bf16_add_into_f32_kernel
        v72_f32_to_bf16_kernel
        v72_edit_scorer_fwd_kernel
        v72_edit_scorer_bwd_kernel
        v72_softcap_fwd_kernel
        v72_softcap_bwd_kernel
        v72_pma4_pool_fwd_kernel
        v72_pma4_pool_bwd_kernel
        v72_extract_slices_kernel
        v72_scatter_add_slices_kernel
        v72_rank4_ce_count_active_kernel
        v72_rank4_ce_loss_bwd_kernel
        v72_rank4_ce_loss_bwd_bs0_kernel
        v72_bce_count_active_kernel
        v72_bce_logits_loss_bwd_kernel
        v72_bce_logits_loss_bwd_idx0_kernel
        v72_cand_mse_count_active_kernel
        v72_cand_mse_loss_bwd_kernel
        v72_cand_mse_loss_bwd_idx0_kernel
)
set_tests_properties(hydra3_v72_heads_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_v72_model_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_model>
        v72_add_bias_silu_bf16_vec8_kernel
        v72_relu_bf16_fwd_kernel
        v72_add_bias_f32_kernel
        v72_add_loop_emb_bf16_kernel
        v72_dist_q_rank4_reprice_per_lane_kernel
        v72_dist_q_rank4_reprice_all4_per_lane_kernel
        v72_dist_q_rank4_reprice_kernel
        v72_dist_q_rank4_reprice_all4_kernel
        v72_b1_bilinear_fwd_kernel
        v72_b1_gather_tokens_kernel
        v72_b1_pack_tiles37_kernel
        v72_b2_transpose_bias_kernel
        v72_b2_fused_fwd_kernel
        v72_small_out_proj_fwd_kernel
        v72_relu_bf16_bwd_kernel
        v72_add_bias_bf16_kernel
        v72_silu_bias_bwd_kernel
        v72_reduce_bias_f32_kernel
        v72_stem_pos_bwd_kernel
        v72_b1_active_scale_kernel
        v72_b1_kl_loss_kernel
        v72_b1_bilinear_bwd_kernel
        v72_b1_unpack_dtiles37_kernel
        v72_b1_scatter_tokens_kernel
        v72_b2_untranspose_bwd_kernel
        v72_b2_proj_bwd_scatter_kernel
        v72_small_out_proj_bwd_kernel
        v72_b1_regather_tokens_kernel
        v72_dist_q_active_scales_kernel
        v72_dist_q_finalize_scales_kernel
        v72_dist_q_rank4_loss_bwd_kernel
        v72_dist_q_rank4_opp_ce_bwd_kernel
        v72_hlgauss_soft_blend_loss_bwd_kernel
        v72_add_f32_inplace_kernel
        v72_reduce_loop_emb_bwd_kernel
        v72_scatter_store_slices_kernel
        v72_edit_scorer_bwd_fused_bf16_kernel
        v72_compute_slice_frob_radii_kernel
        v72_ema_update_kernel
        v72_accum_opt_gen_stats_kernel
        v72_scale_grads_kernel
)
set_tests_properties(hydra3_v72_model_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_v72_distill_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_distill>
        v72_compact_dense_desc_kernel
        v72_bf16_u16_to_f32_kernel
        v72_unpack_b2_wait_danger_kernel
        v72_teacher_v71_soft_rank4_kernel
        v72_sample_teacher_action_kernel
)
set_tests_properties(hydra3_v72_distill_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_v72_rl_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_rl>
        v72_logsoftmax_sample_kernel
        v72_rl_reg_loss_bwd_kernel
        v72_rl_cautious_adamw_anchor_kernel
        v72_compute_v_exp_kernel
        v72_gae_expected_sarsa_kernel
        v72_gae_4seat_semimdp_kernel
        v72_opp_cv_unit_trace_kernel
        v72_extract_boot_rank4_probs_kernel
        v72_scatter_chosen_q_targets_kernel
        v72_rl_compact_desc_kernel
        v72_rl_unpack_b2_kernel
        v72_rl_reward_delta4_kernel
        v72_fork_select_wave_kernel
        v72_fork_sample_alt_kernel
        v72_fork_step_accum_kernel
        v72_fork_finalize_returns_kernel
        v72_fork_scatter_critic_pair_kernel
        v72_regret_gauge_grad_kernel
        v72_fork_scatter_regret_pair_kernel
        v72_fork_extract_regret_kernel
        v72_blend_f32_kernel
        v72_tv_capture_step_kernel
        v72_tv_commit_completed_kernel
        v72_tv_gather_minibatch_kernel
        v72_rl_extract_cur_player_kernel
        v72_sm120_pack_pair_offsets_kernel
        v72_sm120_pack_pair_cands_kernel
        v72_sm120_unpack_pair_f32_kernel
        v72_gh200_pack_pair_offsets_kernel
        v72_gh200_pack_pair_cands_kernel
        v72_gh200_unpack_pair_f32_kernel
        v72_aivat_rl_accum_gram_kernel
        v72_imag_deal_stamp_lambda_kernel
        v72_imag_deal_accum_val_kernel
        v72_imag_deal_scatter_cv_kernel
        v72_compute_boot_v_exp4_kernel
        v72_extract_act_rank4_probs_kernel
        v72_sparse_contrast_bwd_kernel
        v72_grad_snr_dot4_kernel
        v72_ema_update_f32_kernel
        v72_mask_tv_heldout_critic_targets_kernel
        v72_mask_nonhero_actor_aux_kernel
        v72_count_hero_per_tick_kernel
        v72_accum_decoupled_cstar_kernel
        v72_accum_hero_style_stats_kernel
        v72_critic_ev_stats_kernel
        v72_param_rel_diff2_kernel
        v72_rl_stage_critic_ev_kernel
        v72_rl_cat_entropy_kernel
        v72_rl_event_gru_norm_kernel
        v72_extract_q_rank4_probs_bf16_kernel
        v72_q_pub_rank4_distill_bwd_kernel
        v72_extract_priv_vh_probs_bf16_kernel
        v72_blend_actor_vh_rank4_kernel
        v72_smooth_gpa_eq12_kernel
        v72_recover_gpa_primal_x_kernel
        v72_cap_l2_norm_f32_kernel
)
set_tests_properties(hydra3_v72_rl_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME mahcu_fork_copy_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_mahcu_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_rl>
        copy_indexed_pairs_kernel
)
set_tests_properties(mahcu_fork_copy_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_v72_eval_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_eval>
        v72_eval_compact_active_lanes_kernel
        v72_eval_count_desc_kernel
        v72_eval_apply_agari_cert_0ply_kernel
        v72_eval_scan_offsets_kernel
        v72_eval_compact_desc_kernel
        v72_eval_gather_hydra_tok_kernel
        v72_eval_scatter_actions_kernel
        v72_eval_prepare_refill_kernel
        v72_eval_merge_actions_kernel
        v72_eval_latch_outcomes_kernel
        v72_eval_record_combat_kernel
)
set_tests_properties(hydra3_v72_eval_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME mahcu_aivat_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_mahcu_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_eval>
        aivat_reset_kernel
        aivat_observe_post_step_kernel
        aivat_pre_action_ura_kernel
)
set_tests_properties(mahcu_aivat_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME mahcu_aivat_rl_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_mahcu_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_rl>
        aivat_rl_sync_reset_lanes_kernel
        aivat_rl_extract_step_delta_kernel
        imag_deal_capture_step_kernel
        imag_deal_reshuffle_kernel
)
set_tests_properties(mahcu_aivat_rl_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_ext_adapters_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_ext_parity>
        mortal_iota_kernel
        mortal_set_real_b_kernel
        mortal_stem_im2col_kernel
        mortal_stem_im2col_tiled_kernel
        mortal_bn_mish_im2col_kernel
        mortal_bn_mish_im2col_hopper_kernel
        mortal_bn_mish_im2col_hopper_f32_kernel
        mortal_ca_resadd_kernel
        mortal_ca_resadd_hopper_kernel
        mortal_ca_resadd_hopper_f32_kernel
        mortal_bias_mish_kernel
        mortal_dueling_dqn_kernel
        mortal_cast_f32_bf16_kernel
        mortal_cast_f32_bf16_padded_rows_kernel
        mortal_compact_active_kernel
        mortal_encode_base_kernel
        mortal_post_pass1_kernel
        mortal_prep_pass2_kernel
        mortal_finish_pass2_kernel
        mortal_compact_pass2_kernel
        mortal_sp_prep_kernel
        mortal_sp_build_wave_kernel
        mortal_sp_worker_kernel
        mortal_sp_hi_reduce_kernel
        mortal_sp_hopper_build_unified_kernel
        mortal_sp_hopper_unified_worker_kernel
        mortal_sp_hopper_hi_reduce_kernel
        mortal_sp_write_obs_kernel
        eps_compact_active_kernel
        eps_parse_state_tokens_kernel
        eps_build_relations_kernel
        eps_build_candidates_kernel
        eps_pack_tokens_kernel
        eps_scatter_h0_kernel
        eps_rmsnorm_256_kernel
        eps_bias_act_res_kernel
        eps_rel_attn_kernel
        eps_bias_res_rmsnorm_256_kernel
        eps_gather_tile_state_kernel
        eps_cand_cross_attn_kernel
        eps_discard_value_kernel
        eps_prep_gates_kernel
        eps_gate_delta_kernel
        eps_compose_greedy_kernel
        eps_cast_f32_bf16_kernel
)
set_tests_properties(hydra3_ext_adapters_zero_spill PROPERTIES LABELS "cpu;spill;ext")

add_test(NAME hydra3_v72_ddp_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_ddp>
        v72_ddp_compact_desc_kernel
        v72_ddp_bf16_to_f32_kernel
        v72_ddp_unpack_b2_wait_danger_kernel
        v72_ddp_teacher_soft_rank4_kernel
        v72_ddp_reward_delta4_kernel
        v72_ddp_extract_cur_player_kernel
        v72_ddp_stage_critic_ev_kernel
        v72_ddp_cat_entropy_kernel
        v72_ddp_event_gru_norm_kernel
        v72_ddp_league_merge_kernel
        v72_ddp_mask_nonhero_dlogits_kernel
        v72_ddp_stamp_lambda_kernel
)
set_tests_properties(hydra3_v72_ddp_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_v72_bnet_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_bnet>
        v72_bnet_sf_gather_kernel
        v72_bnet_sf_bilinear_fwd_kernel
        v72_bnet_sf_bilinear_bwd_kernel
        v72_bnet_pool_enc_kernel
        v72_bnet_build_prefix_kernel
        v72_bnet_combine_tok_kernel
        v72_bnet_combine_rmsnorm_fwd_kernel
        v72_bnet_add_rmsnorm_fwd_kernel
        v72_bnet_set_sample_params_kernel
        v72_bnet_causal_attn_fwd_kernel
        v72_bnet_causal_attn_bwd_kernel
        v72_bnet_step_attn_kernel
        v72_bnet_loss_bwd_kernel
        v72_bnet_sample_block_kernel
        v72_bnet_init_sample_ctx_kernel
        v72_bnet_blk_pos_bwd_kernel
        v72_bnet_sum_blocks_bwd_kernel
)
set_tests_properties(hydra3_v72_bnet_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_v72_search_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_search>
        v72_bnet_tr_compact_desc_kernel
        v72_bnet_tr_ood_sample_kernel
        v72_bnet_tr_accum_nf_kernel
        v72_search_b1_sample_worlds_kernel
        v72_search_enforce_riichi_tenpai_kernel
        v72_search_inject_worlds_kernel
        v72_search_tile_desc_events_kernel
        v72_search_god_equation_reduce_kernel
        v72_search_set_meta1_kernel
)
set_tests_properties(hydra3_v72_search_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_v72_search_r34_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_search_r34>
        v72_r3_unpack_bnet_worlds_kernel
        v72_r3_apply_dealin_and_oorasu_kernel
        v72_r4_fill_root_actions_kernel
        v72_r4_extract_roll_done_kernel
        v72_r4_compact_desc_kernel
        v72_r4_pick_actions_kernel
        v72_r4_latch_kyoku_end_kernel
        v72_r4_eval_leaf_utility_kernel
        v72_r34_bayes_init_ll_kernel
        v72_r34_bayes_accum_ll_kernel
        v72_r34_bayes_temper_kernel
)
set_tests_properties(hydra3_v72_search_r34_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_v72_slice9_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_slice9>
        v72_teacher_v72_soft_targets_kernel
        v72_rl_stamp_lambda_kernel
        v72_public_entropy_stats_kernel
        v72_stage2b_revkl_bwd_kernel
        v72_rl_league_merge_kernel
        v72_rl_mask_nonhero_dlogits_kernel
)
set_tests_properties(hydra3_v72_slice9_zero_spill PROPERTIES LABELS "cpu;spill;v72")

add_test(NAME hydra3_v71_phase6_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_phase6_rtx5070>
        v71_rmsnorm_quant_ue8m0_1x32_kernel
        v71_gelu_erff_quant_ue8m0_1x32_kernel
        v71_quant_f32_to_ue8m0_1x32_kernel
)
set_tests_properties(hydra3_v71_phase6_zero_spill PROPERTIES LABELS "cpu;spill;v71")

add_test(NAME hydra3_nn_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_parity_test>
        attn_fwd_qkv_bf16_kernel
        attn_bwd_qkv_bf16_kernel
        attn_fwd_qkv_fp8_d32_h4_kernel
        attn_bwd_qkv_fp8_d32_h4_kernel
        ln_fwd_bf16_d128_kernel
        ln_fwd_bf16_to_fp8_d128_kernel
        embed_ln_bf16_kernel
        ln_bwd_bf16_d128_kernel
        ln_bwd_bf16_d128_stage1_kernel
        ln_bwd_bf16_d128_stage1_t32_kernel
        add_ln_fwd_bf16_d128_kernel
        add_ln_fwd_bf16_to_fp8_d128_kernel
        add_ln_fwd_bf16_kernel
        ln_fwd_bf16_to_fp8_wide_kernel
        add_ln_fwd_bf16_to_fp8_w_kernel
        add_ln_fwd_bf16_to_fp8_wide_kernel
        ln_bwd_bf16_to_fp8_wide_kernel
        ln_bwd_bf16_w_kernel
        cat2_ln_fwd_bf16_kernel
        dgelu_bgrad_kernel
        dgelu_bgrad_bf16_to_fp8_e5m2_vec4_kernel
        dgelu_bgrad_i8_to_fp8_e5m2_vec8_kernel
        fused_desc_edit_fwd_kernel
        fused_desc_edit_bwd_kernel
        fused_desc_edit_bwd_bf16_d128_kernel
        scorer_edit_mlp_fwd_bf16_kernel
        scorer_edit_mlp_bwd_bf16_kernel
        bf16_dw_splitk_kernel
        critic_fwd_bf16_kernel
        g1_attn_gate_fwd_bf16_kernel
        g1_attn_gate_fwd_bf16_vec8_kernel
        g1_attn_gate_bwd_kernel
        g1_attn_gate_bwd_bf16_hd64_kernel
        g1_gate_proj_dx_kernel
        g1_gate_proj_dx_bf16_vec8_kernel
        g1_gate_proj_dw_kernel
        g1_gate_proj_dw_bf16_vec4_kernel
        g1_gate_proj_dw_bf16_vec_kernel
        block_attnres_fwd_kernel
        block_attnres_fwd_ln_bf16_w_kernel
        block_attnres_delta_fwd_ln_bf16_w_kernel
        block_attnres_bwd_kernel
        block_attnres_bwd_bf16_w_kernel
        accum_block_delta_kernel
        accum_block_delta_bf16_vec8_kernel
        bf16_add_inplace_vec8_kernel
        bf16_to_fp8_e5m2_bgrad_kernel
        critic_head_c_fwd_kernel
        critic_head_c_bwd_dx_kernel
        extract_tiles_fp8_and_seats_bf16_vec4_kernel
        reduce_fp8_weight_amax_kernel
        quantize_fp8_weights_kernel
        reduce_amax_bf16_vec8_kernel
        bf16_to_fp8_vec8_kernel
        gelu_bf16_to_fp8_vec8_kernel
        gelu_bf16_to_fp8_delayed_vec8_kernel
        gelu_bf16_to_fp8_delayed_vec16_kernel
        bf16_to_fp8_e4m3_delayed_vec8_kernel
        bf16_to_fp8_e4m3_delayed_vec16_kernel
        bf16_to_fp8_e5m2_delayed_vec8_kernel
        bf16_to_fp8_e5m2_delayed_vec16_kernel
        fp8_update_delayed_scales_kernel
        mxfp8_k128_persistent_kernel
        mxfp8_k128_bf16_persistent_kernel
        mxfp8_n128_persist_add_ln_fp8_kernel
        mxfp8_n128_k384_add_ln_kernel
        mxfp8_n128_k384_dx_ln_bwd_kernel
        mxfp8_n128_k384_dx_bf16_kernel
        mxfp8_dw_splitk_kernel
        mxfp8_dw_tma_splitk_kernel
        mxfp8_ffn_ws288_fwd_kernel
        mxfp8_ffn_ws288_ff2_dx_kernel
        attn_fwd_qkv_fp8_d64_h8_kernel
        attn_bwd_qkv_fp8_g1_kernel
        ln_bwd_attnres_bwd_bf16_w_kernel
        add_role_ln_attnres1_fwd_bf16_w512_kernel
        fused_desc_edit_fwd_bf16_w512_kernel
        fused_desc_edit_bwd_bf16_w512_kernel
        ragged_sample_or_argmax_f32_kernel
        ppo_or_bc_loss_bwd_kernel
        adamw_vec4_kernel
)
set_tests_properties(hydra3_nn_zero_spill PROPERTIES LABELS "cpu;spill" COST 12)

add_test(NAME hydra3_mxfp8_ffn_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_mxfp8>
        mxfp8_ffn_ws288_fwd_kernel
        mxfp8_ffn_ws288_ff2_dx_kernel
)
set_tests_properties(hydra3_mxfp8_ffn_zero_spill PROPERTIES LABELS "cpu;spill")

add_test(NAME hydra3_v7_rl_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v7_rl>
        compute_gae_and_stats_kernel
        compute_easyppo_crn_weights_kernel
        normalize_easyppo_crn_weights_kernel
        build_abs_adv_hist_kernel
        finalize_adv_and_weights_kernel
        bc_eval_metrics_kernel
        bc_eval_metrics_rich_kernel
        compute_anchor_logp_kernel
        league_sample_and_append_kernel
        league_append_cand_to_archive_kernel
        league_sample_scatter_kernel
        quantize_bf16_to_nvfp4_swizzled_kernel
        quantize_nvfp4_weights_batch_kernel
        ppo_rollout_diag_dec_kernel
        ppo_rollout_diag_game_kernel
        compute_regime_adv_stats_kernel
        apply_regime_adv_norm_kernel
)
set_tests_properties(hydra3_v7_rl_zero_spill PROPERTIES LABELS "cpu;spill")

set(_v8_arch_spill_pats "")
if("sm_120a" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS)
    list(APPEND _v8_arch_spill_pats
        sm_120a:v8_mxfp8_gemm_1x32_sm120a_kernel
        sm_120a:v8_mxfp8_gemm_dx_sm120a_kernel
        sm_120a:v8_mxfp8_gemm_smallm_sm120a_kernel
        sm_120a:v8_mxfp8_m_grouped_gemm_1x32_sm120a_kernel
        sm_120a:v8_mxfp8_gemm_dw_splitk_sm120a_kernel
        sm_120a:v8_mxfp8_k_grouped_gemm_dw_sm120a_kernel
    )
endif()
if("sm_90a" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS)
    list(APPEND _v8_arch_spill_pats
        sm_90a:v8_fp8_gemm_1d2d_sm90a_kernel
        sm_90a:v8_fp8_m_grouped_gemm_1d2d_sm90a_kernel
        sm_90a:v8_fp8_gemm_1d1d_dw_sm90a_kernel
        sm_90a:v8_fp8_k_grouped_gemm_1d1d_dw_sm90a_kernel
    )
endif()

add_test(NAME hydra3_v8_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v8_kernels>
        v8_smolgen_bias_fwd_kernel
        v8_smolgen_bias_bwd_kernel
        v8_graph_smoldiff_g1_fwd_kernel
        v8_graph_smoldiff_g1_bwd_kernel
        v8_qk_clip_scale_kernel
        v8_block_attnres_rmsnorm_fwd_kernel
        v8_block_attnres_rmsnorm_bwd_kernel
        v8_swiglu_act_quant_fwd_kernel
        v8_swiglu_act_bwd_kernel
        v8_quant_row_ue8m0_1x128_kernel
        v8_quant_row_ue8m0_1x32_kernel
        v8_quant_dual_row_col_ue8m0_kernel
        v8_transpose_fp8_w_128x128_kernel
        v8_det_phasemoe_route_gather_kernel
        v8_det_phasemoe_combine_ramp_fwd_kernel
        v8_det_phasemoe_combine_ramp_bwd_kernel
        ${_v8_arch_spill_pats}
        v8_cd1_bregman_dykstra_4x37_fwd_kernel
        v8_cd1_schur_4x4_vjp_bwd_kernel
        v8_rblsmc_quiet_update_kernel
        v8_smc_seatwise_resample_rsmc_kernel
        v8_mbgfn_easy_first_step_kernel
        v8_mbgfn_remdm_cross_seat_mh_kernel
        v8_warp_slab_gumbel_pikl_kernel
        v8_warp_slab_mel_rollout_hot_kernel
        v8_warp_slab_mel_cold_score_kernel
        v8_ponder_vector_js_blend_kernel
        v8_sh_opmmd_vr_noswap_ce_kernel
        v8_blahut_arimoto_mi_pool_kernel
        v8_simbav2_block_fwd_kernel
        v8_simbav2_block_bwd_kernel
        v8_simbav2_weight_l2_proj_kernel
        v8_hl_gauss_loss_bwd_kernel
        v8_belief_b1_b4_fwd_kernel
        v8_belief_b1_b4_bwd_kernel
        v8_deltanet_m2_16x16_step_kernel
        v8_muon_momentum_prep_kernel
        v8_muonclip_apply_vec4_kernel
        v8_cautious_adamw_vec4_kernel
        v8_pcgrad_precond_dot_kernel
        v8_component_gradnorm3_kernel
        v8_b2b_rb_gsmd_target_kernel
        v8_jackknife_snr_rl_loss_kernel
        v8_cd6_per_priority_update_kernel
)
set_tests_properties(hydra3_v8_zero_spill PROPERTIES LABELS "cpu;spill;v8")

add_test(NAME hydra3_g4_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_g4>
        mxfp8_ffn_ws288_ff2_dx_g4_kernel
        ln_bwd_attnres_bwd_w512_g4_kernel
        block_attnres_delta_fwd_ln_w512_g4_kernel
        ln_bwd_bf16_w512_g4_kernel
        add_ln_fwd_bf16_to_fp8_w512_g4_kernel
        g1_gate_proj_dw_g4_kernel
)
set_tests_properties(hydra3_g4_zero_spill PROPERTIES LABELS "cpu;spill;g4")

add_test(NAME hydra3_g4_wave3_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_g4_wave3>
        attn_bwd_qkv_fp8_g1_g4_kernel
        fused_desc_edit_bwd_bf16_w512_g4_kernel
)
set_tests_properties(hydra3_g4_wave3_zero_spill PROPERTIES LABELS "cpu;spill;g4")

add_test(NAME hydra3_g4_wave4_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_g4_wave4>
        mxfp8_dw_tma_splitk_g4_kernel
        fp8_transpose_u8_smem_kernel
)
set_tests_properties(hydra3_g4_wave4_zero_spill PROPERTIES LABELS "cpu;spill;g4")

add_test(NAME hydra3_g4_wave5_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_g4_wave5>
        mxfp8_gemm_tma_g4_kernel
        g1_gate_proj_dw_g4_kernel
        mxfp8_ffn_ws288_fwd_g4_kernel
)
set_tests_properties(hydra3_g4_wave5_zero_spill PROPERTIES LABELS "cpu;spill;g4")

add_test(NAME hydra3_g4_wave6_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_g4_wave6>
        attnres_bwd_exact_defer_g4_kernel
        attnres_bwd_exact_flush_g4_kernel
)
set_tests_properties(hydra3_g4_wave6_zero_spill PROPERTIES LABELS "cpu;spill;g4")

add_test(NAME hydra3_v71_g4_wave2_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_g4_wave2>
        v71_attn_g1_fwd_bf16_tc_g4_kernel
        v71_attn_g1_bwd_bf16_tc_g4_kernel
        v71_rmsnorm_fwd_bf16_g4_kernel
        v71_rmsnorm_bwd_bf16_g4_kernel
        v71_gelu_erff_fwd_bf16_g4_kernel
        v71_gelu_erff_bwd_bf16_g4_kernel
)
set_tests_properties(hydra3_v71_g4_wave2_zero_spill PROPERTIES LABELS "cpu;spill;v71;g4")

add_test(NAME hydra3_v71_g4_wave3_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_g4_wave3>
        v71_attnres_rmsnorm_fwd_bf16_g4_kernel
        v71_attnres_pull_postnorm_bwd_bf16_g4_kernel
        v71_qk_rmsnorm_bwd_bf16_g4_hd64_kernel
        v71_qk_rmsnorm_bwd_bf16_g4_generic_kernel
)
set_tests_properties(hydra3_v71_g4_wave3_zero_spill PROPERTIES LABELS "cpu;spill;v71;g4")

add_test(NAME hydra3_v71_g4_wave4_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_g4_wave4>
        v71_attnres_pull_postnorm_bwd_bf16_g4_kernel
        v71_qk_rmsnorm_fwd_bf16_g4_hd64_kernel
        v71_qk_rmsnorm_fwd_bf16_g4_generic_kernel
        v71_gelu_erff_bwd_bf16_g4_kernel
        v71_attn_g1_fwd_bf16_tc_g4_kernel
        v71_attn_g1_bwd_bf16_tc_g4_kernel
)
set_tests_properties(hydra3_v71_g4_wave4_zero_spill PROPERTIES LABELS "cpu;spill;v71;g4")

add_test(NAME hydra3_v71_g4_wave5_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_g4_wave5>
        v71_attnres_rmsnorm_fwd_bf16_g4_kernel
        v71_attnres_pull_postnorm_bwd_bf16_g4_kernel
        v71_rmsnorm_bwd_bf16_g4_kernel
        v71_attn_g1_bwd_bf16_tc_g4_kernel
)
set_tests_properties(hydra3_v71_g4_wave5_zero_spill PROPERTIES LABELS "cpu;spill;v71;g4")

add_test(NAME hydra3_v71_g4_wave6_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_g4_wave6>
        v71_attnres_rmsnorm_fwd_bf16_g4_kernel
        v71_attnres_pull_postnorm_bwd_bf16_g4_kernel
        v71_attnres_dq_bf16_g4_fast_kernel
        v71_attnres_dq_bf16_g4_generic_kernel
        v71_qk_rmsnorm_bwd_bf16_g4_generic_kernel
        v71_qk_rmsnorm_bwd_bf16_g4_hd64_kernel
        v71_qk_rmsnorm_bwd_bf16_g4_w512_hd64_kernel
        v71_gelu_erff_fwd_bf16_g4_kernel
        v71_gelu_erff_fwd_bf16_g4_f8_kernel
        v71_gelu_erff_bwd_bf16_g4_kernel
        v71_gelu_erff_bwd_bf16_g4_f8_kernel
        v71_attn_g1_bwd_bf16_tc_g4_kernel
)
set_tests_properties(hydra3_v71_g4_wave6_zero_spill PROPERTIES LABELS "cpu;spill;v71;g4")

set(_v71_h100_sm90a_spill_pats "")
if(HYDRA3_CUTLASS_SM90A_AVAILABLE)
    list(APPEND _v71_h100_sm90a_spill_pats
        sm_90a:V71H100Ff0GeluEvtOp
        sm_90a:V71H100Ff2DgeluEvtOp
        sm_90a:v71_ff2_dbias_finalize_h100_kernel
        sm_90a:v71_transpose_f32_h100_kernel
        sm_90a:V71H100Tf32Ff0GeluOp
        sm_90a:V71H100Tf32Ff2DgeluOp
        sm_90a:v71_ff2_dbias_finalize_f32_h100_kernel
        sm_90a:v71_tf32_evt_transpose_w_kernel
        sm_90a:MMA_64x128x8_F32TF32TF32_SS_TN
        sm_90a:MMA_64x128x8_F32TF32TF32_RS_TN
    )
endif()

add_test(NAME hydra3_v71_h100_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_h100>
        v71_rmsnorm_fwd_bf16_h100_kernel
        v71_rmsnorm_bwd_bf16_h100_kernel
        v71_gelu_erff_fwd_bf16_h100_f8_kernel
        v71_gelu_erff_bwd_bf16_h100_f8_kernel
        v71_qk_rmsnorm_fwd_bf16_h100_w512_hd64_kernel
        v71_qk_rmsnorm_bwd_bf16_h100_w512_hd64_kernel
        v71_pma4_fwd_h100_kernel
        v71_pma4_bwd_h100_kernel
        v71_attnres_rmsnorm_fwd_bf16_h100_kernel
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel
        v71_attnres_dq_bf16_h100_kernel
        v71_attn_g1_fwd_bf16_tc_h100_kernel
        v71_attn_g1_bwd_bf16_tc_h100_kernel
        v71_attn_g1_fused_qk_fwd_h100_kernel
        v71_attn_g1_fused_qk_bwd_h100_kernel
        v71_grad_norm_sq_h100_kernel
        v71_cautious_adamw_step_h100_kernel
        v71_simbav2_weight_l2_proj_dual_h100_kernel
        v71_scorer_edit_gather_fwd_h100_kernel
        v71_scorer_edit_gather_bwd_h100_kernel
        v71_bc_gather_payload_h100_kernel
        v71_roles_and_bias_bwd_accum_bf16_h100_kernel
        v71_gather_token_slice_h100_kernel
        v71_scatter_add_token_slice_h100_kernel
        v71_add_roles_f32_h100_kernel
        v71_critic_compact_gather_h100_kernel
        v71_critic_compact_scatter_h100_kernel
        v71_gelu_erff_bwd_f32_h100_kernel
        v71_belief_bilinear_fwd_h100_kernel
        v71_belief_bilinear_bwd_h100_kernel
        v71_scorer_dot_softcap_bwd_h100_kernel
        v71_stem_roles_rmsnorm_fwd_h100_kernel
        v71_scorer_add_rmsnorm_fwd_h100_kernel
        v71_attn_g1_fwd_tf32_tc_h100_kernel
        v71_attn_g1_bwd_tf32_tc_h100_kernel
        v71_attn_g1_fused_qk_fwd_tf32_h100_kernel
        v71_attn_g1_fused_qk_bwd_tf32_h100_kernel
        v71_attn_g1_fused_qk_fwd_fp32_h100_kernel
        v71_sgemm_tn_fp32_h100_kernel
        v71_rmsnorm_fwd_f32_h100_kernel
        v71_gelu_erff_fwd_f32_h100_kernel
        v71_qk_rmsnorm_fwd_f32_h100_w512_hd64_kernel
        v71_qk_rmsnorm_bwd_f32_h100_w512_hd64_kernel
        v71_attnres_rmsnorm_fwd_f32_h100_kernel
        v71_attnres_pull_postnorm_bwd_f32_h100_kernel
        v71_attnres_dq_f32_h100_kernel
        ${_v71_h100_sm90a_spill_pats}
)
set_tests_properties(hydra3_v71_h100_zero_spill PROPERTIES LABELS "cpu;spill;v71;h100")

add_test(NAME hydra3_v72_sm120_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_model>
        v72_attn_g1_direct_graph_fwd_sm120_kernel
        v72_attn_g1_direct_graph_bwd_sm120_kernel
        v72_block_attnres_rmsnorm_fwd_sm120_kernel
        v72_block_attnres_bwd_bf16_sm120_kernel
        v72_rmsnorm_bwd_sm120_kernel
        v72_event_conv_fwd_sm120_kernel
        v72_event_gru_rec_fwd_sm120_kernel
        v72_event_gru_rec_bwd_sm120_kernel
        v72_event_bias_reduce_bwd_sm120_kernel
        v72_event_conv_bwd_sm120_kernel
        v72_pma4_pool_fwd_sm120_kernel
        v72_pma4_pool_bwd_sm120_kernel
)
set_tests_properties(hydra3_v72_sm120_zero_spill PROPERTIES LABELS "cpu;spill;v72;sm120")

set(_v72_gh200_sm90a_spill_pats "")
if(HYDRA3_CUTLASS_SM90A_AVAILABLE)
    list(APPEND _v72_gh200_sm90a_spill_pats
        sm_90a:V72Gh200SwiGluFwdOp
        sm_90a:V72Gh200SwiGluDgateOp
        sm_90a:v72_gh200_gateup_swiglu_fwd_w256_f512_infer_kernel
        sm_90a:v72_gh200_gateup_swiglu_fwd_w256_f512_train_kernel
    )
endif()

add_test(NAME hydra3_v72_gh200_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v72_model>
        v72_attn_g1_fused_qk_graph_fwd_gh200_kernel
        v72_attn_g1_fused_qk_graph_bwd_gh200_kernel
        v72_block_attnres_rmsnorm_fwd_gh200_w384_kernel
        v72_block_attnres_rmsnorm_fwd_gh200_w256_kernel
        v72_block_attnres_rmsnorm_fwd_gh200_kernel
        v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel
        v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel
        v72_block_attnres_bwd_bf16_gh200_w384_kernel
        v72_block_attnres_bwd_bf16_gh200_w256_kernel
        v72_block_attnres_bwd_bf16_gh200_kernel
        v72_rmsnorm_bwd_gh200_w384_kernel
        v72_rmsnorm_bwd_gh200_w256_kernel
        v72_rmsnorm_bwd_gh200_kernel
        v72_stem_fuse_rmsnorm_fwd_gh200_w384_kernel
        v72_stem_fuse_rmsnorm_fwd_gh200_w256_kernel
        v72_f32_to_bf16_gh200_kernel
        v72_gh200_l2_scrub_kernel
        v72_event_conv_fwd_gh200_kernel
        v72_event_gru_rec_fwd_gh200_kernel
        v72_event_gru_rec_bwd_gh200_kernel
        v72_event_bwd_prep_bf16_gh200_kernel
        v72_event_bias_reduce_bwd_gh200_kernel
        v72_event_conv_bwd_gh200_kernel
        v72_pma4_pool_fwd_gh200_w384_kernel
        v72_pma4_pool_fwd_gh200_w256_kernel
        v72_pma4_pool_fwd_gh200_kernel
        v72_pma4_pool_bwd_gh200_w384_kernel
        v72_pma4_pool_bwd_gh200_kernel
        v72_edit_scorer_fwd_gh200_w384_kernel
        v72_edit_scorer_fwd_gh200_w256_kernel
        v72_edit_scorer_bwd_gh200_kernel
        v72_silu_bias_bwd_gh200_w384_kernel
        v72_silu_bias_bwd_gh200_w256_kernel
        v72_silu_bias_bwd_gh200_kernel
        ${_v72_gh200_sm90a_spill_pats}
)
set_tests_properties(hydra3_v72_gh200_zero_spill PROPERTIES LABELS "cpu;spill;v72;gh200")

add_test(NAME hydra3_v74_deferred_ops_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_hydra3_spill_flags} $<TARGET_FILE:hydra3_gtest_v74_deferred_ops>
        v74_vr3_opp_cv_4cat_kernel
        v74_draw_cv37_trace_kernel
        v74_draw_cv37_loss_bwd_kernel
        v74_d3_capture_s34_kernel
        v74_d3_reset_finished_lanes_kernel
        v74_multi_util_payoffs_kernel
        v74_style_shaping_step_kernel
        v74_style_shaping_trace_kernel
        aivat_v28_accumulate_extra8_kernel
        aivat_v28_eval_vgrp_kernel
        mahcu_extract_draw_cv37_kernel
)
set_tests_properties(hydra3_v74_deferred_ops_zero_spill PROPERTIES LABELS "cpu;spill;v72;v74")
