include(${CMAKE_CURRENT_LIST_DIR}/CutlassCommon.cmake)

# Isolated Hopper sm_90a CUTLASS v4.9.0 SwiGLU EVT + Ping-Pong Persistent WGMMA + PDL target.
add_library(hydra3_v72_cutlass_sm90a STATIC
    cuda/v72/arch/gh200/evt/v72_gh200_swiglu_evt.cu
    cuda/v72/arch/gh200/evt/v72_gh200_swiglu_evt_kernels.cu
)
target_compile_features(hydra3_v72_cutlass_sm90a PUBLIC cxx_std_20)
target_include_directories(hydra3_v72_cutlass_sm90a PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/cuda"
)
target_link_libraries(hydra3_v72_cutlass_sm90a PRIVATE
    CUDA::cudart
    CUDA::cuda_driver
)
if(HYDRA3_CUTLASS_SM90A_AVAILABLE)
    set_target_properties(hydra3_v72_cutlass_sm90a PROPERTIES
        CUDA_ARCHITECTURES "90a-real"
        CUDA_SEPARABLE_COMPILATION OFF
    )
    target_include_directories(hydra3_v72_cutlass_sm90a SYSTEM PRIVATE "${HYDRA3_CUTLASS_INCLUDE_DIR}")
    target_compile_definitions(hydra3_v72_cutlass_sm90a PRIVATE HYDRA3_ENABLE_GH200_CUTLASS_EVT=1)
    target_compile_options(hydra3_v72_cutlass_sm90a PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
        $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUTLASS_SM90A_CUDA_FLAGS}>
    )
else()
    set_target_properties(hydra3_v72_cutlass_sm90a PROPERTIES
        CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}"
        CUDA_SEPARABLE_COMPILATION OFF
    )
    target_compile_definitions(hydra3_v72_cutlass_sm90a PRIVATE HYDRA3_ENABLE_GH200_CUTLASS_EVT=0)
    target_compile_options(hydra3_v72_cutlass_sm90a PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
        $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
    )
endif()

add_library(hydra3_v72_kernels STATIC
    cuda/v72/common/event_gru.cu
    cuda/v72/common/event_gru_bwd.cu
    cuda/v72/common/all_actions_qpriv.cu
    cuda/v72/common/opt_muon_v72.cu
    cuda/v72/common/opt_muon_v72_apply.cu
    cuda/v72/common/opt_muon_v72_hb.cu
    cuda/v72/common/opt_muon_v72_lt.cu
    cuda/v72/common/opt_muon_v72_prep.cu
    cuda/v72/common/attn_g1_graph_tc.cu
    cuda/v72/common/v72_block_ops.cu
    cuda/v72/common/v72_block_ops_rmsnorm.cu
    cuda/v72/common/v72_block_ops_stem_distill.cu
    cuda/v72/common/v72_block_ops_swiglu.cu
    cuda/v72/common/v72_attnres_qk.cu
    cuda/v72/common/v72_attnres_qk_attn.cu
    cuda/v72/common/v72_attnres_qk_elementwise.cu
    cuda/v72/common/v72_attnres_qk_rmsnorm.cu
    cuda/v72/common/v72_heads.cu
    cuda/v72/common/v72_heads_edit.cu
    cuda/v72/common/v72_heads_loss_bwd.cu
    cuda/v72/common/v72_heads_pma.cu
    cuda/v72/common/v72_rl_ops.cu
    cuda/v72/common/v72_rl_ops_adamw.cu
    cuda/v72/common/v72_rl_ops_fork.cu
    cuda/v72/common/v72_rl_ops_gae.cu
    cuda/v72/common/v72_rl_ops_gpa_aux.cu
    cuda/v72/common/v72_rl_ops_host_ops.cu
    cuda/v72/common/v72_rl_ops_league.cu
    cuda/v72/common/v72_rl_ops_league_host.cu
    cuda/v72/common/v72_rl_ops_policy.cu
    cuda/v72/common/v72_rl_ops_ridge.cu
    cuda/v72/common/v72_rl_ops_semimdp.cu
    cuda/v72/common/v72_rl_ops_stats.cu
    cuda/v72/common/v72_rl_ops_tv_batched.cu
    cuda/v72/common/v72_rl_ops_tv_step.cu
    cuda/v72/common/v74_deferred_ops.cu
    cuda/v72/common/v74_deferred_ops_cv.cu
    cuda/v72/common/v74_deferred_ops_d3.cu
    cuda/v72/common/v74_deferred_ops_ridge.cu
    cuda/v72/common/v74_deferred_ops_style.cu
    cuda/v72/common/v72_bnet.cu
    cuda/v72/common/v72_bnet_backward.cu
    cuda/v72/common/v72_bnet_encoder.cu
    cuda/v72/common/v72_bnet_sample.cu
    cuda/v72/common/v72_bnet_sampler.cu
    cuda/v72/common/v72_bnet_train.cu
    cuda/v72/arch/sm120/v72_sm120_dispatch.cu
    cuda/v72/arch/sm120/v72_sm120_gemm.cu
    cuda/v72/arch/sm120/v72_sm120_gemm_autotune.cu
    cuda/v72/arch/sm120/v72_sm120_attn_graph.cu
    cuda/v72/arch/sm120/v72_sm120_attn_graph_bwd.cu
    cuda/v72/arch/sm120/v72_sm120_attn_graph_fwd.cu
    cuda/v72/arch/sm120/v72_sm120_block_ops.cu
    cuda/v72/arch/sm120/v72_sm120_block_ops_rmsnorm_bwd.cu
    cuda/v72/arch/sm120/v72_sm120_event_gru.cu
    cuda/v72/arch/sm120/v72_sm120_event_gru_bwd.cu
    cuda/v72/arch/sm120/v72_sm120_event_gru_bwd_kernels.cu
    cuda/v72/arch/sm120/v72_sm120_heads.cu
    cuda/v72/arch/sm120/v72_sm120_rl_pack.cu
    cuda/v72/arch/gh200/v72_gh200_dispatch.cu
    cuda/v72/arch/gh200/v72_gh200_gemm.cu
    cuda/v72/arch/gh200/v72_gh200_gemm_autotune.cu
    cuda/v72/arch/gh200/v72_gh200_attn_graph.cu
    cuda/v72/arch/gh200/v72_gh200_attn_graph_bwd.cu
    cuda/v72/arch/gh200/v72_gh200_attn_graph_fwd.cu
    cuda/v72/arch/gh200/v72_gh200_block_ops.cu
    cuda/v72/arch/gh200/v72_gh200_block_ops_ar_bwd_w256.cu
    cuda/v72/arch/gh200/v72_gh200_block_ops_ar_bwd_w384.cu
    cuda/v72/arch/gh200/v72_gh200_block_ops_bwd_bf16.cu
    cuda/v72/arch/gh200/v72_gh200_block_ops_bwd_bf16_generic.cu
    cuda/v72/arch/gh200/v72_gh200_block_ops_fwd.cu
    cuda/v72/arch/gh200/v72_gh200_block_ops_fwd_generic.cu
    cuda/v72/arch/gh200/v72_gh200_block_ops_rmsnorm_bwd.cu
    cuda/v72/arch/gh200/v72_gh200_block_ops_stem.cu
    cuda/v72/arch/gh200/v72_gh200_event_gru.cu
    cuda/v72/arch/gh200/v72_gh200_event_gru_bwd.cu
    cuda/v72/arch/gh200/v72_gh200_event_gru_bwd_conv.cu
    cuda/v72/arch/gh200/v72_gh200_event_gru_bwd_rec.cu
    cuda/v72/arch/gh200/v72_gh200_event_gru_conv.cu
    cuda/v72/arch/gh200/v72_gh200_event_gru_rec.cu
    cuda/v72/arch/gh200/v72_gh200_heads.cu
    cuda/v72/arch/gh200/v72_gh200_heads_bwd.cu
    cuda/v72/arch/gh200/v72_gh200_heads_edit.cu
    cuda/v72/arch/gh200/v72_gh200_heads_edit_bwd.cu
    cuda/v72/arch/gh200/v72_gh200_heads_edit_fwd.cu
    cuda/v72/arch/gh200/v72_gh200_heads_fwd.cu
    cuda/v72/arch/gh200/v72_gh200_rl_pack.cu
    cuda/v72/runtime/v72_gpu_target.cu
    cuda/v72/runtime/model_params/params_alloc.cu
    cuda/v72/runtime/model_params/params_io.cu
    cuda/v72/runtime/model_params/params_json.cu
    cuda/v72/runtime/model_params/params_kernels.cu
    cuda/v72/runtime/model_params/params_layout.cu
    cuda/v72/runtime/model_params/params_optimizer.cu
    cuda/v72/runtime/model_params/params_s3.cu
    cuda/v72/runtime/model_params/params_state.cu
    cuda/v72/runtime/model_params/params_workspace.cu
    cuda/v72/runtime/model_fwd/backbone.cu
    cuda/v72/runtime/model_fwd/dist_q_fwd.cu
    cuda/v72/runtime/model_fwd/entry.cu
    cuda/v72/runtime/model_fwd/heads_b1_b2_fwd.cu
    cuda/v72/runtime/model_fwd/kernels_b2_fwd.cu
    cuda/v72/runtime/model_fwd/kernels_dist_q_fwd.cu
    cuda/v72/runtime/model_fwd/kernels_io_fwd.cu
    cuda/v72/runtime/model_fwd/kernels_small_fwd.cu
    cuda/v72/runtime/model_fwd/layer_attn_fwd.cu
    cuda/v72/runtime/model_fwd/layer_ffn_fwd.cu
    cuda/v72/runtime/model_fwd/scorer_fwd.cu
    cuda/v72/runtime/model_fwd/stem_gru.cu
    cuda/v72/runtime/model_fwd/value_head_fwd.cu
    cuda/v72/runtime/model_bwd/action_heads_bwd.cu
    cuda/v72/runtime/model_bwd/actor_heads_bwd.cu
    cuda/v72/runtime/model_bwd/backbone_bwd.cu
    cuda/v72/runtime/model_bwd/belief_b1_bwd.cu
    cuda/v72/runtime/model_bwd/belief_b2_bwd.cu
    cuda/v72/runtime/model_bwd/critic_bwd.cu
    cuda/v72/runtime/model_bwd/entry.cu
    cuda/v72/runtime/model_bwd/graph_bwd.cu
    cuda/v72/runtime/model_bwd/heads_bwd.cu
    cuda/v72/runtime/model_bwd/kernels_b1_bwd.cu
    cuda/v72/runtime/model_bwd/kernels_b2_bwd.cu
    cuda/v72/runtime/model_bwd/kernels_common_bwd.cu
    cuda/v72/runtime/model_bwd/kernels_dist_q_bwd.cu
    cuda/v72/runtime/model_bwd/kernels_edit_scorer_bwd.cu
    cuda/v72/runtime/model_bwd/kernels_heads_bwd.cu
    cuda/v72/runtime/model_bwd/kernels_loss_bwd.cu
    cuda/v72/runtime/model_bwd/kernels_readopp_bwd.cu
    cuda/v72/runtime/model_bwd/kernels_small_proj_bwd.cu
    cuda/v72/runtime/model_bwd/layer_attn_bwd.cu
    cuda/v72/runtime/model_bwd/layer_ffn_bwd.cu
    cuda/v72/runtime/model_bwd/scorer_bwd.cu
    cuda/v72/runtime/model_bwd/stem_bwd.cu
    cuda/v72/runtime/rl/rl_arena.cu
    cuda/v72/runtime/rl/rl_arena_forks.cu
    cuda/v72/runtime/rl/rl_common.cu
    cuda/v72/runtime/rl/rl_grad_snr_bootstrap.cu
    cuda/v72/runtime/rl/rl_grad_snr_driver.cu
    cuda/v72/runtime/rl/rl_grad_snr_finish.cu
    cuda/v72/runtime/rl/rl_grad_snr_rollout.cu
    cuda/v72/runtime/rl/rl_grad_snr_setup.cu
    cuda/v72/runtime/rl/rl_grad_snr_sweeps.cu
    cuda/v72/runtime/rl/rl_imag.cu
    cuda/v72/runtime/rl/rl_kernel_compact.cu
    cuda/v72/runtime/rl/rl_kernel_league_merge.cu
    cuda/v72/runtime/rl/rl_kernel_rollout.cu
    cuda/v72/runtime/rl/rl_kernel_stats.cu
    cuda/v72/runtime/rl/rl_opt_state.cu
    cuda/v72/runtime/rl/rl_opt_state_load.cu
    cuda/v72/runtime/rl/rl_ppo_actor_minibatch.cu
    cuda/v72/runtime/rl/rl_ppo_actor_update.cu
    cuda/v72/runtime/rl/rl_ppo_boot.cu
    cuda/v72/runtime/rl/rl_ppo_bootstrap.cu
    cuda/v72/runtime/rl/rl_ppo_checkpoint.cu
    cuda/v72/runtime/rl/rl_ppo_critic_online.cu
    cuda/v72/runtime/rl/rl_ppo_critic_replay.cu
    cuda/v72/runtime/rl/rl_ppo_critic_update.cu
    cuda/v72/runtime/rl/rl_ppo_driver.cu
    cuda/v72/runtime/rl/rl_ppo_fork_diag.cu
    cuda/v72/runtime/rl/rl_ppo_forks.cu
    cuda/v72/runtime/rl/rl_ppo_post_critic.cu
    cuda/v72/runtime/rl/rl_ppo_prepare_actor.cu
    cuda/v72/runtime/rl/rl_ppo_rollout.cu
    cuda/v72/runtime/rl/rl_ppo_schedule.cu
    cuda/v72/runtime/rl/rl_ppo_setup_models.cu
    cuda/v72/runtime/rl/rl_ppo_setup_resources.cu
    cuda/v72/runtime/rl/rl_ppo_sweeps.cu
    cuda/v72/runtime/rl/rl_ppo_telemetry.cu
    cuda/v72/runtime/rl/rl_sync.cu
    cuda/v72/runtime/rl/rl_training_ops.cu
    cuda/v72/runtime/v72_bnet_trainer.cu
    cuda/v72/runtime/v72_bnet_trainer_kernels.cu
    cuda/v72/runtime/v72_search_b1_worlds.cu
    cuda/v72/runtime/v72_search_riichi_repair.cu
    cuda/v72/runtime/v72_search_inject_worlds.cu
    cuda/v72/runtime/v72_search_god_equation.cu
    cuda/v72/runtime/v72_search_engine.cu
    cuda/v72/runtime/search_r34/bayes_host.cu
    cuda/v72/runtime/search_r34/bayes_reweight.cu
    cuda/v72/runtime/search_r34/belief_worlds.cu
    cuda/v72/runtime/search_r34/driver.cu
    cuda/v72/runtime/search_r34/engine_lifecycle.cu
    cuda/v72/runtime/search_r34/eval_helpers.cu
    cuda/v72/runtime/search_r34/final_select.cu
    cuda/v72/runtime/search_r34/kernels_bayes.cu
    cuda/v72/runtime/search_r34/kernels_r3.cu
    cuda/v72/runtime/search_r34/kernels_r4.cu
    cuda/v72/runtime/search_r34/oorasu_select.cu
    cuda/v72/runtime/search_r34/public_state.cu
    cuda/v72/runtime/search_r34/rollout_eval.cu
    cuda/v72/runtime/search_r34/rollout_halving.cu
    cuda/v72/runtime/search_r34/rollout_plan.cu
    cuda/v72/runtime/search_r34/ws.cu
    cuda/v72/runtime/v72_ponder_candidates.cu
    cuda/v72/runtime/v72_ponder_engine.cu
)
target_include_directories(hydra3_v72_kernels PUBLIC include PRIVATE cuda)
target_compile_features(hydra3_v72_kernels PUBLIC cxx_std_20)
target_link_libraries(hydra3_v72_kernels PUBLIC
    hydra3_host
    hydra3_shared_kernels
    hydra3_v72_cutlass_sm90a
    mahcu_cuda
    CUDA::cudart
    CUDA::cublas
)
set_target_properties(hydra3_v72_kernels PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v72_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

add_library(hydra3_v72_distill STATIC
    cuda/v72/runtime/v72_distill_trainer.cu
    cuda/v72/runtime/v72_distill_kernels.cu
    cuda/v72/runtime/v72_distill_api.cu
    cuda/v72/runtime/eval/aivat_stats.cu
    cuda/v72/runtime/eval/arena_loop.cu
    cuda/v72/runtime/eval/config.cu
    cuda/v72/runtime/eval/driver.cu
    cuda/v72/runtime/eval/json_report.cu
    cuda/v72/runtime/eval/kernels_agari.cu
    cuda/v72/runtime/eval/kernels_combat.cu
    cuda/v72/runtime/eval/kernels_compact.cu
    cuda/v72/runtime/eval/kernels_packet.cu
    cuda/v72/runtime/eval/kernels_state.cu
    cuda/v72/runtime/eval/models.cu
    cuda/v72/runtime/eval/smoke.cu
    cuda/v72/runtime/eval/wave_loop.cu
    cuda/v72/runtime/eval/ws.cu
    src/v72_eval_stats.cpp
    src/v72_eval_stats_aivat.cpp
    src/v72_eval_stats_ci.cpp
    src/v72_eval_stats_summary.cpp
)
# Keep pure .cpp members of hydra3_v72_distill as native ELF when ThinLTO is enabled so mold
# resolves symbols referenced from nvcc ELF eval objects inside the same archive.
if(MAHCU_THIN_LTO)
    set_source_files_properties(
        src/v72_eval_stats.cpp
        src/v72_eval_stats_aivat.cpp
        src/v72_eval_stats_ci.cpp
        src/v72_eval_stats_summary.cpp
        PROPERTIES COMPILE_OPTIONS "-fno-lto"
    )
endif()
target_include_directories(hydra3_v72_distill PUBLIC include PRIVATE cuda "${CMAKE_SOURCE_DIR}/mahcu/cuda")
target_compile_features(hydra3_v72_distill PUBLIC cxx_std_20)
target_link_libraries(hydra3_v72_distill PUBLIC
    hydra3_v72_kernels
    hydra3_v71_kernels
    hydra3_ext_kernels
    hydra3_nn
    mahcu_cuda
    CUDA::cudart
)
set_target_properties(hydra3_v72_distill PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v72_distill PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

include("${CMAKE_CURRENT_LIST_DIR}/../cuda/v72/runtime/ddp/sources.cmake")
add_library(hydra3_v72_ddp STATIC
    cuda/v72/runtime/v72_ddp.cu
    ${HYDRA3_V72_DDP_RUNTIME_SOURCES}
)
target_include_directories(hydra3_v72_ddp PUBLIC include PRIVATE cuda "${CMAKE_SOURCE_DIR}/mahcu/cuda")
target_compile_features(hydra3_v72_ddp PUBLIC cxx_std_20)
target_link_libraries(hydra3_v72_ddp PUBLIC
    hydra3_v72_distill
    hydra3_nn
)
set_target_properties(hydra3_v72_ddp PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v72_ddp PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

add_library(hydra3_v72_bc STATIC
    src/v72_bc_state_bridge.cpp
    cuda/v72/runtime/bc/driver.cu
    cuda/v72/runtime/bc/eval_ckpt.cu
    cuda/v72/runtime/bc/host_utils.cu
    cuda/v72/runtime/bc/kernels.cu
    cuda/v72/runtime/bc/prefetch.cu
    cuda/v72/runtime/bc/rank_ctx.cu
    cuda/v72/runtime/bc/rank_step.cu
    cuda/v72/runtime/bc/staging.cu
    cuda/v72/runtime/bc/test_api.cu
    cuda/v72/runtime/bc/val_eval.cu
)
# Keep pure .cpp members of hydra3_v72_bc as native ELF when ThinLTO is enabled so mold
# resolves symbols referenced from nvcc ELF bc objects inside the same archive.
if(MAHCU_THIN_LTO)
    set_source_files_properties(
        src/v72_bc_state_bridge.cpp
        PROPERTIES COMPILE_OPTIONS "-fno-lto"
    )
endif()
target_include_directories(hydra3_v72_bc PUBLIC include PRIVATE cuda src "${CMAKE_SOURCE_DIR}/mahcu/cuda")
target_compile_features(hydra3_v72_bc PUBLIC cxx_std_20)
target_link_libraries(hydra3_v72_bc PUBLIC
    hydra3_v72_kernels
    hydra3_v71_kernels
    hydra3_nn
    mahcu_cuda
    CUDA::cudart
)
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3_v72_bc PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3_v72_bc PUBLIC hydra3_bc_rust m ${CMAKE_DL_LIBS})
endif()
set_target_properties(hydra3_v72_bc PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v72_bc PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
