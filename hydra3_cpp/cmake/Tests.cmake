add_executable(hydra3_selftest tests/test_host.cpp)
target_link_libraries(hydra3_selftest PRIVATE hydra3_host mahcu_rules)
target_compile_options(hydra3_selftest PRIVATE ${HYDRA3_CXX_WARNINGS})
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3_selftest PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3_selftest PRIVATE hydra3_bc_rust m ${CMAKE_DL_LIBS})
endif()

add_executable(hydra3_gtest_host
    tests/gtest_host_unit.cpp
    tests/gtest_host_unit_io.cpp
)
target_link_libraries(hydra3_gtest_host PRIVATE hydra3_host mahcu_rules GTest::gtest_main)
target_compile_definitions(hydra3_gtest_host PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
target_compile_options(hydra3_gtest_host PRIVATE ${HYDRA3_CXX_WARNINGS})

add_executable(hydra3_gtest_v8_host
    legacy/cuda/v8_proto/tests/gtest_v8_foundation_cpu.cpp
    legacy/cuda/v8_proto/tests/gtest_v8_attn_cpu.cpp
    legacy/cuda/v8_proto/tests/gtest_v8_ffn_moe_cpu.cpp
    legacy/cuda/v8_proto/tests/gtest_v8_belief_cd1_cpu.cpp
    legacy/cuda/v8_proto/tests/gtest_v8_search_mbgfn_cpu.cpp
    legacy/cuda/v8_proto/tests/gtest_v8_heads_opt_cpu.cpp
)
target_include_directories(hydra3_gtest_v8_host SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(hydra3_gtest_v8_host PRIVATE hydra3_host mahcu_rules GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v8_host PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
target_compile_options(hydra3_gtest_v8_host PRIVATE ${HYDRA3_CXX_WARNINGS})

add_executable(hydra3_gtest_v71_host
    legacy/tests/gtest_v71_phase0_cpu.cpp
    legacy/tests/gtest_v71_bc_cpu.cpp
)
target_include_directories(hydra3_gtest_v71_host SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_include_directories(hydra3_gtest_v71_host PRIVATE src legacy/include)
target_link_libraries(hydra3_gtest_v71_host PRIVATE hydra3_host hydra3_legacy_v71_bc_parse hydra3_legacy_ppo_telemetry mahcu_rules GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_host PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
target_compile_options(hydra3_gtest_v71_host PRIVATE ${HYDRA3_CXX_WARNINGS})
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3_gtest_v71_host PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3_gtest_v71_host PRIVATE hydra3_bc_rust m ${CMAKE_DL_LIBS})
endif()

if(HYDRA3_HOST_ASAN)
    foreach(_asan_lib IN ITEMS
        hydra3_build_info
        hydra3_host
        hydra3_legacy_v71_bc_parse
        hydra3_legacy_ppo_telemetry
    )
        target_compile_options(${_asan_lib} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer>"
        )
    endforeach()
    foreach(_asan_target IN ITEMS hydra3_selftest hydra3_gtest_host hydra3_gtest_v8_host hydra3_gtest_v71_host)
        target_compile_options(${_asan_target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer>"
        )
        target_link_options(${_asan_target} PRIVATE
            -fsanitize=address,undefined
            -fno-omit-frame-pointer
        )
    endforeach()
endif()

# Accumulated test executable lists consumed by LintAndGates.cmake (test-fast, test-sanitizer, check-all).
set(HYDRA3_GPU_GTEST_TARGETS "")
set(HYDRA3_ALL_TEST_TARGETS
    mahcu_selftest
    mahcu_cuda_parity
    hydra3_selftest
    hydra3_gtest_host
    hydra3_gtest_v8_host
    hydra3_gtest_v71_host
)

# Register a GPU GoogleTest executable, wire standard CUDA flags and CTest properties,
# and record the target in HYDRA3_GPU_GTEST_TARGETS and HYDRA3_ALL_TEST_TARGETS.
function(hydra3_add_gpu_gtest target)
    cmake_parse_arguments(PARSE_ARGV 1 ARG
        "NO_ASSETS_DIR;CXX_WARNINGS;LINK_BC_RUST;DEFINE_BC_RUST;LEGACY_INCLUDE"
        "GPU_SLOTS;COST;DISCOVER_PREFIX;ENVIRONMENT"
        "SOURCES;LIBS;LABELS"
    )
    if(NOT ARG_GPU_SLOTS)
        set(ARG_GPU_SLOTS 1)
    endif()
    add_executable(${target} ${ARG_SOURCES})
    target_link_libraries(${target} PRIVATE ${ARG_LIBS})
    if(ARG_LEGACY_INCLUDE)
        target_include_directories(${target} PRIVATE legacy/include)
    endif()
    if(NOT ARG_NO_ASSETS_DIR)
        target_compile_definitions(${target} PRIVATE
            HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
        )
    endif()
    if(HYDRA3_HAS_BC_RUST_LIB)
        if(ARG_LINK_BC_RUST)
            target_compile_definitions(${target} PRIVATE HYDRA3_HAS_BC_RUST=1)
            target_link_libraries(${target} PRIVATE hydra3_bc_rust m ${CMAKE_DL_LIBS})
        elseif(ARG_DEFINE_BC_RUST)
            target_compile_definitions(${target} PRIVATE HYDRA3_HAS_BC_RUST=1)
        endif()
    endif()
    set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
    if(ARG_CXX_WARNINGS)
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
            $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
        )
    else()
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
    endif()
    string(JOIN ";" _labels_str ${ARG_LABELS})
    # Intentionally omit static COST properties so CTest's built-in historical LPT scheduler
    # (Testing/Temporary/CTestCostData.txt, active only when COST == 0 in CMake) schedules the
    # true slowest GPU tests at t=0 across parallel MPS slots.
    if(ARG_DISCOVER_PREFIX)
        if(ARG_ENVIRONMENT)
            gtest_discover_tests(${target}
                TEST_PREFIX "${ARG_DISCOVER_PREFIX}"
                EXTRA_ARGS --gtest_brief=1
                DISCOVERY_MODE PRE_TEST
                PROPERTIES
                    LABELS "${_labels_str}"
                    RESOURCE_GROUPS "gpu:${ARG_GPU_SLOTS}"
                    ENVIRONMENT "${ARG_ENVIRONMENT}"
            )
        else()
            gtest_discover_tests(${target}
                TEST_PREFIX "${ARG_DISCOVER_PREFIX}"
                EXTRA_ARGS --gtest_brief=1
                DISCOVERY_MODE PRE_TEST
                PROPERTIES
                    LABELS "${_labels_str}"
                    RESOURCE_GROUPS "gpu:${ARG_GPU_SLOTS}"
            )
        endif()
    else()
        add_test(NAME ${target}
            COMMAND ${target} --gtest_brief=1
        )
        set_tests_properties(${target} PROPERTIES
            LABELS "${_labels_str}"
            RESOURCE_GROUPS "gpu:${ARG_GPU_SLOTS}"
        )
        if(ARG_ENVIRONMENT)
            set_tests_properties(${target} PROPERTIES ENVIRONMENT "${ARG_ENVIRONMENT}")
        endif()
    endif()
    list(APPEND HYDRA3_GPU_GTEST_TARGETS ${target})
    list(APPEND HYDRA3_ALL_TEST_TARGETS ${target})
    set(HYDRA3_GPU_GTEST_TARGETS "${HYDRA3_GPU_GTEST_TARGETS}" PARENT_SCOPE)
    set(HYDRA3_ALL_TEST_TARGETS "${HYDRA3_ALL_TEST_TARGETS}" PARENT_SCOPE)
endfunction()

hydra3_add_gpu_gtest(hydra3_gtest_v8_kernels
    SOURCES legacy/cuda/v8_proto/tests/gtest_v8_kernels_link.cu
    LIBS hydra3_v8_kernels hydra3_nn GTest::gtest_main
    LEGACY_INCLUDE
    LABELS gpu unit v8
    COST 10
)

hydra3_add_gpu_gtest(hydra3_gtest_v71_kernels
    SOURCES legacy/tests/gtest_v71_kernels.cu
    LIBS hydra3_v71_kernels hydra3_nn GTest::gtest_main
    LEGACY_INCLUDE
    LABELS gpu unit v71
    COST 12
)

hydra3_add_gpu_gtest(hydra3_gtest_v71_bc_loss
    SOURCES legacy/tests/gtest_v71_bc_loss.cu
    LIBS hydra3_v71_kernels hydra3_nn GTest::gtest_main
    LEGACY_INCLUDE
    LABELS gpu unit v71
    COST 10
)

hydra3_add_gpu_gtest(hydra3_gtest_v71_fp32
    SOURCES legacy/tests/gtest_v71_fp32.cu
    LIBS hydra3_nn GTest::gtest_main
    LEGACY_INCLUDE
    LABELS gpu unit v71
    COST 16
)

hydra3_add_gpu_gtest(hydra3_gtest_v71_wire
    SOURCES legacy/tests/gtest_v71_wire.cu
    LIBS hydra3_nn mahcu_cuda GTest::gtest_main
    LINK_BC_RUST
    LEGACY_INCLUDE
    LABELS gpu unit v71 parity
    COST 16
)

hydra3_add_gpu_gtest(hydra3_gtest_v71_rl
    SOURCES
        legacy/tests/gtest_v71_rl.cu
        legacy/tests/gtest_v71_rl_waves.cu
        legacy/tests/gtest_v71_rl_ddp_eval.cu
        legacy/tests/gtest_v71_rl_remediation.cu
    LIBS
        hydra3_v71_rl_host
        hydra3_v71_rl_kernels
        hydra3_v71_kernels
        hydra3_nn
        mahcu_cuda
        GTest::gtest_main
    CXX_WARNINGS
    LEGACY_INCLUDE
    DISCOVER_PREFIX "v71_rl."
    LABELS gpu unit v71
    COST 24
)

hydra3_add_gpu_gtest(hydra3_gtest_v71_phase5
    SOURCES
        legacy/tests/gtest_v71_phase5.cu
        legacy/tests/gtest_v71_phase5_oorasu.cu
        legacy/tests/gtest_v71_phase5_oorasu_search.cu
    LIBS
        hydra3_v71_rl_host
        hydra3_v71_rl_kernels
        hydra3_v71_kernels
        hydra3_nn
        $<LINK_LIBRARY:WHOLE_ARCHIVE,mahcu_cuda>
        GTest::gtest_main
    CXX_WARNINGS
    LEGACY_INCLUDE
    LABELS gpu unit v71
    COST 16
)

hydra3_add_gpu_gtest(hydra3_gtest_v71_phase6_rtx5070
    SOURCES
        legacy/tests/gtest_v71_phase6_rollout.cu
        legacy/tests/gtest_v71_phase6_mxfp8.cu
    LIBS hydra3_v71_kernels hydra3_nn mahcu_cuda GTest::gtest_main
    CXX_WARNINGS
    LEGACY_INCLUDE
    LABELS gpu unit v71
    COST 16
)

add_library(hydra3_v72_gtest_main STATIC
    tests/v72_gtest_main.cpp
)
target_link_libraries(hydra3_v72_gtest_main PUBLIC hydra3_v72_kernels GTest::gtest)
target_compile_features(hydra3_v72_gtest_main PUBLIC cxx_std_20)
target_compile_options(hydra3_v72_gtest_main PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
)

hydra3_add_gpu_gtest(hydra3_gtest_v72_phase0
    SOURCES
        tests/v72_phase0/phase0_config_wire_contracts.cu
        tests/v72_phase0/phase0_event_gru_all_actions_gradcheck.cu
        tests/v72_phase0/phase0_dr_control_frontier_chi.cu
        tests/v72_phase0/phase0_wire_aka_kokushi_qboost.cu
        tests/v72_phase0/phase0_cert_bottom_dr_gate_critic_mask.cu
        tests/v72_phase0/phase0_wave4b_hbspo_tv_mask.cu
    LIBS hydra3_v72_kernels mahcu_cuda hydra3_v72_gtest_main
    CXX_WARNINGS
    LABELS gpu unit v72
    COST 12
)

hydra3_add_gpu_gtest(hydra3_gtest_v72_wire_gpu
    SOURCES
        tests/v72_wire_gpu/wire_gpu_public_events_and_muon_orthogonalization.cu
        tests/v72_wire_gpu/wire_gpu_wire_features_score_ladder_parity.cu
        tests/v72_wire_gpu/wire_gpu_stage2b_dama_ryukyoku_claim.cu
        tests/v72_wire_gpu/v73_wire_ext_cpu_ref_scan.cu
        tests/v72_wire_gpu/v73_wire_ext_cpu_ref_opponents.cu
        tests/v72_wire_gpu/v73_wire_ext_cpu_ref_active.cu
        tests/v72_wire_gpu/v73_wire_ext_cpu_ref_fixture.cu
        tests/v72_wire_gpu/v73_wire_ext_dense_packet_verify.cu
        tests/v72_wire_gpu/v73_wire_ext_public_state_verify.cu
        tests/v72_wire_gpu/v73_wire_ext_s3_equivariance_verify.cu
        tests/v72_wire_gpu/v73_wire_ext_test.cu
    LIBS hydra3_v72_kernels mahcu_cuda hydra3_v72_gtest_main
    CXX_WARNINGS
    LABELS gpu unit v72
    COST 12
)

hydra3_add_gpu_gtest(hydra3_gtest_v72_blocks
    SOURCES
        tests/v72_blocks/blocks_norm_attn_softkl_parity.cu
        tests/v72_blocks/blocks_gh200_attn_stem_directed_edges.cu
        tests/v72_blocks/blocks_event_gru_parity.cu
    LIBS hydra3_v72_kernels hydra3_v72_gtest_main
    NO_ASSETS_DIR
    CXX_WARNINGS
    LABELS gpu unit v72
    COST 12
)

hydra3_add_gpu_gtest(hydra3_gtest_v72_heads
    SOURCES
        tests/v72_heads/heads_qk_block_attn_parity.cu
        tests/v72_heads/heads_edit_scorer_pma_parity.cu
        tests/v72_heads/heads_gh200_edit_scorer_silu_parity.cu
    LIBS hydra3_v72_kernels hydra3_v72_gtest_main
    NO_ASSETS_DIR
    CXX_WARNINGS
    LABELS gpu unit v72
    COST 12
)

hydra3_add_gpu_gtest(hydra3_gtest_v72_model
    SOURCES
        tests/v72_model/model_actor_privq_presets.cu
        tests/v72_model/model_belief_distq_event_stride.cu
        tests/v72_model/model_gh200_isolated_parity.cu
        tests/v72_model/model_norm_fd_event_gru_init.cu
        tests/v72_model/model_rec_loop_embedding_lambda.cu
        tests/v72_model/model_legacy_wire_96_104.cu
        tests/v72_model/model_legacy_wire_112_128_block_attn.cu
        tests/v72_model/model_mini5m_wire_v7_edges.cu
        tests/v72_model/model_cand_target_l2_init_v73.cu
        tests/v72_model/model_optional_tpu_wave4b_qpub.cu
    LIBS hydra3_v72_kernels hydra3_v72_gtest_main
    NO_ASSETS_DIR
    CXX_WARNINGS
    LABELS gpu unit v72
    COST 18
)

hydra3_add_gpu_gtest(hydra3_gtest_v72_distill
    SOURCES tests/gtest_v72_distill.cu
    LIBS hydra3_v72_distill hydra3_v72_gtest_main
    CXX_WARNINGS
    LABELS gpu unit v72
    GPU_SLOTS 2
    COST 20
)

hydra3_add_gpu_gtest(hydra3_gtest_v72_rl
    SOURCES
        tests/v72_rl/rl_anchor_adamw_ppo_semimdp.cu
        tests/v72_rl/rl_priv_revkl_arena_semimdp_league.cu
        tests/v72_rl/rl_undiscounted_vrpo_rollout_accum.cu
        tests/v72_rl/rl_philox_sampler_league_merge_critic.cu
        tests/v72_rl/rl_counterfactual_fork_regret_verifier.cu
        tests/v72_rl/rl_terminal_ring_philox_logsoftmax.cu
        tests/v72_rl/rl_fork_pairs_critic_warmup_privq.cu
        tests/v72_rl/rl_all_actions_vpi_qboost_truncation.cu
        tests/v72_rl/rl_aivat_zero_mean_actor_only.cu
        tests/v72_rl/rl_imag_deal_inter_kyoku_cv.cu
        tests/v72_rl/rl_cautious_adamw_heldout_forward_kl.cu
        tests/v72_rl/rl_vr2_correlation_decoupled_adam_def7_distq.cu
        tests/v72_rl/rl_ckpt_metadata_critic_muon_five_mw.cu
        tests/v72_rl/rl_tv_uniform_capture_pure_vhead_cand_target.cu
        tests/v72_rl/rl_terminal_batched_uint4_roundtrip.cu
        tests/v72_rl/rl_batched_uint4_tv_verify.cu
        tests/v72_rl/rl_league_slice_pack_active_start.cu
    LIBS hydra3_v72_kernels mahcu_cuda hydra3_v72_gtest_main
    CXX_WARNINGS
    DISCOVER_PREFIX "v72_rl."
    LABELS gpu unit v72
    GPU_SLOTS 4
    COST 20
)

hydra3_add_gpu_gtest(hydra3_gtest_v74_deferred_ops
    SOURCES
        tests/v74_deferred_ops/deferred_ops_vr3_draw_cv37.cu
        tests/v74_deferred_ops/deferred_ops_aivat_oorasu_multi_utility.cu
    LIBS hydra3_v72_kernels mahcu_cuda hydra3_v72_gtest_main
    CXX_WARNINGS
    LABELS gpu unit v72 v74
    COST 8
)

hydra3_add_gpu_gtest(hydra3_gtest_v72_eval
    SOURCES
        tests/v72_eval/eval_crn_checkpoint_aivat_portfolio.cu
        tests/v72_eval/eval_continuous_refill_agari_json.cu
        $<TARGET_OBJECTS:hydra3_v72_mjai_cli>
    LIBS hydra3_v72_distill hydra3_v71_rl_host hydra3_v72_gtest_main
    CXX_WARNINGS
    LINK_BC_RUST
    DISCOVER_PREFIX "v72_eval."
    LABELS gpu unit v72
    GPU_SLOTS 4
    COST 20
)

hydra3_add_gpu_gtest(hydra3_gtest_v72_ddp
    SOURCES
        tests/v72_ddp/ddp_stage_smoke_validation.cu
        tests/v72_ddp/ddp_checkpoint_league_resume.cu
    LIBS hydra3_v72_ddp hydra3_v72_gtest_main
    CXX_WARNINGS
    DISCOVER_PREFIX "v72_ddp."
    LABELS gpu unit v72
    GPU_SLOTS 4
    COST 24
)

hydra3_add_gpu_gtest(hydra3_gtest_v72_bnet
    SOURCES tests/gtest_v72_bnet.cu
    LIBS hydra3_v72_kernels hydra3_v72_gtest_main
    NO_ASSETS_DIR
    CXX_WARNINGS
    LABELS gpu unit v72
    COST 20
)

hydra3_add_gpu_gtest(hydra3_gtest_v72_search
    SOURCES
        tests/v72_search/search_bnet_god_equation_rungs.cu
        tests/v72_search/search_dora_riichi_legality.cu
        tests/v72_search/search_agari_r4_valid_cnt.cu
        tests/v72_search/search_bnet_hall_ponder_bayes.cu
    LIBS hydra3_v72_kernels mahcu_cuda hydra3_v72_gtest_main
    CXX_WARNINGS
    LABELS gpu unit v72
    GPU_SLOTS 4
    COST 24
)

hydra3_add_gpu_gtest(hydra3_gtest_v72_search_r34
    SOURCES
        tests/v72_search_r34/search_r34_ooorasu_rung34_ura.cu
        tests/v72_search_r34/search_r34_oorasu_injected_worlds.cu
        tests/v72_search_r34/search_r34_partial_invalid_hot_cache.cu
        tests/v72_search_r34/search_r34_kyoku_latch_direct_actor.cu
        tests/v72_search_r34/search_r34_furiten_claim_batch.cu
    LIBS hydra3_v72_distill hydra3_v72_gtest_main
    CXX_WARNINGS
    DISCOVER_PREFIX "v72_r34."
    LABELS gpu unit v72
    GPU_SLOTS 4
    COST 28
)

hydra3_add_gpu_gtest(hydra3_gtest_v72_slice9
    SOURCES tests/gtest_v72_slice9.cu
    LIBS hydra3_v72_distill hydra3_v72_gtest_main
    CXX_WARNINGS
    LABELS gpu unit v72
    GPU_SLOTS 4
    COST 28
)

foreach(_v71_g4_wave IN ITEMS 2 3 4 5 6)
    hydra3_add_gpu_gtest("hydra3_gtest_v71_g4_wave${_v71_g4_wave}"
        SOURCES "legacy/tests/gtest_v71_g4_wave${_v71_g4_wave}.cu"
        LIBS hydra3_v71_kernels hydra3_nn GTest::gtest_main
        LEGACY_INCLUDE
        LABELS gpu unit v71 g4
        COST 16
        ENVIRONMENT "HYDRA3_FORCE_G4_PROFILE=1"
    )
endforeach()

hydra3_add_gpu_gtest(hydra3_gtest_v71_h100
    SOURCES
        legacy/tests/gtest_v71_h100_core.cu
        legacy/tests/gtest_v71_h100_opt.cu
        legacy/tests/gtest_v71_h100_attn.cu
        legacy/tests/gtest_v71_h100_tail.cu
        legacy/tests/gtest_v71_h100_wave6.cu
        legacy/tests/gtest_v71_h100_evt.cu
        legacy/tests/gtest_v71_h100_tf32.cu
        legacy/tests/gtest_v71_h100_tf32_evt.cu
    LIBS
        $<LINK_LIBRARY:WHOLE_ARCHIVE,hydra3_v71_cutlass_sm90a>
        hydra3_v71_kernels
        hydra3_nn
        GTest::gtest_main
    NO_ASSETS_DIR
    LEGACY_INCLUDE
    LABELS gpu unit v71 h100
    COST 12
)

hydra3_add_gpu_gtest(hydra3_gtest_v71_ddp
    SOURCES
        legacy/tests/gtest_v71_ddp.cu
        legacy/tests/gtest_v71_ddp_sync.cu
    LIBS hydra3_v71_kernels hydra3_v71_rl_host hydra3_nn GTest::gtest_main
    DEFINE_BC_RUST
    LEGACY_INCLUDE
    LABELS gpu unit v71 g4
    COST 12
    ENVIRONMENT "HYDRA3_FORCE_G4_PROFILE=1"
)

add_executable(hydra3_gradcheck_v71 legacy/tests/test_gradcheck_v71.cu)
target_include_directories(hydra3_gradcheck_v71 PRIVATE legacy/include)
target_link_libraries(hydra3_gradcheck_v71 PRIVATE hydra3_nn)
set_target_properties(hydra3_gradcheck_v71 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gradcheck_v71 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gradcheck_v71
    COMMAND hydra3_gradcheck_v71
)
set_tests_properties(hydra3_gradcheck_v71 PROPERTIES LABELS "gpu;gradcheck;v71" RESOURCE_GROUPS "gpu:1" COST 18)
list(APPEND HYDRA3_ALL_TEST_TARGETS hydra3_gradcheck_v71)

# Legacy/v7/G4 GTest suite table: "target;source;legacy_prefix;ctest_cost".
# _gt_prefix is retained in the spec tuple for historical gtest_discover_tests compatibility
# while CTest executes each binary whole-suite for minimal MPS launch overhead.
foreach(_gtest_spec
    "hydra3_gtest_mxfp8;legacy/tests/gtest_mxfp8_gemm.cu;mxfp8.;20"
    "hydra3_gtest_attn;legacy/tests/gtest_attn.cu;attn.;18"
    "hydra3_gtest_ln;legacy/tests/gtest_layernorm_ew.cu;ln.;10"
    "hydra3_gtest_scorer_opt;legacy/tests/gtest_scorer_loss_opt.cu;scorer_opt.;10"
    "hydra3_gtest_scorer_mlp;legacy/tests/gtest_scorer_mlp.cu;scorer_mlp.;10"
    "hydra3_gtest_v7;legacy/tests/gtest_v7.cu;v7.;10"
    "hydra3_gtest_v7_rl;legacy/tests/gtest_v7_rl.cu;v7_rl.;22"
    "hydra3_gtest_v7_rl_run5;legacy/tests/gtest_v7_rl_run5.cu;v7_rl_run5.;10"
    "hydra3_gtest_g4;legacy/tests/gtest_g4_kernels.cu;g4.;10"
    "hydra3_gtest_g4_wave3;legacy/tests/gtest_g4_wave3.cu;g4_w3.;20"
    "hydra3_gtest_g4_wave4;legacy/tests/gtest_g4_wave4.cu;g4_w4.;20"
    "hydra3_gtest_g4_wave5;legacy/tests/gtest_g4_wave5.cu;g4_w5.;20"
    "hydra3_gtest_g4_wave6;legacy/tests/gtest_g4_wave6.cu;g4_w6.;20"
)
    list(GET _gtest_spec 0 _gt_target)
    list(GET _gtest_spec 1 _gt_src)
    list(GET _gtest_spec 2 _gt_prefix)
    list(GET _gtest_spec 3 _gt_cost)
    hydra3_add_gpu_gtest(${_gt_target}
        SOURCES ${_gt_src}
        LIBS hydra3_nn GTest::gtest_main
        LEGACY_INCLUDE
        LABELS gpu unit
        COST ${_gt_cost}
    )
endforeach()
target_sources(hydra3_gtest_v7_rl PRIVATE legacy/tests/gtest_bc_upgrade.cu)

add_executable(hydra3_test_phase1 tests/test_phase1_mahcu.cu)
target_link_libraries(hydra3_test_phase1 PRIVATE hydra3_host
    $<LINK_LIBRARY:WHOLE_ARCHIVE,mahcu_cuda> CUDA::cudart)
set_target_properties(hydra3_test_phase1 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_test_phase1 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)

add_executable(hydra3_parity_test
    legacy/tests/test_parity_fwd.cu
    legacy/tests/test_parity_train.cu
    legacy/tests/test_parity_v7.cu
)
target_include_directories(hydra3_parity_test PRIVATE legacy/include)
target_link_libraries(hydra3_parity_test PRIVATE hydra3_nn)
set_target_properties(hydra3_parity_test PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_parity_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)

add_executable(hydra3_gradcheck
    legacy/tests/test_gradcheck_ln.cu
    legacy/tests/test_gradcheck_attn_scorer.cu
    legacy/tests/test_gradcheck_v7.cu
)
target_include_directories(hydra3_gradcheck PRIVATE legacy/include)
target_link_libraries(hydra3_gradcheck PRIVATE hydra3_nn)
set_target_properties(hydra3_gradcheck PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gradcheck PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)

list(APPEND HYDRA3_ALL_TEST_TARGETS
    hydra3_test_phase1
    hydra3_parity_test
    hydra3_gradcheck
)

# Generate CTest GPU resource spec (concurrent lightweight GPU slots on 1 device).
set(HYDRA3_CTEST_GPU_SLOTS "12" CACHE STRING "Concurrent CTest GPU slots on local device")
set(HYDRA3_CTEST_RESOURCES "${CMAKE_BINARY_DIR}/ctest_resources.json")
file(WRITE "${HYDRA3_CTEST_RESOURCES}"
"{\n  \"version\": { \"major\": 1, \"minor\": 0 },\n  \"local\": [\n    { \"gpu\": [ { \"id\": \"0\", \"slots\": ${HYDRA3_CTEST_GPU_SLOTS} } ] }\n  ]\n}\n"
)

gtest_discover_tests(hydra3_gtest_host
    TEST_PREFIX "host."
    PROPERTIES LABELS "cpu;unit"
)

gtest_discover_tests(hydra3_gtest_v8_host
    TEST_PREFIX "v8_host."
    PROPERTIES LABELS "cpu;unit;v8"
)

gtest_discover_tests(hydra3_gtest_v71_host
    TEST_PREFIX "v71_host."
    PROPERTIES LABELS "cpu;unit;v71"
)

add_test(NAME hydra3_selftest
    COMMAND hydra3_selftest ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_fixture.safetensors
)
set_tests_properties(hydra3_selftest PROPERTIES LABELS "cpu;smoke")

add_test(NAME hydra3_code_hygiene
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_code_hygiene.py ${CMAKE_SOURCE_DIR}
)
set_tests_properties(hydra3_code_hygiene PROPERTIES LABELS "cpu;lint" COST 12)

add_test(NAME hydra3_test_phase1
    COMMAND hydra3_test_phase1 ${CMAKE_SOURCE_DIR}/mahcu/assets
)
set_tests_properties(hydra3_test_phase1 PROPERTIES LABELS "gpu;parity" RESOURCE_GROUPS "gpu:1" COST 8)

add_test(NAME hydra3_gradcheck
    COMMAND hydra3_gradcheck
)
set_tests_properties(hydra3_gradcheck PROPERTIES LABELS "gpu;gradcheck" RESOURCE_GROUPS "gpu:1" COST 8)

add_test(NAME hydra3_parity_forward_edit
    COMMAND hydra3_parity_test --mode forward ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_fixture.safetensors
)
set_tests_properties(hydra3_parity_forward_edit PROPERTIES LABELS "gpu;parity" RESOURCE_GROUPS "gpu:1" COST 10)

add_test(NAME hydra3_parity_forward_plain
    COMMAND hydra3_parity_test --mode forward ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_plain_fixture.safetensors
)
set_tests_properties(hydra3_parity_forward_plain PROPERTIES LABELS "gpu;parity" RESOURCE_GROUPS "gpu:1" COST 10)

add_test(NAME hydra3_parity_train_edit
    COMMAND hydra3_parity_test --mode train ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_fixture.safetensors
)
set_tests_properties(hydra3_parity_train_edit PROPERTIES LABELS "gpu;parity" RESOURCE_GROUPS "gpu:2" COST 15)

add_test(NAME hydra3_parity_train_plain
    COMMAND hydra3_parity_test --mode train ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_plain_fixture.safetensors
)
set_tests_properties(hydra3_parity_train_plain PROPERTIES LABELS "gpu;parity" RESOURCE_GROUPS "gpu:2" COST 15)

add_test(NAME hydra3_parity_v7
    COMMAND hydra3_parity_test --mode v7
)
set_tests_properties(hydra3_parity_v7 PROPERTIES LABELS "gpu;parity" RESOURCE_GROUPS "gpu:2" COST 30)

add_test(NAME hydra3_eval_sanity
    COMMAND hydra3_parity_test --mode eval --tables ${CMAKE_SOURCE_DIR}/mahcu/assets ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_fixture.safetensors
)
set_tests_properties(hydra3_eval_sanity PROPERTIES LABELS "gpu;parity" RESOURCE_GROUPS "gpu:2" COST 25)

add_test(NAME mahcu_cuda_parity
    COMMAND $<TARGET_FILE:mahcu_cuda_parity> ${CMAKE_SOURCE_DIR}/mahcu/assets
)
set_tests_properties(mahcu_cuda_parity PROPERTIES LABELS "gpu;mahcu" RESOURCE_GROUPS "gpu:2" COST 19)

hydra3_add_gpu_gtest(hydra3_gtest_ext_parity
    SOURCES tests/gtest_ext_parity.cu
    LIBS hydra3_ext_kernels mahcu_cuda GTest::gtest_main
    LABELS gpu unit ext
    COST 14
)

add_executable(hydra3_ext_parity_tool
    tests/ext_parity_tool.cu
    tests/ext_parity_tool/ext_parity_tool_nets.cu
    tests/ext_parity_tool/ext_parity_tool_trace_dump.cu
)
target_link_libraries(hydra3_ext_parity_tool PRIVATE hydra3_ext_kernels mahcu_cuda)
set_target_properties(hydra3_ext_parity_tool PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_ext_parity_tool PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
