include(${CMAKE_CURRENT_LIST_DIR}/CutlassCommon.cmake)

# CUTLASS sm_90a v7.1 H100 FFN EVT (90a-real-exclusive CUDA target).
add_library(hydra3_v71_cutlass_sm90a STATIC
    cuda/v71/arch/h100/evt/ff0_gelu_evt.cu
    cuda/v71/arch/h100/evt/ff2_dgelu_evt.cu
    cuda/v71/arch/h100/evt/tf32_gemm_h100.cu
    cuda/v71/arch/h100/evt/tf32_ffn_evt_h100.cu
)
target_compile_features(hydra3_v71_cutlass_sm90a PUBLIC cxx_std_20)
target_include_directories(hydra3_v71_cutlass_sm90a PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/cuda"
)
target_link_libraries(hydra3_v71_cutlass_sm90a PRIVATE
    hydra3_device_profile
    CUDA::cudart
    CUDA::cuda_driver
)
if(HYDRA3_CUTLASS_SM90A_AVAILABLE)
    set_target_properties(hydra3_v71_cutlass_sm90a PROPERTIES
        CUDA_ARCHITECTURES "90a-real"
        CUDA_SEPARABLE_COMPILATION OFF
    )
    target_include_directories(hydra3_v71_cutlass_sm90a SYSTEM PRIVATE "${HYDRA3_CUTLASS_INCLUDE_DIR}")
    target_compile_definitions(hydra3_v71_cutlass_sm90a PRIVATE HYDRA3_ENABLE_H100_CUTLASS_EVT=1)
    target_compile_options(hydra3_v71_cutlass_sm90a PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
        $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUTLASS_SM90A_CUDA_FLAGS}>
    )
else()
    set_target_properties(hydra3_v71_cutlass_sm90a PROPERTIES
        CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}"
        CUDA_SEPARABLE_COMPILATION OFF
    )
    target_compile_definitions(hydra3_v71_cutlass_sm90a PRIVATE HYDRA3_ENABLE_H100_CUTLASS_EVT=0)
    target_compile_options(hydra3_v71_cutlass_sm90a PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
        $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
    )
endif()

# Architecture-neutral v7.1 common kernels (zero arch/g4 or arch/h100 dependencies).
add_library(hydra3_v71_common_kernels STATIC
    cuda/v71/common/rmsnorm.cu
    cuda/v71/common/gelu_erff.cu
    cuda/v71/common/attn_g1_fp32.cu
    cuda/v71/common/attnres_fwd.cu
    cuda/v71/common/attnres_bwd.cu
    cuda/v71/common/scorer_softcap.cu
    cuda/v71/common/pma_simbav2_critic.cu
    cuda/v71/common/belief_heads.cu
    cuda/v71/common/opt_cautious_adamw.cu
    cuda/v71/common/opt_muon_pion.cu
    cuda/v71/common/bc_loss.cu
    cuda/v71/common/bc_eval_gather.cu
)
target_include_directories(hydra3_v71_common_kernels PUBLIC include PRIVATE cuda)
target_compile_features(hydra3_v71_common_kernels PUBLIC cxx_std_20)
target_link_libraries(hydra3_v71_common_kernels PUBLIC
    hydra3_host
    hydra3_device_profile
    mahcu_cuda
    CUDA::cudart
    CUDA::cublasLt
    CUDA::cuda_driver
)
set_target_properties(hydra3_v71_common_kernels PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v71_common_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

# Isolated Blackwell G4 v7.1 kernels (bc_graph_g4.cu remains in hydra3_nn).
add_library(hydra3_v71_g4_kernels STATIC
    cuda/v71/arch/g4/attn_g1_tc.cu
    cuda/v71/arch/g4/fused_bf16.cu
    cuda/v71/arch/g4/attnres_bf16.cu
    cuda/v71/arch/g4/attnres_dq.cu
    cuda/v71/arch/g4/qk_rmsnorm_bwd.cu
)
target_include_directories(hydra3_v71_g4_kernels PUBLIC include PRIVATE cuda)
target_compile_features(hydra3_v71_g4_kernels PUBLIC cxx_std_20)
target_link_libraries(hydra3_v71_g4_kernels PUBLIC
    hydra3_v71_common_kernels
    hydra3_device_profile
    CUDA::cudart
    CUDA::cuda_driver
)
set_target_properties(hydra3_v71_g4_kernels PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v71_g4_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

# Isolated non-CUTLASS Hopper H100 v7.1 kernels compiled for HYDRA3_EFFECTIVE_CUDA_ARCHS
# so local RTX 5070 tests, zero-spill checks, and sanitizers keep running (bc_graph_h100*.cu
# remains in hydra3_nn).
add_library(hydra3_v71_h100_kernels STATIC
    cuda/v71/arch/h100/attn_g1_fwd.cu
    cuda/v71/arch/h100/attn_g1_bwd.cu
    cuda/v71/arch/h100/attn_g1_fused_qk_fwd.cu
    cuda/v71/arch/h100/attn_g1_fused_qk_bwd.cu
    cuda/v71/arch/h100/attnres_fwd.cu
    cuda/v71/arch/h100/attnres_bwd.cu
    cuda/v71/arch/h100/attnres_dq.cu
    cuda/v71/arch/h100/rmsnorm.cu
    cuda/v71/arch/h100/opt_adamw_simba.cu
    cuda/v71/arch/h100/gelu.cu
    cuda/v71/arch/h100/qk_rmsnorm.cu
    cuda/v71/arch/h100/pma4.cu
    cuda/v71/arch/h100/scorer_kernels.cu
    cuda/v71/arch/h100/belief_kernels.cu
    cuda/v71/arch/h100/critic_compact.cu
    cuda/v71/arch/h100/stem_slice_kernels.cu
    cuda/v71/arch/h100/attn_g1_tf32_fwd.cu
    cuda/v71/arch/h100/attn_g1_tf32_bwd.cu
    cuda/v71/arch/h100/attn_g1_tf32_fused_qk_fwd.cu
    cuda/v71/arch/h100/attn_g1_tf32_fused_qk_bwd.cu
    cuda/v71/arch/h100/attn_g1_fp32_fused_qk_fwd.cu
    cuda/v71/arch/h100/sgemm_fp32_h100.cu
    cuda/v71/arch/h100/norm_gelu_f32_h100.cu
    cuda/v71/arch/h100/attnres_f32_h100.cu
    cuda/v71/arch/h100/phase5_h100.cu
    cuda/v71/arch/h100/phase5_h100_oorasu.cu
)
target_include_directories(hydra3_v71_h100_kernels PUBLIC include PRIVATE cuda)
target_compile_features(hydra3_v71_h100_kernels PUBLIC cxx_std_20)
target_link_libraries(hydra3_v71_h100_kernels PUBLIC
    hydra3_v71_common_kernels
    hydra3_device_profile
    CUDA::cudart
    CUDA::cuda_driver
)
set_target_properties(hydra3_v71_h100_kernels PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v71_h100_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

# Explicit per-GPU runtime dispatch table routing across Generic / BlackwellG4 / HopperH100.
add_library(hydra3_v71_dispatch STATIC
    cuda/v71/runtime/kernel_dispatch.cu
)
target_include_directories(hydra3_v71_dispatch PUBLIC include PRIVATE cuda)
target_compile_features(hydra3_v71_dispatch PUBLIC cxx_std_20)
target_link_libraries(hydra3_v71_dispatch PUBLIC
    hydra3_v71_common_kernels
    hydra3_v71_g4_kernels
    hydra3_v71_h100_kernels
    hydra3_v71_cutlass_sm90a
    hydra3_device_profile
)
set_target_properties(hydra3_v71_dispatch PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v71_dispatch PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

# Aggregate umbrella INTERFACE target for all v7.1 core + per-GPU kernel backends.
add_library(hydra3_v71_kernels INTERFACE)
target_link_libraries(hydra3_v71_kernels INTERFACE
    hydra3_v71_dispatch
    hydra3_v71_common_kernels
    hydra3_v71_g4_kernels
    hydra3_v71_h100_kernels
    hydra3_v71_cutlass_sm90a
    hydra3_v8_kernels
)

# Defined after hydra3_nn (LegacyAndV7Kernels.cmake) so rollout/league_rollout -> V71PolicyRunner
# and ppo_v71_critic -> RL kernels stay strictly acyclic.
function(hydra3_define_v71_rl_targets)
    add_library(hydra3_v71_rl_kernels STATIC
        cuda/v71/rl/rl_adv.cu
        cuda/v71/rl/rl_loss.cu
        cuda/v71/rl/rollout.cu
        cuda/v71/rl/league_rollout.cu
        cuda/v71/rl/critic_fifo.cu
        cuda/v71/phase5/vrpo_qboost.cu
        cuda/v71/phase5/pikl_rerank.cu
    )
    target_include_directories(hydra3_v71_rl_kernels PUBLIC include PRIVATE cuda)
    target_compile_features(hydra3_v71_rl_kernels PUBLIC cxx_std_20)
    target_link_libraries(hydra3_v71_rl_kernels PUBLIC
        hydra3_nn
        hydra3_v71_kernels
        hydra3_v8_kernels
        mahcu_cuda
        CUDA::cudart
        CUDA::cuda_driver
    )
    set_target_properties(hydra3_v71_rl_kernels PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
    if(HYDRA3_DEVICE_SANITIZE_MEMCHECK AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        # CUDA 13.5 cuCatch mis-tracks pointer bounds when cicc reassociates
        # `xp + (fi - f * priv_dim)` into `(xp - f * priv_dim) + fi` at vrpo_qboost.cu:555.
        # Keep vrpo_qboost.cu on automatic hybrid binary memcheck (0 errors, 211 ms) while
        # keeping all other v71_rl_kernels TUs on cuCatch (CUDA_SEPARABLE_COMPILATION=OFF).
        set(_v71_rl_cuda_no_san ${HYDRA3_CUDA_FLAGS})
        list(REMOVE_ITEM _v71_rl_cuda_no_san "-fdevice-sanitize=memcheck")
        target_compile_options(hydra3_v71_rl_kernels PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
            $<$<COMPILE_LANGUAGE:CUDA>:${_v71_rl_cuda_no_san}>
        )
        set(_v71_rl_cucatch_srcs
            cuda/v71/rl/rl_adv.cu
            cuda/v71/rl/rl_loss.cu
            cuda/v71/rl/rollout.cu
            cuda/v71/rl/league_rollout.cu
            cuda/v71/rl/critic_fifo.cu
            cuda/v71/phase5/pikl_rerank.cu
        )
        set_source_files_properties(${_v71_rl_cucatch_srcs} PROPERTIES
            COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-fdevice-sanitize=memcheck>"
        )
    else()
        target_compile_options(hydra3_v71_rl_kernels PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
            $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
        )
    endif()

    add_library(hydra3_v71_rl_host STATIC
        src/cli_common.cpp
        src/bc_eval_v71.cpp
        src/bc_eval_v71_h100.cpp
        src/bc_eval_v71_h100_runner.cpp
        src/ppo_v71_critic.cpp
        src/ppo_v71_critic_vrpo.cpp
        src/ppo_league_pfsp.cpp
        src/ppo_league_pfsp_io.cpp
        src/v71_ppo_parse.cpp
        src/v71_ppo_grp.cpp
        src/v71_ppo_eval_helpers.cpp
        src/ppo_v71_step.cpp
        src/ppo_v71_ddp_worker.cpp
        src/ppo_v71_ddp_worker_actor.cpp
        src/ppo_v71_ddp_worker_phases.cpp
        src/ppo_v71_ddp.cpp
        src/cli_ppo_v71.cpp
        src/ppo_exploiters.cpp
        src/ppo_exploiters_psro.cpp
        src/v71_vrpo_trainer.cpp
        src/v71_oorasu_pmcpa.cpp
        src/v71_rung1_cli_parse.cpp
        src/v71_rung1_sampler.cpp
        src/v71_rung1_sampler_heuristics.cpp
        src/v71_rung1_search.cpp
        src/v71_rung1_search_ws.cpp
        src/v71_rung1_search_belief.cpp
        src/v71_rung1_search_vrpo.cpp
        src/v71_rung1_search_rollout.cpp
        src/v71_rung1_search_policy.cpp
        src/v71_mjai_rung1_bridge.cpp
        src/v71_rung1_eval.cpp
        src/evaluator_v71.cpp
        src/evaluator_v71_core.cpp
        src/evaluator_v71_cli.cpp
    )
    target_include_directories(hydra3_v71_rl_host PUBLIC include PRIVATE src)
    target_compile_features(hydra3_v71_rl_host PUBLIC cxx_std_20)
    target_link_libraries(hydra3_v71_rl_host PUBLIC
        hydra3_v71_rl_kernels
        hydra3_v71_kernels
        hydra3_nn
        mahcu_cuda
    )
    target_compile_options(hydra3_v71_rl_host PRIVATE ${HYDRA3_CXX_WARNINGS})
    if(HYDRA3_HAS_BC_RUST_LIB)
        target_compile_definitions(hydra3_v71_rl_host PRIVATE HYDRA3_HAS_BC_RUST=1)
        target_link_libraries(hydra3_v71_rl_host PUBLIC hydra3_bc_rust m ${CMAKE_DL_LIBS})
    endif()
endfunction()
