find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(GTest REQUIRED)
include(GoogleTest)

set(HYDRA3_CXX_WARNINGS
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wconversion
    -Wsign-conversion
    -Wcast-qual
    -Wdouble-promotion
    -Wformat=2
    -Wold-style-cast
    -Wundef
    -Wnull-dereference
    -Woverloaded-virtual
)
if(HYDRA3_WERROR)
    list(APPEND HYDRA3_CXX_WARNINGS -Werror)
endif()

if(NOT DEFINED HYDRA3_EFFECTIVE_CUDA_ARCHS OR "${HYDRA3_EFFECTIVE_CUDA_ARCHS}" STREQUAL "")
    set(HYDRA3_CUDA_ARCHS "120" CACHE STRING "CUDA architectures (e.g. 120, 80, 90a, 90a;120a)")
    set(HYDRA3_EFFECTIVE_CUDA_ARCHS "")
    set(HYDRA3_SPILL_REQUIRED_ARCHS "")
    set(MAHCU_SPILL_REQUIRED_ARCHS "")
    set(HYDRA3_SPILL_FORBID_ARCHS "")
    set(HYDRA3_NEEDS_LEGACY_120A FALSE)
    foreach(_arch IN LISTS HYDRA3_CUDA_ARCHS)
        if(_arch MATCHES "^(90a|100a|120a)$")
            list(APPEND HYDRA3_EFFECTIVE_CUDA_ARCHS "${_arch}-real")
            list(APPEND HYDRA3_SPILL_REQUIRED_ARCHS "sm_${_arch}")
            list(APPEND MAHCU_SPILL_REQUIRED_ARCHS "sm_${_arch}")
        else()
            list(APPEND HYDRA3_EFFECTIVE_CUDA_ARCHS "${_arch}")
            string(REGEX REPLACE "-(real|virtual)$" "" _base "${_arch}")
            list(APPEND HYDRA3_SPILL_REQUIRED_ARCHS "sm_${_base}")
            list(APPEND MAHCU_SPILL_REQUIRED_ARCHS "sm_${_base}")
        endif()
    endforeach()
    if(("120" IN_LIST HYDRA3_CUDA_ARCHS) AND NOT ("120a" IN_LIST HYDRA3_CUDA_ARCHS) AND NOT ("120a-real" IN_LIST HYDRA3_CUDA_ARCHS))
        set(HYDRA3_NEEDS_LEGACY_120A TRUE)
        list(APPEND HYDRA3_SPILL_REQUIRED_ARCHS "sm_120a")
    endif()
endif()
set(HYDRA3_CUDA_FLAGS
    --expt-relaxed-constexpr
    --threads=0
    $<$<NOT:$<CONFIG:Debug>>:-Xptxas=-O3>
    $<$<NOT:$<CONFIG:Debug>>:--split-compile=0>
    -Xcompiler=-Wall,-Wextra,-Wconversion,-Wsign-conversion,-Wshadow
)
if(HYDRA3_NEEDS_LEGACY_120A)
    list(APPEND HYDRA3_CUDA_FLAGS -gencode arch=compute_120a,code=sm_120a)
endif()
if(HYDRA3_WERROR)
    list(APPEND HYDRA3_CUDA_FLAGS -Xcompiler=-Werror)
endif()
if(HYDRA3_CUDA_LINEINFO)
    list(APPEND HYDRA3_CUDA_FLAGS --generate-line-info)
endif()

set(HYDRA3_BC_STATICLIB "${CMAKE_SOURCE_DIR}/native/bc/target/release/libhydra3_bc.a")
if(HYDRA3_ENABLE_BC_RUST AND EXISTS "${HYDRA3_BC_STATICLIB}")
    add_library(hydra3_bc_rust STATIC IMPORTED GLOBAL)
    set_target_properties(hydra3_bc_rust PROPERTIES
        IMPORTED_LOCATION "${HYDRA3_BC_STATICLIB}"
    )
    set(HYDRA3_HAS_BC_RUST_LIB TRUE)
else()
    set(HYDRA3_HAS_BC_RUST_LIB FALSE)
endif()

set(_hydra3_build_info_always "${CMAKE_BINARY_DIR}/generated/.build_info_always")
set_source_files_properties("${_hydra3_build_info_always}" PROPERTIES SYMBOLIC TRUE)
add_custom_command(
    OUTPUT "${_hydra3_build_info_always}"
    COMMAND ${CMAKE_COMMAND} -E true
)
add_custom_command(
    OUTPUT "${HYDRA3_BUILD_INFO_GEN}"
    DEPENDS "${_hydra3_build_info_always}"
    COMMAND ${HYDRA3_PYTHON3} "${CMAKE_SOURCE_DIR}/scripts/gen_build_info.py"
        --repo-dir "${CMAKE_SOURCE_DIR}"
        --out "${HYDRA3_BUILD_INFO_GEN}"
        --build-type "${CMAKE_BUILD_TYPE}"
        --cuda-archs "${HYDRA3_BUILD_INFO_CUDA_ARCHS}"
    COMMENT "Checking Hydra3 build provenance"
    VERBATIM
)

add_library(hydra3_build_info STATIC
    ${HYDRA3_BUILD_INFO_GEN}
)
target_compile_features(hydra3_build_info PUBLIC cxx_std_20)
target_compile_options(hydra3_build_info PRIVATE ${HYDRA3_CXX_WARNINGS})

add_library(hydra3_host STATIC
    src/seed.cpp
    src/io_safetensors.cpp
    src/io_corpus.cpp
    src/telemetry.cpp
    src/build_info.cpp
    src/checkpoint_meta.cpp
    src/cli_args.cpp
    src/ppo_cli_parse.cpp
    src/ppo_telemetry_json.cpp
    src/v71_checkpoint_meta.cpp
    src/v71_bc_parse.cpp
)
target_include_directories(hydra3_host PUBLIC include)
target_include_directories(hydra3_host SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/mahcu/include ${CUDAToolkit_INCLUDE_DIRS})
target_compile_features(hydra3_host PUBLIC cxx_std_20)
target_link_libraries(hydra3_host PUBLIC Threads::Threads hydra3_build_info)
target_compile_options(hydra3_host PRIVATE ${HYDRA3_CXX_WARNINGS})

add_library(hydra3_v8_kernels STATIC
    cuda/v8/v8_smolgen.cu
    cuda/v8/v8_smoldiff_fwd.cu
    cuda/v8/v8_smoldiff_bwd.cu
    cuda/v8/v8_block_attnres.cu
    cuda/v8/v8_swiglu_quant_moe.cu
    cuda/v8/v8_mxfp8_fwd_dx_sm120a.cu
    cuda/v8/v8_mxfp8_dw_sm120a.cu
    cuda/v8/v8_fp8_wgmma_fwd_dx_sm90a.cu
    cuda/v8/v8_fp8_wgmma_dw_sm90a.cu
    cuda/v8/v8_cd1_bregman_fwd.cu
    cuda/v8/v8_cd1_schur_bwd.cu
    cuda/v8/v8_mbgfn_sample.cu
    cuda/v8/v8_warp_slab_search.cu
    cuda/v8/v8_sh_opmmd_mi.cu
    cuda/v8/v8_simbav2_hlgauss.cu
    cuda/v8/v8_belief_heads_b1_b4.cu
    cuda/v8/v8_opt_muon_cautious.cu
    cuda/v8/v8_jackknife_snr_rl.cu
)
target_include_directories(hydra3_v8_kernels PUBLIC include PRIVATE cuda)
target_compile_features(hydra3_v8_kernels PUBLIC cxx_std_20)
target_link_libraries(hydra3_v8_kernels PUBLIC hydra3_host mahcu_cuda CUDA::cudart CUDA::cublasLt CUDA::cuda_driver)
set_target_properties(hydra3_v8_kernels PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v8_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

set(HYDRA3_CUTLASS_INCLUDE_DIR "" CACHE PATH "Optional path to CUTLASS include/ directory for sm_90a FFN EVT")
if("${HYDRA3_CUTLASS_INCLUDE_DIR}" STREQUAL "" AND ("sm_90a" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS))
    set(_hydra3_cutlass_tar "${CMAKE_SOURCE_DIR}/vendor/cutlass-v4.9.0-headers.tar.xz")
    set(_hydra3_cutlass_deps "${CMAKE_BINARY_DIR}/_deps")
    set(_hydra3_cutlass_inc "${_hydra3_cutlass_deps}/cutlass-v4.9.0/include")
    if(EXISTS "${_hydra3_cutlass_tar}")
        if(NOT EXISTS "${_hydra3_cutlass_inc}/cutlass/cutlass.h")
            file(MAKE_DIRECTORY "${_hydra3_cutlass_deps}")
            execute_process(
                COMMAND ${CMAKE_COMMAND} -E tar xf "${_hydra3_cutlass_tar}"
                WORKING_DIRECTORY "${_hydra3_cutlass_deps}"
                RESULT_VARIABLE _hydra3_cutlass_tar_rc
            )
            if(NOT _hydra3_cutlass_tar_rc EQUAL 0)
                message(FATAL_ERROR "Failed to extract ${_hydra3_cutlass_tar} (exit ${_hydra3_cutlass_tar_rc})")
            endif()
        endif()
        set(HYDRA3_CUTLASS_INCLUDE_DIR "${_hydra3_cutlass_inc}")
    endif()
endif()

add_library(hydra3_v71_cutlass_sm90a STATIC
    cuda/v71/v71_h100_ffn_evt.cu
)
target_compile_features(hydra3_v71_cutlass_sm90a PUBLIC cxx_std_20)
target_include_directories(hydra3_v71_cutlass_sm90a PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/cuda"
)
target_link_libraries(hydra3_v71_cutlass_sm90a PRIVATE CUDA::cudart CUDA::cuda_driver)
if(("sm_90a" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS) AND EXISTS "${HYDRA3_CUTLASS_INCLUDE_DIR}/cutlass/cutlass.h")
    set(HYDRA3_CUTLASS_SM90A_CUDA_FLAGS ${HYDRA3_CUDA_FLAGS})
    list(FIND HYDRA3_CUTLASS_SM90A_CUDA_FLAGS "arch=compute_120a,code=sm_120a" _hydra3_120a_idx)
    if(NOT _hydra3_120a_idx EQUAL -1)
        list(REMOVE_AT HYDRA3_CUTLASS_SM90A_CUDA_FLAGS ${_hydra3_120a_idx})
        if(_hydra3_120a_idx GREATER 0)
            math(EXPR _hydra3_120a_prev "${_hydra3_120a_idx} - 1")
            list(GET HYDRA3_CUTLASS_SM90A_CUDA_FLAGS ${_hydra3_120a_prev} _hydra3_prev_tok)
            if("${_hydra3_prev_tok}" STREQUAL "-gencode")
                list(REMOVE_AT HYDRA3_CUTLASS_SM90A_CUDA_FLAGS ${_hydra3_120a_prev})
            endif()
        endif()
    endif()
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

add_library(hydra3_v71_kernels STATIC
    cuda/v71/v71_rmsnorm_gelu.cu
    cuda/v71/v71_gelu_erff.cu
    cuda/v71/v71_attn_g1_fp32.cu
    cuda/v71/v71_attn_g1_tc_g4.cu
    cuda/v71/v71_fused_bf16_g4.cu
    cuda/v71/v71_attnres_bf16_g4.cu
    cuda/v71/v71_attnres_dq_g4.cu
    cuda/v71/v71_qk_rmsnorm_bwd_g4.cu
    cuda/v71/v71_h100_fused.cu
    cuda/v71/v71_h100_attnres.cu
    cuda/v71/v71_h100_attnres_dq.cu
    cuda/v71/v71_h100_attn_g1.cu
    cuda/v71/v71_h100_attn_g1_fused_qk.cu
    cuda/v71/v71_h100_norm_opt.cu
    cuda/v71/v71_h100_tail.cu
    cuda/v71/v71_sublayer_attnres.cu
    cuda/v71/v71_sublayer_attnres_bwd.cu
    cuda/v71/v71_scorer_softcap.cu
    cuda/v71/v71_pma_simbav2_critic.cu
    cuda/v71/v71_belief_heads.cu
    cuda/v71/v71_opt_cautious_adamw.cu
    cuda/v71/v71_opt_muon_pion.cu
    cuda/v71/v71_bc_loss.cu
    cuda/v71/v71_bc_eval_gather.cu
    cuda/v71/v71_rl_adv.cu
    cuda/v71/v71_rl_loss.cu
    cuda/v71/v71_rollout.cu
    cuda/v71/v71_league_rollout.cu
    cuda/v71/v71_vrpo_qboost.cu
    cuda/v71/v71_pikl_rerank.cu
)
target_include_directories(hydra3_v71_kernels PUBLIC include PRIVATE cuda)
target_compile_features(hydra3_v71_kernels PUBLIC cxx_std_20)
target_link_libraries(hydra3_v71_kernels PUBLIC hydra3_host mahcu_cuda hydra3_v8_kernels hydra3_v71_cutlass_sm90a CUDA::cudart CUDA::cublasLt CUDA::cuda_driver)
set_target_properties(hydra3_v71_kernels PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v71_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

add_library(hydra3_nn STATIC
    cuda/g4/g4_profile.cu
    cuda/g4/mxfp8_dw_sm120a_g4.cu
    cuda/g4/mxfp8_ffn_fwd_sm120a_g4.cu
    cuda/g4/mxfp8_ffn_sm120a_g4.cu
    cuda/g4/mxfp8_gemm_sm120a_g4.cu
    cuda/g4/v7_attnres_bwd_g4.cu
    cuda/g4/v7_attnres_defer_g4.cu
    cuda/g4/v7_attnres_fwd_g4.cu
    cuda/g4/v7_ln_g4.cu
    cuda/g4/attn_bwd_fp8_g4.cu
    cuda/g4/scorer_edit_bwd_g4.cu
    cuda/g4/trainer_attnres_defer_g4.cu
    cuda/g4/trainer_bf16_bwd_enc_g4.cu
    cuda/core/cublas_plan.cu
    cuda/core/cublas_fp32_plan.cu
    cuda/core/cublas_exec.cu
    cuda/core/fp8.cu
    cuda/v7/nvfp4_opp.cu
    cuda/legacy/mxfp8_k128.cu
    cuda/legacy/mxfp8_k128_bf16.cu
    cuda/legacy/mxfp8_add_ln.cu
    cuda/legacy/mxfp8_k384_add_ln.cu
    cuda/legacy/mxfp8_dx_bwd.cu
    cuda/legacy/mxfp8_dw.cu
    cuda/v7/mxfp8_ffn_sm120a.cu
    cuda/core/ln_fwd_bf16.cu
    cuda/v7/ln_fp8_wide.cu
    cuda/core/ln_fwd_bf16_aux.cu
    cuda/legacy/embed_ln_bf16.cu
    cuda/legacy/ln_fwd_fp32.cu
    cuda/core/ln_bwd_bf16_stage1.cu
    cuda/core/ln_bwd_bf16.cu
    cuda/v7/ln_bwd_wide.cu
    cuda/v7/ln_bwd_aux.cu
    cuda/core/ln_bwd_gather_role.cu
    cuda/core/elementwise_bwd.cu
    cuda/core/dot1_bias.cu
    cuda/core/attn_fwd_bf16.cu
    cuda/core/attn_fwd_fp8.cu
    cuda/core/attn_bwd_bf16.cu
    cuda/core/attn_bwd_fp8.cu
    cuda/legacy/attn_fp32.cu
    cuda/core/scorer_tables.cu
    cuda/core/scorer_tables_bwd.cu
    cuda/core/scorer_edit_fwd.cu
    cuda/core/scorer_edit_bwd.cu
    cuda/legacy/scorer_mlp_bf16.cu
    cuda/legacy/scorer_mlp_bwd_bf16.cu
    cuda/core/bf16_dw_splitk.cu
    cuda/core/critic_fwd_bf16.cu
    cuda/v7/v7_blocks.cu
    cuda/v7/v7_blocks_wide.cu
    cuda/v7/v7_attnres.cu
    cuda/v7/v7_attnres_wide.cu
    cuda/v7/v7_attnres_fused_wide.cu
    cuda/v7/v7_attnres_bwd_wide.cu
    cuda/runtime/rollout_ops.cu
    cuda/runtime/train_loss_opt.cu
    cuda/runtime/train_opt.cu
    cuda/runtime/v7_rl_ops.cu
    cuda/runtime/v7_rl_regime.cu
    cuda/runtime/v7_rl_diag.cu
    cuda/runtime/bc_metrics.cu
    cuda/runtime/league_rollout.cu
    cuda/runtime/model_params.cu
    cuda/runtime/model_fwd_bf16_enc.cu
    cuda/runtime/model_fwd_bf16.cu
    cuda/legacy/model_fwd_fp32.cu
    cuda/runtime/trainer_ws.cu
    cuda/runtime/trainer_bf16_fwd_enc.cu
    cuda/runtime/trainer_bf16_fwd.cu
    cuda/runtime/trainer_bf16_bwd_scorer.cu
    cuda/runtime/trainer_bf16_bwd_enc.cu
    cuda/runtime/trainer_bf16_bwd_enc_fp8.cu
    cuda/legacy/trainer_fp32_fwd.cu
    cuda/legacy/trainer_fp32_bwd.cu
    cuda/runtime/trainer_loop.cu
    cuda/runtime/io_corpus_gpu.cu
    cuda/v71/v71_model_params.cu
    cuda/v71/v71_model_fwd.cu
    cuda/v71/v71_rollout_graph.cu
    cuda/v71/v71_mxfp8_enc_sm120a.cu
    cuda/v71/v71_trainer_ws.cu
    cuda/v71/v71_trainer_fwd.cu
    cuda/v71/v71_trainer_bwd.cu
    cuda/v71/v71_trainer_loop.cu
    cuda/v71/v71_bc_graph_g4.cu
    cuda/v71/v71_bc_graph_h100.cu
    src/checkpoint.cpp
    src/v71_checkpoint_io.cpp
    src/v71_ddp_collective.cpp
    src/v71_grp_markov.cpp
    src/ppo_v71_critic.cpp
    src/evaluator.cpp
    src/evaluator_v71.cpp
)
target_include_directories(hydra3_nn PUBLIC include PRIVATE cuda)
target_compile_features(hydra3_nn PUBLIC cxx_std_20)
target_link_libraries(hydra3_nn PUBLIC hydra3_host mahcu_cuda hydra3_v8_kernels hydra3_v71_kernels CUDA::cudart CUDA::cublasLt CUDA::cuda_driver ${CMAKE_DL_LIBS})
set_target_properties(hydra3_nn PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_nn PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

add_executable(hydra3
    src/cli_common.cpp
    src/cli_init_bench.cpp
    src/cli_mjai.cpp
    src/bc_eval.cpp
    src/bc_eval_v71.cpp
    src/ppo_league.cpp
    src/ppo_league_pfsp.cpp
    src/ppo_exploiters.cpp
    src/ppo_exploiters_psro.cpp
    src/ppo_diag.cpp
    src/ppo_weight_diag.cpp
    src/cli_ppo.cpp
    src/cli_ppo_v71.cpp
    src/ppo_v71_step.cpp
    src/cli_bc.cpp
    src/cli_bc_v71.cpp
    src/v71_bc_ddp.cpp
    src/cli_main.cpp
)
target_link_libraries(hydra3 PRIVATE hydra3_v71_kernels hydra3_nn)
target_compile_options(hydra3 PRIVATE ${HYDRA3_CXX_WARNINGS})
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3 PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3 PRIVATE hydra3_bc_rust m ${CMAKE_DL_LIBS})
endif()

add_executable(hydra3_selftest tests/test_host.cpp)
target_link_libraries(hydra3_selftest PRIVATE hydra3_host mahcu_rules)
target_compile_options(hydra3_selftest PRIVATE ${HYDRA3_CXX_WARNINGS})
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3_selftest PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3_selftest PRIVATE hydra3_bc_rust m ${CMAKE_DL_LIBS})
endif()

add_executable(hydra3_gtest_host tests/gtest_host_unit.cpp)
target_link_libraries(hydra3_gtest_host PRIVATE hydra3_host mahcu_rules GTest::gtest_main)
target_compile_definitions(hydra3_gtest_host PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
target_compile_options(hydra3_gtest_host PRIVATE ${HYDRA3_CXX_WARNINGS})

add_executable(hydra3_gtest_v8_host
    tests/gtest_v8_foundation_cpu.cpp
    tests/gtest_v8_attn_cpu.cpp
    tests/gtest_v8_ffn_moe_cpu.cpp
    tests/gtest_v8_belief_cd1_cpu.cpp
    tests/gtest_v8_search_mbgfn_cpu.cpp
    tests/gtest_v8_heads_opt_cpu.cpp
)
target_include_directories(hydra3_gtest_v8_host SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(hydra3_gtest_v8_host PRIVATE hydra3_host mahcu_rules GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v8_host PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
target_compile_options(hydra3_gtest_v8_host PRIVATE ${HYDRA3_CXX_WARNINGS})

add_executable(hydra3_gtest_v71_host
    tests/gtest_v71_phase0_cpu.cpp
    tests/gtest_v71_bc_cpu.cpp
)
target_include_directories(hydra3_gtest_v71_host SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(hydra3_gtest_v71_host PRIVATE hydra3_host mahcu_rules GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_host PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
target_compile_options(hydra3_gtest_v71_host PRIVATE ${HYDRA3_CXX_WARNINGS})
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3_gtest_v71_host PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3_gtest_v71_host PRIVATE hydra3_bc_rust m ${CMAKE_DL_LIBS})
endif()

if(HYDRA3_HOST_ASAN)
    target_compile_options(hydra3_build_info PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer>"
    )
    target_compile_options(hydra3_host PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer>"
    )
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

add_executable(hydra3_gtest_v8_kernels tests/gtest_v8_kernels_link.cu)
target_link_libraries(hydra3_gtest_v8_kernels PRIVATE hydra3_v8_kernels hydra3_nn GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v8_kernels PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v8_kernels PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v8_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gtest_v8_kernels
    COMMAND hydra3_gtest_v8_kernels --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v8_kernels PROPERTIES LABELS "gpu;unit;v8" RESOURCE_GROUPS "gpu:1" COST 10)

add_executable(hydra3_gtest_v71_kernels tests/gtest_v71_kernels.cu)
target_link_libraries(hydra3_gtest_v71_kernels PRIVATE hydra3_v71_kernels hydra3_nn GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_kernels PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v71_kernels PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gtest_v71_kernels
    COMMAND hydra3_gtest_v71_kernels --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_kernels PROPERTIES LABELS "gpu;unit;v71" RESOURCE_GROUPS "gpu:1" COST 12)

add_executable(hydra3_gtest_v71_bc_loss tests/gtest_v71_bc_loss.cu)
target_link_libraries(hydra3_gtest_v71_bc_loss PRIVATE hydra3_v71_kernels hydra3_nn GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_bc_loss PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v71_bc_loss PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_bc_loss PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gtest_v71_bc_loss
    COMMAND hydra3_gtest_v71_bc_loss --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_bc_loss PROPERTIES LABELS "gpu;unit;v71" RESOURCE_GROUPS "gpu:1" COST 10)

add_executable(hydra3_gtest_v71_fp32 tests/gtest_v71_fp32.cu)
target_link_libraries(hydra3_gtest_v71_fp32 PRIVATE hydra3_nn GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_fp32 PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v71_fp32 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_fp32 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gtest_v71_fp32
    COMMAND hydra3_gtest_v71_fp32 --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_fp32 PROPERTIES LABELS "gpu;unit;v71" RESOURCE_GROUPS "gpu:1" COST 16)

add_executable(hydra3_gtest_v71_wire tests/gtest_v71_wire.cu)
target_link_libraries(hydra3_gtest_v71_wire PRIVATE hydra3_nn mahcu_cuda GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_wire PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3_gtest_v71_wire PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3_gtest_v71_wire PRIVATE hydra3_bc_rust m ${CMAKE_DL_LIBS})
endif()
set_target_properties(hydra3_gtest_v71_wire PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_wire PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gtest_v71_wire
    COMMAND hydra3_gtest_v71_wire --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_wire PROPERTIES LABELS "gpu;unit;v71;parity" RESOURCE_GROUPS "gpu:1" COST 16)

add_executable(hydra3_gtest_v71_rl
    tests/gtest_v71_rl.cu
    tests/gtest_v71_rl_remediation.cu
    src/ppo_league_pfsp.cpp
    src/ppo_v71_step.cpp
    src/cli_ppo_v71.cpp
)
target_link_libraries(hydra3_gtest_v71_rl PRIVATE hydra3_v71_kernels hydra3_nn mahcu_cuda GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_rl PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v71_rl PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_rl PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v71_rl
    COMMAND hydra3_gtest_v71_rl --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_rl PROPERTIES LABELS "gpu;unit;v71" RESOURCE_GROUPS "gpu:1" COST 18)

add_executable(hydra3_gtest_v71_phase5
    tests/gtest_v71_phase5.cu
    tests/gtest_v71_phase5_oorasu.cu
    src/ppo_league_pfsp.cpp
    src/ppo_exploiters.cpp
    src/ppo_exploiters_psro.cpp
)
target_link_libraries(hydra3_gtest_v71_phase5 PRIVATE hydra3_v71_kernels hydra3_nn mahcu_cuda GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_phase5 PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v71_phase5 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_phase5 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v71_phase5
    COMMAND hydra3_gtest_v71_phase5 --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_phase5 PROPERTIES LABELS "gpu;unit;v71" RESOURCE_GROUPS "gpu:1" COST 16)

add_executable(hydra3_gtest_v71_phase6_rtx5070
    tests/gtest_v71_phase6_rtx5070.cu
)
target_link_libraries(hydra3_gtest_v71_phase6_rtx5070 PRIVATE hydra3_v71_kernels hydra3_nn mahcu_cuda GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_phase6_rtx5070 PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v71_phase6_rtx5070 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_phase6_rtx5070 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v71_phase6_rtx5070
    COMMAND hydra3_gtest_v71_phase6_rtx5070 --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_phase6_rtx5070 PROPERTIES LABELS "gpu;unit;v71" RESOURCE_GROUPS "gpu:1" COST 16)

add_executable(hydra3_gtest_v71_g4_wave2 tests/gtest_v71_g4_wave2.cu)
target_link_libraries(hydra3_gtest_v71_g4_wave2 PRIVATE hydra3_v71_kernels hydra3_nn GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_g4_wave2 PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v71_g4_wave2 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_g4_wave2 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gtest_v71_g4_wave2
    COMMAND hydra3_gtest_v71_g4_wave2 --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_g4_wave2 PROPERTIES
    LABELS "gpu;unit;v71;g4"
    RESOURCE_GROUPS "gpu:1"
    COST 16
    ENVIRONMENT "HYDRA3_FORCE_G4_PROFILE=1"
)

add_executable(hydra3_gtest_v71_g4_wave3 tests/gtest_v71_g4_wave3.cu)
target_link_libraries(hydra3_gtest_v71_g4_wave3 PRIVATE hydra3_v71_kernels hydra3_nn GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_g4_wave3 PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v71_g4_wave3 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_g4_wave3 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gtest_v71_g4_wave3
    COMMAND hydra3_gtest_v71_g4_wave3 --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_g4_wave3 PROPERTIES
    LABELS "gpu;unit;v71;g4"
    RESOURCE_GROUPS "gpu:1"
    COST 16
    ENVIRONMENT "HYDRA3_FORCE_G4_PROFILE=1"
)

add_executable(hydra3_gtest_v71_g4_wave4 tests/gtest_v71_g4_wave4.cu)
target_link_libraries(hydra3_gtest_v71_g4_wave4 PRIVATE hydra3_v71_kernels hydra3_nn GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_g4_wave4 PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v71_g4_wave4 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_g4_wave4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gtest_v71_g4_wave4
    COMMAND hydra3_gtest_v71_g4_wave4 --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_g4_wave4 PROPERTIES
    LABELS "gpu;unit;v71;g4"
    RESOURCE_GROUPS "gpu:1"
    COST 16
    ENVIRONMENT "HYDRA3_FORCE_G4_PROFILE=1"
)

add_executable(hydra3_gtest_v71_g4_wave5 tests/gtest_v71_g4_wave5.cu)
target_link_libraries(hydra3_gtest_v71_g4_wave5 PRIVATE hydra3_v71_kernels hydra3_nn GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_g4_wave5 PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v71_g4_wave5 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_g4_wave5 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gtest_v71_g4_wave5
    COMMAND hydra3_gtest_v71_g4_wave5 --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_g4_wave5 PROPERTIES
    LABELS "gpu;unit;v71;g4"
    RESOURCE_GROUPS "gpu:1"
    COST 16
    ENVIRONMENT "HYDRA3_FORCE_G4_PROFILE=1"
)

add_executable(hydra3_gtest_v71_g4_wave6 tests/gtest_v71_g4_wave6.cu)
target_link_libraries(hydra3_gtest_v71_g4_wave6 PRIVATE hydra3_v71_kernels hydra3_nn GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_g4_wave6 PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v71_g4_wave6 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_g4_wave6 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gtest_v71_g4_wave6
    COMMAND hydra3_gtest_v71_g4_wave6 --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_g4_wave6 PROPERTIES
    LABELS "gpu;unit;v71;g4"
    RESOURCE_GROUPS "gpu:1"
    COST 16
    ENVIRONMENT "HYDRA3_FORCE_G4_PROFILE=1"
)

add_executable(hydra3_gtest_v71_h100 tests/gtest_v71_h100.cu)
target_link_libraries(hydra3_gtest_v71_h100 PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,hydra3_v71_cutlass_sm90a> hydra3_v71_kernels hydra3_nn GTest::gtest_main)
set_target_properties(hydra3_gtest_v71_h100 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_h100 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gtest_v71_h100
    COMMAND hydra3_gtest_v71_h100 --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_h100 PROPERTIES
    LABELS "gpu;unit;v71;h100"
    RESOURCE_GROUPS "gpu:1"
    COST 12
)

add_executable(hydra3_gtest_v71_ddp tests/gtest_v71_ddp.cu)
target_link_libraries(hydra3_gtest_v71_ddp PRIVATE hydra3_v71_kernels hydra3_nn GTest::gtest_main)
target_compile_definitions(hydra3_gtest_v71_ddp PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v71_ddp PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_ddp PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gtest_v71_ddp
    COMMAND hydra3_gtest_v71_ddp --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v71_ddp PROPERTIES
    LABELS "gpu;unit;v71;g4"
    RESOURCE_GROUPS "gpu:1"
    COST 12
    ENVIRONMENT "HYDRA3_FORCE_G4_PROFILE=1"
)

add_executable(hydra3_gradcheck_v71 tests/test_gradcheck_v71.cu)
target_link_libraries(hydra3_gradcheck_v71 PRIVATE hydra3_nn)
set_target_properties(hydra3_gradcheck_v71 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gradcheck_v71 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gradcheck_v71
    COMMAND hydra3_gradcheck_v71
)
set_tests_properties(hydra3_gradcheck_v71 PROPERTIES LABELS "gpu;gradcheck;v71" RESOURCE_GROUPS "gpu:1" COST 18)

foreach(_gtest_spec
    "hydra3_gtest_mxfp8;tests/gtest_mxfp8_gemm.cu;mxfp8.;20"
    "hydra3_gtest_attn;tests/gtest_attn.cu;attn.;18"
    "hydra3_gtest_ln;tests/gtest_layernorm_ew.cu;ln.;10"
    "hydra3_gtest_scorer_opt;tests/gtest_scorer_loss_opt.cu;scorer_opt.;10"
    "hydra3_gtest_scorer_mlp;tests/gtest_scorer_mlp.cu;scorer_mlp.;10"
    "hydra3_gtest_v7;tests/gtest_v7.cu;v7.;10"
    "hydra3_gtest_v7_rl;tests/gtest_v7_rl.cu;v7_rl.;22"
    "hydra3_gtest_v7_rl_run5;tests/gtest_v7_rl_run5.cu;v7_rl_run5.;10"
    "hydra3_gtest_g4;tests/gtest_g4_kernels.cu;g4.;10"
    "hydra3_gtest_g4_wave3;tests/gtest_g4_wave3.cu;g4_w3.;20"
    "hydra3_gtest_g4_wave4;tests/gtest_g4_wave4.cu;g4_w4.;20"
    "hydra3_gtest_g4_wave5;tests/gtest_g4_wave5.cu;g4_w5.;20"
    "hydra3_gtest_g4_wave6;tests/gtest_g4_wave6.cu;g4_w6.;20"
)
    list(GET _gtest_spec 0 _gt_target)
    list(GET _gtest_spec 1 _gt_src)
    list(GET _gtest_spec 2 _gt_prefix)
    list(GET _gtest_spec 3 _gt_cost)
    add_executable(${_gt_target} ${_gt_src})
    target_link_libraries(${_gt_target} PRIVATE hydra3_nn GTest::gtest_main)
    target_compile_definitions(${_gt_target} PRIVATE
        HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
    )
    set_target_properties(${_gt_target} PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
    target_compile_options(${_gt_target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
    add_test(NAME ${_gt_target}
        COMMAND ${_gt_target} --gtest_brief=1
    )
    set_tests_properties(${_gt_target} PROPERTIES LABELS "gpu;unit" RESOURCE_GROUPS "gpu:1" COST ${_gt_cost})
endforeach()
target_sources(hydra3_gtest_v7_rl PRIVATE tests/gtest_bc_upgrade.cu)

add_executable(hydra3_test_phase1 tests/test_phase1_mahcu.cu)
target_link_libraries(hydra3_test_phase1 PRIVATE hydra3_host mahcu_cuda CUDA::cudart)
set_target_properties(hydra3_test_phase1 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_test_phase1 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)

add_executable(hydra3_parity_test
    tests/test_parity_fwd.cu
    tests/test_parity_train.cu
    tests/test_parity_v7.cu
)
target_link_libraries(hydra3_parity_test PRIVATE hydra3_nn)
set_target_properties(hydra3_parity_test PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_parity_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)

add_executable(hydra3_gradcheck
    tests/test_gradcheck_ln.cu
    tests/test_gradcheck_attn_scorer.cu
    tests/test_gradcheck_v7.cu
)
target_link_libraries(hydra3_gradcheck PRIVATE hydra3_nn)
set_target_properties(hydra3_gradcheck PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gradcheck PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)

# Generate CTest GPU resource spec (concurrent lightweight GPU slots on 1 device).
find_program(HYDRA3_PYTHON3 python3 REQUIRED)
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
)
set_tests_properties(mahcu_zero_spill PROPERTIES LABELS "cpu;spill")

add_test(NAME mahcu_v71_zero_spill
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py ${_mahcu_spill_flags} $<TARGET_FILE:hydra3_gtest_v71_wire>
        packet_v71_shanten_kernel
        packet_v71_core_kernel
        extract_v71_priv_and_belief_kernel
)
set_tests_properties(mahcu_v71_zero_spill PROPERTIES LABELS "cpu;spill;v71")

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
        v71_league_pfsp_scatter_kernel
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
)
set_tests_properties(hydra3_v71_phase5_zero_spill PROPERTIES LABELS "cpu;spill;v71")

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
        sm_120a:v8_mxfp8_gemm_1x32_sm120a_kernel
        sm_120a:v8_mxfp8_gemm_dx_sm120a_kernel
        sm_120a:v8_mxfp8_gemm_smallm_sm120a_kernel
        sm_120a:v8_mxfp8_m_grouped_gemm_1x32_sm120a_kernel
        sm_120a:v8_mxfp8_gemm_dw_splitk_sm120a_kernel
        sm_120a:v8_mxfp8_k_grouped_gemm_dw_sm120a_kernel
        sm_90a:v8_fp8_gemm_1d2d_sm90a_kernel
        sm_90a:v8_fp8_m_grouped_gemm_1d2d_sm90a_kernel
        sm_90a:v8_fp8_gemm_1d1d_dw_sm90a_kernel
        sm_90a:v8_fp8_k_grouped_gemm_1d1d_dw_sm90a_kernel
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
        v71_attnres_dq_bf16_g4
        v71_qk_rmsnorm_bwd_bf16_g4
        v71_gelu_erff_fwd_bf16_g4
        v71_gelu_erff_bwd_bf16_g4
        v71_attn_g1_bwd_bf16_tc_g4_kernel
)
set_tests_properties(hydra3_v71_g4_wave6_zero_spill PROPERTIES LABELS "cpu;spill;v71;g4")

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
        sm_90a:V71H100Ff0GeluEvt
        sm_90a:V71H100Ff2DgeluEvt
        sm_90a:v71_ff2_dbias_finalize_h100_kernel
)
set_tests_properties(hydra3_v71_h100_zero_spill PROPERTIES LABELS "cpu;spill;v71;h100")

# Nextest-style parallel test runner target (full CPU parallelism + bounded GPU slots).
include(ProcessorCount)
ProcessorCount(HYDRA3_NPROC)
if(NOT HYDRA3_NPROC OR HYDRA3_NPROC EQUAL 0)
    set(HYDRA3_NPROC 8)
endif()
add_custom_target(test-fast
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/run_test_fast.py
        "${CMAKE_BINARY_DIR}"
        "${HYDRA3_CTEST_RESOURCES}"
        -j ${HYDRA3_NPROC}
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
    COMMENT "Running all tests in parallel (${HYDRA3_NPROC} CPU workers, ${HYDRA3_CTEST_GPU_SLOTS} GPU slots, CUDA MPS)"
    USES_TERMINAL
    VERBATIM
)

add_custom_target(test-sanitizer
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/run_gpu_sanitizers.py
        "${CMAKE_BINARY_DIR}"
        "${CMAKE_SOURCE_DIR}/mahcu/assets"
    DEPENDS
        mahcu_cuda_parity
        hydra3_gtest_v7
        hydra3_gtest_v7_rl
        hydra3_gtest_v7_rl_run5
        hydra3_gtest_scorer_opt
        hydra3_gtest_scorer_mlp
        hydra3_gtest_ln
        hydra3_gtest_attn
        hydra3_gtest_mxfp8
        hydra3_gtest_v8_kernels
        hydra3_gtest_v71_kernels
        hydra3_gtest_v71_bc_loss
        hydra3_gtest_v71_fp32
        hydra3_gtest_v71_wire
        hydra3_gtest_v71_rl
        hydra3_gtest_v71_phase5
        hydra3_gtest_v71_phase6_rtx5070
        hydra3_gtest_v71_g4_wave2
        hydra3_gtest_v71_g4_wave3
        hydra3_gtest_v71_g4_wave4
        hydra3_gtest_v71_g4_wave5
        hydra3_gtest_v71_g4_wave6
        hydra3_gtest_v71_h100
        hydra3_gtest_g4
        hydra3_gtest_g4_wave3
        hydra3_gtest_g4_wave4
        hydra3_gtest_g4_wave5
        hydra3_gtest_g4_wave6
    COMMENT "Running GPU compute-sanitizer memcheck and racecheck on MahCu and NN suites"
    USES_TERMINAL
    VERBATIM
)

add_custom_target(check-all
    COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/run_check_all.py
        "${CMAKE_BINARY_DIR}"
        "${CMAKE_SOURCE_DIR}/mahcu/assets"
    DEPENDS
        mahcu_selftest
        mahcu_cuda_parity
        hydra3_selftest
        hydra3_gtest_host
        hydra3_gtest_v8_host
        hydra3_gtest_v71_host
        hydra3_gtest_v7
        hydra3_gtest_v7_rl
        hydra3_gtest_v7_rl_run5
        hydra3_gtest_scorer_opt
        hydra3_gtest_scorer_mlp
        hydra3_gtest_ln
        hydra3_gtest_attn
        hydra3_gtest_mxfp8
        hydra3_gtest_v8_kernels
        hydra3_gtest_v71_kernels
        hydra3_gtest_v71_bc_loss
        hydra3_gtest_v71_fp32
        hydra3_gtest_v71_wire
        hydra3_gtest_v71_rl
        hydra3_gtest_v71_phase5
        hydra3_gtest_v71_phase6_rtx5070
        hydra3_gtest_v71_g4_wave2
        hydra3_gtest_v71_g4_wave3
        hydra3_gtest_v71_g4_wave4
        hydra3_gtest_v71_g4_wave5
        hydra3_gtest_v71_g4_wave6
        hydra3_gtest_v71_h100
        hydra3_gtest_g4
        hydra3_gtest_g4_wave3
        hydra3_gtest_g4_wave4
        hydra3_gtest_g4_wave5
        hydra3_gtest_g4_wave6
        hydra3_test_phase1
        hydra3_parity_test
        hydra3_gradcheck
        hydra3_gradcheck_v71
    COMMENT "Running full parallel verification (static analysis || test-fast, then GPU sanitizers)"
    USES_TERMINAL
    VERBATIM
)

find_program(HYDRA3_CPPCHECK cppcheck)
if(HYDRA3_CPPCHECK)
    set(HYDRA3_CPPCHECK_CACHE "${CMAKE_BINARY_DIR}/cppcheck_cache/hydra3")
    file(MAKE_DIRECTORY "${HYDRA3_CPPCHECK_CACHE}")
    add_custom_target(hydra3_cppcheck
        COMMAND ${HYDRA3_CPPCHECK}
            -j ${HYDRA3_NPROC}
            --cppcheck-build-dir=${HYDRA3_CPPCHECK_CACHE}
            --enable=warning,performance,portability
            --check-level=normal
            --std=c++23
            --error-exitcode=1
            --inline-suppr
            --quiet
            -I ${CMAKE_CURRENT_SOURCE_DIR}/include
            -I ${CMAKE_SOURCE_DIR}/mahcu/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        COMMENT "cppcheck on hydra3_cpp/src (${HYDRA3_NPROC} jobs, cached)"
        VERBATIM
    )
endif()

find_program(HYDRA3_CLANG_TIDY clang-tidy)
if(HYDRA3_CLANG_TIDY)
    add_custom_target(hydra3_clang_tidy
        COMMAND ${HYDRA3_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/run_clang_tidy_cached.py
            --clang-tidy ${HYDRA3_CLANG_TIDY}
            --config-file ${CMAKE_SOURCE_DIR}/.clang-tidy
            --build-dir ${CMAKE_BINARY_DIR}
            --cache-dir ${CMAKE_BINARY_DIR}/clang_tidy_cache
            -j ${HYDRA3_NPROC}
            "/hydra3_cpp/src/[A-Za-z0-9_]+\\.cpp$"
        COMMENT "clang-tidy on hydra3_cpp/src (${HYDRA3_NPROC} jobs, cached)"
        VERBATIM
    )
endif()
