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

set(HYDRA3_CUDA_ARCHS "120" CACHE STRING "CUDA architectures (e.g. 120 for RTX 50-series, 80 for A100)")
set(HYDRA3_CUDA_FLAGS
    --expt-relaxed-constexpr
    --threads=0
    $<$<NOT:$<CONFIG:Debug>>:-Xptxas=-O3>
    $<$<NOT:$<CONFIG:Debug>>:--split-compile=0>
    -Xcompiler=-Wall,-Wextra,-Wconversion,-Wsign-conversion,-Wshadow
)
if(HYDRA3_CUDA_ARCHS MATCHES "120")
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

add_library(hydra3_host STATIC
    src/seed.cpp
    src/io_safetensors.cpp
    src/io_corpus.cpp
    src/telemetry.cpp
)
target_include_directories(hydra3_host PUBLIC include)
target_compile_features(hydra3_host PUBLIC cxx_std_23)
target_link_libraries(hydra3_host PUBLIC Threads::Threads)
target_compile_options(hydra3_host PRIVATE ${HYDRA3_CXX_WARNINGS})

add_library(hydra3_nn STATIC
    cuda/cublas_plan.cu
    cuda/cublas_exec.cu
    cuda/fp8.cu
    cuda/mxfp8_k128.cu
    cuda/mxfp8_k128_bf16.cu
    cuda/mxfp8_add_ln.cu
    cuda/mxfp8_k384_add_ln.cu
    cuda/mxfp8_dx_bwd.cu
    cuda/mxfp8_dw.cu
    cuda/ln_fwd_bf16.cu
    cuda/ln_fp8_wide.cu
    cuda/ln_fwd_bf16_aux.cu
    cuda/embed_ln_bf16.cu
    cuda/ln_fwd_fp32.cu
    cuda/ln_bwd_bf16_stage1.cu
    cuda/ln_bwd_bf16.cu
    cuda/ln_bwd_wide.cu
    cuda/ln_bwd_aux.cu
    cuda/ln_bwd_gather_role.cu
    cuda/elementwise_bwd.cu
    cuda/dot1_bias.cu
    cuda/attn_fwd_bf16.cu
    cuda/attn_fwd_fp8.cu
    cuda/attn_bwd_bf16.cu
    cuda/attn_bwd_fp8.cu
    cuda/attn_fp32.cu
    cuda/scorer_tables.cu
    cuda/scorer_tables_bwd.cu
    cuda/scorer_edit_fwd.cu
    cuda/scorer_edit_bwd.cu
    cuda/scorer_mlp_bf16.cu
    cuda/scorer_mlp_bwd_bf16.cu
    cuda/bf16_dw_splitk.cu
    cuda/critic_fwd_bf16.cu
    cuda/v7_blocks.cu
    cuda/v7_blocks_wide.cu
    cuda/v7_attnres.cu
    cuda/v7_attnres_wide.cu
    cuda/v7_attnres_bwd_wide.cu
    cuda/rollout_ops.cu
    cuda/train_loss_opt.cu
    cuda/v7_rl_ops.cu
    cuda/league_rollout.cu
    cuda/model_params.cu
    cuda/model_fwd_bf16_enc.cu
    cuda/model_fwd_bf16.cu
    cuda/model_fwd_fp32.cu
    cuda/trainer_ws.cu
    cuda/trainer_bf16_fwd_enc.cu
    cuda/trainer_bf16_fwd.cu
    cuda/trainer_bf16_bwd_scorer.cu
    cuda/trainer_bf16_bwd_enc.cu
    cuda/trainer_bf16_bwd_enc_fp8.cu
    cuda/trainer_fp32_fwd.cu
    cuda/trainer_fp32_bwd.cu
    cuda/trainer_loop.cu
    cuda/io_corpus_gpu.cu
    src/checkpoint.cpp
    src/evaluator.cpp
)
target_include_directories(hydra3_nn PUBLIC include)
target_compile_features(hydra3_nn PUBLIC cxx_std_23)
target_link_libraries(hydra3_nn PUBLIC hydra3_host mahcu_cuda CUDA::cudart CUDA::cublasLt CUDA::cuda_driver)
set_target_properties(hydra3_nn PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_CUDA_ARCHS}")
target_compile_options(hydra3_nn PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

add_executable(hydra3
    src/cli_common.cpp
    src/bc_eval.cpp
    src/ppo_league.cpp
    src/cli_ppo.cpp
    src/cli_bc.cpp
    src/cli_main.cpp
)
target_link_libraries(hydra3 PRIVATE hydra3_nn)
target_compile_options(hydra3 PRIVATE ${HYDRA3_CXX_WARNINGS})
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3 PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3 PRIVATE hydra3_bc_rust m)
endif()

add_executable(hydra3_selftest tests/test_host.cpp)
target_link_libraries(hydra3_selftest PRIVATE hydra3_host mahcu_rules)
target_compile_options(hydra3_selftest PRIVATE ${HYDRA3_CXX_WARNINGS})
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3_selftest PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3_selftest PRIVATE hydra3_bc_rust m)
endif()

add_executable(hydra3_gtest_host tests/gtest_host_unit.cpp)
target_link_libraries(hydra3_gtest_host PRIVATE hydra3_host mahcu_rules GTest::gtest_main)
target_compile_definitions(hydra3_gtest_host PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
target_compile_options(hydra3_gtest_host PRIVATE ${HYDRA3_CXX_WARNINGS})

foreach(_gtest_spec
    "hydra3_gtest_mxfp8;tests/gtest_mxfp8_gemm.cu;mxfp8."
    "hydra3_gtest_attn;tests/gtest_attn.cu;attn."
    "hydra3_gtest_ln;tests/gtest_layernorm_ew.cu;ln."
    "hydra3_gtest_scorer_opt;tests/gtest_scorer_loss_opt.cu;scorer_opt."
    "hydra3_gtest_scorer_mlp;tests/gtest_scorer_mlp.cu;scorer_mlp."
    "hydra3_gtest_v7;tests/gtest_v7.cu;v7."
    "hydra3_gtest_v7_rl;tests/gtest_v7_rl.cu;v7_rl."
)
    list(GET _gtest_spec 0 _gt_target)
    list(GET _gtest_spec 1 _gt_src)
    list(GET _gtest_spec 2 _gt_prefix)
    add_executable(${_gt_target} ${_gt_src})
    target_link_libraries(${_gt_target} PRIVATE hydra3_nn GTest::gtest_main)
    target_compile_definitions(${_gt_target} PRIVATE
        HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
    )
    set_target_properties(${_gt_target} PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_CUDA_ARCHS}")
    target_compile_options(${_gt_target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
    add_test(NAME ${_gt_target}
        COMMAND ${_gt_target} --gtest_brief=1
    )
    set_tests_properties(${_gt_target} PROPERTIES LABELS "gpu;unit" RESOURCE_GROUPS "gpu:1" COST 10)
endforeach()

add_executable(hydra3_test_phase1 tests/test_phase1_mahcu.cu)
target_link_libraries(hydra3_test_phase1 PRIVATE hydra3_host mahcu_cuda CUDA::cudart)
set_target_properties(hydra3_test_phase1 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_CUDA_ARCHS}")
target_compile_options(hydra3_test_phase1 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)

add_executable(hydra3_parity_test
    tests/test_parity_fwd.cu
    tests/test_parity_train.cu
    tests/test_parity_v7.cu
)
target_link_libraries(hydra3_parity_test PRIVATE hydra3_nn)
set_target_properties(hydra3_parity_test PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_CUDA_ARCHS}")
target_compile_options(hydra3_parity_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)

add_executable(hydra3_gradcheck
    tests/test_gradcheck_ln.cu
    tests/test_gradcheck_attn_scorer.cu
    tests/test_gradcheck_v7.cu
)
target_link_libraries(hydra3_gradcheck PRIVATE hydra3_nn)
set_target_properties(hydra3_gradcheck PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_CUDA_ARCHS}")
target_compile_options(hydra3_gradcheck PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)

# Generate CTest GPU resource spec (8 concurrent lightweight GPU slots on 1 device).
set(HYDRA3_CTEST_RESOURCES "${CMAKE_BINARY_DIR}/ctest_resources.json")
file(WRITE "${HYDRA3_CTEST_RESOURCES}"
"{\n  \"version\": { \"major\": 1, \"minor\": 0 },\n  \"local\": [\n    { \"gpu\": [ { \"id\": \"0\", \"slots\": 8 } ] }\n  ]\n}\n"
)

gtest_discover_tests(hydra3_gtest_host
    TEST_PREFIX "host."
    PROPERTIES LABELS "cpu;unit"
)

add_test(NAME hydra3_selftest
    COMMAND hydra3_selftest ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_fixture.safetensors
)
set_tests_properties(hydra3_selftest PROPERTIES LABELS "cpu;smoke")

add_test(NAME hydra3_code_hygiene
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_code_hygiene.sh ${CMAKE_SOURCE_DIR}
)
set_tests_properties(hydra3_code_hygiene PROPERTIES LABELS "cpu;lint")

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
set_tests_properties(hydra3_parity_v7 PROPERTIES LABELS "gpu;parity" RESOURCE_GROUPS "gpu:2" COST 15)

add_test(NAME hydra3_eval_sanity
    COMMAND hydra3_parity_test --mode eval --tables ${CMAKE_SOURCE_DIR}/mahcu/assets ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_fixture.safetensors
)
set_tests_properties(hydra3_eval_sanity PROPERTIES LABELS "gpu;parity" RESOURCE_GROUPS "gpu:2" COST 25)

add_test(NAME mahcu_cuda_parity
    COMMAND $<TARGET_FILE:mahcu_cuda_parity> ${CMAKE_SOURCE_DIR}/mahcu/assets
)
set_tests_properties(mahcu_cuda_parity PROPERTIES LABELS "gpu;mahcu" RESOURCE_GROUPS "gpu:2" COST 25)

add_test(NAME mahcu_zero_spill
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_zero_spill.sh $<TARGET_FILE:hydra3_test_phase1>
)
set_tests_properties(mahcu_zero_spill PROPERTIES LABELS "cpu;spill")

add_test(NAME hydra3_nn_zero_spill
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_zero_spill.sh $<TARGET_FILE:hydra3_parity_test>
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
        g1_gate_proj_dw_bf16_vec_kernel
        block_attnres_fwd_kernel
        block_attnres_fwd_ln_bf16_w_kernel
        block_attnres_bwd_kernel
        block_attnres_bwd_bf16_w_kernel
        accum_block_delta_kernel
        accum_block_delta_bf16_vec8_kernel
        bf16_add_inplace_vec8_kernel
        bf16_to_fp8_e5m2_bgrad_kernel
        critic_head_c_fwd_kernel
        critic_head_c_bwd_dx_kernel
        extract_tiles_fp8_and_seats_bf16_vec4_kernel
        quantize_fp8_weights_kernel
        reduce_amax_bf16_vec8_kernel
        bf16_to_fp8_vec8_kernel
        gelu_bf16_to_fp8_vec8_kernel
        gelu_bf16_to_fp8_delayed_vec8_kernel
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
        ragged_sample_or_argmax_f32_kernel
        ppo_or_bc_loss_bwd_kernel
        adamw_vec4_kernel
)
set_tests_properties(hydra3_nn_zero_spill PROPERTIES LABELS "cpu;spill")

add_test(NAME hydra3_v7_rl_zero_spill
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_zero_spill.sh $<TARGET_FILE:hydra3_gtest_v7_rl>
        compute_gae_and_stats_kernel
        compute_easyppo_crn_weights_kernel
        normalize_easyppo_crn_weights_kernel
        build_abs_adv_hist_kernel
        finalize_adv_and_weights_kernel
        bc_eval_metrics_kernel
        compute_anchor_logp_kernel
        league_sample_and_append_kernel
        league_append_cand_to_archive_kernel
        league_sample_scatter_kernel
)
set_tests_properties(hydra3_v7_rl_zero_spill PROPERTIES LABELS "cpu;spill")

# Nextest-style parallel test runner target (full CPU parallelism + bounded GPU slots).
include(ProcessorCount)
ProcessorCount(HYDRA3_NPROC)
if(NOT HYDRA3_NPROC OR HYDRA3_NPROC EQUAL 0)
    set(HYDRA3_NPROC 8)
endif()
add_custom_target(test-fast
    COMMAND ${CMAKE_CTEST_COMMAND}
        --output-on-failure
        --progress
        -j ${HYDRA3_NPROC}
        --resource-spec-file "${HYDRA3_CTEST_RESOURCES}"
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
    COMMENT "Running all tests in parallel (${HYDRA3_NPROC} CPU workers, 8 GPU slots)"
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
find_program(HYDRA3_RUN_CLANG_TIDY run-clang-tidy)
if(HYDRA3_CLANG_TIDY AND HYDRA3_RUN_CLANG_TIDY)
    add_custom_target(hydra3_clang_tidy
        COMMAND ${HYDRA3_RUN_CLANG_TIDY}
            -clang-tidy-binary ${HYDRA3_CLANG_TIDY}
            -config-file=${CMAKE_SOURCE_DIR}/.clang-tidy
            -p ${CMAKE_BINARY_DIR}
            -j ${HYDRA3_NPROC}
            -quiet
            "/hydra3_cpp/src/(seed|io_safetensors|io_corpus|telemetry|checkpoint|evaluator|cli_common|cli_ppo|cli_bc|bc_eval|ppo_league|cli_main)\\.cpp$"
        COMMENT "clang-tidy on hydra3_cpp/src (${HYDRA3_NPROC} jobs)"
        VERBATIM
    )
elseif(HYDRA3_CLANG_TIDY)
    add_custom_target(hydra3_clang_tidy
        COMMAND ${HYDRA3_CLANG_TIDY}
            --config-file=${CMAKE_SOURCE_DIR}/.clang-tidy
            -p ${CMAKE_BINARY_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/seed.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/io_safetensors.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/io_corpus.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/telemetry.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/checkpoint.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/evaluator.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/cli_common.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/bc_eval.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/ppo_league.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/cli_ppo.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/cli_bc.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/cli_main.cpp
        COMMENT "clang-tidy on hydra3_cpp/src"
        VERBATIM
    )
endif()
