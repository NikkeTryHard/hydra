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
        hydra3_gtest_v71_ddp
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
        hydra3_gtest_v71_ddp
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
            -I ${CMAKE_CURRENT_SOURCE_DIR}/src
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
            "/hydra3_cpp/src/.+\\.cpp$"
        COMMENT "clang-tidy on hydra3_cpp/src (${HYDRA3_NPROC} jobs, cached)"
        VERBATIM
    )
endif()
