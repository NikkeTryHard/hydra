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
)
target_link_libraries(hydra3_gtest_v71_rl PRIVATE
    hydra3_v71_rl_host
    hydra3_v71_rl_kernels
    hydra3_v71_kernels
    hydra3_nn
    mahcu_cuda
    GTest::gtest_main
)
target_compile_definitions(hydra3_gtest_v71_rl PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v71_rl PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v71_rl PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
gtest_discover_tests(hydra3_gtest_v71_rl
    TEST_PREFIX "v71_rl."
    EXTRA_ARGS --gtest_brief=1
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "gpu;unit;v71" RESOURCE_GROUPS "gpu:1" COST 24
)

add_executable(hydra3_gtest_v71_phase5
    tests/gtest_v71_phase5.cu
    tests/gtest_v71_phase5_oorasu.cu
)
target_link_libraries(hydra3_gtest_v71_phase5 PRIVATE
    hydra3_v71_rl_host
    hydra3_v71_rl_kernels
    hydra3_v71_kernels
    hydra3_nn
    mahcu_cuda
    GTest::gtest_main
)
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
    tests/gtest_v71_phase6_rollout.cu
    tests/gtest_v71_phase6_mxfp8.cu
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

add_library(hydra3_v72_gtest_main STATIC
    tests/v72_gtest_main.cpp
)
target_link_libraries(hydra3_v72_gtest_main PUBLIC hydra3_v72_kernels GTest::gtest)
target_compile_features(hydra3_v72_gtest_main PUBLIC cxx_std_20)
target_compile_options(hydra3_v72_gtest_main PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
)

add_executable(hydra3_gtest_v72_phase0
    tests/gtest_v72_phase0.cu
)
target_link_libraries(hydra3_gtest_v72_phase0 PRIVATE hydra3_v72_kernels mahcu_cuda hydra3_v72_gtest_main)
target_compile_definitions(hydra3_gtest_v72_phase0 PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v72_phase0 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v72_phase0 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v72_phase0
    COMMAND hydra3_gtest_v72_phase0 --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v72_phase0 PROPERTIES LABELS "gpu;unit;v72" RESOURCE_GROUPS "gpu:1" COST 12)

add_executable(hydra3_gtest_v72_wire_gpu
    tests/gtest_v72_wire_gpu.cu
)
target_link_libraries(hydra3_gtest_v72_wire_gpu PRIVATE hydra3_v72_kernels mahcu_cuda hydra3_v72_gtest_main)
target_compile_definitions(hydra3_gtest_v72_wire_gpu PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v72_wire_gpu PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v72_wire_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v72_wire_gpu
    COMMAND hydra3_gtest_v72_wire_gpu --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v72_wire_gpu PROPERTIES LABELS "gpu;unit;v72" RESOURCE_GROUPS "gpu:1" COST 12)

add_executable(hydra3_gtest_v72_blocks
    tests/gtest_v72_blocks.cu
)
target_link_libraries(hydra3_gtest_v72_blocks PRIVATE hydra3_v72_kernels hydra3_v72_gtest_main)
set_target_properties(hydra3_gtest_v72_blocks PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v72_blocks PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v72_blocks
    COMMAND hydra3_gtest_v72_blocks --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v72_blocks PROPERTIES LABELS "gpu;unit;v72" RESOURCE_GROUPS "gpu:1" COST 12)

add_executable(hydra3_gtest_v72_heads
    tests/gtest_v72_heads.cu
)
target_link_libraries(hydra3_gtest_v72_heads PRIVATE hydra3_v72_kernels hydra3_v72_gtest_main)
set_target_properties(hydra3_gtest_v72_heads PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v72_heads PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v72_heads
    COMMAND hydra3_gtest_v72_heads --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v72_heads PROPERTIES LABELS "gpu;unit;v72" RESOURCE_GROUPS "gpu:1" COST 12)

add_executable(hydra3_gtest_v72_model
    tests/gtest_v72_model.cu
)
target_link_libraries(hydra3_gtest_v72_model PRIVATE hydra3_v72_kernels hydra3_v72_gtest_main)
set_target_properties(hydra3_gtest_v72_model PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v72_model PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v72_model
    COMMAND hydra3_gtest_v72_model --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v72_model PROPERTIES LABELS "gpu;unit;v72" RESOURCE_GROUPS "gpu:1" COST 18)

add_executable(hydra3_gtest_v72_distill
    tests/gtest_v72_distill.cu
)
target_link_libraries(hydra3_gtest_v72_distill PRIVATE hydra3_v72_distill hydra3_v72_gtest_main)
target_compile_definitions(hydra3_gtest_v72_distill PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v72_distill PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v72_distill PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v72_distill
    COMMAND hydra3_gtest_v72_distill --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v72_distill PROPERTIES LABELS "gpu;unit;v72" RESOURCE_GROUPS "gpu:2" COST 20)

add_executable(hydra3_gtest_v72_rl
    tests/gtest_v72_rl.cu
)
target_link_libraries(hydra3_gtest_v72_rl PRIVATE hydra3_v72_kernels mahcu_cuda hydra3_v72_gtest_main)
target_compile_definitions(hydra3_gtest_v72_rl PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v72_rl PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v72_rl PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v72_rl
    COMMAND hydra3_gtest_v72_rl --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v72_rl PROPERTIES LABELS "gpu;unit;v72" RESOURCE_GROUPS "gpu:2" COST 20)

add_executable(hydra3_gtest_v72_eval
    tests/gtest_v72_eval.cu
    src/cli_mjai_v72.cpp
)
target_link_libraries(hydra3_gtest_v72_eval PRIVATE hydra3_v72_distill hydra3_v71_rl_host hydra3_v72_gtest_main)
target_compile_definitions(hydra3_gtest_v72_eval PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3_gtest_v72_eval PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3_gtest_v72_eval PRIVATE hydra3_bc_rust m ${CMAKE_DL_LIBS})
endif()
set_target_properties(hydra3_gtest_v72_eval PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v72_eval PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v72_eval
    COMMAND hydra3_gtest_v72_eval --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v72_eval PROPERTIES LABELS "gpu;unit;v72" RESOURCE_GROUPS "gpu:2" COST 20)

add_executable(hydra3_gtest_v72_ddp
    tests/gtest_v72_ddp.cu
)
target_link_libraries(hydra3_gtest_v72_ddp PRIVATE hydra3_v72_distill hydra3_v72_gtest_main)
target_compile_definitions(hydra3_gtest_v72_ddp PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v72_ddp PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v72_ddp PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v72_ddp
    COMMAND hydra3_gtest_v72_ddp --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v72_ddp PROPERTIES LABELS "gpu;unit;v72" RESOURCE_GROUPS "gpu:4" COST 24)

add_executable(hydra3_gtest_v72_bnet
    tests/gtest_v72_bnet.cu
)
target_link_libraries(hydra3_gtest_v72_bnet PRIVATE hydra3_v72_kernels hydra3_v72_gtest_main)
set_target_properties(hydra3_gtest_v72_bnet PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v72_bnet PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v72_bnet
    COMMAND hydra3_gtest_v72_bnet --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v72_bnet PROPERTIES LABELS "gpu;unit;v72" RESOURCE_GROUPS "gpu:1" COST 20)

add_executable(hydra3_gtest_v72_search
    tests/gtest_v72_search.cu
)
target_link_libraries(hydra3_gtest_v72_search PRIVATE hydra3_v72_kernels mahcu_cuda hydra3_v72_gtest_main)
target_compile_definitions(hydra3_gtest_v72_search PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v72_search PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v72_search PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v72_search
    COMMAND hydra3_gtest_v72_search --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v72_search PROPERTIES LABELS "gpu;unit;v72" RESOURCE_GROUPS "gpu:4" COST 24)

add_executable(hydra3_gtest_v72_search_r34
    tests/gtest_v72_search_r34.cu
)
target_link_libraries(hydra3_gtest_v72_search_r34 PRIVATE hydra3_v72_distill hydra3_v72_gtest_main)
target_compile_definitions(hydra3_gtest_v72_search_r34 PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v72_search_r34 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v72_search_r34 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v72_search_r34
    COMMAND hydra3_gtest_v72_search_r34 --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v72_search_r34 PROPERTIES LABELS "gpu;unit;v72" RESOURCE_GROUPS "gpu:4" COST 28)

add_executable(hydra3_gtest_v72_slice9
    tests/gtest_v72_slice9.cu
)
target_link_libraries(hydra3_gtest_v72_slice9 PRIVATE hydra3_v72_distill hydra3_v72_gtest_main)
target_compile_definitions(hydra3_gtest_v72_slice9 PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_v72_slice9 PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_v72_slice9 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
add_test(NAME hydra3_gtest_v72_slice9
    COMMAND hydra3_gtest_v72_slice9 --gtest_brief=1
)
set_tests_properties(hydra3_gtest_v72_slice9 PROPERTIES LABELS "gpu;unit;v72" RESOURCE_GROUPS "gpu:4" COST 28)

foreach(_v71_g4_wave IN ITEMS 2 3 4 5 6)
    set(_g4_tgt "hydra3_gtest_v71_g4_wave${_v71_g4_wave}")
    add_executable(${_g4_tgt} "tests/gtest_v71_g4_wave${_v71_g4_wave}.cu")
    target_link_libraries(${_g4_tgt} PRIVATE hydra3_v71_kernels hydra3_nn GTest::gtest_main)
    target_compile_definitions(${_g4_tgt} PRIVATE
        HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
    )
    set_target_properties(${_g4_tgt} PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
    target_compile_options(${_g4_tgt} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
    add_test(NAME ${_g4_tgt}
        COMMAND ${_g4_tgt} --gtest_brief=1
    )
    set_tests_properties(${_g4_tgt} PROPERTIES
        LABELS "gpu;unit;v71;g4"
        RESOURCE_GROUPS "gpu:1"
        COST 16
        ENVIRONMENT "HYDRA3_FORCE_G4_PROFILE=1"
    )
endforeach()

add_executable(hydra3_gtest_v71_h100
    tests/gtest_v71_h100_core.cu
    tests/gtest_v71_h100_opt.cu
    tests/gtest_v71_h100_attn.cu
    tests/gtest_v71_h100_tail.cu
    tests/gtest_v71_h100_wave6.cu
    tests/gtest_v71_h100_evt.cu
    tests/gtest_v71_h100_tf32.cu
)
target_link_libraries(hydra3_gtest_v71_h100 PRIVATE
    $<LINK_LIBRARY:WHOLE_ARCHIVE,hydra3_v71_cutlass_sm90a>
    hydra3_v71_kernels
    hydra3_nn
    GTest::gtest_main
)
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
target_link_libraries(hydra3_gtest_v71_ddp PRIVATE hydra3_v71_kernels hydra3_v71_rl_host hydra3_nn GTest::gtest_main)
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3_gtest_v71_ddp PRIVATE HYDRA3_HAS_BC_RUST=1)
endif()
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

add_executable(hydra3_gtest_ext_parity tests/gtest_ext_parity.cu)
target_link_libraries(hydra3_gtest_ext_parity PRIVATE hydra3_ext_kernels mahcu_cuda GTest::gtest_main)
target_compile_definitions(hydra3_gtest_ext_parity PRIVATE
    HYDRA3_TEST_ASSETS_DIR="${CMAKE_SOURCE_DIR}/mahcu/assets"
)
set_target_properties(hydra3_gtest_ext_parity PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_gtest_ext_parity PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
add_test(NAME hydra3_gtest_ext_parity
    COMMAND hydra3_gtest_ext_parity --gtest_brief=1
)
set_tests_properties(hydra3_gtest_ext_parity PROPERTIES LABELS "gpu;unit;ext" RESOURCE_GROUPS "gpu:1" COST 14)

add_executable(hydra3_ext_parity_tool tests/ext_parity_tool.cu)
target_link_libraries(hydra3_ext_parity_tool PRIVATE hydra3_ext_kernels mahcu_cuda)
set_target_properties(hydra3_ext_parity_tool PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_ext_parity_tool PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)
