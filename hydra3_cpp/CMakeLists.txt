find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(GTest REQUIRED)
include(GoogleTest)
find_program(HYDRA3_PYTHON3 python3 REQUIRED)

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

# Unified CUDA architecture normalization & flag setup (no-op when included from root).
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/Hydra3CudaArchs.cmake")

# Use include(...) rather than add_subdirectory(...) so CMAKE_CURRENT_BINARY_DIR stays
# ${CMAKE_BINARY_DIR}/hydra3_cpp and every binary keeps its exact path & target name.
include(cmake/HostLibs.cmake)
include(cmake/V8Kernels.cmake)
include(cmake/V71Kernels.cmake)
include(cmake/ExtAdapters.cmake)
include(cmake/V72Kernels.cmake)
include(cmake/LegacyAndV7Kernels.cmake)
hydra3_define_v71_rl_targets()

add_library(hydra3_v72_mjai_cli OBJECT
    src/cli_mjai_v72.cpp
    src/cli_mjai_v72_options.cpp
    src/cli_mjai_v72_protocol.cpp
    src/cli_mjai_v72_bridge.cpp
    src/cli_mjai_v72_rung0.cpp
    src/cli_mjai_v72_server_init.cpp
    src/cli_mjai_v72_server_handle.cpp
    src/cli_mjai_v72_server_react.cpp
    src/cli_mjai_v72_server_support.cpp
)
target_link_libraries(hydra3_v72_mjai_cli PRIVATE
    hydra3_v72_distill
    hydra3_v71_rl_host
)
target_compile_options(hydra3_v72_mjai_cli PRIVATE ${HYDRA3_CXX_WARNINGS})
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3_v72_mjai_cli PRIVATE HYDRA3_HAS_BC_RUST=1)
endif()

add_executable(hydra3
    src/cli_init_bench.cpp
    src/cli_mjai.cpp
    src/cli_mjai_encode.cpp
    legacy/src/bc_eval.cpp
    legacy/src/ppo_league.cpp
    legacy/src/ppo_diag.cpp
    legacy/src/ppo_weight_diag.cpp
    legacy/src/cli_ppo.cpp
    legacy/src/cli_bc.cpp
    legacy/src/v71_bc_cli_helpers.cpp
    legacy/src/cli_bc_v71.cpp
    legacy/src/v71_bc_ddp_state.cpp
    legacy/src/v71_bc_ddp_prep.cpp
    legacy/src/v71_bc_ddp_recovery.cpp
    legacy/src/v71_bc_ddp.cpp
    src/cli_distill_v72.cpp
    src/cli_ppo_v72.cpp
    src/cli_ppo_v72_usage.cpp
    src/cli_ppo_v72_parse_core.cpp
    src/cli_ppo_v72_parse_advanced.cpp
    src/cli_bc_v72.cpp
    src/cli_eval_v72.cpp
    src/cli_bnet_v72.cpp
    $<TARGET_OBJECTS:hydra3_v72_mjai_cli>
    src/cli_main.cpp
)
target_link_libraries(hydra3 PRIVATE
    hydra3_legacy_v71_bc_parse
    hydra3_legacy_ppo_telemetry
    hydra3_v71_rl_host
    hydra3_v71_rl_kernels
    hydra3_v71_kernels
    hydra3_v72_bc
    hydra3_v72_ddp
    hydra3_v72_distill
    hydra3_nn
)
target_include_directories(hydra3 PRIVATE src legacy/include)
target_compile_options(hydra3 PRIVATE ${HYDRA3_CXX_WARNINGS})
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3 PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3 PRIVATE hydra3_bc_rust m ${CMAKE_DL_LIBS})
endif()

include(cmake/Tests.cmake)

hydra3_add_gpu_gtest(hydra3_gtest_v72_bc
    SOURCES
        tests/v72_bc/bc_ce_loss_bwd_parity.cu
        tests/v72_bc/bc_rust_mjai_wire_ddp_parity.cu
    LIBS hydra3_v72_bc hydra3_v72_gtest_main
    CXX_WARNINGS
    LINK_BC_RUST
    DISCOVER_PREFIX "v72_bc."
    LABELS gpu unit v72
    GPU_SLOTS 4
    COST 20
)
target_include_directories(hydra3_gtest_v72_bc PRIVATE src)

include(cmake/ZeroSpill.cmake)
include(cmake/LintAndGates.cmake)
