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
    src/bc_eval.cpp
    src/ppo_league.cpp
    src/ppo_diag.cpp
    src/ppo_weight_diag.cpp
    src/cli_ppo.cpp
    src/cli_bc.cpp
    src/v71_bc_cli_helpers.cpp
    src/cli_bc_v71.cpp
    src/v71_bc_ddp_state.cpp
    src/v71_bc_ddp_prep.cpp
    src/v71_bc_ddp_recovery.cpp
    src/v71_bc_ddp.cpp
    src/cli_distill_v72.cpp
    src/cli_ppo_v72.cpp
    src/cli_bc_v72.cpp
    src/cli_eval_v72.cpp
    src/cli_bnet_v72.cpp
    $<TARGET_OBJECTS:hydra3_v72_mjai_cli>
    src/cli_main.cpp
)
target_link_libraries(hydra3 PRIVATE
    hydra3_v71_rl_host
    hydra3_v71_rl_kernels
    hydra3_v71_kernels
    hydra3_v72_bc
    hydra3_v72_ddp
    hydra3_v72_distill
    hydra3_nn
)
target_compile_options(hydra3 PRIVATE ${HYDRA3_CXX_WARNINGS})
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3 PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3 PRIVATE hydra3_bc_rust m ${CMAKE_DL_LIBS})
endif()

include(cmake/Tests.cmake)

hydra3_add_gpu_gtest(hydra3_gtest_v72_bc
    SOURCES tests/gtest_v72_bc.cu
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
