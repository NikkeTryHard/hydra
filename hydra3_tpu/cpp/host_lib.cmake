# Compiled out-of-line orchestration for ExtEvalPool / MahCuTpuPool / TvHostRingBridge.
# Include from hydra3_tpu/cpp/CMakeLists.txt after mahcu_rules is defined, then link
# hydra3_tpu_host_lib into _mahcu_tpu_ext and every host test binary that uses the pools.

if(NOT DEFINED MAHCU_TPU_NATIVE_FLAGS)
    set(MAHCU_TPU_NATIVE_FLAGS)
    if(MAHCU_NATIVE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT APPLE)
        list(APPEND MAHCU_TPU_NATIVE_FLAGS -march=native -mtune=native)
    endif()
endif()

if(NOT DEFINED MAHCU_TPU_RELEASE_MATH_FLAGS)
    set(MAHCU_TPU_RELEASE_MATH_FLAGS)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        list(APPEND MAHCU_TPU_RELEASE_MATH_FLAGS
            $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-fno-math-errno>
            $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-fno-trapping-math>
        )
    endif()
endif()

add_library(hydra3_tpu_host_lib STATIC
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/ext_eval_pool_api.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/ext_eval_pool_lifecycle.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/ext_eval_pool_mortal_step.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/ext_eval_pool_step.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/ext_eval_pool_encode.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/ext_eval_pool_prepare.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/ext_eval_pool_prepare_opp.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/mahcu_tpu_pool_lifecycle.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/mahcu_tpu_pool_step.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/mahcu_tpu_pool_lane_step.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/mahcu_tpu_pool_step_flat.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/mahcu_tpu_pool_step_flat_3opp.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/mahcu_tpu_pool_crn_forks.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/mahcu_tpu_pool_fork_imag.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/mahcu_tpu_pool_pack_stage.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/mahcu_tpu_pool_eval_capture.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/mahcu_tpu_pool_lane_aivat.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/mahcu_tpu_pool_flat_pack.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/mahcu_tpu_pool_pre_deal.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/mahcu_tpu_pool_encode.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/host_lib/tv_host_ring_bridge.cpp"
)
get_filename_component(_hydra3_tpu_host_lib_repo_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set_target_properties(hydra3_tpu_host_lib PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(hydra3_tpu_host_lib PUBLIC cxx_std_23)
target_include_directories(hydra3_tpu_host_lib PUBLIC
    "${CMAKE_CURRENT_LIST_DIR}"
    "${_hydra3_tpu_host_lib_repo_root}/mahcu/include"
)
target_link_libraries(hydra3_tpu_host_lib PUBLIC mahcu_rules pthread)
target_compile_options(hydra3_tpu_host_lib PRIVATE
    -O3
    ${MAHCU_TPU_NATIVE_FLAGS}
    ${MAHCU_TPU_RELEASE_MATH_FLAGS}
    -Wall
    -Wextra
    -Werror
)
