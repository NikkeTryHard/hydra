cmake_minimum_required(VERSION 3.28)
project(hydra3_tpu_host LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)
enable_testing()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Keep CUDA disabled and MAHCU_THIN_LTO off for portable C++23 linking across local Clang and
# Colab/Kaggle GCC (mahcu's -flto=thin is Clang-only, hot host kernels live in headers compiled
# across mahcu_tpu_nb.cpp + nb/*.cpp and test_*_host.cpp, and disabling cross-TU LTO avoids
# GCC/Clang/mold/Rust-staticlib LTO plugin conflicts).
set(MAHCU_ENABLE_CUDA OFF CACHE BOOL "" FORCE)
set(MAHCU_THIN_LTO OFF CACHE BOOL "" FORCE)
set(MAHCU_NATIVE ON CACHE BOOL "" FORCE)

set(MAHCU_TPU_NATIVE_FLAGS)
if(MAHCU_NATIVE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT APPLE)
    list(APPEND MAHCU_TPU_NATIVE_FLAGS -march=native -mtune=native)
endif()

# Strict IEEE-754 compliant Release math flags (never -ffast-math): allow inline sqrt/log/exp
# without errno/trapping barriers while preserving bit-exact floating-point parity.
set(MAHCU_TPU_RELEASE_MATH_FLAGS)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    list(APPEND MAHCU_TPU_RELEASE_MATH_FLAGS
        $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-fno-math-errno>
        $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-fno-trapping-math>
    )
endif()

# Optional fast local toolchain (mold + ccache); falls back cleanly on Colab/Kaggle.
find_program(TPU_MOLD mold)
if(TPU_MOLD)
    add_link_options(-fuse-ld=mold)
endif()
find_program(TPU_CCACHE ccache)
find_program(TPU_ENV env)
if(TPU_CCACHE AND TPU_ENV)
    get_filename_component(_tpu_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
    set(CMAKE_CXX_COMPILER_LAUNCHER
        ${TPU_ENV}
        "CCACHE_BASEDIR=${_tpu_repo_root}"
        "CCACHE_NOHASHDIR=1"
        "CCACHE_SLOPPINESS=pch_defines,time_macros,include_file_mtime,include_file_ctime"
        "CCACHE_COMPRESS=1"
        "CCACHE_COMPRESSLEVEL=1"
        "CCACHE_ABSSTDERR=1"
        "CCACHE_MAXSIZE=30G"
        ${TPU_CCACHE}
    )
elseif(TPU_CCACHE)
    set(CMAKE_CXX_COMPILER_LAUNCHER ${TPU_CCACHE})
endif()

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
add_subdirectory("${REPO_ROOT}/mahcu" "${CMAKE_CURRENT_BINARY_DIR}/mahcu_build")
target_compile_options(mahcu_rules PRIVATE ${MAHCU_TPU_RELEASE_MATH_FLAGS})
include("${CMAKE_CURRENT_SOURCE_DIR}/host_lib.cmake")

add_executable(test_mahcu_tpu_host
    test_mahcu_tpu_host.cpp
    tests/mahcu_tpu_host/aivat28_zero_mean_tests.cpp
    tests/mahcu_tpu_host/aivat_and_imag_deals_tests.cpp
    tests/mahcu_tpu_host/candidates_and_crn_group_tests.cpp
    tests/mahcu_tpu_host/draw_cv37_tests.cpp
    tests/mahcu_tpu_host/ext_eval_hanchan_snap_tests.cpp
    tests/mahcu_tpu_host/ext_eval_mixed_seat_tests.cpp
    tests/mahcu_tpu_host/infoset_leak_fuzzer_tests.cpp
    tests/mahcu_tpu_host/ippatsu_and_public_guard_tests.cpp
    tests/mahcu_tpu_host/mahcu_test_support.cpp
    tests/mahcu_tpu_host/mlp_and_imag_anti_tests.cpp
    tests/mahcu_tpu_host/opening_and_parity_tests.cpp
    tests/mahcu_tpu_host/prelaunch_bug_gate_tests.cpp
    tests/mahcu_tpu_host/report5_wire8_feature_tests.cpp
    tests/mahcu_tpu_host/report5_wire8_pool_parity_tests.cpp
    tests/mahcu_tpu_host/report5_wire8_tests.cpp
    tests/mahcu_tpu_host/resample_unseen_wall_tests.cpp
    tests/mahcu_tpu_host/s3_and_wave64a_support.cpp
    tests/mahcu_tpu_host/s3_permutation_fuzzer_tests.cpp
    tests/mahcu_tpu_host/s3_suit_equivariance_tests.cpp
    tests/mahcu_tpu_host/search_slot_leaf_util_tests.cpp
    tests/mahcu_tpu_host/stage2b_wire128_tests.cpp
    tests/mahcu_tpu_host/stage2b_zero_abi_and_belief_skip_tests.cpp
    tests/mahcu_tpu_host/stage_s4_wire73_gate_tests.cpp
    tests/mahcu_tpu_host/stage_s4_wire73_helper.cpp
    tests/mahcu_tpu_host/step_defaults_scaled_threads_tests.cpp
    tests/mahcu_tpu_host/stop_kyoku_and_schedule_tests.cpp
    tests/mahcu_tpu_host/tpu5_and_per_seat_queue_tests.cpp
    tests/mahcu_tpu_host/wave143a_ext_eval_pause_tests.cpp
    tests/mahcu_tpu_host/wave143a_slot_ragged_tests.cpp
    tests/mahcu_tpu_host/wave145d_packed_wire_entry_tests.cpp
    tests/mahcu_tpu_host/wave145d_packed_wire_encode_tests.cpp
    tests/mahcu_tpu_host/wave145d_packed_wire_parity_tests.cpp
    tests/mahcu_tpu_host/wave146f_tv_bridge_tests.cpp
    tests/mahcu_tpu_host/wave52a_fused_pack_tests.cpp
    tests/mahcu_tpu_host/wave52a_tv_uniform_tests.cpp
    tests/mahcu_tpu_host/wave57a_single_barrier_helper.cpp
    tests/mahcu_tpu_host/wave57a_single_barrier_tests.cpp
    tests/mahcu_tpu_host/wave64a_single_barrier_tests.cpp
    tests/mahcu_tpu_host/wave64a_summary_tests.cpp
    tests/mahcu_tpu_host/wire_expansion_and_tpu4_tests.cpp
)
target_include_directories(test_mahcu_tpu_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_mahcu_tpu_host PRIVATE hydra3_tpu_host_lib mahcu_rules pthread)
target_compile_options(test_mahcu_tpu_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)

add_executable(test_ext_mortal_host
    test_ext_mortal_host.cpp
    tests/ext_mortal_host/decode_and_batch_tests.cpp
    tests/ext_mortal_host/mortal_encoder_support.cpp
    tests/ext_mortal_host/opening_and_transpose_tests.cpp
)
target_include_directories(test_ext_mortal_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ext_mortal_host PRIVATE hydra3_tpu_host_lib mahcu_rules pthread)
target_compile_options(test_ext_mortal_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)

add_executable(test_ext_epsilon_host test_ext_epsilon_host.cpp)
target_include_directories(test_ext_epsilon_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ext_epsilon_host PRIVATE hydra3_tpu_host_lib mahcu_rules pthread)
target_compile_options(test_ext_epsilon_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)

add_executable(test_belief_search_host
    test_belief_search_host.cpp
    tests/belief_search_host/analytical_rb_ura_tests.cpp
    tests/belief_search_host/auto_step_fused_step_pack_tests.cpp
    tests/belief_search_host/belief_test_support.cpp
    tests/belief_search_host/compact_mode_and_rb_ura_tests.cpp
    tests/belief_search_host/compact_mode_guard_tests.cpp
    tests/belief_search_host/compact_swap_multi_bucket_tests.cpp
    tests/belief_search_host/mlp_and_worlds_tests.cpp
    tests/belief_search_host/nwm_b2_cal_tests.cpp
    tests/belief_search_host/pack_slot_and_yaku_penalty_tests.cpp
    tests/belief_search_host/parallel_boot_and_extract_tests.cpp
    tests/belief_search_host/pass4_avx512_mlp_checks.cpp
    tests/belief_search_host/pass4_fast_latch_tests.cpp
    tests/belief_search_host/pass4_tests.cpp
    tests/belief_search_host/pool_and_zero_copy_tests.cpp
    tests/belief_search_host/ragged_and_workpool_tests.cpp
    tests/belief_search_host/riichi_snap_scrub_and_transitions_tests.cpp
    tests/belief_search_host/safebayes_riichi_live_batch_tests.cpp
    tests/belief_search_host/safebayes_riichi_tests.cpp
    tests/belief_search_host/slot_isolation_and_dirty_tests.cpp
    tests/belief_search_host/south4_west_playout_tests.cpp
    tests/belief_search_host/step_and_eval_leaves_tests.cpp
    tests/belief_search_host/wave143a_rank_cube_root_tests.cpp
    tests/belief_search_host/wave148e_coalesce_support.cpp
    tests/belief_search_host/wave148e_fused_group_tests.cpp
    tests/belief_search_host/wave14_nagashi_pao_and_snap_tests.cpp
    tests/belief_search_host/wave14_pending_and_kan_tests.cpp
    tests/belief_search_host/wave14_sinkhorn_and_last_copy_tests.cpp
    tests/belief_search_host/wave14_tests.cpp
    tests/belief_search_host/wave16_lean_conformance_tests.cpp
    tests/belief_search_host/wave18_open_yaku_archetype_tests.cpp
    tests/belief_search_host/wave18_tests.cpp
    tests/belief_search_host/wave18_wave21a_wave22b_regression_tests.cpp
    tests/belief_search_host/wave18_wave24_speed_kernel_tests.cpp
    tests/belief_search_host/wave27_omote_word3_tests.cpp
    tests/belief_search_host/wave30_atodzuke_coverage_tests.cpp
    tests/belief_search_host/wave7_constructive_tenpai_tests.cpp
    tests/belief_search_host/wave7_gumbel_and_furiten_checks.cpp
    tests/belief_search_host/wave9_last_discard_batch_tests.cpp
    tests/belief_search_host/wave9_last_discard_capture_tests.cpp
    tests/belief_search_host/wave9_last_discard_tests.cpp
    tests/belief_search_host/world_physics_fixture_checks.cpp
    tests/belief_search_host/world_physics_sampled_checks.cpp
    tests/belief_search_host/world_physics_tests.cpp
)
target_include_directories(test_belief_search_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_belief_search_host PRIVATE hydra3_tpu_host_lib mahcu_rules pthread)
target_compile_options(test_belief_search_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)

add_executable(test_unified_tenpai_dfa_host
    test_unified_tenpai_dfa_host.cpp
    tests/unified_tenpai_dfa_host/dfa_ground_truth_support.cpp
    tests/unified_tenpai_dfa_host/dfa_recursive_support.cpp
    tests/unified_tenpai_dfa_host/exhaustive_language_tests.cpp
    tests/unified_tenpai_dfa_host/exhaustive_partition_tests.cpp
    tests/unified_tenpai_dfa_host/marginals_gradient_tests.cpp
    tests/unified_tenpai_dfa_host/speed_and_stress_tests.cpp
)
target_include_directories(test_unified_tenpai_dfa_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_unified_tenpai_dfa_host PRIVATE hydra3_tpu_host_lib mahcu_rules pthread)
target_compile_options(test_unified_tenpai_dfa_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)

add_executable(test_joint_dfa_sampler_host
    test_joint_dfa_sampler_host.cpp
    tests/joint_dfa_sampler_host/half_suit_genbutsu_tests.cpp
    tests/joint_dfa_sampler_host/joint_benchmark_tests.cpp
    tests/joint_dfa_sampler_host/joint_bruteforce_support.cpp
    tests/joint_dfa_sampler_host/joint_parity_tests.cpp
    tests/joint_dfa_sampler_host/lean_conformance_tests.cpp
    tests/joint_dfa_sampler_host/marked_genbutsu_tests.cpp
    tests/joint_dfa_sampler_host/pseudolikelihood_tests.cpp
    tests/joint_dfa_sampler_host/report5_benchmark_tests.cpp
    tests/joint_dfa_sampler_host/scarcity_bruteforce_support.cpp
    tests/joint_dfa_sampler_host/scarcity_identity_support.cpp
    tests/joint_dfa_sampler_host/scarcity_price_tests.cpp
)
target_include_directories(test_joint_dfa_sampler_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_joint_dfa_sampler_host PRIVATE hydra3_tpu_host_lib mahcu_rules pthread)
target_compile_options(test_joint_dfa_sampler_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)

add_executable(test_v8_report6_phase_a_host
    test_v8_report6_phase_a_host.cpp
    tests/v8_report6_phase_a_host/a2_mixture_support.cpp
    tests/v8_report6_phase_a_host/a2_mixture_tests.cpp
    tests/v8_report6_phase_a_host/a3_forced_sampling_tests.cpp
    tests/v8_report6_phase_a_host/a3_four_cell_tests.cpp
    tests/v8_report6_phase_a_host/a4_dora_enum_tests.cpp
    tests/v8_report6_phase_a_host/a4_forced_sampling_tests.cpp
    tests/v8_report6_phase_a_host/a5_mis_support.cpp
    tests/v8_report6_phase_a_host/a5_mis_unbiasedness_tests.cpp
    tests/v8_report6_phase_a_host/a5_realistic_benchmark_tests.cpp
    tests/v8_report6_phase_a_host/report6_support.cpp
)
target_include_directories(test_v8_report6_phase_a_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_v8_report6_phase_a_host PRIVATE hydra3_tpu_host_lib mahcu_rules pthread)
target_compile_options(test_v8_report6_phase_a_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)

add_executable(test_v8_bernoulli_ep_host test_v8_bernoulli_ep_host.cpp)
target_include_directories(test_v8_bernoulli_ep_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_v8_bernoulli_ep_host PRIVATE hydra3_tpu_host_lib mahcu_rules pthread)
target_compile_options(test_v8_bernoulli_ep_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)

add_executable(test_v8_rank_cube_host
    test_v8_rank_cube_host.cpp
    tests/v8_rank_cube_host/rank_cube_moment_tests.cpp
    tests/v8_rank_cube_host/rank_cube_recompression_tests.cpp
    tests/v8_rank_cube_host/rank_cube_settlement_tests.cpp
    tests/v8_rank_cube_host/rank_cube_support.cpp
)
target_include_directories(test_v8_rank_cube_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_v8_rank_cube_host PRIVATE Threads::Threads)
target_compile_options(test_v8_rank_cube_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)
add_test(NAME test_v8_rank_cube_host COMMAND test_v8_rank_cube_host)

add_executable(test_v8_wf_swap_rejuv_host test_v8_wf_swap_rejuv_host.cpp)
target_include_directories(test_v8_wf_swap_rejuv_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_v8_wf_swap_rejuv_host PRIVATE Threads::Threads)
target_compile_options(test_v8_wf_swap_rejuv_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)
add_test(NAME test_v8_wf_swap_rejuv_host COMMAND test_v8_wf_swap_rejuv_host)

add_executable(test_tok_pub_packed_host
    test_tok_pub_packed_host.cpp
    tests/tok_pub_packed_host/packed_wire_support.cpp
    tests/tok_pub_packed_host/packed_wire_tests.cpp
)
target_include_directories(test_tok_pub_packed_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_tok_pub_packed_host PRIVATE hydra3_tpu_host_lib mahcu_rules pthread)
target_compile_options(test_tok_pub_packed_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)
add_test(NAME test_tok_pub_packed_host COMMAND test_tok_pub_packed_host "${REPO_ROOT}/mahcu/assets")

add_executable(test_v8_search_select_host
    test_v8_search_select_host.cpp
    tests/v8_search_select_host/final_actions_select_tests.cpp
    tests/v8_search_select_host/halving_survivors_tests.cpp
    tests/v8_search_select_host/search_select_benchmark.cpp
    tests/v8_search_select_host/search_select_support.cpp
)
target_include_directories(test_v8_search_select_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_v8_search_select_host PRIVATE Threads::Threads)
target_compile_options(test_v8_search_select_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)
add_test(NAME test_v8_search_select_host COMMAND test_v8_search_select_host)

add_executable(test_v8_root_gate_host
    test_v8_root_gate_host.cpp
    tests/v8_root_gate_host/determinism_and_edge_tests.cpp
    tests/v8_root_gate_host/guard_and_agari_tests.cpp
    tests/v8_root_gate_host/root_gate_support.cpp
    tests/v8_root_gate_host/threat_gate_tests.cpp
)
target_include_directories(test_v8_root_gate_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_v8_root_gate_host PRIVATE Threads::Threads)
target_compile_options(test_v8_root_gate_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)
add_test(NAME test_v8_root_gate_host COMMAND test_v8_root_gate_host)

set(HYDRA3_TPU_ENABLE_BC_RUST "AUTO" CACHE STRING
    "Link Rust BC streamer libhydra3_bc.a into _mahcu_tpu_ext (AUTO|ON|OFF)")
set_property(CACHE HYDRA3_TPU_ENABLE_BC_RUST PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${HYDRA3_TPU_ENABLE_BC_RUST}" _hydra3_tpu_bc_mode)
set(HYDRA3_TPU_BC_STATICLIB "${REPO_ROOT}/native/bc/target/release/libhydra3_bc.a")
set(HYDRA3_TPU_HAS_BC_RUST FALSE)
if(_hydra3_tpu_bc_mode STREQUAL "AUTO")
    if(EXISTS "${HYDRA3_TPU_BC_STATICLIB}")
        set(HYDRA3_TPU_HAS_BC_RUST TRUE)
    endif()
elseif(HYDRA3_TPU_ENABLE_BC_RUST)
    if(NOT EXISTS "${HYDRA3_TPU_BC_STATICLIB}")
        message(FATAL_ERROR
            "HYDRA3_TPU_ENABLE_BC_RUST=${HYDRA3_TPU_ENABLE_BC_RUST} but "
            "${HYDRA3_TPU_BC_STATICLIB} was not found. "
            "Build it first with: cargo build --release --manifest-path native/bc/Cargo.toml"
        )
    endif()
    set(HYDRA3_TPU_HAS_BC_RUST TRUE)
endif()

if(HYDRA3_TPU_HAS_BC_RUST)
    add_library(hydra3_tpu_bc_rust STATIC IMPORTED)
    set_target_properties(hydra3_tpu_bc_rust PROPERTIES
        IMPORTED_LOCATION "${HYDRA3_TPU_BC_STATICLIB}"
    )
    add_library(hydra3_tpu_bc_bridge STATIC
        "${REPO_ROOT}/hydra3_cpp/src/v72_bc_state_bridge.cpp"
    )
    target_include_directories(hydra3_tpu_bc_bridge PUBLIC
        "${REPO_ROOT}/hydra3_cpp/include"
        "${REPO_ROOT}/hydra3_cpp/src"
    )
    target_link_libraries(hydra3_tpu_bc_bridge PUBLIC
        mahcu_rules
        hydra3_tpu_bc_rust
        pthread
        m
        ${CMAKE_DL_LIBS}
    )
    target_compile_definitions(hydra3_tpu_bc_bridge PUBLIC HYDRA3_HAS_BC_RUST=1)
    target_compile_options(hydra3_tpu_bc_bridge PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)

    add_executable(test_mahcu_tpu_bc_host
        test_mahcu_tpu_bc_host.cpp
        tests/mahcu_tpu_bc_host/bc_compact_privq_tests.cpp
        tests/mahcu_tpu_bc_host/bc_host_support.cpp
        tests/mahcu_tpu_bc_host/bc_wire_parity_tests.cpp
    )
    target_include_directories(test_mahcu_tpu_bc_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_mahcu_tpu_bc_host PRIVATE hydra3_tpu_host_lib hydra3_tpu_bc_bridge mahcu_rules pthread)
    target_compile_options(test_mahcu_tpu_bc_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)
    message(STATUS "HYDRA3_TPU_ENABLE_BC_RUST=ON: linking ${HYDRA3_TPU_BC_STATICLIB} + building test_mahcu_tpu_bc_host")
else()
    message(STATUS "HYDRA3_TPU_ENABLE_BC_RUST=OFF (${HYDRA3_TPU_BC_STATICLIB} not enabled/found)")
endif()

option(HYDRA3_TPU_BUILD_PYTHON "Build nanobind Python extension _mahcu_tpu_ext" ON)
if(HYDRA3_TPU_BUILD_PYTHON)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module QUIET)
    if(Python_FOUND)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE
            OUTPUT_VARIABLE NB_DIR
            RESULT_VARIABLE NB_RC
            ERROR_QUIET
        )
        if(NB_RC EQUAL 0 AND EXISTS "${NB_DIR}")
            list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
            find_package(nanobind CONFIG REQUIRED)
            nanobind_add_module(
                _mahcu_tpu_ext
                NB_STATIC
                mahcu_tpu_nb.cpp
                nb/nb_slices.cpp
                nb/nb_pool_core.cpp
                nb/nb_pool_step_pack.cpp
                nb/nb_pool_crn_tv.cpp
                nb/nb_ext_eval_pool.cpp
                nb/nb_ext_eval_step_harvest.cpp
                nb/nb_ext_parity_mlp.cpp
                nb/nb_belief_search_pool.cpp
                nb/nb_belief_search_wave_step.cpp
                nb/nb_worlds_sample_inject.cpp
                nb/nb_worlds_physics_safebayes.cpp
                nb/nb_bc_prefetcher.cpp
                nb/nb_scarcity.cpp
                nb/nb_pseudolikelihood.cpp
                nb/nb_joint_dfa.cpp
                nb/nb_defensive_mis.cpp
                nb/nb_marked_wait.cpp
                nb/nb_bernoulli_ep.cpp
                nb/nb_rank_cube_compress.cpp
                nb/nb_rank_cube_action_diff.cpp
                nb/nb_rank_cube_recompress.cpp
                nb/nb_search_select.cpp
                nb/nb_root_gate.cpp
                nb/nb_wf_swap.cpp
                nb/nb_tv_bridge.cpp
                nb/nb_tv_bridge_ops.cpp
            )
            target_include_directories(_mahcu_tpu_ext PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
            target_link_libraries(_mahcu_tpu_ext PRIVATE hydra3_tpu_host_lib mahcu_rules pthread)
            if(HYDRA3_TPU_HAS_BC_RUST)
                target_link_libraries(_mahcu_tpu_ext PRIVATE hydra3_tpu_bc_bridge)
            endif()
            target_compile_options(_mahcu_tpu_ext PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} ${MAHCU_TPU_RELEASE_MATH_FLAGS} -Wall -Wextra -Werror)
            message(STATUS "Building _mahcu_tpu_ext with nanobind from ${NB_DIR}")
        else()
            message(STATUS "nanobind not installed in ${Python_EXECUTABLE}; skipping _mahcu_tpu_ext (test_mahcu_tpu_host will still build)")
        endif()
    endif()
endif()
