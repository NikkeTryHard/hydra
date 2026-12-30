if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.2")
    set(CMAKE_CUDA_STANDARD 23)
else()
    set(CMAKE_CUDA_STANDARD 20)
endif()
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(DEFINED HYDRA3_EFFECTIVE_CUDA_ARCHS AND NOT "${HYDRA3_EFFECTIVE_CUDA_ARCHS}" STREQUAL "")
    set(MAHCU_CUDA_ARCHS "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
elseif(NOT DEFINED MAHCU_CUDA_ARCHS OR "${MAHCU_CUDA_ARCHS}" STREQUAL "")
    if(DEFINED HYDRA3_CUDA_ARCHS AND NOT "${HYDRA3_CUDA_ARCHS}" STREQUAL "")
        set(_mahcu_raw_archs "${HYDRA3_CUDA_ARCHS}")
    else()
        set(_mahcu_raw_archs "120a")
    endif()
    set(MAHCU_CUDA_ARCHS "")
    foreach(_arch IN LISTS _mahcu_raw_archs)
        if(_arch MATCHES "^(90a|100a|120a)$")
            list(APPEND MAHCU_CUDA_ARCHS "${_arch}-real")
        else()
            list(APPEND MAHCU_CUDA_ARCHS "${_arch}")
        endif()
    endforeach()
else()
    set(_mahcu_norm_archs "")
    foreach(_arch IN LISTS MAHCU_CUDA_ARCHS)
        if(_arch MATCHES "^(90a|100a|120a)$")
            list(APPEND _mahcu_norm_archs "${_arch}-real")
        else()
            list(APPEND _mahcu_norm_archs "${_arch}")
        endif()
    endforeach()
    set(MAHCU_CUDA_ARCHS "${_mahcu_norm_archs}")
endif()
set(CMAKE_CUDA_ARCHITECTURES "${MAHCU_CUDA_ARCHS}")
find_package(CUDAToolkit REQUIRED)

add_library(mahcu_cuda STATIC
    aivat/imag_deal_api.cu aivat/imag_deal_capture.cu aivat/imag_deal_reshuffle.cu
    aivat/observe_post_step4seat_kernel.cu aivat/observe_post_step_kernel.cu
    aivat/pre_action_ura_kernel.cu aivat/reset_kernel.cu aivat/rl_kernels.cu
    aivat/v28_accumulate.cu aivat/v28_eval.cu
    batch/batch_aivat_api.cu batch/batch_async_api.cu batch/batch_download_api.cu
    batch/batch_draw_cv37_api.cu batch/batch_extract_fast_api.cu batch/batch_impl_alloc.cu
    batch/batch_impl_lifecycle.cu batch/batch_impl_loops.cu batch/batch_lookahead_api.cu
    batch/batch_oorasu_api.cu batch/batch_packet_api.cu batch/batch_search_api.cu
    batch/batch_state_api.cu batch/batch_v72_dense_api.cu
    fast/cold_reset_pack_kernels.cu fast/cold_straggler_kernel.cu fast/cold_unpack_kernel.cu
    fast/cold_warp_kernel.cu fast/init_reset_kernel.cu fast/round_reset_kernel.cu
    fast/self_play_hot_kernel.cu fast/yaku_discard_kernel.cu fast_kan.cu
    observe/observe_warp_kernel.cu packet/packet_warp_kernel.cu packet.cu
    packet_v71/core_kernel.cu packet_v71/core_priv_kernel.cu packet_v71/shanten_kernel.cu
    packet_v72/priv_launch.cu packet_v72/priv_wire_kernel.cu packet_v72/public_dispatch.cu
    packet_v72/public_wire_kernel.cu packet_v72/tenpai_dama_yaku_kernel.cu
    packet_v73/cand_feat_kernel.cu packet_v73/public_dispatch.cu
    packet_v73/reading_targets_kernel.cu packet_v73/s3_sanitize.cu
    packet_v73/tok_ext_priv_kernel.cu packet_v73/tok_ext_public_kernel.cu
    search/b2_wait_danger.cu search/copy_indexed_pairs.cu search/dealin_table.cu
    search/enable_per_seat_queues.cu search/inject_belief_worlds.cu
    search/lane_rollout_meta.cu search/tile_worlds.cu)
target_include_directories(mahcu_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../include)
target_link_libraries(mahcu_cuda PUBLIC mahcu_rules CUDA::cudart)
set_target_properties(mahcu_cuda PROPERTIES
    CUDA_ARCHITECTURES "${MAHCU_CUDA_ARCHS}"
    POSITION_INDEPENDENT_CODE ON
)
# Device code stays with nvcc and the packet encoder is a separate CUDA TU.
# Line info is opt-in because it slows every nvcc invocation and has no runtime
# benefit.
option(MAHCU_CUDA_LINEINFO "Emit CUDA line information for source-level profiling" OFF)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    target_compile_options(mahcu_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --threads=0
                                 -Xcompiler=-Wall,-Wextra,-Wconversion,-Wsign-conversion,-Wshadow>
    )
    if(HYDRA3_DEVICE_SANITIZE_MEMCHECK)
        # Apply -fdevice-sanitize=memcheck + -Xptxas=-O1 per-file, excluding the 3 giant
        # MahCu state-machine TUs (batch.cu, packet.cu, fast_cold.cu) whose inlined CFGs spike
        # CUDA 13.5 `ptxas -sanitize memcheck` past 15-18 GiB RSS. compute-sanitizer still checks
        # those 3 TUs with 100% coverage via automatic hybrid binary instrumentation.
        set(_mahcu_cucatch_srcs
            aivat/imag_deal_api.cu aivat/imag_deal_capture.cu aivat/imag_deal_reshuffle.cu
            aivat/observe_post_step4seat_kernel.cu aivat/observe_post_step_kernel.cu
            aivat/pre_action_ura_kernel.cu aivat/reset_kernel.cu aivat/rl_kernels.cu
            aivat/v28_accumulate.cu aivat/v28_eval.cu
            fast/init_reset_kernel.cu fast/round_reset_kernel.cu fast/self_play_hot_kernel.cu
            fast/yaku_discard_kernel.cu fast_kan.cu observe/observe_warp_kernel.cu
            packet_v71/core_kernel.cu packet_v71/core_priv_kernel.cu packet_v71/shanten_kernel.cu
            packet_v72/priv_launch.cu packet_v72/priv_wire_kernel.cu packet_v72/public_dispatch.cu
            packet_v72/public_wire_kernel.cu packet_v72/tenpai_dama_yaku_kernel.cu
            packet_v73/cand_feat_kernel.cu packet_v73/public_dispatch.cu
            packet_v73/reading_targets_kernel.cu packet_v73/s3_sanitize.cu
            packet_v73/tok_ext_priv_kernel.cu packet_v73/tok_ext_public_kernel.cu
            search/b2_wait_danger.cu search/copy_indexed_pairs.cu search/dealin_table.cu
            search/enable_per_seat_queues.cu search/inject_belief_worlds.cu
            search/lane_rollout_meta.cu search/tile_worlds.cu
        )
        set(_mahcu_hybrid_srcs
            batch/batch_aivat_api.cu batch/batch_async_api.cu batch/batch_download_api.cu
            batch/batch_draw_cv37_api.cu batch/batch_extract_fast_api.cu batch/batch_impl_alloc.cu
            batch/batch_impl_lifecycle.cu batch/batch_impl_loops.cu batch/batch_lookahead_api.cu
            batch/batch_oorasu_api.cu batch/batch_packet_api.cu batch/batch_search_api.cu
            batch/batch_state_api.cu batch/batch_v72_dense_api.cu
            packet/packet_warp_kernel.cu packet.cu
            fast/cold_reset_pack_kernels.cu fast/cold_straggler_kernel.cu
            fast/cold_unpack_kernel.cu fast/cold_warp_kernel.cu
        )
        set(_mahcu_werror_opt "")
        if(MAHCU_WERROR)
            set(_mahcu_werror_opt ";$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>")
        endif()
        set_source_files_properties(${_mahcu_cucatch_srcs} PROPERTIES
            COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-fdevice-sanitize=memcheck;$<$<NOT:$<CONFIG:Debug>>:-Xptxas=-O1>>${_mahcu_werror_opt}"
        )
        # Keep hybrid TUs on -Xptxas=-O1 without --split-compile=0 in san-memcheck so giant
        # 33 MB PTX files (batch_state_api.cu, cold_warp_kernel.cu, packet.cu) assemble in <1m
        # and <1.5 GiB RSS instead of spiking ptxas -O3 --split-compile=0 past 6 GiB.
        set_source_files_properties(${_mahcu_hybrid_srcs} PROPERTIES
            COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:$<$<NOT:$<CONFIG:Debug>>:-Xptxas=-O1>>${_mahcu_werror_opt}"
        )
    elseif(DEFINED HYDRA3_EFFECTIVE_CUDA_FAST_COMPILE
       AND NOT "${HYDRA3_EFFECTIVE_CUDA_FAST_COMPILE}" STREQUAL ""
       AND NOT "${HYDRA3_EFFECTIVE_CUDA_FAST_COMPILE}" STREQUAL "0"
       AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
        target_compile_options(mahcu_cuda PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:$<$<NOT:$<CONFIG:Debug>>:--Ofast-compile=${HYDRA3_EFFECTIVE_CUDA_FAST_COMPILE}>>
            $<$<COMPILE_LANGUAGE:CUDA>:$<$<NOT:$<CONFIG:Debug>>:--split-compile=0>>
        )
        if(MAHCU_WERROR)
            target_compile_options(mahcu_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>)
        endif()
    else()
        target_compile_options(mahcu_cuda PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:$<$<NOT:$<CONFIG:Debug>>:-Xptxas=-O3>>
            $<$<COMPILE_LANGUAGE:CUDA>:$<$<NOT:$<CONFIG:Debug>>:--split-compile=0>>
        )
        if(MAHCU_WERROR)
            target_compile_options(mahcu_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>)
        endif()
    endif()
elseif(CMAKE_CUDA_COMPILER_ID MATCHES "Clang")
    target_compile_options(mahcu_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Wno-unknown-cuda-version -Wall -Wextra -Wconversion -Wsign-conversion
                                 -Wshadow>
    )
    if(MAHCU_WERROR)
        target_compile_options(mahcu_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Werror>)
    endif()
endif()
if(MAHCU_CUDA_LINEINFO)
    target_compile_options(mahcu_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)
endif()

add_executable(mahcu_cuda_bench bench.cpp)
target_link_libraries(mahcu_cuda_bench PRIVATE mahcu_cuda)
target_compile_options(mahcu_cuda_bench PRIVATE -Wall -Wextra -Wshadow -Wconversion)
if(MAHCU_WERROR)
    target_compile_options(mahcu_cuda_bench PRIVATE -Werror)
endif()

add_executable(mahcu_cuda_parity
    parity.cpp
    parity_state.cpp
    parity_self_play.cpp
    parity_external_step.cpp
    parity_illegal_actions.cpp
    parity_lookahead.cpp
)
target_link_libraries(mahcu_cuda_parity PRIVATE mahcu_cuda)
target_compile_options(mahcu_cuda_parity PRIVATE -Wall -Wextra -Wshadow -Wconversion)
if(MAHCU_WERROR)
    target_compile_options(mahcu_cuda_parity PRIVATE -Werror)
endif()

add_executable(mahcu_per_seat_parity
    ../tests/cuda_parity.cu
    ../tests/cuda_parity_self_play.cu
    ../tests/cuda_parity_uniformity.cu
    ../tests/cuda_parity_crn_sync.cu
)
target_link_libraries(mahcu_per_seat_parity PRIVATE mahcu_cuda)
set_target_properties(mahcu_per_seat_parity PROPERTIES CUDA_ARCHITECTURES "${MAHCU_CUDA_ARCHS}")
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    target_compile_options(mahcu_per_seat_parity PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --threads=0
                                 -Xcompiler=-Wall,-Wextra,-Wconversion,-Wsign-conversion,-Wshadow>
    )
    if(HYDRA3_DEVICE_SANITIZE_MEMCHECK)
        target_compile_options(mahcu_per_seat_parity PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-fdevice-sanitize=memcheck
                                     $<$<NOT:$<CONFIG:Debug>>:-Xptxas=-O1>>
        )
    elseif(DEFINED HYDRA3_EFFECTIVE_CUDA_FAST_COMPILE
       AND NOT "${HYDRA3_EFFECTIVE_CUDA_FAST_COMPILE}" STREQUAL ""
       AND NOT "${HYDRA3_EFFECTIVE_CUDA_FAST_COMPILE}" STREQUAL "0"
       AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
        target_compile_options(mahcu_per_seat_parity PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:$<$<NOT:$<CONFIG:Debug>>:--Ofast-compile=${HYDRA3_EFFECTIVE_CUDA_FAST_COMPILE}>>
            $<$<COMPILE_LANGUAGE:CUDA>:$<$<NOT:$<CONFIG:Debug>>:--split-compile=0>>
        )
    else()
        target_compile_options(mahcu_per_seat_parity PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:$<$<NOT:$<CONFIG:Debug>>:-Xptxas=-O3>>
            $<$<COMPILE_LANGUAGE:CUDA>:$<$<NOT:$<CONFIG:Debug>>:--split-compile=0>>
        )
    endif()
    if(MAHCU_WERROR)
        target_compile_options(mahcu_per_seat_parity PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>)
    endif()
elseif(CMAKE_CUDA_COMPILER_ID MATCHES "Clang")
    target_compile_options(mahcu_per_seat_parity PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Wno-unknown-cuda-version -Wall -Wextra -Wconversion -Wsign-conversion
                                 -Wshadow>
    )
    if(MAHCU_WERROR)
        target_compile_options(mahcu_per_seat_parity PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Werror>)
    endif()
endif()
if(MAHCU_CUDA_LINEINFO)
    target_compile_options(mahcu_per_seat_parity PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)
endif()
get_filename_component(_mahcu_assets_dir "${CMAKE_CURRENT_SOURCE_DIR}/../assets" ABSOLUTE)
add_test(NAME mahcu_per_seat_parity
    COMMAND $<TARGET_FILE:mahcu_per_seat_parity> "${_mahcu_assets_dir}"
)
set_tests_properties(mahcu_per_seat_parity PROPERTIES
    LABELS "gpu;mahcu"
    RESOURCE_GROUPS "gpu:2"
    COST 19
)

if(MAHCU_BUILD_PYTHON)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(mahcu_cuda_py bindings.cpp)
    target_link_libraries(mahcu_cuda_py PRIVATE mahcu_cuda)
    target_compile_options(mahcu_cuda_py PRIVATE -Wall -Wextra -Wshadow)
    if(MAHCU_WERROR)
        target_compile_options(mahcu_cuda_py PRIVATE -Werror)
    endif()
    set_target_properties(mahcu_cuda_py PROPERTIES OUTPUT_NAME mahcu_cuda)
endif()
