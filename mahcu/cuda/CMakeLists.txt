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
        set(_mahcu_raw_archs "120")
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

add_library(mahcu_cuda STATIC batch.cu observe.cu packet.cu packet_v71_shanten.cu
    packet_v71_core.cu packet_v72.cu fast_hot.cu fast_yaku.cu fast_cold.cu fast_reset.cu
    fast_kan.cu search_primitives.cu aivat_kernels.cu)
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
                                 $<$<NOT:$<CONFIG:Debug>>:-Xptxas=-O3>
                                 $<$<NOT:$<CONFIG:Debug>>:--split-compile=0>
                                 -Xcompiler=-Wall,-Wextra,-Wconversion,-Wsign-conversion,-Wshadow>
    )
    if(MAHCU_WERROR)
        target_compile_options(mahcu_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>)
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
if(HYDRA3_DEVICE_SANITIZE_MEMCHECK AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    target_compile_options(
        mahcu_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fdevice-sanitize=memcheck>
    )
endif()

add_executable(mahcu_cuda_bench bench.cpp)
target_link_libraries(mahcu_cuda_bench PRIVATE mahcu_cuda)

add_executable(mahcu_cuda_parity parity.cpp)
target_link_libraries(mahcu_cuda_parity PRIVATE mahcu_cuda)
target_compile_options(mahcu_cuda_parity PRIVATE -Wall -Wextra -Wshadow -Wconversion)

add_executable(mahcu_per_seat_parity ../tests/cuda_parity.cu)
target_link_libraries(mahcu_per_seat_parity PRIVATE mahcu_cuda)
set_target_properties(mahcu_per_seat_parity PROPERTIES CUDA_ARCHITECTURES "${MAHCU_CUDA_ARCHS}")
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
