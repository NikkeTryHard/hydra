set(CMAKE_CUDA_STANDARD 23)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED MAHCU_CUDA_ARCHS OR "${MAHCU_CUDA_ARCHS}" STREQUAL "")
    if(DEFINED HYDRA3_CUDA_ARCHS AND NOT "${HYDRA3_CUDA_ARCHS}" STREQUAL "")
        set(MAHCU_CUDA_ARCHS "${HYDRA3_CUDA_ARCHS}")
    else()
        set(MAHCU_CUDA_ARCHS "120")
    endif()
endif()
set(CMAKE_CUDA_ARCHITECTURES "${MAHCU_CUDA_ARCHS}")
find_package(CUDAToolkit REQUIRED)

add_library(mahcu_cuda STATIC batch.cu observe.cu packet.cu fast_hot.cu fast_yaku.cu fast_cold.cu
    fast_reset.cu fast_kan.cu)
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

add_executable(mahcu_cuda_bench bench.cpp)
target_link_libraries(mahcu_cuda_bench PRIVATE mahcu_cuda)

add_executable(mahcu_cuda_parity parity.cpp)
target_link_libraries(mahcu_cuda_parity PRIVATE mahcu_cuda)
target_compile_options(mahcu_cuda_parity PRIVATE -Wall -Wextra -Wshadow -Wconversion)

if(MAHCU_BUILD_PYTHON)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(mahcu_cuda_py bindings.cpp)
    target_link_libraries(mahcu_cuda_py PRIVATE mahcu_cuda)
    set_target_properties(mahcu_cuda_py PROPERTIES OUTPUT_NAME mahcu_cuda)
endif()
