set(CMAKE_CUDA_STANDARD 23)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 120)
find_package(CUDAToolkit REQUIRED)

add_library(h3sim_cuda STATIC batch.cu observe.cu packet.cu fast_hot.cu fast_yaku.cu fast_cold.cu
    fast_reset.cu fast_kan.cu)
target_include_directories(h3sim_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../include)
target_link_libraries(h3sim_cuda PUBLIC h3sim_rules CUDA::cudart)
set_target_properties(h3sim_cuda PROPERTIES
    CUDA_ARCHITECTURES 120
    POSITION_INDEPENDENT_CODE ON
)
# Device code stays with nvcc and the packet encoder is a separate CUDA TU.
# Line info is opt-in because it slows every nvcc invocation and has no runtime
# benefit.
option(H3SIM_CUDA_LINEINFO "Emit CUDA line information for source-level profiling" OFF)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    target_compile_options(h3sim_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --threads=0
                                 $<$<NOT:$<CONFIG:Debug>>:-Xptxas=-O3>
                                 $<$<NOT:$<CONFIG:Debug>>:--split-compile=0>
                                 -Xcompiler=-Wall,-Wextra,-Wconversion,-Wsign-conversion,-Wshadow>
    )
    if(H3SIM_WERROR)
        target_compile_options(h3sim_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>)
    endif()
elseif(CMAKE_CUDA_COMPILER_ID MATCHES "Clang")
    target_compile_options(h3sim_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Wno-unknown-cuda-version -Wall -Wextra -Wconversion -Wsign-conversion
                                 -Wshadow>
    )
    if(H3SIM_WERROR)
        target_compile_options(h3sim_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Werror>)
    endif()
endif()
if(H3SIM_CUDA_LINEINFO)
    target_compile_options(h3sim_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)
endif()

add_executable(h3sim_cuda_bench bench.cpp)
target_link_libraries(h3sim_cuda_bench PRIVATE h3sim_cuda)

add_executable(h3sim_cuda_parity parity.cpp)
target_link_libraries(h3sim_cuda_parity PRIVATE h3sim_cuda)
target_compile_options(h3sim_cuda_parity PRIVATE -Wall -Wextra -Wshadow -Wconversion)

if(H3SIM_BUILD_PYTHON)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(h3sim_cuda_py bindings.cpp)
    target_link_libraries(h3sim_cuda_py PRIVATE h3sim_cuda)
    set_target_properties(h3sim_cuda_py PROPERTIES OUTPUT_NAME h3sim_cuda)
endif()
