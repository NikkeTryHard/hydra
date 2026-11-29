set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 120)
find_package(CUDAToolkit REQUIRED)

add_library(h3sim_cuda STATIC batch.cu packet.cu)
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
target_compile_options(h3sim_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xptxas=-O3 --threads=0 --split-compile=0>
)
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
