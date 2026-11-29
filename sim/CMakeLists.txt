cmake_minimum_required(VERSION 3.28)
project(h3sim VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Local toolchain defaults: mold for every link and ccache for C/C++/CUDA
# compiles. Both are optional so the project still configures on a plain box.
find_program(H3SIM_MOLD mold)
if(H3SIM_MOLD)
    add_link_options(-fuse-ld=mold)
endif()
find_program(H3SIM_CCACHE ccache)
if(H3SIM_CCACHE)
    set(CMAKE_CXX_COMPILER_LAUNCHER ${H3SIM_CCACHE})
    set(CMAKE_CUDA_COMPILER_LAUNCHER ${H3SIM_CCACHE})
endif()

option(H3SIM_ENABLE_CUDA "Build the CUDA batch kernel" OFF)
option(H3SIM_WERROR "Treat compiler warnings as errors" OFF)
option(H3SIM_TIDY "Run clang-tidy as part of the build" OFF)
option(H3SIM_BUILD_PYTHON "Build the pybind11 module" OFF)

add_library(h3sim_rules STATIC
    src/tables.cpp
    src/engine.cpp
)
target_include_directories(h3sim_rules PUBLIC include)
target_compile_features(h3sim_rules PUBLIC cxx_std_20)

set(H3SIM_WARNINGS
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
target_compile_options(h3sim_rules PRIVATE ${H3SIM_WARNINGS})
if(H3SIM_WERROR)
    target_compile_options(h3sim_rules PRIVATE -Werror)
endif()

if(H3SIM_TIDY)
    find_program(H3SIM_CLANG_TIDY clang-tidy)
    if(NOT H3SIM_CLANG_TIDY)
        message(FATAL_ERROR "H3SIM_TIDY is ON but clang-tidy was not found")
    endif()
    set_target_properties(h3sim_rules PROPERTIES CXX_CLANG_TIDY "${H3SIM_CLANG_TIDY}")
endif()

add_executable(h3sim_selftest tests/test_core.cpp)
target_link_libraries(h3sim_selftest PRIVATE h3sim_rules)
target_compile_options(h3sim_selftest PRIVATE ${H3SIM_WARNINGS})

add_executable(h3sim_cpu_bench tools/bench_cpu.cpp)
target_link_libraries(h3sim_cpu_bench PRIVATE h3sim_rules)
target_compile_options(h3sim_cpu_bench PRIVATE ${H3SIM_WARNINGS})

enable_testing()
add_test(NAME h3sim_selftest COMMAND h3sim_selftest ${CMAKE_CURRENT_SOURCE_DIR}/assets)

if(H3SIM_BUILD_PYTHON)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(h3sim_core src/bindings.cpp)
    target_link_libraries(h3sim_core PRIVATE h3sim_rules)
    target_compile_options(h3sim_core PRIVATE -Wall -Wextra -Wshadow)
endif()

find_program(H3SIM_CPPCHECK cppcheck)
if(H3SIM_CPPCHECK)
    add_custom_target(cppcheck
        COMMAND ${H3SIM_CPPCHECK}
            --enable=warning,performance,portability
            --std=c++20
            --error-exitcode=1
            --inline-suppr
            --quiet
            -I ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/tests
        COMMENT "cppcheck (warnings, performance, portability)"
        VERBATIM
    )
endif()

if(H3SIM_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_subdirectory(cuda)
endif()
