cmake_minimum_required(VERSION 3.28)
project(mahcu VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# C++23 headers can trigger standard-library module scans that this project
# never consumes. Disable scanning; it only adds Ninja dyndep work.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
if(NOT CMAKE_CXX_FLAGS_DEBUG MATCHES "-O0")
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -O0 -g3")
endif()
if(NOT CMAKE_CXX_FLAGS_RELEASE MATCHES "-O3")
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -DNDEBUG")
endif()

# Local toolchain defaults: mold for every link and ccache for C/C++/CUDA
# compiles. Both are optional so the project still configures on a plain box.
find_program(MAHCU_MOLD mold)
if(MAHCU_MOLD)
    add_link_options(-fuse-ld=mold)
endif()
option(MAHCU_THIN_LTO "Use ThinLTO for host release builds" ON)
option(MAHCU_NATIVE "Tune host release code for this machine" ON)
if(MAHCU_THIN_LTO)
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -flto=thin")
    set(CMAKE_EXE_LINKER_FLAGS_RELEASE "${CMAKE_EXE_LINKER_FLAGS_RELEASE} -flto=thin")
    set(CMAKE_SHARED_LINKER_FLAGS_RELEASE "${CMAKE_SHARED_LINKER_FLAGS_RELEASE} -flto=thin")
endif()
if(MAHCU_NATIVE)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
        if(NOT CMAKE_CXX_FLAGS_RELEASE MATCHES "-mcpu=")
            set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -mcpu=native -mtune=native")
        endif()
    else()
        if(NOT CMAKE_CXX_FLAGS_RELEASE MATCHES "-march=native")
            set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -march=native")
        endif()
    endif()
endif()
find_program(MAHCU_CCACHE ccache)
find_program(MAHCU_ENV env)
if(MAHCU_CCACHE AND MAHCU_ENV)
    set(MAHCU_CCACHE_LAUNCHER
        ${MAHCU_ENV}
        "CCACHE_BASEDIR=${CMAKE_SOURCE_DIR}"
        "CCACHE_NOHASHDIR=1"
        "CCACHE_SLOPPINESS=pch_defines,time_macros,include_file_mtime,include_file_ctime"
        "CCACHE_COMPRESS=1"
        "CCACHE_COMPRESSLEVEL=1"
        "CCACHE_ABSSTDERR=1"
        "CCACHE_MAXSIZE=30G"
        ${MAHCU_CCACHE}
    )
    if(NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER OR "${CMAKE_CXX_COMPILER_LAUNCHER}" STREQUAL "")
        set(CMAKE_CXX_COMPILER_LAUNCHER ${MAHCU_CCACHE_LAUNCHER})
    endif()
    if(NOT DEFINED CMAKE_CUDA_COMPILER_LAUNCHER OR "${CMAKE_CUDA_COMPILER_LAUNCHER}" STREQUAL "")
        set(CMAKE_CUDA_COMPILER_LAUNCHER ${MAHCU_CCACHE_LAUNCHER})
    endif()
elseif(MAHCU_CCACHE)
    if(NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER OR "${CMAKE_CXX_COMPILER_LAUNCHER}" STREQUAL "")
        set(CMAKE_CXX_COMPILER_LAUNCHER ${MAHCU_CCACHE})
    endif()
    if(NOT DEFINED CMAKE_CUDA_COMPILER_LAUNCHER OR "${CMAKE_CUDA_COMPILER_LAUNCHER}" STREQUAL "")
        set(CMAKE_CUDA_COMPILER_LAUNCHER ${MAHCU_CCACHE})
    endif()
endif()

option(MAHCU_ENABLE_CUDA "Build the CUDA batch kernel" ON)
option(MAHCU_WERROR "Treat compiler warnings as errors" ON)
option(MAHCU_TIDY "Run clang-tidy as part of the build" OFF)
option(MAHCU_BUILD_PYTHON "Build the pybind11 module" OFF)

add_library(mahcu_rules STATIC
    src/tables.cpp
    src/engine.cpp
)
target_include_directories(mahcu_rules PUBLIC include)
target_compile_features(mahcu_rules PUBLIC cxx_std_20)

set(MAHCU_WARNINGS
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
target_compile_options(mahcu_rules PRIVATE ${MAHCU_WARNINGS})
if(MAHCU_WERROR)
    target_compile_options(mahcu_rules PRIVATE -Werror)
endif()

if(MAHCU_TIDY)
    find_program(MAHCU_CLANG_TIDY clang-tidy)
    if(NOT MAHCU_CLANG_TIDY)
        message(FATAL_ERROR "MAHCU_TIDY is ON but clang-tidy was not found")
    endif()
    set_target_properties(mahcu_rules PROPERTIES CXX_CLANG_TIDY "${MAHCU_CLANG_TIDY}")
endif()

add_executable(mahcu_selftest
    tests/test_core_main.cpp
    tests/test_core_basics.cpp
    tests/test_core_rulesets.cpp
    tests/test_core_wire_contracts.cpp
    tests/test_core_stage2b_offer.cpp
    tests/test_core_stage2b_plus.cpp
)
target_link_libraries(mahcu_selftest PRIVATE mahcu_rules)
target_compile_options(mahcu_selftest PRIVATE ${MAHCU_WARNINGS})
if(MAHCU_WERROR)
    target_compile_options(mahcu_selftest PRIVATE -Werror)
endif()

add_executable(mahcu_cpu_bench tools/bench_cpu.cpp)
target_link_libraries(mahcu_cpu_bench PRIVATE mahcu_rules)
target_compile_options(mahcu_cpu_bench PRIVATE ${MAHCU_WARNINGS})
if(MAHCU_WERROR)
    target_compile_options(mahcu_cpu_bench PRIVATE -Werror)
endif()

enable_testing()
add_test(NAME mahcu_selftest COMMAND mahcu_selftest ${CMAKE_CURRENT_SOURCE_DIR}/assets)
set_tests_properties(mahcu_selftest PROPERTIES LABELS "cpu;mahcu")

if(MAHCU_BUILD_PYTHON)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(mahcu_core src/bindings.cpp)
    target_link_libraries(mahcu_core PRIVATE mahcu_rules)
    target_compile_options(mahcu_core PRIVATE -Wall -Wextra -Wshadow)
    if(MAHCU_WERROR)
        target_compile_options(mahcu_core PRIVATE -Werror)
    endif()
endif()

find_program(MAHCU_CPPCHECK cppcheck)
if(MAHCU_CPPCHECK)
    include(ProcessorCount)
    ProcessorCount(MAHCU_NPROC)
    if(NOT MAHCU_NPROC OR MAHCU_NPROC EQUAL 0)
        set(MAHCU_NPROC 8)
    endif()
    set(MAHCU_CPPCHECK_CACHE "${CMAKE_BINARY_DIR}/cppcheck_cache/mahcu")
    file(MAKE_DIRECTORY "${MAHCU_CPPCHECK_CACHE}")
    add_custom_target(cppcheck
        COMMAND ${MAHCU_CPPCHECK}
            -j ${MAHCU_NPROC}
            --cppcheck-build-dir=${MAHCU_CPPCHECK_CACHE}
            --enable=warning,performance,portability,style
            --inconclusive
            --check-level=normal
            --suppress=shadowFunction
            --suppress=useStlAlgorithm
            --std=c++23
            --error-exitcode=1
            --inline-suppr
            --quiet
            -I ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/tests
        COMMENT "cppcheck on mahcu (${MAHCU_NPROC} jobs, cached)"
        VERBATIM
    )
endif()

if(MAHCU_ENABLE_CUDA)
    enable_language(CUDA)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.2")
        set(CMAKE_CUDA_STANDARD 23)
    else()
        set(CMAKE_CUDA_STANDARD 20)
    endif()
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_subdirectory(cuda)
endif()
