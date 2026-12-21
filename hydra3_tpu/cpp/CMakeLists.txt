cmake_minimum_required(VERSION 3.28)
project(hydra3_tpu_host LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Safely disable CUDA and ThinLTO for portable fast C++23 linking across Clang & Colab/Kaggle GCC
set(MAHCU_ENABLE_CUDA OFF CACHE BOOL "" FORCE)
set(MAHCU_THIN_LTO OFF CACHE BOOL "" FORCE)
set(MAHCU_NATIVE ON CACHE BOOL "" FORCE)

set(MAHCU_TPU_NATIVE_FLAGS)
if(MAHCU_NATIVE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT APPLE)
    list(APPEND MAHCU_TPU_NATIVE_FLAGS -march=native -mtune=native)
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

add_executable(test_mahcu_tpu_host test_mahcu_tpu_host.cpp)
target_include_directories(test_mahcu_tpu_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_mahcu_tpu_host PRIVATE mahcu_rules pthread)
target_compile_options(test_mahcu_tpu_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} -Wall -Wextra -Werror)

add_executable(test_ext_mortal_host test_ext_mortal_host.cpp)
target_include_directories(test_ext_mortal_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ext_mortal_host PRIVATE mahcu_rules pthread)
target_compile_options(test_ext_mortal_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} -Wall -Wextra -Werror)

add_executable(test_ext_epsilon_host test_ext_epsilon_host.cpp)
target_include_directories(test_ext_epsilon_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ext_epsilon_host PRIVATE mahcu_rules pthread)
target_compile_options(test_ext_epsilon_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} -Wall -Wextra -Werror)

add_executable(test_belief_search_host test_belief_search_host.cpp)
target_include_directories(test_belief_search_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_belief_search_host PRIVATE mahcu_rules pthread)
target_compile_options(test_belief_search_host PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} -Wall -Wextra -Werror)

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
            nanobind_add_module(_mahcu_tpu_ext NB_STATIC mahcu_tpu_nb.cpp)
            target_include_directories(_mahcu_tpu_ext PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
            target_link_libraries(_mahcu_tpu_ext PRIVATE mahcu_rules pthread)
            target_compile_options(_mahcu_tpu_ext PRIVATE -O3 ${MAHCU_TPU_NATIVE_FLAGS} -Wall -Wextra -Werror)
            message(STATUS "Building _mahcu_tpu_ext with nanobind from ${NB_DIR}")
        else()
            message(STATUS "nanobind not installed in ${Python_EXECUTABLE}; skipping _mahcu_tpu_ext (test_mahcu_tpu_host will still build)")
        endif()
    endif()
endif()
