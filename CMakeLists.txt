cmake_minimum_required(VERSION 3.28)
project(hydra3 VERSION 0.2.0 LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.2")
    set(CMAKE_CUDA_STANDARD 23)
else()
    set(CMAKE_CUDA_STANDARD 20)
endif()
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

option(HYDRA3_WERROR "Treat C++ and CUDA host warnings as errors" ON)
option(HYDRA3_ENABLE_BC_RUST "Link Rust hydra3_bc staticlib for MJAI streaming" ON)
option(HYDRA3_CUDA_LINEINFO "Emit CUDA line info for profiling" OFF)
option(MAHCU_THIN_LTO "Use ThinLTO for host release builds" ON)
option(MAHCU_NATIVE "Tune host release code for this machine" ON)
option(HYDRA3_HOST_ASAN "Enable ASan+UBSan on host C++ libraries and CPU unit tests" OFF)

set(HYDRA3_CUDA_ARCHS "120" CACHE STRING "CUDA architectures (e.g. 120, 80, 90a, 90a;120a)")
set(HYDRA3_EFFECTIVE_CUDA_ARCHS "")
set(HYDRA3_SPILL_REQUIRED_ARCHS "")
set(MAHCU_SPILL_REQUIRED_ARCHS "")
set(HYDRA3_SPILL_FORBID_ARCHS "")
set(HYDRA3_NEEDS_LEGACY_120A FALSE)
foreach(_arch IN LISTS HYDRA3_CUDA_ARCHS)
    if(_arch MATCHES "^(90a|100a|120a)$")
        list(APPEND HYDRA3_EFFECTIVE_CUDA_ARCHS "${_arch}-real")
        list(APPEND HYDRA3_SPILL_REQUIRED_ARCHS "sm_${_arch}")
        list(APPEND MAHCU_SPILL_REQUIRED_ARCHS "sm_${_arch}")
    elseif(_arch MATCHES "^(90a|100a|120a)-real$")
        string(REGEX REPLACE "-real$" "" _base "${_arch}")
        list(APPEND HYDRA3_EFFECTIVE_CUDA_ARCHS "${_arch}")
        list(APPEND HYDRA3_SPILL_REQUIRED_ARCHS "sm_${_base}")
        list(APPEND MAHCU_SPILL_REQUIRED_ARCHS "sm_${_base}")
    else()
        list(APPEND HYDRA3_EFFECTIVE_CUDA_ARCHS "${_arch}")
        string(REGEX REPLACE "-(real|virtual)$" "" _base "${_arch}")
        list(APPEND HYDRA3_SPILL_REQUIRED_ARCHS "sm_${_base}")
        list(APPEND MAHCU_SPILL_REQUIRED_ARCHS "sm_${_base}")
    endif()
endforeach()
if(("120" IN_LIST HYDRA3_CUDA_ARCHS) AND NOT ("120a" IN_LIST HYDRA3_CUDA_ARCHS) AND NOT ("120a-real" IN_LIST HYDRA3_CUDA_ARCHS))
    set(HYDRA3_NEEDS_LEGACY_120A TRUE)
    list(APPEND HYDRA3_SPILL_REQUIRED_ARCHS "sm_120a")
endif()
if(("sm_90a" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS) AND NOT ("sm_90" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS))
    list(APPEND HYDRA3_SPILL_FORBID_ARCHS "sm_90")
endif()
if(("sm_120a" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS) AND NOT ("sm_120" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS))
    list(APPEND HYDRA3_SPILL_FORBID_ARCHS "sm_120")
endif()
list(REMOVE_DUPLICATES HYDRA3_EFFECTIVE_CUDA_ARCHS)
list(REMOVE_DUPLICATES HYDRA3_SPILL_REQUIRED_ARCHS)
list(REMOVE_DUPLICATES MAHCU_SPILL_REQUIRED_ARCHS)
list(REMOVE_DUPLICATES HYDRA3_SPILL_FORBID_ARCHS)

find_program(HYDRA3_MOLD mold)
if(HYDRA3_MOLD)
    add_link_options(-fuse-ld=mold)
endif()
if(MAHCU_THIN_LTO)
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -flto=thin")
    set(CMAKE_EXE_LINKER_FLAGS_RELEASE "${CMAKE_EXE_LINKER_FLAGS_RELEASE} -flto=thin")
    set(CMAKE_SHARED_LINKER_FLAGS_RELEASE "${CMAKE_SHARED_LINKER_FLAGS_RELEASE} -flto=thin")
endif()
if(MAHCU_NATIVE)
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -march=native")
endif()
find_program(HYDRA3_CCACHE ccache)
find_program(HYDRA3_ENV env)
if(HYDRA3_CCACHE AND HYDRA3_ENV)
    set(HYDRA3_CCACHE_LAUNCHER
        ${HYDRA3_ENV}
        "CCACHE_BASEDIR=${CMAKE_SOURCE_DIR}"
        "CCACHE_NOHASHDIR=1"
        "CCACHE_COMPRESS=1"
        "CCACHE_ABSSTDERR=1"
        "CCACHE_MAXSIZE=30G"
        ${HYDRA3_CCACHE}
    )
    set(CMAKE_CXX_COMPILER_LAUNCHER ${HYDRA3_CCACHE_LAUNCHER})
    set(CMAKE_CUDA_COMPILER_LAUNCHER ${HYDRA3_CCACHE_LAUNCHER})
elseif(HYDRA3_CCACHE)
    set(CMAKE_CXX_COMPILER_LAUNCHER ${HYDRA3_CCACHE})
    set(CMAKE_CUDA_COMPILER_LAUNCHER ${HYDRA3_CCACHE})
endif()

# Propagate MahCu defaults cleanly before entering mahcu/
set(MAHCU_ENABLE_CUDA ON CACHE BOOL "" FORCE)
set(MAHCU_WERROR ${HYDRA3_WERROR} CACHE BOOL "" FORCE)

enable_testing()
add_subdirectory(mahcu)
if(HYDRA3_HOST_ASAN)
    if(TARGET mahcu_rules)
        target_compile_options(mahcu_rules PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer>"
        )
    endif()
    if(TARGET mahcu_selftest)
        target_compile_options(mahcu_selftest PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer>"
        )
        target_link_options(mahcu_selftest PRIVATE
            -fsanitize=address,undefined
            -fno-omit-frame-pointer
        )
    endif()
endif()
add_subdirectory(hydra3_cpp)
