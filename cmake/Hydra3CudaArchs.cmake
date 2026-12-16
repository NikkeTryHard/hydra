include_guard(GLOBAL)

option(HYDRA3_WERROR "Treat C++ and CUDA host warnings as errors" ON)
option(HYDRA3_CUDA_LINEINFO "Emit CUDA line info for profiling" OFF)
option(
    HYDRA3_DEVICE_SANITIZE_MEMCHECK
    "Compile CUDA device code with -fdevice-sanitize=memcheck (CUDA 13.1+ cuCatch, use in separate build dir)"
    OFF
)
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

if(("120" IN_LIST HYDRA3_CUDA_ARCHS)
   AND NOT ("120a" IN_LIST HYDRA3_CUDA_ARCHS)
   AND NOT ("120a-real" IN_LIST HYDRA3_CUDA_ARCHS))
    set(HYDRA3_NEEDS_LEGACY_120A TRUE)
    list(APPEND HYDRA3_SPILL_REQUIRED_ARCHS "sm_120a")
endif()
if(("sm_90a" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS)
   AND NOT ("sm_90" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS))
    list(APPEND HYDRA3_SPILL_FORBID_ARCHS "sm_90")
endif()
if(("sm_120a" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS)
   AND NOT ("sm_120" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS))
    list(APPEND HYDRA3_SPILL_FORBID_ARCHS "sm_120")
endif()

list(REMOVE_DUPLICATES HYDRA3_EFFECTIVE_CUDA_ARCHS)
list(REMOVE_DUPLICATES HYDRA3_SPILL_REQUIRED_ARCHS)
list(REMOVE_DUPLICATES MAHCU_SPILL_REQUIRED_ARCHS)
list(REMOVE_DUPLICATES HYDRA3_SPILL_FORBID_ARCHS)

set(HYDRA3_CUDA_FLAGS
    --expt-relaxed-constexpr
    --threads=0
    $<$<NOT:$<CONFIG:Debug>>:-Xptxas=-O3>
    $<$<NOT:$<CONFIG:Debug>>:--split-compile=0>
    -Xcompiler=-Wall,-Wextra,-Wconversion,-Wsign-conversion,-Wshadow
)
if(HYDRA3_NEEDS_LEGACY_120A)
    list(APPEND HYDRA3_CUDA_FLAGS -gencode arch=compute_120a,code=sm_120a)
endif()
if(HYDRA3_WERROR)
    list(APPEND HYDRA3_CUDA_FLAGS -Xcompiler=-Werror)
endif()
if(HYDRA3_CUDA_LINEINFO)
    list(APPEND HYDRA3_CUDA_FLAGS --generate-line-info)
endif()
if(HYDRA3_DEVICE_SANITIZE_MEMCHECK)
    list(APPEND HYDRA3_CUDA_FLAGS -fdevice-sanitize=memcheck)
endif()
