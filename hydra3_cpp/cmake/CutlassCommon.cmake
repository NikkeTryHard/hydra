include_guard(GLOBAL)

# Shared CUTLASS v4.9.0 header extraction and sm_90a-real CUDA flag setup
# consumed by both V71Kernels.cmake (H100 FFN EVT) and V72Kernels.cmake (GH200 SwiGLU EVT).
set(HYDRA3_CUTLASS_INCLUDE_DIR "" CACHE PATH "Optional path to CUTLASS include/ directory for sm_90a EVT")
if("${HYDRA3_CUTLASS_INCLUDE_DIR}" STREQUAL "" AND ("sm_90a" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS))
    set(_hydra3_cutlass_tar "${CMAKE_SOURCE_DIR}/vendor/cutlass-v4.9.0-headers.tar.xz")
    set(_hydra3_cutlass_deps "${CMAKE_BINARY_DIR}/_deps")
    set(_hydra3_cutlass_inc "${_hydra3_cutlass_deps}/cutlass-v4.9.0/include")
    if(EXISTS "${_hydra3_cutlass_tar}")
        if(NOT EXISTS "${_hydra3_cutlass_inc}/cutlass/cutlass.h")
            file(MAKE_DIRECTORY "${_hydra3_cutlass_deps}")
            execute_process(
                COMMAND ${CMAKE_COMMAND} -E tar xf "${_hydra3_cutlass_tar}"
                WORKING_DIRECTORY "${_hydra3_cutlass_deps}"
                RESULT_VARIABLE _hydra3_cutlass_tar_rc
            )
            if(NOT _hydra3_cutlass_tar_rc EQUAL 0)
                message(FATAL_ERROR "Failed to extract ${_hydra3_cutlass_tar} (exit ${_hydra3_cutlass_tar_rc})")
            endif()
        endif()
        set(HYDRA3_CUTLASS_INCLUDE_DIR "${_hydra3_cutlass_inc}")
    endif()
endif()

set(HYDRA3_CUTLASS_SM90A_AVAILABLE FALSE)
set(HYDRA3_CUTLASS_SM90A_CUDA_FLAGS ${HYDRA3_CUDA_FLAGS})
if(("sm_90a" IN_LIST HYDRA3_SPILL_REQUIRED_ARCHS) AND EXISTS "${HYDRA3_CUTLASS_INCLUDE_DIR}/cutlass/cutlass.h")
    set(HYDRA3_CUTLASS_SM90A_AVAILABLE TRUE)
    list(FIND HYDRA3_CUTLASS_SM90A_CUDA_FLAGS "arch=compute_120a,code=sm_120a" _hydra3_120a_idx)
    if(NOT _hydra3_120a_idx EQUAL -1)
        list(REMOVE_AT HYDRA3_CUTLASS_SM90A_CUDA_FLAGS ${_hydra3_120a_idx})
        if(_hydra3_120a_idx GREATER 0)
            math(EXPR _hydra3_120a_prev "${_hydra3_120a_idx} - 1")
            list(GET HYDRA3_CUTLASS_SM90A_CUDA_FLAGS ${_hydra3_120a_prev} _hydra3_prev_tok)
            if("${_hydra3_prev_tok}" STREQUAL "-gencode")
                list(REMOVE_AT HYDRA3_CUTLASS_SM90A_CUDA_FLAGS ${_hydra3_120a_prev})
            endif()
        endif()
    endif()
endif()
