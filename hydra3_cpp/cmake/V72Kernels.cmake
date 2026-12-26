include(${CMAKE_CURRENT_LIST_DIR}/CutlassCommon.cmake)

# Isolated Hopper sm_90a CUTLASS v4.9.0 SwiGLU EVT + Ping-Pong Persistent WGMMA + PDL target.
add_library(hydra3_v72_cutlass_sm90a STATIC
    cuda/v72/arch/gh200/evt/v72_gh200_swiglu_evt.cu
)
target_compile_features(hydra3_v72_cutlass_sm90a PUBLIC cxx_std_20)
target_include_directories(hydra3_v72_cutlass_sm90a PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/cuda"
)
target_link_libraries(hydra3_v72_cutlass_sm90a PRIVATE
    CUDA::cudart
    CUDA::cuda_driver
)
if(HYDRA3_CUTLASS_SM90A_AVAILABLE)
    set_target_properties(hydra3_v72_cutlass_sm90a PROPERTIES
        CUDA_ARCHITECTURES "90a-real"
        CUDA_SEPARABLE_COMPILATION OFF
    )
    target_include_directories(hydra3_v72_cutlass_sm90a SYSTEM PRIVATE "${HYDRA3_CUTLASS_INCLUDE_DIR}")
    target_compile_definitions(hydra3_v72_cutlass_sm90a PRIVATE HYDRA3_ENABLE_GH200_CUTLASS_EVT=1)
    target_compile_options(hydra3_v72_cutlass_sm90a PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
        $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUTLASS_SM90A_CUDA_FLAGS}>
    )
else()
    set_target_properties(hydra3_v72_cutlass_sm90a PROPERTIES
        CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}"
        CUDA_SEPARABLE_COMPILATION OFF
    )
    target_compile_definitions(hydra3_v72_cutlass_sm90a PRIVATE HYDRA3_ENABLE_GH200_CUTLASS_EVT=0)
    target_compile_options(hydra3_v72_cutlass_sm90a PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
        $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
    )
endif()

add_library(hydra3_v72_kernels STATIC
    cuda/v72/common/event_gru.cu
    cuda/v72/common/event_gru_bwd.cu
    cuda/v72/common/all_actions_qpriv.cu
    cuda/v72/common/opt_muon_v72.cu
    cuda/v72/common/attn_g1_graph_tc.cu
    cuda/v72/common/v72_block_ops.cu
    cuda/v72/common/v72_attnres_qk.cu
    cuda/v72/common/v72_heads.cu
    cuda/v72/common/v72_heads_edit.cu
    cuda/v72/common/v72_rl_ops.cu
    cuda/v72/common/v74_deferred_ops.cu
    cuda/v72/common/v72_bnet.cu
    cuda/v72/arch/sm120/v72_sm120_dispatch.cu
    cuda/v72/arch/sm120/v72_sm120_gemm.cu
    cuda/v72/arch/sm120/v72_sm120_attn_graph.cu
    cuda/v72/arch/sm120/v72_sm120_block_ops.cu
    cuda/v72/arch/sm120/v72_sm120_event_gru.cu
    cuda/v72/arch/sm120/v72_sm120_event_gru_bwd.cu
    cuda/v72/arch/sm120/v72_sm120_heads.cu
    cuda/v72/arch/sm120/v72_sm120_rl_pack.cu
    cuda/v72/arch/gh200/v72_gh200_dispatch.cu
    cuda/v72/arch/gh200/v72_gh200_gemm.cu
    cuda/v72/arch/gh200/v72_gh200_attn_graph.cu
    cuda/v72/arch/gh200/v72_gh200_block_ops.cu
    cuda/v72/arch/gh200/v72_gh200_event_gru.cu
    cuda/v72/arch/gh200/v72_gh200_event_gru_bwd.cu
    cuda/v72/arch/gh200/v72_gh200_heads.cu
    cuda/v72/arch/gh200/v72_gh200_heads_edit.cu
    cuda/v72/arch/gh200/v72_gh200_rl_pack.cu
    cuda/v72/runtime/v72_gpu_target.cu
    cuda/v72/runtime/v72_model_params.cu
    cuda/v72/runtime/v72_model_fwd.cu
    cuda/v72/runtime/v72_model_bwd.cu
    cuda/v72/runtime/v72_rl_trainer.cu
    cuda/v72/runtime/v72_bnet_trainer.cu
    cuda/v72/runtime/v72_search.cu
    cuda/v72/runtime/v72_search_r34.cu
    cuda/v72/runtime/v72_ponder.cu
)
target_include_directories(hydra3_v72_kernels PUBLIC include PRIVATE cuda)
target_compile_features(hydra3_v72_kernels PUBLIC cxx_std_20)
target_link_libraries(hydra3_v72_kernels PUBLIC
    hydra3_host
    hydra3_v8_kernels
    hydra3_v72_cutlass_sm90a
    mahcu_cuda
    CUDA::cudart
    CUDA::cublas
)
set_target_properties(hydra3_v72_kernels PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v72_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

add_library(hydra3_v72_distill STATIC
    cuda/v72/runtime/v72_distill_trainer.cu
    cuda/v72/runtime/v72_eval.cu
    src/v72_eval_stats.cpp
    src/v72_eval_stats_aivat.cpp
)
# Keep pure .cpp members of hydra3_v72_distill as native ELF when ThinLTO is enabled so mold
# resolves symbols referenced from nvcc ELF v72_eval.cu.o inside the same archive.
if(MAHCU_THIN_LTO)
    set_source_files_properties(
        src/v72_eval_stats.cpp
        src/v72_eval_stats_aivat.cpp
        PROPERTIES COMPILE_OPTIONS "-fno-lto"
    )
endif()
target_include_directories(hydra3_v72_distill PUBLIC include PRIVATE cuda "${CMAKE_SOURCE_DIR}/mahcu/cuda")
target_compile_features(hydra3_v72_distill PUBLIC cxx_std_20)
target_link_libraries(hydra3_v72_distill PUBLIC
    hydra3_v72_kernels
    hydra3_v71_kernels
    hydra3_ext_kernels
    hydra3_nn
    mahcu_cuda
    CUDA::cudart
)
set_target_properties(hydra3_v72_distill PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v72_distill PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

add_library(hydra3_v72_ddp STATIC
    cuda/v72/runtime/v72_ddp.cu
)
target_include_directories(hydra3_v72_ddp PUBLIC include PRIVATE cuda "${CMAKE_SOURCE_DIR}/mahcu/cuda")
target_compile_features(hydra3_v72_ddp PUBLIC cxx_std_20)
target_link_libraries(hydra3_v72_ddp PUBLIC
    hydra3_v72_distill
    hydra3_nn
)
set_target_properties(hydra3_v72_ddp PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v72_ddp PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

add_library(hydra3_v72_bc STATIC
    src/v72_bc_state_bridge.cpp
    cuda/v72/runtime/v72_bc_trainer.cu
)
# Keep pure .cpp members of hydra3_v72_bc as native ELF when ThinLTO is enabled so mold
# resolves symbols referenced from nvcc ELF v72_bc_trainer.cu.o inside the same archive.
if(MAHCU_THIN_LTO)
    set_source_files_properties(
        src/v72_bc_state_bridge.cpp
        PROPERTIES COMPILE_OPTIONS "-fno-lto"
    )
endif()
target_include_directories(hydra3_v72_bc PUBLIC include PRIVATE cuda src "${CMAKE_SOURCE_DIR}/mahcu/cuda")
target_compile_features(hydra3_v72_bc PUBLIC cxx_std_20)
target_link_libraries(hydra3_v72_bc PUBLIC
    hydra3_v72_kernels
    hydra3_v71_kernels
    hydra3_nn
    mahcu_cuda
    CUDA::cudart
)
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3_v72_bc PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3_v72_bc PUBLIC hydra3_bc_rust m ${CMAKE_DL_LIBS})
endif()
set_target_properties(hydra3_v72_bc PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v72_bc PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
