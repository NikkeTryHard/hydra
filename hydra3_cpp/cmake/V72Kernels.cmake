add_library(hydra3_v72_kernels STATIC
    cuda/v72/common/event_gru.cu
    cuda/v72/common/event_gru_bwd.cu
    cuda/v72/common/all_actions_qpriv.cu
    cuda/v72/common/opt_muon_v72.cu
    cuda/v72/common/attn_g1_graph_tc.cu
    cuda/v72/common/v72_block_ops.cu
    cuda/v72/common/v72_attnres_qk.cu
    cuda/v72/common/v72_heads.cu
    cuda/v72/common/v72_rl_ops.cu
    cuda/v72/common/v72_bnet.cu
    cuda/v72/arch/sm120/v72_sm120_dispatch.cu
    cuda/v72/arch/sm120/v72_sm120_gemm.cu
    cuda/v72/arch/sm120/v72_sm120_attn_graph.cu
    cuda/v72/arch/sm120/v72_sm120_block_ops.cu
    cuda/v72/arch/sm120/v72_sm120_event_gru.cu
    cuda/v72/arch/sm120/v72_sm120_heads.cu
    cuda/v72/arch/sm120/v72_sm120_rl_pack.cu
    cuda/v72/arch/gh200/v72_gh200_dispatch.cu
    cuda/v72/arch/gh200/v72_gh200_gemm.cu
    cuda/v72/arch/gh200/v72_gh200_attn_graph.cu
    cuda/v72/arch/gh200/v72_gh200_block_ops.cu
    cuda/v72/arch/gh200/v72_gh200_event_gru.cu
    cuda/v72/arch/gh200/v72_gh200_heads.cu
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
)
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
