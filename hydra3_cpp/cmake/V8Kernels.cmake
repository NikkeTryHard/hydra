add_library(hydra3_shared_kernels STATIC
    cuda/shared/v8_smolgen.cu
    cuda/shared/v8_cd1_bregman_fwd.cu
    cuda/shared/v8_cd1_schur_bwd.cu
    cuda/shared/v8_simbav2_hlgauss.cu
    cuda/shared/v8_opt_muon_cautious.cu
    cuda/shared/v8_opt_gradnorm.cu
)
target_include_directories(hydra3_shared_kernels PUBLIC include PRIVATE cuda)
target_compile_features(hydra3_shared_kernels PUBLIC cxx_std_20)
target_link_libraries(hydra3_shared_kernels PUBLIC
    hydra3_host
    mahcu_cuda
    CUDA::cudart
    CUDA::cublasLt
    CUDA::cuda_driver
)
set_target_properties(hydra3_shared_kernels PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_shared_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

add_library(hydra3_v8_kernels STATIC
    legacy/cuda/v8_proto/v8_smoldiff_fwd.cu
    legacy/cuda/v8_proto/v8_smoldiff_bwd.cu
    legacy/cuda/v8_proto/v8_block_attnres.cu
    legacy/cuda/v8_proto/v8_swiglu_quant_moe.cu
    legacy/cuda/v8_proto/v8_mxfp8_fwd_dx_sm120a.cu
    legacy/cuda/v8_proto/v8_mxfp8_dw_sm120a.cu
    legacy/cuda/v8_proto/v8_fp8_wgmma_fwd_dx_sm90a.cu
    legacy/cuda/v8_proto/v8_fp8_wgmma_dw_sm90a.cu
    legacy/cuda/v8_proto/v8_mbgfn_sample.cu
    legacy/cuda/v8_proto/v8_warp_slab_search.cu
    legacy/cuda/v8_proto/v8_sh_opmmd_mi.cu
    legacy/cuda/v8_proto/v8_belief_heads_b1_b4.cu
    legacy/cuda/v8_proto/v8_jackknife_snr_rl.cu
)
target_include_directories(hydra3_v8_kernels PUBLIC include PRIVATE cuda legacy/cuda)
target_compile_features(hydra3_v8_kernels PUBLIC cxx_std_20)
target_link_libraries(hydra3_v8_kernels PUBLIC
    hydra3_host
    hydra3_shared_kernels
    mahcu_cuda
    CUDA::cudart
    CUDA::cublasLt
    CUDA::cuda_driver
)
set_target_properties(hydra3_v8_kernels PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_v8_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
