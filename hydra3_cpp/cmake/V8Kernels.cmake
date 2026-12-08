add_library(hydra3_v8_kernels STATIC
    cuda/v8/v8_smolgen.cu
    cuda/v8/v8_smoldiff_fwd.cu
    cuda/v8/v8_smoldiff_bwd.cu
    cuda/v8/v8_block_attnres.cu
    cuda/v8/v8_swiglu_quant_moe.cu
    cuda/v8/v8_mxfp8_fwd_dx_sm120a.cu
    cuda/v8/v8_mxfp8_dw_sm120a.cu
    cuda/v8/v8_fp8_wgmma_fwd_dx_sm90a.cu
    cuda/v8/v8_fp8_wgmma_dw_sm90a.cu
    cuda/v8/v8_cd1_bregman_fwd.cu
    cuda/v8/v8_cd1_schur_bwd.cu
    cuda/v8/v8_mbgfn_sample.cu
    cuda/v8/v8_warp_slab_search.cu
    cuda/v8/v8_sh_opmmd_mi.cu
    cuda/v8/v8_simbav2_hlgauss.cu
    cuda/v8/v8_belief_heads_b1_b4.cu
    cuda/v8/v8_opt_muon_cautious.cu
    cuda/v8/v8_jackknife_snr_rl.cu
)
target_include_directories(hydra3_v8_kernels PUBLIC include PRIVATE cuda)
target_compile_features(hydra3_v8_kernels PUBLIC cxx_std_20)
target_link_libraries(hydra3_v8_kernels PUBLIC
    hydra3_host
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
