# Isolated 100% GPU external opponent adapters directly on mahcu::CudaBatch
# (Mortal v4 `0308` + clean-room Epsilon-Prism v760 `epsilon-prism-v2`).
add_library(hydra3_ext_kernels STATIC
    cuda/ext/mortal_v4_net.cu
    cuda/ext/mortal_v4_obs.cu
    cuda/ext/mortal_v4_sp.cu
    cuda/ext/mortal_v4_engine.cu
    cuda/ext/epsilon_prism_net_kernels.cu
    cuda/ext/epsilon_prism_net_critic_kernels.cu
    cuda/ext/epsilon_prism_net_forward.cu
    cuda/ext/epsilon_prism_net.cu
    cuda/ext/epsilon_prism_obs.cu
    cuda/ext/epsilon_prism_obs_parse.cu
    cuda/ext/epsilon_prism_trans.cu
    cuda/ext/epsilon_prism_engine.cu
    cuda/ext/mortal_net_ca_kernels.cu
    cuda/ext/mortal_net_head_kernels.cu
    cuda/ext/mortal_net_stem_kernels.cu
    cuda/ext/mortal_sp_hopper_build.cu
    cuda/ext/mortal_sp_hopper_worker.cu
    cuda/ext/mortal_sp_prep.cu
    cuda/ext/mortal_sp_worker.cu
)
target_include_directories(hydra3_ext_kernels
    PUBLIC include
    PRIVATE cuda "${CMAKE_SOURCE_DIR}/mahcu/cuda"
)
target_compile_features(hydra3_ext_kernels PUBLIC cxx_std_20)
target_link_libraries(hydra3_ext_kernels PUBLIC
    hydra3_host
    mahcu_cuda
    CUDA::cudart
    CUDA::cublas
)
set_target_properties(hydra3_ext_kernels PROPERTIES CUDA_ARCHITECTURES "${HYDRA3_EFFECTIVE_CUDA_ARCHS}")
target_compile_options(hydra3_ext_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)
