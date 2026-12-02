find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(HYDRA3_CXX_WARNINGS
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
if(HYDRA3_WERROR)
    list(APPEND HYDRA3_CXX_WARNINGS -Werror)
endif()

set(HYDRA3_CUDA_FLAGS
    --expt-relaxed-constexpr
    --threads=0
    -gencode arch=compute_120a,code=sm_120a
    $<$<NOT:$<CONFIG:Debug>>:-Xptxas=-O3>
    $<$<NOT:$<CONFIG:Debug>>:--split-compile=0>
    -Xcompiler=-Wall,-Wextra,-Wconversion,-Wsign-conversion,-Wshadow
)
if(HYDRA3_WERROR)
    list(APPEND HYDRA3_CUDA_FLAGS -Xcompiler=-Werror)
endif()
if(HYDRA3_CUDA_LINEINFO)
    list(APPEND HYDRA3_CUDA_FLAGS --generate-line-info)
endif()

set(HYDRA3_BC_STATICLIB "${CMAKE_SOURCE_DIR}/native/bc/target/release/libhydra3_bc.a")
if(HYDRA3_ENABLE_BC_RUST AND EXISTS "${HYDRA3_BC_STATICLIB}")
    add_library(hydra3_bc_rust STATIC IMPORTED GLOBAL)
    set_target_properties(hydra3_bc_rust PROPERTIES
        IMPORTED_LOCATION "${HYDRA3_BC_STATICLIB}"
    )
    set(HYDRA3_HAS_BC_RUST_LIB TRUE)
else()
    set(HYDRA3_HAS_BC_RUST_LIB FALSE)
endif()

add_library(hydra3_host STATIC
    src/seed.cpp
    src/io_safetensors.cpp
    src/io_corpus.cpp
    src/telemetry.cpp
)
target_include_directories(hydra3_host PUBLIC include)
target_compile_features(hydra3_host PUBLIC cxx_std_23)
target_link_libraries(hydra3_host PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
target_compile_options(hydra3_host PRIVATE ${HYDRA3_CXX_WARNINGS})

add_library(hydra3_nn STATIC
    cuda/cublas_ctx.cu
    cuda/layernorm.cu
    cuda/attn.cu
    cuda/scorer_edit.cu
    cuda/loss_opt.cu
    cuda/model_graph.cu
    cuda/trainer_graph.cu
    cuda/io_corpus_gpu.cu
    src/checkpoint.cpp
    src/evaluator.cpp
)
target_include_directories(hydra3_nn PUBLIC include)
target_link_libraries(hydra3_nn PUBLIC hydra3_host mahcu_cuda CUDA::cudart CUDA::cublasLt)
set_target_properties(hydra3_nn PROPERTIES CUDA_ARCHITECTURES 120)
target_compile_options(hydra3_nn PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${HYDRA3_CXX_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>
)

add_executable(hydra3 src/cli.cpp)
target_link_libraries(hydra3 PRIVATE hydra3_nn)
target_compile_options(hydra3 PRIVATE ${HYDRA3_CXX_WARNINGS})
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3 PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3 PRIVATE hydra3_bc_rust m)
endif()

add_executable(hydra3_selftest tests/test_host.cpp)
target_link_libraries(hydra3_selftest PRIVATE hydra3_host mahcu_rules)
target_compile_options(hydra3_selftest PRIVATE ${HYDRA3_CXX_WARNINGS})
if(HYDRA3_HAS_BC_RUST_LIB)
    target_compile_definitions(hydra3_selftest PRIVATE HYDRA3_HAS_BC_RUST=1)
    target_link_libraries(hydra3_selftest PRIVATE hydra3_bc_rust m)
endif()

add_executable(hydra3_test_phase1 tests/test_phase1_mahcu.cu)
target_link_libraries(hydra3_test_phase1 PRIVATE hydra3_host mahcu_cuda CUDA::cudart)
set_target_properties(hydra3_test_phase1 PROPERTIES CUDA_ARCHITECTURES 120)
target_compile_options(hydra3_test_phase1 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)

add_executable(hydra3_parity_test tests/test_parity.cu)
target_link_libraries(hydra3_parity_test PRIVATE hydra3_nn)
set_target_properties(hydra3_parity_test PROPERTIES CUDA_ARCHITECTURES 120)
target_compile_options(hydra3_parity_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)

add_executable(hydra3_gradcheck tests/test_gradcheck.cu)
target_link_libraries(hydra3_gradcheck PRIVATE hydra3_nn)
set_target_properties(hydra3_gradcheck PROPERTIES CUDA_ARCHITECTURES 120)
target_compile_options(hydra3_gradcheck PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${HYDRA3_CUDA_FLAGS}>)

add_test(NAME hydra3_selftest
    COMMAND hydra3_selftest ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_fixture.safetensors
)
add_test(NAME hydra3_test_phase1
    COMMAND hydra3_test_phase1 ${CMAKE_SOURCE_DIR}/mahcu/assets
)
add_test(NAME hydra3_gradcheck
    COMMAND hydra3_gradcheck
)
add_test(NAME hydra3_parity_forward_edit
    COMMAND hydra3_parity_test --mode forward ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_fixture.safetensors
)
add_test(NAME hydra3_parity_forward_plain
    COMMAND hydra3_parity_test --mode forward ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_plain_fixture.safetensors
)
add_test(NAME hydra3_parity_train_edit
    COMMAND hydra3_parity_test --mode train ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_fixture.safetensors
)
add_test(NAME hydra3_parity_train_plain
    COMMAND hydra3_parity_test --mode train ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_plain_fixture.safetensors
)
add_test(NAME hydra3_eval_sanity
    COMMAND hydra3_parity_test --mode eval --tables ${CMAKE_SOURCE_DIR}/mahcu/assets ${CMAKE_SOURCE_DIR}/tests/fixtures/policy_v2_fixture.safetensors
)
add_test(NAME mahcu_cuda_parity
    COMMAND $<TARGET_FILE:mahcu_cuda_parity> ${CMAKE_SOURCE_DIR}/mahcu/assets
)
add_test(NAME mahcu_zero_spill
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_zero_spill.sh $<TARGET_FILE:hydra3_test_phase1>
)
add_test(NAME hydra3_nn_zero_spill
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_zero_spill.sh $<TARGET_FILE:hydra3_parity_test>
        attn_fwd_qkv_bf16_kernel
        attn_bwd_qkv_bf16_kernel
        ln_fwd_bf16_d128_kernel
        ln_bwd_bf16_d128_kernel
        add_ln_fwd_bf16_kernel
        cat2_ln_fwd_bf16_kernel
        dgelu_bgrad_kernel
        fused_desc_edit_fwd_kernel
        fused_desc_edit_bwd_kernel
        ragged_sample_or_argmax_f32_kernel
        ppo_or_bc_loss_bwd_kernel
        adamw_vec4_kernel
)
