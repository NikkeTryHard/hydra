#pragma once

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace hydra3::v72 {

struct MuonLtGemmArgs {
    int dev = 0;
    cublasOperation_t op_a = CUBLAS_OP_N;
    cublasOperation_t op_b = CUBLAS_OP_N;
    int m = 0;
    int n = 0;
    int k = 0;
    int lda = 0;
    int ldb = 0;
    int ldc = 0;
    int batch = 0;
    std::int64_t stride_a = 0;
    std::int64_t stride_b = 0;
    std::int64_t stride_c = 0;
    cudaDataType_t dtype = CUDA_R_32F;
    cublasComputeType_t ct = CUBLAS_COMPUTE_32F;
    float alpha = 1.0F;
    float beta = 0.0F;
    const void* a = nullptr;
    const void* b = nullptr;
    const void* c = nullptr;
    void* d = nullptr;
    std::size_t d_bytes = 0U;
    cudaStream_t stream = nullptr;
    const char* tag = "";
};

void run_muon_lt_gemm(const MuonLtGemmArgs& g);

}  // namespace hydra3::v72
