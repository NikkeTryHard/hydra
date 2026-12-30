#pragma once

#include "v72_bnet_detail.cuh"

namespace hydra3::v72::bnet_detail {

inline void ck_c(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

inline void ck_b(cublasStatus_t st, const char* msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(msg) + ": cublas err " + std::to_string(static_cast<int>(st))
        );
    }
}

// Compact cuBLAS BF16 GEMM helpers (row-major: Y[M,N] = X[M,K] @ W[N,K]^T)
inline void gemm_fwd(cublasHandle_t h, int M, int N, int K, const Bf16* X, const Bf16* W, Bf16* Y) {
    const float alpha = 1.0F, beta = 0.0F;
    ck_b(
        cublasGemmEx(
            h,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            N,
            M,
            K,
            &alpha,
            W,
            CUDA_R_16BF,
            K,
            X,
            CUDA_R_16BF,
            K,
            &beta,
            Y,
            CUDA_R_16BF,
            N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ),
        "bnet gemm_fwd"
    );
}

inline void gemm_fwd_f32(
    cublasHandle_t h,
    int M,
    int N,
    int K,
    const Bf16* X,
    const Bf16* W,
    float* Y
) {
    const float alpha = 1.0F, beta = 0.0F;
    ck_b(
        cublasGemmEx(
            h,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            N,
            M,
            K,
            &alpha,
            W,
            CUDA_R_16BF,
            K,
            X,
            CUDA_R_16BF,
            K,
            &beta,
            Y,
            CUDA_R_32F,
            N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ),
        "bnet gemm_fwd_f32"
    );
}

inline void gemm_dx(
    cublasHandle_t h,
    int M,
    int N,
    int K,
    const Bf16* dY,
    const Bf16* W,
    Bf16* dX,
    float beta = 0.0F
) {
    const float alpha = 1.0F;
    ck_b(
        cublasGemmEx(
            h,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            K,
            M,
            N,
            &alpha,
            W,
            CUDA_R_16BF,
            K,
            dY,
            CUDA_R_16BF,
            N,
            &beta,
            dX,
            CUDA_R_16BF,
            K,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ),
        "bnet gemm_dx"
    );
}

inline void gemm_dw_accum(
    cublasHandle_t h,
    int M,
    int N,
    int K,
    const Bf16* dY,
    const Bf16* X,
    float* dW
) {
    const float alpha = 1.0F, beta = 1.0F;
    ck_b(
        cublasGemmEx(
            h,
            CUBLAS_OP_N,
            CUBLAS_OP_T,
            K,
            N,
            M,
            &alpha,
            X,
            CUDA_R_16BF,
            K,
            dY,
            CUDA_R_16BF,
            N,
            &beta,
            dW,
            CUDA_R_32F,
            K,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ),
        "bnet gemm_dw"
    );
}

constexpr int kBNetMaxDepth = 6;

struct BNetCublasStreamGuard {
    cublasHandle_t handle = nullptr;
    cudaStream_t restore_stream = nullptr;
    bool armed = false;

    BNetCublasStreamGuard(
        cublasHandle_t h,
        cudaStream_t cap_stream,
        cudaStream_t orig_stream,
        const char* msg
    )
        : handle(h), restore_stream(orig_stream) {
        ck_b(cublasSetStream(handle, cap_stream), msg);
        armed = true;
    }

    BNetCublasStreamGuard(const BNetCublasStreamGuard&) = delete;
    BNetCublasStreamGuard& operator=(const BNetCublasStreamGuard&) = delete;

    void restore(const char* msg) {
        if (armed) {
            armed = false;
            ck_b(cublasSetStream(handle, restore_stream), msg);
        }
    }

    ~BNetCublasStreamGuard() {
        if (armed) {
            (void)cublasSetStream(handle, restore_stream);
        }
    }
};

struct BNetGraphGuard {
    cudaGraph_t graph = nullptr;

    BNetGraphGuard() = default;
    BNetGraphGuard(const BNetGraphGuard&) = delete;
    BNetGraphGuard& operator=(const BNetGraphGuard&) = delete;

    ~BNetGraphGuard() {
        if (graph != nullptr) {
            (void)cudaGraphDestroy(graph);
        }
    }
};

struct BNetCaptureGuard {
    cudaStream_t stream = nullptr;
    bool active = false;

    BNetCaptureGuard(cudaStream_t s, const char* msg) : stream(s) {
        ck_c(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), msg);
        active = true;
    }

    BNetCaptureGuard(const BNetCaptureGuard&) = delete;
    BNetCaptureGuard& operator=(const BNetCaptureGuard&) = delete;

    cudaGraph_t end(const char* msg) {
        cudaGraph_t g = nullptr;
        active = false;
        ck_c(cudaStreamEndCapture(stream, &g), msg);
        return g;
    }

    ~BNetCaptureGuard() {
        if (active) {
            cudaGraph_t abandoned = nullptr;
            if (cudaStreamEndCapture(stream, &abandoned) == cudaSuccess && abandoned != nullptr) {
                (void)cudaGraphDestroy(abandoned);
            }
        }
    }
};

inline void validate_bnet_config(const BNetV72Config& c) {
    if (c.depth < 1 || c.depth > kBNetMaxDepth) {
        throw std::invalid_argument(
            "BNetV72Config depth must be in [1, 6], got " + std::to_string(c.depth)
        );
    }
}

}  // namespace hydra3::v72::bnet_detail
