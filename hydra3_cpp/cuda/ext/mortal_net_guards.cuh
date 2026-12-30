#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "ext/mortal_v4_common.cuh"
#include "mortal_net_common.cuh"
#include "mortal_net_weights.cuh"

namespace hydra3::ext::mortal_detail {
namespace {

struct LtPlanGuard {
    LtPlanEntry plan{};
    bool armed = true;

    LtPlanGuard() = default;
    LtPlanGuard(const LtPlanGuard&) = delete;
    LtPlanGuard& operator=(const LtPlanGuard&) = delete;

    ~LtPlanGuard() {
        if (!armed) {
            return;
        }
        if (plan.c_desc != nullptr) {
            (void)cublasLtMatrixLayoutDestroy(plan.c_desc);
        }
        if (plan.b_desc != nullptr) {
            (void)cublasLtMatrixLayoutDestroy(plan.b_desc);
        }
        if (plan.a_desc != nullptr) {
            (void)cublasLtMatrixLayoutDestroy(plan.a_desc);
        }
        if (plan.op_desc != nullptr) {
            (void)cublasLtMatmulDescDestroy(plan.op_desc);
        }
    }

    void release() noexcept {
        armed = false;
    }
};

struct LtPrefGuard {
    cublasLtMatmulPreference_t pref = nullptr;

    LtPrefGuard() = default;
    LtPrefGuard(const LtPrefGuard&) = delete;
    LtPrefGuard& operator=(const LtPrefGuard&) = delete;

    ~LtPrefGuard() {
        if (pref != nullptr) {
            (void)cublasLtMatmulPreferenceDestroy(pref);
        }
    }
};

struct CudaGraphGuard {
    cudaGraph_t graph = nullptr;

    CudaGraphGuard() = default;
    CudaGraphGuard(const CudaGraphGuard&) = delete;
    CudaGraphGuard& operator=(const CudaGraphGuard&) = delete;

    ~CudaGraphGuard() {
        if (graph != nullptr) {
            (void)cudaGraphDestroy(graph);
        }
    }
};

struct CudaGraphExecGuard {
    cudaGraphExec_t exec = nullptr;

    CudaGraphExecGuard() = default;
    CudaGraphExecGuard(const CudaGraphExecGuard&) = delete;
    CudaGraphExecGuard& operator=(const CudaGraphExecGuard&) = delete;

    ~CudaGraphExecGuard() {
        if (exec != nullptr) {
            (void)cudaGraphExecDestroy(exec);
        }
    }

    cudaGraphExec_t release() noexcept {
        cudaGraphExec_t out = exec;
        exec = nullptr;
        return out;
    }
};

struct CudaStreamCaptureGuard {
    cudaStream_t stream = nullptr;
    bool active = false;

    CudaStreamCaptureGuard(cudaStream_t s, const char* msg) : stream(s) {
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), msg);
        active = true;
    }

    CudaStreamCaptureGuard(const CudaStreamCaptureGuard&) = delete;
    CudaStreamCaptureGuard& operator=(const CudaStreamCaptureGuard&) = delete;

    cudaGraph_t end(const char* msg) {
        cudaGraph_t g = nullptr;
        active = false;
        ck(cudaStreamEndCapture(stream, &g), msg);
        return g;
    }

    ~CudaStreamCaptureGuard() {
        if (active) {
            cudaGraph_t abandoned = nullptr;
            if (cudaStreamEndCapture(stream, &abandoned) == cudaSuccess && abandoned != nullptr) {
                (void)cudaGraphDestroy(abandoned);
            }
        }
    }
};

}  // namespace
}  // namespace hydra3::ext::mortal_detail
