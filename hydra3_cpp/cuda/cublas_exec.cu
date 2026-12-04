#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>

#include "detail/cublas_internal.hpp"

namespace hydra3 {

namespace {

__device__ __forceinline__ float exact_gelu_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

__global__ void split_gelu_fp32_kernel(
    float* __restrict__ data,
    float* __restrict__ aux,
    std::size_t n
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < n) {
        const float x = data[idx];
        if (aux != nullptr) {
            aux[idx] = x;
        }
        data[idx] = exact_gelu_f32(x);
    }
}

__global__ void split_gelu_bf16_kernel(
    __nv_bfloat16* __restrict__ data,
    __nv_bfloat16* __restrict__ aux,
    std::size_t n
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < n) {
        const __nv_bfloat16 v = data[idx];
        if (aux != nullptr) {
            aux[idx] = v;
        }
        data[idx] = __float2bfloat16(exact_gelu_f32(__bfloat162float(v)));
    }
}

}  // namespace

void CublasLtContext::gemm(
    const GemmKey& key,
    const void* a,
    const void* b,
    void* d,
    const void* bias,
    void* aux,
    cudaStream_t stream
) {
    if (key.m <= 0 || key.n <= 0 || key.k <= 0) {
        return;
    }
    detail::CachedPlan& plan = impl_->get_or_prepare(key, stream);

    if (plan.effective_epilogue != GemmEpilogue::Default) {
        if (bias == nullptr) {
            throw std::invalid_argument("CublasLtContext::gemm bias pointer is null");
        }
        detail::cublas_check(
            cublasLtMatmulDescSetAttribute(
                plan.op_desc,
                CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                &bias,
                sizeof(bias)
            ),
            "set runtime BIAS_POINTER"
        );
    }
    if (plan.effective_epilogue == GemmEpilogue::GeluAuxBias ||
        plan.effective_epilogue == GemmEpilogue::DgeluBgrad) {
        if (aux == nullptr) {
            throw std::invalid_argument("CublasLtContext::gemm aux pointer is null");
        }
        detail::cublas_check(
            cublasLtMatmulDescSetAttribute(
                plan.op_desc,
                CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER,
                &aux,
                sizeof(aux)
            ),
            "set runtime AUX_POINTER"
        );
    }

    const float alpha = 1.0f;
    const float beta = key.accumulate ? 1.0f : 0.0f;
    detail::cublas_check(
        cublasLtMatmul(
            impl_->handle,
            plan.op_desc,
            &alpha,
            b,
            plan.a_layout,
            a,
            plan.b_layout,
            &beta,
            d,
            plan.c_layout,
            d,
            plan.d_layout,
            &plan.algo,
            impl_->workspace,
            plan.workspace_bytes,
            stream
        ),
        "cublasLtMatmul"
    );

    if (plan.split_gelu) {
        const std::size_t total = static_cast<std::size_t>(key.m) * static_cast<std::size_t>(key.n);
        constexpr unsigned int kThreads = 256U;
        const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1U) / kThreads);
        if (key.dtype == GemmDtype::FP32) {
            split_gelu_fp32_kernel<<<blocks, kThreads, 0, stream>>>(
                static_cast<float*>(d),
                static_cast<float*>(aux),
                total
            );
        } else {
            split_gelu_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
                static_cast<__nv_bfloat16*>(d),
                static_cast<__nv_bfloat16*>(aux),
                total
            );
        }
    }
}

void CublasLtContext::gemm_fp8(
    const GemmKey& key,
    const void* a,
    const void* b,
    void* d,
    const float* scale_a,
    const float* scale_b,
    const void* bias,
    cudaStream_t stream,
    const float* scale_d,
    float* amax_d
) {
    if (key.m <= 0 || key.n <= 0 || key.k <= 0) {
        return;
    }
    detail::CachedPlan& plan = impl_->get_or_prepare(key, stream);

    // cuBLASLt swaps operands (A = row-major B, B = row-major A).
    detail::cublas_check(
        cublasLtMatmulDescSetAttribute(
            plan.op_desc,
            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            &scale_b,
            sizeof(scale_b)
        ),
        "set runtime A_SCALE_POINTER"
    );
    detail::cublas_check(
        cublasLtMatmulDescSetAttribute(
            plan.op_desc,
            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            &scale_a,
            sizeof(scale_a)
        ),
        "set runtime B_SCALE_POINTER"
    );
    if (detail::is_fp8_out_dtype(key.dtype)) {
        if (scale_d == nullptr) {
            throw std::invalid_argument("CublasLtContext::gemm_fp8 scale_d pointer is null");
        }
        detail::cublas_check(
            cublasLtMatmulDescSetAttribute(
                plan.op_desc,
                CUBLASLT_MATMUL_DESC_D_SCALE_POINTER,
                &scale_d,
                sizeof(scale_d)
            ),
            "set runtime D_SCALE_POINTER"
        );
        detail::cublas_check(
            cublasLtMatmulDescSetAttribute(
                plan.op_desc,
                CUBLASLT_MATMUL_DESC_AMAX_D_POINTER,
                &amax_d,
                sizeof(amax_d)
            ),
            "set runtime AMAX_D_POINTER"
        );
    }
    if (plan.effective_epilogue != GemmEpilogue::Default) {
        if (bias == nullptr) {
            throw std::invalid_argument("CublasLtContext::gemm_fp8 bias pointer is null");
        }
        detail::cublas_check(
            cublasLtMatmulDescSetAttribute(
                plan.op_desc,
                CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                &bias,
                sizeof(bias)
            ),
            "set runtime FP8 BIAS_POINTER"
        );
    }

    const void* c_ptr = detail::is_fp8_out_dtype(key.dtype) ? nullptr : d;
    const float alpha = 1.0f;
    const float beta = key.accumulate ? 1.0f : 0.0f;
    detail::cublas_check(
        cublasLtMatmul(
            impl_->handle,
            plan.op_desc,
            &alpha,
            b,
            plan.a_layout,
            a,
            plan.b_layout,
            &beta,
            c_ptr,
            plan.c_layout,
            d,
            plan.d_layout,
            &plan.algo,
            impl_->workspace,
            plan.workspace_bytes,
            stream
        ),
        "cublasLtMatmul FP8"
    );

    if (plan.split_gelu) {
        const std::size_t total = static_cast<std::size_t>(key.m) * static_cast<std::size_t>(key.n);
        constexpr unsigned int kThreads = 256U;
        const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1U) / kThreads);
        split_gelu_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(d),
            nullptr,
            total
        );
    }
}

}  // namespace hydra3
