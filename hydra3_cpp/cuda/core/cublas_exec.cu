#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>

#include "detail/cublas_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/mxfp8_gemm_g4.cuh"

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

__global__ __launch_bounds__(256) void fp8_transpose_u8_smem_kernel(
    const std::uint8_t* __restrict__ src,
    std::uint8_t* __restrict__ dst,
    int rows,
    int cols
) {
    __shared__ std::uint8_t tile[32][33];
    const int x = static_cast<int>(threadIdx.x);
    const int y = static_cast<int>(threadIdx.y);
    const int c0 = static_cast<int>(blockIdx.x) * 32;
    const int r0 = static_cast<int>(blockIdx.y) * 32;
    const int col = c0 + x;
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
        const int row = r0 + y + i;
        if (row < rows && col < cols) {
            tile[y + i][x] =
                src[static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                    static_cast<std::size_t>(col)];
        }
    }
    __syncthreads();
    const int d_col = r0 + x;
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
        const int d_row = c0 + y + i;
        if (d_row < cols && d_col < rows) {
            dst[static_cast<std::size_t>(d_row) * static_cast<std::size_t>(rows) +
                static_cast<std::size_t>(d_col)] = tile[x][y + i];
        }
    }
}

void launch_fp8_transpose_u8(
    const std::uint8_t* src,
    std::uint8_t* dst,
    int rows,
    int cols,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    const dim3 block(32U, 8U);
    const dim3 grid(
        static_cast<unsigned int>((cols + 31) / 32),
        static_cast<unsigned int>((rows + 31) / 32)
    );
    fp8_transpose_u8_smem_kernel<<<grid, block, 0, stream>>>(src, dst, rows, cols);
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
        if (detail::output_dtype(key.dtype) == CUDA_R_32F) {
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
    float* amax_d,
    void* aux
) {
    if (key.m <= 0 || key.n <= 0 || key.k <= 0) {
        return;
    }
    const bool eligible_g4_dtype = (key.dtype == GemmDtype::FP8_E5M2_E4M3_BF16) ||
        (key.dtype == GemmDtype::FP8_E4M3_BF16) || (key.dtype == GemmDtype::FP8_E4M3_E4M3);
    if (query_device_profile().is_g4 && eligible_g4_dtype && !key.trans_a && key.trans_b &&
        !key.accumulate &&
        (key.epilogue == GemmEpilogue::Default || key.epilogue == GemmEpilogue::Bias)) {
        const bool fp8_out = detail::is_fp8_out_dtype(key.dtype);
        if (fp8_out && scale_d == nullptr) {
            throw std::invalid_argument("CublasLtContext::gemm_fp8 scale_d pointer is null");
        }
        if (key.epilogue == GemmEpilogue::Bias && bias == nullptr) {
            throw std::invalid_argument("CublasLtContext::gemm_fp8 bias pointer is null");
        }
        const kernels::Mxfp8GemmG4Params gp{
            a,
            b,
            scale_a,
            scale_b,
            (key.epilogue == GemmEpilogue::Bias) ? static_cast<const __nv_bfloat16*>(bias)
                                                 : nullptr,
            d,
            fp8_out ? scale_d : nullptr,
            fp8_out ? reinterpret_cast<std::uint32_t*>(amax_d) : nullptr,
            key.m,
            key.n,
            key.k,
            key.dtype == GemmDtype::FP8_E5M2_E4M3_BF16,
            fp8_out
        };
        if (kernels::mxfp8_gemm_g4_supported(gp)) {
            if (gp.fp8_out && amax_d != nullptr) {
                cuda_check(
                    cudaMemsetAsync(amax_d, 0, sizeof(float), stream),
                    "mxfp8_gemm_g4 zero amax"
                );
            }
            kernels::launch_mxfp8_gemm_g4(gp, stream);
            return;
        }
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
    if (plan.effective_epilogue == GemmEpilogue::GeluAuxBias ||
        plan.effective_epilogue == GemmEpilogue::DgeluBgrad) {
        if (aux == nullptr) {
            throw std::invalid_argument("CublasLtContext::gemm_fp8 aux pointer is null");
        }
        detail::cublas_check(
            cublasLtMatmulDescSetAttribute(
                plan.op_desc,
                CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER,
                &aux,
                sizeof(aux)
            ),
            "set runtime FP8 AUX_POINTER"
        );
    }

    const void* a_exec = a;
    const void* b_exec = b;
    if (plan.fp8_tn_transpose_a || plan.fp8_tn_transpose_b) {
        auto* scratch = static_cast<std::uint8_t*>(impl_->fp8_transpose_scratch);
        std::size_t off = 0U;
        if (plan.fp8_tn_transpose_a) {
            auto* a_dst = scratch + off;
            off += detail::align_up_256(
                static_cast<std::size_t>(key.m) * static_cast<std::size_t>(key.k)
            );
            launch_fp8_transpose_u8(
                static_cast<const std::uint8_t*>(a),
                a_dst,
                key.k,
                key.m,
                stream
            );
            a_exec = a_dst;
        }
        if (plan.fp8_tn_transpose_b) {
            auto* b_dst = scratch + off;
            launch_fp8_transpose_u8(
                static_cast<const std::uint8_t*>(b),
                b_dst,
                key.k,
                key.n,
                stream
            );
            b_exec = b_dst;
        }
    }

    const void* c_ptr = detail::is_fp8_out_dtype(key.dtype) ? nullptr : d;
    const float alpha = 1.0f;
    const float beta = key.accumulate ? 1.0f : 0.0f;
    detail::cublas_check(
        cublasLtMatmul(
            impl_->handle,
            plan.op_desc,
            &alpha,
            b_exec,
            plan.a_layout,
            a_exec,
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
        if (detail::is_fp8_out_dtype(key.dtype)) {
            throw std::logic_error("CublasLtContext::gemm_fp8 split_gelu invalid for FP8 output");
        }
        const std::size_t total = static_cast<std::size_t>(key.m) * static_cast<std::size_t>(key.n);
        constexpr unsigned int kThreads = 256U;
        const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1U) / kThreads);
        if (detail::output_dtype(key.dtype) == CUDA_R_32F) {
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

void CublasLtContext::gemm_nvfp4(
    const GemmKey& key,
    const void* a_e2m1,
    const void* b_e2m1,
    void* d_bf16,
    const std::uint8_t* scale_a_ue4m3,
    const std::uint8_t* scale_b_ue4m3,
    const void* bias,
    float alpha,
    cudaStream_t stream
) {
    if (key.epilogue == GemmEpilogue::GeluAuxBias || key.epilogue == GemmEpilogue::DgeluBgrad) {
        throw std::invalid_argument(
            "CublasLtContext::gemm_nvfp4 does not support aux/bgrad epilogues"
        );
    }
    if (key.m <= 0 || key.n <= 0 || key.k <= 0) {
        return;
    }
    detail::CachedPlan& plan = impl_->get_or_prepare(key, stream);

    // cuBLASLt swaps operands (A = row-major B = W, B = row-major A = X).
    detail::cublas_check(
        cublasLtMatmulDescSetAttribute(
            plan.op_desc,
            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            &scale_b_ue4m3,
            sizeof(scale_b_ue4m3)
        ),
        "set runtime NVFP4 A_SCALE_POINTER"
    );
    detail::cublas_check(
        cublasLtMatmulDescSetAttribute(
            plan.op_desc,
            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            &scale_a_ue4m3,
            sizeof(scale_a_ue4m3)
        ),
        "set runtime NVFP4 B_SCALE_POINTER"
    );
    if (plan.effective_epilogue != GemmEpilogue::Default) {
        if (bias == nullptr) {
            throw std::invalid_argument("CublasLtContext::gemm_nvfp4 bias pointer is null");
        }
        detail::cublas_check(
            cublasLtMatmulDescSetAttribute(
                plan.op_desc,
                CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                &bias,
                sizeof(bias)
            ),
            "set runtime NVFP4 BIAS_POINTER"
        );
    }

    const float beta = key.accumulate ? 1.0f : 0.0f;
    detail::cublas_check(
        cublasLtMatmul(
            impl_->handle,
            plan.op_desc,
            &alpha,
            b_e2m1,
            plan.a_layout,
            a_e2m1,
            plan.b_layout,
            &beta,
            d_bf16,
            plan.c_layout,
            d_bf16,
            plan.d_layout,
            &plan.algo,
            impl_->workspace,
            plan.workspace_bytes,
            stream
        ),
        "cublasLtMatmul NVFP4"
    );

    if (plan.split_gelu) {
        const std::size_t total = static_cast<std::size_t>(key.m) * static_cast<std::size_t>(key.n);
        constexpr unsigned int kThreads = 256U;
        const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1U) / kThreads);
        split_gelu_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(d_bf16),
            nullptr,
            total
        );
    }
}

}  // namespace hydra3
