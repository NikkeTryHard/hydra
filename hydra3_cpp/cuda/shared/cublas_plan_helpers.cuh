#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "hydra3/arena.hpp"
#include "shared/cublas_internal.hpp"

namespace hydra3 {

namespace {

struct ScopedCudaDevice {
    int prev_dev = -1;
    bool restore = false;

    explicit ScopedCudaDevice(int target_dev) noexcept {
        if (target_dev < 0) {
            return;
        }
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess) {
            if (cur == target_dev) {
                return;
            }
            prev_dev = cur;
        } else {
            (void)cudaGetLastError();
        }
        if (cudaSetDevice(target_dev) == cudaSuccess) {
            restore = (prev_dev >= 0);
        } else {
            (void)cudaGetLastError();
        }
    }

    ~ScopedCudaDevice() noexcept {
        if (restore && prev_dev >= 0) {
            if (cudaSetDevice(prev_dev) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice(ScopedCudaDevice&&) = delete;
    ScopedCudaDevice& operator=(ScopedCudaDevice&&) = delete;
};

// Persistent per-Impl probe scratch arena keyed by Impl* and erased in ~Impl().
// Avoids per-GemmKey cudaMalloc/cudaFree stalls during warmup.
struct ProbeArenaRegistry {
    std::mutex mu;
    std::unordered_map<const void*, GpuArena> arenas;
};

ProbeArenaRegistry& probe_arena_registry() {
    static ProbeArenaRegistry reg;
    return reg;
}

GpuArena& get_probe_arena(const void* owner) {
    auto& reg = probe_arena_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    return reg.arenas[owner];
}

void release_probe_arena(const void* owner) noexcept {
    auto& reg = probe_arena_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    reg.arenas.erase(owner);
}

[[nodiscard]] constexpr bool epilogue_uses_aux(GemmEpilogue ep) noexcept {
    return ep == GemmEpilogue::GeluAuxBias || ep == GemmEpilogue::DgeluBgrad;
}

void free_cuda_ptr(void*& ptr) noexcept {
    if (ptr != nullptr) {
        (void)cudaFree(ptr);
        ptr = nullptr;
    }
}

template <typename T>
void set_desc_attr(
    cublasLtMatmulDesc_t desc,
    cublasLtMatmulDescAttributes_t attr,
    const T& val,
    const char* what
) {
    detail::cublas_check(cublasLtMatmulDescSetAttribute(desc, attr, &val, sizeof(val)), what);
}

[[nodiscard]] bool build_plan_descriptors(
    const GemmKey& key,
    GemmEpilogue ep_try,
    std::int32_t sm_count_target,
    detail::CachedPlan& out
) {
    if (detail::is_fp32_or_tf32_dtype(key.dtype)) {
        return detail::build_fp32_tf32_descriptors(key, ep_try, sm_count_target, out);
    }
    const bool fp8 = detail::is_fp8_dtype(key.dtype);
    const bool fp8_out = detail::is_fp8_out_dtype(key.dtype);
    const bool nvfp4 = detail::is_nvfp4_dtype(key.dtype);
    const cudaDataType_t rm_a_dt = detail::row_major_a_dtype(key.dtype);
    const cudaDataType_t rm_b_dt = detail::row_major_b_dtype(key.dtype);
    const cudaDataType_t out_dt = detail::output_dtype(key.dtype);
    const cudaDataType_t c_bias_dt = fp8_out ? CUDA_R_16BF : out_dt;

    detail::cublas_check(
        cublasLtMatmulDescCreate(&out.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
        "cublasLtMatmulDescCreate"
    );

    auto set_d = [&](cublasLtMatmulDescAttributes_t a, const auto& v, const char* w) {
        set_desc_attr(out.op_desc, a, v, w);
    };
    set_d(CUBLASLT_MATMUL_DESC_TRANSA, key.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N, "set TRANSA");
    set_d(CUBLASLT_MATMUL_DESC_TRANSB, key.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N, "set TRANSB");
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (sm_count_target > 0) {
        set_d(CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, sm_count_target, "set SM_COUNT_TARGET");
    }
#else
    (void)sm_count_target;
#endif
    if (fp8) {
        set_d(CUBLASLT_MATMUL_DESC_FAST_ACCUM, std::int8_t{0}, "set FAST_ACCUM");
    }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (nvfp4) {
        constexpr cublasLtMatmulMatrixScale_t kSm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        set_d(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, kSm, "set NVFP4 A_SCALE_MODE");
        set_d(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, kSm, "set NVFP4 B_SCALE_MODE");
    }
#else
    (void)nvfp4;
#endif
    set_d(CUBLASLT_MATMUL_DESC_EPILOGUE, detail::to_cublas_epilogue(ep_try), "set EPILOGUE");
    if (ep_try != GemmEpilogue::Default) {
        set_d(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, c_bias_dt, "set BIAS_DATA_TYPE");
    }
    if (epilogue_uses_aux(ep_try)) {
        set_d(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE, c_bias_dt, "set AUX_DATA_TYPE");
        set_d(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, static_cast<std::int64_t>(key.n), "set AUX_LD");
    }

    // Physical col-major dimensions of row-major B (cuBLASLt A) and row-major A (cuBLASLt B):
    const std::uint64_t a_rows = static_cast<std::uint64_t>(key.trans_b ? key.k : key.n);
    const std::uint64_t a_cols = static_cast<std::uint64_t>(key.trans_b ? key.n : key.k);
    const std::uint64_t b_rows = static_cast<std::uint64_t>(key.trans_a ? key.m : key.k);
    const std::uint64_t b_cols = static_cast<std::uint64_t>(key.trans_a ? key.k : key.m);
    const std::uint64_t d_rows = static_cast<std::uint64_t>(key.n);
    const std::uint64_t d_cols = static_cast<std::uint64_t>(key.m);

    auto make_layout = [](cublasLtMatrixLayout_t* dst,
                          cudaDataType_t dt,
                          std::uint64_t rows,
                          std::uint64_t cols,
                          const char* what) {
        detail::cublas_check(
            cublasLtMatrixLayoutCreate(dst, dt, rows, cols, static_cast<std::int64_t>(rows)),
            what
        );
    };
    make_layout(&out.a_layout, rm_b_dt, a_rows, a_cols, "create a_layout");
    make_layout(&out.b_layout, rm_a_dt, b_rows, b_cols, "create b_layout");
    make_layout(&out.c_layout, c_bias_dt, d_rows, d_cols, "create c_layout");
    make_layout(&out.d_layout, out_dt, d_rows, d_cols, "create d_layout");
    return true;
}

[[nodiscard]] std::string gemm_shape_str(const GemmKey& key) {
    return std::to_string(key.m) + "x" + std::to_string(key.n) + "x" + std::to_string(key.k);
}

[[nodiscard]] bool env_fast_probe_enabled() noexcept {
    const char* const env = std::getenv("HYDRA3_CUBLAS_FAST_PROBE");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

}  // namespace

}  // namespace hydra3
