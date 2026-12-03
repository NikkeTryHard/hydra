#pragma once

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace hydra3 {

enum class GemmDtype : std::uint8_t {
    BF16 = 0,
    FP32 = 1,
    BF16_OUT_FP32 = 2,  // BF16 A, B -> FP32 C, D (for full-precision dW accumulation)
};

enum class GemmEpilogue : std::uint8_t {
    Default = 0,
    Bias = 1,
    GeluBias = 2,
    GeluAuxBias = 3,
    DgeluBgrad = 4,  // Backward dX fused with dGELU(aux) + BF16 bias_grad output
};

struct GemmKey {
    int m = 0;
    int n = 0;
    int k = 0;
    GemmDtype dtype = GemmDtype::BF16;
    bool trans_a = false;
    bool trans_b = true;
    GemmEpilogue epilogue = GemmEpilogue::Default;
    bool accumulate = false;  // beta = 1.0f when true, 0.0f when false

    [[nodiscard]] bool operator==(const GemmKey& o) const noexcept = default;
};

// Cached row-major cuBLASLt runner tuned for Blackwell sm_120.
//
// Row-major D(M, N) = alpha times op(A) times op(B) + beta times D, with an
// optional bias or GELU epilogue. cuBLASLt is column-major, so the call swaps
// the operands: B becomes operand A, and A becomes operand B.
// Because cuBLASLt 13.10 heuristic h[0] can return CUBLAS_STATUS_INTERNAL_ERROR
// on certain sm_120 shapes (e.g. 39936 x 128 x 384), every unseen GemmKey is
// probe-launched across h[0..15] outside CUDA Graph capture and the fastest
// valid algorithm is cached.
class CublasLtContext {
public:
    explicit CublasLtContext(
        std::size_t workspace_bytes = 32U * 1024U * 1024U,
        bool allow_inplace_reduction = false
    );
    ~CublasLtContext();

    CublasLtContext(const CublasLtContext&) = delete;
    CublasLtContext& operator=(const CublasLtContext&) = delete;
    CublasLtContext(CublasLtContext&&) noexcept;
    CublasLtContext& operator=(CublasLtContext&&) noexcept;

    // Pre-probe and cache a plan (must be called outside CUDA Graph capture).
    void prepare(const GemmKey& key, cudaStream_t stream = nullptr);

    // Try to pre-probe a plan without throwing; returns true if supported and cached.
    [[nodiscard]] bool try_prepare(const GemmKey& key, cudaStream_t stream = nullptr);

    // Returns true if the given GemmKey is already cached.
    [[nodiscard]] bool is_prepared(const GemmKey& key) const noexcept;

    // Fast-probe mode skips multi-candidate timing sweeps (used for one-shot tail minibatches).
    void set_fast_probe(bool fast) noexcept;

    // Row-major GEMM: D(M, N) = op(A) times op(B), optionally accumulating into
    // beta times D and adding bias or GELU. With the GeluAuxBias epilogue, `aux`
    // receives the pre-GELU [M, N] buffer in the same dtype as D.
    void gemm(
        const GemmKey& key,
        const void* a,
        const void* b,
        void* d,
        const void* bias,
        void* aux,
        cudaStream_t stream
    );

    // Convenience wrappers for the usual row-major linear layer:
    // Y(M, N) = X(M, K) times W(N, K) transpose, plus b.
    void linear_bf16(
        int m,
        int n,
        int k,
        const __nv_bfloat16* x,
        const __nv_bfloat16* w,
        const __nv_bfloat16* bias,
        __nv_bfloat16* y,
        GemmEpilogue epilogue,
        __nv_bfloat16* aux,
        cudaStream_t stream
    ) {
        const GemmKey key{m, n, k, GemmDtype::BF16, false, true, epilogue, false};
        gemm(key, x, w, y, bias, aux, stream);
    }

    void linear_fp32(
        int m,
        int n,
        int k,
        const float* x,
        const float* w,
        const float* bias,
        float* y,
        GemmEpilogue epilogue,
        float* aux,
        cudaStream_t stream
    ) {
        const GemmKey key{m, n, k, GemmDtype::FP32, false, true, epilogue, false};
        gemm(key, x, w, y, bias, aux, stream);
    }

    // Backward for dX(M, K) = dY(M, N) times W(N, K), accumulating into beta times
    // dX when accumulate is true.
    void linear_bwd_dx_bf16(
        int m,
        int n,
        int k,
        const __nv_bfloat16* dy,
        const __nv_bfloat16* w,
        __nv_bfloat16* dx,
        bool accumulate,
        cudaStream_t stream
    ) {
        const GemmKey
            key{m, k, n, GemmDtype::BF16, false, false, GemmEpilogue::Default, accumulate};
        gemm(key, dy, w, dx, nullptr, nullptr, stream);
    }

    // Backward dX(M, K) fused with dGELU(pre_gelu) + BF16 bias_grad output (M x K).
    void linear_bwd_dx_dgelu_bgrad_bf16(
        int m,
        int n,
        int k,
        const __nv_bfloat16* dy,
        const __nv_bfloat16* w,
        const __nv_bfloat16* pre_gelu,
        __nv_bfloat16* dz,
        __nv_bfloat16* dbias_bf16_out,
        cudaStream_t stream
    ) {
        const GemmKey key{m, k, n, GemmDtype::BF16, false, false, GemmEpilogue::DgeluBgrad, false};
        gemm(key, dy, w, dz, dbias_bf16_out, const_cast<__nv_bfloat16*>(pre_gelu), stream);
    }

    void linear_bwd_dx_fp32(
        int m,
        int n,
        int k,
        const float* dy,
        const float* w,
        float* dx,
        bool accumulate,
        cudaStream_t stream
    ) {
        const GemmKey
            key{m, k, n, GemmDtype::FP32, false, false, GemmEpilogue::Default, accumulate};
        gemm(key, dy, w, dx, nullptr, nullptr, stream);
    }

    // Backward for dW(N, K) = dY(M, N) transpose times X(M, K), written as FP32 and
    // accumulated into beta times dW when accumulate is true.
    void linear_bwd_dw_bf16_f32(
        int m,
        int n,
        int k,
        const __nv_bfloat16* dy,
        const __nv_bfloat16* x,
        float* dw_f32,
        bool accumulate,
        cudaStream_t stream
    ) {
        const GemmKey
            key{n, k, m, GemmDtype::BF16_OUT_FP32, true, false, GemmEpilogue::Default, accumulate};
        gemm(key, dy, x, dw_f32, nullptr, nullptr, stream);
    }

    void linear_bwd_dw_fp32(
        int m,
        int n,
        int k,
        const float* dy,
        const float* x,
        float* dw_f32,
        bool accumulate,
        cudaStream_t stream
    ) {
        const GemmKey key{n, k, m, GemmDtype::FP32, true, false, GemmEpilogue::Default, accumulate};
        gemm(key, dy, x, dw_f32, nullptr, nullptr, stream);
    }

    [[nodiscard]] std::size_t cached_plan_count() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hydra3
