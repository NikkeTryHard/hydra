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
    FP8_E4M3_BF16 = 3,  // E4M3 A, E4M3 B -> BF16 D (forward linear)
    FP8_E5M2_E4M3_BF16 = 4,  // E5M2 A, E4M3 B -> BF16 D (backward dX)
    FP8_E5M2_E4M3_FP32 = 5,  // E5M2 A, E4M3 B -> FP32 C, D (backward dW)
    FP8_E4M3_E4M3 = 6,  // E4M3 A, E4M3 B -> E4M3 D + AMAX_D (fused forward linear + GELU)
    NVFP4_E2M1_BF16 = 7,  // E2M1 A, E2M1 B + VEC16_UE4M3 swizzled scales -> BF16 D
    TF32 = 8,  // FP32 A, B, C, D with CUBLAS_COMPUTE_32F_FAST_TF32 (portable sm_80/90a/120)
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
    static constexpr bool kFp8FastAccum = false;

    [[nodiscard]] static constexpr bool fp8_fast_accum_enabled() noexcept {
        return kFp8FastAccum;
    }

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

    // Clone cached GEMM plans from another context with fresh descriptors and no re-probing,
    // skipping keys already cached or incompatible with this context's workspace/determinism.
    void copy_plan_cache_from(const CublasLtContext& other);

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

    // Row-major FP8 GEMM with device-resident per-tensor dequantization scales:
    // D(M, N) = (scale_a * op(A)) times (scale_b * op(B)) + beta * D.
    void gemm_fp8(
        const GemmKey& key,
        const void* a,
        const void* b,
        void* d,
        const float* scale_a,
        const float* scale_b,
        const void* bias,
        cudaStream_t stream,
        const float* scale_d = nullptr,
        float* amax_d = nullptr,
        void* aux = nullptr
    );

    // Row-major NVFP4 (CUDA_R_4F_E2M1) GEMM with Blackwell 128x4 swizzled
    // VEC16_UE4M3 block scales and host scalar alpha:
    // D(M, N, BF16) = alpha * (op(A) * op(B)) + beta * D (+ bias/epilogue).
    void gemm_nvfp4(
        const GemmKey& key,
        const void* a_e2m1,
        const void* b_e2m1,
        void* d_bf16,
        const std::uint8_t* scale_a_ue4m3,
        const std::uint8_t* scale_b_ue4m3,
        const void* bias,
        float alpha,
        cudaStream_t stream
    );

    // Forward linear layer in FP8 E4M3 -> BF16: Y(M, N) = X(M, K) times W(N, K) transpose.
    void linear_fp8_e4m3(
        int m,
        int n,
        int k,
        const std::uint8_t* x_e4m3,
        const float* scale_x,
        const std::uint8_t* w_e4m3,
        const float* scale_w,
        const __nv_bfloat16* bias,
        __nv_bfloat16* y,
        GemmEpilogue epilogue,
        cudaStream_t stream,
        void* aux = nullptr
    ) {
        const GemmKey key{m, n, k, GemmDtype::FP8_E4M3_BF16, false, true, epilogue, false};
        gemm_fp8(key, x_e4m3, w_e4m3, y, scale_x, scale_w, bias, stream, nullptr, nullptr, aux);
    }

    // Forward linear layer in NVFP4 E2M1 -> BF16: Y(M, N) = alpha * X(M, K) times W(N, K)^T.
    void linear_nvfp4_e2m1(
        int m,
        int n,
        int k,
        const std::uint8_t* x_e2m1,
        const std::uint8_t* scale_x_ue4m3,
        const std::uint8_t* w_e2m1,
        const std::uint8_t* scale_w_ue4m3,
        const __nv_bfloat16* bias,
        __nv_bfloat16* y,
        float alpha,
        GemmEpilogue epilogue,
        cudaStream_t stream
    ) {
        const GemmKey key{m, n, k, GemmDtype::NVFP4_E2M1_BF16, false, true, epilogue, false};
        gemm_nvfp4(key, x_e2m1, w_e2m1, y, scale_x_ue4m3, scale_w_ue4m3, bias, alpha, stream);
    }

    // Forward linear layer in FP8 E4M3 -> E4M3 with fused epilogue (e.g. GELU_BIAS,
    // GELU_AUX_BIAS) and device-resident inverse output scale and amax tracking.
    void linear_fp8_e4m3_to_e4m3(
        int m,
        int n,
        int k,
        const std::uint8_t* x_e4m3,
        const float* scale_x,
        const std::uint8_t* w_e4m3,
        const float* scale_w,
        const __nv_bfloat16* bias,
        std::uint8_t* y_e4m3,
        const float* inv_scale_y,
        float* amax_y_f32,
        GemmEpilogue epilogue,
        cudaStream_t stream,
        void* aux = nullptr
    ) {
        const GemmKey key{m, n, k, GemmDtype::FP8_E4M3_E4M3, false, true, epilogue, false};
        gemm_fp8(
            key,
            x_e4m3,
            w_e4m3,
            y_e4m3,
            scale_x,
            scale_w,
            bias,
            stream,
            inv_scale_y,
            amax_y_f32,
            aux
        );
    }

    // Backward dX(M, K) = dY(M, N, E5M2) times W(N, K, E4M3) -> BF16.
    void linear_bwd_dx_fp8(
        int m,
        int n,
        int k,
        const std::uint8_t* dy_e5m2,
        const float* scale_dy,
        const std::uint8_t* w_e4m3,
        const float* scale_w,
        __nv_bfloat16* dx,
        bool accumulate,
        cudaStream_t stream
    ) {
        const GemmKey key{
            m,
            k,
            n,
            GemmDtype::FP8_E5M2_E4M3_BF16,
            false,
            false,
            GemmEpilogue::Default,
            accumulate
        };
        gemm_fp8(key, dy_e5m2, w_e4m3, dx, scale_dy, scale_w, nullptr, stream);
    }

    // Backward dX(M, K) = dY(M, N, E5M2) times W_t(K, N, E4M3) transpose -> BF16 (TN).
    void linear_bwd_dx_fp8_wt(
        int m,
        int n,
        int k,
        const std::uint8_t* dy_e5m2,
        const float* scale_dy,
        const std::uint8_t* w_e4m3_t,
        const float* scale_w,
        __nv_bfloat16* dx,
        bool accumulate,
        cudaStream_t stream
    ) {
        const GemmKey key{
            m,
            k,
            n,
            GemmDtype::FP8_E5M2_E4M3_BF16,
            false,
            true,
            GemmEpilogue::Default,
            accumulate
        };
        gemm_fp8(key, dy_e5m2, w_e4m3_t, dx, scale_dy, scale_w, nullptr, stream);
    }

    // Backward dW(N, K) = dY(M, N, E5M2) transpose times X(M, K, E4M3) -> FP32.
    void linear_bwd_dw_fp8_f32(
        int m,
        int n,
        int k,
        const std::uint8_t* dy_e5m2,
        const float* scale_dy,
        const std::uint8_t* x_e4m3,
        const float* scale_x,
        float* dw_f32,
        bool accumulate,
        cudaStream_t stream
    ) {
        const GemmKey key{
            n,
            k,
            m,
            GemmDtype::FP8_E5M2_E4M3_FP32,
            true,
            false,
            GemmEpilogue::Default,
            accumulate
        };
        gemm_fp8(key, dy_e5m2, x_e4m3, dw_f32, scale_dy, scale_x, nullptr, stream);
    }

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

    void linear_tf32(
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
        const GemmKey key{m, n, k, GemmDtype::TF32, false, true, epilogue, false};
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
        __nv_bfloat16* pre_gelu,
        __nv_bfloat16* dz,
        __nv_bfloat16* dbias_bf16_out,
        cudaStream_t stream
    ) {
        const GemmKey key{m, k, n, GemmDtype::BF16, false, false, GemmEpilogue::DgeluBgrad, false};
        gemm(key, dy, w, dz, dbias_bf16_out, pre_gelu, stream);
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

    void linear_bwd_dx_tf32(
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
            key{m, k, n, GemmDtype::TF32, false, false, GemmEpilogue::Default, accumulate};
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

    void linear_bwd_dw_tf32(
        int m,
        int n,
        int k,
        const float* dy,
        const float* x,
        float* dw_f32,
        bool accumulate,
        cudaStream_t stream
    ) {
        const GemmKey key{n, k, m, GemmDtype::TF32, true, false, GemmEpilogue::Default, accumulate};
        gemm(key, dy, x, dw_f32, nullptr, nullptr, stream);
    }

    [[nodiscard]] std::size_t cached_plan_count() const noexcept;

    [[nodiscard]] void* workspace() noexcept;
    [[nodiscard]] std::size_t workspace_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hydra3
