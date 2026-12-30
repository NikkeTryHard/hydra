#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "detail/v71_trainer_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/kernels/v8_ffn_moe.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"

namespace hydra3::v71::mxfp8_detail {

struct Mxfp8GemmCallArgs {
    int m = 0;
    int n = 0;
    int k = 0;
    const std::uint8_t* a_e4m3 = nullptr;
    const std::uint8_t* a_sf = nullptr;
    const std::uint8_t* b_e4m3 = nullptr;
    const std::uint8_t* b_sf = nullptr;
};

// Note: v8_mxfp8_fwd_dx_sm120a accumulates into float* when accumulate_f32 == true
// and overwrites __nv_bfloat16* when accumulate_f32 == false. Zero the FP32 destination
// before each FP32-output GEMM so full Tensor Core FP32 precision is preserved cleanly.
inline void run_mxfp8_gemm(
    const Mxfp8GemmCallArgs& a,
    void* d_out,
    bool accumulate_f32,
    cudaStream_t stream
) {
    if (accumulate_f32) {
        const std::size_t out_bytes =
            static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.n) * sizeof(float);
        cuda_check(cudaMemsetAsync(d_out, 0, out_bytes, stream), "v71 mxfp8 zero f32 dst");
    }
    hydra3::kernels::v8::Fp8GemmConfig gemm_cfg{};
    gemm_cfg.m = a.m;
    gemm_cfg.n = a.n;
    gemm_cfg.k = a.k;
    gemm_cfg.a_type = hydra3::kernels::v8::V8Fp8ElemType::E4M3;
    gemm_cfg.b_type = hydra3::kernels::v8::V8Fp8ElemType::E4M3;
    gemm_cfg.scale_mode = hydra3::kernels::v8::V8Fp8ScaleGranularity::Native;
    gemm_cfg.is_dx = false;
    gemm_cfg.accumulate_f32 = accumulate_f32;
    gemm_cfg.deterministic_reduce = true;
    gemm_cfg.split_k = 1;

    hydra3::kernels::v8::Fp8GemmViews gemm_views{};
    gemm_views.a_fp8 = a.a_e4m3;
    gemm_views.sfa_ue8m0 = a.a_sf;
    gemm_views.b_fp8 = a.b_e4m3;
    gemm_views.sfb_ue8m0 = a.b_sf;
    gemm_views.bias_opt = nullptr;
    gemm_views.d_out = d_out;
    hydra3::kernels::v8::launch_v8_fp8_gemm_fwd_or_dx(gemm_cfg, gemm_views, stream);
}

struct V71FwdRunCtx {
    V71PolicyRunner* runner = nullptr;
    const V71PolicyParams* params = nullptr;
    V71ForwardWorkspace* ws = nullptr;
    cudaStream_t stream = nullptr;

    void lin(
        PrecisionMode mode,
        int m,
        int n,
        int k,
        const float* x,
        int w_id,
        int b_id,
        float* y
    ) const {
        const detail::V71LinearFwdArgs args{
            &runner->cublas(),
            mode,
            m,
            n,
            k,
            x,
            params->f32_ptr(w_id),
            (mode == PrecisionMode::Bf16Sr) ? params->bf16_ptr(w_id) : nullptr,
            (b_id >= 0) ? params->f32_ptr(b_id) : nullptr,
            y,
            (mode == PrecisionMode::Bf16Sr) ? ws->bf16_act_a : nullptr,
            false
        };
        detail::v71_linear_fwd(args, stream);
    }

    void f32_lin(int m, int n, int k, const float* x, int w_id, int b_id, float* y) const {
        lin(PrecisionMode::Fp32, m, n, k, x, w_id, b_id, y);
    }

    void rms(int rows, const float* x, int g_id, float* y, float* rstd) const {
        const V71ModelConfig& cfg = params->config();
        const float* g = (g_id >= 0) ? params->f32_ptr(g_id) : nullptr;
        kernels::launch_v71_rmsnorm_fwd(
            {rows, cfg.width, cfg.rms_eps, false},
            {x, g, y, rstd},
            stream
        );
    }

    void gelu(int rows, int cols, const float* x, int b_id, float* y) const {
        const float* b = (b_id >= 0) ? params->f32_ptr(b_id) : nullptr;
        kernels::launch_v71_gelu_erff_fwd(
            {rows, cols, b != nullptr},
            {x, b, y, nullptr, nullptr, nullptr},
            stream
        );
    }

    void attnres(int bt, int sublayer) const {
        const V71ModelConfig& cfg = params->config();
        const float* ar_q = params->f32_ptr(params->ids().attnres_q);
        const std::size_t q_off =
            static_cast<std::size_t>(sublayer) * static_cast<std::size_t>(cfg.width);
        kernels::launch_v71_sublayer_attnres_fwd(
            {bt, cfg.width, sublayer + 1, cfg.attnres_queries(), cfg.rms_eps},
            {ws->v_bank, ar_q + q_off, ws->sub_out, nullptr, nullptr},
            stream
        );
    }
};

}  // namespace hydra3::v71::mxfp8_detail
