#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace hydra3::v72::gh200 {

// Hopper (sm_90a) CUTLASS v4.9.0 fused SwiGLU FFN GEMM + EVT launchers.
// Compiled in a dedicated 90a-real TU (evt/v72_gh200_swiglu_evt.cu) with
// CUTLASS_ENABLE_GDC_FOR_SM90=1 (Hopper PDL) and Ping-Pong Persistent WGMMA.
// Returns false on non-sm_90a builds, when disabled via HYDRA3_GH200_SWIGLU_EVT=0,
// or on ineligible shape/alignment so callers fall back cleanly to cuBLASLt + v72_swiglu.

struct GateUpSwigluFwdEvtConfig {
    int rows = 0;  // M = batch * seq_len
    int ff = 0;  // F (half of gate_up width, multiple of 8)
    int width = 0;  // W (K dimension, multiple of 8)
};

struct GateUpSwigluFwdEvtViews {
    const __nv_bfloat16* x_bf16 = nullptr;  // [M, W] RowMajor
    const __nv_bfloat16* w_gate_up_bf16 =
        nullptr;  // [2*F, W] RowMajor (W_gate=[0..F), W_up=[F..2F))
    __nv_bfloat16* gate_up_bf16_out =
        nullptr;  // optional [M, 2*F] RowMajor (save_bwd: gate=[:,:F], up=[:,F:])
    __nv_bfloat16* act_bf16_out = nullptr;  // [M, F] RowMajor output = bf16(silu(gate) * up)
    __nv_bfloat16* up_scratch_bf16 =
        nullptr;  // optional [M, F] scratch when gate_up_bf16_out == nullptr
};

struct WdownDxSwigluBwdEvtConfig {
    int rows = 0;  // M = batch * seq_len
    int ff = 0;  // F (N dimension, multiple of 8)
    int width = 0;  // W (K dimension, multiple of 8)
};

struct WdownDxSwigluBwdEvtViews {
    const __nv_bfloat16* d_out_bf16 = nullptr;  // [M, W] RowMajor (d_delta_ffn)
    const __nv_bfloat16* w_down_bf16 = nullptr;  // [W, F] RowMajor
    const __nv_bfloat16* gate_up_bf16 = nullptr;  // [M, 2*F] RowMajor (gate=[:,:F], up=[:,F:])
    __nv_bfloat16* d_gate_up_bf16_out = nullptr;  // [M, 2*F] RowMajor (d_gate=[:,:F], d_up=[:,F:])
};

[[nodiscard]] bool v72_gh200_evt_available() noexcept;

[[nodiscard]] bool try_launch_v72_gateup_swiglu_fwd_evt_gh200(
    const GateUpSwigluFwdEvtConfig& cfg,
    const GateUpSwigluFwdEvtViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v72_wdown_dx_swiglu_bwd_evt_gh200(
    const WdownDxSwigluBwdEvtConfig& cfg,
    const WdownDxSwigluBwdEvtViews& v,
    cudaStream_t stream
);

}  // namespace hydra3::v72::gh200
