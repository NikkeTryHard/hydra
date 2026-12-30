#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "hydra3/v71/model.hpp"

namespace hydra3::v71 {

struct V71RunnerScope {
    const V71PolicyParams& params;
    V71ForwardWorkspace& ws;
    CublasLtContext& cublas_;
    cudaStream_t stream;
    const V71ModelConfig& cfg;
    const V71ParamIds& ids;
    PrecisionMode prec;
    bool g4_bf16;
    bool is_h100;
    bool h100_tf32;
    bool h100_fp32;
    bool h100_f32_ops;
    PrecisionMode head_prec;
    int B;
    int BT;
    int W;
    int H;
    int HD;
    int F;
    int Q_ar;
    bool g4_w3;
    bool g4_w4;
    std::size_t w_sz;
    std::size_t bt_w;
    const float* ar_q;

    V71RunnerScope(
        const V71PolicyParams& params_in,
        V71ForwardWorkspace& ws_in,
        CublasLtContext& cublas_in,
        int batch,
        cudaStream_t stream_in
    );

    const float* pw(int id) const noexcept;
    void lin_impl(
        bool precast,
        PrecisionMode mode,
        int m,
        int n,
        int k,
        const float* x,
        int w_id,
        int b_id,
        float* y
    );
    void lin(PrecisionMode mode, int m, int n, int k, const float* x, int w_id, int b_id, float* y);
    void lin_pre(int m, int n, int k, const float* x, int w_id, int b_id, float* y);
    void lin_pre_bf16_out(
        int m,
        int n,
        int k,
        const __nv_bfloat16* x_bf,
        int w_id,
        __nv_bfloat16* y_bf
    );
    void f32_lin(int m, int n, int k, const float* x, int w_id, int b_id, float* y);
    void hd_lin(int m, int n, int k, const float* x, int w_id, int b_id, float* y);
    void rms(int rows, const float* x, int g_id, float* y, float* rstd, bool fuse = false);
    void gelu(int rows, int cols, const float* x, int b_id, float* y, bool fuse = false);
    void attnres_rms(int s_idx, int g_id, float* ln_f32, bool is_final);
    void post_norm(const float* x, const __nv_bfloat16* x_bf, int g_id, int bank_idx);

    void run_encoder(const V71ForwardInputs& in, const V71ForwardOutputs& out);
    void run_scorer(const V71ForwardInputs& in, const V71ForwardOutputs& out);
    void run_critic(const V71ForwardInputs& in, const V71ForwardOutputs& out);
    void run_belief(const V71ForwardInputs& in, const V71ForwardOutputs& out);
};

}  // namespace hydra3::v71
