#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>

#include "hydra3/cublas_ctx.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71::detail {

struct V71LinearFwdArgs {
    CublasLtContext* cublas = nullptr;
    PrecisionMode precision = PrecisionMode::Fp32;
    int m = 0;
    int n = 0;
    int k = 0;
    const float* x_f32 = nullptr;
    const float* w_f32 = nullptr;
    const __nv_bfloat16* w_bf16 = nullptr;
    const float* bias_f32 = nullptr;
    float* y_f32 = nullptr;
    __nv_bfloat16* bf16_x = nullptr;
    bool accumulate = false;
};

struct V71BwdLinearArgs {
    CublasLtContext* cublas = nullptr;
    PrecisionMode mode = PrecisionMode::Fp32;
    int m = 0;
    int n = 0;
    int k = 0;
    const float* dy = nullptr;
    const float* x_or_w_f32 = nullptr;
    const __nv_bfloat16* w_bf16 = nullptr;
    const __nv_bfloat16* x_bf16 = nullptr;
    float* out_f32 = nullptr;
    __nv_bfloat16* bf16_a = nullptr;
    __nv_bfloat16* bf16_b = nullptr;
    bool accumulate = false;
    bool dy_already_bf16 = false;
};

struct V71TrainerFwdEncCtx {
    CublasLtContext* cublas = nullptr;
    const V71PolicyParams* params = nullptr;
    V71TrainWorkspace* ws = nullptr;
    cudaStream_t stream = nullptr;
    cudaStream_t aux_stream = nullptr;
    const cudaEvent_t* ev_dy_ready = nullptr;
    const cudaEvent_t* ev_dw_free = nullptr;
};

struct V71TrainerLinFwdArgs {
    CublasLtContext* cublas = nullptr;
    const V71PolicyParams* params = nullptr;
    bool precast = false;
    bool h100_tf32 = false;
    bool h100_fp32 = false;
    PrecisionMode mode = PrecisionMode::Fp32;
    int m = 0;
    int n = 0;
    int k = 0;
    const float* x = nullptr;
    __nv_bfloat16* x_bf16 = nullptr;
    int w_id = -1;
    int b_id = -1;
    float* y = nullptr;
};

struct V71EncBwdW3Ctx {
    CublasLtContext* cublas = nullptr;
    CublasLtContext* aux_cublas = nullptr;
    const V71PolicyParams* params = nullptr;
    V71TrainWorkspace* ws = nullptr;
    V71OptimState* opt = nullptr;
    cudaStream_t stream = nullptr;
    cudaStream_t aux_stream = nullptr;
    const cudaEvent_t* ev_dy_ready = nullptr;
    const cudaEvent_t* ev_dw_free = nullptr;
};

// Forward / helper kernels (defined in v71_model_fwd.cu)
void v71_gather_token_slice(
    const float* enc_h,
    float* out,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t s
);
void v71_gather_b3_pair(const float* enc_h, float* b3_in, int batch, int width, cudaStream_t s);
void v71_add_bias_f32(float* y, const float* bias, int rows, int cols, cudaStream_t s);
void v71_add_roles_f32(
    float* stem,
    const float* roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t s
);
void v71_add_inplace_f32(float* dst, const float* src, std::size_t numel, cudaStream_t s);
void v71_linear_fwd(const V71LinearFwdArgs& a, cudaStream_t s);

// Trainer forward helpers (defined in trainer_fwd.cu and trainer_fwd_enc.cu)
void v71_linear_fwd_precast_bf16(const V71LinearFwdArgs& a, cudaStream_t s);
void v71_trainer_lin_fwd(const V71TrainerLinFwdArgs& a, cudaStream_t s);
void v71_trainer_forward_encoder(const V71TrainerFwdEncCtx& ctx, const V71ForwardInputs& in);
void v71_pin_h100_l2_window(
    cudaStream_t stream,
    void* base_ptr,
    std::size_t num_bytes,
    bool is_h100
) noexcept;
[[nodiscard]] bool h100_attn_store_raw() noexcept;
[[nodiscard]] V71BlockActs v71_slice_block_acts(
    const V71BlockActs& src,
    int strip_idx,
    int strip_b,
    int width,
    int heads,
    int ff
) noexcept;

// Trainer workspace scatter helpers (defined in v71_trainer_ws.cu)
void v71_scatter_add_token_slice(
    const float* d_slice,
    float* d_enc_h,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t s
);
void v71_scatter_add_b3_pair(
    const float* d_b3_in,
    float* d_enc_h,
    int batch,
    int width,
    cudaStream_t s
);

// Model params backward helpers (defined in v71_model_params.cu)
void v71_bias_bwd_accum(const float* dy, float* dbias, int rows, int cols, cudaStream_t s);
void v71_scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s);
void v71_roles_bwd_accum(
    const float* d_stem,
    float* d_roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t s
);

// Trainer loop linear backward & G4 encoder backward helpers (trainer_loop.cu, trainer_loop_bwd.cu)
void v71_linear_bwd_dx(const V71BwdLinearArgs& a, cudaStream_t s);
void v71_linear_bwd_dw(const V71BwdLinearArgs& a, cudaStream_t s);
void v71_backward_encoder_w3_g4_range(
    const V71EncBwdW3Ctx& ctx,
    const V71ForwardInputs& in,
    V71EncBwdRange range
);
void v71_backward_encoder_w3_g4(const V71EncBwdW3Ctx& ctx, const V71ForwardInputs& in);

}  // namespace hydra3::v71::detail
