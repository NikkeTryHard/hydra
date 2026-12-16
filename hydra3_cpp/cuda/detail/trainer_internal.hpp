#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include "hydra3/cublas_ctx.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/trainer_bwd_g4.hpp"
#include "hydra3/trainer.hpp"

namespace hydra3::detail {

inline int encoder_chunk_count(
    const ModelConfig& cfg,
    int batch,
    bool run_fp8,
    bool is_train
) noexcept {
    if (cfg.width <= 256) {
        return is_train ? ((batch >= 768 && (batch % 32) == 0) ? 2 : 1)
                        : ((!run_fp8 && batch >= 768 && (batch % 32) == 0) ? 2 : 1);
    }
    const auto& prof = query_device_profile();
    const int target = is_train ? prof.enc_train_chunk_w512 : prof.enc_rollout_chunk_w512;
    if (batch > target && (batch % target) == 0) {
        return batch / target;
    }
    return 1;
}

void forward_bf16_model_encoder(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyForwardWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    int batch,
    bool run_fp8,
    cudaStream_t stream,
    ForwardDebugCapture* debug
);

void forward_bf16_critic(
    CublasLtContext& cublas,
    const PolicyParams& params,
    const __nv_bfloat16* encoded,
    __nv_bfloat16* critic_ln,
    float* critic_mean,
    float* critic_rstd,
    __nv_bfloat16* critic_h1_pre,
    __nv_bfloat16* critic_h1,
    float* values_f32,
    int batch,
    bool save_train,
    cudaStream_t stream
);

void forward_bf16_encoder(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyTrainWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    int batch,
    bool run_fp8,
    bool run_qkv_fp8,
    bool run_mxfp8_fused,
    cudaStream_t stream
);

void backward_bf16_encoder(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    int batch,
    bool run_fp8,
    cudaStream_t stream,
    cudaStream_t aux_stream,
    cudaEvent_t ev_fork,
    cudaEvent_t ev_join,
    CublasLtContext* cublas_aux = nullptr,
    const G4EncBwdEvents* g4_ev = nullptr
);

bool backward_bf16_encoder_fp8_layer(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    int l,
    int c,
    int b_ch,
    int bs_ch,
    bool run_qkv_fp8,
    bool run_mxfp8_fused,
    bool use_ff0_pre_i8,
    cudaStream_t stream,
    cudaStream_t aux_stream,
    cudaEvent_t ev_fork,
    cudaEvent_t ev_join
);

[[nodiscard]] bool should_use_qkv_fp8(const ModelConfig& cfg, bool run_fp8) noexcept;
void set_defer_scorer_unpack_for_capture(bool defer_unpack, bool acc_shared) noexcept;

// RAII guard for CUDA stream capture + intermediate cudaGraph_t ownership.
class StreamCaptureGuard {
public:
    StreamCaptureGuard(cudaStream_t stream, const char* begin_op) : stream_(stream) {
        cuda_check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), begin_op);
        capturing_ = true;
    }

    ~StreamCaptureGuard() {
        if (capturing_) {
            cudaGraph_t abandoned = nullptr;
            (void)cudaStreamEndCapture(stream_, &abandoned);
            if (abandoned != nullptr) {
                (void)cudaGraphDestroy(abandoned);
            }
        }
        if (graph_ != nullptr) {
            (void)cudaGraphDestroy(graph_);
        }
    }

    StreamCaptureGuard(const StreamCaptureGuard&) = delete;
    StreamCaptureGuard& operator=(const StreamCaptureGuard&) = delete;
    StreamCaptureGuard(StreamCaptureGuard&&) = delete;
    StreamCaptureGuard& operator=(StreamCaptureGuard&&) = delete;

    [[nodiscard]] cudaGraph_t end(const char* end_op) {
        capturing_ = false;
        cuda_check(cudaStreamEndCapture(stream_, &graph_), end_op);
        return graph_;
    }

private:
    cudaStream_t stream_ = nullptr;
    cudaGraph_t graph_ = nullptr;
    bool capturing_ = false;
};

struct WsCaptureGuard {
    PolicyTrainWorkspace& ws;

    WsCaptureGuard(
        PolicyTrainWorkspace& w,
        CublasLtContext* aux,
        bool overwrite_c0,
        bool defer_unpack,
        bool acc_shared,
        const float* anchor_kl_ptr
    )
        : ws(w) {
        ws.cublas_aux_ptr = aux;
        ws.overwrite_enc_dw_on_c0 = overwrite_c0;
        ws.d_anchor_kl_coef_ptr = anchor_kl_ptr;
        set_defer_scorer_unpack_for_capture(defer_unpack, acc_shared);
    }

    ~WsCaptureGuard() {
        ws.cublas_aux_ptr = nullptr;
        ws.overwrite_enc_dw_on_c0 = false;
        ws.d_anchor_kl_coef_ptr = nullptr;
        set_defer_scorer_unpack_for_capture(false, false);
    }

    WsCaptureGuard(const WsCaptureGuard&) = delete;
    WsCaptureGuard& operator=(const WsCaptureGuard&) = delete;
    WsCaptureGuard(WsCaptureGuard&&) = delete;
    WsCaptureGuard& operator=(WsCaptureGuard&&) = delete;
};

inline void destroy_policy_trainer_handles(
    cudaStream_t& aux_stream,
    cudaEvent_t& ev_fork,
    cudaEvent_t& ev_join,
    cudaEvent_t (&ev_res_done_g4)[2],
    cudaEvent_t (&ev_a_done_g4)[2],
    cudaEvent_t& ev_dz_done_g4
) noexcept {
    auto destroy_ev = [](cudaEvent_t& ev) noexcept {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    };
    destroy_ev(ev_dz_done_g4);
    for (int i = 0; i < 2; ++i) {
        destroy_ev(ev_a_done_g4[i]);
        destroy_ev(ev_res_done_g4[i]);
    }
    destroy_ev(ev_join);
    destroy_ev(ev_fork);
    if (aux_stream != nullptr) {
        (void)cudaStreamDestroy(aux_stream);
        aux_stream = nullptr;
    }
}

}  // namespace hydra3::detail
