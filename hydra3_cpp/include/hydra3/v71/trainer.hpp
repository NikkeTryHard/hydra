#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/cublas_ctx.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"

namespace hydra3::v71::kernels {
struct AdamWMetaSpan;
}  // namespace hydra3::v71::kernels

namespace hydra3::v71 {

struct V71OptimConfig {
    OptimizerKind kind = OptimizerKind::CautiousAdamW;
    float lr_enc = 3.0e-4F;
    float lr_scorer = 3.0e-4F;
    float lr_critic = 3.0e-4F;
    float min_lr_ratio = 0.05F;
    float beta1 = 0.9F;
    float beta2 = 0.95F;
    float eps = 1.0e-8F;
    float weight_decay = 0.01F;
    float anchor_wd = 0.0F;
    float max_grad_norm = 1.0F;
    int grad_accum = 1;
    bool cautious = true;
    std::uint64_t sr_seed = 0x517CC1B727220A95ULL;
    float weight_decay_critic = -1.0F;
    float norm_wd = 0.0F;
    bool cautious_wd = false;
    float grad_scale = 1.0F;
};

class V71OptimState {
public:
    explicit V71OptimState(const V71PolicyParams& params);

    void zero_grad(cudaStream_t stream = nullptr);
    void zero_grad_non_gemm(cudaStream_t stream = nullptr);
    void reset_moments(cudaStream_t stream = nullptr);

    [[nodiscard]] float* grad_base() noexcept {
        return d_grad_;
    }

    [[nodiscard]] const float* grad_base() const noexcept {
        return d_grad_;
    }

    [[nodiscard]] float* grad_ptr(const V71PolicyParams& p, int id) noexcept {
        return d_grad_ + p.specs()[static_cast<std::size_t>(id)].offset_elems;
    }

    [[nodiscard]] float* m_base() noexcept {
        return d_m_;
    }

    [[nodiscard]] const float* m_base() const noexcept {
        return d_m_;
    }

    [[nodiscard]] float* v_base() noexcept {
        return d_v_;
    }

    [[nodiscard]] const float* v_base() const noexcept {
        return d_v_;
    }

    [[nodiscard]] float* grad_norm_sq() noexcept {
        return d_norm_sq_;
    }

    [[nodiscard]] std::uint32_t* nonfinite_flag() noexcept {
        return d_nonfinite_;
    }

    [[nodiscard]] float* muon_scratch() noexcept {
        return d_muon_scratch_;
    }

    [[nodiscard]] std::uint32_t step() const noexcept {
        return step_;
    }

    void set_step(std::uint32_t s) noexcept {
        step_ = s;
    }

    void inc_step() noexcept {
        ++step_;
    }

    [[nodiscard]] const kernels::AdamWMetaSpan* meta_spans() const noexcept {
        return d_meta_spans_;
    }

    [[nodiscard]] int num_meta_spans() const noexcept {
        return num_meta_spans_;
    }

private:
    std::size_t total_numel_ = 0U;
    std::uint32_t step_ = 0U;
    GpuArena arena_;
    float* d_grad_ = nullptr;
    float* d_m_ = nullptr;
    float* d_v_ = nullptr;
    float* d_norm_sq_ = nullptr;
    std::uint32_t* d_nonfinite_ = nullptr;
    float* d_muon_scratch_ = nullptr;
    kernels::AdamWMetaSpan* d_meta_spans_ = nullptr;
    int num_meta_spans_ = 0;
    std::vector<std::pair<std::size_t, std::size_t>> non_gemm_grad_spans_;
};

struct V71BlockActs {
    float* x_attn_in = nullptr;  // [B*T, W]
    float* ln_attn = nullptr;  // [B*T, W]
    float* ln_attn_rstd = nullptr;  // [B*T]
    float* qgkv = nullptr;  // [B*T, 4W]
    float* q_norm = nullptr;  // [B*T, W]
    float* k_norm = nullptr;  // [B*T, W]
    float* q_rstd = nullptr;  // [B*T, H]
    float* k_rstd = nullptr;  // [B*T, H]
    float* attn_raw = nullptr;  // [B*T, W]
    float* attn_lse = nullptr;  // [B, H, T]
    float* attn_gated = nullptr;  // [B*T, W]
    float* attn_out_pre = nullptr;  // [B*T, W]
    float* attn_post_rstd = nullptr;  // [B*T]

    float* x_ff_in = nullptr;  // [B*T, W]
    float* ln_ff = nullptr;  // [B*T, W]
    float* ln_ff_rstd = nullptr;  // [B*T]
    float* ff_pre = nullptr;  // [B*T, F]
    float* ff_act = nullptr;  // [B*T, F]
    float* ff_out_pre = nullptr;  // [B*T, W]
    float* ff_post_rstd = nullptr;  // [B*T]

    // Optional G4 Bf16Sr saved GEMM input activations (nullptr unless is_g4 && Bf16Sr)
    __nv_bfloat16* ln_attn_bf16 = nullptr;  // [B*T, W]
    __nv_bfloat16* attn_gated_bf16 = nullptr;  // [B*T, W]
    __nv_bfloat16* ln_ff_bf16 = nullptr;  // [B*T, W]
    __nv_bfloat16* ff_act_bf16 = nullptr;  // [B*T, F]

    // Wave 4 G4 Bf16Sr saved encoder intermediates (nullptr unless is_g4 && Bf16Sr)
    __nv_bfloat16* qgkv_bf16 = nullptr;  // [B*T, 4W]
    __nv_bfloat16* q_norm_bf16 = nullptr;  // [B*T, W]
    __nv_bfloat16* k_norm_bf16 = nullptr;  // [B*T, W]
    __nv_bfloat16* attn_raw_bf16 = nullptr;  // [B*T, W]
    __nv_bfloat16* attn_out_pre_bf16 = nullptr;  // [B*T, W]
    __nv_bfloat16* ff_pre_bf16 = nullptr;  // [B*T, F]
    __nv_bfloat16* ff_out_pre_bf16 = nullptr;  // [B*T, W]

    // Wave 5 G4 Bf16Sr saved AttnRes inputs (nullptr unless is_g4 && Bf16Sr)
    __nv_bfloat16* x_attn_in_bf16 = nullptr;  // [B*T, W]
    __nv_bfloat16* x_ff_in_bf16 = nullptr;  // [B*T, W]

    // Per-block flag recording whether ff_pre_bf16 already includes ff0_b (H100 FF0 EVT).
    bool h100_ff_pre_has_bias = false;
};

struct V71TrainWorkspace {
    V71ModelConfig cfg{};
    PrecisionMode precision = PrecisionMode::Fp32;
    int max_batch = 0;
    int max_cands = 0;
    bool save_gemm_acts = true;

    GpuArena f32_arena;
    GpuArena bf16_arena;  // 0 bytes when precision != Bf16Sr!

    // Stem + Full 16-sublayer AttnRes state bank (strict IEEE FP32)
    float* stem_pre_norm = nullptr;  // [B*T, W]
    float* stem_rstd = nullptr;  // [B*T]
    float* v_bank = nullptr;  // [2*D + 1, B*T, W]
    float* alpha_bank = nullptr;  // [2*D + 1, B*T, 2*D + 1]
    float* rstd_bank = nullptr;  // [2*D + 1, B*T, 2*D + 1]
    float* enc_pre_final = nullptr;  // [B*T, W]
    float* enc_final_rstd = nullptr;  // [B*T]
    float* enc_final = nullptr;  // [B*T, W]
    std::vector<V71BlockActs> blocks;

    // Scorer saved activations
    float* edit_in = nullptr;  // [max_cands, 6W]
    float* edit_pre = nullptr;  // [max_cands, W]
    float* edit_act = nullptr;  // [max_cands, W]
    float* desc_in = nullptr;  // [max_cands, 4W]
    float* desc_out = nullptr;  // [max_cands, W]
    float* score_n0 = nullptr;  // [max_cands, W]
    float* score_n0_rstd = nullptr;  // [max_cands]
    float* score_h1_pre = nullptr;  // [max_cands, W]
    float* score_h1 = nullptr;  // [max_cands, W]
    float* score_h1_rstd = nullptr;  // [max_cands]
    float* z_raw = nullptr;  // [max_cands]
    float* logits = nullptr;  // [max_cands]

    // PMA-4 + SimBaV2 critic saved activations
    float* pma_k = nullptr;  // [B*T, W]
    float* pma_v = nullptr;  // [B*T, W]
    float* pma_probs = nullptr;  // [B, H, ps, T]
    float* pma_pool = nullptr;  // [B, ps*W]
    float* critic_h0 = nullptr;  // [B, W]
    float* critic_h1_pre = nullptr;  // [B, W]
    float* critic_h1 = nullptr;  // [B, W]
    float* critic_res = nullptr;  // [B, W]
    float* critic_inv_norm = nullptr;  // [B]
    float* critic_out = nullptr;  // [B, W]
    float* value_4c = nullptr;  // [B, 4]
    float* value_hl = nullptr;  // [B, 21]

    // Belief saved activations (when enable_belief_heads)
    float* b1_tile = nullptr;  // [B, 34, R]
    float* b1_seat = nullptr;  // [B, 4, R]
    float* b1_logits = nullptr;  // [B, 34, 4]
    float* b2a_logits = nullptr;  // [B, 3]
    float* b2b_tile = nullptr;  // [B, 34, R]
    float* b2b_seat = nullptr;  // [B, 3, R]
    float* b2b_logits = nullptr;  // [B, 3, 34]
    float* b3_in = nullptr;  // [B, 2W]
    float* b3_pre = nullptr;  // [B, 256]
    float* b3_act = nullptr;  // [B, 256]
    float* b3_hl_logits = nullptr;  // [B, 21]
    float* b3_cls_logits = nullptr;  // [B, 4]

    // Backward scratch buffers (strict FP32)
    float* dv_bank = nullptr;  // [2*D + 1, B*T, W]
    float* dy_sub_bank = nullptr;  // [2*D + 1, B*T, W]
    float* mean_da_bank = nullptr;  // [2*D + 1, B*T]: dot(dy_q, y_q) for O(D^2) AttnRes pull bwd
    float* dx_tmp0 = nullptr;  // [B*T, W]
    float* dx_tmp1 = nullptr;  // [B*T, W]
    float* dqgkv = nullptr;  // [B*T, 4W]
    float* dq_norm = nullptr;  // [B*T, W]
    float* dk_norm = nullptr;  // [B*T, W]
    float* dff_tmp = nullptr;  // [B*T, F]
    float* d_edit_in = nullptr;  // [max_cands, 6W]
    float* d_desc_in = nullptr;  // [max_cands, 4W]
    float* d_cand_w0 = nullptr;  // [max_cands, W]
    float* d_cand_w1 = nullptr;  // [max_cands, W]
    float* d_enc_h = nullptr;  // [B*T, W]
    float* d_pma_pool = nullptr;  // [B, ps*W]
    float* d_critic_w0 = nullptr;  // [B, W]
    float* d_critic_w1 = nullptr;  // [B, W]

    // Optional BF16 GEMM input scratch & G4 saved banks (nullptr when precision != Bf16Sr!)
    __nv_bfloat16* bf16_a = nullptr;
    __nv_bfloat16* bf16_b = nullptr;
    __nv_bfloat16* bf16_dy_alt = nullptr;  // ping-pong dY BF16 buffer (G4 Bf16Sr only)
    __nv_bfloat16* v_bank_bf16 = nullptr;  // [2*D + 1, B*T, W] (G4 Bf16Sr only)
    __nv_bfloat16* dy_sub_bank_bf16 = nullptr;  // [2*D + 1, B*T, W] (G4 Bf16Sr only)
    __nv_bfloat16* ar_coeff_bf16 = nullptr;  // [2*D + 1, B*T] (G4 Bf16Sr only)
    __nv_bfloat16* ar_coeff_bf16_alt = nullptr;  // [2*D + 1, B*T] async dQ ping-pong (G4 Bf16Sr)
    __nv_bfloat16* enc_pre_final_bf16 = nullptr;  // [B*T, W] (G4 Bf16Sr only)
    __nv_bfloat16* dx_tmp0_bf16 = nullptr;  // [B*T, W] (G4 Bf16Sr only)
    __nv_bfloat16* dff_tmp_bf16 = nullptr;  // [B*T, F] (G4 Bf16Sr only)
    __nv_bfloat16* dx_tmp1_bf16 = nullptr;  // [B*T, W] (G4 Bf16Sr only)
    // Wave 6 G4 BF16 QK-grad & zero-cast Scorer activations (nullptr unless is_g4 && Bf16Sr):
    __nv_bfloat16* dq_norm_bf16 = nullptr;  // [B*T, W]
    __nv_bfloat16* dk_norm_bf16 = nullptr;  // [B*T, W]
    __nv_bfloat16* edit_in_bf16 = nullptr;  // [max_cands, 6W]
    __nv_bfloat16* desc_in_bf16 = nullptr;  // [max_cands, 4W]
    __nv_bfloat16* edit_act_bf16 = nullptr;  // [max_cands, W]
    __nv_bfloat16* score_n0_bf16 = nullptr;  // [max_cands, W]

    // Wave H5 Hopper active-row critic compaction & encoder strip-tiling state (0 / nullptr on non-H100):
    float* enc_crit_compact = nullptr;  // [crit_compact_cap * T, W]
    float* d_enc_crit_compact = nullptr;  // [crit_compact_cap * T, W]
    float* value_4c_compact = nullptr;  // [crit_compact_cap, 4]
    float* d_val4_compact = nullptr;  // [crit_compact_cap, 4]
    int crit_compact_cap = 0;
    int h100_enc_strip_active = 0;  // 0 => unstriped; >0 => B_strip used by forward()
    // Wave H6 Hopper dynamic work-stealing counter [2*H] & zero-memset state:
    std::uint32_t* attn_work_ctr = nullptr;
    bool d_enc_h_prezeroed = false;
    bool h100_dw_overwrite_active = false;

    V71TrainWorkspace(
        V71ModelConfig cfg_in,
        int max_batch_in,
        int max_cands_in,
        PrecisionMode precision_in = PrecisionMode::Fp32,
        bool force_crit_compact = false
    );

    [[nodiscard]] std::size_t bf16_arena_bytes() const noexcept {
        return bf16_arena.bytes();
    }
};

struct V71BackwardGrads {
    const float* d_logits = nullptr;  // [cand_cap]
    const float* d_value_4c = nullptr;  // [B, 4]
    const float* d_value_hl = nullptr;  // [B, 21] optional
    const float* d_b1_logits = nullptr;  // [B, 34, 4] optional
    const float* d_b2a_logits = nullptr;  // [B, 3] optional
    const float* d_b2b_logits = nullptr;  // [B, 3, 34] optional
    const float* d_b3_hl = nullptr;  // [B, 21] optional
    const float* d_b3_cls = nullptr;  // [B, 4] optional
    bool detach_critic_enc = false;
    bool zero_grad_first = false;
};

struct V71EncBwdRange {
    int block_hi = -1;  // inclusive; < 0 => cfg.depth - 1
    int block_lo = 0;  // inclusive; if block_lo > block_hi, block loop is skipped
    bool run_final_norm = true;
    bool run_stem = true;
    bool run_ffn = true;
    bool run_attn = true;
};

class V71PolicyTrainer {
public:
    explicit V71PolicyTrainer(
        std::size_t cublas_ws_bytes = 32U * 1024U * 1024U,
        bool allow_inplace_reduction = false
    );
    ~V71PolicyTrainer();

    V71PolicyTrainer(const V71PolicyTrainer&) = delete;
    V71PolicyTrainer& operator=(const V71PolicyTrainer&) = delete;
    V71PolicyTrainer(V71PolicyTrainer&&) = delete;
    V71PolicyTrainer& operator=(V71PolicyTrainer&&) = delete;

    [[nodiscard]] CublasLtContext& cublas() noexcept {
        return cublas_;
    }

    void ensure_aux_ready();

    [[nodiscard]] CublasLtContext* aux_cublas() noexcept {
        return aux_cublas_.get();
    }

    [[nodiscard]] cudaStream_t aux_stream() const noexcept {
        return aux_stream_;
    }

    // Shares exact same forward kernel sequence as V71PolicyRunner -> ep0_init_kl == 0.0!
    void forward(
        const V71PolicyParams& params,
        V71TrainWorkspace& ws,
        const V71ForwardInputs& in,
        cudaStream_t stream = nullptr
    );

    // Evaluates only the optional B1/B2a/B2b/B3 belief heads from a precomputed [batch, 39, W]
    // encoder output (reusing V71PolicyRunner's encoder output during validation without re-running
    // the transformer stack).
    void forward_belief_from_enc(
        const V71PolicyParams& params,
        V71TrainWorkspace& ws,
        const float* enc_final,
        int batch,
        cudaStream_t stream = nullptr
    );

    void backward(
        const V71PolicyParams& params,
        V71TrainWorkspace& ws,
        V71OptimState& optim,
        const V71ForwardInputs& in,
        const V71BackwardGrads& grads,
        cudaStream_t stream = nullptr
    );

    // Split backward entrypoints for overlapped bucketed DDP AllReduce (zero behavioral change
    // vs backward() when followed by contiguous backward_encoder_range calls).
    // Returns true if encoder gradients were produced (i.e. backward_encoder_range should run).
    [[nodiscard]] bool backward_heads(
        const V71PolicyParams& params,
        V71TrainWorkspace& ws,
        V71OptimState& optim,
        const V71ForwardInputs& in,
        const V71BackwardGrads& grads,
        cudaStream_t stream = nullptr
    );

    void backward_encoder_range(
        const V71PolicyParams& params,
        V71TrainWorkspace& ws,
        V71OptimState& optim,
        const V71ForwardInputs& in,
        V71EncBwdRange range,
        cudaStream_t stream = nullptr
    );

    // Executes global grad-norm check + Cautious-AdamW (or MuonClip/Pion) + Fair Cast SR sync.
    void optimizer_step(
        V71PolicyParams& params,
        V71OptimState& optim,
        const V71OptimConfig& opt_cfg,
        const V71PolicyParams* anchor_params = nullptr,
        cudaStream_t stream = nullptr
    );

private:
    void release_aux_resources() noexcept;

    CublasLtContext cublas_;
    bool allow_inplace_reduction_ = false;
    std::unique_ptr<CublasLtContext> aux_cublas_;
    cudaStream_t aux_stream_ = nullptr;
    // Slots [0..1] synchronize dY/dW ping-pong buffers; slots [2..3] synchronize async dQ coeff
    // ping-pong buffers (ar_coeff_bf16 / ar_coeff_bf16_alt) inside V71EncBwdW3Ctx.
    cudaEvent_t ev_dy_ready_[4]{nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t ev_dw_free_[4]{nullptr, nullptr, nullptr, nullptr};
};

struct V71MinibatchStepStats {
    float grad_norm = 0.0F;
    bool skipped_nonfinite = false;
    bool stepped = false;
    std::uint32_t opt_step = 0U;
    std::uint32_t cand_overflow_count = 0U;
};

class V71GraphedMinibatchTrainer {
public:
    V71GraphedMinibatchTrainer(
        V71PolicyTrainer& trainer,
        V71TrainWorkspace& ws,
        V71OptimState& optim
    );

    // Executes one microbatch (accumulating grads cleanly over `opt_cfg.grad_accum` steps,
    // handling `drop_small_tail`, dynamic `cand_cap` overflow check, and sticky-NaN quarantine).
    V71MinibatchStepStats run_microbatch(
        V71PolicyParams& params,
        const V71ForwardInputs& in,
        const V71BackwardGrads& grads,
        const V71OptimConfig& opt_cfg,
        int micro_idx,
        bool force_step,
        const V71PolicyParams* anchor_params = nullptr,
        cudaStream_t stream = nullptr
    );

private:
    V71PolicyTrainer* trainer_ = nullptr;
    V71TrainWorkspace* ws_ = nullptr;
    V71OptimState* optim_ = nullptr;
    int accum_count_ = 0;
};

}  // namespace hydra3::v71
