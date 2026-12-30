#pragma once

#include "ddp_internal.cuh"

namespace hydra3::v72::ddp {

struct DistillRankCtx {
    DistillRankCtx() = default;
    DistillRankCtx(const DistillRankCtx&) = delete;
    DistillRankCtx& operator=(const DistillRankCtx&) = delete;

    int rank = 0;
    int dev = 0;
    cudaStream_t stream = nullptr;
    std::unique_ptr<mahcu::CudaBatch> batch;
    std::unique_ptr<hydra3::v71::V71PolicyParams> teacher;
    std::unique_ptr<hydra3::v71::V71ForwardWorkspace> teacher_ws;
    std::unique_ptr<hydra3::v71::V71PolicyRunner> teacher_runner;
    V72ModelParams student;
    V72ModelWorkspace ws;
    V72OptState opt;

    std::uint16_t *tok71_bf16 = nullptr, *tok72_pub = nullptr, *tok72_priv = nullptr;
    float *tok71_f32 = nullptr, *b1_counts = nullptr, *b1_rows = nullptr, *b1_cols = nullptr;
    float *b2_wait = nullptr, *b2_danger = nullptr, *t_logits = nullptr, *t_v4c = nullptr;
    float *rank4_soft_tgt = nullptr, *loss7 = nullptr;
    std::int8_t *desc_dense = nullptr, *desc_compact = nullptr;
    U32 *offsets = nullptr, *d_tc = nullptr, *events_u32 = nullptr;
    std::uint8_t* lc = nullptr;
    std::int32_t *ev_lens = nullptr, *actions = nullptr;
    U64 *b2_wait_u64 = nullptr, *b2_danger_u64 = nullptr;
    U32* h_tc_pin = nullptr;
    float* h_loss_pin = nullptr;
    U32 cap_cands = 0U;
    int tick_count = 0;
    U64 rng_tick = 0ULL;
    U64 base_seed = 0ULL;
    U64 reset_epoch = 1ULL;

    U64 next_epoch_seed() noexcept {
        const U64 e = reset_epoch++;
        return mahcu::mix_u64(
            mahcu::mix_u64(base_seed) ^
            mahcu::mix_u64(e * static_cast<U64>(0x9E3779B97F4A7C15ULL) + 0xDD157201ULL)
        );
    }

    void init(
        int r,
        int d,
        const V72DistillConfig& cfg,
        const V72ModelConfig& mcfg,
        const mahcu::Tables& tbl
    );

    ~DistillRankCtx();
};

}  // namespace hydra3::v72::ddp
