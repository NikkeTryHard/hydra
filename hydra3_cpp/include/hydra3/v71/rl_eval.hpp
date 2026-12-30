#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <span>

#include "hydra3/evaluator.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"
#include "mahcu/tables.hpp"

namespace hydra3::v71 {

struct V71EvalResult {
    EvalResult core{};
    double cand_win_per_game = 0.0;
    double ref_win_per_game = 0.0;
    double d_win = 0.0;
    double d_houjuu = 0.0;
    double cand_opp_riichi_call_rate = 0.0;
    double ref_opp_riichi_call_rate = 0.0;
    std::array<double, 4> cand_fuuro_by_round{};  // East1-2, East3-4, South1-2, South3-4+
    std::array<double, 4> ref_fuuro_by_round{};
};

struct V71OorasuOptions;

[[nodiscard]] V71EvalResult evaluate_v71_paired_gpu(
    const mahcu::Tables& tables,
    const V71PolicyParams& candidate,
    const V71PolicyParams& reference,
    V71PolicyRunner& runner,
    int blocks,
    std::uint64_t seed,
    PrecisionMode eval_precision = PrecisionMode::Fp32,
    int cohort_blocks = 64,
    cudaStream_t stream = nullptr,
    const V71OorasuOptions* cand_oorasu = nullptr
);

// Bit-exact multi-GPU paired evaluation: shards wall blocks [0, blocks) contiguously across
// `device_ids` (one thread per GPU) and merges partial results in exact block order.
[[nodiscard]] V71EvalResult evaluate_v71_paired_multi_gpu(
    const mahcu::Tables& tables,
    std::span<const V71PolicyParams* const> candidates,
    std::span<const V71PolicyParams* const> references,
    std::span<V71PolicyRunner* const> runners,
    std::span<const int> device_ids,
    int blocks,
    std::uint64_t seed,
    PrecisionMode eval_precision = PrecisionMode::Fp32,
    int cohort_blocks = 64,
    std::span<const cudaStream_t> streams = {},
    const V71OorasuOptions* cand_oorasu = nullptr
);

}  // namespace hydra3::v71
