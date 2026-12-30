#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/oorasu_pmcpa.hpp"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"
#include "mahcu/cuda_batch.hpp"

namespace hydra3::v71::eval_detail {

inline constexpr auto kD2H = cudaMemcpyDeviceToHost;
inline constexpr auto kH2D = cudaMemcpyHostToDevice;
inline constexpr auto kD2D = cudaMemcpyDeviceToDevice;

inline void cp(void* d, const void* s, std::size_t n, cudaMemcpyKind k, cudaStream_t st) {
    if (n > 0U) {
        cuda_check(cudaMemcpyAsync(d, s, n, k, st), "eval v71 memcpy");
    }
}

[[nodiscard]] inline bool workspace_configs_match(
    const V71ModelConfig& a,
    const V71ModelConfig& b
) noexcept {
    return a.depth == b.depth && a.width == b.width && a.heads == b.heads && a.ff == b.ff &&
        a.token_width == b.token_width && a.pma_seeds == b.pma_seeds &&
        a.critic_classes == b.critic_classes && a.hl_gauss_bins == b.hl_gauss_bins &&
        a.is_priv_critic == b.is_priv_critic && a.enable_belief_heads == b.enable_belief_heads;
}

struct SideCombat {
    std::uint64_t ron = 0U, tsumo = 0U, houjuu = 0U, rii_opp = 0U, rii_take = 0U;
    std::uint64_t call_opp = 0U, call_take = 0U, orii_opp = 0U, orii_take = 0U;
    std::uint64_t tedashi = 0U, tsumogiri = 0U;
    std::array<std::uint64_t, 4> round_dec{};
    std::array<std::uint64_t, 4> round_call{};
};

struct EvalState {
    GpuArena arena;
    mahcu::CompactArchiveViews turn{};
    kernels::BcV71GatherViews gv{};
    kernels::BcV71GatherViews gv_cand{};
    std::uint32_t* d_idx = nullptr;
    std::uint32_t* d_cand_rows = nullptr;
    std::uint32_t* d_ref_rows = nullptr;
    std::uint32_t* d_eval_counts = nullptr;
    unsigned long long* d_combat_u64 = nullptr;
    std::uint32_t* h_eval_pin = nullptr;
    float* d_logits = nullptr;
    float* d_logits_cand = nullptr;
    int max_acts = 0;
    bool use_gpu_eval = false;
    const V71PolicyParams *cand_p = nullptr, *ref_p = nullptr;
    V71PolicyRunner* runner = nullptr;
    V71PolicyRunner* runner_cand = nullptr;
    V71ForwardWorkspace *ws_cand = nullptr, *ws_ref = nullptr;
    V71SharedForwardWorkspace* sh_ws = nullptr;
    V71SharedForwardWorkspace* sh_ws_cand = nullptr;
    V71RolloutGraphRunner* gr_run = nullptr;
    V71RolloutGraphRunner* gr_run_cand = nullptr;
    cudaStream_t s_cand = nullptr;
    cudaEvent_t ev_cand_done = nullptr;
    std::vector<std::uint16_t> h_slot;
    std::vector<std::uint8_t> h_u8;
    std::vector<std::uint32_t> h_off, cand_rows, ref_rows;
    std::array<const V71PolicyParams*, 3> mixed_ref_p{nullptr, nullptr, nullptr};
    std::array<std::vector<std::uint32_t>, 3> mixed_rows;
    int mixed_block_base = 0;
    std::vector<std::int8_t> h_desc;
    std::vector<float> h_logits;
    std::vector<std::int32_t> h_act;
    std::unique_ptr<V71OorasuPmcpaRunner> oorasu;
    GpuArena oorasu_dev_arena;
    mahcu::MahcuOorasuMeta* d_oorasu_meta = nullptr;
    std::uint32_t* d_oorasu_any = nullptr;
    std::vector<mahcu::MahcuOorasuMeta> h_mahcu_oorasu;
    std::vector<V71OorasuDecisionMeta> h_oorasu_meta;
    std::vector<std::uint8_t> h_oorasu_kind;
    std::vector<std::uint32_t> h_oorasu_off;
    std::vector<std::uint8_t> h_oorasu_lc;
    std::vector<std::int8_t> h_oorasu_desc;
    std::vector<float> h_oorasu_logits;
    std::size_t g_stride = 0U;
    std::vector<int> rank_sums;
    std::vector<std::array<int, 4>> block_placements;
    std::array<int, 4> seat_totals{}, placements{};
    std::array<double, 2> score_sum{};
    std::array<std::uint64_t, 2> busts{};
    std::array<SideCombat, 2> side{};

    EvalState(int g_cap, int a_cap, cudaStream_t s, bool gpu_eval);
    ~EvalState() noexcept;

    EvalState(const EvalState&) = delete;
    EvalState& operator=(const EvalState&) = delete;
    EvalState(EvalState&&) = delete;
    EvalState& operator=(EvalState&&) = delete;
};

struct EvalPartial {
    std::vector<int> rank_sums;
    std::vector<std::array<int, 4>> block_placements;
    std::array<int, 4> seat_totals{};
    std::array<int, 4> placements{};
    std::array<double, 2> score_sum{};
    std::array<std::uint64_t, 2> busts{};
    std::array<SideCombat, 2> side{};

    void merge_from(const EvalPartial& other);
};

void init_eval_oorasu(EvalState& st, const V71OorasuOptions* opt, cudaStream_t s);
void run_chunk(EvalState& st, mahcu::CudaBatch& batch, int g, cudaStream_t s);
void finalize_eval(V71EvalResult& out, const EvalPartial& st, int blocks, std::uint64_t seed);

[[nodiscard]] EvalPartial run_eval_block_range(
    const mahcu::Tables& tables,
    const V71PolicyParams& candidate,
    const V71PolicyParams& reference,
    V71PolicyRunner& runner,
    int first_block,
    int block_count,
    std::uint64_t seed,
    PrecisionMode eval_precision,
    int cohort_blocks,
    cudaStream_t stream,
    const V71OorasuOptions* cand_oorasu = nullptr,
    const std::array<const V71PolicyParams*, 3>* mixed_refs = nullptr
);

}  // namespace hydra3::v71::eval_detail
