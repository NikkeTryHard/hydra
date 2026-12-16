#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <random>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/rl_state.hpp"
#include "v71_ppo_graph_h100.hpp"

namespace hydra3::v71::critic_detail {

inline constexpr std::size_t kTokB = kPackedTokenBytesV71;
inline constexpr std::size_t kPrivD = static_cast<std::size_t>(kPrivFeatDim);
inline constexpr std::size_t kTokE =
    static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);

inline void cp(void* d, const void* s, std::size_t n, cudaMemcpyKind k, cudaStream_t st) {
    if (n > 0U) {
        cuda_check(cudaMemcpyAsync(d, s, n, k, st), "v71 critic memcpy");
    }
}

template <class... Ts>
void rp(ArenaPlanner& p, GpuArena& a, std::size_t n, bool ok, Ts*&... qs) {
    if (n > 0U) {
        ((qs = ok ? a.at<Ts>(p.reserve<Ts>(n, 64U)) : (void(p.reserve<Ts>(n, 64U)), qs)), ...);
    }
}

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    std::size_t cap = 0U;

    PinnedBuf() = default;

    ~PinnedBuf() noexcept {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
        }
    }

    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
    PinnedBuf(PinnedBuf&&) = delete;
    PinnedBuf& operator=(PinnedBuf&&) = delete;

    void ensure(std::size_t n) {
        if (n <= cap) {
            return;
        }
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
            cap = 0U;
        }
        cuda_check(cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocDefault), "critic pinned alloc");
        cap = n;
    }
};

struct CriticGpuStage {
    GpuArena arena;
    int cap_pb = 0;
    int cap_hlb = 0;
    int cap_ga = 0;
    std::uint32_t* seq_idx = nullptr;
    std::uint32_t* sample_keys = nullptr;
    std::uint8_t* ptok = nullptr;
    // 0=tok, 1=priv, 2=ret, 3=qp4, 4=sd, 5=wt, 6=dv4, 7=dhl, 8=met, 9=hll, 10=met_stage
    std::array<float*, 11> f{};
    PinnedBuf<float> h_met_pin;
    PinnedBuf<std::uint32_t> h_nf_pin;
    PinnedBuf<std::uint32_t> h_keys_pin;

    void ensure(int pb, int hl_bins, int ga, bool need_keys, cudaStream_t s);
};

struct GpuCriticSlice {
    GpuArena arena;
    std::uint32_t cap = 0U;
    std::uint32_t count = 0U;
    std::uint8_t* ptok = nullptr;
    float* priv = nullptr;
    float* ret4 = nullptr;
    float* qp4 = nullptr;
    float* sd = nullptr;
    float* wt = nullptr;

    void ensure(std::uint32_t n, cudaStream_t s);
};

struct CriticBatch {
    std::vector<std::uint8_t> ptok;
    std::array<std::vector<float>, 5> v;  // 0=priv, 1=ret, 2=qp, 3=sd, 4=wt

    explicit CriticBatch(std::size_t n);

    void put(int di_i, const V71CriticGenSlice& src, std::size_t si) noexcept;
    void sample(
        const std::deque<V71CriticGenSlice>& sl,
        std::size_t tot,
        int pb,
        std::mt19937_64& rng
    );
};

struct CriticStepGraphKey {
    int stage = -1;  // -1 = full step, -2 = split prefix [0..ga-2], 0..6 = split stage k
    int pb = 0;
    int ga = 0;
    int hlb = 0;
    int prec = 0;
    bool det = false;
    bool uhl = false;
    bool ddp_no_scale = false;
    std::uint32_t w_hl21_bits = 0U;
    std::uint32_t lambda_sp_bits = 0U;
    std::size_t num_slices = 0U;
    std::array<const void*, static_cast<std::size_t>(kernels::kMaxGpuCriticSlices) * 6U>
        slice_ptrs{};
    std::array<const void*, 8U> ptrs{};

    [[nodiscard]] bool operator==(const CriticStepGraphKey&) const noexcept = default;
};

struct CriticStepExecCtx {
    int pb = 0;
    int ga = 0;
    int hlb = 0;
    bool use_gpu = false;
    bool det = false;
    bool uhl = false;
    bool is_ddp = false;
    bool use_h100_graph = false;
    bool has_split_hook = false;
    bool use_split_bwd = false;
    bool last_dw_ov = false;
    std::size_t tot = 0U;
    std::size_t nel = 0U;
    std::size_t met_floats = 0U;
    float w_hl21 = 0.0F;
    const std::deque<V71CriticGenSlice>* slices = nullptr;
    CriticBatch* hb = nullptr;
    std::mt19937_64* rng = nullptr;
    CriticGpuStage* g = nullptr;
    const kernels::V71CriticFifoSliceTable* slice_tbl = nullptr;
    kernels::V71MbGatherViews gbv{};
    kernels::V71RlLossConfig lc{};
    kernels::V71RlLossViews lv{};
    const V71PolicyParams* priv_params = nullptr;
    V71OptimState* priv_opt = nullptr;
    V71PolicyTrainer* trainer = nullptr;
    V71TrainWorkspace* shared_tws = nullptr;
    const V71CriticDdpHook* ddp_hook = nullptr;
    cudaStream_t stream = nullptr;
    CriticStepGraphKey base_gkey{};
    ppo_detail::H100MicroGraphCache<CriticStepGraphKey, 32U>* step_graphs = nullptr;
};

[[nodiscard]] V71OptimConfig critic_opt_cfg(
    const V71PpoOptions& o,
    std::uint64_t dg,
    std::uint64_t tg,
    std::uint64_t gs,
    int ga,
    bool& det
);

[[nodiscard]] CriticStepGraphKey make_critic_step_graph_key(
    int stage,
    int pb,
    int ga,
    int hlb,
    const V71PolicyParams& priv_params,
    const V71OptimState& priv_opt,
    const V71TrainWorkspace& shared_tws,
    const CriticGpuStage& g,
    const kernels::V71CriticFifoSliceTable& slice_tbl,
    std::size_t num_slices,
    const V71RlPhaseValues& ph,
    bool det,
    bool uhl,
    bool is_ddp,
    cudaStream_t stream
) noexcept;

[[nodiscard]] bool can_critic_last_dw_overwrite(
    const V71PolicyParams& priv_params,
    const V71TrainWorkspace& shared_tws,
    int ga,
    bool is_h100,
    bool det
) noexcept;

void run_critic_step_bwd_and_ar(const CriticStepExecCtx& c);

}  // namespace hydra3::v71::critic_detail
