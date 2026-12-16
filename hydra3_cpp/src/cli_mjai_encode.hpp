#pragma once

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/oorasu_pmcpa.hpp"
#include "hydra3/v71/rung1_search.hpp"
#include "mahcu/tables.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::cli::mjai_detail {

struct ServeOptions {
    std::string ckpt_path;
    std::string assets_dir = "mahcu/assets";
    v71::PrecisionMode v71_prec = v71::PrecisionMode::Fp32;
    bool use_fp32 = true;
    bool use_fp8 = false;
    int max_batch = 64;
    float temperature = 0.0F;
    std::uint64_t seed = 1ULL;
    v71::V71OorasuOptions oorasu{};
    v71::V71Rung1SearchConfig rung1{};
    std::string priv_ckpt;
};

[[nodiscard]] ServeOptions parse_serve_options(const std::vector<std::string>& args);

#ifdef HYDRA3_HAS_BC_RUST

inline constexpr auto kTokElemsV7 =
    static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);
inline constexpr auto kTokElemsV71 =
    static_cast<std::size_t>(v71::kTokenCount) * static_cast<std::size_t>(v71::kTokenWidth);
inline constexpr std::size_t kActStride = static_cast<std::size_t>(kActionWidth);
inline constexpr std::size_t kMaxCandV7 = static_cast<std::size_t>(kMaxActions);
inline constexpr std::size_t kMaxCandV71 = static_cast<std::size_t>(v71::kNumActionsV71);
inline constexpr std::size_t kMaxCandBuf = (kMaxCandV71 > kMaxCandV7) ? kMaxCandV71 : kMaxCandV7;
inline constexpr std::uint8_t kUnsetSeat = 255U;
inline constexpr std::uint32_t kUnsetSlot = std::numeric_limits<std::uint32_t>::max();
// Cap slot indices to 1 MiB of slot-seat metadata to reject OOM-inducing requests.
inline constexpr std::uint64_t kMaxSlot = 1ULL << 20U;
inline constexpr std::size_t kEncShards = 8U;

struct StateReq {
    std::uint32_t slot = kUnsetSlot;
    std::uint8_t player_id = kUnsetSeat;
    std::string ev;
};

struct MjaiRequest {
    std::string op;
    std::uint32_t slot = kUnsetSlot;
    std::uint8_t pid = kUnsetSeat;
    std::string ev;
    int mcmc_steps = 8;
    std::vector<std::uint8_t> pids;
    std::vector<StateReq> states;
};

struct SessionDel {
    void operator()(H3MjaiSession* s) const noexcept {
        h3_mjai_session_free(s);
    }
};

class CudaStreamGuard {
public:
    CudaStreamGuard() noexcept = default;

    ~CudaStreamGuard() {
        reset();
    }

    CudaStreamGuard(const CudaStreamGuard&) = delete;
    CudaStreamGuard& operator=(const CudaStreamGuard&) = delete;
    CudaStreamGuard(CudaStreamGuard&&) = delete;
    CudaStreamGuard& operator=(CudaStreamGuard&&) = delete;

    void create_nonblocking(const char* op) {
        reset();
        cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), op);
    }

    [[nodiscard]] cudaStream_t get() const noexcept {
        return stream_;
    }

    void reset() noexcept {
        if (stream_ != nullptr) {
            (void)cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

private:
    cudaStream_t stream_ = nullptr;
};

// Persistent 8-shard MJAI CPU encoder pool for Hopper react_batch serving (zero per-batch thread
// spawn, shard = slot % kEncShards guarantees per-slot ordering and zero data races).
struct MjaiShardEncoderPool {
    std::array<std::unique_ptr<H3MjaiSession, SessionDel>, kEncShards> sessions;
    std::array<std::vector<std::size_t>, kEncShards> buckets;
    std::array<std::string, kEncShards> errs;
    std::atomic<std::uint64_t> gen{0ULL};
    std::atomic<std::size_t> done{0U};
    std::atomic<bool> stop{false};

    // Active batch dispatch view (valid while workers execute current generation).
    std::span<const StateReq> cur_stv;
    std::uint16_t* cur_t16 = nullptr;
    std::int8_t* cur_ds_scratch = nullptr;
    std::uint8_t* cur_lg = nullptr;
    std::uint8_t* cur_ai = nullptr;
    std::size_t cur_tok_elems = 0U;
    std::size_t cur_max_cand = 0U;

    // Declared last so worker threads are joined before any synchronization atomics are destroyed.
    std::array<std::jthread, kEncShards - 1U> workers;

    explicit MjaiShardEncoderPool(const char* assets);
    ~MjaiShardEncoderPool();

    MjaiShardEncoderPool(const MjaiShardEncoderPool&) = delete;
    MjaiShardEncoderPool& operator=(const MjaiShardEncoderPool&) = delete;
    MjaiShardEncoderPool(MjaiShardEncoderPool&&) = delete;
    MjaiShardEncoderPool& operator=(MjaiShardEncoderPool&&) = delete;

    [[nodiscard]] H3MjaiSession* shard_session(std::uint32_t slot) const noexcept {
        return sessions[static_cast<std::size_t>(slot) % kEncShards].get();
    }

    void run_shard(std::size_t w) noexcept;
    void encode_parallel(
        std::span<const StateReq> stv,
        std::uint16_t* t16_base,
        std::int8_t* ds_scratch,
        std::uint8_t* lg_base,
        std::uint8_t* ai_base,
        std::size_t tok_elems,
        std::size_t max_cand
    );
};

struct MjaiEncodeChunkArgs {
    std::span<const StateReq> stv;
    MjaiShardEncoderPool* enc_pool = nullptr;
    H3MjaiSession* single_session = nullptr;
    std::uint16_t* t16_base = nullptr;
    float* t32_base = nullptr;
    std::int8_t* ds_base = nullptr;
    std::int8_t* ds_scratch = nullptr;
    std::uint32_t* of_base = nullptr;
    std::uint8_t* lg_base = nullptr;
    std::uint8_t* ai_base = nullptr;
    std::size_t tok_elems = 0U;
    std::size_t max_cand = 0U;
    bool need_f32 = false;
};

struct MjaiRung1OverrideArgs {
    v71::V71Rung1SearchRunner* searcher = nullptr;
    const mahcu::Tables* tables = nullptr;
    H3MjaiSession* sess = nullptr;
    std::size_t idx = 0U;
    std::uint32_t slot = 0U;
    std::uint8_t fallback_aid = 0U;
    std::size_t max_cand = 0U;
    bool has_beliefs = false;
    const float* lo_base = nullptr;
    const std::int8_t* ds_base = nullptr;
    const std::uint32_t* of_base = nullptr;
    const std::uint8_t* lg_base = nullptr;
    const std::uint8_t* ai_base = nullptr;
    const float* b1_base = nullptr;
    const float* b2a_base = nullptr;
    const float* b2b_base = nullptr;
    std::uint64_t seed = 0ULL;
    std::uint64_t* turn_seq = nullptr;
};

template <typename D, typename S>
inline void mjai_h2d(D* d, const S* s, std::size_t n, cudaStream_t stream = nullptr) {
    if (n > 0U) {
        cuda_check(
            cudaMemcpyAsync(d, s, n * sizeof(D), cudaMemcpyHostToDevice, stream),
            "mjai H2D"
        );
    }
}

void write_mjai_line(std::string_view s);
[[nodiscard]] bool mjai_h100_fast_enabled() noexcept;
[[nodiscard]] MjaiRequest parse_mjai_request_line(std::string_view line);
[[nodiscard]] std::size_t pick_action(
    const float* lg,
    std::size_t n,
    const ServeOptions& o,
    std::uint64_t& rng
);
[[nodiscard]] std::size_t encode_mjai_chunk(const MjaiEncodeChunkArgs& a);
void fill_oorasu_meta_batch(
    std::span<const StateReq> stv,
    const std::uint8_t* lg_base,
    MjaiShardEncoderPool* enc_pool,
    H3MjaiSession* single_session,
    std::vector<v71::V71OorasuDecisionMeta>& out
);
[[nodiscard]] std::uint8_t try_rung1_override_action(const MjaiRung1OverrideArgs& a);

#endif

}  // namespace hydra3::cli::mjai_detail
