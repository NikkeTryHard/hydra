// Shared definition of the private CudaBatch implementation record.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "batch_detail.cuh"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace mahcu {

struct CudaBatch::Impl {
    Tables tables{};
    EngineConfig config{};
    int games = 0;
    u64 base_seed = 0;
    bool warp_layout = false;
    State* states = nullptr;
    u32* deals = nullptr;
    Observation* observations = nullptr;
    i32* device_actions = nullptr;
    u8* device_ids = nullptr;
    u64* device_lane_seeds = nullptr;
    u32* device_hand = nullptr;
    u32* device_yaku = nullptr;
    u32* device_shanten = nullptr;
    u8* device_flags = nullptr;
    // Lazy scratch buffers for the direct fast-view metadata downloads; they
    // only exist once a fast-valid batch asks for one of the three rows.
    u8* device_legal_masks = nullptr;
    i8* device_current_players = nullptr;
    u8* device_terminated = nullptr;
    std::uint16_t* token_bits = nullptr;
    std::int32_t* descriptors = nullptr;
    ShantenOutV71* device_shanten_v71 = nullptr;
    cudaStream_t stream = nullptr;
    cudaStream_t aux_stream = nullptr;
    // Second side stream: the yaku commit shares no lane with kan or reset, so
    // its 0.3 ms rides alongside both instead of extending the kan branch.
    cudaStream_t aux2_stream = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;
    cudaEvent_t ev_join2 = nullptr;
    cudaGraphExec_t per_dec_graphs[4] = {};
    fast::DeviceBatch fast_batch{};
    // [0]=cold, [1]=unfinished, [2]=next_warp, [3]=reset, [4]=kan, [5]=yaku
    u32* fast_counters = nullptr;
    u32* h_unfinished = nullptr;  // pinned host flag
    bool fast_allocated = false;
    bool fast_valid = false;
    bool fast_dirty = false;
    bool has_nonzero_order_points = false;

    [[nodiscard]] bool config_fast_eligible() const {
        return !warp_layout && config.rules.use_red_fives && config.rules.enable_kan_dora &&
            config.rules.enable_ippatsu && config.rules.enable_ura_dora && config.auto_round_end &&
            !config.one_round;
    }

    [[nodiscard]] bool fast_eligible() const {
        return config_fast_eligible() && !has_nonzero_order_points;
    }

    [[nodiscard]] static bool state_has_nonzero_order_points(const State& st) noexcept {
        for (int p = 0; p < kPlayers; ++p) {
            if (st.round.order_points[p] != 0) {
                return true;
            }
        }
        return false;
    }

    Impl(
        const Tables& host_tables,
        EngineConfig engine_config,
        int lane_count,
        u64 seed,
        bool warp
    );
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    ~Impl();

    void ensure_states(cudaStream_t init_stream = nullptr);
    void ensure_lane_seeds();
    void ensure_observations();
    void ensure_fast(cudaStream_t init_stream = nullptr);
    void ensure_fast_meta();
    void ensure_states_synced(cudaStream_t target_stream = nullptr);
    void ensure_packet();
    void ensure_shanten_v71();
    void launch_kan_and_reset_concurrent(cudaStream_t target_stream = nullptr);
    void launch_observe_and_packet(bool do_observe, bool do_packet);
    void run_fast_self_play(int decisions);
    void run_fast_self_play_per_decision(int decisions, bool do_observe, bool do_packet);

    [[nodiscard]] unsigned int blocks() const {
        return (static_cast<unsigned int>(games) + kThreadsPerBlock - 1U) / kThreadsPerBlock;
    }

    [[nodiscard]] unsigned int warp_blocks() const {
        return (static_cast<unsigned int>(games) + 1U) / 2U;
    }

    [[nodiscard]] unsigned int lookahead_blocks() const {
        return (static_cast<unsigned int>(games) + kLookaheadGamesPerBlock - 1U) /
            kLookaheadGamesPerBlock;
    }

    [[nodiscard]] unsigned int mask_blocks() const {
        return (static_cast<unsigned int>(games) + 31U) / 32U;
    }

    [[nodiscard]] unsigned int extract_blocks() const {
        return (static_cast<unsigned int>(games) + 255U) / 256U;
    }
};

}  // namespace mahcu
