// CUDA batch kernels for the riichi rule core.
//
// Packet encoding lives in packet.cu; this TU deliberately does not include
// token_wire.hpp, so rule changes do not rebuild the large wire encoder.
// First implementation: one thread per game. Each lane keeps its whole state
// in thread-local memory for the duration of a self-play run, so a decision
// touches no global state. The rule code is the same header the CPU reference
// uses; only the wall generation and the action policy live here.
#include "h3sim/common.hpp"
#include "h3sim/cuda_batch.hpp"
#include "h3sim/engine.hpp"
#include "h3sim/evaluate.hpp"
#include "h3sim/hand.hpp"
#include "h3sim/observation.hpp"
#include "h3sim/state.hpp"
#include "h3sim/tables.hpp"
#include "h3sim/wall.hpp"

#include "fast_state.hpp"
#include "packet.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace h3sim {
namespace {

constexpr unsigned int kThreadsPerBlock = 64;
constexpr unsigned int kWarpThreads = 64;  // two warps per block, one game per warp

void check(cudaError_t status, const char *call) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
    }
}

__global__ void reset_kernel(State *states, u32 *deals, u64 base_seed, int games, Tables tables,
                             EngineConfig config) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= games) {
        return;
    }
    const u64 seed = lane_seed(base_seed, lane);
    u32 deal = 0;
    State state;
    reset_with_seed(tables, state, seed, deal, config);
    states[lane] = state;
    deals[lane] = deal;
}

__global__ void reset_ids_kernel(State *states, const u8 *physical_ids, const int *dealers,
                                 int games, Tables tables, EngineConfig config) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= games) {
        return;
    }
    PreparedRound prepared{};
    prepare_round_assets(tables, config.rules,
                         physical_ids + static_cast<std::size_t>(lane) * kPhysicalTiles, prepared);
    State state;
    reset_with_dealer(tables, state, dealers[lane], prepared, config);
    states[lane] = state;
}

__global__ void step_ids_kernel(State *states, const i32 *actions, const u8 *next_physical_ids,
                                int games, Tables tables, EngineConfig config) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= games) {
        return;
    }
    State state = states[lane];
    PreparedRound prepared{};
    prepare_round_assets(tables, config.rules,
                         next_physical_ids + static_cast<std::size_t>(lane) * kPhysicalTiles,
                         prepared);
    step(tables, state, static_cast<int>(actions[lane]), prepared, config);
    states[lane] = state;
}

// The observation encoder is large enough to inflate the rules-only kernel's
// register and stack footprint even when `observe_each` is zero. Compile it
// out for the rules-only instantiation and keep a separate observing variant.
template <bool kObserve>
__global__ void self_play_kernel(State *states, u32 *deals, u64 base_seed, int games, int decisions,
                                 Observation *observations, Tables tables, EngineConfig config) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= games) {
        return;
    }
    const u64 seed = lane_seed(base_seed, lane);
    u32 deal = deals[lane];
    State state = states[lane];
    WallRng policy{seed ^ 0xC0FFEE123456789ULL};

    for (int decision = 0; decision < decisions; ++decision) {
        if (state.terminated != 0 || state.truncated != 0) {
            reset_with_seed(tables, state, seed, deal, config);
        }
        const int action = choose_self_play_action(state, policy);
        step_with_seed(tables, state, action, seed, deal, config);
        if constexpr (kObserve) {
            observe(tables, state, observations[lane]);
        }
    }
    states[lane] = state;
    deals[lane] = deal;
}

__global__ void self_play_warp_kernel(State* states, u32* deals, u64 base_seed, int games, int decisions,
                                       int observe_each, Observation* observations, Tables tables,
                                       EngineConfig config) {
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int game = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / 32) + warp;
    if (game >= games || lane != 0) {
        return;
    }
    const u64 seed = lane_seed(base_seed, game);
    u32 deal = deals[game];
    State state = states[game];
    WallRng policy{seed ^ 0xC0FFEE123456789ULL};
    for (int decision = 0; decision < decisions; ++decision) {
        if (state.terminated != 0 || state.truncated != 0) {
            reset_with_seed(tables, state, seed, deal, config);
        }
        const int action = choose_self_play_action(state, policy);
        step_with_seed(tables, state, action, seed, deal, config);
        if (observe_each != 0) {
            observe(tables, state, observations[game]);
        }
    }
    states[game] = state;
    deals[game] = deal;
}

__global__ void step_kernel(State *states, const i32 *actions, u32 *deals, u64 base_seed, int games,
                            Tables tables, EngineConfig config) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= games) {
        return;
    }
    const u64 seed = lane_seed(base_seed, lane);
    u32 deal = deals[lane];
    State state = states[lane];
    if (state.terminated != 0 || state.truncated != 0) {
        reset_with_seed(tables, state, seed, deal, config);
    }
    const int action = static_cast<int>(actions[lane]);
    step_with_seed(tables, state, action, seed, deal, config);
    states[lane] = state;
    deals[lane] = deal;
}


// Phase-cooperative look-ahead prototype: one warp per game. The current
// player's 34 waits are split across lanes, and lanes 0..3 judge one seat's
// ron/tsumo in parallel. The result is written back into the shared State.
#if defined(__clang__)
#define H3SIM_LOOKAHEAD_MAXREGS
#else
#define H3SIM_LOOKAHEAD_MAXREGS __maxnreg__(72)
#endif
__global__ H3SIM_LOOKAHEAD_MAXREGS void lookahead_kernel(State *states, int games, Tables tables,
                                                          EngineConfig config) {
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int game = static_cast<int>(blockIdx.x) * 2 + warp;
    if (game >= games) {
        return;
    }
    // Raw aligned storage instead of `__shared__ State[2]`: Clang rejects
    // default-initialised shared variables, and the warp copies the state in
    // explicitly below.
    __shared__ alignas(State) unsigned char shared_bytes[2 * sizeof(State)];
    State &state = *reinterpret_cast<State *>(shared_bytes + static_cast<std::size_t>(warp) *
                                                               sizeof(State));
    if (lane == 0) {
        state = states[game];
    }
    __syncwarp();

    const int current = state.current_player;
    i8 hand[37];
    for (int face = 0; face < 37; ++face) {
        hand[face] = state.players.hand_with_red[current][face];
    }
    for (int wait = lane; wait < kTileTypes; wait += 32) {
        state.players.can_win[current][wait] = hand_can_ron(tables, hand, wait) ? 1 : 0;
    }

    // Eight independent judgements: one ron and one tsumo per seat. Two lanes
    // per seat halve the yaku critical path compared with one lane per seat.
    if (lane < 8) {
        const int player = lane / 2;
        const bool is_ron = (lane % 2) == 0;
        i8 indicators[kMaxDoraIndicators];
        i8 ura[kMaxDoraIndicators];
        dora_indicators_for_state(state, indicators, ura);
        i8 rows[2][kTileTypes] = {};
        dora_rows(config.rules, indicators, ura, rows);
        i8 dora[kTileTypes];
        select_dora(rows, state.players.riichi[player] != 0, dora);
        const int tile = is_ron
                                 ? (state.round.target >= 0 ? state.round.target
                                                            : state.round.last_draw)
                                 : state.round.deck[state.round.next_deck_ix];
        const YakuValue value =
                judge_hand(tables, state, config.rules, player, is_ron, tile, dora);
        const int column = is_ron ? kWinCurrentTile : kWinNextDraw;
        state.players.has_yaku[player][column] = value.has_yaku ? 1 : 0;
        state.players.fan[player][column] = value.fan;
        state.players.fu[player][column] = value.fu;
    }

    // Lanes 8..11 compute the four claim rows for the tile on offer. This is
    // the mask half of the look-ahead; lanes 0..7 are still judging yaku.
    __syncwarp();
    if (lane >= 8 && lane < 12) {
        const int player = lane - 8;
        const int tile = state.round.target;
        if (tile >= 0) {
            mask_after_discard_no_chi(state, state.players.hand_with_red[player], player, tile,
                                      config.rules,
                                      state.players.legal_action_mask[player]);
        }
    }

    __syncwarp();
    if (lane == 0) {
        states[game] = state;
    }
}

__global__ void observe_kernel(const State *states, Observation *observations, int games,
                               Tables tables) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= games) {
        return;
    }
    observe(tables, states[lane], observations[lane]);
}

} // namespace

struct CudaBatch::Impl {
    Tables tables{};
    EngineConfig config{};
    int games = 0;
    u64 base_seed = 0;
    bool warp_layout = false;
    State *states = nullptr;
    u32 *deals = nullptr;
    Observation *observations = nullptr;
    i32 *device_actions = nullptr;
    u8 *device_ids = nullptr;
    u32 *device_hand = nullptr;
    u32 *device_yaku = nullptr;
    u32 *device_shanten = nullptr;
    u8 *device_flags = nullptr;
    std::uint16_t *token_bits = nullptr;
    std::int32_t *descriptors = nullptr;
    cudaStream_t stream = nullptr;
    fast::DeviceBatch fast_batch{};
    u32 *fast_counters = nullptr; // [0]=cold_count, [1]=unfinished
    u32 *h_unfinished = nullptr;  // pinned host flag
    bool fast_allocated = false;
    bool fast_valid = false;
    bool fast_dirty = false;

    [[nodiscard]] bool fast_eligible() const {
        return !warp_layout && config.rules.use_red_fives &&
               config.rules.enable_special_abortive_draw && config.rules.enable_kan_dora &&
               config.rules.enable_ippatsu && config.rules.enable_ura_dora &&
               config.auto_round_end && !config.one_round;
    }

    void ensure_observations() {
        if (observations != nullptr) {
            return;
        }
        check(cudaMalloc(&observations, static_cast<std::size_t>(games) * sizeof(Observation)),
              "cudaMalloc observations");
    }

    void ensure_fast() {
        if (fast_allocated) {
            return;
        }
        const std::size_t num_warps = (static_cast<std::size_t>(games) + 31U) / 32U;
        const std::size_t padded = num_warps * 32U;
        auto alloc_dev = [](auto &ptr, std::size_t bytes, const char *label) {
            void *raw = nullptr;
            check(cudaMalloc(&raw, bytes), label);
            ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(raw);
        };
        alloc_dev(fast_batch.hot,
                  padded * static_cast<std::size_t>(fast::kHotWords) * sizeof(u32),
                  "cudaMalloc fast.hot");
        alloc_dev(fast_batch.pmask, padded * 12U * sizeof(u32), "cudaMalloc fast.pmask");
        alloc_dev(fast_batch.deck, padded * kPhysicalTiles * sizeof(u8), "cudaMalloc fast.deck");
        alloc_dev(fast_batch.river, padded * 96U * sizeof(u16), "cudaMalloc fast.river");
        alloc_dev(fast_batch.history, padded * kActionHistoryLength * sizeof(u16),
                  "cudaMalloc fast.history");
        alloc_dev(fast_batch.melds, padded * 16U * sizeof(u16), "cudaMalloc fast.melds");
        alloc_dev(fast_batch.cold, static_cast<std::size_t>(games) * sizeof(fast::ColdMeta),
                  "cudaMalloc fast.cold");
        alloc_dev(fast_batch.cold_queue, static_cast<std::size_t>(games) * sizeof(int),
                  "cudaMalloc fast.cold_queue");
        check(cudaMalloc(&fast_counters, 3U * sizeof(u32)), "cudaMalloc fast_counters");
        check(cudaMallocHost(&h_unfinished, sizeof(u32)), "cudaMallocHost h_unfinished");
        fast_batch.cold_count = fast_counters;
        fast_batch.unfinished = fast_counters + 1;
        fast_batch.next_warp = fast_counters + 2;
        fast_batch.games = games;
        fast_allocated = true;
    }

    void ensure_states_synced() {
        if (!fast_dirty) {
            return;
        }
        fast::launch_unpack_states(fast_batch, states, deals, tables, config, stream);
        check(cudaGetLastError(), "unpack_states");
        fast_dirty = false;
    }

    void run_fast_self_play(int decisions) {
        ensure_fast();
        if (!fast_valid) {
            fast::launch_pack_states(states, deals, base_seed, fast_batch, stream);
            check(cudaGetLastError(), "pack_states");
            fast_valid = true;
        }
        constexpr int kBurst = 32;
        const u32 num_warps = static_cast<u32>((games + 31) / 32);
        const u32 drain_threshold = (num_warps / 64U) > 16U ? (num_warps / 64U) : 16U;
        const int initial_rounds = (decisions + kBurst - 1) / kBurst + 1;
        bool first = true;
        for (int r = 0; r < initial_rounds; ++r) {
            check(cudaMemsetAsync(fast_counters, 0, 2U * sizeof(u32), stream), "zero counters");
            fast::launch_fast_hot_burst(fast_batch, tables, decisions, kBurst, base_seed, first,
                                        stream);
            check(cudaGetLastError(), "self_play_hot_kernel");
            fast::launch_fast_cold_step(fast_batch, tables, config, base_seed, decisions, stream);
            check(cudaGetLastError(), "self_play_cold_kernel");
            first = false;
        }
        while (true) {
            check(cudaMemcpyAsync(h_unfinished, fast_batch.unfinished, sizeof(u32),
                                  cudaMemcpyDeviceToHost, stream),
                  "copy unfinished");
            check(cudaStreamSynchronize(stream), "sync unfinished");
            const u32 rem_warps = *h_unfinished;
            if (rem_warps == 0U) {
                break;
            }
            if (rem_warps <= drain_threshold) {
                fast::launch_fast_drain_stragglers(fast_batch, tables, config, base_seed, decisions,
                                                   stream);
                check(cudaGetLastError(), "drain_stragglers_kernel");
                break;
            }
            check(cudaMemsetAsync(fast_counters, 0, 2U * sizeof(u32), stream), "zero counters");
            fast::launch_fast_hot_burst(fast_batch, tables, decisions, kBurst, base_seed, false,
                                        stream);
            check(cudaGetLastError(), "self_play_hot_kernel");
            fast::launch_fast_cold_step(fast_batch, tables, config, base_seed, decisions, stream);
            check(cudaGetLastError(), "self_play_cold_kernel");
        }
        fast_dirty = true;
    }

    Impl(const Tables &host_tables, EngineConfig engine_config, int lane_count, u64 seed, bool warp)
        : config(engine_config), games(lane_count), base_seed(seed), warp_layout(warp) {
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        // The rule kernel keeps its state in local memory and reads random
        // table rows; give it the largest L1 carveout (no shared memory).
        (void)cudaFuncSetCacheConfig(self_play_kernel<false>, cudaFuncCachePreferL1);
        (void)cudaFuncSetCacheConfig(self_play_kernel<true>, cudaFuncCachePreferL1);
        const std::size_t hand_bytes = 61036 * sizeof(u32);
        const std::size_t yaku_bytes = kSuitCodeCount * 3 * sizeof(u32);
        const std::size_t shanten_bytes = kShantenRowCount * sizeof(u32);
        check(cudaMalloc(&device_hand, hand_bytes), "cudaMalloc hand");
        check(cudaMalloc(&device_yaku, yaku_bytes), "cudaMalloc yaku");
        check(cudaMalloc(&device_shanten, shanten_bytes), "cudaMalloc shanten");
        check(cudaMalloc(&device_flags, kSuitFlagsBytes * sizeof(u8)), "cudaMalloc flags");
        check(cudaMemcpyAsync(device_hand, host_tables.hand_bits, hand_bytes,
                              cudaMemcpyHostToDevice, stream),
              "copy hand");
        check(cudaMemcpyAsync(device_yaku, host_tables.yaku, yaku_bytes, cudaMemcpyHostToDevice,
                              stream),
              "copy yaku");
        check(cudaMemcpyAsync(device_shanten, host_tables.shanten, shanten_bytes,
                              cudaMemcpyHostToDevice, stream),
              "copy shanten");
        check(cudaMemcpyAsync(device_flags, host_tables.suit_flags, kSuitFlagsBytes * sizeof(u8),
                              cudaMemcpyHostToDevice, stream),
              "copy flags");
        check(cudaStreamSynchronize(stream), "table upload");

        // Only reserve L2 for the 23.4 MB yaku table on the legacy path; the
        // fast self-play path guards yaku lookups by can_win (<0.2% hit rate)
        // and benefits from the full 48 MiB L2 for AoSoA game state.
        if (!fast_eligible()) {
            (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 24U << 20);
            cudaStreamAttrValue access{};
            access.accessPolicyWindow.base_ptr = device_yaku;
            access.accessPolicyWindow.num_bytes = yaku_bytes;
            access.accessPolicyWindow.hitRatio = 1.0F;
            access.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            access.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &access) !=
                cudaSuccess) {
                (void)cudaGetLastError();
            }
        } else {
            (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0U);
        }

        tables.hand_bits = device_hand;
        tables.yaku = device_yaku;
        tables.shanten = device_shanten;
        tables.suit_flags = device_flags;

        check(cudaMalloc(&states, static_cast<std::size_t>(games) * sizeof(State)),
              "cudaMalloc states");
        check(cudaMalloc(&deals, static_cast<std::size_t>(games) * sizeof(u32)),
              "cudaMalloc deals");
        check(cudaMalloc(&device_actions, static_cast<std::size_t>(games) * sizeof(i32)),
              "cudaMalloc actions");
        check(cudaMalloc(&device_ids, static_cast<std::size_t>(games) * kPhysicalTiles),
              "cudaMalloc ids");
    }

    void ensure_packet() {
        if (token_bits != nullptr) {
            return;
        }
        check(cudaMalloc(&token_bits,
                         static_cast<std::size_t>(games) * cuda_detail::kTokenFloats * sizeof(std::uint16_t)),
              "cudaMalloc token bits");
        check(cudaMalloc(&descriptors,
                         static_cast<std::size_t>(games) * cuda_detail::kActionDescriptorInts *
                                 sizeof(std::int32_t)),
              "cudaMalloc descriptors");
    }

    ~Impl() {
        if (stream != nullptr) {
            cudaStreamSynchronize(stream);
        }
        if (fast_allocated) {
            cudaFree(fast_batch.hot);
            cudaFree(fast_batch.pmask);
            cudaFree(fast_batch.deck);
            cudaFree(fast_batch.river);
            cudaFree(fast_batch.history);
            cudaFree(fast_batch.melds);
            cudaFree(fast_batch.cold);
            cudaFree(fast_batch.cold_queue);
            cudaFree(fast_counters);
            cudaFreeHost(h_unfinished);
        }
        if (token_bits != nullptr) {
            cudaFree(token_bits);
        }
        if (descriptors != nullptr) {
            cudaFree(descriptors);
        }
        if (states != nullptr) {
            cudaFree(states);
        }
        if (deals != nullptr) {
            cudaFree(deals);
        }
        if (observations != nullptr) {
            cudaFree(observations);
        }
        if (device_actions != nullptr) {
            cudaFree(device_actions);
        }
        if (device_ids != nullptr) {
            cudaFree(device_ids);
        }
        if (device_hand != nullptr) {
            cudaFree(device_hand);
        }
        if (device_yaku != nullptr) {
            cudaFree(device_yaku);
        }
        if (device_shanten != nullptr) {
            cudaFree(device_shanten);
        }
        if (device_flags != nullptr) {
            cudaFree(device_flags);
        }
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
        }
    }

    [[nodiscard]] unsigned int blocks() const {
        return (static_cast<unsigned int>(games) + kThreadsPerBlock - 1U) / kThreadsPerBlock;
    }
    [[nodiscard]] unsigned int warp_blocks() const {
        return (static_cast<unsigned int>(games) + 1U) / 2U;
    }
};

CudaBatch::CudaBatch(const Tables &tables, EngineConfig config, int games, u64 base_seed,
                     bool warp_layout)
    : impl_(std::make_unique<Impl>(tables, config, games, base_seed, warp_layout)) {}

CudaBatch::~CudaBatch() = default;
CudaBatch::CudaBatch(CudaBatch &&) noexcept = default;
CudaBatch &CudaBatch::operator=(CudaBatch &&) noexcept = default;

int CudaBatch::games() const {
    return impl_->games;
}

void CudaBatch::reset() {
    Impl &impl = *impl_;
    if (impl.fast_eligible()) {
        impl.ensure_fast();
        fast::launch_fast_reset(impl.fast_batch, impl.base_seed, impl.tables, impl.config,
                                impl.stream);
        check(cudaGetLastError(), "fast_reset_kernel");
        impl.fast_valid = true;
        impl.fast_dirty = true;
    } else {
        reset_kernel<<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
                impl.states, impl.deals, impl.base_seed, impl.games, impl.tables, impl.config);
        check(cudaGetLastError(), "reset_kernel");
        impl.fast_valid = false;
        impl.fast_dirty = false;
    }
    check(cudaStreamSynchronize(impl.stream), "reset sync");
}

void CudaBatch::self_play(int decisions) {
    Impl &impl = *impl_;
    if (impl.fast_eligible()) {
        impl.run_fast_self_play(decisions);
    } else if (impl.warp_layout) {
        impl.ensure_states_synced();
        impl.ensure_observations();
        self_play_warp_kernel<<<impl.warp_blocks(), kWarpThreads, 0, impl.stream>>>(
                impl.states, impl.deals, impl.base_seed, impl.games, decisions, 0,
                impl.observations, impl.tables, impl.config);
        check(cudaGetLastError(), "self_play_warp_kernel");
        impl.fast_valid = false;
    } else {
        impl.ensure_states_synced();
        self_play_kernel<false><<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
                impl.states, impl.deals, impl.base_seed, impl.games, decisions, nullptr,
                impl.tables, impl.config);
        check(cudaGetLastError(), "self_play_kernel");
        impl.fast_valid = false;
    }
    check(cudaStreamSynchronize(impl.stream), "self-play sync");
}

void CudaBatch::step(const i32 *actions) {
    Impl &impl = *impl_;
    impl.ensure_states_synced();
    impl.fast_valid = false;
    i32 *device_actions = nullptr;
    check(cudaMallocAsync(&device_actions, static_cast<std::size_t>(impl.games) * sizeof(i32),
                          impl.stream),
          "cudaMallocAsync actions");
    check(cudaMemcpyAsync(device_actions, actions,
                          static_cast<std::size_t>(impl.games) * sizeof(i32),
                          cudaMemcpyHostToDevice, impl.stream),
          "copy actions");
    step_kernel<<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
            impl.states, device_actions, impl.deals, impl.base_seed, impl.games, impl.tables,
            impl.config);
    check(cudaGetLastError(), "step_kernel");
    check(cudaStreamSynchronize(impl.stream), "step sync");
    check(cudaFreeAsync(device_actions, impl.stream), "free actions");
}

void CudaBatch::reset_with_ids(const u8 *physical_ids, const int *dealers) {
    Impl &impl = *impl_;
    impl.fast_valid = false;
    impl.fast_dirty = false;
    check(cudaMemcpyAsync(impl.device_ids, physical_ids,
                          static_cast<std::size_t>(impl.games) * kPhysicalTiles,
                          cudaMemcpyHostToDevice, impl.stream),
          "copy reset ids");
    int *device_dealers = nullptr;
    check(cudaMallocAsync(&device_dealers, static_cast<std::size_t>(impl.games) * sizeof(int),
                          impl.stream),
          "cudaMallocAsync dealers");
    check(cudaMemcpyAsync(device_dealers, dealers,
                          static_cast<std::size_t>(impl.games) * sizeof(int),
                          cudaMemcpyHostToDevice, impl.stream),
          "copy dealers");
    reset_ids_kernel<<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
            impl.states, impl.device_ids, device_dealers, impl.games, impl.tables, impl.config);
    check(cudaGetLastError(), "reset_ids_kernel");
    check(cudaStreamSynchronize(impl.stream), "reset ids sync");
    check(cudaFreeAsync(device_dealers, impl.stream), "free dealers");
}

void CudaBatch::step_with_ids(const i32 *actions, const u8 *next_physical_ids) {
    Impl &impl = *impl_;
    impl.ensure_states_synced();
    impl.fast_valid = false;
    check(cudaMemcpyAsync(impl.device_actions, actions,
                          static_cast<std::size_t>(impl.games) * sizeof(i32),
                          cudaMemcpyHostToDevice, impl.stream),
          "copy actions");
    check(cudaMemcpyAsync(impl.device_ids, next_physical_ids,
                          static_cast<std::size_t>(impl.games) * kPhysicalTiles,
                          cudaMemcpyHostToDevice, impl.stream),
          "copy next ids");
    step_ids_kernel<<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
            impl.states, impl.device_actions, impl.device_ids, impl.games, impl.tables,
            impl.config);
    check(cudaGetLastError(), "step_ids_kernel");
    check(cudaStreamSynchronize(impl.stream), "step ids sync");
}

void CudaBatch::observe(Observation *out) {
    Impl &impl = *impl_;
    impl.ensure_states_synced();
    impl.ensure_observations();
    observe_kernel<<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
            impl.states, impl.observations, impl.games, impl.tables);
    check(cudaGetLastError(), "observe_kernel");
    check(cudaMemcpyAsync(out, impl.observations,
                          static_cast<std::size_t>(impl.games) * sizeof(Observation),
                          cudaMemcpyDeviceToHost, impl.stream),
          "copy observations");
    check(cudaStreamSynchronize(impl.stream), "observe sync");
}

void CudaBatch::download_legal_masks(u8 *out) {
    Impl &impl = *impl_;
    impl.ensure_states_synced();
    check(cudaMemcpy2DAsync(out, kMaxActions,
                            reinterpret_cast<const char *>(impl.states) +
                                    offsetof(State, legal_action_mask),
                            sizeof(State), kMaxActions, static_cast<std::size_t>(impl.games),
                            cudaMemcpyDeviceToHost, impl.stream),
          "copy legal masks");
    check(cudaStreamSynchronize(impl.stream), "mask sync");
}

void CudaBatch::download_current_players(i8 *out) {
    Impl &impl = *impl_;
    impl.ensure_states_synced();
    check(cudaMemcpy2DAsync(out, sizeof(i8),
                            reinterpret_cast<const char *>(impl.states) +
                                    offsetof(State, current_player),
                            sizeof(State), sizeof(i8), static_cast<std::size_t>(impl.games),
                            cudaMemcpyDeviceToHost, impl.stream),
          "copy current players");
    check(cudaStreamSynchronize(impl.stream), "player sync");
}

void CudaBatch::download_terminated(u8 *out) {
    Impl &impl = *impl_;
    impl.ensure_states_synced();
    check(cudaMemcpy2DAsync(out, sizeof(u8),
                            reinterpret_cast<const char *>(impl.states) +
                                    offsetof(State, terminated),
                            sizeof(State), sizeof(u8), static_cast<std::size_t>(impl.games),
                            cudaMemcpyDeviceToHost, impl.stream),
          "copy terminated");
    check(cudaStreamSynchronize(impl.stream), "terminated sync");
}

void CudaBatch::download_states(State *out) {
    Impl &impl = *impl_;
    impl.ensure_states_synced();
    check(cudaMemcpyAsync(out, impl.states, static_cast<std::size_t>(impl.games) * sizeof(State),
                          cudaMemcpyDeviceToHost, impl.stream),
          "copy states");
    check(cudaStreamSynchronize(impl.stream), "state sync");
}

void CudaBatch::lookahead() {
    Impl &impl = *impl_;
    impl.ensure_states_synced();
    impl.fast_valid = false;
    lookahead_kernel<<<impl.warp_blocks(), kWarpThreads, 0, impl.stream>>>(
            impl.states, impl.games, impl.tables, impl.config);
    check(cudaGetLastError(), "lookahead_kernel");
    check(cudaStreamSynchronize(impl.stream), "lookahead sync");
}

double CudaBatch::time_lookahead(int repeats, u64 *decision_count) {
    Impl &impl = *impl_;
    reset();
    impl.ensure_states_synced();
    impl.fast_valid = false;
    lookahead_kernel<<<impl.warp_blocks(), kWarpThreads, 0, impl.stream>>>(
            impl.states, impl.games, impl.tables, impl.config);
    check(cudaGetLastError(), "lookahead warmup");
    check(cudaStreamSynchronize(impl.stream), "lookahead warmup sync");
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "event create");
    check(cudaEventCreate(&stop), "event create");
    check(cudaEventRecord(start, impl.stream), "event record");
    for (int index = 0; index < repeats; ++index) {
        lookahead_kernel<<<impl.warp_blocks(), kWarpThreads, 0, impl.stream>>>(
                impl.states, impl.games, impl.tables, impl.config);
    }
    check(cudaGetLastError(), "lookahead kernel");
    check(cudaEventRecord(stop, impl.stream), "event record");
    check(cudaEventSynchronize(stop), "event sync");
    float milliseconds = 0.0F;
    check(cudaEventElapsedTime(&milliseconds, start, stop), "event elapsed");
    check(cudaEventDestroy(start), "event destroy");
    check(cudaEventDestroy(stop), "event destroy");
    if (decision_count != nullptr) {
        *decision_count = static_cast<u64>(repeats) * static_cast<u64>(impl.games);
    }
    return static_cast<double>(milliseconds) / 1000.0;
}

double CudaBatch::time_self_play(int decisions, int warmup, int observe_each, int packet_each,
                                    u64 *decision_count) {
    Impl &impl = *impl_;
    reset();
    if (packet_each != 0) {
        impl.ensure_packet();
    }
    if (observe_each != 0 || impl.warp_layout) {
        impl.ensure_observations();
    }
    const bool use_fast = (observe_each == 0 && packet_each == 0 && impl.fast_eligible());
    if (!use_fast) {
        impl.ensure_states_synced();
        impl.fast_valid = false;
    }
    const auto launch = [&](int count, int observe) {
        if (use_fast) {
            impl.run_fast_self_play(count);
        } else if (packet_each != 0) {
            cuda_detail::launch_self_play_packet(
                    impl.states, impl.deals, impl.base_seed, impl.games, count, observe,
                    impl.observations, impl.token_bits, impl.descriptors, impl.tables, impl.config,
                    impl.blocks(), kThreadsPerBlock, impl.stream);
            check(cudaGetLastError(), "self_play_packet_kernel");
        } else if (impl.warp_layout) {
            self_play_warp_kernel<<<impl.warp_blocks(), kWarpThreads, 0, impl.stream>>>(
                    impl.states, impl.deals, impl.base_seed, impl.games, count, observe,
                    impl.observations, impl.tables, impl.config);
            check(cudaGetLastError(), "self_play_warp_kernel");
        } else if (observe != 0) {
            self_play_kernel<true><<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
                    impl.states, impl.deals, impl.base_seed, impl.games, count,
                    impl.observations, impl.tables, impl.config);
            check(cudaGetLastError(), "self_play_observe_kernel");
        } else {
            self_play_kernel<false><<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
                    impl.states, impl.deals, impl.base_seed, impl.games, count, nullptr,
                    impl.tables, impl.config);
            check(cudaGetLastError(), "self_play_kernel");
        }
    };

    if (warmup > 0) {
        launch(warmup, 0);
        check(cudaStreamSynchronize(impl.stream), "warmup sync");
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "event create");
    check(cudaEventCreate(&stop), "event create");
    check(cudaEventRecord(start, impl.stream), "event record");
    launch(decisions, observe_each);
    check(cudaEventRecord(stop, impl.stream), "event record");
    check(cudaEventSynchronize(stop), "event sync");
    float milliseconds = 0.0F;
    check(cudaEventElapsedTime(&milliseconds, start, stop), "event elapsed");
    check(cudaEventDestroy(start), "event destroy");
    check(cudaEventDestroy(stop), "event destroy");
    if (decision_count != nullptr) {
        *decision_count = static_cast<u64>(decisions) * static_cast<u64>(impl.games);
    }
    return static_cast<double>(milliseconds) / 1000.0;
}

void CudaBatch::encode_packet() {
    Impl &impl = *impl_;
    impl.ensure_states_synced();
    impl.ensure_packet();
    cuda_detail::launch_packet(impl.states, impl.token_bits, impl.descriptors, impl.games,
                               impl.blocks(), kThreadsPerBlock, impl.stream);
    check(cudaGetLastError(), "packet_kernel");
    check(cudaStreamSynchronize(impl.stream), "packet sync");
}

void CudaBatch::download_packet(std::uint16_t *tokens, std::int32_t *descriptors) const {
    const Impl &impl = *impl_;
    check(cudaMemcpyAsync(tokens, impl.token_bits,
                          static_cast<std::size_t>(impl.games) * cuda_detail::kTokenFloats *
                                  sizeof(std::uint16_t),
                          cudaMemcpyDeviceToHost, impl.stream),
          "copy tokens");
    check(cudaMemcpyAsync(descriptors, impl.descriptors,
                          static_cast<std::size_t>(impl.games) * cuda_detail::kActionDescriptorInts *
                                  sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost, impl.stream),
          "copy descriptors");
    check(cudaStreamSynchronize(impl.stream), "packet download sync");
}

} // namespace h3sim
