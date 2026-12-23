// CUDA batch kernels for the riichi rule core.
//
// Packet encoding lives in packet.cu; this TU deliberately does not include
// token_wire.hpp, so rule changes do not rebuild the large wire encoder.
// First implementation: one thread per game. Each lane keeps its whole state
// in thread-local memory for the duration of a self-play run, so a decision
// touches no global state. The rule code is the same header the CPU reference
// uses; only the wall generation and the action policy live here.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "detail/swar_helpers.cuh"
#include "fast_hand.hpp"
#include "fast_state.hpp"
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/evaluate.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/packet_v73.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/unseen_pool.hpp"
#include "mahcu/wall.hpp"
#include "observe.hpp"
#include "packet.hpp"

namespace mahcu::cuda_detail {
void launch_extract_lane_rollout_meta(
    const fast::DeviceBatch& batch,
    LaneRolloutMeta* d_out,
    int num_lanes,
    cudaStream_t stream
);
void launch_tile_worlds_for_actions(
    const fast::DeviceBatch& src,
    const fast::DeviceBatch& dst,
    int src_k,
    int m_actions,
    cudaStream_t stream,
    int src_offset = 0,
    const std::uint64_t* d_world_seeds = nullptr,
    u64* dst_lane_seeds = nullptr,
    bool enable_per_seat_queues = false
);
void launch_copy_indexed_pairs(
    const fast::DeviceBatch& src,
    const fast::DeviceBatch& dst,
    const int* d_src_lanes,
    int count,
    int dst_offset,
    int dst_stride,
    cudaStream_t stream,
    u64* dst_lane_seeds = nullptr,
    u64 pair_seed_base = 0ULL,
    bool enable_per_seat_queues = false
);
void launch_enable_per_seat_queues(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    const RuleConfig& rules,
    int dst_offset,
    int count,
    int pair_stride,
    cudaStream_t stream
);
void launch_extract_v72_b2_wait_danger(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    const RuleConfig& rules,
    u64* d_wait_u64,
    u64* d_danger_u64,
    cudaStream_t stream
);
void launch_extract_v72_b2_wait_danger_state(
    const State* states,
    int games,
    const Tables& tables,
    const RuleConfig& rules,
    u64* d_wait_u64,
    u64* d_danger_u64,
    cudaStream_t stream
);
void launch_inject_belief_worlds(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    const BeliefWorldInjectViews& views,
    const RuleConfig& rules,
    cudaStream_t stream
);
void launch_compute_analytical_dealin_table(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    int hero_seat,
    int num_worlds,
    const RuleConfig& rules,
    DealInTable34* d_out,
    cudaStream_t stream,
    const OorasuDealInSpec* oorasu_opt
);
void launch_packet_v73_public_fast_ex(
    const fast::DeviceBatch& batch,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    const i32* event_lens_opt,
    void* stream
);
void launch_packet_v73_public_state_ex(
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    const i32* event_lens_opt,
    void* stream
);
}  // namespace mahcu::cuda_detail

namespace mahcu::aivat_detail {
void launch_aivat_observe_post_step_4seat(
    fast::DeviceBatch batch,
    Tables tables,
    AivatLaneState* d_states_4b,
    int stride,
    cudaStream_t stream
);
}  // namespace mahcu::aivat_detail

namespace mahcu {
namespace {

constexpr unsigned int kThreadsPerBlock = 64;
constexpr unsigned int kWarpThreads = 64;  // two warps per block, one game per warp

void check(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
    }
}

__global__ void reset_kernel(
    State* states,
    u32* deals,
    u64 base_seed,
    int games,
    Tables tables,
    EngineConfig config
) {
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

__global__ void reset_ids_kernel(
    State* states,
    const u8* physical_ids,
    const int* dealers,
    int games,
    Tables tables,
    EngineConfig config
) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= games) {
        return;
    }
    PreparedRound prepared{};
    prepare_round_assets(
        tables,
        config.rules,
        physical_ids + static_cast<std::size_t>(lane) * kPhysicalTiles,
        prepared
    );
    State state;
    reset_with_dealer(tables, state, dealers[lane], prepared, config);
    states[lane] = state;
}

__global__ void step_ids_kernel(
    State* states,
    const i32* actions,
    const u8* next_physical_ids,
    int games,
    Tables tables,
    EngineConfig config
) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= games) {
        return;
    }
    State state = states[lane];
    PreparedRound prepared{};
    prepare_round_assets(
        tables,
        config.rules,
        next_physical_ids + static_cast<std::size_t>(lane) * kPhysicalTiles,
        prepared
    );
    step(tables, state, static_cast<int>(actions[lane]), prepared, config);
    states[lane] = state;
}

// The observation encoder is large enough to inflate the rules-only kernel's
// register and stack footprint even when `observe_each` is zero. Compile it
// out for the rules-only instantiation and keep a separate observing variant.
template <bool kObserve>
__global__ void self_play_kernel(
    State* states,
    u32* deals,
    u64 base_seed,
    int games,
    int decisions,
    Observation* observations,
    Tables tables,
    EngineConfig config
) {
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

__global__ void self_play_warp_kernel(
    State* states,
    u32* deals,
    u64 base_seed,
    int games,
    int decisions,
    int observe_each,
    Observation* observations,
    Tables tables,
    EngineConfig config
) {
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

__global__ void step_kernel(
    State* states,
    const i32* actions,
    u32* deals,
    u64 base_seed,
    int games,
    Tables tables,
    EngineConfig config
) {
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

// Four games share a warp, eight lanes each. The wait scatter, the four claim
// rows and the eight ron/tsumo judgements (two lanes per seat) all run with a
// fully active warp; no phase leaves 24 of 32 lanes idle. A compact shared
// record per game replaces the old whole-`State` copy, so the kernel loads and
// stores only the fields the judge reads.
inline constexpr int kLookaheadThreads = 128;
inline constexpr int kLookaheadWarps = kLookaheadThreads / 32;
inline constexpr int kLookaheadGamesPerWarp = 4;
inline constexpr int kLookaheadGamesPerBlock = kLookaheadWarps * kLookaheadGamesPerWarp;
inline constexpr int kLookaheadLanesPerGame = 32 / kLookaheadGamesPerWarp;
static_assert(kLookaheadLanesPerGame == 8, "four games per warp means eight lanes per game");

struct alignas(16) LookaheadGame {
    i8 hand_with_red[kPlayers][kTileTypesWithRed];
    u16 melds[kPlayers][kMaxMelds];
    i8 dora[2][kTileTypes];
    i8 seat_wind[kPlayers];
    i8 meld_counts[kPlayers];
    u8 riichi[kPlayers];
    u8 furiten[kPlayers];
    u8 can_win[kPlayers];
    u8 has_yaku_cur[kPlayers];
    i8 current;
    i8 prevalent_wind;
    i8 ron_tile;
    i8 tsumo_tile;
    i8 target;
    u8 haitei;
    u8 cannot_kan;
    u8 kokushi;
    u64 cur_win_mask;
};

static_assert(sizeof(LookaheadGame) % 16 == 0, "shared game record must stay 16 B aligned");
static_assert(sizeof(State) % 4 == 0, "State keeps its 4-byte field groups word aligned");
static_assert(
    (offsetof(State, players) + offsetof(PlayerState, hand_with_red)) % 4 == 0,
    "hand_with_red must be word aligned for the packed copy"
);
static_assert(
    (offsetof(State, players) + offsetof(PlayerState, melds)) % 4 == 0,
    "melds must be word aligned for the packed copy"
);
// Both byte blocks are copied as 32-bit words; their sizes are multiples of 4
// and their shared offsets (hand 0, melds 148) stay word aligned.
inline constexpr int kLookaheadHandWords = (kPlayers * kTileTypesWithRed) / 4;
inline constexpr int kLookaheadMeldWords = (kPlayers * kMaxMelds * 2) / 4;
inline constexpr int kLookaheadDoraWords = (2 * kTileTypes) / 4;
static_assert(kPlayers * kTileTypesWithRed == kLookaheadHandWords * 4, "hand copy is 148 B");
static_assert(kPlayers * kMaxMelds * 2 == kLookaheadMeldWords * 4, "meld copy is 32 B");
static_assert(2 * kTileTypes == kLookaheadDoraWords * 4, "dora rows are 68 B");

__global__ void lookahead_kernel(State* states, int games, Tables tables, EngineConfig config) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int sub = lane / kLookaheadLanesPerGame;
    const int sl = lane % kLookaheadLanesPerGame;
    const int game =
        (static_cast<int>(blockIdx.x) * kLookaheadWarps + warp) * kLookaheadGamesPerWarp + sub;
    const bool active = game < games;
    __shared__ LookaheadGame shared_games[kLookaheadGamesPerBlock];
    LookaheadGame& sh = shared_games[warp * kLookaheadGamesPerWarp + sub];

    // Phase 1: the round scalars, the per-seat fields the judge reads, and the
    // three raw byte blocks. Every lane moves one 32-bit word per iteration.
    if (active) {
        const State& source = states[game];
        u32* dst_hand = reinterpret_cast<u32*>(&sh.hand_with_red[0][0]);
        const u32* src_hand =
            reinterpret_cast<const u32*>(&states[game].players.hand_with_red[0][0]);
        for (int index = sl; index < kLookaheadHandWords; index += kLookaheadLanesPerGame) {
            dst_hand[index] = src_hand[index];
        }
        u32* dst_melds = reinterpret_cast<u32*>(&sh.melds[0][0]);
        const u32* src_melds = reinterpret_cast<const u32*>(&states[game].players.melds[0][0]);
        for (int index = sl; index < kLookaheadMeldWords; index += kLookaheadLanesPerGame) {
            dst_melds[index] = src_melds[index];
        }
        u32* dst_dora = reinterpret_cast<u32*>(&sh.dora[0][0]);
        for (int index = sl; index < kLookaheadDoraWords; index += kLookaheadLanesPerGame) {
            dst_dora[index] = 0U;
        }
        if (sl < kPlayers) {
            sh.seat_wind[sl] = source.round.seat_wind[sl];
            sh.meld_counts[sl] = source.players.meld_counts[sl];
            sh.riichi[sl] = source.players.riichi[sl] ? 1 : 0;
            sh.furiten[sl] =
                (source.players.furiten_by_discard[sl] || source.players.furiten_by_pass[sl]) ? 1
                                                                                              : 0;
            sh.has_yaku_cur[sl] = 0;
            sh.can_win[sl] = 0;
        }
        if (sl == 0) {
            sh.current = source.current_player;
            sh.prevalent_wind = static_cast<i8>(source.round.round / kPlayers);
            sh.target = source.round.target;
            sh.ron_tile = source.round.target >= 0 ? source.round.target : source.round.last_draw;
            sh.tsumo_tile = (source.round.per_seat_queues != 0U)
                ? source.round.deck[peek_seat_draw_ix(
                      source.round.deck,
                      source.round.seat_draw_cnt,
                      source.round.dealer,
                      next_seat(source.current_player),
                      static_cast<int>(source.round.last_deck_ix)
                  )]
                : source.round.deck[source.round.next_deck_ix];
            sh.haitei = (source.round.is_haitei || live_wall_is_empty(source)) ? 1 : 0;
            int total_kan = 0;
            for (int player = 0; player < kPlayers; ++player) {
                total_kan += source.players.n_kan[player];
            }
            sh.cannot_kan = total_kan >= kMaxKansPerRound ? 1 : 0;
        }
    }
    __syncwarp();

    // Phase 2: dora rows, the SWAR wait mask for the current hand, and the
    // per-seat wait bit the claim rows need.
    u32 win_lo = 0U;
    u32 win_hi = 0U;
    u32 kokushi = 0U;
    if (active) {
        if (sl == 0) {
            for (int index = 0; index < kMaxDoraIndicators; ++index) {
                const int indicator = states[game].round.dora_indicators[index];
                if (indicator >= 0) {
                    const int type = dora_of_indicator(to_tile_type(indicator));
                    sh.dora[0][type] = static_cast<i8>(sh.dora[0][type] + 1);
                    sh.dora[1][type] = static_cast<i8>(sh.dora[1][type] + 1);
                }
                const int ura = states[game].round.ura_dora_indicators[index];
                if (config.rules.enable_ura_dora && ura >= 0) {
                    const int type = dora_of_indicator(to_tile_type(ura));
                    sh.dora[1][type] = static_cast<i8>(sh.dora[1][type] + 1);
                }
            }
        }

        // `hand_with_red` is canonical; folding its red fives reproduces
        // players.hand exactly, which is the count vector the SWAR wait mask
        // consumes. Two lanes own each of the four groups, so the type sweep is
        // five dependent steps instead of a thirty-four step serial chain on
        // one of the eight lanes; the pair halves join with one shuffle each
        // and the assembled group words reach every lane with three more.
        const int grp = sl >> 1;
        const int par = sl & 1;
        const int cur = static_cast<int>(sh.current);
        const i8* hand = &sh.hand_with_red[cur][0];
        const int base = (grp < 3) ? grp * 9 : 27;
        const int span = (grp < 3) ? 9 : 7;
        const int half = (span + 1) >> 1;
        const int begin = par * half;
        const int end = (begin + half) < span ? (begin + half) : span;
        u32 gword = 0U;
        u32 gsum = 0U;
        for (int k = begin; k < end; ++k) {
            u32 count = static_cast<u32>(hand[base + k]);
            if (k == 4 && grp < 3) {
                // The red five of this suit doubles the same face.
                count += static_cast<u32>(hand[34 + grp]);
            }
            gword |= count << static_cast<u32>(k * 3);
            gsum += count;
        }
        gword = gword + __shfl_xor_sync(0xFFFFFFFFU, gword, 1);
        gsum = gsum + __shfl_xor_sync(0xFFFFFFFFU, gsum, 1);
        if (par == 0 && grp < 3) {
            // The 27-bit suit words carry their own tile count above bit 26.
            gword += gsum << 27U;
        }
        const int lane_base = sub * kLookaheadLanesPerGame;
        const u32 hm = __shfl_sync(0xFFFFFFFFU, gword, lane_base + 0);
        const u32 hp = __shfl_sync(0xFFFFFFFFU, gword, lane_base + 2);
        const u32 hs = __shfl_sync(0xFFFFFFFFU, gword, lane_base + 4);
        const u32 hz = __shfl_sync(0xFFFFFFFFU, gword, lane_base + 6);
        u64 win_mask = fast::fast_can_win_mask(tables, hm, hp, hs, hz);
        const bool is_closed = sh.meld_counts[cur] == 0;
        kokushi = (is_closed && fast::fast_kokushi_candidate(hm, hp, hs)) ? 1U : 0U;
        if (is_closed) {
            win_mask |= cuda_detail::kokushi_wait_mask_swar(hm, hp, hs, hz);
        }
        win_lo = static_cast<u32>(win_mask);
        win_hi = static_cast<u32>(win_mask >> 32U);
    }
    if (active && sl < kPlayers && sh.target >= 0) {
        const int type = to_tile_type(static_cast<int>(sh.target));
        sh.can_win[sl] = states[game].players.can_win[sl][type] ? 1 : 0;
    }
    __syncwarp();

    // Every lane of the group already holds the same wait mask, so no
    // broadcast shuffle is needed: only the shared record has to be filled.
    if (active && sl == 0) {
        sh.kokushi = static_cast<u8>(kokushi);
        sh.cur_win_mask = static_cast<u64>(win_lo) | (static_cast<u64>(win_hi) << 32U);
    }

    // Phase 3: refresh the current seat's 34 waits, eight lanes at a time.
    if (active) {
        const int player = static_cast<int>(sh.current);
        const u64 win_mask = static_cast<u64>(win_lo) | (static_cast<u64>(win_hi) << 32U);
        for (int wait = sl; wait < kTileTypes; wait += kLookaheadLanesPerGame) {
            states[game].players.can_win[player][wait] =
                ((win_mask >> static_cast<u32>(wait)) & 1ULL) != 0ULL;
        }
    }

    // Phase 4: every lane judges, two per seat (ron and tsumo).
    if (active) {
        const int player = sl >> 1;
        const bool is_ron = (sl & 1) == 0;
        const i8* dora = sh.dora[sh.riichi[player] ? 1 : 0];
        const int tile = is_ron ? static_cast<int>(sh.ron_tile) : static_cast<int>(sh.tsumo_tile);
        const YakuValue value = yaku_evaluate(
            tables,
            &sh.hand_with_red[player][0],
            &sh.melds[player][0],
            static_cast<int>(sh.meld_counts[player]),
            tile,
            sh.riichi[player] != 0,
            is_ron,
            static_cast<int>(sh.prevalent_wind),
            static_cast<int>(sh.seat_wind[player]),
            dora,
            config.rules.use_red_fives,
            nullptr,
            config.rules.enable_single_double_yakuman
        );
        const int column = is_ron ? kWinCurrentTile : kWinNextDraw;
        states[game].players.has_yaku[player][column] = value.has_yaku;
        states[game].players.fan[player][column] = value.fan;
        states[game].players.fu[player][column] = value.fu;
        if (is_ron) {
            sh.has_yaku_cur[player] = value.has_yaku ? 1 : 0;
        }
    }
    __syncwarp();

    // Phase 5: claim rows for the tile on offer, only while a discard is
    // pending. Rows of a state with no target stay exactly as the step left
    // them, like the reference mask writer. The four 87-byte rows are one
    // contiguous 348-byte block, so the clear is 4-byte stores spread over the
    // group's eight lanes instead of 87 single-byte stores on four of them.
    // `State` only guarantees 4-byte alignment (`legal_action_mask` sits at
    // offset 428 inside it), so the wider store is not available here.
    constexpr int kClaimRowBytes = kPlayers * kMaxActions;
    static_assert(kClaimRowBytes % 4 == 0, "claim rows must clear in whole words");
    if (active && sh.target >= 0) {
        u32* const rows = reinterpret_cast<u32*>(&states[game].players.legal_action_mask[0][0]);
        for (int i = sl; i < kClaimRowBytes / 4; i += kLookaheadLanesPerGame) {
            rows[i] = 0U;
        }
    }
    __syncwarp();
    if (active && sh.target >= 0 && sl < kPlayers) {
        const int player = sl;
        const int tile = static_cast<int>(sh.target);
        const i8* hand = &sh.hand_with_red[player][0];
        u8* row = states[game].players.legal_action_mask[player];
        const bool cannot_meld = sh.riichi[player] != 0 || sh.haitei != 0;
        bool pon = hand_can_no_red_pon(hand, tile);
        bool pon_red = hand_can_red_pon(hand, tile);
        bool open_kan = hand_can_open_kan(hand, tile) && sh.cannot_kan == 0;
        if (cannot_meld) {
            pon = false;
            pon_red = false;
            open_kan = false;
        }
        row[kActionPon] = pon ? 1 : 0;
        row[kActionPonRed] = pon_red ? 1 : 0;
        row[kActionOpenKan] = open_kan ? 1 : 0;
        const int type = to_tile_type(tile);
        bool can_ron = false;
        if (player == static_cast<int>(sh.current)) {
            can_ron = ((sh.cur_win_mask >> static_cast<u32>(type)) & 1ULL) != 0ULL;
        } else {
            can_ron = sh.can_win[player] != 0;
        }
        const bool has_yaku = sh.has_yaku_cur[player] != 0;
        row[kActionRon] =
            ((has_yaku || sh.haitei != 0) && can_ron && sh.furiten[player] == 0) ? 1 : 0;
    }
}

// One warp covers 32 consecutive games. The three mask words are one coalesced
// load per lane; the unpacked 87-byte rows are flushed back as u32 words so the
// host-side `download_legal_masks` buffer is written at full bandwidth.
static_assert((32 * kMaxActions) % 4 == 0, "warp mask flush must be u32-aligned");

__global__ void extract_fast_legal_masks_kernel(fast::DeviceBatch batch, u8* MAHCU_RESTRICT out) {
    __shared__ __align__(16) u8 sh_mask[32][kMaxActions];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g_base = static_cast<int>(blockIdx.x) * 32;
    const int g = g_base + lane;
    if (g < batch.games) {
        const u32 m0 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask0)];
        const u32 m1 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask1)];
        const u32 m2 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask2)];
#pragma unroll
        for (int bit = 0; bit < kMaxActions; ++bit) {
            const u32 word = bit < 32 ? m0 : (bit < 64 ? m1 : m2);
            sh_mask[lane][bit] = static_cast<u8>((word >> static_cast<u32>(bit & 31)) & 1U);
        }
    }
    __syncwarp();
    const int remaining = (batch.games - g_base) * kMaxActions;
    if (remaining <= 0) {
        return;
    }
    constexpr int kFlushWords = (32 * kMaxActions) / 4;
    u8* dst = out + static_cast<std::size_t>(g_base) * static_cast<std::size_t>(kMaxActions);
    const u8* src = &sh_mask[0][0];
    if (remaining >= 32 * kMaxActions) {
        u32* dst32 = reinterpret_cast<u32*>(dst);
        const u32* src32 = reinterpret_cast<const u32*>(src);
        for (int i = lane; i < kFlushWords; i += 32) {
            dst32[i] = src32[i];
        }
    } else {
        // Partial tail warp: only whole games exist in the output buffer.
        for (int i = lane; i < remaining; i += 32) {
            dst[i] = src[i];
        }
    }
}

__global__ void extract_fast_current_players_kernel(
    fast::DeviceBatch batch,
    i8* MAHCU_RESTRICT out
) {
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= batch.games) {
        return;
    }
    const u32 flags1 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    out[g] = static_cast<i8>((flags1 >> 8U) & 3U);
}

__global__ void extract_fast_terminated_kernel(fast::DeviceBatch batch, u8* MAHCU_RESTRICT out) {
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= batch.games) {
        return;
    }
    const u32 rpack = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    out[g] = static_cast<u8>((rpack >> 28U) & 1U);
}

// Compute settled points (score * 100) and wind-tiebroken placement ranks (1..4)
// directly from ColdMeta without unpacking legacy AoS State.
__global__ void extract_fast_outcomes_kernel(
    fast::DeviceBatch batch,
    i32* MAHCU_RESTRICT out_scores4,
    u8* MAHCU_RESTRICT out_ranks4
) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= batch.games) {
        return;
    }
    const fast::ColdMeta& cm = batch.cold[lane];
    int order[kPlayers] = {0, 1, 2, 3};
    for (int i = 0; i < kPlayers; ++i) {
        for (int j = i + 1; j < kPlayers; ++j) {
            const int a = order[i];
            const int b = order[j];
            if (cm.score[b] > cm.score[a] ||
                (cm.score[b] == cm.score[a] && cm.init_wind[b] < cm.init_wind[a])) {
                order[i] = b;
                order[j] = a;
            }
        }
    }
    const std::size_t base = static_cast<std::size_t>(lane) * static_cast<std::size_t>(kPlayers);
    if (out_scores4 != nullptr) {
        for (int p = 0; p < kPlayers; ++p) {
            out_scores4[base + static_cast<std::size_t>(p)] = cm.score[p] * 100;
        }
    }
    if (out_ranks4 != nullptr) {
        for (int r = 0; r < kPlayers; ++r) {
            out_ranks4[base + static_cast<std::size_t>(order[r])] = static_cast<u8>(r + 1);
        }
    }
}

struct EarlyCompactDescEvArgs {
    const std::int8_t* MAHCU_RESTRICT dense_desc;
    std::int8_t* MAHCU_RESTRICT compact_desc;
    std::uint32_t* MAHCU_RESTRICT offsets_out;
    std::uint8_t* MAHCU_RESTRICT lc_out;
    std::uint32_t* MAHCU_RESTRICT d_tc2;
    int games;
    std::uint32_t cap_cands;
    int ev_cap;
    std::uint8_t compute_evlen;
};

// Early descriptor compaction + bit-exact event_lens max reduction (4 warps/CTA, STACK: 0).
// Runs immediately after v7.1 core so [total_cands, max_evlen] D2H + event record overlap
// behind ~1.8 ms of v7.2 public/tenpai/dama + v7.3 + v7.2 priv + B2 GPU work.
template <bool kFromFast>
__global__ void __launch_bounds__(128, 6) early_compact_desc_evlen_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    EarlyCompactDescEvArgs a
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.games) {
        return;
    }

    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.dense_desc + static_cast<std::size_t>(g) * static_cast<std::size_t>(kNumActionsV71) * 16U
    );
    const u32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;
    constexpr u32 kFull = 0xFFFFFFFFU;

    const auto probe = [&](int p_chunk) -> u32 {
        const int act = p_chunk * 32 + lane;
        const bool ok = (act < kNumActionsV71) &&
            (a.dense_desc
                 [(static_cast<std::size_t>(g) * static_cast<std::size_t>(kNumActionsV71) +
                   static_cast<std::size_t>(act)) *
                  16U] >= 0);
        return __ballot_sync(kFull, ok);
    };
    const u32 m0 = probe(0);
    const u32 m1 = probe(1);
    const u32 m2 = probe(2);
    const u32 m3 = probe(3);
    const u32 c0 = static_cast<u32>(__popc(m0));
    const u32 c1 = static_cast<u32>(__popc(m1));
    const u32 c2 = static_cast<u32>(__popc(m2));
    const u32 c3 = static_cast<u32>(__popc(m3));
    const u32 lc = c0 + c1 + c2 + c3;

    int n_ev_loc = 0;
    if (a.compute_evlen != 0U) {
        int rstep = 0;
        int n_dora = 1;
        if constexpr (kFromFast) {
            (void)states;
            const u32 rp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
            rstep = clamp_int(static_cast<int>((rp >> 16U) & 0xFFU), 0, kActionHistoryLength);
            n_dora = clamp_int(1 + static_cast<int>((rp >> 24U) & 7U), 1, kMaxDoraIndicators);
        } else {
            (void)batch;
            const State& st = states[g];
            rstep = clamp_int(static_cast<int>(st.round.round_step), 0, kActionHistoryLength);
            n_dora = clamp_int(1 + static_cast<int>(st.round.n_kan_doras), 1, kMaxDoraIndicators);
        }
        if (lane == 0) {
            for (int d = 0; d < n_dora; ++d) {
                int di = -1;
                if constexpr (kFromFast) {
                    di = static_cast<int>(batch.cold[g].dora_indicators[d]);
                } else {
                    di = static_cast<int>(states[g].round.dora_indicators[d]);
                }
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++n_ev_loc;
                }
            }
        }
        if (rstep > 0) {
            for (int stp = lane; stp < rstep; stp += 32) {
                int act = 0;
                if constexpr (kFromFast) {
                    const u16 w = batch.history[fast::aosoa_idx(g, kActionHistoryLength, stp)];
                    act = static_cast<int>(w & 0x7FU);
                } else {
                    act = static_cast<int>(states[g].round.action_history[1][stp]) & 0x7F;
                }
                if ((act >= 0 && act < kTileTypesWithRed) || act == kActionRiichi ||
                    is_self_kan_action(act) || (act >= kActionPon && act <= kActionChiRRed)) {
                    ++n_ev_loc;
                }
            }
        } else if (lane < kPlayers) {
            const int p_seat = lane;
            int dcp = 0;
            int mcp = 0;
            if constexpr (kFromFast) {
                const u32 dm = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kDiscAndMeta)];
                const u32 hz =
                    batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + p_seat)];
                dcp = static_cast<int>((dm >> static_cast<u32>(p_seat * 5)) & 31U);
                mcp = static_cast<int>((hz >> 24U) & 7U);
            } else {
                dcp = static_cast<int>(states[g].players.discard_counts[p_seat]);
                mcp = static_cast<int>(states[g].players.meld_counts[p_seat]);
            }
            for (int s_slot = 0; s_slot < dcp && s_slot < kMaxRiverTiles; ++s_slot) {
                u16 rv = kEmptyRiver;
                if constexpr (kFromFast) {
                    rv = batch.river[fast::aosoa_idx(g, 96, p_seat * kMaxRiverTiles + s_slot)];
                } else {
                    rv = states[g].players.river[p_seat][s_slot];
                }
                if (river_tile(rv) >= 0) {
                    n_ev_loc += river_is_riichi(rv) ? 2 : 1;
                }
            }
            for (int m_slot = 0; m_slot < mcp && m_slot < kMaxMelds; ++m_slot) {
                u16 mw = kEmptyMeld;
                if constexpr (kFromFast) {
                    mw = batch.melds[fast::aosoa_idx(g, 16, p_seat * kMaxMelds + m_slot)];
                } else {
                    mw = states[g].players.melds[p_seat][m_slot];
                }
                if (!meld_is_empty(mw)) {
                    ++n_ev_loc;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            n_ev_loc += __shfl_xor_sync(kFull, n_ev_loc, off);
        }
    }

    u32 base = 0U;
    if (lane == 0) {
        if (a.compute_evlen != 0U) {
            const int n_ev = (n_ev_loc < a.ev_cap) ? n_ev_loc : a.ev_cap;
            if (n_ev > 0) {
                atomicMax(a.d_tc2 + 1, static_cast<u32>(n_ev));
            }
        }
        base = (lc > 0U) ? atomicAdd(a.d_tc2, lc) : 0U;
        if (base + lc > a.cap_cands) {
            a.lc_out[g] = 0U;
            a.offsets_out[g] = 0U;
        } else {
            a.offsets_out[g] = base;
            a.lc_out[g] = static_cast<std::uint8_t>(lc);
        }
    }
    base = __shfl_sync(kFull, base, 0);
    if (lc == 0U || base + lc > a.cap_cands) {
        return;
    }

    auto* dst_u4 = reinterpret_cast<uint4*>(a.compact_desc);
    const auto emit = [&](int p_chunk, u32 mask_p, u32 pref) {
        if (((mask_p >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const int act = p_chunk * 32 + lane;
            const u32 idx = base + pref + static_cast<u32>(__popc(mask_p & lt_mask));
            dst_u4[idx] = src_u4[act];
        }
    };
    emit(0, m0, 0U);
    emit(1, m1, c0);
    emit(2, m2, c0 + c1);
    emit(3, m3, c0 + c1 + c2);
}

struct ExtractOorasuArgs {
    const std::uint32_t* MAHCU_RESTRICT rows;
    const std::uint16_t* MAHCU_RESTRICT slot;
    const std::uint8_t* MAHCU_RESTRICT seat;
    MahcuOorasuMeta* MAHCU_RESTRICT out;
    std::uint32_t* MAHCU_RESTRICT any_active;
    int n_rows;
    bool enable_kiriage_mangan;
};

__global__ void extract_v71_oorasu_meta_kernel(fast::DeviceBatch batch, ExtractOorasuArgs a) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= a.n_rows) {
        return;
    }
    const std::uint32_t row = (a.rows != nullptr) ? a.rows[i] : static_cast<std::uint32_t>(i);
    const int g = static_cast<int>(a.slot[row]);
    MahcuOorasuMeta m{};
    if (g < 0 || g >= batch.games) {
        a.out[i] = m;
        return;
    }
    const fast::ColdMeta& cm = batch.cold[g];
    const u32 f0 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    const u32 rp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    const u32 m2 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask2)];
    const int seat = static_cast<int>(a.seat[row] & 3U);
    const int dlr = static_cast<int>((f1 >> 10U) & 3U);
    const int last_p = static_cast<int>((f1 >> 12U) & 7U) - 1;
    const int rnd = static_cast<int>(cm.round);
    const int rlim = static_cast<int>(cm.round_limit);
    const bool is_al = (rnd >= rlim);
    const bool can_tsumo = ((m2 >> static_cast<u32>(kActionTsumo - 64)) & 1U) != 0U;
    const bool can_ron = ((m2 >> static_cast<u32>(kActionRon - 64)) & 1U) != 0U;
    const int next_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
    const int last_ix = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
    const int lw = clamp_int(next_ix - last_ix + 1, 0, 70);
    const bool rii = ((f0 >> static_cast<u32>(seat)) & 1U) != 0U;

    m.valid = 1U;
    m.is_all_last = is_al ? 1U : 0U;
    m.seat = static_cast<u8>(seat);
    m.dealer = static_cast<u8>(dlr);
    m.round_num = static_cast<u8>(rnd < 0 ? 0 : (rnd > 255 ? 255 : rnd));
    m.kyotaku = static_cast<u8>(cm.kyotaku < 0 ? 0 : (cm.kyotaku > 255 ? 255 : cm.kyotaku));
    m.honba = static_cast<u8>(cm.honba < 0 ? 0 : (cm.honba > 255 ? 255 : cm.honba));
    m.live_wall = static_cast<u8>(lw);
    m.riichi_accepted = rii ? 1U : 0U;
    m.can_ron = can_ron ? 1U : 0U;
    m.can_tsumo = can_tsumo ? 1U : 0U;
    m.ron_target_seat = (can_ron && last_p >= 0 && last_p < 4) ? static_cast<u8>(last_p) : 255U;
    for (int p = 0; p < kPlayers; ++p) {
        m.init_wind4[p] = static_cast<u8>(cm.init_wind[p] & 3);
        m.scores4[p] = cm.score[p] * 100;
    }
    if (is_al && (can_ron || can_tsumo)) {
        bool pure_first_turn = false;
        if (can_tsumo && !can_ron) {
            int total_melds = 0;
            for (int p = 0; p < kPlayers; ++p) {
                const u32 hz_p = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + p)];
                total_melds += static_cast<int>((hz_p >> 24U) & 7U);
            }
            pure_first_turn = ((kFirstDrawIndex - next_ix) <= kPlayers) && (total_melds == 0);
        }
        const bool hand_yak = (cm.fu[seat][kWinCurrentTile] == 0);
        const bool is_yak = hand_yak || pure_first_turn;
        const bool ippatsu = (((f0 >> static_cast<u32>(12 + seat)) & 1U) != 0U) && rii;
        const bool dbl_rii = ((f0 >> static_cast<u32>(8 + seat)) & 1U) != 0U;
        const bool robbing = ((f1 >> 28U) & 1U) != 0U;
        const bool after_kan = ((f1 >> 29U) & 1U) != 0U;
        const bool haitei = ((f1 >> 30U) & 1U) != 0U;
        i32 fan = cm.fan[seat][kWinCurrentTile];
        if (can_tsumo && !can_ron) {
            if (hand_yak) {
                fan += pure_first_turn ? 1 : 0;
            } else if (pure_first_turn) {
                fan = 1;
            }
        }
        const i32 fu = is_yak ? 0 : cm.fu[seat][kWinCurrentTile];
        if (!is_yak) {
            if (can_ron) {
                fan += (ippatsu ? 1 : 0) + (dbl_rii ? 1 : 0) + (robbing ? 1 : 0) +
                    ((haitei && !robbing) ? 1 : 0);
            } else {
                fan += (after_kan ? 1 : 0) + (ippatsu ? 1 : 0) + (dbl_rii ? 1 : 0) +
                    ((haitei && !after_kan) ? 1 : 0);
            }
        }
        const i32 b0 = yaku_score(fan, fu, a.enable_kiriage_mangan);
        const i32 b1 = is_yak ? b0 : yaku_score(fan + 1, fu, a.enable_kiriage_mangan);
        if (can_ron) {
            m.ron_pts = win_score(b0, seat == dlr) * 100;
            m.ron_pts_ura1 = win_score(b1, seat == dlr) * 100;
        }
        if (can_tsumo) {
            m.tsumo_basic_pts = b0;
            m.tsumo_basic_ura1 = b1;
        }
        m.win_han = static_cast<u8>(fan < 0 ? 0 : (fan > 255 ? 255 : fan));
        m.win_fu = static_cast<u8>(fu < 0 ? 0 : (fu > 255 ? 255 : fu));
        m.win_yakuman = is_yak ? 1U : 0U;
        if (a.any_active != nullptr && (m.ron_pts > 0 || m.tsumo_basic_pts > 0)) {
            atomicOr(a.any_active, 1U);
        }
    }
    a.out[i] = m;
}

// Opt-in VR-3 DrawCV-37 physical U_k[0..36] + draw metadata extraction (named struct args, STACK: 0).
struct ExtractDrawCv37Args {
    u8* MAHCU_RESTRICT u37_u8;
    i8* MAHCU_RESTRICT obs_tile_i8;
    u8* MAHCU_RESTRICT is_new_draw_u8;
    u8* MAHCU_RESTRICT draw_seat_u8;
    u8* MAHCU_RESTRICT is_rinshan_u8;
    const u8* MAHCU_RESTRICT kyoku_done_b_opt;
    const u8* MAHCU_RESTRICT term_done_b_opt;
    u32* MAHCU_RESTRICT last_draw_key_b_io;
    const u32* MAHCU_RESTRICT deals_opt;
    int games;
    u8 use_red_fives;
    u8 cfg_per_seat;
    u8 enable_kan_dora;
};

constexpr int kDrawCv37WarpsPerBlock = 4;
constexpr int kDrawCv37BlockThreads = kDrawCv37WarpsPerBlock * 32;

template <bool kFromFast>
__global__ void __launch_bounds__(kDrawCv37BlockThreads, 4) mahcu_extract_draw_cv37_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    ExtractDrawCv37Args a
) {
    __shared__ u32 s_u37[kDrawCv37WarpsPerBlock][40];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_in_blk = tid >> 5;
    const int lane = tid & 31;
    const int g = static_cast<int>(blockIdx.x) * kDrawCv37WarpsPerBlock + warp_in_blk;
    if (g >= a.games) {
        return;
    }

    bool terminated = false;
    bool draw_next = false;
    bool after_kan = false;
    int actor = 0;
    int last_draw = -1;
    int target = -1;
    int next_deck_ix = kFirstDrawIndex;
    int n_kan_doras = 0;
    int total_kans = 0;
    u32 draw_key = 0U;
    bool per_seat = false;

    if constexpr (kFromFast) {
        (void)states;
        const u32 rp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
        const u32 f1 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
        const u32 hz0 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + 0)];
        const u32 hz1 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + 1)];
        const u32 hz2 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + 2)];
        const u32 hz3 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + 3)];
        terminated = ((rp >> 28U) & 1U) != 0U;
        draw_next = ((f1 >> 27U) & 1U) != 0U;
        after_kan = ((f1 >> 29U) & 1U) != 0U;
        actor = static_cast<int>((f1 >> 8U) & 3U);
        last_draw = static_cast<int>((f1 >> 15U) & 63U) - 1;
        target = static_cast<int>((f1 >> 21U) & 63U) - 1;
        next_deck_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
        n_kan_doras = clamp_int(static_cast<int>((rp >> 24U) & 7U), 0, 4);
        total_kans = clamp_int(
            static_cast<int>(
                ((hz0 >> 27U) & 7U) + ((hz1 >> 27U) & 7U) + ((hz2 >> 27U) & 7U) +
                ((hz3 >> 27U) & 7U)
            ),
            0,
            kMaxKansPerRound
        );
        const u32 deal = batch.cold[g].deal;
        draw_key = ((deal & 0xFFFFU) << 16U) | (rp & 0xFFFFU);
        per_seat =
            (a.cfg_per_seat != 0U) || (batch.deck[fast::deck_idx(g, kDeckPerSeatFlagOff)] != 0U);
    } else {
        (void)batch;
        const State& st = states[g];
        terminated = st.terminated;
        draw_next = st.round.draw_next;
        after_kan = st.round.can_after_kan;
        actor = static_cast<int>(st.current_player) & 3;
        last_draw = static_cast<int>(st.round.last_draw);
        target = static_cast<int>(st.round.target);
        next_deck_ix = static_cast<int>(st.round.next_deck_ix);
        n_kan_doras = clamp_int(static_cast<int>(st.round.n_kan_doras), 0, 4);
        total_kans = clamp_int(
            static_cast<int>(st.players.n_kan[0]) + static_cast<int>(st.players.n_kan[1]) +
                static_cast<int>(st.players.n_kan[2]) + static_cast<int>(st.players.n_kan[3]),
            0,
            kMaxKansPerRound
        );
        const u32 deal = (a.deals_opt != nullptr)
            ? a.deals_opt[g]
            : static_cast<u32>(static_cast<u8>(st.round.round));
        const u32 rp16 = static_cast<u32>(static_cast<u8>(static_cast<i8>(st.round.next_deck_ix))) |
            (static_cast<u32>(static_cast<u8>(st.round.last_deck_ix)) << 8U);
        draw_key = ((deal & 0xFFFFU) << 16U) | rp16;
        per_seat = (st.round.per_seat_queues != 0U);
    }

    const bool kd = (a.kyoku_done_b_opt != nullptr) && (a.kyoku_done_b_opt[g] != 0U);
    const bool td = (a.term_done_b_opt != nullptr) && (a.term_done_b_opt[g] != 0U);
    const bool dup_draw =
        (a.last_draw_key_b_io != nullptr) && (draw_key == a.last_draw_key_b_io[g]);
    const bool is_new = (!terminated) && (!kd) && (!td) && (!draw_next) && (target < 0) &&
        (last_draw >= 0) && (last_draw < kTileTypesWithRed) && (!dup_draw);

    if (!is_new) {
        if (a.u37_u8 != nullptr) {
            u8* const dst = a.u37_u8 +
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kTileTypesWithRed);
            dst[lane] = 0U;
            if (lane < 5) {
                dst[32 + lane] = 0U;
            }
        }
        if (lane == 0) {
            if (a.obs_tile_i8 != nullptr) {
                a.obs_tile_i8[g] = static_cast<i8>(-1);
            }
            if (a.is_new_draw_u8 != nullptr) {
                a.is_new_draw_u8[g] = 0U;
            }
            if (a.draw_seat_u8 != nullptr) {
                a.draw_seat_u8[g] = 0U;
            }
            if (a.is_rinshan_u8 != nullptr) {
                a.is_rinshan_u8[g] = 0U;
            }
            if ((kd || td) && a.last_draw_key_b_io != nullptr) {
                a.last_draw_key_b_io[g] = draw_key;
            }
        }
        return;
    }

    const bool use_red = (a.use_red_fives != 0U);
    const int obs_t37 = use_red ? last_draw : to_tile_type(last_draw);

    if (a.u37_u8 != nullptr) {
        s_u37[warp_in_blk][lane] = 0U;
        if (lane < 5) {
            s_u37[warp_in_blk][32 + lane] = 0U;
        }
        __syncwarp();

        const int hi_ix = per_seat ? kFirstDrawIndex : next_deck_ix;
        const int hi_c = (hi_ix < kPhysicalTiles - 1) ? hi_ix : (kPhysicalTiles - 1);
        const bool en_kd = (a.enable_kan_dora != 0U);

        for (int ix = lane; ix <= hi_c; ix += 32) {
            if (deck_slot_is_unseen(ix, hi_c, n_kan_doras, total_kans, en_kd)) {
                int raw_t = -1;
                if constexpr (kFromFast) {
                    raw_t = static_cast<int>(batch.deck[fast::deck_idx(g, ix)]);
                } else {
                    raw_t = static_cast<int>(states[g].round.deck[ix]);
                }
                if (raw_t >= 0 && raw_t < kTileTypesWithRed) {
                    const int t = use_red ? raw_t : to_tile_type(raw_t);
                    atomicAdd(&s_u37[warp_in_blk][t], 1U);
                }
            }
        }
        __syncwarp();

        if (lane == 0 && obs_t37 >= 0 && obs_t37 < kTileTypesWithRed) {
            s_u37[warp_in_blk][obs_t37] += 1U;
        }
        __syncwarp();

        u8* const dst =
            a.u37_u8 + static_cast<std::size_t>(g) * static_cast<std::size_t>(kTileTypesWithRed);
        dst[lane] = static_cast<u8>(s_u37[warp_in_blk][lane]);
        if (lane < 5) {
            dst[32 + lane] = static_cast<u8>(s_u37[warp_in_blk][32 + lane]);
        }
    }

    if (lane == 0) {
        if (a.obs_tile_i8 != nullptr) {
            a.obs_tile_i8[g] = static_cast<i8>(obs_t37);
        }
        if (a.is_new_draw_u8 != nullptr) {
            a.is_new_draw_u8[g] = 1U;
        }
        if (a.draw_seat_u8 != nullptr) {
            a.draw_seat_u8[g] = static_cast<u8>(actor);
        }
        if (a.is_rinshan_u8 != nullptr) {
            a.is_rinshan_u8[g] = after_kan ? 1U : 0U;
        }
        if (a.last_draw_key_b_io != nullptr) {
            a.last_draw_key_b_io[g] = draw_key;
        }
    }
}

struct SyncDrawCv37KeysArgs {
    u32* MAHCU_RESTRICT last_draw_key_b;
    const u8* MAHCU_RESTRICT mask_b_opt;
    const u32* MAHCU_RESTRICT deals_opt;
    int games;
};

template <bool kFromFast>
__global__ void __launch_bounds__(256, 4) mahcu_sync_draw_cv37_keys_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    SyncDrawCv37KeysArgs a
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    if (a.mask_b_opt != nullptr && a.mask_b_opt[g] == 0U) {
        return;
    }
    u32 draw_key = 0U;
    if constexpr (kFromFast) {
        (void)states;
        const u32 rp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
        const u32 deal = batch.cold[g].deal;
        draw_key = ((deal & 0xFFFFU) << 16U) | (rp & 0xFFFFU);
    } else {
        (void)batch;
        const State& st = states[g];
        const u32 deal = (a.deals_opt != nullptr)
            ? a.deals_opt[g]
            : static_cast<u32>(static_cast<u8>(st.round.round));
        const u32 rp16 = static_cast<u32>(static_cast<u8>(static_cast<i8>(st.round.next_deck_ix))) |
            (static_cast<u32>(static_cast<u8>(st.round.last_deck_ix)) << 8U);
        draw_key = ((deal & 0xFFFFU) << 16U) | rp16;
    }
    a.last_draw_key_b[g] = draw_key;
}

}  // namespace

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

    void ensure_states(cudaStream_t init_stream = nullptr) {
        if (states != nullptr) {
            return;
        }
        cudaStream_t s = (init_stream != nullptr) ? init_stream : stream;
        const std::size_t state_bytes = static_cast<std::size_t>(games) * sizeof(State);
        check(cudaMalloc(&states, state_bytes), "cudaMalloc states");
        check(cudaMemsetAsync(states, 0, state_bytes, s), "cudaMemset states");
        check(
            cudaMalloc(&deals, static_cast<std::size_t>(games) * sizeof(u32)),
            "cudaMalloc deals"
        );
        check(
            cudaMalloc(&device_ids, static_cast<std::size_t>(games) * kPhysicalTiles),
            "cudaMalloc ids"
        );
    }

    void ensure_lane_seeds() {
        if (device_lane_seeds != nullptr) {
            return;
        }
        check(
            cudaMalloc(&device_lane_seeds, static_cast<std::size_t>(games) * sizeof(u64)),
            "cudaMalloc lane_seeds"
        );
    }

    void ensure_observations() {
        if (observations != nullptr) {
            return;
        }
        check(
            cudaMalloc(&observations, static_cast<std::size_t>(games) * sizeof(Observation)),
            "cudaMalloc observations"
        );
    }

    void ensure_fast(cudaStream_t init_stream = nullptr) {
        if (fast_allocated) {
            return;
        }
        cudaStream_t s_init = (init_stream != nullptr) ? init_stream : stream;
        const std::size_t num_warps = (static_cast<std::size_t>(games) + 31U) / 32U;
        const std::size_t padded = num_warps * 32U;
        auto alloc_dev = [](auto& ptr, std::size_t bytes, const char* label) {
            void* raw = nullptr;
            check(cudaMalloc(&raw, bytes), label);
            ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(raw);
        };
        const std::size_t hot_bytes =
            padded * static_cast<std::size_t>(fast::kHotWords) * sizeof(u32);
        const std::size_t pmask_bytes = padded * 12U * sizeof(u32);
        const std::size_t deck_bytes =
            padded * static_cast<std::size_t>(fast::kDeckStride) * sizeof(u8);
        const std::size_t river_bytes = padded * 96U * sizeof(u16);
        const std::size_t hist_bytes = padded * kActionHistoryLength * sizeof(u16);
        const std::size_t melds_bytes = padded * 16U * sizeof(u16);
        const std::size_t cold_bytes = static_cast<std::size_t>(games) * sizeof(fast::ColdMeta);
        alloc_dev(fast_batch.hot, hot_bytes, "cudaMalloc fast.hot");
        check(cudaMemsetAsync(fast_batch.hot, 0, hot_bytes, s_init), "cudaMemset fast.hot");
        alloc_dev(fast_batch.pmask, pmask_bytes, "cudaMalloc fast.pmask");
        check(cudaMemsetAsync(fast_batch.pmask, 0, pmask_bytes, s_init), "cudaMemset fast.pmask");
        alloc_dev(fast_batch.deck, deck_bytes, "cudaMalloc fast.deck");
        check(cudaMemsetAsync(fast_batch.deck, 0, deck_bytes, s_init), "cudaMemset fast.deck");
        alloc_dev(fast_batch.river, river_bytes, "cudaMalloc fast.river");
        check(cudaMemsetAsync(fast_batch.river, 0, river_bytes, s_init), "cudaMemset fast.river");
        alloc_dev(fast_batch.history, hist_bytes, "cudaMalloc fast.history");
        check(
            cudaMemsetAsync(fast_batch.history, 0, hist_bytes, s_init),
            "cudaMemset fast.history"
        );
        alloc_dev(fast_batch.melds, melds_bytes, "cudaMalloc fast.melds");
        check(cudaMemsetAsync(fast_batch.melds, 0, melds_bytes, s_init), "cudaMemset fast.melds");
        alloc_dev(fast_batch.cold, cold_bytes, "cudaMalloc fast.cold");
        check(cudaMemsetAsync(fast_batch.cold, 0, cold_bytes, s_init), "cudaMemset fast.cold");
        alloc_dev(
            fast_batch.cold_queue,
            static_cast<std::size_t>(games) * sizeof(int),
            "cudaMalloc fast.cold_queue"
        );
        alloc_dev(
            fast_batch.reset_queue,
            static_cast<std::size_t>(games) * sizeof(int),
            "cudaMalloc fast.reset_queue"
        );
        alloc_dev(
            fast_batch.kan_queue,
            static_cast<std::size_t>(games) * sizeof(int),
            "cudaMalloc fast.kan_queue"
        );
        alloc_dev(
            fast_batch.yaku_queue,
            static_cast<std::size_t>(games) * sizeof(int),
            "cudaMalloc fast.yaku_queue"
        );
        check(cudaMalloc(&fast_counters, 6U * sizeof(u32)), "cudaMalloc fast_counters");
        check(cudaMallocHost(&h_unfinished, sizeof(u32)), "cudaMallocHost h_unfinished");
        fast_batch.cold_count = fast_counters;
        fast_batch.unfinished = fast_counters + 1;
        fast_batch.next_warp = fast_counters + 2;
        fast_batch.reset_count = fast_counters + 3;
        fast_batch.kan_count = fast_counters + 4;
        fast_batch.yaku_count = fast_counters + 5;
        fast_batch.lane_seeds = nullptr;
        fast_batch.games = games;
        fast_allocated = true;
    }

    void ensure_fast_meta() {
        if (device_legal_masks != nullptr) {
            return;
        }
        check(
            cudaMalloc(
                &device_legal_masks,
                static_cast<std::size_t>(games) * static_cast<std::size_t>(kMaxActions)
            ),
            "cudaMalloc fast legal masks"
        );
        check(
            cudaMalloc(&device_current_players, static_cast<std::size_t>(games) * sizeof(i8)),
            "cudaMalloc fast current players"
        );
        check(
            cudaMalloc(&device_terminated, static_cast<std::size_t>(games) * sizeof(u8)),
            "cudaMalloc fast terminated"
        );
    }

    void ensure_states_synced(cudaStream_t target_stream = nullptr) {
        cudaStream_t s = (target_stream != nullptr) ? target_stream : stream;
        ensure_states(s);
        if (!fast_dirty) {
            return;
        }
        fast::launch_unpack_states(fast_batch, states, deals, tables, config, s);
        check(cudaGetLastError(), "unpack_states");
        fast_dirty = false;
    }

    void launch_kan_and_reset_concurrent(cudaStream_t target_stream = nullptr) {
        cudaStream_t s = (target_stream != nullptr) ? target_stream : stream;
        check(cudaEventRecord(ev_fork, s), "ev_fork record");
        check(cudaStreamWaitEvent(aux_stream, ev_fork, 0), "aux wait fork");
        check(cudaStreamWaitEvent(aux2_stream, ev_fork, 0), "aux2 wait fork");
        fast::launch_fast_kan_with_rules(fast_batch, tables, config.rules, aux_stream);
        check(cudaGetLastError(), "fast_kan_kernel");
        // The yaku commit shares no lane with kan or reset work (a lane carries
        // exactly one cold mode), so it gets its own stream and the cold step
        // below waits for both joins.
        fast::launch_fast_yaku_discard(fast_batch, tables, config, aux2_stream);
        check(cudaGetLastError(), "fast_yaku_discard_kernel");
        check(cudaEventRecord(ev_join, aux_stream), "ev_join record");
        check(cudaEventRecord(ev_join2, aux2_stream), "ev_join2 record");
        fast::launch_fast_round_reset(fast_batch, tables, base_seed, config, s);
        check(cudaGetLastError(), "fast_round_reset_kernel");
        check(cudaStreamWaitEvent(s, ev_join, 0), "stream wait join");
        check(cudaStreamWaitEvent(s, ev_join2, 0), "stream wait join2");
    }

    void launch_observe_and_packet(bool do_observe, bool do_packet) {
        if (do_observe && do_packet) {
            check(cudaEventRecord(ev_fork, stream), "ev_fork obs/pkt");
            check(cudaStreamWaitEvent(aux_stream, ev_fork, 0), "aux wait obs/pkt");
            cuda_detail::launch_observe_fast(fast_batch, observations, tables, aux_stream);
            check(cudaGetLastError(), "observe_fast_kernel");
            check(cudaEventRecord(ev_join, aux_stream), "ev_join obs/pkt");
            cuda_detail::launch_packet_fast(fast_batch, token_bits, descriptors, stream);
            check(cudaGetLastError(), "packet_fast_kernel");
            check(cudaStreamWaitEvent(stream, ev_join, 0), "stream wait obs/pkt");
        } else if (do_observe) {
            cuda_detail::launch_observe_fast(fast_batch, observations, tables, stream);
            check(cudaGetLastError(), "observe_fast_kernel");
        } else if (do_packet) {
            cuda_detail::launch_packet_fast(fast_batch, token_bits, descriptors, stream);
            check(cudaGetLastError(), "packet_fast_kernel");
        }
    }

    void run_fast_self_play(int decisions) {
        ensure_fast();
        if (!fast_valid) {
            fast::launch_pack_states(states, deals, base_seed, fast_batch, stream);
            check(cudaGetLastError(), "pack_states");
            fast_valid = true;
        }
        const int kBurst = (decisions >= 128) ? 96 : 32;
        const u32 num_warps = static_cast<u32>((games + 31) / 32);
        const u32 drain_threshold = (num_warps / 64U) > 16U ? (num_warps / 64U) : 16U;
        const int initial_rounds = (decisions + kBurst - 1) / kBurst + 1;
        bool first = true;
        for (int r = 0; r < initial_rounds; ++r) {
            check(cudaMemsetAsync(fast_counters, 0, 6U * sizeof(u32), stream), "zero counters");
            fast::launch_fast_hot_burst_with_rules(
                fast_batch,
                tables,
                decisions,
                kBurst,
                base_seed,
                first,
                config.rules,
                stream,
                config.per_seat_draw_queues
            );
            check(cudaGetLastError(), "self_play_hot_kernel");
            launch_kan_and_reset_concurrent();
            fast::launch_fast_cold_step(fast_batch, tables, config, base_seed, decisions, stream);
            check(cudaGetLastError(), "self_play_cold_kernel");
            first = false;
        }
        while (true) {
            check(
                cudaMemcpyAsync(
                    h_unfinished,
                    fast_batch.unfinished,
                    sizeof(u32),
                    cudaMemcpyDeviceToHost,
                    stream
                ),
                "copy unfinished"
            );
            check(cudaStreamSynchronize(stream), "sync unfinished");
            const u32 rem_warps = *h_unfinished;
            if (rem_warps == 0U) {
                break;
            }
            if (rem_warps <= drain_threshold) {
                fast::launch_fast_drain_stragglers(
                    fast_batch,
                    tables,
                    config,
                    base_seed,
                    decisions,
                    stream
                );
                check(cudaGetLastError(), "drain_stragglers_kernel");
                break;
            }
            check(cudaMemsetAsync(fast_counters, 0, 6U * sizeof(u32), stream), "zero counters");
            fast::launch_fast_hot_burst_with_rules(
                fast_batch,
                tables,
                decisions,
                kBurst,
                base_seed,
                false,
                config.rules,
                stream,
                config.per_seat_draw_queues
            );
            check(cudaGetLastError(), "self_play_hot_kernel");
            launch_kan_and_reset_concurrent();
            fast::launch_fast_cold_step(fast_batch, tables, config, base_seed, decisions, stream);
            check(cudaGetLastError(), "self_play_cold_kernel");
        }
        fast_dirty = true;
    }

    void run_fast_self_play_per_decision(int decisions, bool do_observe, bool do_packet) {
        ensure_fast();
        if (do_observe) {
            ensure_observations();
        }
        if (do_packet) {
            ensure_packet();
        }
        if (!fast_valid) {
            fast::launch_pack_states(states, deals, base_seed, fast_batch, stream);
            check(cudaGetLastError(), "pack_states");
            fast_valid = true;
        }
        if (decisions <= 0) {
            return;
        }
        // d = 0: initialize RNG & step 1 decision directly on stream
        check(cudaMemsetAsync(fast_counters, 0, 6U * sizeof(u32), stream), "zero counters");
        fast::launch_fast_hot_burst_with_rules(
            fast_batch,
            tables,
            1,
            1,
            base_seed,
            true,
            config.rules,
            stream,
            config.per_seat_draw_queues
        );
        check(cudaGetLastError(), "self_play_hot_kernel");
        launch_kan_and_reset_concurrent();
        fast::launch_fast_cold_step(fast_batch, tables, config, base_seed, 1, stream);
        check(cudaGetLastError(), "self_play_cold_kernel");
        launch_observe_and_packet(do_observe, do_packet);

        if (decisions > 1) {
            const int gkey = (do_observe ? 1 : 0) | (do_packet ? 2 : 0);
            if (per_dec_graphs[gkey] == nullptr) {
                cudaGraph_t graph = nullptr;
                check(
                    cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                    "begin graph capture"
                );
                check(cudaMemsetAsync(fast_counters, 0, 6U * sizeof(u32), stream), "zero counters");
                fast::launch_fast_hot_burst_with_rules(
                    fast_batch,
                    tables,
                    -1,
                    1,
                    base_seed,
                    false,
                    config.rules,
                    stream,
                    config.per_seat_draw_queues
                );
                check(cudaGetLastError(), "self_play_hot_kernel");
                launch_kan_and_reset_concurrent();
                fast::launch_fast_cold_step(fast_batch, tables, config, base_seed, -1, stream);
                check(cudaGetLastError(), "self_play_cold_kernel");
                launch_observe_and_packet(do_observe, do_packet);
                check(cudaStreamEndCapture(stream, &graph), "end graph capture");
                check(cudaGraphInstantiate(&per_dec_graphs[gkey], graph, 0), "graph instantiate");
                check(cudaGraphDestroy(graph), "graph destroy");
            }
            for (int d = 1; d < decisions; ++d) {
                check(cudaGraphLaunch(per_dec_graphs[gkey], stream), "graph launch");
            }
        }
        fast_dirty = true;
    }

    Impl(const Tables& host_tables, EngineConfig engine_config, int lane_count, u64 seed, bool warp)
        : config(engine_config), games(lane_count), base_seed(seed), warp_layout(warp) {
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        check(
            cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags aux_stream"
        );
        check(
            cudaStreamCreateWithFlags(&aux2_stream, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags aux2_stream"
        );
        check(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "ev_fork create");
        check(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming), "ev_join create");
        check(cudaEventCreateWithFlags(&ev_join2, cudaEventDisableTiming), "ev_join2 create");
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
        check(
            cudaMemcpyAsync(
                device_hand,
                host_tables.hand_bits,
                hand_bytes,
                cudaMemcpyHostToDevice,
                stream
            ),
            "copy hand"
        );
        check(
            cudaMemcpyAsync(
                device_yaku,
                host_tables.yaku,
                yaku_bytes,
                cudaMemcpyHostToDevice,
                stream
            ),
            "copy yaku"
        );
        check(
            cudaMemcpyAsync(
                device_shanten,
                host_tables.shanten,
                shanten_bytes,
                cudaMemcpyHostToDevice,
                stream
            ),
            "copy shanten"
        );
        check(
            cudaMemcpyAsync(
                device_flags,
                host_tables.suit_flags,
                kSuitFlagsBytes * sizeof(u8),
                cudaMemcpyHostToDevice,
                stream
            ),
            "copy flags"
        );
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

        check(
            cudaMalloc(&device_actions, static_cast<std::size_t>(games) * sizeof(i32)),
            "cudaMalloc actions"
        );
        if (!fast_eligible()) {
            ensure_states();
        }
    }

    void ensure_packet() {
        if (token_bits != nullptr) {
            return;
        }
        check(
            cudaMalloc(
                &token_bits,
                static_cast<std::size_t>(games) * cuda_detail::kTokenFloats * sizeof(std::uint16_t)
            ),
            "cudaMalloc token bits"
        );
        check(
            cudaMalloc(
                &descriptors,
                static_cast<std::size_t>(games) * cuda_detail::kActionDescriptorInts *
                    sizeof(std::int32_t)
            ),
            "cudaMalloc descriptors"
        );
    }

    void ensure_shanten_v71() {
        if (device_shanten_v71 != nullptr) {
            return;
        }
        check(
            cudaMalloc(
                &device_shanten_v71,
                static_cast<std::size_t>(games) * sizeof(ShantenOutV71)
            ),
            "cudaMalloc device_shanten_v71"
        );
    }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    ~Impl() {
        if (stream != nullptr) {
            cudaStreamSynchronize(stream);
        }
        if (aux_stream != nullptr) {
            cudaStreamSynchronize(aux_stream);
        }
        if (aux2_stream != nullptr) {
            cudaStreamSynchronize(aux2_stream);
        }
        for (int i = 0; i < 4; ++i) {
            if (per_dec_graphs[i] != nullptr) {
                cudaGraphExecDestroy(per_dec_graphs[i]);
            }
        }
        if (ev_fork != nullptr) {
            cudaEventDestroy(ev_fork);
        }
        if (ev_join != nullptr) {
            cudaEventDestroy(ev_join);
        }
        if (ev_join2 != nullptr) {
            cudaEventDestroy(ev_join2);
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
            cudaFree(fast_batch.kan_queue);
            cudaFree(fast_batch.reset_queue);
            cudaFree(fast_batch.yaku_queue);
            cudaFree(fast_counters);
            cudaFreeHost(h_unfinished);
        }
        if (device_lane_seeds != nullptr) {
            cudaFree(device_lane_seeds);
        }
        if (token_bits != nullptr) {
            cudaFree(token_bits);
        }
        if (device_legal_masks != nullptr) {
            cudaFree(device_legal_masks);
        }
        if (device_current_players != nullptr) {
            cudaFree(device_current_players);
        }
        if (device_terminated != nullptr) {
            cudaFree(device_terminated);
        }
        if (descriptors != nullptr) {
            cudaFree(descriptors);
        }
        if (device_shanten_v71 != nullptr) {
            cudaFree(device_shanten_v71);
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
        if (aux2_stream != nullptr) {
            cudaStreamDestroy(aux2_stream);
        }
        if (aux_stream != nullptr) {
            cudaStreamDestroy(aux_stream);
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

CudaBatch::CudaBatch(
    const Tables& tables,
    EngineConfig config,
    int games,
    u64 base_seed,
    bool warp_layout
)
    : impl_(std::make_unique<Impl>(tables, config, games, base_seed, warp_layout)) {}

CudaBatch::~CudaBatch() = default;
CudaBatch::CudaBatch(CudaBatch&&) noexcept = default;
CudaBatch& CudaBatch::operator=(CudaBatch&&) noexcept = default;

int CudaBatch::games() const {
    return impl_->games;
}

void CudaBatch::reset() {
    Impl& impl = *impl_;
    impl.has_nonzero_order_points = false;
    if (impl.fast_eligible()) {
        impl.ensure_fast();
        impl.fast_batch.lane_seeds = nullptr;
        check(cudaMemsetAsync(impl.fast_counters, 0, sizeof(u32), impl.stream), "zero cold_count");
        fast::launch_fast_init_reset_with_rules(
            impl.fast_batch,
            impl.tables,
            impl.base_seed,
            impl.config,
            impl.stream
        );
        check(cudaGetLastError(), "fast_init_reset_kernel");
        fast::launch_fast_reset_fallback(
            impl.fast_batch,
            impl.base_seed,
            impl.tables,
            impl.config,
            impl.stream
        );
        check(cudaGetLastError(), "fast_reset_fallback_kernel");
        impl.fast_valid = true;
        impl.fast_dirty = true;
    } else {
        impl.ensure_states();
        reset_kernel<<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
            impl.states,
            impl.deals,
            impl.base_seed,
            impl.games,
            impl.tables,
            impl.config
        );
        check(cudaGetLastError(), "reset_kernel");
        impl.fast_valid = false;
        impl.fast_dirty = false;
    }
    check(cudaStreamSynchronize(impl.stream), "reset sync");
}

void CudaBatch::self_play(int decisions) {
    Impl& impl = *impl_;
    if (impl.fast_eligible()) {
        impl.run_fast_self_play(decisions);
    } else if (impl.warp_layout) {
        impl.ensure_states_synced();
        impl.ensure_observations();
        self_play_warp_kernel<<<impl.warp_blocks(), kWarpThreads, 0, impl.stream>>>(
            impl.states,
            impl.deals,
            impl.base_seed,
            impl.games,
            decisions,
            0,
            impl.observations,
            impl.tables,
            impl.config
        );
        check(cudaGetLastError(), "self_play_warp_kernel");
        impl.fast_valid = false;
    } else {
        impl.ensure_states_synced();
        self_play_kernel<false><<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
            impl.states,
            impl.deals,
            impl.base_seed,
            impl.games,
            decisions,
            nullptr,
            impl.tables,
            impl.config
        );
        check(cudaGetLastError(), "self_play_kernel");
        impl.fast_valid = false;
    }
    check(cudaStreamSynchronize(impl.stream), "self-play sync");
}

void CudaBatch::step(const i32* actions) {
    Impl& impl = *impl_;
    if (impl.fast_eligible()) {
        impl.ensure_fast();
        if (!impl.fast_valid) {
            fast::launch_pack_states(
                impl.states,
                impl.deals,
                impl.base_seed,
                impl.fast_batch,
                impl.stream
            );
            check(cudaGetLastError(), "pack_states");
            impl.fast_valid = true;
        }
        check(
            cudaMemcpyAsync(
                impl.device_actions,
                actions,
                static_cast<std::size_t>(impl.games) * sizeof(i32),
                cudaMemcpyHostToDevice,
                impl.stream
            ),
            "copy actions"
        );
        check(
            cudaMemsetAsync(impl.fast_counters, 0, 6U * sizeof(u32), impl.stream),
            "zero counters"
        );
        fast::launch_fast_hot_external_step_with_rules(
            impl.fast_batch,
            impl.tables,
            impl.device_actions,
            impl.config.rules,
            impl.stream,
            impl.config.per_seat_draw_queues
        );
        check(cudaGetLastError(), "fast_hot_external_step_kernel");
        impl.launch_kan_and_reset_concurrent();
        fast::launch_fast_cold_external_step(
            impl.fast_batch,
            impl.tables,
            impl.config,
            impl.base_seed,
            impl.device_actions,
            impl.stream
        );
        check(cudaGetLastError(), "fast_cold_external_step_kernel");
        impl.fast_valid = true;
        impl.fast_dirty = true;
        check(cudaStreamSynchronize(impl.stream), "step sync");
        return;
    }
    impl.ensure_states_synced();
    impl.fast_valid = false;
    check(
        cudaMemcpyAsync(
            impl.device_actions,
            actions,
            static_cast<std::size_t>(impl.games) * sizeof(i32),
            cudaMemcpyHostToDevice,
            impl.stream
        ),
        "copy actions"
    );
    step_kernel<<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
        impl.states,
        impl.device_actions,
        impl.deals,
        impl.base_seed,
        impl.games,
        impl.tables,
        impl.config
    );
    check(cudaGetLastError(), "step_kernel");
    check(cudaStreamSynchronize(impl.stream), "step sync");
}

void CudaBatch::reset_with_ids(const u8* physical_ids, const int* dealers) {
    Impl& impl = *impl_;
    impl.ensure_states();
    impl.has_nonzero_order_points = false;
    impl.fast_valid = false;
    impl.fast_dirty = false;
    check(
        cudaMemcpyAsync(
            impl.device_ids,
            physical_ids,
            static_cast<std::size_t>(impl.games) * kPhysicalTiles,
            cudaMemcpyHostToDevice,
            impl.stream
        ),
        "copy reset ids"
    );
    int* device_dealers = nullptr;
    check(
        cudaMallocAsync(
            &device_dealers,
            static_cast<std::size_t>(impl.games) * sizeof(int),
            impl.stream
        ),
        "cudaMallocAsync dealers"
    );
    check(
        cudaMemcpyAsync(
            device_dealers,
            dealers,
            static_cast<std::size_t>(impl.games) * sizeof(int),
            cudaMemcpyHostToDevice,
            impl.stream
        ),
        "copy dealers"
    );
    reset_ids_kernel<<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
        impl.states,
        impl.device_ids,
        device_dealers,
        impl.games,
        impl.tables,
        impl.config
    );
    check(cudaGetLastError(), "reset_ids_kernel");
    check(cudaStreamSynchronize(impl.stream), "reset ids sync");
    check(cudaFreeAsync(device_dealers, impl.stream), "free dealers");
}

void CudaBatch::step_with_ids(const i32* actions, const u8* next_physical_ids) {
    Impl& impl = *impl_;
    impl.ensure_states_synced();
    impl.fast_valid = false;
    check(
        cudaMemcpyAsync(
            impl.device_actions,
            actions,
            static_cast<std::size_t>(impl.games) * sizeof(i32),
            cudaMemcpyHostToDevice,
            impl.stream
        ),
        "copy actions"
    );
    check(
        cudaMemcpyAsync(
            impl.device_ids,
            next_physical_ids,
            static_cast<std::size_t>(impl.games) * kPhysicalTiles,
            cudaMemcpyHostToDevice,
            impl.stream
        ),
        "copy next ids"
    );
    step_ids_kernel<<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
        impl.states,
        impl.device_actions,
        impl.device_ids,
        impl.games,
        impl.tables,
        impl.config
    );
    check(cudaGetLastError(), "step_ids_kernel");
    check(cudaStreamSynchronize(impl.stream), "step ids sync");
}

void CudaBatch::observe(Observation* out) {
    Impl& impl = *impl_;
    impl.ensure_observations();
    if (impl.fast_valid) {
        cuda_detail::launch_observe_fast(
            impl.fast_batch,
            impl.observations,
            impl.tables,
            impl.stream
        );
        check(cudaGetLastError(), "observe_fast_kernel");
    } else {
        impl.ensure_states_synced();
        cuda_detail::launch_observe_state(
            impl.states,
            impl.observations,
            impl.games,
            impl.tables,
            impl.stream
        );
        check(cudaGetLastError(), "observe_state_kernel");
    }
    check(
        cudaMemcpyAsync(
            out,
            impl.observations,
            static_cast<std::size_t>(impl.games) * sizeof(Observation),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy observations"
    );
    check(cudaStreamSynchronize(impl.stream), "observe sync");
}

void CudaBatch::download_legal_masks(u8* out) {
    Impl& impl = *impl_;
    if (impl.fast_valid) {
        impl.ensure_fast_meta();
        extract_fast_legal_masks_kernel<<<impl.mask_blocks(), 32, 0, impl.stream>>>(
            impl.fast_batch,
            impl.device_legal_masks
        );
        check(cudaGetLastError(), "extract_legal_masks_kernel");
        check(
            cudaMemcpyAsync(
                out,
                impl.device_legal_masks,
                static_cast<std::size_t>(impl.games) * static_cast<std::size_t>(kMaxActions),
                cudaMemcpyDeviceToHost,
                impl.stream
            ),
            "copy legal masks"
        );
        check(cudaStreamSynchronize(impl.stream), "mask sync");
        return;
    }
    impl.ensure_states_synced();
    check(
        cudaMemcpy2DAsync(
            out,
            kMaxActions,
            reinterpret_cast<const char*>(impl.states) + offsetof(State, legal_action_mask),
            sizeof(State),
            kMaxActions,
            static_cast<std::size_t>(impl.games),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy legal masks"
    );
    check(cudaStreamSynchronize(impl.stream), "mask sync");
}

void CudaBatch::download_current_players(i8* out) {
    Impl& impl = *impl_;
    if (impl.fast_valid) {
        impl.ensure_fast_meta();
        extract_fast_current_players_kernel<<<impl.extract_blocks(), 256, 0, impl.stream>>>(
            impl.fast_batch,
            impl.device_current_players
        );
        check(cudaGetLastError(), "extract_current_players_kernel");
        check(
            cudaMemcpyAsync(
                out,
                impl.device_current_players,
                static_cast<std::size_t>(impl.games) * sizeof(i8),
                cudaMemcpyDeviceToHost,
                impl.stream
            ),
            "copy current players"
        );
        check(cudaStreamSynchronize(impl.stream), "player sync");
        return;
    }
    impl.ensure_states_synced();
    check(
        cudaMemcpy2DAsync(
            out,
            sizeof(i8),
            reinterpret_cast<const char*>(impl.states) + offsetof(State, current_player),
            sizeof(State),
            sizeof(i8),
            static_cast<std::size_t>(impl.games),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy current players"
    );
    check(cudaStreamSynchronize(impl.stream), "player sync");
}

void CudaBatch::download_terminated(u8* out) {
    Impl& impl = *impl_;
    if (impl.fast_valid) {
        impl.ensure_fast_meta();
        extract_fast_terminated_kernel<<<impl.extract_blocks(), 256, 0, impl.stream>>>(
            impl.fast_batch,
            impl.device_terminated
        );
        check(cudaGetLastError(), "extract_terminated_kernel");
        check(
            cudaMemcpyAsync(
                out,
                impl.device_terminated,
                static_cast<std::size_t>(impl.games) * sizeof(u8),
                cudaMemcpyDeviceToHost,
                impl.stream
            ),
            "copy terminated"
        );
        check(cudaStreamSynchronize(impl.stream), "terminated sync");
        return;
    }
    impl.ensure_states_synced();
    check(
        cudaMemcpy2DAsync(
            out,
            sizeof(u8),
            reinterpret_cast<const char*>(impl.states) + offsetof(State, terminated),
            sizeof(State),
            sizeof(u8),
            static_cast<std::size_t>(impl.games),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy terminated"
    );
    check(cudaStreamSynchronize(impl.stream), "terminated sync");
}

void CudaBatch::download_states(State* out) {
    Impl& impl = *impl_;
    impl.ensure_states_synced();
    check(
        cudaMemcpyAsync(
            out,
            impl.states,
            static_cast<std::size_t>(impl.games) * sizeof(State),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy states"
    );
    check(cudaStreamSynchronize(impl.stream), "state sync");
}

void CudaBatch::download_states_on_stream(State* out, void* cuda_stream) {
    Impl& impl = *impl_;
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    impl.ensure_states(s);
    if (impl.fast_valid && impl.fast_dirty) {
        fast::launch_unpack_states(
            impl.fast_batch,
            impl.states,
            impl.deals,
            impl.tables,
            impl.config,
            s
        );
        check(cudaGetLastError(), "unpack_states_on_stream");
        impl.fast_dirty = false;
    }
    check(
        cudaMemcpyAsync(
            out,
            impl.states,
            static_cast<std::size_t>(impl.games) * sizeof(State),
            cudaMemcpyDeviceToHost,
            s
        ),
        "copy states on stream"
    );
    check(cudaStreamSynchronize(s), "state sync on stream");
}

void CudaBatch::lookahead() {
    Impl& impl = *impl_;
    impl.ensure_states_synced();
    impl.fast_valid = false;
    lookahead_kernel<<<impl.lookahead_blocks(), kLookaheadThreads, 0, impl.stream>>>(
        impl.states,
        impl.games,
        impl.tables,
        impl.config
    );
    check(cudaGetLastError(), "lookahead_kernel");
    check(cudaStreamSynchronize(impl.stream), "lookahead sync");
}

double CudaBatch::time_lookahead(int repeats, u64* decision_count) {
    Impl& impl = *impl_;
    reset();
    impl.ensure_states_synced();
    impl.fast_valid = false;
    lookahead_kernel<<<impl.lookahead_blocks(), kLookaheadThreads, 0, impl.stream>>>(
        impl.states,
        impl.games,
        impl.tables,
        impl.config
    );
    check(cudaGetLastError(), "lookahead warmup");
    check(cudaStreamSynchronize(impl.stream), "lookahead warmup sync");
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "event create");
    check(cudaEventCreate(&stop), "event create");
    check(cudaEventRecord(start, impl.stream), "event record");
    for (int index = 0; index < repeats; ++index) {
        lookahead_kernel<<<impl.lookahead_blocks(), kLookaheadThreads, 0, impl.stream>>>(
            impl.states,
            impl.games,
            impl.tables,
            impl.config
        );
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

double CudaBatch::time_self_play(
    int decisions,
    int warmup,
    int observe_each,
    int packet_each,
    u64* decision_count
) {
    Impl& impl = *impl_;
    reset();
    if (packet_each != 0) {
        impl.ensure_packet();
    }
    if (observe_each != 0 || impl.warp_layout) {
        impl.ensure_observations();
    }
    const bool use_fast = impl.fast_eligible();
    if (!use_fast) {
        impl.ensure_states_synced();
        impl.fast_valid = false;
    }
    const auto launch = [&](int count, int observe, int packet) {
        if (use_fast) {
            if (observe != 0 || packet != 0) {
                impl.run_fast_self_play_per_decision(count, observe != 0, packet != 0);
            } else {
                impl.run_fast_self_play(count);
            }
        } else if (packet != 0) {
            cuda_detail::launch_self_play_packet(
                impl.states,
                impl.deals,
                impl.base_seed,
                impl.games,
                count,
                observe,
                impl.observations,
                impl.token_bits,
                impl.descriptors,
                impl.tables,
                impl.config,
                impl.blocks(),
                kThreadsPerBlock,
                impl.stream
            );
            check(cudaGetLastError(), "self_play_packet_kernel");
        } else if (impl.warp_layout) {
            self_play_warp_kernel<<<impl.warp_blocks(), kWarpThreads, 0, impl.stream>>>(
                impl.states,
                impl.deals,
                impl.base_seed,
                impl.games,
                count,
                observe,
                impl.observations,
                impl.tables,
                impl.config
            );
            check(cudaGetLastError(), "self_play_warp_kernel");
        } else if (observe != 0) {
            self_play_kernel<true><<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
                impl.states,
                impl.deals,
                impl.base_seed,
                impl.games,
                count,
                impl.observations,
                impl.tables,
                impl.config
            );
            check(cudaGetLastError(), "self_play_observe_kernel");
        } else {
            self_play_kernel<false><<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
                impl.states,
                impl.deals,
                impl.base_seed,
                impl.games,
                count,
                nullptr,
                impl.tables,
                impl.config
            );
            check(cudaGetLastError(), "self_play_kernel");
        }
    };

    if (warmup > 0) {
        launch(warmup, 0, 0);
        if (use_fast && observe_each != 0) {
            cuda_detail::launch_observe_fast(
                impl.fast_batch,
                impl.observations,
                impl.tables,
                impl.stream
            );
            check(cudaGetLastError(), "observe_fast_warmup");
        }
        if (use_fast && packet_each != 0) {
            cuda_detail::launch_packet_fast(
                impl.fast_batch,
                impl.token_bits,
                impl.descriptors,
                impl.stream
            );
            check(cudaGetLastError(), "packet_fast_warmup");
        }
        check(cudaStreamSynchronize(impl.stream), "warmup sync");
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "event create");
    check(cudaEventCreate(&stop), "event create");
    check(cudaEventRecord(start, impl.stream), "event record");
    launch(decisions, observe_each, packet_each);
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
    Impl& impl = *impl_;
    impl.ensure_packet();
    if (impl.fast_valid) {
        cuda_detail::launch_packet_fast(
            impl.fast_batch,
            impl.token_bits,
            impl.descriptors,
            impl.stream
        );
        check(cudaGetLastError(), "packet_fast_kernel");
    } else {
        impl.ensure_states_synced();
        cuda_detail::launch_packet_state(
            impl.states,
            impl.token_bits,
            impl.descriptors,
            impl.games,
            impl.stream
        );
        check(cudaGetLastError(), "packet_state_kernel");
    }
    check(cudaStreamSynchronize(impl.stream), "packet sync");
}

void CudaBatch::encode_packet_v8(const MahcuV8Sideband& sideband) {
    Impl& impl = *impl_;
    impl.ensure_packet();
    if (impl.fast_valid) {
        cuda_detail::launch_packet_fast_v8(
            impl.fast_batch,
            impl.token_bits,
            impl.descriptors,
            sideband,
            impl.stream
        );
        check(cudaGetLastError(), "packet_fast_v8_kernel");
    } else {
        impl.ensure_states_synced();
        cuda_detail::launch_packet_state_v8(
            impl.states,
            impl.token_bits,
            impl.descriptors,
            sideband,
            impl.games,
            impl.stream
        );
        check(cudaGetLastError(), "packet_state_v8_kernel");
    }
    check(cudaStreamSynchronize(impl.stream), "packet v8 sync");
}

void CudaBatch::download_packet(std::uint16_t* tokens, std::int32_t* descriptors) const {
    const Impl& impl = *impl_;
    check(
        cudaMemcpyAsync(
            tokens,
            impl.token_bits,
            static_cast<std::size_t>(impl.games) * cuda_detail::kTokenFloats *
                sizeof(std::uint16_t),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy tokens"
    );
    check(
        cudaMemcpyAsync(
            descriptors,
            impl.descriptors,
            static_cast<std::size_t>(impl.games) * cuda_detail::kActionDescriptorInts *
                sizeof(std::int32_t),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy descriptors"
    );
    check(cudaStreamSynchronize(impl.stream), "packet download sync");
}

DeviceViews CudaBatch::device_views() {
    Impl& impl = *impl_;
    if (impl.fast_eligible()) {
        impl.ensure_fast();
    }
    DeviceViews v{};
    v.games = impl.games;
    v.ext_actions = impl.device_actions;
    v.token_bits = impl.token_bits;
    v.descriptors = impl.descriptors;
    v.lane_seeds = impl.device_lane_seeds;
    v.unfinished = impl.fast_allocated ? impl.fast_batch.unfinished : nullptr;
    v.stream = static_cast<void*>(impl.stream);
    return v;
}

void CudaBatch::reset_with_seeds_async(const u64* d_lane_seeds, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.config_fast_eligible()) {
        throw std::runtime_error("reset_with_seeds_async requires fast-eligible EngineConfig");
    }
    impl.has_nonzero_order_points = false;
    impl.ensure_fast();
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    impl.fast_batch.lane_seeds = d_lane_seeds;
    check(cudaMemsetAsync(impl.fast_counters, 0, sizeof(u32), s), "zero cold_count");
    fast::launch_fast_init_reset_with_rules(
        impl.fast_batch,
        impl.tables,
        impl.base_seed,
        impl.config,
        s
    );
    check(cudaGetLastError(), "fast_init_reset_kernel");
    fast::launch_fast_reset_fallback(impl.fast_batch, impl.base_seed, impl.tables, impl.config, s);
    check(cudaGetLastError(), "fast_reset_fallback_kernel");
    impl.fast_valid = true;
    impl.fast_dirty = true;
}

void CudaBatch::reset_with_host_seeds(const u64* h_lane_seeds) {
    Impl& impl = *impl_;
    impl.ensure_lane_seeds();
    check(
        cudaMemcpyAsync(
            impl.device_lane_seeds,
            h_lane_seeds,
            static_cast<std::size_t>(impl.games) * sizeof(u64),
            cudaMemcpyHostToDevice,
            impl.stream
        ),
        "copy lane seeds"
    );
    reset_with_seeds_async(impl.device_lane_seeds, impl.stream);
    check(cudaStreamSynchronize(impl.stream), "reset_with_host_seeds sync");
}

void CudaBatch::reset_with_epoch_async(u64 epoch_seed, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.config_fast_eligible()) {
        throw std::runtime_error("reset_with_epoch_async requires fast-eligible CudaBatch");
    }
    impl.has_nonzero_order_points = false;
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    impl.ensure_fast(s);
    impl.ensure_lane_seeds();
    impl.fast_batch.lane_seeds = impl.device_lane_seeds;
    check(cudaMemsetAsync(impl.fast_counters, 0, sizeof(u32), s), "zero epoch cold_count");
    fast::launch_fast_epoch_reset_with_rules(
        impl.fast_batch,
        impl.tables,
        epoch_seed,
        impl.base_seed,
        false,
        impl.device_lane_seeds,
        false,
        impl.config,
        s
    );
    check(cudaGetLastError(), "fast_epoch_reset_kernel(all)");
    fast::launch_fast_reset_fallback(impl.fast_batch, epoch_seed, impl.tables, impl.config, s);
    check(cudaGetLastError(), "fast_reset_fallback_kernel(epoch)");
    impl.fast_valid = true;
    impl.fast_dirty = true;
}

void CudaBatch::reset_done_lanes_async(u64 epoch_seed, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "reset_done_lanes_async requires initialized fast-eligible CudaBatch"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    const bool init_active = (impl.fast_batch.lane_seeds == nullptr);
    impl.ensure_lane_seeds();
    impl.fast_batch.lane_seeds = impl.device_lane_seeds;
    check(cudaMemsetAsync(impl.fast_counters, 0, sizeof(u32), s), "zero done-reset cold_count");
    fast::launch_fast_epoch_reset_with_rules(
        impl.fast_batch,
        impl.tables,
        epoch_seed,
        impl.base_seed,
        init_active,
        impl.device_lane_seeds,
        true,
        impl.config,
        s
    );
    check(cudaGetLastError(), "fast_epoch_reset_kernel(done)");
    fast::launch_fast_reset_fallback(impl.fast_batch, epoch_seed, impl.tables, impl.config, s);
    check(cudaGetLastError(), "fast_reset_fallback_kernel(done)");
    impl.fast_dirty = true;
}

void CudaBatch::step_cohort_async(const i32* d_actions, void* cuda_stream, bool fused_riichi) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error("step_cohort_async requires initialized fast-eligible CudaBatch");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    const i32* act_ptr = (d_actions != nullptr) ? d_actions : impl.device_actions;
    check(cudaMemsetAsync(impl.fast_counters, 0, 6U * sizeof(u32), s), "zero cohort counters");
    fast::launch_fast_hot_cohort_step_with_rules(
        impl.fast_batch,
        impl.tables,
        act_ptr,
        impl.config.rules,
        s,
        impl.config.per_seat_draw_queues
    );
    check(cudaGetLastError(), "fast_hot_cohort_step_kernel");
    impl.launch_kan_and_reset_concurrent(s);
    EngineConfig step_cfg = impl.config;
    step_cfg.fused_riichi = impl.config.fused_riichi || fused_riichi;
    fast::launch_fast_cold_external_step(
        impl.fast_batch,
        impl.tables,
        step_cfg,
        impl.base_seed,
        act_ptr,
        s
    );
    check(cudaGetLastError(), "fast_cold_external_step_kernel");
    impl.fast_dirty = true;
}

void CudaBatch::encode_packet_compact_async(const CompactArchiveViews& archive, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "encode_packet_compact_async requires initialized fast-eligible CudaBatch"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    if (archive.d_turn_active != nullptr) {
        check(cudaMemsetAsync(archive.d_turn_active, 0, sizeof(u32), s), "zero d_turn_active");
    }
    cuda_detail::launch_packet_compact_fast(impl.fast_batch, archive, s);
    check(cudaGetLastError(), "packet_compact_fast_kernel");
}

void CudaBatch::encode_packet_compact_v8_async(
    const CompactArchiveViews& archive,
    const MahcuV8Sideband& sideband,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "encode_packet_compact_v8_async requires initialized fast-eligible CudaBatch"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    if (archive.d_turn_active != nullptr) {
        check(cudaMemsetAsync(archive.d_turn_active, 0, sizeof(u32), s), "zero d_turn_active");
    }
    cuda_detail::launch_packet_compact_fast_v8(impl.fast_batch, archive, sideband, s);
    check(cudaGetLastError(), "packet_compact_fast_v8_kernel");
}

void CudaBatch::encode_packet_v71_async(
    const CompactArchiveViews& archive,
    void* cuda_stream,
    const std::uint8_t* d_public_view_mask
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "encode_packet_v71_async requires initialized fast-eligible CudaBatch"
        );
    }
    impl.ensure_shanten_v71();
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    if (archive.d_turn_active != nullptr) {
        check(cudaMemsetAsync(archive.d_turn_active, 0, sizeof(u32), s), "zero d_turn_active");
    }
    cuda_detail::launch_packet_v71_shanten_fast(
        impl.fast_batch,
        impl.tables,
        impl.device_shanten_v71,
        d_public_view_mask,
        s
    );
    check(cudaGetLastError(), "packet_v71_shanten_fast_kernel");
    cuda_detail::launch_packet_v71_core_compact_fast(
        impl.fast_batch,
        impl.device_shanten_v71,
        archive,
        impl.config.rules,
        d_public_view_mask,
        s
    );
    check(cudaGetLastError(), "packet_v71_core_compact_fast_kernel");
}

void CudaBatch::encode_packet_v71_dense_async(const PacketV71DenseViews& views, void* cuda_stream) {
    Impl& impl = *impl_;
    impl.ensure_shanten_v71();
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    if (impl.fast_valid) {
        cuda_detail::launch_packet_v71_shanten_fast(
            impl.fast_batch,
            impl.tables,
            impl.device_shanten_v71,
            views.public_view_mask,
            s
        );
        check(cudaGetLastError(), "packet_v71_shanten_fast_kernel");
        cuda_detail::launch_packet_v71_core_dense_fast(
            impl.fast_batch,
            impl.device_shanten_v71,
            views,
            impl.config.rules,
            s
        );
        check(cudaGetLastError(), "packet_v71_core_dense_fast_kernel");
    } else {
        impl.ensure_states_synced(s);
        cuda_detail::launch_packet_v71_shanten_state(
            impl.states,
            impl.games,
            impl.tables,
            impl.device_shanten_v71,
            views.public_view_mask,
            s
        );
        check(cudaGetLastError(), "packet_v71_shanten_state_kernel");
        cuda_detail::launch_packet_v71_core_dense_state(
            impl.states,
            impl.games,
            impl.device_shanten_v71,
            views,
            impl.config.rules,
            s
        );
        check(cudaGetLastError(), "packet_v71_core_dense_state_kernel");
    }
}

void CudaBatch::encode_packet_v72_dense_async(
    const PacketV72DenseViews& views,
    void* cuda_stream,
    int active_games_opt
) {
    Impl& impl = *impl_;
    if (!impl.fast_valid && (views.b2_wait_u64 != nullptr || views.b2_danger_u64 != nullptr)) {
        throw std::runtime_error(
            "encode_packet_v72_dense_async b2_wait_u64/b2_danger_u64 requires fast-valid CudaBatch"
        );
    }
    const int n_act =
        (active_games_opt >= 0 && active_games_opt < impl.games) ? active_games_opt : impl.games;
    if (n_act <= 0) {
        return;
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    // 1. Produce v7.1 [39, 64] BF16 tokens + [125, 16] i8 descriptors for lanes [0..n_act-1]
    PacketV71DenseViews v71v{};
    v71v.tokens_bf16 = views.tok_v71_bf16;
    v71v.desc_i8 = views.desc_i8;
    if (n_act == impl.games) {
        encode_packet_v71_dense_async(v71v, s);
    } else {
        impl.ensure_shanten_v71();
        if (impl.fast_valid) {
            fast::DeviceBatch fb = impl.fast_batch;
            fb.games = n_act;
            cuda_detail::launch_packet_v71_shanten_fast(
                fb,
                impl.tables,
                impl.device_shanten_v71,
                v71v.public_view_mask,
                s
            );
            check(cudaGetLastError(), "packet_v71_shanten_fast_kernel");
            cuda_detail::launch_packet_v71_core_dense_fast(
                fb,
                impl.device_shanten_v71,
                v71v,
                impl.config.rules,
                s
            );
            check(cudaGetLastError(), "packet_v71_core_dense_fast_kernel");
        } else {
            impl.ensure_states_synced(s);
            cuda_detail::launch_packet_v71_shanten_state(
                impl.states,
                n_act,
                impl.tables,
                impl.device_shanten_v71,
                v71v.public_view_mask,
                s
            );
            check(cudaGetLastError(), "packet_v71_shanten_state_kernel");
            cuda_detail::launch_packet_v71_core_dense_state(
                impl.states,
                n_act,
                impl.device_shanten_v71,
                v71v,
                impl.config.rules,
                s
            );
            check(cudaGetLastError(), "packet_v71_core_dense_state_kernel");
        }
    }

    // 2. Extend to lossless v7.2 [39, 128] public wire + strictly public PublicEventV72[<=max_events]
    const int eff_max_events = (views.max_events > 1) ? views.max_events : kMaxEventsV72;
    const bool early_compact =
        (views.compact_desc_i8 != nullptr && views.compact_offsets != nullptr &&
         views.compact_lc != nullptr && views.d_tc2_out != nullptr &&
         views.compact_cap_cands > 0U && views.desc_i8 != nullptr);
    if (early_compact) {
        const bool want_evlen = (views.events_u32 != nullptr && views.event_lens != nullptr);
        check(cudaMemsetAsync(views.d_tc2_out, 0, 2U * sizeof(std::uint32_t), s), "early zero tc2");
        const EarlyCompactDescEvArgs eca{
            views.desc_i8,
            views.compact_desc_i8,
            views.compact_offsets,
            views.compact_lc,
            views.d_tc2_out,
            n_act,
            views.compact_cap_cands,
            eff_max_events,
            want_evlen ? static_cast<std::uint8_t>(1U) : static_cast<std::uint8_t>(0U)
        };
        const unsigned int ec_blocks = static_cast<unsigned int>((n_act + 3) / 4);
        if (impl.fast_valid) {
            fast::DeviceBatch fb_ec = impl.fast_batch;
            fb_ec.games = n_act;
            early_compact_desc_evlen_kernel<true><<<ec_blocks, 128U, 0U, s>>>(fb_ec, nullptr, eca);
        } else {
            impl.ensure_states_synced(s);
            early_compact_desc_evlen_kernel<false>
                <<<ec_blocks, 128U, 0U, s>>>(fast::DeviceBatch{}, impl.states, eca);
        }
        check(cudaGetLastError(), "early_compact_desc_evlen_kernel");
        if (views.h_tc2_pinned != nullptr) {
            check(
                cudaMemcpyAsync(
                    views.h_tc2_pinned,
                    views.d_tc2_out,
                    2U * sizeof(std::uint32_t),
                    cudaMemcpyDeviceToHost,
                    s
                ),
                "early d2h tc2"
            );
        }
        if (views.tc2_ready_event != nullptr) {
            check(
                cudaEventRecord(static_cast<cudaEvent_t>(views.tc2_ready_event), s),
                "early rec tc2"
            );
        }
    }

    cuda_detail::PacketV72Config pcfg{};
    pcfg.games = n_act;
    pcfg.rules = impl.config.rules;
    pcfg.tables = impl.tables;
    pcfg.max_events = eff_max_events;
    cuda_detail::PacketV72PublicViews pubv{};
    pubv.tok_v71_bf16 = views.tok_v71_bf16;
    pubv.out_tok72_bf16 = views.tok_v72_pub_bf16;
    pubv.out_events_u32 = views.events_u32;
    pubv.out_event_lens = views.event_lens;

    const bool want_reading =
        (views.reading_opp_f32 != nullptr || views.reading_tile_f32 != nullptr);
    const bool want_v73 =
        (views.tok_ext_bf16 != nullptr || views.cand_feat_bf16 != nullptr ||
         views.enable_s3_equiv || want_reading);
    cuda_detail::PacketV73Config v73cfg{};
    cuda_detail::PacketV73Views v73v{};
    if (want_v73) {
        v73cfg.games = n_act;
        v73cfg.max_events = eff_max_events;
        v73cfg.enable_s3_equiv = views.enable_s3_equiv;
        v73cfg.emit_reading_targets = want_reading;
        v73cfg.rules = impl.config.rules;
        v73cfg.tables = impl.tables;
        v73v.tok_v72_pub_bf16 = views.tok_v72_pub_bf16;
        if (early_compact) {
            v73v.desc_i8 = views.compact_desc_i8;
            v73v.offsets = views.compact_offsets;
            v73v.legal_count = views.compact_lc;
        } else {
            v73v.desc_i8 = views.desc_i8;
        }
        v73v.out_tok_ext_bf16 = views.tok_ext_bf16;
        v73v.out_cand_feat_bf16 = views.cand_feat_bf16;
        v73v.out_reading_opp_f32 = views.reading_opp_f32;
        v73v.out_reading_tile_f32 = views.reading_tile_f32;
    }

    const bool want_priv = (views.tok_v72_priv_bf16 != nullptr || views.b1_cd1_4x37 != nullptr);
    cuda_detail::PacketV72PrivViews privv{};
    privv.tok_v72_bf16 = views.tok_v72_pub_bf16;
    privv.out_priv72_bf16 = views.tok_v72_priv_bf16;
    privv.out_b1_cd1_4x37 = views.b1_cd1_4x37;
    privv.out_b1_row_sums_4 = views.b1_row_sums_4;
    privv.out_b1_col_sums_37 = views.b1_col_sums_37;

    if (impl.fast_valid) {
        fast::DeviceBatch fb = impl.fast_batch;
        fb.games = n_act;
        cuda_detail::launch_packet_v72_public_fast(fb, pcfg, pubv, s);
        check(cudaGetLastError(), "packet_v72_public_fast");
        if (want_v73) {
            cuda_detail::launch_packet_v73_public_fast_ex(
                fb,
                v73cfg,
                v73v,
                impl.device_shanten_v71,
                views.event_lens,
                s
            );
            check(cudaGetLastError(), "packet_v73_public_fast");
        }
        if (want_priv) {
            cuda_detail::launch_packet_v72_priv_fast(fb, impl.tables, pcfg, privv, s);
            check(cudaGetLastError(), "packet_v72_priv_fast");
        }
        if (views.b2_wait_u64 != nullptr || views.b2_danger_u64 != nullptr) {
            cuda_detail::launch_extract_v72_b2_wait_danger(
                fb,
                impl.tables,
                impl.config.rules,
                views.b2_wait_u64,
                views.b2_danger_u64,
                s
            );
            check(cudaGetLastError(), "extract_v72_b2_wait_danger");
        }
    } else {
        impl.ensure_states_synced(s);
        cuda_detail::launch_packet_v72_public_state(impl.states, pcfg, pubv, s);
        check(cudaGetLastError(), "packet_v72_public_state");
        if (want_v73) {
            cuda_detail::launch_packet_v73_public_state_ex(
                impl.states,
                v73cfg,
                v73v,
                impl.device_shanten_v71,
                views.event_lens,
                s
            );
            check(cudaGetLastError(), "packet_v73_public_state");
        }
        if (want_priv) {
            cuda_detail::launch_packet_v72_priv_state(impl.states, impl.tables, pcfg, privv, s);
            check(cudaGetLastError(), "packet_v72_priv_state");
        }
        if (views.b2_wait_u64 != nullptr || views.b2_danger_u64 != nullptr) {
            cuda_detail::launch_extract_v72_b2_wait_danger_state(
                impl.states,
                n_act,
                impl.tables,
                impl.config.rules,
                views.b2_wait_u64,
                views.b2_danger_u64,
                s
            );
            check(cudaGetLastError(), "extract_v72_b2_wait_danger_state");
        }
    }
}

void CudaBatch::extract_v71_priv_and_belief_async(
    const PrivBeliefV71Views& views,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    if (impl.fast_valid) {
        cuda_detail::launch_extract_v71_priv_and_belief_fast(
            impl.fast_batch,
            impl.tables,
            views,
            s
        );
        check(cudaGetLastError(), "extract_v71_priv_and_belief_fast_kernel");
    } else {
        impl.ensure_states_synced(s);
        cuda_detail::launch_extract_v71_priv_and_belief_state(
            impl.states,
            impl.games,
            impl.tables,
            views,
            s
        );
        check(cudaGetLastError(), "extract_v71_priv_and_belief_state_kernel");
    }
}

void CudaBatch::extract_outcomes_async(i32* d_scores4, u8* d_ranks4, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "extract_outcomes_async requires initialized fast-eligible CudaBatch"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    extract_fast_outcomes_kernel<<<impl.extract_blocks(), 256, 0, s>>>(
        impl.fast_batch,
        d_scores4,
        d_ranks4
    );
    check(cudaGetLastError(), "extract_fast_outcomes_kernel");
}

void CudaBatch::extract_v71_oorasu_meta_async(
    const std::uint32_t* d_rows,
    const std::uint16_t* d_slot,
    const std::uint8_t* d_seat,
    int n_rows,
    MahcuOorasuMeta* d_out,
    std::uint32_t* d_any_active,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "extract_v71_oorasu_meta_async requires initialized fast-eligible CudaBatch"
        );
    }
    if (n_rows <= 0 || d_slot == nullptr || d_seat == nullptr || d_out == nullptr) {
        return;
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    if (d_any_active != nullptr) {
        check(cudaMemsetAsync(d_any_active, 0, sizeof(std::uint32_t), s), "zero oorasu any");
    }
    const auto blocks = static_cast<unsigned int>((n_rows + 255) / 256);
    const ExtractOorasuArgs args{
        d_rows,
        d_slot,
        d_seat,
        d_out,
        d_any_active,
        n_rows,
        impl.config.rules.enable_kiriage_mangan
    };
    extract_v71_oorasu_meta_kernel<<<blocks, 256U, 0U, s>>>(impl.fast_batch, args);
    check(cudaGetLastError(), "extract_v71_oorasu_meta_kernel");
}

void CudaBatch::upload_state_broadcast_async(
    const State& host_state,
    int num_lanes,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (!impl.config_fast_eligible()) {
        throw std::runtime_error("upload_state_broadcast_async requires fast-eligible CudaBatch");
    }
    if (num_lanes <= 0 || num_lanes > impl.games) {
        throw std::invalid_argument("upload_state_broadcast_async num_lanes out of range");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    impl.ensure_states(s);
    if (Impl::state_has_nonzero_order_points(host_state)) {
        // fast_round_reset_kernel::commit_abortive_game_end omits order_points to preserve
        // STACK: 0; route uploads carrying non-zero order_points through the exact State path.
        std::vector<State> host_buf(static_cast<std::size_t>(impl.games), host_state);
        if (num_lanes < impl.games) {
            State term_st{};
            term_st.terminated = true;
            std::fill(host_buf.begin() + num_lanes, host_buf.end(), term_st);
        }
        check(
            cudaMemcpyAsync(
                impl.states,
                host_buf.data(),
                host_buf.size() * sizeof(State),
                cudaMemcpyHostToDevice,
                s
            ),
            "upload_state_broadcast h2d order_points states"
        );
        check(
            cudaMemsetAsync(impl.deals, 0, static_cast<std::size_t>(impl.games) * sizeof(u32), s),
            "upload_state_broadcast zero deals"
        );
        check(cudaStreamSynchronize(s), "upload_state_broadcast order_points sync");
        impl.has_nonzero_order_points = true;
        impl.fast_valid = false;
        impl.fast_dirty = false;
        return;
    }
    impl.has_nonzero_order_points = false;
    impl.ensure_fast(s);
    check(
        cudaMemcpyAsync(impl.states, &host_state, sizeof(State), cudaMemcpyHostToDevice, s),
        "upload_state_broadcast h2d state"
    );
    check(cudaMemsetAsync(impl.deals, 0, sizeof(u32), s), "upload_state_broadcast zero deal");
    fast::DeviceBatch one_lane = impl.fast_batch;
    one_lane.games = 1;
    fast::launch_pack_states(impl.states, impl.deals, impl.base_seed, one_lane, s);
    check(cudaGetLastError(), "upload_state_broadcast pack");
    if (num_lanes > 1 || num_lanes < impl.games) {
        cuda_detail::launch_tile_worlds_for_actions(
            impl.fast_batch,
            impl.fast_batch,
            1,
            num_lanes,
            s
        );
        check(cudaGetLastError(), "upload_state_broadcast tile");
    }
    if (impl.config.per_seat_draw_queues) {
        cuda_detail::launch_enable_per_seat_queues(
            impl.fast_batch,
            impl.tables,
            impl.config.rules,
            0,
            num_lanes,
            0,
            s
        );
        check(cudaGetLastError(), "upload_state_broadcast enable_per_seat_queues");
    }
    impl.fast_valid = true;
    impl.fast_dirty = true;
}

void CudaBatch::upload_states_async(const State* host_states, int num_lanes, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.config_fast_eligible()) {
        throw std::runtime_error("upload_states_async requires fast-eligible CudaBatch");
    }
    if (host_states == nullptr || num_lanes <= 0 || num_lanes > impl.games) {
        throw std::invalid_argument("upload_states_async invalid arguments");
    }
    bool any_order_points = false;
    for (int i = 0; i < num_lanes; ++i) {
        if (Impl::state_has_nonzero_order_points(host_states[i])) {
            any_order_points = true;
            break;
        }
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    impl.ensure_states(s);
    const std::size_t n_sz = static_cast<std::size_t>(num_lanes);
    check(
        cudaMemcpyAsync(impl.states, host_states, n_sz * sizeof(State), cudaMemcpyHostToDevice, s),
        "upload_states h2d states"
    );
    check(
        cudaMemsetAsync(impl.deals, 0, static_cast<std::size_t>(impl.games) * sizeof(u32), s),
        "upload_states zero deals"
    );
    if (num_lanes < impl.games) {
        State term_st{};
        term_st.terminated = true;
        std::vector<State> tail(static_cast<std::size_t>(impl.games - num_lanes), term_st);
        check(
            cudaMemcpyAsync(
                impl.states + n_sz,
                tail.data(),
                tail.size() * sizeof(State),
                cudaMemcpyHostToDevice,
                s
            ),
            "upload_states h2d tail"
        );
        check(cudaStreamSynchronize(s), "upload_states tail sync");
    }
    if (any_order_points) {
        // fast_round_reset_kernel::commit_abortive_game_end omits order_points to preserve
        // STACK: 0; route uploads carrying non-zero order_points through the exact State path.
        impl.has_nonzero_order_points = true;
        impl.fast_valid = false;
        impl.fast_dirty = false;
        return;
    }
    impl.has_nonzero_order_points = false;
    impl.ensure_fast(s);
    fast::launch_pack_states(impl.states, impl.deals, impl.base_seed, impl.fast_batch, s);
    check(cudaGetLastError(), "upload_states pack");
    if (impl.config.per_seat_draw_queues) {
        cuda_detail::launch_enable_per_seat_queues(
            impl.fast_batch,
            impl.tables,
            impl.config.rules,
            0,
            num_lanes,
            0,
            s
        );
        check(cudaGetLastError(), "upload_states enable_per_seat_queues");
    }
    impl.fast_valid = true;
    impl.fast_dirty = true;
}

void CudaBatch::tile_worlds_from_async(
    const CudaBatch& src,
    int src_k,
    int m_actions,
    void* cuda_stream
) {
    tile_worlds_slice_from_async(src, 0, src_k, m_actions, cuda_stream);
}

void CudaBatch::tile_worlds_slice_from_async(
    const CudaBatch& src,
    int src_offset,
    int src_k,
    int m_actions,
    void* cuda_stream,
    const std::uint64_t* d_world_seeds
) {
    Impl& dst_impl = *impl_;
    const Impl& src_impl = *src.impl_;
    if (!dst_impl.fast_eligible() || !src_impl.fast_eligible() || !src_impl.fast_valid) {
        throw std::runtime_error(
            "tile_worlds_slice_from_async requires initialized fast-eligible batches"
        );
    }
    if (src_offset < 0 || src_k <= 0 || m_actions <= 0 || src_offset + src_k > src_impl.games ||
        src_k * m_actions > dst_impl.games) {
        throw std::invalid_argument("tile_worlds_slice_from_async dimensions out of range");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : dst_impl.stream;
    dst_impl.ensure_fast(s);
    u64* dst_seeds = nullptr;
    if (d_world_seeds != nullptr) {
        dst_impl.ensure_lane_seeds();
        dst_impl.fast_batch.lane_seeds = dst_impl.device_lane_seeds;
        dst_seeds = dst_impl.device_lane_seeds;
    }
    cuda_detail::launch_tile_worlds_for_actions(
        src_impl.fast_batch,
        dst_impl.fast_batch,
        src_k,
        m_actions,
        s,
        src_offset,
        d_world_seeds,
        dst_seeds,
        false
    );
    check(cudaGetLastError(), "tile_worlds_for_actions_kernel");
    if (dst_impl.config.per_seat_draw_queues) {
        cuda_detail::launch_enable_per_seat_queues(
            dst_impl.fast_batch,
            dst_impl.tables,
            dst_impl.config.rules,
            0,
            src_k * m_actions,
            0,
            s
        );
        check(cudaGetLastError(), "tile_worlds enable_per_seat_queues");
    }
    dst_impl.fast_valid = true;
    dst_impl.fast_dirty = true;
}

void CudaBatch::copy_indexed_pairs_from_async(
    const CudaBatch& src,
    const int* d_src_lanes,
    int count,
    int dst_offset,
    int dst_stride,
    void* cuda_stream,
    u64 pair_seed_base
) {
    Impl& dst_impl = *impl_;
    const Impl& src_impl = *src.impl_;
    if (!dst_impl.fast_eligible() || !src_impl.fast_eligible() || !src_impl.fast_valid) {
        throw std::runtime_error(
            "copy_indexed_pairs_from_async requires initialized fast-eligible batches"
        );
    }
    if (d_src_lanes == nullptr || count <= 0 || dst_offset < 0 || dst_stride <= 0 ||
        dst_offset + count > dst_stride || dst_offset + dst_stride + count > dst_impl.games) {
        throw std::invalid_argument("copy_indexed_pairs_from_async dimensions out of range");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : dst_impl.stream;
    dst_impl.ensure_fast(s);
    u64* dst_seeds = nullptr;
    if (pair_seed_base != 0ULL) {
        dst_impl.ensure_lane_seeds();
        dst_impl.fast_batch.lane_seeds = dst_impl.device_lane_seeds;
        dst_seeds = dst_impl.device_lane_seeds;
    }
    cuda_detail::launch_copy_indexed_pairs(
        src_impl.fast_batch,
        dst_impl.fast_batch,
        d_src_lanes,
        count,
        dst_offset,
        dst_stride,
        s,
        dst_seeds,
        pair_seed_base,
        false
    );
    check(cudaGetLastError(), "copy_indexed_pairs_kernel");
    if (dst_impl.config.per_seat_draw_queues) {
        cuda_detail::launch_enable_per_seat_queues(
            dst_impl.fast_batch,
            dst_impl.tables,
            dst_impl.config.rules,
            dst_offset,
            count,
            dst_stride,
            s
        );
        check(cudaGetLastError(), "copy_indexed_pairs enable_per_seat_queues");
    }
    dst_impl.fast_valid = true;
    dst_impl.fast_dirty = true;
}

void CudaBatch::inject_belief_worlds_async(const BeliefWorldInjectViews& views, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "inject_belief_worlds_async requires initialized fast-eligible CudaBatch"
        );
    }
    if (views.num_worlds <= 0 || views.num_worlds > impl.games) {
        throw std::invalid_argument("inject_belief_worlds_async num_worlds out of range");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    cuda_detail::launch_inject_belief_worlds(
        impl.fast_batch,
        impl.tables,
        views,
        impl.config.rules,
        s
    );
    check(cudaGetLastError(), "inject_belief_worlds_kernel");
    impl.fast_dirty = true;
}

void CudaBatch::compute_analytical_dealin_table_async(
    int hero_seat,
    int num_worlds,
    DealInTable34* d_out,
    void* cuda_stream,
    const OorasuDealInSpec* oorasu_opt
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "compute_analytical_dealin_table_async requires initialized fast-eligible CudaBatch"
        );
    }
    if (num_worlds <= 0 || num_worlds > impl.games || d_out == nullptr) {
        throw std::invalid_argument("compute_analytical_dealin_table_async invalid arguments");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    cuda_detail::launch_compute_analytical_dealin_table(
        impl.fast_batch,
        impl.tables,
        hero_seat,
        num_worlds,
        impl.config.rules,
        d_out,
        s,
        oorasu_opt
    );
    check(cudaGetLastError(), "compute_analytical_dealin_table_kernel");
}

void CudaBatch::extract_lane_rollout_meta_async(
    LaneRolloutMeta* d_out,
    int num_lanes,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "extract_lane_rollout_meta_async requires initialized fast-eligible CudaBatch"
        );
    }
    if (num_lanes <= 0 || num_lanes > impl.games || d_out == nullptr) {
        throw std::invalid_argument("extract_lane_rollout_meta_async invalid arguments");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    cuda_detail::launch_extract_lane_rollout_meta(impl.fast_batch, d_out, num_lanes, s);
    check(cudaGetLastError(), "extract_lane_rollout_meta_kernel");
}

void CudaBatch::extract_draw_cv37_async(
    const DrawCv37BatchOut& out,
    void* cuda_stream,
    int active_games_opt
) {
    if (!out.enabled()) {
        return;
    }
    Impl& impl = *impl_;
    if (active_games_opt == 0) {
        return;
    }
    const int n_act =
        (active_games_opt > 0 && active_games_opt < impl.games) ? active_games_opt : impl.games;
    if (n_act <= 0) {
        return;
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    const unsigned int blocks = (static_cast<unsigned int>(n_act) +
                                 static_cast<unsigned int>(kDrawCv37WarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kDrawCv37WarpsPerBlock);
    const ExtractDrawCv37Args args{
        out.u37_u8,
        out.obs_tile_i8,
        out.is_new_draw_u8,
        out.draw_seat_u8,
        out.is_rinshan_u8,
        out.kyoku_done_b_opt,
        out.term_done_b_opt,
        out.last_draw_key_b_io,
        impl.deals,
        n_act,
        impl.config.rules.use_red_fives ? static_cast<u8>(1U) : static_cast<u8>(0U),
        impl.config.per_seat_draw_queues ? static_cast<u8>(1U) : static_cast<u8>(0U),
        impl.config.rules.enable_kan_dora ? static_cast<u8>(1U) : static_cast<u8>(0U),
    };
    if (impl.fast_valid) {
        fast::DeviceBatch fb = impl.fast_batch;
        fb.games = n_act;
        mahcu_extract_draw_cv37_kernel<true>
            <<<blocks, kDrawCv37BlockThreads, 0U, s>>>(fb, nullptr, args);
    } else {
        if (impl.states == nullptr) {
            throw std::runtime_error("extract_draw_cv37_async requires initialized CudaBatch");
        }
        impl.ensure_states_synced(s);
        mahcu_extract_draw_cv37_kernel<false>
            <<<blocks, kDrawCv37BlockThreads, 0U, s>>>(fast::DeviceBatch{}, impl.states, args);
    }
    check(cudaGetLastError(), "mahcu_extract_draw_cv37_kernel");
}

void CudaBatch::sync_draw_cv37_keys_async(
    std::uint32_t* d_last_draw_key_b,
    const std::uint8_t* d_mask_b_opt,
    void* cuda_stream
) {
    if (d_last_draw_key_b == nullptr) {
        return;
    }
    Impl& impl = *impl_;
    if (impl.games <= 0) {
        return;
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    const unsigned int blocks = impl.extract_blocks();
    const SyncDrawCv37KeysArgs args{
        d_last_draw_key_b,
        d_mask_b_opt,
        impl.deals,
        impl.games,
    };
    if (impl.fast_valid) {
        mahcu_sync_draw_cv37_keys_kernel<true>
            <<<blocks, 256U, 0U, s>>>(impl.fast_batch, nullptr, args);
    } else {
        if (impl.states == nullptr) {
            throw std::runtime_error("sync_draw_cv37_keys_async requires initialized CudaBatch");
        }
        impl.ensure_states_synced(s);
        mahcu_sync_draw_cv37_keys_kernel<false>
            <<<blocks, 256U, 0U, s>>>(fast::DeviceBatch{}, impl.states, args);
    }
    check(cudaGetLastError(), "mahcu_sync_draw_cv37_keys_kernel");
}

void CudaBatch::aivat_reset_async(
    AivatLaneState* d_states,
    const u8* d_hero_seats_opt,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (d_states == nullptr) {
        throw std::invalid_argument("aivat_reset_async requires non-null d_states");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    aivat_detail::launch_aivat_reset(d_states, d_hero_seats_opt, impl.games, s);
    check(cudaGetLastError(), "aivat_reset_kernel");
}

void CudaBatch::aivat_observe_post_step_async(AivatLaneState* d_states, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid || d_states == nullptr) {
        throw std::runtime_error(
            "aivat_observe_post_step_async requires initialized fast-eligible CudaBatch"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    aivat_detail::launch_aivat_observe_post_step(impl.fast_batch, impl.tables, d_states, s);
    check(cudaGetLastError(), "aivat_observe_post_step_kernel");
}

void CudaBatch::aivat_observe_post_step_4seat_async(
    const AivatPostStep4SeatDesc& desc,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid || desc.states_4b == nullptr) {
        throw std::runtime_error(
            "aivat_observe_post_step_4seat_async requires initialized fast-eligible CudaBatch"
        );
    }
    const int eff_stride = (desc.stride > 0) ? desc.stride : impl.games;
    if (eff_stride < impl.games) {
        throw std::invalid_argument(
            "aivat_observe_post_step_4seat_async stride must be >= batch.games()"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    aivat_detail::launch_aivat_observe_post_step_4seat(
        impl.fast_batch,
        impl.tables,
        desc.states_4b,
        eff_stride,
        s
    );
    check(cudaGetLastError(), "aivat_observe_post_step_4seat_kernel");
}

void CudaBatch::aivat_pre_action_ura_async(
    const i32* d_actions,
    AivatLaneState* d_states,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid || d_actions == nullptr || d_states == nullptr) {
        throw std::runtime_error(
            "aivat_pre_action_ura_async requires initialized fast-eligible CudaBatch"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    aivat_detail::launch_aivat_pre_action_ura(impl.fast_batch, d_actions, d_states, s);
    check(cudaGetLastError(), "aivat_pre_action_ura_kernel");
}

void CudaBatch::get_fast_device_handles(void* out_fast_batch, Tables* out_tables) const {
    const Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "get_fast_device_handles requires initialized fast-eligible CudaBatch"
        );
    }
    if (out_fast_batch != nullptr) {
        *static_cast<fast::DeviceBatch*>(out_fast_batch) = impl.fast_batch;
    }
    if (out_tables != nullptr) {
        *out_tables = impl.tables;
    }
}

void CudaBatch::mark_fast_dirty() noexcept {
    if (impl_ != nullptr) {
        impl_->fast_dirty = true;
    }
}

void CudaBatch::download_outcomes(i32* h_scores4, u8* h_ranks4) {
    Impl& impl = *impl_;

    struct OutcomesGuard {
        i32* d_scores = nullptr;
        u8* d_ranks = nullptr;

        OutcomesGuard() = default;
        OutcomesGuard(const OutcomesGuard&) = delete;
        OutcomesGuard& operator=(const OutcomesGuard&) = delete;

        ~OutcomesGuard() {
            if (d_scores != nullptr) {
                (void)cudaFree(d_scores);
            }
            if (d_ranks != nullptr) {
                (void)cudaFree(d_ranks);
            }
        }
    } guard{};

    const std::size_t score_bytes =
        static_cast<std::size_t>(impl.games) * static_cast<std::size_t>(kPlayers) * sizeof(i32);
    const std::size_t rank_bytes =
        static_cast<std::size_t>(impl.games) * static_cast<std::size_t>(kPlayers) * sizeof(u8);
    if (h_scores4 != nullptr) {
        check(cudaMalloc(&guard.d_scores, score_bytes), "cudaMalloc outcome scores");
    }
    if (h_ranks4 != nullptr) {
        check(cudaMalloc(&guard.d_ranks, rank_bytes), "cudaMalloc outcome ranks");
    }
    extract_outcomes_async(guard.d_scores, guard.d_ranks, impl.stream);
    if (h_scores4 != nullptr) {
        check(
            cudaMemcpyAsync(
                h_scores4,
                guard.d_scores,
                score_bytes,
                cudaMemcpyDeviceToHost,
                impl.stream
            ),
            "copy outcome scores"
        );
    }
    if (h_ranks4 != nullptr) {
        check(
            cudaMemcpyAsync(
                h_ranks4,
                guard.d_ranks,
                rank_bytes,
                cudaMemcpyDeviceToHost,
                impl.stream
            ),
            "copy outcome ranks"
        );
    }
    check(cudaStreamSynchronize(impl.stream), "outcomes sync");
}

void CudaBatch::synchronize() {
    check(cudaStreamSynchronize(impl_->stream), "CudaBatch::synchronize");
}

}  // namespace mahcu
