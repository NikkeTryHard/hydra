// Phase-cooperative lookahead kernel and CudaBatch timing entry points.
#include <cuda_runtime.h>

#include <cstdint>

#include "batch_detail.cuh"
#include "batch_impl.hpp"

namespace mahcu {
namespace {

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

}  // namespace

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

}  // namespace mahcu
