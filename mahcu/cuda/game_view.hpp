// Warp-cooperative, source-independent snapshot of the actor-visible game
// state that the observation and packet encoders read.
//
// The encoders run one warp per game. Before encoding, the warp gathers the
// fields it needs into a compact `GameView` in shared memory, either from the
// legacy array-of-structs `State` buffer or directly from the AoSoA-32 fast
// self-play buffers. Reading the fast buffers directly removes the full
// 2.2 KiB `State` unpack that previously preceded every observation or packet
// after fast self-play. Both loaders produce byte-identical views for the same
// logical state; `cuda/parity.cpp` cross-checks them against each other and
// against the CPU reference encoders.
#pragma once

#include "fast_state.hpp"
#include "mahcu/state.hpp"

namespace mahcu::fast {

inline constexpr unsigned int kFullWarp = 0xFFFFFFFFU;

// History entries are re-encoded so every raw channel value from -1 to 86
// survives a round trip. The player and tsumogiri fields are stored nine and
// seven bits up, each with one added so they shift into an unsigned range, and
// the action sits in the low bits with one added. Zero therefore encodes the
// empty (-1, -1, -1) slot.
MAHCU_HD MAHCU_INLINE u16 view_hist_encode(int player, int action, int tsumogiri) {
    return static_cast<u16>(
        (static_cast<u32>(player + 1) << 9U) | (static_cast<u32>(tsumogiri + 1) << 7U) |
        static_cast<u32>(action + 1)
    );
}

MAHCU_HD MAHCU_INLINE int view_hist_player(u16 h) {
    return static_cast<int>((h >> 9U) & 7U) - 1;
}

MAHCU_HD MAHCU_INLINE int view_hist_action(u16 h) {
    return static_cast<int>(h & 0x7FU) - 1;
}

MAHCU_HD MAHCU_INLINE int view_hist_tsumogiri(u16 h) {
    return static_cast<int>((h >> 7U) & 3U) - 1;
}

// `GameView` holds only what stays live through the packet encoders. The 200
// `view_hist_encode` history entries live in caller-owned scratch instead
// (`hist` out-parameter below): Phase 1b consumes them before Phase 1d needs
// the same shared memory for the candidate array, so they are never needed
// after the history scan. Keeping them out of the view saves 400 B per warp.
struct GameView {
    u16 river[kPlayers * kMaxRiverTiles];  // absolute seat-major, kEmptyRiver past discard_counts
    u16 melds[kPlayers * kMaxMelds];  // absolute seat-major
    i32 score[kPlayers];
    i32 honba;
    i32 next_deck_ix;
    u32 legal[3];  // env legal_action_mask bits 0..86
    u32 can_win_lo;  // actor can_win faces 0..31
    u32 can_win_hi;  // actor can_win faces 32..33
    u32 pon_lo;  // actor faces with pon[actor][face] > 0 (0..31)
    u32 pon_hi;  // ... faces 32..33
    u32 flags0;  // fast kFlags0 bit layout (riichi, declared, double, ippatsu, furiten x2,
    // concealed, has_won)
    i8 hand[kTileTypes];  // actor 34-face counts (red fives folded in)
    u8 red[3];  // actor red five counts (hand_with_red[actor][34..36])
    i8 dora[kMaxDoraIndicators];
    i8 init_wind[kPlayers];
    i8 seat_wind[kPlayers];
    i8 meld_counts[kPlayers];
    i8 n_kan[kPlayers];
    i8 discard_counts[kPlayers];
    i8 cur;
    i8 dealer;
    i8 last_draw;
    i8 last_player;
    i8 target;
    i8 round;
    i8 round_limit;
    i8 kyotaku;
    i8 last_deck_ix;
    u8 terminated;
    u8 truncated;
    u8 kan_declared;
};

// Per-warp scratch the fast loader uses to broadcast the 40 hot words.
inline constexpr int kViewScratchWords = kHotWords;

#if defined(__CUDACC__)

// Gathers the view of `states[game]`. All 32 lanes must call it; the caller
// issues `__syncwarp()` before reading the view. `hist` is per-warp scratch of
// `kActionHistoryLength` entries and must not alias anything the view uses.
__device__ inline void load_view_from_state(const State& st, GameView& v, u16* hist, int lane) {
    const int cur = st.current_player;
    for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
        v.river[i] = st.players.river[i / kMaxRiverTiles][i % kMaxRiverTiles];
    }
    if (lane < kPlayers * kMaxMelds) {
        v.melds[lane] = st.players.melds[lane >> 2][lane & 3];
    }
    for (int s = lane; s < kActionHistoryLength; s += 32) {
        hist[s] = view_hist_encode(
            st.round.action_history[0][s],
            st.round.action_history[1][s],
            st.round.action_history[2][s]
        );
    }
    const int f1 = lane + 32;
    v.hand[lane] = st.players.hand[cur][lane];
    bool cw1 = false;
    bool pn1 = false;
    if (f1 < kTileTypes) {
        v.hand[f1] = st.players.hand[cur][f1];
        cw1 = st.players.can_win[cur][f1];
        pn1 = st.players.pon[cur][f1] > 0;
    }
    const u32 cw_lo = __ballot_sync(kFullWarp, st.players.can_win[cur][lane]);
    const u32 cw_hi = __ballot_sync(kFullWarp, cw1);
    const u32 pn_lo = __ballot_sync(kFullWarp, st.players.pon[cur][lane] > 0);
    const u32 pn_hi = __ballot_sync(kFullWarp, pn1);
    const u32 l0 = __ballot_sync(kFullWarp, st.legal_action_mask[lane] != 0);
    const u32 l1 = __ballot_sync(kFullWarp, st.legal_action_mask[32 + lane] != 0);
    const u32 l2 =
        __ballot_sync(kFullWarp, lane < kMaxActions - 64 && st.legal_action_mask[64 + lane] != 0);
    const bool pl = lane < kPlayers;
    const int p = lane & 3;
    const u32 riichi = __ballot_sync(kFullWarp, pl && st.players.riichi[p]) & 0xFU;
    const u32 declared = __ballot_sync(kFullWarp, pl && st.players.riichi_declared[p]) & 0xFU;
    const u32 dbl = __ballot_sync(kFullWarp, pl && st.players.double_riichi[p]) & 0xFU;
    const u32 ipp = __ballot_sync(kFullWarp, pl && st.players.ippatsu[p]) & 0xFU;
    const u32 fd = __ballot_sync(kFullWarp, pl && st.players.furiten_by_discard[p]) & 0xFU;
    const u32 fp = __ballot_sync(kFullWarp, pl && st.players.furiten_by_pass[p]) & 0xFU;
    const u32 conc = __ballot_sync(kFullWarp, pl && st.players.is_hand_concealed[p]) & 0xFU;
    const u32 won = __ballot_sync(kFullWarp, pl && st.players.has_won[p]) & 0xFU;
    if (pl) {
        v.score[p] = st.round.score[p];
        v.init_wind[p] = st.round.init_wind[p];
        v.seat_wind[p] = st.round.seat_wind[p];
        v.meld_counts[p] = st.players.meld_counts[p];
        v.n_kan[p] = st.players.n_kan[p];
        v.discard_counts[p] = st.players.discard_counts[p];
    }
    if (lane < kMaxDoraIndicators) {
        v.dora[lane] = st.round.dora_indicators[lane];
    }
    if (lane < 3) {
        v.red[lane] = static_cast<u8>(st.players.hand_with_red[cur][kTileTypes + lane]);
    }
    if (lane == 0) {
        v.legal[0] = l0;
        v.legal[1] = l1;
        v.legal[2] = l2;
        v.can_win_lo = cw_lo;
        v.can_win_hi = cw_hi & 3U;
        v.pon_lo = pn_lo;
        v.pon_hi = pn_hi & 3U;
        v.flags0 = riichi | (declared << 4U) | (dbl << 8U) | (ipp << 12U) | (fd << 16U) |
            (fp << 20U) | (conc << 24U) | (won << 28U);
        v.honba = st.round.honba;
        v.next_deck_ix = st.round.next_deck_ix;
        v.cur = static_cast<i8>(cur);
        v.dealer = st.round.dealer;
        v.last_draw = st.round.last_draw;
        v.last_player = st.round.last_player;
        v.target = st.round.target;
        v.round = st.round.round;
        v.round_limit = st.round.round_limit;
        v.kyotaku = st.round.kyotaku;
        v.last_deck_ix = st.round.last_deck_ix;
        v.terminated = st.terminated ? 1U : 0U;
        v.truncated = st.truncated ? 1U : 0U;
        v.kan_declared = st.round.kan_declared ? 1U : 0U;
    }
}

// Gathers the view of fast lane `game` straight from the AoSoA buffers. `hw`
// is per-warp shared scratch of kViewScratchWords words. The mapping mirrors
// `unpack_fast_to_state(..., load_history = true)` field for field.
__device__ inline void load_view_from_fast(
    const DeviceBatch& b,
    int game,
    GameView& v,
    u16* hist,
    u32* hw,
    int lane
) {
    const u32 base = aosoa_idx(game, kHotWords, 0);
    hw[lane] = b.hot[base + (static_cast<u32>(lane) << 5U)];
    if (lane < kHotWords - 32) {
        hw[32 + lane] = b.hot[base + (static_cast<u32>(32 + lane) << 5U)];
    }
    __syncwarp();
    const u32 flags1 = hw[kFlags1];
    const u32 rpack = hw[kRoundPack];
    const u32 dmeta = hw[kDiscAndMeta];
    const int cur = static_cast<int>((flags1 >> 8U) & 3U);
    const int rstep = static_cast<int>((rpack >> 16U) & 0xFFU);

    for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
        const int p = i / kMaxRiverTiles;
        const int s = i - p * kMaxRiverTiles;
        const int dcnt = static_cast<int>((dmeta >> static_cast<u32>(p * 5)) & 0x1FU);
        v.river[i] =
            (s < dcnt) ? b.river[aosoa_idx(game, kPlayers * kMaxRiverTiles, i)] : kEmptyRiver;
    }
    u16 meld_word = kEmptyMeld;
    if (lane < kPlayers * kMaxMelds) {
        meld_word = b.melds[aosoa_idx(game, kPlayers * kMaxMelds, lane)];
        v.melds[lane] = meld_word;
    }
    for (int s = lane; s < kActionHistoryLength; s += 32) {
        u16 enc = 0U;
        if (s < rstep) {
            const u32 h = b.history[aosoa_idx(game, kActionHistoryLength, s)];
            enc = view_hist_encode(
                static_cast<int>((h >> 9U) & 3U),
                static_cast<int>(h & 0x7FU),
                static_cast<int>((h >> 7U) & 3U) - 1
            );
        }
        hist[s] = enc;
    }

    // Actor hand counts from the packed words.
    const u32 hz = hw[kHandZ0 + cur];
    for (int f = lane; f < kTileTypes; f += 32) {
        const int grp = f >= 27 ? 3 : f / 9;
        const int idx = f - grp * 9;
        const u32 w = hw[grp * 4 + cur];
        v.hand[f] = static_cast<i8>((w >> static_cast<u32>(idx * 3)) & 7U);
    }
    // pon[actor][type] > 0 exactly for pon melds within the first meld_counts slots.
    const int mcnt_cur = static_cast<int>((hz >> 24U) & 7U);
    const bool is_pon_slot = lane < kMaxMelds && lane < mcnt_cur;
    const u16 cur_meld =
        static_cast<u16>(__shfl_sync(kFullWarp, static_cast<u32>(meld_word), cur * 4 + (lane & 3)));
    const bool pon_here = is_pon_slot && meld_is_pon(cur_meld);
    const int pon_type = pon_here ? meld_target_type(cur_meld) : 0;
    u32 pon_lo = (pon_here && pon_type < 32) ? (1U << static_cast<u32>(pon_type)) : 0U;
    u32 pon_hi = (pon_here && pon_type >= 32) ? (1U << static_cast<u32>(pon_type - 32)) : 0U;
    for (int off = 2; off >= 1; off >>= 1) {
        pon_lo |= __shfl_xor_sync(kFullWarp, pon_lo, off);
        pon_hi |= __shfl_xor_sync(kFullWarp, pon_hi, off);
    }

    const ColdMeta& cm = b.cold[game];
    if (lane < kPlayers) {
        const u32 hzp = hw[kHandZ0 + lane];
        v.score[lane] = cm.score[lane];
        v.init_wind[lane] = cm.init_wind[lane];
        v.seat_wind[lane] = cm.seat_wind[lane];
        v.meld_counts[lane] = static_cast<i8>((hzp >> 24U) & 7U);
        v.n_kan[lane] = static_cast<i8>((hzp >> 27U) & 7U);
        v.discard_counts[lane] = static_cast<i8>((dmeta >> static_cast<u32>(lane * 5)) & 0x1FU);
    }
    if (lane < kMaxDoraIndicators) {
        v.dora[lane] = cm.dora_indicators[lane];
    }
    if (lane < 3) {
        v.red[lane] = static_cast<u8>((hz >> static_cast<u32>(21 + lane)) & 1U);
    }
    if (lane == 0) {
        v.legal[0] = hw[kEnvMask0];
        v.legal[1] = hw[kEnvMask1];
        v.legal[2] = hw[kEnvMask2];
        v.can_win_lo = hw[kCanWinLo0 + cur];
        v.can_win_hi = (hw[kHiMasksAndYaku] >> static_cast<u32>(cur * 2)) & 3U;
        v.pon_lo = pon_lo;
        v.pon_hi = pon_hi;
        v.flags0 = hw[kFlags0];
        v.honba = cm.honba;
        v.next_deck_ix = static_cast<i32>(static_cast<i8>(rpack & 0xFFU));
        v.cur = static_cast<i8>(cur);
        v.dealer = static_cast<i8>((flags1 >> 10U) & 3U);
        v.last_player = static_cast<i8>(static_cast<int>((flags1 >> 12U) & 7U) - 1);
        v.last_draw = static_cast<i8>(static_cast<int>((flags1 >> 15U) & 0x3FU) - 1);
        v.target = static_cast<i8>(static_cast<int>((flags1 >> 21U) & 0x3FU) - 1);
        v.round = cm.round;
        v.round_limit = cm.round_limit;
        v.kyotaku = cm.kyotaku;
        v.last_deck_ix = static_cast<i8>((rpack >> 8U) & 0xFFU);
        v.terminated = static_cast<u8>((rpack >> 28U) & 1U);
        v.truncated = static_cast<u8>((rpack >> 29U) & 1U);
        v.kan_declared = static_cast<u8>((flags1 >> 28U) & 1U);
    }
}

struct StateViewLoader {
    const State* states;

    __device__ void load(int game, GameView& v, u16* hist, u32* /*hw*/, int lane) const {
        load_view_from_state(states[game], v, hist, lane);
    }
};

struct FastViewLoader {
    DeviceBatch batch;

    __device__ void load(int game, GameView& v, u16* hist, u32* hw, int lane) const {
        load_view_from_fast(batch, game, v, hist, hw, lane);
    }
};

#endif  // __CUDACC__

}  // namespace mahcu::fast
