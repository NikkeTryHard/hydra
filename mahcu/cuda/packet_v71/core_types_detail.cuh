// Shared v7.1 core state structs, scratch layouts, and loaders.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../fast_state.hpp"
#include "../game_view.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace mahcu::cuda_detail {

constexpr int kCoreWarpsPerBlock = 8;
constexpr unsigned int kCoreBlockThreads = static_cast<unsigned int>(kCoreWarpsPerBlock * 32);
constexpr int kTokRowU32StrideV71 = 33;  // 32 active u32 (64 u16) + 1 pad -> gcd(33,32)=1

__device__ __forceinline__ u16 f2bf(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

constexpr u8 kKfActive = 1U << 0U;
constexpr u8 kKfDiscard = 1U << 1U;
constexpr u8 kKfDrawnPres = 1U << 2U;
constexpr u8 kKfDrawnRed = 1U << 3U;
constexpr u8 kKfKanDecl = 1U << 4U;
constexpr u8 kKfOffDrawn = 1U << 5U;
constexpr u8 kKfAfterKan = 1U << 6U;
constexpr u8 kKfPubView = 1U << 7U;

struct KeptV71 {
    u64 genbutsu[kPlayers];
    u64 own_disc_mask[kPlayers];
    i32 score[kPlayers];
    i32 honba;
    i32 next_deck_ix;
    u32 legal[3];
    u32 pon_lo;
    u32 pon_hi;
    u32 flags0;
    u16 meld_cnt_packed[kTileTypes];  // 3 bits/seat (0..4)
    u16 meld_face_flags[kTileTypes];  // b0..3 kind, b4 called, b5 tsumo, b6..9 src_abs
    u8 last_disc_slot[kPlayers][kTileTypes];
    u8 last_ted_slot[kPlayers][kTileTypes];
    u8 hand[kTileTypes];
    u8 tiles_seen[kTileTypes];
    u8 dora_mult[kTileTypes];
    u8 dora_ind_cnt[kTileTypes];
    u8 meld_max_call_pos[kTileTypes];
    i8 init_wind[kPlayers];
    i8 seat_wind[kPlayers];
    i8 meld_counts[kPlayers];
    i8 n_kan[kPlayers];
    i8 discard_counts[kPlayers];
    u8 ankan_cnt[kPlayers];
    u8 doras_owned[kPlayers];
    u8 aka_owned[kPlayers];
    u8 tedashi_cnt[kPlayers];
    u8 last_public[kPlayers];
    u8 last_call[kPlayers];
    u8 suit_disc_cnt[kPlayers][4];
    i8 riichi_disc_slot[kPlayers];
    i8 riichi_decl_face[kPlayers];
    i8 last_tedashi_face[kPlayers];
    u8 seat_flags[kPlayers];  // b0 r_called, b1 l_ted, b2 l_dora, b3 nag, b4 tan, b5 yak, b6 1suit
    u8 order[kPlayers];
    u8 rank_of[kPlayers];
    u8 genbutsu_in_hand[kPlayers];
    i8 cur;
    i8 dealer;
    i8 last_draw;
    i8 last_player;
    i8 target;
    i8 round;
    i8 round_limit;
    i8 kyotaku;
    i8 last_deck_ix;
    i8 drawn_face;
    u8 own_red_mask;
    u8 pub_red_mask;
    u8 cur_step;
    u8 dora_count;
    u8 doras_seen;
    u8 flags;
    u8 rule_bits;  // b0 kiriage, b1 west, b2 tobi, b3 agariyame, b4 any_call, b5 any_riichi
    u8 pad[5];
};

struct Phase1PostV71 {
    u8 discard_pos[kPlayers * kMaxRiverTiles];
    u8 crea_pos[kPlayers * kMaxMelds];
    u8 kakan_pos[kPlayers * kMaxMelds];
    u8 meld_call[kPlayers * kMaxMelds];
    u8 meld_flags[kPlayers * kMaxMelds];
    u8 meld_src[kPlayers * kMaxMelds];
    i8 meld_target[kPlayers * kMaxMelds];
    i8 meld_low[kPlayers * kMaxMelds];
    i8 meld_chi_idx[kPlayers * kMaxMelds];
    u8 meld_act[kPlayers * kMaxMelds];
    u8 meld_called_drawn[kPlayers * kMaxMelds];
    u8 riichi_disc_pos[kPlayers];
    u8 river_pub_red[kPlayers];
};

struct Phase1V71 {
    fast::GameView view;

    union {
        u16 hist[kActionHistoryLength];
        u32 pub_cnt[kTileTypes];
    } u_hist;

    union {
        u32 hw[fast::kHotWords];
        Phase1PostV71 post;
    } u_post;

    u8 can_after_kan;
};

struct Phase2V71 {
    u32 tok_u32[8][kTokRowU32StrideV71];
    u32 comp_dec_idx;
    u32 comp_act_off;
    u32 comp_legal_cnt;
};

struct alignas(16) CoreWarpScratch {
    KeptV71 k;

    union {
        Phase1V71 p1;
        Phase2V71 p2;
    } u;
};

static_assert(sizeof(CoreWarpScratch) % 16U == 0U, "CoreWarpScratch alignment");
static_assert(sizeof(CoreWarpScratch) <= 2176U, "CoreWarpScratch SMEM budget");

struct CoreFastLoader {
    fast::DeviceBatch batch;

    __device__ __forceinline__ void load(int game, Phase1V71& p1, int lane) const {
        // `u_hist.hist` and `u_post.hw` are disjoint during `load_view_from_fast`.
        fast::load_view_from_fast(batch, game, p1.view, p1.u_hist.hist, p1.u_post.hw, lane);
        if (lane == 0) {
            const u32 f1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags1)];
            p1.can_after_kan = static_cast<u8>((f1 >> 29U) & 1U);
        }
    }
};

struct CoreStateLoader {
    const State* states;

    __device__ __forceinline__ void load(int game, Phase1V71& p1, int lane) const {
        fast::load_view_from_state(states[game], p1.view, p1.u_hist.hist, lane);
        if (lane == 0) {
            p1.can_after_kan = states[game].round.can_after_kan ? 1U : 0U;
        }
    }
};

__device__ __forceinline__ bool kept_legal_v71(const KeptV71& k, int act) {
    return act >= 0 && act < kMaxActions &&
        ((k.legal[act >> 5] >> static_cast<u32>(act & 31)) & 1U) != 0U;
}

}  // namespace mahcu::cuda_detail
