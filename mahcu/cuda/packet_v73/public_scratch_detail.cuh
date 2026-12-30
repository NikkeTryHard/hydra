// Shared public token-extension scratch layout.
#pragma once

#include "common_detail.cuh"

namespace mahcu::cuda_detail {

struct alignas(16) V73PubWarpScratch {
    u64 passed_mask[3];
    u64 own_disc_mask[kPlayers];
    u64 post_riichi_disc[kPlayers];
    u64 genbutsu_full[3];
    u64 dora_mask;
    u64 hero_held_mask;
    v72_detail::ScoreLadderGrades sl_opp[3];
    u32 seen_u32[kTileTypes];
    i32 score[kPlayers];
    i32 honba;
    int actor;
    int dealer;
    int round;
    int rlim;
    int kyotaku;
    int n_dora;
    int rstep;
    int last_player;
    int target;
    int ev_len_v73;
    u32 pub_red_mask;
    u32 active_opp_danger_mask;
    u16 river[kPlayers][kMaxRiverTiles];
    u16 melds[kPlayers][kMaxMelds];
    i8 omote_dora[kTileTypes];
    i8 dora[kMaxDoraIndicators];
    i8 seat_wind[kPlayers];
    i8 init_wind[kPlayers];
    i8 riichi_disc_slot[kPlayers];
    u8 hero_hand[kTileTypes];
    u8 seen[kTileTypes];
    u8 suit_disc_cnt[kPlayers][4];
    u8 dc[kPlayers];
    u8 mc[kPlayers];
    u8 open_mc[kPlayers];
    u8 riichi[kPlayers];
    u8 r_idx[kPlayers];
    u8 first_pr_slot[kPlayers];
    u8 seen_call[kPlayers];
    u8 streak_done[kPlayers];
    u8 pc_tsumo_streak[kPlayers];
    u8 seat_pr_push[kPlayers];
    u8 seat_pc_ted[kPlayers];
    u8 seat_opened_fwd[kPlayers];
    u8 ev_m_idx[kPlayers];
    u8 opp_flush_sig[3];
    u8 opp_n_suits[3];
    u8 opp_target_suit_mask[3];
    u8 opp_has_honor_meld[3];
    u8 kan_declared;
    u8 public_view;
    u8 active;
};

static_assert(sizeof(V73PubWarpScratch) % 16U == 0U, "V73PubWarpScratch 16B alignment");
static_assert(
    static_cast<std::size_t>(kV73LightWarps) * sizeof(V73PubWarpScratch) <= 48U * 1024U,
    "V73PubWarpScratch SMEM budget"
);

}  // namespace mahcu::cuda_detail
