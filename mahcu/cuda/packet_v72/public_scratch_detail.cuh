// Shared public-wire scratch layout and per-arch block-count bound.
#pragma once

#include "common_detail.cuh"

namespace mahcu::cuda_detail {

struct alignas(16) PubWarpScratch {
    u64 passed_mask[3];
    u64 own_disc_mask[kPlayers];
    u64 post_riichi_disc[kPlayers];
    u64 pf_ted_mask[kPlayers];
    u64 early_soto[3];
    u64 genbutsu_full[3];
    u64 dora_mask;
    i32 score[kPlayers];
    i32 honba;
    int actor;
    int dealer;
    int round;
    int kyotaku;
    int wall_rem;
    int n_dora;
    int round_step;
    int last_player;
    int target;
    u16 river[kPlayers][kMaxRiverTiles];  // 192 B
    u16 melds[kPlayers][kMaxMelds];  // 32 B
    i16 riichi_step[kPlayers];
    u8 opp_disc_cnt[3][kTileTypes];  // 102 B
    i8 opp_first_slot[3][kTileTypes];  // 102 B
    u8 opp_pr_ted[3][kTileTypes];  // 102 B
    u8 opp_pr_tsumo[3][kTileTypes];  // 102 B
    u8 opp_red5[3][kTileTypes];  // 102 B
    u8 opp_pc_disc[3][kTileTypes];  // 102 B
    u8 uncalled_cnt[3][kTileTypes];  // 102 B
    u8 uncalled_min_age[3][kTileTypes];  // 102 B
    u8 seen[kTileTypes];  // 34 B
    u8 suit_disc_cnt[kPlayers][4];  // 16 B
    i8 opp_riichi_decl[3];
    i8 dora[kMaxDoraIndicators];
    i8 seat_wind[kPlayers];
    i8 init_wind[kPlayers];
    i8 riichi_disc_slot[kPlayers];
    u8 dc[kPlayers];
    u8 mc[kPlayers];
    u8 open_mc[kPlayers];
    u8 n_kan[kPlayers];
    u8 riichi[kPlayers];
    u8 concealed[kPlayers];
    u8 ts_streak[kPlayers];
    u8 pc_streak[kPlayers];
    u8 pr_push[kPlayers];
    u8 red5_disc[kPlayers];
    u8 r_idx[kPlayers];
    u8 first_pr_slot[kPlayers];
    u8 seen_call[kPlayers];
    u8 streak_done[kPlayers];
    u8 pc_tsumo_streak[kPlayers];
    u8 has_pf_ted[kPlayers];
    u8 ev_m_idx[kPlayers];
    u8 kan_declared;
    u8 can_after_kan;
    u8 hero_is_tenpai_now;
    u8 round_limit;
    u8 active_nonpub;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
constexpr int kV72PubExtendMinBlocks = 3;  // CUDA 13.5 sm_120a needs ~68 regs -> STACK: 0
#else
constexpr int kV72PubExtendMinBlocks = 4;  // sm_90a / sm_80 stays 64 regs, 4 CTAs/SM
#endif

}  // namespace mahcu::cuda_detail
