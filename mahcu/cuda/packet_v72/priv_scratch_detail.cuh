// Shared privileged-wire scratch layout.
#pragma once

#include "common_detail.cuh"

namespace mahcu::cuda_detail {

struct alignas(16) PrivWarpScratch {
    u64 cw[kPlayers];
    u16 melds[kPlayers][kMaxMelds];
    u8 hand[kPlayers][kTileTypes];
    u8 hand_red_mask[kPlayers];
    u8 wall_bag[kTileTypes];
    u8 unseen_bag[kTileTypes];  // live wall + unseen dead wall (exact match to search/B-Net!)
    u8 wall_red_mask;
    u8 unseen_red_mask;
    u8 dora_mult[kTileTypes];
    u8 ura_mult[kTileTypes];
    u8 mc[kPlayers];
    u8 furiten[kPlayers];
    u8 riichi[kPlayers];
    u8 concealed[kPlayers];
    i8 opp_sh[3];
    u8 opp_dora[3];
    u8 opp_red[3];
    u8 opp_ura[3];
    u8 opp_deal_in_nf[3];
    u16 opp_wait_live[3];
    int actor;
    int wall_rem;
    int unseen_rem;
    int wall_red5;
    int hero_deal_in;
    int hero_nf_deal_in;
    int total_opp_tenpai;
};

}  // namespace mahcu::cuda_detail
