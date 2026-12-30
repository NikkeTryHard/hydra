// Shared reading-target scratch layout.
#pragma once

#include "common_detail.cuh"

namespace mahcu::cuda_detail {

// Kernel 4: Warp-cooperative phased cand_feat ([B, 125, 16] dense OR [TC, 16] compact)
// + claim summary tok_ext[0..33, 15] & tok_ext[38, 6..8] (4 warps/CTA, <=128 regs, 25%+ occ,
// STACK: 0 on sm_90a & sm_120).
// Hoists per-game invariants & base DP32/DT32 into warp SMEM, deduplicates unique non-tenpai
// discard faces (<=14) and unique tenpai rm_idx (<=14 across normal/riichi/tsumogiri), runs
// 32-lane warp-cooperative claim/kan lookahead with s_plus caching, and funnels all non-tenpai
// and tenpai evaluations through one single yaku_dist and one single 2-pass yaku_evaluate site.

struct alignas(16) V73ReadingWarpScratch {
    u64 cw[kPlayers];
    u16 melds[kPlayers][kMaxMelds];
    u8 hand[kPlayers][kTileTypes];
    u8 hand_red_mask[kPlayers];
    u8 wall_bag[kTileTypes];
    u8 unseen_bag[kTileTypes];
    u8 dora_mult[kTileTypes];
    u8 mc[kPlayers];
    u8 furiten[kPlayers];
    u8 riichi[kPlayers];
    u8 concealed[kPlayers];
    i8 opp_sh[3];
    u8 opp_dora[3];
    u8 opp_red[3];
    u16 opp_wait_live[3];
    int actor;
};

static_assert(sizeof(V73ReadingWarpScratch) % 16U == 0U, "V73ReadingWarpScratch 16B alignment");
static_assert(
    static_cast<std::size_t>(kV73LightWarps) * sizeof(V73ReadingWarpScratch) <= 48U * 1024U,
    "V73ReadingWarpScratch SMEM budget"
);

}  // namespace mahcu::cuda_detail
