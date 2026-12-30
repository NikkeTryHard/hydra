// Shared privileged token-extension scratch layout.
#pragma once

#include "common_detail.cuh"

namespace mahcu::cuda_detail {

// Kernel 2: Warp-cooperative public tok_ext [B, 39, 16] encoder (8 warps/CTA, STACK: 0).
// Zeroes out_tok_ext_bf16 and emits all public opponent/tile/match tok_ext features
// (plus opponent seat hand-safe counts cols 5..6 when !public_view && active) with exact
// Trap #4 S_3 suit-equivariant honor-meld target-suit bitmasking.

struct alignas(16) V73PrivWarpScratch {
    union {
        struct {
            i8 h37[32][40];
        } lane;

        ShTmpV73 sh_tmp;
        u32 seen_u32[kTileTypes];
    } u;

    ShantenOutV71 sh;
    DamaScoreCtxV72 sctx;
    int live_or_unseen[kTileTypes];
    u64 own_disc_mask_actor;
    i8 base_h37[40];
    i8 omote_dora[36];
    u16 cur_melds[kMaxMelds];
    int actor;
    int dealer;
    int round_idx;
    int rlim;
    int actor_sw;
    int actor_mc;
    int target;
    int last_player;
    int wall_rem;
    int unseen_total;
    int hero_dora;
    int hero_aka;
    int hero_draws_left;
    int n_opp_threat;
    u8 actor_concealed;
    u8 actor_riichi;
    u8 kan_declared;
    u8 is_discard_node;
    u8 is_sh_discard_node;
    u8 active_nonpub;
};

static_assert(sizeof(V73PrivWarpScratch) % 16U == 0U, "V73PrivWarpScratch 16B alignment");
static_assert(
    static_cast<std::size_t>(kV73HeavyWarps) * sizeof(V73PrivWarpScratch) <= 48U * 1024U,
    "V73PrivWarpScratch SMEM budget"
);

}  // namespace mahcu::cuda_detail
