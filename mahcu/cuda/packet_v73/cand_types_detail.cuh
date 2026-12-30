// Shared candidate-feature scratch types and static layout assertions.
#pragma once

#include "common_detail.cuh"

namespace mahcu::cuda_detail {

struct DangerFallbackTmpV73 {
    u64 passed_mask[3];
    u64 own_disc[kPlayers];
    u64 post_rii[kPlayers];
    u64 genbutsu[3];
    u8 r_idx[kPlayers];
    u8 open_mc[kPlayers];
    u8 riichi[kPlayers];
    u8 dc[kPlayers];
};

struct TenpaiResV73 {
    float dama_yaku_live_frac;
    float dama_han_live_avg;
    float riichi_han_live_avg;
    float dama_exp_win_pts;
    float riichi_exp_win_pts;
    float dama_ron_rank_gain;
    float riichi_ron_rank_gain;
    float delta_ev_rii_minus_dama;
    u16 live_waits_total;
    u8 n_waits;
    u8 is_fur;
};

union EvSlotV73 {
    u32 wait_yv[14];
    TenpaiResV73 res;
};

struct ClaimUkeTmpV73 {
    u32 s_plus[36];
    int dc[4];
    stage2b_detail::Stage2BShDp32 dd[4];
    stage2b_detail::Stage2BShDp32 dd01;
    stage2b_detail::Stage2BShDp32 dd23;
    stage2b_detail::Stage2BShDp32 dm_no[4];
};

struct WorkScratchV73 {
    i8 h37[16][40];

    union {
        EvSlotV73 ev_slot[16];
        ClaimUkeTmpV73 uke;
    } sub;

    float nt_yr[36];
    u8 nt_ly[36];
    u8 tp_rm_to_slot[40];
};

struct ClaimWorkV73 {
    u64 min_sh_mask;
    u64 forbid;
    stage2b_detail::Stage2BShDp32 bd[4];
    stage2b_detail::Stage2BShDp32 bd01;
    stage2b_detail::Stage2BShDp32 bd23;
    stage2b_detail::Stage2BShDp32 bm_no[4];
    stage2b_detail::Stage2BShDp32 bdt[4];
    stage2b_detail::Stage2BShDp32 bdt_other[4];
    int bc[4];
    int bt[4];
    int base_d_tan;
    int post_sh;
    int post_uk;
    int meld_omote_dora;
    int meld_aka;
    int act_id;
    int row_k;
    u16 d_uk[36];
    u16 claim_melds[kMaxMelds];
    i8 slot_h37[40];
    i8 rm1;
    i8 cnt1;
    i8 rm2;
    i8 cnt2;
    u8 suit_mask;
    u8 has_honor;
    u8 post_mc;
    u8 post_conc;
    u8 needs_discard;
    u8 is_red_call;
    u8 valid;
    i8 kan_disc_danger_face;
};

template <bool kHasPrecomputed>
struct V73CandShHolder {
    ShantenOutV71 sh;
};

template <>
struct V73CandShHolder<true> {
    u32 unused_pad;
};

template <bool kHasPrecomputed>
struct alignas(16) V73CandWarpScratch {
    union {
        WorkScratchV73 work;
        ShTmpV73 sh_tmp;
        u32 seen_u32[kTileTypes];
        DangerFallbackTmpV73 danger_tmp;
        int hero_full[kTileTypes];
    } u;

    ClaimWorkV73 cl;
    V73CandShHolder<kHasPrecomputed> sh_holder;
    DamaScoreCtxV72 sctx;
    int live_or_unseen[kTileTypes];
    float max_danger_1meld[kTileTypes];
    float best_claim_exp_by_d[kTileTypes];
    u64 own_disc_mask_actor;
    u64 riichi_tenpai_mask;
    std::size_t base_row;
    i8 base_h37[40];
    i8 omote_dora[36];
    u16 cur_melds[kMaxMelds];
    u8 claim_rows[32];
    std::uint32_t iw_pack;
    int n_rows;
    int actor;
    int dealer;
    int round_idx;
    int rlim;
    int round_wind;
    int actor_sw;
    int actor_mc;
    int target;
    int last_player;
    int last_draw;
    int wall_rem;
    int nd;
    int total_melds;
    int fan_raw;
    int fu_raw;
    int unseen_total;
    int n_opp_threat;
    int pre_rank;
    int base_sh;
    int base_uk;
    int base_dora;
    int base_aka;
    int hero_draws_left;
    float ry_tp_2v2;
    float ry_nt_2v2;
    float ow_han_norm;
    float ow_pts_norm;
    float ow_rev_tier;
    float best_claim_exp;
    float best_claim_han;
    float best_claim_da;
    u8 actor_concealed;
    u8 actor_riichi;
    u8 perm_pass_fur;
    u8 riichi_legal;
    u8 can_ron;
    u8 can_tsumo;
    u8 actor_ippatsu;
    u8 actor_double_riichi;
    u8 after_kan;
    u8 kan_declared;
    u8 is_haitei;
    u8 is_discard_node;
    u8 is_sh_discard_node;
    u8 active_nonpub;
    u8 can_rii_eventually;
    u8 any_claim;
};

static_assert(
    sizeof(V73CandWarpScratch<true>) % 16U == 0U,
    "V73CandWarpScratch<true> 16B alignment"
);
static_assert(
    sizeof(V73CandWarpScratch<false>) % 16U == 0U,
    "V73CandWarpScratch<false> 16B alignment"
);
static_assert(
    static_cast<std::size_t>(kV73HeavyWarps) * sizeof(V73CandWarpScratch<true>) <= 12U * 1024U,
    "V73CandWarpScratch<true> must fit 4 CTAs/SM inside 48 KiB SMEM"
);
static_assert(
    static_cast<std::size_t>(kV73HeavyWarps) * sizeof(V73CandWarpScratch<false>) <= 16U * 1024U,
    "V73CandWarpScratch<false> SMEM budget"
);

}  // namespace mahcu::cuda_detail
