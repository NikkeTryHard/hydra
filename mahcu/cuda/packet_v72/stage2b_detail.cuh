// Shared stage-2B warp flags and scratch layout.
#pragma once

#include "common_detail.cuh"

namespace mahcu::cuda_detail {

// Bit flags packed into Stage2BWarpScratch::flags (single 32-bit SMEM store on active warps).
constexpr u32 kS2bFlagActorRii = 1U << 0U;
constexpr u32 kS2bFlagActorConcealed = 1U << 1U;
constexpr u32 kS2bFlagCanTsumo = 1U << 2U;
constexpr u32 kS2bFlagCanRon = 1U << 3U;
constexpr u32 kS2bFlagCanPon = 1U << 4U;
constexpr u32 kS2bFlagCanPonRed = 1U << 5U;
constexpr u32 kS2bFlagCanChiL = 1U << 6U;
constexpr u32 kS2bFlagCanChiLRed = 1U << 7U;
constexpr u32 kS2bFlagCanChiM = 1U << 8U;
constexpr u32 kS2bFlagCanChiMRed = 1U << 9U;
constexpr u32 kS2bFlagCanChiR = 1U << 10U;
constexpr u32 kS2bFlagCanChiRRed = 1U << 11U;
constexpr u32 kS2bFlagNeedWin = 1U << 12U;
constexpr u32 kS2bFlagNeedClaim = 1U << 13U;
constexpr u32 kS2bFlagCheckTenpai = 1U << 14U;

// Per-warp SMEM staging for 1-warp/game v72_tenpai_dama_yaku_kernel (~2.1 KiB/warp, ~8.6 KiB/CTA).
// Keeps every dynamically indexed face34/hand37/omote_dora/claim array in SMEM so STACK == 0.
// Every member of union `u` is strictly trivial POD so raw_smem placement has zero non-trivial ctors.
struct alignas(16) Stage2BWarpScratch {
    int live_or_unseen[kV72Stage2BIntStride];
    u16 melds[kMaxMelds];
    i8 base_h37[kV72Stage2BHandStride];
    i8 omote_dora[kV72Stage2BDoraStride];
    DamaScoreCtxV72 sctx;
    u32 f0;
    u32 f1;
    u32 rp;
    u32 hm;
    u32 hp;
    u32 hs;
    u32 hz;
    u32 flags;
    int actor;
    int round_idx;
    int actor_sw;
    int actor_mc;
    int claim_target;
    int last_player;
    int unseen_total;
    u8 has_work;

    union {
        struct {
            int hero_full_face34[kV72Stage2BIntStride];
        } win;

        struct {
            i8 lane_h37[32][kV72Stage2BHandStride];
        } dama;

        struct {
            i8 lane_h37[32][kV72Stage2BHandStride];
            i8 slot_h37[kV72Stage2BHandStride];
            u32 s_plus[kV72Stage2BIntStride];
            u16 claim_melds[kMaxMelds];
            u8 claim_tile_uke[kV72Stage2BDoraStride];
            u8 best_tile_sh[kV72Stage2BDoraStride];
            int bc[4];
            int dc[4];
            stage2b_detail::Stage2BShDp32 bd[4];
            stage2b_detail::Stage2BShDp32 bd01;
            stage2b_detail::Stage2BShDp32 bd23;
            stage2b_detail::Stage2BShDp32 bm_no[4];
            stage2b_detail::Stage2BShDp32 dd[4];
            stage2b_detail::Stage2BShDp32 dd01;
            stage2b_detail::Stage2BShDp32 dd23;
            stage2b_detail::Stage2BShDp32 dm_no[4];
            float slot_sh_gain[4];
            float slot_uke_norm[4];
            float slot_yaku_ready[4];
            u64 best_pon_mask;
            u64 best_chi_mask;
            int base_sh;
            int best_chi_sh;
            int best_chi_uke;
            float best_chi_yaku;
        } claim;
    } u;
};

static_assert(sizeof(Stage2BWarpScratch) % 16U == 0U, "Stage2BWarpScratch 16B alignment");
static_assert(
    static_cast<std::size_t>(kV72Stage2BWarps) * sizeof(Stage2BWarpScratch) <= 16U * 1024U,
    "Stage2BWarpScratch must fit cleanly with high L1 residency"
);

}  // namespace mahcu::cuda_detail
