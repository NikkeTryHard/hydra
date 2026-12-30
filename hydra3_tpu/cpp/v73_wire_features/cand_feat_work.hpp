#pragma once

#include "dama_waits.hpp"

#ifndef HYDRA3_TPU_ALWAYS_INLINE
#if defined(__GNUC__) || defined(__clang__)
#define HYDRA3_TPU_ALWAYS_INLINE [[gnu::always_inline]] inline
#else
#define HYDRA3_TPU_ALWAYS_INLINE inline
#endif
#endif

namespace hydra3::tpu_host::v73_fast {

using namespace mahcu;

struct CandFeatFastPrecomp {
    int hero = 0;
    int dlr = 0;
    bool hero_is_dlr = false;
    std::uint32_t iw_pack = 0U;
    int pre_rank = 0;
    bool kiriage = false;
    std::int32_t kyo_pts = 0;
    std::int32_t honba_ron = 0;
    bool can_rii_eventually = false;
    int hero_dora = 0;
    int hero_aka = 0;
    const BaseYakuDistCtx* hero_yd_ctx = nullptr;
    const YakuDist16V73* post_disc_dist = nullptr;
    u64 post_disc_valid_mask = 0ULL;

    // Lazy per-face wait-mask & per-tile37 tenpai EV memoization (avoids recomputing across
    // Discard, Tsumogiri, RiichiDiscard, and RiichiTsumogiri of the same tile).
    u64 disc_wm_valid_mask = 0ULL;
    u64 disc_wm_by_face[kTileTypes] = {};
    u64 disc_ev_valid_mask = 0ULL;
    DamaRiichiEvV73Out* disc_ev_by_t37 = nullptr;
};

struct ComputeV73CandFeatWork {
    const Tables& tables;
    const CandFeatV73Ctx& ctx;
    CandFeatFastPrecomp& pre;
    int action_id;
    int desc_kind;
    int desc_pri_face;
    int desc_pri_red;
    i8* hand37_scratch;
    const u16* cur_melds;
    u16* melds_scratch;
    const int* live_cnt;
    const i8* omote_dora;
    const float* max_danger_1meld_34;
    const ShantenOutV71& sh;
    CandFeatV73Out out{};
    int hero;
    bool hero_is_dlr;
    std::uint32_t iw_pack;
    int pre_rank;
    bool kiriage;
    std::int32_t kyo_pts;
    std::int32_t honba_ron;
    bool can_rii_eventually;
    bool is_pon = false;
    bool is_chi = false;
    bool is_open_kan = false;
    int rm1 = -1;
    int cnt1 = 0;
    int rm2 = -1;
    int cnt2 = 0;
    int post_mc = 0;
    bool post_conc = false;
    bool needs_discard = false;
    bool is_red_call = false;
    int kan_disc_danger_face = -1;
    int post_sh = 99;
    int post_uk = 0;
    int best_d = -1;
    int best_d_rm = -1;
    u64 best_mask = 0ULL;
    int tie_cnt = 0;
    u64 cached_post_wm = 0ULL;
    bool has_cached_post_wm = false;
    YakuDist16V73 cached_post_yd = {};
    bool has_cached_post_yd = false;
    v73_detail::MeldSummaryV73 ms_post = {};
    bool has_ms_post = false;
    int call_hand_dora = 0;
    int call_hand_aka = 0;

    float safety_of(int df) noexcept {
        if (df < 0 || df >= kTileTypes || max_danger_1meld_34 == nullptr) {
            return 1.0F;
        }
        return v72_clamp_f32(1.0F - max_danger_1meld_34[df], 0.0F, 1.0F);
    }

    float est_rank_swing(int bp, bool pay_riichi_stick) noexcept {
        if (bp <= 0) {
            return 0.0F;
        }
        const std::int32_t dep = pay_riichi_stick ? 1000 : 0;
        return v72_clamp_f32(
            stage2b_detail::ron_avg_rank_gain(
                ctx.sctx.scores_pts[0] - ((hero == 0) ? dep : 0),
                ctx.sctx.scores_pts[1] - ((hero == 1) ? dep : 0),
                ctx.sctx.scores_pts[2] - ((hero == 2) ? dep : 0),
                ctx.sctx.scores_pts[3] - ((hero == 3) ? dep : 0),
                iw_pack,
                hero,
                hero_is_dlr,
                pre_rank,
                bp,
                honba_ron,
                kyo_pts + dep
            ),
            -1.0F,
            1.0F
        );
    }

    ComputeV73CandFeatWork(
        const Tables& tables_,
        const CandFeatV73Ctx& ctx_,
        CandFeatFastPrecomp& pre_,
        int action_id_,
        int desc_kind_,
        int desc_pri_face_,
        int desc_pri_red_,
        i8* hand37_scratch_,
        const u16* cur_melds_,
        u16* melds_scratch_,
        const int* live_cnt_,
        const i8* omote_dora_,
        const float* max_danger_1meld_34_,
        const ShantenOutV71& sh_
    )
        : tables(tables_),
          ctx(ctx_),
          pre(pre_),
          action_id(action_id_),
          desc_kind(desc_kind_),
          desc_pri_face(desc_pri_face_),
          desc_pri_red(desc_pri_red_),
          hand37_scratch(hand37_scratch_),
          cur_melds(cur_melds_),
          melds_scratch(melds_scratch_),
          live_cnt(live_cnt_),
          omote_dora(omote_dora_),
          max_danger_1meld_34(max_danger_1meld_34_),
          sh(sh_),
          hero(pre_.hero),
          hero_is_dlr(pre_.hero_is_dlr),
          iw_pack(pre_.iw_pack),
          pre_rank(pre_.pre_rank),
          kiriage(pre_.kiriage),
          kyo_pts(pre_.kyo_pts),
          honba_ron(pre_.honba_ron),
          can_rii_eventually(pre_.can_rii_eventually) {}

    HYDRA3_TPU_ALWAYS_INLINE bool stage1() noexcept;
    HYDRA3_TPU_ALWAYS_INLINE bool stage2() noexcept;
    HYDRA3_TPU_ALWAYS_INLINE CandFeatV73Out stage3() noexcept;
};

}  // namespace hydra3::tpu_host::v73_fast
