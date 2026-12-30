#pragma once

#include <cstdint>

#include "mahcu/action.hpp"
#include "mahcu/agari_order_certified.hpp"
#include "mahcu/common.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/v72_wire_features_v2.hpp"
#include "mahcu/wire_v72_features/api_types.hpp"
#include "mahcu/wire_v72_features/stage2b_detail.hpp"
#include "mahcu/wire_v73/dama_riichi_ev.hpp"
#include "mahcu/wire_v73/types_and_detail.hpp"
#include "mahcu/wire_v73/yaku_dist16.hpp"
#include "mahcu/wire_v73/yaku_readiness.hpp"

namespace mahcu {

struct CandFeatEvalContext {
    const Tables* tables;
    const CandFeatV73Ctx* ctx;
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
    const ShantenOutV71* sh;
    const DamaRiichiEvV73Out* disc_ev_by_face;
    const YakuDist16V73* post_disc_dist_by_face;
    const u8* post_disc_dist_valid;
    int hero;
    int dlr;
    bool hero_is_dlr;
    std::uint32_t iw_pack;
    int pre_rank;
    bool kiriage;
    std::int32_t kyo_pts;
    std::int32_t honba_ron;
    bool can_rii_eventually;

    MAHCU_HD CandFeatEvalContext(
        const Tables& t,
        const CandFeatV73Ctx& c,
        int action,
        int kind,
        int pri_face,
        int pri_red,
        i8* hand37,
        const u16* cur_meld_words,
        u16* meld_words,
        const int* live_counts,
        const i8* omote,
        const float* danger,
        const ShantenOutV71& shanten,
        const DamaRiichiEvV73Out* disc_ev,
        const YakuDist16V73* post_disc_dist,
        const u8* post_disc_valid
    ) noexcept
        : tables(&t),
          ctx(&c),
          action_id(action),
          desc_kind(kind),
          desc_pri_face(pri_face),
          desc_pri_red(pri_red),
          hand37_scratch(hand37),
          cur_melds(cur_meld_words),
          melds_scratch(meld_words),
          live_cnt(live_counts),
          omote_dora(omote),
          max_danger_1meld_34(danger),
          sh(&shanten),
          disc_ev_by_face(disc_ev),
          post_disc_dist_by_face(post_disc_dist),
          post_disc_dist_valid(post_disc_valid),
          hero(c.sctx.actor & 3),
          dlr(c.sctx.dealer & 3),
          hero_is_dlr((hero) == dlr),
          iw_pack(agari_pack_init_wind(c.sctx.init_wind)),
          pre_rank(agari_compute_rank(
              c.sctx.scores_pts[0],
              c.sctx.scores_pts[1],
              c.sctx.scores_pts[2],
              c.sctx.scores_pts[3],
              iw_pack,
              hero
          )),
          kiriage(c.sctx.cert_rules.kiriage_mangan),
          kyo_pts(static_cast<std::int32_t>(c.sctx.kyotaku) * 1000),
          honba_ron(static_cast<std::int32_t>(c.sctx.honba) * 300),
          can_rii_eventually(
              (c.sctx.live_wall >= kMinLiveDrawsForRiichi && c.sctx.scores_pts[hero] >= 1000)
          ) {}
};

MAHCU_HD MAHCU_V73_INLINE float cand_feat_safety_of(
    const CandFeatEvalContext& ec,
    int df
) noexcept {
    if (df < 0 || df >= kTileTypes || ec.max_danger_1meld_34 == nullptr) {
        return 1.0F;
    }
    return v72_clamp_f32(1.0F - ec.max_danger_1meld_34[df], 0.0F, 1.0F);
}

MAHCU_HD MAHCU_V73_INLINE float cand_feat_est_rank_swing(
    const CandFeatEvalContext& ec,
    int bp,
    bool pay_riichi_stick
) noexcept {
    if (bp <= 0) {
        return 0.0F;
    }
    const std::int32_t dep = pay_riichi_stick ? 1000 : 0;
    const CandFeatV73Ctx& ctx = *ec.ctx;
    return v72_clamp_f32(
        stage2b_detail::ron_avg_rank_gain(
            ctx.sctx.scores_pts[0] - ((ec.hero == 0) ? dep : 0),
            ctx.sctx.scores_pts[1] - ((ec.hero == 1) ? dep : 0),
            ctx.sctx.scores_pts[2] - ((ec.hero == 2) ? dep : 0),
            ctx.sctx.scores_pts[3] - ((ec.hero == 3) ? dep : 0),
            ec.iw_pack,
            ec.hero,
            ec.hero_is_dlr,
            ec.pre_rank,
            bp,
            ec.honba_ron,
            ec.kyo_pts + dep
        ),
        -1.0F,
        1.0F
    );
}

}  // namespace mahcu
