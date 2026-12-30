#pragma once

#include "fast_priv_extra.hpp"

namespace hydra3::tpu_host {
namespace belief_detail {

struct FastDealInGameCtx {
    const H3Grp2Mlp* vgrp = nullptr;
    const float* pf = nullptr;
    AgariCertRuleParams cr_g{};
    u8 iw[4] = {};
    float bu_g = 0.0F;
    bool do_ron_u = false;
};

struct FastDealInAccum {
    int* hits_34 = nullptr;
    float* pts_34 = nullptr;
    float* du_34 = nullptr;
    float* up_34 = nullptr;
    float* dur_3 = nullptr;
};

// Bit-exact zero-copy SWAR DealIn evaluator (skips State copy, full deck
// rewrite, and encode_priv_extra_v72; computes world ura-dora on stack only
// when a live Riichi wait scores).
inline u64 eval_world_dealin_swar(
    const Tables& tables,
    const RuleConfig& rules,
    const State& root,
    const FastPrivExtraRootCtx& ctx,
    const FastDealInGameCtx& gctx,
    const u8* w4x37,
    u64 wseed,
    const FastDealInAccum& acc
) noexcept {
    i8 h37[3][kTileTypesWithRed];
    u64 wmask[3] = {};
    bool opp_live[3] = {};
    bool any_live = false;
    bool need_ura = false;
    for (int o = 0; o < 3; ++o) {
        const u8* src = w4x37 + static_cast<std::size_t>(o) * 37U;
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            h37[o][t] = static_cast<i8>(src[t]);
        }
        u64 wm = 0ULL;
        u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
        int tot = 0;
        const bool packed = swar::pack_hand37(h37[o], hm, hp, hs, hz, tot);
        const bool plausibly_13 = (tot == 1 || tot == 4 || tot == 7 || tot == 10 || tot == 13);
        if (tables.hand_bits != nullptr && tables.suit_flags != nullptr && packed && plausibly_13 &&
            !swar::fast_kokushi_candidate(hm, hp, hs)) {
            wm = swar::fast_can_win_mask(tables, hm, hp, hs, hz);
        } else {
            bool cw[kTileTypes] = {};
            hand_can_win_all(tables, h37[o], cw);
            for (int f = 0; f < kTileTypes; ++f) {
                if (cw[f]) {
                    wm |= 1ULL << static_cast<u32>(f);
                }
            }
        }
        wmask[o] = wm;
        if (wm == 0ULL) {
            continue;
        }
        bool fur = ((wm & ctx.opp_base_fur_mask[o]) != 0ULL);
        if (!fur && ctx.has_claim_fur_check[o] &&
            ((wm >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL) {
            bool ank_ok = true;
            if (ctx.claim_is_ankan) {
                u8 h34_u8[34];
                fold34(src, h34_u8);
                ank_ok = rules.enable_kokushi_ankan_chankan && ctx.opp_mc[o] == 0 &&
                    ((kokushi_mask(h34_u8) >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL;
            }
            if (ank_ok) {
                if (!ctx.claim_ron_open[o]) {
                    fur = true;
                } else if (!ctx.claim_auto_yaku) {
                    const int op = (ctx.hero + 1 + o) & 3;
                    const YakuValue yv = eval_seat_yaku(
                        tables,
                        rules,
                        root,
                        op,
                        h37[o],
                        ctx.claim_tgt,
                        true,
                        ctx.root_omote_dora
                    );
                    if (!yv.has_yaku) {
                        fur = true;
                    }
                }
            }
        }
        if (!fur) {
            opp_live[o] = true;
            any_live = true;
            if (ctx.opp_riichi_eff[o]) {
                need_ura = true;
            }
        }
    }
    if (!any_live) {
        return 0ULL;
    }

    const int hero = ctx.hero;
    if (!gctx.do_ron_u) {
        u64 rm_any = 0ULL;
        for (int o = 0; o < 3; ++o) {
            if (!opp_live[o]) {
                continue;
            }
            const int op = (hero + 1 + o) & 3;
            for (u64 wm = wmask[o] & ~rm_any; wm != 0ULL; wm &= wm - 1ULL) {
                const int t = std::countr_zero(wm);
                if (!ctx.is_houtei && !ctx.opp_riichi_eff[o]) {
                    const YakuValue yv = eval_seat_yaku(
                        tables,
                        rules,
                        root,
                        op,
                        h37[o],
                        t,
                        true,
                        ctx.root_omote_dora
                    );
                    if (!yv.has_yaku) {
                        continue;
                    }
                }
                rm_any |= 1ULL << static_cast<u32>(t);
            }
        }
        if (acc.hits_34 != nullptr) {
            for (u64 m = rm_any; m != 0ULL; m &= m - 1ULL) {
                ++acc.hits_34[std::countr_zero(m)];
            }
        }
        return rm_any;
    }

    i8 dora_riichi[kTileTypes];
    if (need_ura) {
        std::memcpy(dora_riichi, ctx.root_omote_dora, kTileTypes);
        if (rules.enable_ura_dora) {
            i8 deck_sl[kPhysicalTiles];
            const u8* wbag = w4x37 + 111U;
            int wr = 0;
            const int n_sl = std::clamp(ctx.n_sl, 0, kPhysicalTiles);
            for (int t = 0; t < kTileTypesWithRed && wr < n_sl; ++t) {
                const int cnt = std::min(static_cast<int>(wbag[t]), n_sl - wr);
                for (int j = 0; j < cnt; ++j) {
                    deck_sl[wr + j] = static_cast<i8>(t);
                }
                wr += cnt;
            }
            if (wr == n_sl) {
                WallRng rng = wall_rng_init(wseed, 0U);
                for (int i = wr - 1; i > 0; --i) {
                    std::swap(deck_sl[i], deck_sl[rng_below(rng, static_cast<u32>(i + 1))]);
                }
                for (int i = 0; i < ctx.n_ind; ++i) {
                    const int pos = ctx.ura_slot_pos[i];
                    if (pos < 0 || pos >= wr) {
                        continue;
                    }
                    const int ura_t = static_cast<int>(deck_sl[pos]);
                    if (ura_t >= 0 && ura_t < kTileTypesWithRed) {
                        dora_riichi[dora_of_indicator(to_tile_type(ura_t))] += 1;
                    }
                }
            }
        }
    }

    const int dlr = root.round.dealer & 3;
    const int rnd = root.round.round;
    const int hb = root.round.honba;
    const int kyo = root.round.kyotaku;
    u64 rm[3] = {};
    u64 yak_m[3] = {};
    i32 p100[3][34] = {};
    i32 p100r[3][3] = {};
    i32 yak_fan[3][34] = {};
    for (int o = 0; o < 3; ++o) {
        if (!opp_live[o]) {
            continue;
        }
        const int op = (hero + 1 + o) & 3;
        const bool rii = ctx.opp_riichi_eff[o];
        const bool dr = root.players.double_riichi[op];
        const bool ipp = root.players.ippatsu[op] && rii;
        const bool op_dlr = (op == dlr);
        const i8* dora = rii ? dora_riichi : ctx.root_omote_dora;
        for (u64 wm = wmask[o]; wm != 0ULL; wm &= wm - 1ULL) {
            const int t = std::countr_zero(wm);
            const YakuValue yv =
                eval_seat_yaku(tables, rules, root, op, h37[o], t, true, dora, rii);
            if (!yv.has_yaku && !ctx.is_houtei) {
                continue;
            }
            const bool yak = (yv.has_yaku && yv.fu == 0);
            const i32 fu = yak ? 0 : ((yv.fu > 0) ? yv.fu : 30);
            const i32 fan = yv.fan + (yak ? 0 : (ipp + dr + (ctx.is_houtei ? 1 : 0)));
            p100[o][t] = win_score(yaku_score(fan, fu, rules.enable_kiriage_mangan), op_dlr);
            rm[o] |= 1ULL << static_cast<u32>(t);
            if (yak) {
                yak_m[o] |= 1ULL << static_cast<u32>(t);
                yak_fan[o][t] = fan;
            }
            if (const int sr = red_suit(t); sr >= 0) {
                const i32 fr = yak ? fan : (fan + (rules.use_red_fives ? 1 : 0));
                p100r[o][sr] = win_score(yaku_score(fr, fu, rules.enable_kiriage_mangan), op_dlr);
            }
        }
    }

    const u64 any_rm = rm[0] | rm[1] | rm[2];
    if (any_rm == 0ULL) {
        return 0ULL;
    }

    auto eval_ron = [&](int t, bool red5, int sr, float& paid, float& u_post) {
        const u64 bit = 1ULL << static_cast<u32>(t);
        const int nw = ((rm[0] & bit) != 0ULL) + ((rm[1] & bit) != 0ULL) + ((rm[2] & bit) != 0ULL);
        i32 sc[4];
        for (int p = 0; p < 4; ++p) {
            sc[p] = root.round.score[p] * 100;
        }
        if (nw >= 3 && rules.allow_double_ron && rules.enable_special_abortive_draw &&
            rules.enable_triple_ron_abort) {
            paid = 0.0F;
            u_post = gctx.vgrp->eval_mlp_only(sc, gctx.iw, rnd, hb + 1, kyo, gctx.pf, gctx.cr_g)
                         .util[hero];
            return;
        }
        bool first = true;
        bool dw = false;
        int tot = 0;
        for (int o = 0; o < 3; ++o) {
            if ((rm[o] & bit) == 0ULL) {
                continue;
            }
            const int op = (hero + 1 + o) & 3;
            const int score_pts = (red5 && sr >= 0 ? p100r[o][sr] : p100[o][t]) * 100;
            const int hb_pts = (first || rules.multi_ron_all_honba) ? hb * 300 : 0;
            const int kyo_pts = first ? kyo * 1000 : 0;
            const bool is_yak = ((yak_m[o] & bit) != 0ULL);
            tot += apply_analytical_ron_payment(
                root,
                rules,
                op,
                hero,
                dlr,
                score_pts,
                hb_pts,
                kyo_pts,
                is_yak,
                is_yak ? yak_fan[o][t] : 0,
                sc
            );
            dw = dw || (op == dlr);
            first = false;
            if (!rules.allow_double_ron) {
                break;
            }
        }
        paid = static_cast<float>(tot);
        u_post = gctx.vgrp
                     ->eval_post_kyoku(
                         sc,
                         gctx.iw,
                         dlr,
                         rnd,
                         dw,
                         dw ? (hb + 1) : 0,
                         0,
                         gctx.pf,
                         gctx.cr_g
                     )
                     .util[hero];
    };

    const bool accum_mode = (acc.hits_34 != nullptr);
    for (u64 m = any_rm; m != 0ULL; m &= m - 1ULL) {
        const int t = std::countr_zero(m);
        float paid = 0.0F, up = 0.0F;
        eval_ron(t, false, -1, paid, up);
        if (accum_mode) {
            ++acc.hits_34[t];
            acc.pts_34[t] += paid;
            acc.up_34[t] += up;
            acc.du_34[t] += (up - gctx.bu_g);
        } else {
            acc.pts_34[t] = paid;
            acc.up_34[t] = up;
            acc.du_34[t] = up - gctx.bu_g;
        }
        if (const int sr = red_suit(t); sr >= 0) {
            float pr = 0.0F, upr = 0.0F;
            eval_ron(t, true, sr, pr, upr);
            if (accum_mode) {
                acc.dur_3[sr] += (upr - gctx.bu_g);
            } else {
                acc.dur_3[sr] = upr - gctx.bu_g;
            }
        }
    }
    return any_rm;
}

}  // namespace belief_detail
}  // namespace hydra3::tpu_host
