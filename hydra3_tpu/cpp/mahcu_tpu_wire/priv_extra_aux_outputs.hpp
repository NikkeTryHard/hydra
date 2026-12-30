#pragma once

#include "priv_extra_v72_work.hpp"

namespace hydra3::tpu_host {

HYDRA3_TPU_ALWAYS_INLINE void EncodePrivExtraV72Work::stage2() noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    if (out_b1_cd1_4x37 != nullptr) {
        u8 opp_red_mask[3] = {};
        u8 hero_red_mask = 0U;
        if (use_red) {
            for (int o = 0; o < 3; ++o) {
                const i8* hr = state.players.hand_with_red[op_seat[o]];
                opp_red_mask[o] = static_cast<u8>(
                    (hr[34] > 0 ? 1U : 0U) | (hr[35] > 0 ? 2U : 0U) | (hr[36] > 0 ? 4U : 0U)
                );
            }
            const i8* hhr = state.players.hand_with_red[actor];
            hero_red_mask = static_cast<u8>(
                (hhr[34] > 0 ? 1U : 0U) | (hhr[35] > 0 ? 2U : 0U) | (hhr[36] > 0 ? 4U : 0U)
            );
        }
        u8 pub_cnt[kTileTypes] = {};
        u8 pub_red_mask = 0U;
        for (int i = 0; i < kMaxDoraIndicators; ++i) {
            const int ind = static_cast<int>(state.round.dora_indicators[i]);
            if (ind >= 0 && ind < kTileTypes) {
                ++pub_cnt[ind];
            } else if (ind >= kTileTypes && ind < kTileTypesWithRed) {
                const int r = ind - kTileTypes;
                ++pub_cnt[4 + r * 9];
                if (use_red) {
                    pub_red_mask |= static_cast<u8>(1U << static_cast<u32>(r));
                }
            }
        }
        for (int p = 0; p < kPlayers; ++p) {
            const int dcnt = static_cast<int>(state.players.discard_counts[p]);
            const int dlim = (dcnt < kMaxRiverTiles) ? dcnt : kMaxRiverTiles;
            const u16* rv_p = state.players.river[p];
            for (int s = 0; s < dlim; ++s) {
                const u16 e = rv_p[s];
                if (e != kEmptyRiver && (e & kRiverGrayBit) == 0U) {
                    const int t = static_cast<int>(e & kRiverTileMask);
                    if (t < kTileTypes) {
                        ++pub_cnt[t];
                    } else if (t < kTileTypesWithRed) {
                        const int r = t - kTileTypes;
                        ++pub_cnt[4 + r * 9];
                        if (use_red) {
                            pub_red_mask |= static_cast<u8>(1U << static_cast<u32>(r));
                        }
                    }
                }
            }
            for_each_river_overflow_discard(state, p, [&](int t, bool claimed) {
                if (claimed) {
                    return;
                }
                if (t < kTileTypes) {
                    ++pub_cnt[t];
                } else if (t < kTileTypesWithRed) {
                    const int r = t - kTileTypes;
                    ++pub_cnt[4 + r * 9];
                    if (use_red) {
                        pub_red_mask |= static_cast<u8>(1U << static_cast<u32>(r));
                    }
                }
            });
            const int mc = static_cast<int>(state.players.meld_counts[p]);
            if (mc > 0) {
                const int mlim = (mc < kMaxMelds) ? mc : kMaxMelds;
                for (int m = 0; m < mlim; ++m) {
                    const u16 mw = state.players.melds[p][m];
                    if (meld_is_empty(mw)) {
                        continue;
                    }
                    const int tf = meld_target_type(mw);
                    if (meld_is_chi(mw)) {
                        const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                        ++pub_cnt[lo];
                        ++pub_cnt[lo + 1];
                        ++pub_cnt[lo + 2];
                    } else {
                        pub_cnt[tf] = static_cast<u8>(pub_cnt[tf] + (meld_is_kan(mw) ? 4U : 3U));
                    }
                    if (use_red && meld_contains_red(mw) && tf < 27) {
                        pub_red_mask |= static_cast<u8>(
                            1U << static_cast<u32>(kGroupOf34[static_cast<std::size_t>(tf)])
                        );
                    }
                }
            }
        }
        const u8 unseen_red_mask = use_red ? static_cast<u8>(
                                                 7U &
                                                 ~(hero_red_mask | pub_red_mask | opp_red_mask[0] |
                                                   opp_red_mask[1] | opp_red_mask[2])
                                             )
                                           : 0U;
        for (int o = 0; o < 3; ++o) {
            u8* dst = out_b1_cd1_4x37 + static_cast<std::size_t>(o) * 37U;
            std::memcpy(dst, state.players.hand[op_seat[o]], kTileTypes);
            const u8 om = opp_red_mask[o];
            if (om != 0U) {
                if ((om & 1U) != 0U && dst[4] > 0U) {
                    --dst[4];
                }
                if ((om & 2U) != 0U && dst[13] > 0U) {
                    --dst[13];
                }
                if ((om & 4U) != 0U && dst[22] > 0U) {
                    --dst[22];
                }
            }
            dst[34] = (om & 1U) ? 1U : 0U;
            dst[35] = (om & 2U) ? 1U : 0U;
            dst[36] = (om & 4U) ? 1U : 0U;
        }
        u8* dst_w = out_b1_cd1_4x37 + 3U * 37U;
        const i8* h0 = state.players.hand[0];
        const i8* h1 = state.players.hand[1];
        const i8* h2 = state.players.hand[2];
        const i8* h3 = state.players.hand[3];
        for (int f = 0; f < kTileTypes; ++f) {
            const int sum_h = static_cast<int>(h0[f]) + static_cast<int>(h1[f]) +
                static_cast<int>(h2[f]) + static_cast<int>(h3[f]);
            const int rem = 4 - sum_h - static_cast<int>(pub_cnt[f]);
            dst_w[f] = static_cast<u8>(rem > 0 ? rem : 0);
        }
        if (unseen_red_mask != 0U) {
            if ((unseen_red_mask & 1U) != 0U && dst_w[4] > 0U) {
                --dst_w[4];
            }
            if ((unseen_red_mask & 2U) != 0U && dst_w[13] > 0U) {
                --dst_w[13];
            }
            if ((unseen_red_mask & 4U) != 0U && dst_w[22] > 0U) {
                --dst_w[22];
            }
        }
        dst_w[34] = (unseen_red_mask & 1U) ? 1U : 0U;
        dst_w[35] = (unseen_red_mask & 2U) ? 1U : 0U;
        dst_w[36] = (unseen_red_mask & 4U) ? 1U : 0U;
    }

    if (out_b2_wait3 != nullptr) {
        out_b2_wait3[0] = opp_waits[0];
        out_b2_wait3[1] = opp_waits[1];
        out_b2_wait3[2] = opp_waits[2];
    }
    if (out_b2_danger3 != nullptr) {
        const int prev_wind = (static_cast<int>(state.round.round) / 4) % 4;
        const bool is_haitei = (wall_rem == 0);
        const bool sdy = (rules_opt != nullptr) && rules_opt->enable_single_double_yakuman;
        for (int o = 0; o < 3; ++o) {
            const int op = op_seat[o];
            const u64 cw = opp_waits[o];
            if (cw == 0ULL || opp_fur_arr[o]) {
                out_b2_danger3[o] = 0ULL;
                continue;
            }
            if (state.players.riichi[op] || is_haitei) {
                out_b2_danger3[o] = cw;
                continue;
            }
            u64 danger = 0ULL;
            u64 rest = cw & kMask34;
            const int nm = static_cast<int>(state.players.meld_counts[op]);
            const int sw = static_cast<int>(state.round.seat_wind[op]);
            while (rest != 0ULL) {
                const int t = std::countr_zero(rest);
                rest &= rest - 1ULL;
                const YakuValue yv = yaku_evaluate(
                    tables,
                    state.players.hand_with_red[op],
                    state.players.melds[op],
                    nm,
                    t,
                    false,
                    true,
                    prev_wind,
                    sw,
                    dora_i8,
                    use_red,
                    nullptr,
                    sdy
                );
                if (yv.has_yaku) {
                    danger |= 1ULL << static_cast<u32>(t);
                }
            }
            out_b2_danger3[o] = danger;
        }
    }
}

}  // namespace hydra3::tpu_host
