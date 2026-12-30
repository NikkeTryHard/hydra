#pragma once

namespace hydra3::tpu_ext {
namespace ext_pool_detail {
inline void accumulate_combat_on_kyoku_end(
    const PreStepCombatSnap& pre,
    const mahcu::State& post,
    int act,
    int hero_seat,
    bool sw,
    std::uint32_t& hanchan_flags,
    std::uint64_t cb[kExtCombatSlots]
) noexcept {
    const bool post_term = post.terminated;
    const int post_live_wall = hydra3::tpu_host::vr2_detail::compute_live_wall(post);
    const bool kyoku_end = hydra3::tpu_host::vr2_detail::detect_kyoku_boundary(
        post_term,
        pre.round,
        pre.honba,
        pre.live_wall,
        static_cast<int>(post.round.round),
        static_cast<int>(post.round.honba),
        post_live_wall
    );
    if (!kyoku_end) {
        return;
    }

    const unsigned int hero_bit = 1U << static_cast<unsigned int>(hero_seat & 3);
    const unsigned int cand_mask = sw ? (0xFU ^ hero_bit) : hero_bit;

    unsigned int winner_mask = 0U;
    bool is_tsumo_win = false;
    bool is_ron_settled = false;
    int kyotaku_winner = -1;

    if (act == mahcu::kActionTsumo && post.round.score[pre.actor] > pre.scores[pre.actor]) {
        winner_mask = 1U << static_cast<unsigned int>(pre.actor);
        is_tsumo_win = true;
        kyotaku_winner = pre.actor;
    } else if (act == mahcu::kActionRon || pre.pend_mask != 0U) {
        const unsigned int w_cand = static_cast<unsigned int>(pre.pend_mask) |
            ((act == mahcu::kActionRon) ? (1U << static_cast<unsigned int>(pre.actor)) : 0U);
        bool any_gain = false;
        for (int p = 0; p < 4; ++p) {
            if (((w_cand >> static_cast<unsigned int>(p)) & 1U) != 0U &&
                post.round.score[p] > pre.scores[p]) {
                any_gain = true;
            }
        }
        if (any_gain) {
            winner_mask = w_cand;
            is_ron_settled = true;
            int best_dist = 99;
            for (int p = 0; p < 4; ++p) {
                if (((winner_mask >> static_cast<unsigned int>(p)) & 1U) != 0U &&
                    pre.last_player >= 0 && pre.last_player < 4) {
                    const int dist = (p - pre.last_player + 4) & 3;
                    if (dist < best_dist) {
                        best_dist = dist;
                        kyotaku_winner = p;
                    }
                }
            }
        }
    }

    const int pre_kyotaku_u100 = pre.kyotaku * mahcu::kRiichiBetScore;
    const bool is_oorasu = (pre.round >= 7);
    const bool dealer_extended = !post_term && act != mahcu::kActionKyuushu &&
        static_cast<int>(post.round.round) == pre.round &&
        (static_cast<int>(post.round.dealer) & 3) == pre.dealer;

    for (int p = 0; p < 4; ++p) {
        const unsigned int pbit = 1U << static_cast<unsigned int>(p);
        if ((cand_mask & pbit) == 0U) {
            continue;
        }
        const int pre_rk = eval_rank_4(pre.scores, pre.init_wind, p);
        const int post_rk = eval_rank_4(post.round.score, post.round.init_wind, p);
        ++cb[kCombatKyokus];
        const bool did_riichi = ((pre.riichi_mask & pbit) != 0U);
        if (did_riichi) {
            ++cb[kCombatRiichis];
        }
        const bool is_concealed = ((pre.concealed_mask & pbit) != 0U);
        if (!is_concealed) {
            ++cb[kCombatCalls];
        }
        if (pre_rk == 1 || pre_rk == 2) {
            ++cb[kCombatKyoku2nd3rd];
            if (post_rk == 3) {
                ++cb[kCombatKyoku2nd3rdTo4th];
            }
        }
        if (pre.dealer == p) {
            ++cb[kCombatDealerKyokus];
            if (dealer_extended) {
                ++cb[kCombatDealerExt];
            }
            if (pre_rk == 3) {
                ++cb[kCombatDealer4thKyokus];
                if (dealer_extended) {
                    ++cb[kCombatDealer4thExt];
                }
            }
        }
        if ((winner_mask & pbit) != 0U) {
            ++cb[kCombatWins];
            if (is_tsumo_win) {
                ++cb[kCombatTsumos];
            }
            if (!did_riichi && is_concealed) {
                ++cb[kCombatDamaWins];
            }
            int gain_u100 = post.round.score[p] - pre.scores[p];
            if (p == kyotaku_winner) {
                gain_u100 -= pre_kyotaku_u100;
            }
            if (gain_u100 > 0) {
                cb[kCombatWinPtsSum] += static_cast<std::uint64_t>(gain_u100) * 100ULL;
            }
            if (is_oorasu && pre_rk == 3) {
                ++cb[kCombatOorasu4thWins];
                if (post_term && post_rk == 3) {
                    ++cb[kCombatCertBottomWins];
                }
            }
            if (pre_rk > 0) {
                ++cb[kCombatNon1stWins];
                const bool no_improve = (post_rk >= pre_rk);
                if (no_improve) {
                    ++cb[kCombatWinNoRankImprove];
                }
                if (is_oorasu) {
                    ++cb[kCombatOorasuNon1stWins];
                    if (no_improve) {
                        ++cb[kCombatOorasuWinNoRankImprove];
                    }
                }
            }
        }
        if (is_ron_settled && p == pre.last_player && post.round.score[p] < pre.scores[p]) {
            ++cb[kCombatDealins];
            cb[kCombatDealinPtsSum] +=
                static_cast<std::uint64_t>(pre.scores[p] - post.round.score[p]) * 100ULL;
            if (post_rk > pre_rk) {
                ++cb[kCombatDealinRankDrop];
                if (pre_rk < 3 && post_rk == 3) {
                    ++cb[kCombatDealinDropTo4th];
                }
            }
        }
    }

    std::uint32_t hf = hanchan_flags;
    if (!post_term) {
        if (post.round.round == 4 && (hf & kExtHfSeenS1) == 0U) {
            hf |= kExtHfSeenS1;
            for (int p = 0; p < 4; ++p) {
                const int rk = eval_rank_4(post.round.score, post.round.init_wind, p);
                if (rk == 1) {
                    hf |= (std::uint32_t{1U} << static_cast<unsigned int>(p));
                } else if (rk == 2) {
                    hf |= (std::uint32_t{1U} << static_cast<unsigned int>(16 + p));
                }
            }
        }
        if (post.round.round == 7 && (hf & kExtHfSeenS4) == 0U) {
            hf |= kExtHfSeenS4;
            for (int p = 0; p < 4; ++p) {
                const int rk = eval_rank_4(post.round.score, post.round.init_wind, p);
                if (rk == 3) {
                    hf |= (std::uint32_t{1U} << static_cast<unsigned int>(8 + p));
                } else if (rk == 1 || rk == 2) {
                    hf |= (std::uint32_t{1U} << static_cast<unsigned int>(20 + p));
                }
            }
        }
        hanchan_flags = hf;
    } else {
        for (int p = 0; p < 4; ++p) {
            if (((cand_mask >> static_cast<unsigned int>(p)) & 1U) == 0U) {
                continue;
            }
            const bool was_s1_2nd =
                ((hf & (std::uint32_t{1U} << static_cast<unsigned int>(p))) != 0U);
            const bool was_s1_3rd =
                ((hf & (std::uint32_t{1U} << static_cast<unsigned int>(16 + p))) != 0U);
            const bool was_s4_4th =
                ((hf & (std::uint32_t{1U} << static_cast<unsigned int>(8 + p))) != 0U);
            const bool was_s4_2nd3rd =
                ((hf & (std::uint32_t{1U} << static_cast<unsigned int>(20 + p))) != 0U);
            if (was_s1_2nd || was_s1_3rd || was_s4_4th || was_s4_2nd3rd) {
                const int post_rk = eval_rank_4(post.round.score, post.round.init_wind, p);
                if (was_s1_2nd) {
                    ++cb[kCombatS1_2nd];
                    if (post_rk == 3) {
                        ++cb[kCombatS1_2ndTo4th];
                    }
                }
                if (was_s1_3rd) {
                    ++cb[kCombatS1_3rd];
                    if (post_rk == 3) {
                        ++cb[kCombatS1_3rdTo4th];
                    }
                }
                if (was_s4_4th) {
                    ++cb[kCombatS4_4th];
                    if (post_rk < 3) {
                        ++cb[kCombatS4_4thEscape];
                    }
                }
                if (was_s4_2nd3rd) {
                    ++cb[kCombatS4_2nd3rd];
                    if (post_rk == 3) {
                        ++cb[kCombatS4_2nd3rdTo4th];
                    }
                }
            }
        }
    }
}
}  // namespace ext_pool_detail
}  // namespace hydra3::tpu_ext
