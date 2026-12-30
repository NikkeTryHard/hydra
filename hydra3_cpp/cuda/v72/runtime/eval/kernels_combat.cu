#include "v72_eval_detail.cuh"

namespace hydra3::v72 {

// Zero-spill post-step combat & Oorasu telemetry accumulator (STACK: 0).
// Early-exits on ~98% of ticks where no kyoku ends; updates global U64 counters on kyoku/hanchan
// boundaries only (zero per-tick D2H, exact double-ron/riichi/fuuro/dama/Oorasu accounting).
__global__ void __launch_bounds__(256, 4) v72_eval_record_combat_kernel(EvalCombatArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.active_games || a.latched_done[g] != 0U) {
        return;
    }
    const mahcu::LaneRolloutMeta& mp = a.pre_meta[g];
    if (mp.done != 0U) {
        return;
    }
    const mahcu::fast::ColdMeta& cm = a.post_cold[g];
    const U32 rpack =
        a.post_hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kRoundPack)];
    const bool post_term = (((rpack >> 28U) & 1U) != 0U) || (((rpack >> 29U) & 1U) != 0U);
    const int next_ix = static_cast<int>(static_cast<std::int8_t>(rpack & 0xFFU));
    const int last_ix = static_cast<int>(static_cast<std::int8_t>((rpack >> 8U) & 0xFFU));
    const int lw_raw = next_ix - last_ix + 1;
    const int post_live_wall = (lw_raw < 0) ? 0 : ((lw_raw > 70) ? 70 : lw_raw);
    const bool kyoku_end = post_term || (cm.round != mp.round) || (cm.honba != mp.honba) ||
        (post_live_wall > static_cast<int>(mp.live_wall));
    if (!kyoku_end) {
        return;
    }

    const int hero_seat = g & 3;
    const bool sw = (a.lane_swap != nullptr) ? (a.lane_swap[g] != 0U) : (a.swap_seats != 0);
    const U32 hero_bit = 1U << static_cast<unsigned int>(hero_seat);
    const U32 cand_mask = sw ? (0xFU ^ hero_bit) : hero_bit;
    // Accumulate 1v3 (dir 0) and 3v1 (dir 1) combat counters separately so --bidirectional never
    // pools 3 hero seats of 3v1 self-play with 1 hero seat of 1v3 (75% self-play bias!).
    unsigned long long* const cb = a.combat_out + (sw ? kEvalCombatSlots : 0);

    const int actor = static_cast<int>(mp.current_player) & 3;
    const int act = a.merged_act[g];
    const uint2 pf = a.pre_flags[g];
    const U32 pre_pend = (pf.y >> 4U) & 0xFU;
    const int pre_last = static_cast<int>((pf.y >> 12U) & 7U) - 1;

    U32 winner_mask = 0U;
    bool is_tsumo_win = false;
    bool is_ron_settled = false;
    int kyotaku_winner = -1;
    if (act == mahcu::kActionTsumo && cm.score[actor] > mp.scores[actor]) {
        winner_mask = 1U << static_cast<unsigned int>(actor);
        is_tsumo_win = true;
        kyotaku_winner = actor;
    } else if (act == mahcu::kActionRon || pre_pend != 0U) {
        const U32 w_cand =
            pre_pend | ((act == mahcu::kActionRon) ? (1U << static_cast<unsigned int>(actor)) : 0U);
        bool any_gain = false;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (((w_cand >> static_cast<unsigned int>(p)) & 1U) != 0U &&
                cm.score[p] > mp.scores[p]) {
                any_gain = true;
            }
        }
        if (any_gain) {
            winner_mask = w_cand;
            is_ron_settled = true;
            int best_dist = 99;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (((winner_mask >> static_cast<unsigned int>(p)) & 1U) != 0U && pre_last >= 0 &&
                    pre_last < 4) {
                    const int dist = (p - pre_last + 4) & 3;
                    if (dist < best_dist) {
                        best_dist = dist;
                        kyotaku_winner = p;
                    }
                }
            }
        }
    }

    const int pre_kyotaku_u100 = static_cast<int>(mp.kyotaku) * mahcu::kRiichiBetScore;
    const bool is_oorasu = (mp.round >= 7);

#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (((cand_mask >> static_cast<unsigned int>(p)) & 1U) == 0U) {
            continue;
        }
        atomicAdd(&cb[kCombatKyokus], 1ULL);
        // Special abortive draws end one tick later on kActionKyuushu, after accept_riichi() has
        // already updated riichi[p] (4-Riichi / 4-Kan) or skipped it (Triple-Ron), and Riichi
        // requires >= 4 live draws (never haitei). Thus pre-step riichi[p] is exact on kyoku end.
        const bool did_riichi = (((pf.x >> static_cast<unsigned int>(p)) & 1U) != 0U);
        if (did_riichi) {
            atomicAdd(&cb[kCombatRiichis], 1ULL);
        }
        const bool is_concealed = (((pf.x >> static_cast<unsigned int>(24 + p)) & 1U) != 0U);
        if (!is_concealed) {
            atomicAdd(&cb[kCombatCalls], 1ULL);
        }
        if (((winner_mask >> static_cast<unsigned int>(p)) & 1U) != 0U) {
            atomicAdd(&cb[kCombatWins], 1ULL);
            if (is_tsumo_win) {
                atomicAdd(&cb[kCombatTsumos], 1ULL);
            }
            if (!did_riichi && is_concealed) {
                atomicAdd(&cb[kCombatDamaWins], 1ULL);
            }
            int gain_u100 = cm.score[p] - mp.scores[p];
            if (p == kyotaku_winner) {
                gain_u100 -= pre_kyotaku_u100;
            }
            if (gain_u100 > 0) {
                atomicAdd(
                    &cb[kCombatWinPtsSum],
                    static_cast<unsigned long long>(gain_u100) * 100ULL
                );
            }
            if (is_oorasu && eval_rank_of_meta(mp, p) == 3) {
                atomicAdd(&cb[kCombatOorasu4thWins], 1ULL);
                if (post_term && eval_rank_of_cold(cm, p) == 3) {
                    atomicAdd(&cb[kCombatCertBottomWins], 1ULL);
                }
            }
        }
        if (is_ron_settled && p == pre_last && cm.score[p] < mp.scores[p]) {
            atomicAdd(&cb[kCombatDealins], 1ULL);
            atomicAdd(
                &cb[kCombatDealinPtsSum],
                static_cast<unsigned long long>(mp.scores[p] - cm.score[p]) * 100ULL
            );
        }
    }

    if (a.lane_hanchan_flags != nullptr) {
        std::uint16_t hf = a.lane_hanchan_flags[g];
        if (!post_term) {
            if (cm.round == 4 && (hf & kHfSeenS1) == 0U) {
                hf = static_cast<std::uint16_t>(hf | kHfSeenS1);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    if (eval_rank_of_cold(cm, p) == 1) {
                        hf = static_cast<std::uint16_t>(hf | (1U << static_cast<unsigned int>(p)));
                    }
                }
            }
            if (cm.round == 7 && (hf & kHfSeenS4) == 0U) {
                hf = static_cast<std::uint16_t>(hf | kHfSeenS4);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    if (eval_rank_of_cold(cm, p) == 3) {
                        hf = static_cast<std::uint16_t>(
                            hf | (1U << static_cast<unsigned int>(8 + p))
                        );
                    }
                }
            }
            a.lane_hanchan_flags[g] = hf;
        } else {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (((cand_mask >> static_cast<unsigned int>(p)) & 1U) == 0U) {
                    continue;
                }
                const bool was_s1_2nd = ((hf & (1U << static_cast<unsigned int>(p))) != 0U);
                const bool was_s4_4th = ((hf & (1U << static_cast<unsigned int>(8 + p))) != 0U);
                if (was_s1_2nd || was_s4_4th) {
                    const int post_rk = eval_rank_of_cold(cm, p);
                    if (was_s1_2nd) {
                        atomicAdd(&cb[kCombatS1_2nd], 1ULL);
                        if (post_rk == 3) {
                            atomicAdd(&cb[kCombatS1_2ndTo4th], 1ULL);
                        }
                    }
                    if (was_s4_4th) {
                        atomicAdd(&cb[kCombatS4_4th], 1ULL);
                        if (post_rk < 3) {
                            atomicAdd(&cb[kCombatS4_4thEscape], 1ULL);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace hydra3::v72
