#pragma once

#include "pool_access.hpp"

namespace hydra3::tpu_host {

inline int BeliefSearchPool::step_wave(
    int slot,
    const i32* actions,
    bool actions_are_cand_idx,
    const float payoff[4],
    bool skip_hero_turn,
    bool auto_step_forced
) {
    auto& bk = slot_bank(slot);
    if (bk.compact_mode) {
        throw std::logic_error(
            "BeliefSearchPool::step_wave: incompatible with "
            "compacted slot; reload wave first"
        );
    }
    if (!actions) {
        throw std::invalid_argument("BeliefSearchPool::step_wave: null actions");
    }
    const float* pf = payoff ? payoff : kDefaultPayoffPl120;
    int n_work = 0;
    int n_kept = 0;
    const int n_lanes = bk.n_lanes;
    int* wg = bk.work_gids.data();
    const u8* act_p = bk.active.ptr;
    if (skip_hero_turn) {
        const i32* actor_p = bk.actor_seat.ptr;
        const i32* root_p = bk.root_seat.ptr;
        for (int lane = 0; lane < n_lanes; ++lane) {
            if (act_p[lane] == 0U) {
                continue;
            }
            if (actor_p[lane] == root_p[lane]) {
                ++n_kept;
            } else {
                wg[n_work++] = lane;
            }
        }
    } else {
        const i32* mp_p = bk.max_ply.ptr;
        const i32* pd_p = bk.ply_done.ptr;
        for (int lane = 0; lane < n_lanes; ++lane) {
            if (act_p[lane] == 0U) {
                continue;
            }
            if (mp_p[lane] > 0 && pd_p[lane] >= mp_p[lane]) {
                ++n_kept;
            } else {
                wg[n_work++] = lane;
            }
        }
    }
    if (n_work == 0) {
        bk.n_active = n_kept;
        return bk.n_active;
    }
    std::atomic<int> act_cnt{0};
    auto run_range = [&](int lo, int hi) {
        int loc = 0;
        for (int wi = lo; wi < hi; ++wi) {
            const int lane = wg[wi];
            int act = actions[lane];
            if (actions_are_cand_idx) {
                const i32* aids = bk.cand_action_id_bk.ptr + static_cast<std::size_t>(lane) * 32U;
                const int lc = bk.legal_counts.ptr[lane];
                act = (act >= 0 && act < lc && act < 32 && aids[act] >= 0) ? aids[act] : aids[0];
            }
            const int next_ply = bk.ply_done.ptr[lane] + 1;
            const bool final_leaf_ply = (!skip_hero_turn) && (bk.max_ply.ptr[lane] > 0) &&
                (next_ply >= bk.max_ply.ptr[lane]);
            const bool still_active = step_and_check_latch(
                bk,
                lane,
                act,
                bk.root_seat.ptr[lane],
                pf,
                final_leaf_ply,
                skip_hero_turn,
                auto_step_forced,
                false,
                true
            );
            bk.ply_done.ptr[lane] = next_ply;
            loc += still_active ? 1 : 0;
        }
        if (loc != 0) {
            act_cnt.fetch_add(loc, std::memory_order_relaxed);
        }
    };
    if (n_work <= kStepSerialMaxWork) {
        run_range(0, n_work);
    } else {
        const int step_chunk = compute_step_chunk(n_work);
        pool_.parallel_for_dynamic(n_work, step_chunk, run_range);
    }
    (void)collect_newly_done_roots(bk);
    bk.n_active = n_kept + act_cnt.load(std::memory_order_relaxed);
    return bk.n_active;
}

inline int BeliefSearchPool::eval_open_leaves_vgrp(int slot, const float payoff[4]) {
    if (!vgrp_.is_loaded()) {
        throw std::runtime_error(
            "BeliefSearchPool::eval_open_leaves_vgrp: V_GRP oracle not loaded"
        );
    }
    auto& bk = slot_bank(slot);
    const float* pf = payoff ? payoff : kDefaultPayoffPl120;
    int n_work = 0;
    int* wg = bk.work_gids.data();
    const u8* act_p = bk.active.ptr;
    for (int lane = 0; lane < bk.n_lanes; ++lane) {
        if (act_p[lane] != 0U) {
            wg[n_work++] = lane;
        }
    }
    if (n_work == 0) {
        return 0;
    }
    const int eval_chunk =
        belief_detail::compute_chunk(n_work, pool_.num_threads(), (n_work <= 2048) ? 8 : 16);
    pool_.parallel_for_dynamic(n_work, eval_chunk, [&](int lo, int hi) {
        for (int wi = lo; wi < hi; ++wi) {
            const int lane = wg[wi];
            const auto lu = static_cast<std::size_t>(lane);
            const State& s = bk.states[lu];
            const int hero = bk.root_seat.ptr[lu] & 3;
            const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
                rules_,
                static_cast<int>(s.round.round_limit),
                kTargetScore * 100
            );
            const GrpEvalResult ev = vgrp_.eval_state(s, pf, lane_cr);
            bk.leaf_util.ptr[lu] = ev.util[hero];
            float* u4_dst = bk.leaf_util4.ptr + lu * 4U;
            for (int rel = 0; rel < 4; ++rel) {
                u4_dst[rel] = ev.util[(hero + rel) & 3];
            }
            std::memcpy(bk.leaf_rank4.ptr + lu * 4U, ev.probs[hero], 4U * sizeof(float));
        }
    });
    return n_work;
}

inline void BeliefSearchPool::encode_open_leaves_priv(int slot) {
    auto& bk = slot_bank(slot);
    const int lim = std::min(batch_size_, std::max(bk.active_pub_bucket, bk.priv_dirty_lanes));
    const int priv_chunk = belief_detail::compute_chunk(
        lim,
        pool_.num_threads(),
        (bk.n_active <= 1024 || lim <= 1024) ? 8 : 16
    );
    pool_.parallel_for_dynamic(lim, priv_chunk, [&](int lo, int hi) {
        for (int lane = lo; lane < hi; ++lane) {
            u16* dst = bk.priv_extra_u16.ptr + static_cast<std::size_t>(lane) * 39U * 16U;
            if (lane < bk.n_lanes && bk.active.ptr[lane] != 0U) {
                encode_priv_extra_v72(
                    tables_,
                    bk.states[static_cast<std::size_t>(lane)],
                    dst,
                    nullptr,
                    nullptr,
                    nullptr,
                    &rules_,
                    true
                );
            } else {
                std::memset(dst, 0, 39U * 16U * sizeof(u16));
            }
        }
    });
    bk.priv_dirty_lanes = bk.n_lanes;
}

inline void BeliefSearchPool::finalize_kyoku_metadata_for_latch(
    State& s,
    const RuleConfig& rules
) noexcept {
    if (s.terminated || !s.round.terminated_round) {
        return;
    }
    i32 final[kPlayers];
    final_score(s.round, final);
    const bool dealer_continues = will_dealer_continue(s);
    const bool game_end = is_game_end(s, dealer_continues, rules);
    if (game_end) {
        for (int player = 0; player < kPlayers; ++player) {
            const i32 old_score = s.round.score[player];
            s.round.score[player] = final[player];
            s.rewards[player] = static_cast<float>(
                static_cast<double>(s.rewards[player]) +
                static_cast<double>(final[player] - old_score)
            );
        }
        s.terminated = 1;
        return;
    }
    const int dealer = s.round.dealer;
    const int next_dealer = dealer_continues ? dealer : next_seat(dealer);
    bool any_won = false;
    for (int player = 0; player < kPlayers; ++player) {
        any_won = any_won || s.players.has_won[player] != 0;
    }
    s.current_player = static_cast<i8>(next_dealer);
    s.round.dealer = static_cast<i8>(next_dealer);
    for (int player = 0; player < kPlayers; ++player) {
        s.round.seat_wind[player] = static_cast<i8>((player - next_dealer + kPlayers) % kPlayers);
    }
    s.round.round = dealer_continues ? s.round.round : static_cast<i8>(s.round.round + 1);
    s.round.honba = (!any_won || dealer_continues) ? (s.round.honba + 1) : 0;
    s.round.terminated_round = false;
}

}  // namespace hydra3::tpu_host
