#pragma once

#include "pool_riichi_rb.hpp"

namespace hydra3::tpu_host {

inline int BeliefSearchPool::single_forced_action(const State& s) noexcept {
    if (s.terminated != 0 || s.truncated != 0 || s.legal_action_mask[kActionRiichi] != 0U) {
        return -1;
    }
    int only_act = -1;
    for (int a = 0; a < kMaxActions; ++a) {
        if (s.legal_action_mask[a] != 0U) {
            if (only_act >= 0) {
                return -1;
            }
            only_act = a;
        }
    }
    return only_act;
}

inline int BeliefSearchPool::collect_newly_done_roots(SearchSlotBank& bk) {
    const int n_r =
        std::min<int>(std::max(0, bk.n_roots), static_cast<int>(bk.root_active_cnt.size()));
    for (int r = 0; r < n_r; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        if (bk.root_active_cnt[ru] == 0 && bk.root_done_emitted[ru] == 0U) {
            bk.newly_done_roots.push_back(r);
            bk.root_done_emitted[ru] = 1U;
        }
    }
    return static_cast<int>(bk.newly_done_roots.size());
}

inline bool BeliefSearchPool::step_and_check_latch_into(
    SearchSlotBank& bk,
    int orig_lane,
    const BeliefSearchPool::PubBufPtrs& pub,
    int pub_slot,
    int act,
    int hero,
    const float pf[4],
    bool final_leaf_ply,
    bool skip_hero_cleanup,
    bool auto_step_forced,
    bool zero_latch_payload,
    bool track_root_latch
) noexcept {
    static_assert(alignof(i32) >= std::atomic_ref<i32>::required_alignment);
    const auto lu = static_cast<std::size_t>(orig_lane);
    const int hero_idx = hero & 3;
    State& s = bk.states[lu];
    auto finish_latch = [&](const float u4_rel[4], const float r4_val[4]) noexcept {
        bk.active.ptr[lu] = 0U;
        bk.latched.ptr[lu] = 1U;
        bk.latched_term.ptr[lu] = s.terminated ? 1U : 0U;
        bk.leaf_util.ptr[lu] = u4_rel[0];
        std::memcpy(bk.leaf_util4.ptr + lu * 4U, u4_rel, 4U * sizeof(float));
        std::memcpy(bk.leaf_rank4.ptr + lu * 4U, r4_val, 4U * sizeof(float));
        if (track_root_latch) {
            const i32 rl = bk.lane_root_local.ptr[lu];
            if (rl >= 0 && rl < bk.n_roots) {
                std::atomic_ref<i32>(bk.root_active_cnt[static_cast<std::size_t>(rl)])
                    .fetch_sub(1, std::memory_order_relaxed);
            }
        }
        clear_lane_pub_into(bk, orig_lane, pub, pub_slot, zero_latch_payload);
    };
    auto finish_latch_ev = [&](const GrpEvalResult& ev) noexcept {
        const float u4_rel[4] = {
            ev.util[hero_idx],
            ev.util[(hero_idx + 1) & 3],
            ev.util[(hero_idx + 2) & 3],
            ev.util[(hero_idx + 3) & 3],
        };
        finish_latch(u4_rel, ev.probs[hero_idx]);
    };
    auto step_and_maybe_latch = [&](int step_act) noexcept -> bool {
        const bool maybe_win =
            (step_act == kActionTsumo || step_act == kActionRon ||
             (step_act == kActionPass &&
              (s.pending_winners[0] || s.pending_winners[1] || s.pending_winners[2] ||
               s.pending_winners[3])));
        if (!maybe_win) {
            if (!step_one_for_latch(s, step_act, bk.seeds[lu], bk.deals[lu])) {
                return false;
            }
            const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
                rules_,
                static_cast<int>(s.round.round_limit),
                kTargetScore * 100
            );
            const GrpEvalResult ev = vgrp_.eval_state(s, pf, lane_cr);
            finish_latch_ev(ev);
            return true;
        }
        const RiichiUraRbPre rb_pre = capture_riichi_ura_rb_pre(s, step_act);
        if (!step_one_for_latch(s, step_act, bk.seeds[lu], bk.deals[lu])) {
            return false;
        }
        float u4_out[4] = {};
        float r4_out[4] = {};
        if (try_eval_riichi_ura_rb(s, rb_pre, hero_idx, pf, u4_out, r4_out)) {
            finish_latch(u4_out, r4_out);
        } else {
            const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
                rules_,
                static_cast<int>(s.round.round_limit),
                kTargetScore * 100
            );
            const GrpEvalResult ev = vgrp_.eval_state(s, pf, lane_cr);
            finish_latch_ev(ev);
        }
        return true;
    };
    if (step_and_maybe_latch(act)) {
        return false;
    }
    if (auto_step_forced && bk.max_ply.ptr[lu] <= 0) {
        for (int fstep = 0; fstep < 128; ++fstep) {
            if (skip_hero_cleanup && (s.current_player & 3) == (hero & 3)) {
                break;
            }
            const int only_act = single_forced_action(s);
            if (only_act < 0) {
                break;
            }
            if (step_and_maybe_latch(only_act)) {
                return false;
            }
        }
    }
    bk.active.ptr[lu] = 1U;
    // Hero-turn discard leaves are never fed to the Actor again (cleanup freezes
    // Hero turns, final-ply Hero leaves go straight to V_pub/PrivQ/V_GRP), and
    // discard nodes never write tok_ext from the candidate loop. Keep
    // desc_bk/legal_counts on final_leaf_ply for rectangular-vs-ragged C++ parity
    // tests while skipping O(32) v7.3 cand_feat work; during Path C4
    // skip_hero_turn cleanup skip both desc_bk and cand_feat on newly landed Hero
    // turns.
    const bool on_hero_discard =
        ((s.current_player & 3) == (hero & 3)) && (s.round.target < 0) && !s.round.kan_declared;
    const bool encode_desc = !(skip_hero_cleanup && on_hero_discard);
    const bool encode_cand_feat = encode_desc && !(final_leaf_ply && on_hero_discard);
    encode_lane_pub_into(bk, orig_lane, pub, pub_slot, encode_desc, encode_cand_feat);
    return true;
}

inline bool BeliefSearchPool::step_and_check_latch(
    SearchSlotBank& bk,
    int lane,
    int act,
    int hero,
    const float pf[4],
    bool final_leaf_ply,
    bool skip_hero_cleanup,
    bool auto_step_forced,
    bool zero_latch_payload,
    bool track_root_latch
) noexcept {
    return step_and_check_latch_into(
        bk,
        lane,
        PubBufPtrs::from(bk.flat_pub),
        lane,
        act,
        hero,
        pf,
        final_leaf_ply,
        skip_hero_cleanup,
        auto_step_forced,
        zero_latch_payload,
        track_root_latch
    );
}

}  // namespace hydra3::tpu_host
