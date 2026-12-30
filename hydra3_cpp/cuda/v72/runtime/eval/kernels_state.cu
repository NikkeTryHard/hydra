#include "v72_eval_detail.cuh"

namespace hydra3::v72 {

__global__ void __launch_bounds__(256, 4) v72_eval_prepare_refill_kernel(EvalRefillArgs a) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i == 0 && a.cold_count != nullptr) {
        *a.cold_count = static_cast<U32>(a.n_refill);
    }
    if (i >= a.n_refill) {
        return;
    }
    const int g = a.refill_lanes[i];
    a.lane_seeds[g] = a.refill_seeds[i];
    if (a.lane_rng_keys != nullptr && a.refill_rng_keys != nullptr) {
        a.lane_rng_keys[g] = a.refill_rng_keys[i];
    }
    if (a.lane_swap != nullptr && a.refill_swap != nullptr) {
        a.lane_swap[g] = a.refill_swap[i];
    }
    a.latched_done[g] = 0U;
    if (a.lane_hanchan_flags != nullptr) {
        a.lane_hanchan_flags[g] = 0U;
    }
    a.cold_queue[i] = g;
    if (a.aivat_states != nullptr) {
        mahcu::AivatLaneState& st = a.aivat_states[g];
        for (int c = 0; c < mahcu::kAivatChannels; ++c) {
            st.accum[c] = 0.0F;
        }
        st.last_deal_key = 0xFFFFFFFFU;
        st.last_draw_key = 0xFFFFFFFFU;
        st.last_ura_deal_key = 0xFFFFFFFFU;
        st.last_n_kan_doras = 0U;
        st.hero_seat = static_cast<std::uint8_t>(g & 3);
        st.pad0 = 0U;
        st.pad1 = 0U;
    }
}

__global__ void __launch_bounds__(256, 4) v72_eval_merge_actions_kernel(EvalMergeLatchArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const int hero_seat = g & 3;
    const int cur = static_cast<int>(a.meta[g].current_player) & 3;
    const bool sw = (a.lane_swap != nullptr) ? (a.lane_swap[g] != 0U) : (a.swap_seats != 0);
    const bool is_cand_turn = ((cur == hero_seat) != sw);
    a.merged_act[g] = is_cand_turn ? a.cand_act[g] : a.opp_act[g];
}

__global__ void __launch_bounds__(256, 4) v72_eval_latch_outcomes_kernel(EvalMergeLatchArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    bool is_done = (a.latched_done[g] != 0U);
    const mahcu::LaneRolloutMeta& m = a.meta[g];
    if (!is_done && m.done != 0U) {
        const int hero = g & 3;
        const int hs = m.scores[hero];
        const int hw = static_cast<int>(m.init_wind[hero]);
        int rk = 0;
        for (int p = 0; p < 4; ++p) {
            if (p == hero) {
                continue;
            }
            if (m.scores[p] > hs || (m.scores[p] == hs && static_cast<int>(m.init_wind[p]) < hw)) {
                ++rk;
            }
        }
        a.final_rank[g] = static_cast<std::uint8_t>(rk);
        // MahCu scores are stored in hundreds of points (kStartingScore = 250 -> 25,000 pts).
        a.final_score[g] = hs * 100;
        a.latched_done[g] = 1U;
        if (a.done_records != nullptr && a.d_pending_done_cnt != nullptr) {
            const U32 pos = atomicAdd(a.d_pending_done_cnt, 1U);
            EvalCompletedRecord& rec = a.done_records[pos];
            rec.lane = g;
            rec.final_score = hs * 100;
            rec.final_rank = static_cast<std::uint8_t>(rk);
            rec.pad[0] = 0U;
            rec.pad[1] = 0U;
            rec.pad[2] = 0U;
            if (a.aivat_states != nullptr) {
                const float* src_cv = a.aivat_states[g].accum;
                for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                    rec.aivat_accum[c] = src_cv[c];
                }
            }
        }
        is_done = true;
    }
    if (is_done) {
        atomicAdd(a.d_done_count, 1U);
        if (a.cand_lane_mask != nullptr) {
            a.cand_lane_mask[g] = 0U;
        }
        if (a.opp_lane_mask != nullptr) {
            a.opp_lane_mask[g] = 0U;
        }
        return;
    }
    if (a.event_lens != nullptr && a.d_max_evlen != nullptr) {
        const int el = a.event_lens[g];
        if (el > 0) {
            atomicMax(a.d_max_evlen, static_cast<U32>(el));
        }
    }
    // Snapshot pre-step hot flags before single-legal-action bypass so post-step combat telemetry
    // sees exact concealed/riichi/pending-ron state on every stepped lane (including bypassed turns).
    if (a.pre_flags_out != nullptr && a.hot != nullptr) {
        const U32 f0 =
            a.hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kFlags0)];
        const U32 f1 =
            a.hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kFlags1)];
        a.pre_flags_out[g] = make_uint2(f0, f1);
    }
    // Zero-cost single-legal-action bypass (post-Riichi forced tsumogiri, kActionDummy, etc.):
    // skips feature extraction and neural inference on ~25-35% of turns with exact bit-parity!
    if (a.hot != nullptr && a.cand_act != nullptr && a.opp_act != nullptr) {
        const U32 em0 =
            a.hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kEnvMask0)];
        const U32 em1 =
            a.hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kEnvMask1)];
        const U32 em2 =
            a.hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kEnvMask2)];
        const int n_leg = __popc(em0) + __popc(em1) + __popc(em2);
        // Guard against fused-riichi bit 72 (always has >=2 legal actions in practice).
        if (n_leg == 1 && ((em2 & (1U << 8U)) == 0U)) {
            int only_act = 0;
            if (em0 != 0U) {
                only_act = __ffs(static_cast<int>(em0)) - 1;
            } else if (em1 != 0U) {
                only_act = 32 + __ffs(static_cast<int>(em1)) - 1;
            } else {
                only_act = 64 + __ffs(static_cast<int>(em2)) - 1;
            }
            a.cand_act[g] = only_act;
            a.opp_act[g] = only_act;
            if (a.cand_lane_mask != nullptr) {
                a.cand_lane_mask[g] = 0U;
            }
            if (a.opp_lane_mask != nullptr) {
                a.opp_lane_mask[g] = 0U;
            }
            if (a.lc_full_out != nullptr) {
                a.lc_full_out[g] = 1U;
            }
            return;
        }
    }
    const int hero_seat = g & 3;
    const int cur = static_cast<int>(m.current_player) & 3;
    const bool sw = (a.lane_swap != nullptr) ? (a.lane_swap[g] != 0U) : (a.swap_seats != 0);
    const bool is_cand_turn = ((cur == hero_seat) != sw);
    if (a.cand_lane_mask != nullptr) {
        a.cand_lane_mask[g] = is_cand_turn ? 1U : 0U;
    }
    if (a.opp_lane_mask != nullptr) {
        a.opp_lane_mask[g] = is_cand_turn ? 0U : 1U;
    }
}

}  // namespace hydra3::v72
