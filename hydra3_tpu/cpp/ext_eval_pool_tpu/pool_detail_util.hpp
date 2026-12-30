#pragma once

namespace hydra3::tpu_ext {
namespace ext_pool_detail {

using hydra3::tpu_host::AlignedSlab;
using hydra3::tpu_host::kTpuTokenFloatsV72;
using hydra3::tpu_host::kTpuTokenWidthV72;

inline int select_bucket(int n_active, const std::vector<int>& buckets) noexcept {
    if (n_active <= 0) {
        return 0;
    }
    int best = -1;
    for (int b : buckets) {
        if (b >= n_active && (best < 0 || b < best)) {
            best = b;
        }
    }
    return (best > 0) ? best : n_active;
}

inline int eval_rank_4(const mahcu::i32 scores[4], const mahcu::i8 init_wind[4], int p) noexcept {
    const int sp = scores[p];
    const int wp = static_cast<int>(init_wind[p]);
    int rk = 0;
    for (int q = 0; q < 4; ++q) {
        if (q != p &&
            (scores[q] > sp || (scores[q] == sp && static_cast<int>(init_wind[q]) < wp))) {
            ++rk;
        }
    }
    return rk;
}

// Exact 1:1 parity with `v72_eval.cu:614-644` single-legal-action bypass (guards kActionRiichi=72).
inline int try_single_legal_bypass(const mahcu::State& st) noexcept {
    if (st.legal_action_mask[mahcu::kActionRiichi] != 0U) {
        return -1;
    }
    int only_act = -1;
    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        if (st.legal_action_mask[a] != 0U) {
            if (only_act >= 0) {
                return -1;
            }
            only_act = a;
        }
    }
    return only_act;
}

// Single-pass legal-mask scan returning `try_single_legal_bypass(st)` plus `has_any` so Epsilon
// trivial bypass (`!has_any || mask[kActionDummy] != 0`) avoids rescanning all 88 mask bytes.
inline int scan_legal_bypass(const mahcu::State& st, bool& has_any) noexcept {
    const bool has_riichi = (st.legal_action_mask[mahcu::kActionRiichi] != 0U);
    int only_act = -1;
    int cnt = 0;
    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        if (st.legal_action_mask[a] != 0U) {
            only_act = a;
            if (++cnt >= 2) {
                break;
            }
        }
    }
    has_any = (cnt > 0);
    return (!has_riichi && cnt == 1) ? only_act : -1;
}

inline int first_legal_fallback(const mahcu::State& st) noexcept {
    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        if (st.legal_action_mask[a] != 0U) {
            return a;
        }
    }
    return mahcu::kActionDummy;
}

inline bool is_legal_ext_action(const mahcu::State& st, int act) noexcept {
    if (act >= 0 && act < mahcu::kMaxActions) {
        return st.legal_action_mask[act] != 0U;
    }
    if (mahcu::is_fused_riichi_action(act)) {
        if (st.legal_action_mask[mahcu::kActionRiichi] == 0U) {
            return false;
        }
        const int d = mahcu::fused_riichi_discard_action(act);
        return (d >= 0 && d < mahcu::kMaxActions && st.legal_action_mask[d] != 0U);
    }
    return false;
}

inline MortalDecodeResult decode_mortal_p1_act_or_q(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    const std::uint8_t* m46,
    int act46,
    const float* q46_opt,
    bool enable_agari_guard
) noexcept {
    if (q46_opt != nullptr) {
        return mortal_decode_pass1(st, q46_opt, m46, enable_agari_guard, &tables);
    }
    int chosen = act46;
    if (chosen < 0 || chosen >= kMortalActSpace || m46[chosen] == 0U) {
        chosen = -1;
        for (int k = 0; k < kMortalActSpace; ++k) {
            if (m46[k] != 0U) {
                chosen = k;
                break;
            }
        }
        if (chosen < 0) {
            chosen = 45;
        }
    }
    float syn_q[kMortalActSpace] = {};
    syn_q[chosen] = 1.0F;
    return mortal_decode_pass1(st, syn_q, m46, enable_agari_guard, &tables);
}

inline int decode_mortal_p2_act_or_q(
    const mahcu::State& st,
    bool is_kan,
    const std::uint8_t* m46,
    int act46,
    const float* q46_opt
) noexcept {
    if (q46_opt != nullptr) {
        return is_kan ? mortal_decode_pass2_kan(st, q46_opt, m46)
                      : mortal_decode_step2_riichi(st, q46_opt, m46);
    }
    const int lim = is_kan ? 34 : 37;
    int chosen = act46;
    if (chosen < 0 || chosen >= lim || m46[chosen] == 0U) {
        chosen = -1;
        for (int k = 0; k < lim; ++k) {
            if (m46[k] != 0U) {
                chosen = k;
                break;
            }
        }
    }
    float syn_q[kMortalActSpace] = {};
    if (chosen >= 0 && chosen < kMortalActSpace) {
        syn_q[chosen] = 1.0F;
    }
    return is_kan ? mortal_decode_pass2_kan(st, syn_q, m46)
                  : mortal_decode_step2_riichi(st, syn_q, m46);
}

inline void reset_eval_aivat_lane(
    const mahcu::Tables& tables,
    const mahcu::State& st,
    mahcu::u32 deal,
    mahcu::AivatLaneState av4[4]
) noexcept {
    for (int s = 0; s < mahcu::kPlayers; ++s) {
        mahcu::AivatLaneState& av = av4[s];
        for (int c = 0; c < mahcu::kAivatChannels; ++c) {
            av.accum[c] = 0.0F;
        }
        av.last_deal_key = 0xFFFFFFFFU;
        av.last_draw_key = 0xFFFFFFFFU;
        av.last_ura_deal_key = 0xFFFFFFFFU;
        av.last_n_kan_doras = 0U;
        av.hero_seat = static_cast<mahcu::u8>(s);
        av.pad0 = 0U;
        av.pad1 = 0U;
    }
    hydra3::tpu_host::vr2_detail::aivat_observe_post_step_4p(tables, st, deal, av4);
}

struct PreStepCombatSnap {
    mahcu::i32 scores[4] = {};
    mahcu::i8 init_wind[4] = {};
    int round = 0;
    int honba = 0;
    int kyotaku = 0;
    int live_wall = 0;
    int actor = 0;
    int dealer = 0;
    int last_player = -1;
    std::uint8_t pend_mask = 0U;
    std::uint8_t riichi_mask = 0U;
    std::uint8_t concealed_mask = 0U;
};

inline PreStepCombatSnap capture_pre_step_combat(const mahcu::State& st) noexcept {
    PreStepCombatSnap snap{};
    snap.round = static_cast<int>(st.round.round);
    snap.honba = static_cast<int>(st.round.honba);
    snap.kyotaku = static_cast<int>(st.round.kyotaku);
    snap.live_wall = hydra3::tpu_host::vr2_detail::compute_live_wall(st);
    snap.actor = static_cast<int>(st.current_player) & 3;
    snap.dealer = static_cast<int>(st.round.dealer) & 3;
    snap.last_player = static_cast<int>(st.round.last_player);
    for (int p = 0; p < 4; ++p) {
        snap.scores[p] = st.round.score[p];
        snap.init_wind[p] = st.round.init_wind[p];
        const auto bit = static_cast<std::uint8_t>(1U << static_cast<unsigned int>(p));
        if (st.pending_winners[p]) {
            snap.pend_mask = static_cast<std::uint8_t>(snap.pend_mask | bit);
        }
        if (st.players.riichi[p]) {
            snap.riichi_mask = static_cast<std::uint8_t>(snap.riichi_mask | bit);
        }
        if (st.players.is_hand_concealed[p]) {
            snap.concealed_mask = static_cast<std::uint8_t>(snap.concealed_mask | bit);
        }
    }
    return snap;
}
}  // namespace ext_pool_detail
}  // namespace hydra3::tpu_ext
