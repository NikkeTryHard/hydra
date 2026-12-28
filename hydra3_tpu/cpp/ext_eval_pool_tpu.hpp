#pragma once
// Native multi-threaded C++23 External Evaluation Pool for TPU v6e-1 (ADR-V72-054).
// Supports all 4 canonical opponents (`mortal0308`, `epsilon760`, `v71`, `v72`) against Hero v7.2
// with strictly disjoint 2-cohort ping/pong slabs, 4 KiB-aligned zero-copy NumPy views,
// deterministic continuous-refill duplicate-deal quads, 20-ch Tier-0++ AIVAT, and exact 31-slot
// 1v3/3v1 combat + Deep Report #6 §18.5 Avoid4 telemetry (slots 0..14 match `v72_eval.cu`).

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "ext_epsilon_tpu.hpp"
#include "ext_mortal_tpu.hpp"
#include "ext_v71_tpu.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu_tpu_pool.hpp"

#ifndef HYDRA3_TPU_RIICHI_SNAP_SLOT_DEFINED
#define HYDRA3_TPU_RIICHI_SNAP_SLOT_DEFINED

namespace hydra3::tpu {

inline constexpr std::uint8_t kSnapEmpty = 0U;
inline constexpr std::uint8_t kSnapRiichi = 1U;
inline constexpr std::uint8_t kSnapLastDiscard = 2U;
inline constexpr std::uint8_t kSnapFlagAfterCall = 1U;  // pad bit 0: post-Pon/Chi (last_draw == -1)

struct RiichiSnapSlot {
    mahcu::State
        state{};  // privacy-scrubbed pre-discard state at t_R (valid==1) or t_last (valid==2)
    std::uint8_t valid =
        0U;  // 0 = empty/invalidated, 1 = frozen Riichi at t_R, 2 = non-Riichi last-discard at t_last
    std::uint8_t d_tile37 = 0U;  // exact red-aware discarded tile37 in [0, 36]
    std::uint8_t is_tsumogiri = 0U;  // 1 iff tsumogiri (kActionRiichiTsumogiri or kActionTsumogiri)
    std::uint8_t pad =
        0U;  // bit 0: kSnapFlagAfterCall (1 iff post-Pon/Chi discard with last_draw == -1)
};

static_assert(
    std::is_trivially_copyable_v<RiichiSnapSlot>,
    "RiichiSnapSlot must be trivially copyable"
);
static_assert(
    sizeof(RiichiSnapSlot) == sizeof(mahcu::State) + 4U,
    "RiichiSnapSlot must be 4-byte-aligned with zero tail padding"
);

inline void scrub_riichi_snap_state(mahcu::State& dst, int actor, int d_t37, bool is_tg) noexcept {
    std::memset(dst.players.hand, 0, sizeof(dst.players.hand));
    std::memset(dst.players.hand_with_red, 0, sizeof(dst.players.hand_with_red));
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        for (int i = 0; i < mahcu::kMaxHandTiles; ++i) {
            dst.players.hand_ids[p][i] = static_cast<mahcu::i8>(-1);
        }
    }
    std::memset(dst.players.can_win, 0, sizeof(dst.players.can_win));
    std::memset(dst.players.has_yaku, 0, sizeof(dst.players.has_yaku));
    std::memset(dst.players.fan, 0, sizeof(dst.players.fan));
    std::memset(dst.players.fu, 0, sizeof(dst.players.fu));
    std::memset(dst.players.furiten_by_discard, 0, sizeof(dst.players.furiten_by_discard));
    std::memset(dst.players.furiten_by_pass, 0, sizeof(dst.players.furiten_by_pass));
    std::memset(dst.players.legal_action_mask, 0, sizeof(dst.players.legal_action_mask));
    std::memset(dst.legal_action_mask, 0, sizeof(dst.legal_action_mask));
    std::memset(dst.round.deck, 0, sizeof(dst.round.deck));
    for (int i = 0; i < mahcu::kMaxDoraIndicators; ++i) {
        dst.round.ura_dora_indicators[i] = static_cast<mahcu::i8>(-1);
    }
    dst.round.last_draw = is_tg ? static_cast<mahcu::i8>(d_t37) : static_cast<mahcu::i8>(-1);
    dst.current_player = static_cast<mahcu::i8>(actor & 3);
}

}  // namespace hydra3::tpu
#endif

namespace hydra3::tpu_ext {

using hydra3::tpu::RiichiSnapSlot;
using hydra3::tpu::scrub_riichi_snap_state;

enum class ExtOppKind : std::uint8_t {
    kMortal = 0U,
    kEpsilon = 1U,
    kV71 = 2U,
    kV72 = 3U,
};

enum ExtCombatSlot : int {
    kCombatKyokus = 0,
    kCombatWins = 1,
    kCombatTsumos = 2,
    kCombatDealins = 3,
    kCombatRiichis = 4,
    kCombatCalls = 5,
    kCombatDamaWins = 6,
    kCombatWinPtsSum = 7,
    kCombatDealinPtsSum = 8,
    kCombatOorasu4thWins = 9,
    kCombatCertBottomWins = 10,
    kCombatS1_2nd = 11,
    kCombatS1_2ndTo4th = 12,
    kCombatS4_4th = 13,
    kCombatS4_4thEscape = 14,
    // Deep Report #6 §18.5 — 5-Bucket Avoid4 Diagnostic (slots 15..30; Bucket 2 uses 13..14).
    kCombatS1_3rd = 15,
    kCombatS1_3rdTo4th = 16,
    kCombatKyoku2nd3rd = 17,
    kCombatKyoku2nd3rdTo4th = 18,
    kCombatS4_2nd3rd = 19,
    kCombatS4_2nd3rdTo4th = 20,
    kCombatNon1stWins = 21,
    kCombatWinNoRankImprove = 22,
    kCombatOorasuNon1stWins = 23,
    kCombatOorasuWinNoRankImprove = 24,
    kCombatDealerKyokus = 25,
    kCombatDealerExt = 26,
    kCombatDealer4thKyokus = 27,
    kCombatDealer4thExt = 28,
    kCombatDealinRankDrop = 29,
    kCombatDealinDropTo4th = 30,
    kExtCombatSlots = 31,
};

// `lane_hanchan_flags` (uint32_t) bit layout:
//   bits  0..3  : was_s1_2nd   (rank == 1 at start of South-1, round == 4)
//   bit   4     : kExtHfSeenS1 (latched once upon entering South-1)
//   bits  8..11 : was_s4_4th   (rank == 3 at start of South-4, round == 7)
//   bit   12    : kExtHfSeenS4 (latched once upon entering South-4)
//   bits 16..19 : was_s1_3rd   (rank == 2 at start of South-1, round == 4)
//   bits 20..23 : was_s4_2nd3rd (rank == 1 or 2 at start of South-4, round == 7)
inline constexpr std::uint32_t kExtHfSeenS1 = 0x00000010U;
inline constexpr std::uint32_t kExtHfSeenS4 = 0x00001000U;
inline constexpr int kExtV72MaxCands = 32;

inline ExtOppKind parse_ext_opp_kind(const std::string& raw) {
    std::string s;
    s.reserve(raw.size());
    for (unsigned char ch : raw) {
        if (!std::isspace(ch)) {
            s.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    if (s == "mortal0308") {
        return ExtOppKind::kMortal;
    }
    if (s == "epsilon760") {
        return ExtOppKind::kEpsilon;
    }
    if (s == "v71") {
        return ExtOppKind::kV71;
    }
    if (s == "v72") {
        return ExtOppKind::kV72;
    }
    throw std::invalid_argument(
        "ExtEvalPool: unsupported opp_type '" + raw +
        "' (expected mortal0308, epsilon760, v71, or v72)"
    );
}

inline const char* ext_opp_kind_name(ExtOppKind k) noexcept {
    switch (k) {
        case ExtOppKind::kMortal:
            return "mortal0308";
        case ExtOppKind::kEpsilon:
            return "epsilon760";
        case ExtOppKind::kV71:
            return "v71";
        case ExtOppKind::kV72:
            return "v72";
    }
    return "mortal0308";
}

// Exact 1:1 parity with hydra3::v72::eval_quad_seed (`v72_eval_stats.hpp:16-25`).
inline std::uint64_t ext_eval_quad_seed(
    std::uint64_t base_seed,
    int quad_1based,
    bool swap_seats,
    bool indep_dir_seeds = true
) noexcept {
    const std::uint64_t dir_salt =
        (indep_dir_seeds && swap_seats) ? 0x3F1B72D19E3779B9ULL : 0x00000000E7A172D1ULL;
    return mahcu::lane_seed(mahcu::mix_u64(base_seed ^ dir_salt), quad_1based);
}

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

// Exact 1:1 CPU mirror of `v72_eval_record_combat_kernel` (`v72_eval.cu:709-893`).
// Special abortive draws (4-Riichi, 4-Kan, Triple-Ron) defer round termination to the next
// kActionKyuushu step, so accept_riichi() has already moved accepted declarations into riichi_mask.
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

inline void encode_v72_single_slot(
    const mahcu::Tables& tables,
    const mahcu::State& st,
    const mahcu::RuleConfig& rules,
    const mahcu::V72EncodeMeta& meta,
    mahcu::u16* tok_pad128_dst,
    mahcu::u32* events_dst,
    mahcu::i32* event_len_dst,
    mahcu::i8* desc_bk_dst,
    std::int32_t* cand_actions_dst,
    mahcu::i32* legal_count_dst,
    int wire_version = mahcu::kWireVersionV72,
    mahcu::u16* tok_ext_dst = nullptr,
    mahcu::u16* cand_feat_dst = nullptr
) noexcept {
    static_assert(
        kTpuTokenWidthV72 == 128 && kTpuTokenFloatsV72 == 39 * 128,
        "encode_v72_single_slot expects 128-wide v7.2 public wire"
    );
    mahcu::ShantenOutV71 sh{};
    const bool is_v73 = (wire_version == mahcu::kWireVersionV73);
    const bool is_v8 = (wire_version == hydra3::tpu_host::kTpuWireVersionV8);
    hydra3::tpu_host::V72SharedForV73 v73_shared{};
    hydra3::tpu_host::V72SharedForV73* v73_shared_ptr = is_v73 ? &v73_shared : nullptr;
    mahcu::u16* v8_ext_dst = is_v8 ? tok_ext_dst : nullptr;
    hydra3::tpu_host::encode_actor_tokens_v72_fast(
        tables,
        st,
        rules,
        meta,
        false,
        tok_pad128_dst,
        &sh,
        v73_shared_ptr,
        v8_ext_dst
    );

    int ev_len = 0;
    if (is_v73) {
        mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV73];
        ev_len = mahcu::encode_public_events_v73(st, ev_tmp);
        for (int i = 0; i < ev_len; ++i) {
            mahcu::u32 bits = 0U;
            std::memcpy(&bits, &ev_tmp[i], sizeof(mahcu::u32));
            events_dst[i] = bits;
        }
        if (ev_len < mahcu::kMaxEventsV73) {
            std::memset(
                events_dst + ev_len,
                0,
                static_cast<std::size_t>(mahcu::kMaxEventsV73 - ev_len) * sizeof(mahcu::u32)
            );
        }
    } else {
        mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV72];
        ev_len = mahcu::encode_public_events_v72(st, ev_tmp);
        for (int i = 0; i < ev_len; ++i) {
            mahcu::u32 bits = 0U;
            std::memcpy(&bits, &ev_tmp[i], sizeof(mahcu::u32));
            events_dst[i] = bits;
        }
        if (ev_len < mahcu::kMaxEventsV72) {
            std::memset(
                events_dst + ev_len,
                0,
                static_cast<std::size_t>(mahcu::kMaxEventsV72 - ev_len) * sizeof(mahcu::u32)
            );
        }
    }
    *event_len_dst = static_cast<mahcu::i32>(ev_len);

    mahcu::i8 d_tmp[mahcu::kNumActionsV71 * 16];
    const int raw_lc =
        mahcu::encode_action_descriptors_v71(st, sh.riichi_tenpai_mask, nullptr, d_tmp);
    const int lc = std::clamp(raw_lc, 0, kExtV72MaxCands);
    *legal_count_dst = static_cast<mahcu::i32>(lc);
    if (lc > 0) {
        std::memcpy(desc_bk_dst, d_tmp, static_cast<std::size_t>(lc) * 16U);
    }
    if (lc < kExtV72MaxCands) {
        std::memset(
            desc_bk_dst + static_cast<std::size_t>(lc) * 16U,
            0,
            static_cast<std::size_t>(kExtV72MaxCands - lc) * 16U
        );
    }
    if (is_v73) {
        hydra3::tpu_host::encode_v73_ext_and_cand_feat(
            tables,
            st,
            rules,
            meta,
            sh,
            desc_bk_dst,
            lc,
            ev_len,
            false,
            tok_ext_dst,
            cand_feat_dst,
            v73_shared_ptr
        );
    }
    for (int i = 0; i < lc; ++i) {
        cand_actions_dst[i] = static_cast<std::int32_t>(static_cast<mahcu::u8>(d_tmp[i * 16]));
    }
    for (int i = lc; i < kExtV72MaxCands; ++i) {
        cand_actions_dst[i] = -1;
    }
}

inline void pad_v72_tail(
    int n_active,
    int b_pad,
    mahcu::u16* tok_pad128,
    mahcu::u32* events_u32,
    mahcu::i32* event_lens,
    mahcu::i8* desc_bk,
    mahcu::i32* legal_counts,
    int wire_version = mahcu::kWireVersionV72,
    mahcu::u16* tok_ext = nullptr,
    mahcu::u16* cand_feat = nullptr,
    int max_events_override = -1
) noexcept {
    if (b_pad <= n_active) {
        return;
    }
    const std::size_t off = static_cast<std::size_t>(std::max(0, n_active));
    const std::size_t tail = static_cast<std::size_t>(b_pad) - off;
    const std::size_t evu = static_cast<std::size_t>(
        (max_events_override > 0) ? max_events_override
                                  : hydra3::tpu_host::max_events_for_wire(wire_version)
    );
    std::memset(tok_pad128 + off * 39U * 128U, 0, tail * 39U * 128U * sizeof(mahcu::u16));
    if (tok_ext != nullptr) {
        std::memset(
            tok_ext + off * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73),
            0,
            tail * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73) *
                sizeof(mahcu::u16)
        );
    }
    if (cand_feat != nullptr) {
        std::memset(
            cand_feat + off * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73),
            0,
            tail * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73) *
                sizeof(mahcu::u16)
        );
    }
    std::memset(events_u32 + off * evu, 0, tail * evu * sizeof(mahcu::u32));
    std::memset(event_lens + off, 0, tail * sizeof(mahcu::i32));
    std::memset(desc_bk + off * 32U * 16U, 0, tail * 32U * 16U);
    std::fill_n(legal_counts + off, tail, static_cast<mahcu::i32>(1));
}

inline void pad_mortal_tail(
    int n_active,
    int b_pad,
    float* obs_nlc,
    std::uint8_t* mask46
) noexcept {
    if (b_pad <= n_active) {
        return;
    }
    const std::size_t off = static_cast<std::size_t>(std::max(0, n_active));
    const std::size_t tail = static_cast<std::size_t>(b_pad) - off;
    std::memset(
        obs_nlc + off * static_cast<std::size_t>(kMortalObsFloats),
        0,
        tail * static_cast<std::size_t>(kMortalObsFloats) * sizeof(float)
    );
    std::uint8_t* m_ptr = mask46 + off * static_cast<std::size_t>(kMortalActSpace);
    std::memset(m_ptr, 0, tail * static_cast<std::size_t>(kMortalActSpace));
    for (std::size_t i = 0U; i < tail; ++i) {
        m_ptr[i * static_cast<std::size_t>(kMortalActSpace) + 45U] = 1U;
    }
}

inline void pad_mortal_packed_tail(
    int n_active,
    int b_pad,
    std::uint32_t* obs_bin,
    float* obs_cont,
    std::uint8_t* mask46
) noexcept {
    if (b_pad <= n_active) {
        return;
    }
    const std::size_t off = static_cast<std::size_t>(std::max(0, n_active));
    const std::size_t tail = static_cast<std::size_t>(b_pad) - off;
    std::memset(
        obs_bin + off * static_cast<std::size_t>(kMortalPackedBinU32s),
        0,
        tail * static_cast<std::size_t>(kMortalPackedBinU32s) * sizeof(std::uint32_t)
    );
    std::memset(
        obs_cont + off * static_cast<std::size_t>(kMortalPackedContFloats),
        0,
        tail * static_cast<std::size_t>(kMortalPackedContFloats) * sizeof(float)
    );
    std::uint8_t* m_ptr = mask46 + off * static_cast<std::size_t>(kMortalActSpace);
    std::memset(m_ptr, 0, tail * static_cast<std::size_t>(kMortalActSpace));
    for (std::size_t i = 0U; i < tail; ++i) {
        m_ptr[i * static_cast<std::size_t>(kMortalActSpace) + 45U] = 1U;
    }
}

// Bit-exact match for Python `_pack_v71_cands_4words_u32`: packs one slot's [40, 16] i8
// descriptors + valid bit into the [4, b_opp, 40] uint32 planar layout (plane_stride = b_opp * 40).
inline void pack_v71_cand_words_u32_slot(
    const mahcu::i8* cands_i8_40x16,
    int n_legal,
    std::size_t slot,
    std::size_t plane_stride,
    std::uint32_t* out_words_4xBx40
) noexcept {
    constexpr std::size_t kCands = static_cast<std::size_t>(kV71MaxLegalCands);
    const std::size_t base = slot * kCands;
    std::uint32_t* w0_dst = out_words_4xBx40 + base;
    std::uint32_t* w1_dst = w0_dst + plane_stride;
    std::uint32_t* w2_dst = w1_dst + plane_stride;
    std::uint32_t* w3_dst = w2_dst + plane_stride;

    auto pack_byte = [](mahcu::i8 v) noexcept -> std::uint32_t {
        const int clamped = std::clamp(static_cast<int>(v), -1, 63);
        return static_cast<std::uint32_t>(
            static_cast<std::uint8_t>(static_cast<std::int8_t>(clamped))
        );
    };

    for (int k = 0; k < kV71MaxLegalCands; ++k) {
        const mahcu::i8* row =
            cands_i8_40x16 + static_cast<std::size_t>(k) * static_cast<std::size_t>(kV71CandWidth);
        const std::uint32_t valid_bit = (k < n_legal) ? 1U : 0U;
        const auto ku = static_cast<std::size_t>(k);
        w0_dst[ku] = valid_bit | (pack_byte(row[1]) << 8U) | (pack_byte(row[2]) << 16U) |
            (pack_byte(row[3]) << 24U);
        w1_dst[ku] = pack_byte(row[4]) | (pack_byte(row[5]) << 8U) | (pack_byte(row[6]) << 16U) |
            (pack_byte(row[7]) << 24U);
        w2_dst[ku] = pack_byte(row[8]) | (pack_byte(row[9]) << 8U) | (pack_byte(row[10]) << 16U) |
            (pack_byte(row[11]) << 24U);
        w3_dst[ku] = pack_byte(row[12]) | (pack_byte(row[13]) << 8U) | (pack_byte(row[14]) << 16U) |
            (pack_byte(row[15]) << 24U);
    }
}

inline void pad_v71_cand_words_u32_tail(
    int n_active,
    int b_pad,
    std::uint32_t* out_words_4xBx40
) noexcept {
    if (b_pad <= n_active || out_words_4xBx40 == nullptr) {
        return;
    }
    constexpr std::size_t kCands = static_cast<std::size_t>(kV71MaxLegalCands);
    const std::size_t start = static_cast<std::size_t>(std::max(0, n_active));
    const std::size_t tail = static_cast<std::size_t>(b_pad) - start;
    const std::size_t plane_stride = static_cast<std::size_t>(b_pad) * kCands;
    const std::size_t tail_off = start * kCands;
    const std::size_t tail_bytes = tail * kCands * sizeof(std::uint32_t);
    for (std::size_t p = 0U; p < 4U; ++p) {
        std::memset(out_words_4xBx40 + p * plane_stride + tail_off, 0, tail_bytes);
    }
}

// Single unified worker pool for ExtEvalPool (eliminates 88-thread double-pool oversubscription
// and passes worker index `wid` for lock-free per-thread MortalThreadCache & combat accumulators).
class ExtWorkPool {
public:
    explicit ExtWorkPool(int n_threads) : n_(std::max(1, n_threads)) {
        if (n_ > 1) {
            workers_.reserve(static_cast<std::size_t>(n_ - 1));
            for (int t = 1; t < n_; ++t) {
                workers_.emplace_back([this, t] {
                    worker_main(t);
                });
            }
        }
    }

    ~ExtWorkPool() {
        if (n_ > 1) {
            stop_.store(true, std::memory_order_release);
            epoch_.fetch_add(1U, std::memory_order_release);
            epoch_.notify_all();
            for (auto& w : workers_) {
                if (w.joinable()) {
                    w.join();
                }
            }
        }
    }

    ExtWorkPool(const ExtWorkPool&) = delete;
    ExtWorkPool& operator=(const ExtWorkPool&) = delete;

    template <typename Fn>
    void parallel_for_indexed(int total, int chunk, const Fn& fn) {
        if (total <= 0) {
            return;
        }
        const int eff_chunk = std::max(1, chunk);
        if (n_ <= 1 || total <= eff_chunk) {
            fn(0, 0, total);
            return;
        }
        bool expected = false;
        if (!busy_.compare_exchange_strong(
                expected,
                true,
                std::memory_order_acq_rel,
                std::memory_order_acquire
            )) {
            throw std::logic_error("ExtWorkPool: concurrent or nested reentrancy detected");
        }

        struct BusyGuard {
            std::atomic<bool>& flag;

            ~BusyGuard() {
                flag.store(false, std::memory_order_release);
            }
        } guard{busy_};

        job_ctx_ = static_cast<const void*>(&fn);
        job_trampoline_ = [](const void* ctx, int wid, int lo, int hi) {
            (*static_cast<const Fn*>(ctx))(wid, lo, hi);
        };
        total_ = total;
        chunk_ = eff_chunk;
        first_exc_ = nullptr;
        next_.store(0, std::memory_order_relaxed);
        remaining_.store(n_ - 1, std::memory_order_release);

        epoch_.fetch_add(1U, std::memory_order_release);
        epoch_.notify_all();

        run_loop(0);

        int rem = remaining_.load(std::memory_order_acquire);
        for (int spin = 0; rem > 0 && spin < 256; ++spin) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
            rem = remaining_.load(std::memory_order_acquire);
        }
        while (rem > 0) {
            remaining_.wait(rem, std::memory_order_acquire);
            rem = remaining_.load(std::memory_order_acquire);
        }
        if (first_exc_) {
            std::exception_ptr ex = first_exc_;
            first_exc_ = nullptr;
            std::rethrow_exception(ex);
        }
    }

    template <typename Fn>
    void parallel_for_dynamic(int total, int chunk, const Fn& fn) {
        parallel_for_indexed(total, chunk, [&](int /*wid*/, int lo, int hi) {
            fn(lo, hi);
        });
    }

    [[nodiscard]] int num_threads() const noexcept {
        return n_;
    }

private:
    void worker_main(int wid) {
        std::uint32_t seen = 0U;
        while (true) {
            std::uint32_t cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen) {
                for (int spin = 0; spin < 256 && cur == seen; ++spin) {
#if defined(__x86_64__) || defined(__i386__)
                    __builtin_ia32_pause();
#endif
                    cur = epoch_.load(std::memory_order_acquire);
                }
            }
            while (cur == seen) {
                epoch_.wait(seen, std::memory_order_acquire);
                cur = epoch_.load(std::memory_order_acquire);
            }
            seen = cur;
            if (stop_.load(std::memory_order_acquire)) {
                break;
            }
            run_loop(wid);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                remaining_.notify_one();
            }
        }
    }

    void run_loop(int wid) noexcept {
        const int tot = total_;
        const int ch = chunk_;
        const void* ctx = job_ctx_;
        auto tramp = job_trampoline_;
        try {
            while (true) {
                const int lo = next_.fetch_add(ch, std::memory_order_relaxed);
                if (lo >= tot) {
                    break;
                }
                const int hi = std::min(lo + ch, tot);
                tramp(ctx, wid, lo, hi);
            }
        } catch (...) {
            next_.store(tot, std::memory_order_relaxed);
            const std::lock_guard<std::mutex> lock(exc_mu_);
            if (!first_exc_) {
                first_exc_ = std::current_exception();
            }
        }
    }

    int n_ = 1;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<std::uint32_t> epoch_{0U};
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<int> next_{0};
    std::atomic<bool> stop_{false};
    std::atomic<bool> busy_{false};
    std::mutex exc_mu_;
    std::exception_ptr first_exc_{};
    int total_ = 0;
    int chunk_ = 8;
    const void* job_ctx_ = nullptr;
    void (*job_trampoline_)(const void*, int, int, int) = nullptr;
};

struct alignas(64) WorkerCombatAccum {
    std::array<std::array<std::uint64_t, kExtCombatSlots>, 2> cb{};
};

struct alignas(64) WorkerSh3CacheTag {
    int last_job = -1;
};

struct MortalSh3D1Owner {
    int job_idx = 0;
    int cand_idx = 0;
};

struct MortalEncodeTarget {
    const int* lanes = nullptr;
    const int* dst_slots = nullptr;
    int n_nn = 0;
    std::uint32_t* obs_bin = nullptr;
    float* obs_cont = nullptr;
    float* obs_unpacked = nullptr;
    std::uint8_t* mask46 = nullptr;
};

struct HeroEncodeTarget {
    const int* lanes = nullptr;
    const int* dst_slots = nullptr;
    const std::uint8_t* slot_policy = nullptr;
    int n_hero = 0;
    int wire_version = mahcu::kWireVersionV72;
    int wire_version_b = mahcu::kWireVersionV72;
    int max_events = mahcu::kMaxEventsV72;
    mahcu::u16* tok_pad128 = nullptr;
    mahcu::u16* tok_ext = nullptr;
    mahcu::u16* cand_feat = nullptr;
    mahcu::u32* events_u32 = nullptr;
    mahcu::i32* event_lens = nullptr;
    mahcu::i8* desc_bk = nullptr;
    std::int32_t* cand_actions = nullptr;
    mahcu::i32* legal_counts = nullptr;
};

struct EpsCopyChunk {
    std::byte* dst = nullptr;
    const std::byte* src = nullptr;
    std::size_t copy_bytes = 0;
    std::byte* pad_dst = nullptr;
    std::size_t pad_bytes = 0;
};

inline constexpr std::size_t align128_elems(std::size_t n) noexcept {
    return (n + 127U) & ~std::size_t{127U};
}

}  // namespace ext_pool_detail

struct EpsFlatSlice {
    std::size_t start = 0;
    std::size_t end = 0;
};

// Dtype-pure 128-element-aligned flat 1D H2D layout for Epsilon-Prism v760.
// Packs all 18 batch tensors into 3 contiguous 1D slabs (flat_i32, flat_f32, flat_i16) with
// zero cross-dtype bitcasts and zero 2D/3D PJRT host transposes.
struct EpsFlatLayout {
    int bsz = 0;
    int max_ev = 0;
    int max_tr = 0;
    int max_act = 0;
    bool rel_attr_only = true;

    EpsFlatSlice round_cat{};
    EpsFlatSlice seat_cat{};
    EpsFlatSlice tile_cat{};
    EpsFlatSlice event_cat{};
    EpsFlatSlice n_events{};
    EpsFlatSlice trans_cat{};
    EpsFlatSlice trans_code{};
    EpsFlatSlice n_trans{};
    EpsFlatSlice action_col{};
    EpsFlatSlice n_actions{};
    std::size_t total_i32 = 0;

    EpsFlatSlice round_scalar{};
    EpsFlatSlice seat_scalar{};
    EpsFlatSlice event_scalar{};
    EpsFlatSlice trans_scalar{};
    EpsFlatSlice discard_exact{};
    EpsFlatSlice action_exact{};
    EpsFlatSlice prior{};
    std::size_t total_f32 = 0;

    EpsFlatSlice rel{};
    std::size_t total_i16 = 0;
};

inline EpsFlatLayout compute_eps_flat_layout(
    int bsz,
    int max_ev,
    int max_tr,
    int max_act,
    bool rel_attr_only
) {
    if (bsz < 0 || max_ev < 0 || max_tr < 0 || max_act < 0) {
        throw std::invalid_argument("compute_eps_flat_layout: dimensions must be non-negative");
    }
    EpsFlatLayout L{};
    L.bsz = bsz;
    L.max_ev = max_ev;
    L.max_tr = max_tr;
    L.max_act = max_act;
    L.rel_attr_only = rel_attr_only;

    const auto B = static_cast<std::size_t>(bsz);
    const auto E = static_cast<std::size_t>(max_ev);
    const auto S = static_cast<std::size_t>(kEpsFixed + max_ev);
    const auto T = static_cast<std::size_t>(max_tr);
    const auto A = static_cast<std::size_t>(max_act);

    auto take = [](std::size_t& cur, std::size_t raw) noexcept -> EpsFlatSlice {
        const std::size_t s = cur;
        cur = s + ext_pool_detail::align128_elems(raw);
        return EpsFlatSlice{s, s + raw};
    };

    std::size_t cur_i32 = 0;
    L.round_cat = take(cur_i32, B * static_cast<std::size_t>(kEpsRoundCatW));
    L.seat_cat = take(cur_i32, B * 4U * static_cast<std::size_t>(kEpsSeatCatW));
    L.tile_cat = take(cur_i32, B * 34U * static_cast<std::size_t>(kEpsTileCatW));
    L.event_cat = take(cur_i32, B * E * static_cast<std::size_t>(kEpsEventCatW));
    L.n_events = take(cur_i32, B);
    L.trans_cat = take(cur_i32, B * T * static_cast<std::size_t>(kEpsTransCatW));
    L.trans_code = take(cur_i32, B * T * static_cast<std::size_t>(kEpsFixed));
    L.n_trans = take(cur_i32, B);
    L.action_col = take(cur_i32, B * A * static_cast<std::size_t>(kEpsActionColW));
    L.n_actions = take(cur_i32, B);
    L.total_i32 = cur_i32;

    std::size_t cur_f32 = 0;
    L.round_scalar = take(cur_f32, B);
    L.seat_scalar = take(cur_f32, B * 4U * static_cast<std::size_t>(kEpsSeatScalarW));
    L.event_scalar = take(cur_f32, B * E);
    L.trans_scalar = take(cur_f32, B * T * static_cast<std::size_t>(kEpsTransScalarW));
    L.discard_exact = take(cur_f32, B * T * static_cast<std::size_t>(kEpsDiscardExactW));
    L.action_exact = take(cur_f32, B * A * static_cast<std::size_t>(kEpsActionExactW));
    L.prior = take(cur_f32, B * A);
    L.total_f32 = cur_f32;

    std::size_t cur_i16 = 0;
    const std::size_t rel_raw =
        rel_attr_only ? (B * S * static_cast<std::size_t>(kEpsRelAttrW)) : (B * S * S * 2U);
    L.rel = take(cur_i16, rel_raw);
    L.total_i16 = cur_i16;
    return L;
}

struct EpsFlatPack {
    bool valid = false;
    EpsFlatLayout layout{};
    std::size_t cap_i32 = 0;
    std::size_t cap_f32 = 0;
    std::size_t cap_i16 = 0;
    hydra3::tpu_host::AlignedSlab<std::int32_t> flat_i32;
    hydra3::tpu_host::AlignedSlab<float> flat_f32;
    hydra3::tpu_host::AlignedSlab<std::int16_t> flat_i16;

    void ensure(const EpsFlatLayout& L) {
        layout = L;
        const std::size_t need_i32 = std::max<std::size_t>(128U, L.total_i32);
        const std::size_t need_f32 = std::max<std::size_t>(128U, L.total_f32);
        const std::size_t need_i16 = std::max<std::size_t>(128U, L.total_i16);
        if (cap_i32 < need_i32) {
            cap_i32 = need_i32;
            flat_i32.allocate(cap_i32);
        }
        if (cap_f32 < need_f32) {
            cap_f32 = need_f32;
            flat_f32.allocate(cap_f32);
        }
        if (cap_i16 < need_i16) {
            cap_i16 = need_i16;
            flat_i16.allocate(cap_i16);
        }
    }
};

// Exact C++ mirror of `eps_pack_2d_spec` / `pack_eps_dict_to_2d` in `epsilon_vmem.py`:
// 8-row-aligned, 256-col T(8,128)-native 2D slabs eliminating 100% of TPU VMEM evictions
// and XLA 1D->3D reshapes/pads/transposes.
struct Eps2DLayout {
    int bsz = 0;
    int b_pad = 0;
    int max_ev = 0;
    int max_tr = 0;
    int max_act = 0;
    int s_len = 0;
    int s128 = 0;
    int s_chunks = 0;
    int bg = 0;
    int n_tiles = 0;
    int n_t_256 = 0;
    int e_per_blk = 0;
    int e_slot = 0;
    int n_e_256 = 0;
    int n_scl_rows = 0;
    int n_ra_256 = 0;
    int t_slot = 0;
    int g_pack = 0;
    int n_super = 0;
    int n_sp4 = 0;
    int n_oct = 0;
    int n_b256 = 0;
    int n_meta_rows = 0;

    // Row offsets in units of 256-element rows.
    int gp_cat_r0 = 0;
    int t_cat_r0 = 0;
    int e_cat_r0 = 0;
    int tc_st_r0 = 0;
    int cand_cat_st_r0 = 0;
    int ac_4g_r0 = 0;
    int meta_r0 = 0;
    int total_i32_rows = 0;

    int scl_st_r0 = 0;
    int cand_cont_st_r0 = 0;
    int ae_4g_r0 = 0;
    int total_f32_rows = 0;

    int ra_i16_r0 = 0;
    int total_i16_rows = 0;
};

inline int eps_2d_align_up(int val, int align) noexcept {
    return ((val + align - 1) / align) * align;
}

inline int eps_2d_choose_bt(int count, int max_bt) noexcept {
    int bt = std::min(max_bt, std::max(1, count));
    while (bt > 1) {
        if ((count % bt) == 0) {
            return bt;
        }
        bt /= 2;
    }
    return 1;
}

inline Eps2DLayout compute_eps_2d_layout(int bsz, int max_ev, int max_tr, int max_act) {
    if (bsz <= 0 || max_ev < 0 || max_ev > 128 || max_tr <= 0 || max_tr > 128 || max_act <= 0 ||
        max_act > 63) {
        throw std::invalid_argument(
            "compute_eps_2d_layout requires B>0, 0<=E<=128, 0<T<=128, 0<A<=63"
        );
    }
    Eps2DLayout L{};
    L.bsz = bsz;
    L.max_ev = max_ev;
    L.max_tr = max_tr;
    L.max_act = max_act;
    L.s_len = kEpsFixed + max_ev;
    L.s128 = eps_2d_align_up(L.s_len, 128);
    L.s_chunks = L.s128 / 128;
    L.b_pad = eps_2d_align_up(bsz, 8);
    L.bg = eps_2d_choose_bt(L.b_pad, (L.s_len <= 128) ? 16 : 8);
    L.n_tiles = L.b_pad / L.bg;
    L.n_t_256 = L.bg / 4;
    const bool has_e = (max_ev > 0);
    L.e_per_blk = (max_ev <= 32) ? 4 : ((max_ev <= 64) ? 2 : 1);
    L.e_slot = 128 / L.e_per_blk;
    const int n_e_blk = has_e ? (L.bg / L.e_per_blk) : 2;
    L.n_e_256 = n_e_blk / 2;
    L.n_scl_rows = has_e ? 16 : 8;
    L.n_ra_256 = (L.s_chunks == 1) ? (L.bg / 2) : L.bg;
    if (max_tr <= 32) {
        L.t_slot = 32;
        L.g_pack = 8;
    } else if (max_tr <= 64) {
        L.t_slot = 64;
        L.g_pack = 4;
    } else {
        L.t_slot = 128;
        L.g_pack = 2;
    }
    L.n_super = L.b_pad / L.g_pack;
    L.n_sp4 = L.b_pad / 4;
    L.n_oct = L.b_pad / 8;
    L.n_b256 = std::max(1, (L.b_pad + 255) / 256);
    L.n_meta_rows = eps_2d_align_up(2 * L.n_b256, 8);

    int r = 0;
    L.gp_cat_r0 = r;
    r += L.n_tiles * 24;
    L.t_cat_r0 = r;
    r += L.n_tiles * L.n_t_256 * 24;
    L.e_cat_r0 = r;
    r += has_e ? (L.n_tiles * L.n_e_256 * 16) : 0;
    L.tc_st_r0 = r;
    r += L.n_super * 40;
    L.cand_cat_st_r0 = r;
    r += L.n_super * 24;
    L.ac_4g_r0 = r;
    r += L.n_sp4 * 8;
    L.meta_r0 = r;
    r += L.n_meta_rows;
    L.total_i32_rows = r;

    r = 0;
    L.scl_st_r0 = r;
    r += L.n_tiles * L.n_scl_rows;
    L.cand_cont_st_r0 = r;
    r += L.n_super * 16;
    L.ae_4g_r0 = r;
    r += L.n_sp4 * 16;
    L.total_f32_rows = r;

    L.ra_i16_r0 = 0;
    L.total_i16_rows = L.n_tiles * L.n_ra_256 * 16;
    return L;
}

struct Eps2DPack {
    bool valid = false;
    Eps2DLayout layout{};
    std::size_t cap_i32 = 0;
    std::size_t cap_f32 = 0;
    std::size_t cap_i16 = 0;
    hydra3::tpu_host::AlignedSlab<std::int32_t> i32_2d;
    hydra3::tpu_host::AlignedSlab<float> f32_2d;
    hydra3::tpu_host::AlignedSlab<std::int16_t> i16_2d;

    void ensure(const Eps2DLayout& L) {
        layout = L;
        const std::size_t need_i32 =
            std::max<std::size_t>(256U, static_cast<std::size_t>(L.total_i32_rows) * 256U);
        const std::size_t need_f32 =
            std::max<std::size_t>(256U, static_cast<std::size_t>(L.total_f32_rows) * 256U);
        const std::size_t need_i16 =
            std::max<std::size_t>(256U, static_cast<std::size_t>(L.total_i16_rows) * 256U);
        if (cap_i32 < need_i32) {
            cap_i32 = need_i32;
            i32_2d.allocate(cap_i32);
        }
        if (cap_f32 < need_f32) {
            cap_f32 = need_f32;
            f32_2d.allocate(cap_f32);
        }
        if (cap_i16 < need_i16) {
            cap_i16 = need_i16;
            i16_2d.allocate(cap_i16);
        }
    }
};

// Pre-bound per-item 2D packer state so Main + Straggler 2D packs and parallel padded-tail
// zeroing fuse into a single ExtWorkPool dispatch with zero redundant zero-row transposes.
struct Eps2DPackJob {
    bool valid = false;
    bool sparse_tail = false;
    Eps2DLayout L{};
    int n_valid = 0;
    std::int32_t* i32_ptr = nullptr;
    float* f32_ptr = nullptr;
    std::int16_t* i16_ptr = nullptr;
    const std::int32_t* rc_src = nullptr;
    const float* rs_src = nullptr;
    const std::int32_t* sc_src = nullptr;
    const float* ss_src = nullptr;
    const std::int32_t* tc_src = nullptr;
    const std::int32_t* ec_src = nullptr;
    const float* es_src = nullptr;
    const std::int16_t* ra_src = nullptr;
    const std::int32_t* tcat_src = nullptr;
    const float* tscl_src = nullptr;
    const std::int32_t* tcod_src = nullptr;
    const float* dex_src = nullptr;
    const std::int32_t* acol_src = nullptr;
    const float* aex_src = nullptr;
    const float* prio_src = nullptr;
    const std::int32_t* n_events_src = nullptr;
    const std::int32_t* n_trans_src = nullptr;
    const std::int32_t* n_actions_src = nullptr;

    [[nodiscard]] int total_items() const noexcept {
        return valid ? (L.n_tiles + L.n_super + L.n_sp4) : 0;
    }

    bool prepare(
        const EpsilonBatchBuffers& eb,
        int b_pad_in,
        int n_valid_in,
        Eps2DPack& out,
        bool use_sparse_tail = false
    ) {
        if (!eb.rel_attr_only || b_pad_in <= 0 || eb.max_ev < 0 || eb.max_ev > 128 ||
            eb.max_tr <= 0 || eb.max_tr > 128 || eb.max_act <= 0 || eb.max_act > 63) {
            out.valid = false;
            valid = false;
            return false;
        }
        L = compute_eps_2d_layout(b_pad_in, eb.max_ev, eb.max_tr, eb.max_act);
        out.ensure(L);
        out.valid = true;
        valid = true;
        sparse_tail = use_sparse_tail;
        n_valid = std::clamp((n_valid_in < 0) ? L.bsz : n_valid_in, 0, L.bsz);

        i32_ptr = out.i32_2d.ptr;
        f32_ptr = out.f32_2d.ptr;
        i16_ptr = out.i16_2d.ptr;

        rc_src = eb.round_cat.data();
        rs_src = eb.round_scalar.data();
        sc_src = eb.seat_cat.data();
        ss_src = eb.seat_scalar.data();
        tc_src = eb.tile_cat.data();
        ec_src = eb.event_cat.data();
        es_src = eb.event_scalar.data();
        ra_src = eb.rel_attr.data();
        tcat_src = eb.trans_cat.data();
        tscl_src = eb.trans_scalar.data();
        tcod_src = eb.trans_code.data();
        dex_src = eb.discard_exact.data();
        acol_src = eb.action_col.data();
        aex_src = eb.action_exact.data();
        prio_src = eb.prior.data();
        n_events_src = eb.n_events.data();
        n_trans_src = eb.n_trans.data();
        n_actions_src = eb.n_actions.data();

        // 6. Meta block [n_meta_rows, 256]: tiny (< 1 us), populate inline using valid prefix only.
        std::int32_t* const meta_base = i32_ptr + static_cast<std::size_t>(L.meta_r0) * 256U;
        std::memset(
            meta_base,
            0,
            static_cast<std::size_t>(L.n_meta_rows) * 256U * sizeof(std::int32_t)
        );
        if (n_valid > 0) {
            std::memcpy(
                meta_base,
                n_events_src,
                static_cast<std::size_t>(n_valid) * sizeof(std::int32_t)
            );
            std::memcpy(
                meta_base + static_cast<std::size_t>(L.n_b256) * 256U,
                n_actions_src,
                static_cast<std::size_t>(n_valid) * sizeof(std::int32_t)
            );
        }
        return true;
    }

    void run_item(int idx) const noexcept {
        const int max_ev = L.max_ev;
        const int max_tr = L.max_tr;
        const int max_act = L.max_act;
        const int s_len = L.s_len;
        const int bg = L.bg;
        const int n_tiles = L.n_tiles;
        const int n_t_256 = L.n_t_256;
        const int e_slot = L.e_slot;
        const int n_e_256 = L.n_e_256;
        const int g_per_e256 = 2 * L.e_per_blk;
        const int n_scl_rows = L.n_scl_rows;
        const int n_ra_256 = L.n_ra_256;
        const int s_chunks = L.s_chunks;
        const int t_slot = L.t_slot;
        const int g_pack = L.g_pack;
        const int n_super = L.n_super;

        if (idx < n_tiles) {
            const int tile = idx;
            const int g0 = tile * bg;

            // 1. gp_cat [n_tiles, 24, 256]
            std::int32_t* const gp =
                i32_ptr + static_cast<std::size_t>(L.gp_cat_r0 + tile * 24) * 256U;
            std::memset(gp, 0, 24U * 256U * sizeof(std::int32_t));
            for (int gi = 0; gi < bg; ++gi) {
                const int g = g0 + gi;
                if (g >= n_valid) {
                    break;
                }
                const std::int32_t* const rrow =
                    rc_src + static_cast<std::size_t>(g) * static_cast<std::size_t>(kEpsRoundCatW);
                for (int c = 0; c < kEpsRoundCatW; ++c) {
                    gp[static_cast<std::size_t>(c) * 256U + static_cast<std::size_t>(gi)] = rrow[c];
                }
                const std::int32_t* const sbase = sc_src +
                    static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kEpsSeatCatW);
                const int scol0 = 144 + gi * 4;
                for (int seat = 0; seat < 4; ++seat) {
                    const std::int32_t* const srow = sbase +
                        static_cast<std::size_t>(seat) * static_cast<std::size_t>(kEpsSeatCatW);
                    const auto col = static_cast<std::size_t>(scol0 + seat);
                    for (int c = 0; c < kEpsSeatCatW; ++c) {
                        gp[static_cast<std::size_t>(c) * 256U + col] = srow[c];
                    }
                }
            }

            // 2. t_cat [n_tiles, n_t_256, 24, 256]
            for (int tb = 0; tb < n_t_256; ++tb) {
                std::int32_t* const tv = i32_ptr +
                    static_cast<std::size_t>(L.t_cat_r0 + (tile * n_t_256 + tb) * 24) * 256U;
                std::memset(tv, 0, 24U * 256U * sizeof(std::int32_t));
                for (int half = 0; half < 2; ++half) {
                    for (int pg = 0; pg < 2; ++pg) {
                        const int g = g0 + tb * 4 + half * 2 + pg;
                        if (g >= n_valid) {
                            continue;
                        }
                        const std::int32_t* const tbase = tc_src +
                            static_cast<std::size_t>(g) * 34U *
                                static_cast<std::size_t>(kEpsTileCatW);
                        const int col0 = half * 128 + pg * 34;
                        for (int ti = 0; ti < 34; ++ti) {
                            const std::int32_t* const trow = tbase +
                                static_cast<std::size_t>(ti) *
                                    static_cast<std::size_t>(kEpsTileCatW);
                            const auto col = static_cast<std::size_t>(col0 + ti);
                            for (int c = 0; c < kEpsTileCatW; ++c) {
                                tv[static_cast<std::size_t>(c) * 256U + col] = trow[c];
                            }
                        }
                    }
                }
            }

            // 3. e_cat [n_tiles, n_e_256, 16, 256]
            if (max_ev > 0) {
                for (int eb_i = 0; eb_i < n_e_256; ++eb_i) {
                    std::int32_t* const ev_dst = i32_ptr +
                        static_cast<std::size_t>(L.e_cat_r0 + (tile * n_e_256 + eb_i) * 16) * 256U;
                    std::memset(ev_dst, 0, 16U * 256U * sizeof(std::int32_t));
                    for (int jg = 0; jg < g_per_e256; ++jg) {
                        const int g = g0 + eb_i * g_per_e256 + jg;
                        if (g >= n_valid) {
                            break;
                        }
                        const int ev_lim =
                            sparse_tail ? std::clamp(n_events_src[g], 0, max_ev) : max_ev;
                        const std::int32_t* const ebase = ec_src +
                            static_cast<std::size_t>(g) * static_cast<std::size_t>(max_ev) *
                                static_cast<std::size_t>(kEpsEventCatW);
                        const int col0 = jg * e_slot;
                        for (int e = 0; e < ev_lim; ++e) {
                            const std::int32_t* const erow = ebase +
                                static_cast<std::size_t>(e) *
                                    static_cast<std::size_t>(kEpsEventCatW);
                            const auto col = static_cast<std::size_t>(col0 + e);
                            for (int c = 0; c < kEpsEventCatW; ++c) {
                                ev_dst[static_cast<std::size_t>(c) * 256U + col] = erow[c];
                            }
                        }
                    }
                }
            }

            // 7. scl_st [n_tiles, n_scl_rows, 256]
            float* const scl =
                f32_ptr + static_cast<std::size_t>(L.scl_st_r0 + tile * n_scl_rows) * 256U;
            std::memset(scl, 0, static_cast<std::size_t>(n_scl_rows) * 256U * sizeof(float));
            for (int gi = 0; gi < bg; ++gi) {
                const int g = g0 + gi;
                if (g >= n_valid) {
                    break;
                }
                scl[static_cast<std::size_t>(gi)] = rs_src[g];
                const float* const ss_g = ss_src +
                    static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kEpsSeatScalarW);
                const int scol0 = 144 + gi * 4;
                for (int seat = 0; seat < 4; ++seat) {
                    const auto col = static_cast<std::size_t>(scol0 + seat);
                    scl[256U + col] = ss_g[seat * 2];
                    scl[512U + col] = ss_g[seat * 2 + 1];
                }
            }
            if (max_ev > 0) {
                for (int eb_i = 0; eb_i < n_e_256; ++eb_i) {
                    float* const row_dst = scl + static_cast<std::size_t>(8 + eb_i) * 256U;
                    for (int jg = 0; jg < g_per_e256; ++jg) {
                        const int g = g0 + eb_i * g_per_e256 + jg;
                        if (g >= n_valid) {
                            break;
                        }
                        const int ev_lim =
                            sparse_tail ? std::clamp(n_events_src[g], 0, max_ev) : max_ev;
                        if (ev_lim > 0) {
                            std::memcpy(
                                row_dst + static_cast<std::size_t>(jg * e_slot),
                                es_src +
                                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_ev),
                                static_cast<std::size_t>(ev_lim) * sizeof(float)
                            );
                        }
                    }
                }
            }

            // 10. ra_i16 [n_tiles, n_ra_256, 16, 256]
            for (int rb = 0; rb < n_ra_256; ++rb) {
                std::int16_t* const rv = i16_ptr +
                    static_cast<std::size_t>(L.ra_i16_r0 + (tile * n_ra_256 + rb) * 16) * 256U;
                std::memset(rv, 0, 16U * 256U * sizeof(std::int16_t));
                if (s_chunks == 1) {
                    for (int half = 0; half < 2; ++half) {
                        const int g = g0 + rb * 2 + half;
                        if (g >= n_valid) {
                            break;
                        }
                        const int s_lim = sparse_tail
                            ? std::min(kEpsFixed + std::clamp(n_events_src[g], 0, max_ev), s_len)
                            : s_len;
                        const std::int16_t* const rbase = ra_src +
                            static_cast<std::size_t>(g) * static_cast<std::size_t>(s_len) *
                                static_cast<std::size_t>(kEpsRelAttrW);
                        const int col0 = half * 128;
                        for (int s = 0; s < s_lim; ++s) {
                            const std::int16_t* const srow = rbase +
                                static_cast<std::size_t>(s) *
                                    static_cast<std::size_t>(kEpsRelAttrW);
                            const auto col = static_cast<std::size_t>(col0 + s);
                            for (int c = 0; c < kEpsRelAttrW; ++c) {
                                rv[static_cast<std::size_t>(c) * 256U + col] = srow[c];
                            }
                        }
                    }
                } else {
                    const int g = g0 + rb;
                    if (g < n_valid) {
                        const int s_lim = sparse_tail
                            ? std::min(kEpsFixed + std::clamp(n_events_src[g], 0, max_ev), s_len)
                            : s_len;
                        const std::int16_t* const rbase = ra_src +
                            static_cast<std::size_t>(g) * static_cast<std::size_t>(s_len) *
                                static_cast<std::size_t>(kEpsRelAttrW);
                        for (int s = 0; s < s_lim; ++s) {
                            const std::int16_t* const srow = rbase +
                                static_cast<std::size_t>(s) *
                                    static_cast<std::size_t>(kEpsRelAttrW);
                            const auto col = static_cast<std::size_t>(s);
                            for (int c = 0; c < kEpsRelAttrW; ++c) {
                                rv[static_cast<std::size_t>(c) * 256U + col] = srow[c];
                            }
                        }
                    }
                }
            }
        } else if (idx < n_tiles + n_super) {
            const int sup = idx - n_tiles;
            const int g0 = sup * g_pack;

            // 4a. tc_st [n_super, 40, 256]
            std::int32_t* const tc_v =
                i32_ptr + static_cast<std::size_t>(L.tc_st_r0 + sup * 40) * 256U;
            std::memset(tc_v, 0, 40U * 256U * sizeof(std::int32_t));
            // 4b. cand_cat_st [n_super, 24, 256]
            std::int32_t* const cc_v =
                i32_ptr + static_cast<std::size_t>(L.cand_cat_st_r0 + sup * 24) * 256U;
            std::memset(cc_v, 0, 24U * 256U * sizeof(std::int32_t));
            // 8. cand_cont_st [n_super, 16, 256]
            float* const cf_v =
                f32_ptr + static_cast<std::size_t>(L.cand_cont_st_r0 + sup * 16) * 256U;
            std::memset(cf_v, 0, 16U * 256U * sizeof(float));

            for (int jg = 0; jg < g_pack; ++jg) {
                const int g = g0 + jg;
                if (g >= n_valid) {
                    break;
                }
                const int tr_lim = sparse_tail ? std::clamp(n_trans_src[g], 0, max_tr) : max_tr;
                const int col0 = jg * t_slot;
                const std::int32_t* const cod_g = tcod_src +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_tr) *
                        static_cast<std::size_t>(kEpsFixed);
                const std::int32_t* const cat_g = tcat_src +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_tr) *
                        static_cast<std::size_t>(kEpsTransCatW);
                const float* const scl_g = tscl_src +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_tr) *
                        static_cast<std::size_t>(kEpsTransScalarW);
                const float* const dex_g = dex_src +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_tr) *
                        static_cast<std::size_t>(kEpsDiscardExactW);
                for (int t = 0; t < tr_lim; ++t) {
                    const auto col = static_cast<std::size_t>(col0 + t);
                    const std::int32_t* const cod_row =
                        cod_g + static_cast<std::size_t>(t) * static_cast<std::size_t>(kEpsFixed);
                    for (int c = 0; c < kEpsFixed; ++c) {
                        tc_v[static_cast<std::size_t>(c) * 256U + col] = cod_row[c];
                    }
                    const std::int32_t* const cat_row = cat_g +
                        static_cast<std::size_t>(t) * static_cast<std::size_t>(kEpsTransCatW);
                    for (int c = 0; c < kEpsTransCatW; ++c) {
                        cc_v[static_cast<std::size_t>(c) * 256U + col] = cat_row[c];
                    }
                    const float* const scl_row = scl_g +
                        static_cast<std::size_t>(t) * static_cast<std::size_t>(kEpsTransScalarW);
                    for (int c = 0; c < kEpsTransScalarW; ++c) {
                        cf_v[static_cast<std::size_t>(2 + c) * 256U + col] = scl_row[c];
                    }
                    const float* const dex_row = dex_g +
                        static_cast<std::size_t>(t) * static_cast<std::size_t>(kEpsDiscardExactW);
                    for (int c = 0; c < kEpsDiscardExactW; ++c) {
                        cf_v[static_cast<std::size_t>(8 + c) * 256U + col] = dex_row[c];
                    }
                }
            }
        } else {
            const int sp4 = idx - n_tiles - n_super;
            const int g0 = sp4 * 4;

            // 5. ac_4g [n_sp4, 8, 256]
            std::int32_t* const ac_v =
                i32_ptr + static_cast<std::size_t>(L.ac_4g_r0 + sp4 * 8) * 256U;
            std::memset(ac_v, 0, 8U * 256U * sizeof(std::int32_t));
            // 9. ae_4g [n_sp4, 16, 256]
            float* const ae_v = f32_ptr + static_cast<std::size_t>(L.ae_4g_r0 + sp4 * 16) * 256U;
            std::memset(ae_v, 0, 16U * 256U * sizeof(float));

            for (int jg = 0; jg < 4; ++jg) {
                const int g = g0 + jg;
                if (g >= n_valid) {
                    break;
                }
                const int act_lim =
                    sparse_tail ? std::clamp(n_actions_src[g], 0, max_act) : max_act;
                const int col0 = jg * 64;
                const std::int32_t* const ac_g = acol_src +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_act) *
                        static_cast<std::size_t>(kEpsActionColW);
                const float* const ae_g = aex_src +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_act) *
                        static_cast<std::size_t>(kEpsActionExactW);
                for (int a = 0; a < act_lim; ++a) {
                    const auto col = static_cast<std::size_t>(col0 + a);
                    const std::int32_t* const ac_row = ac_g +
                        static_cast<std::size_t>(a) * static_cast<std::size_t>(kEpsActionColW);
                    for (int c = 0; c < kEpsActionColW; ++c) {
                        ac_v[static_cast<std::size_t>(c) * 256U + col] = ac_row[c];
                    }
                    const float* const ae_row = ae_g +
                        static_cast<std::size_t>(a) * static_cast<std::size_t>(kEpsActionExactW);
                    for (int c = 0; c < kEpsActionExactW; ++c) {
                        ae_v[static_cast<std::size_t>(c) * 256U + col] = ae_row[c];
                    }
                }
                if (act_lim > 0) {
                    std::memcpy(
                        ae_v + 10U * 256U + static_cast<std::size_t>(col0),
                        prio_src + static_cast<std::size_t>(g) * static_cast<std::size_t>(max_act),
                        static_cast<std::size_t>(act_lim) * sizeof(float)
                    );
                }
            }
        }
    }
};

// Multi-threaded 100% bit-exact C++ implementation of `pack_eps_dict_to_2d` (`epsilon_vmem.py`).
template <typename ParallelExec>
inline void pack_epsilon_2d_with_executor(
    const EpsilonBatchBuffers& eb,
    int b_pad_in,
    Eps2DPack& out,
    ParallelExec&& exec_fn,
    int n_valid_in = -1,
    bool sparse_tail = false
) {
    Eps2DPackJob job{};
    if (!job.prepare(eb, b_pad_in, n_valid_in, out, sparse_tail)) {
        return;
    }
    exec_fn(job.total_items(), [&](int lo, int hi) noexcept {
        for (int idx = lo; idx < hi; ++idx) {
            job.run_item(idx);
        }
    });
}

struct ExtCohort {
    int batch = 0;

    std::vector<mahcu::State> states;
    std::vector<mahcu::u64> seeds;
    std::vector<mahcu::u32> deals;
    std::vector<int> lane_quad;
    std::vector<int> lane_dir;
    std::vector<int> lane_seat;
    std::vector<std::array<std::uint8_t, 4>> lane_seat_policy;
    std::vector<std::int32_t> lane_step_count;
    std::vector<std::uint8_t> latched_done;
    std::vector<std::uint32_t> lane_hanchan_flags;
    std::vector<mahcu::AivatLaneState> aivat_states;

    // Cold SafeBayes pre-discard snapshots: frozen post-Riichi (valid==1) and zero-branching
    // non-Riichi last-discard (valid==2) sharing the exact same 4-slot slab (0 extra state RAM).
    std::vector<std::array<RiichiSnapSlot, mahcu::kPlayers>> riichi_snaps;
    std::vector<std::uint8_t> riichi_snap_mask;
    std::vector<std::uint8_t> riichi_pending_mask;
    std::vector<std::uint8_t> last_disc_snap_mask;

    std::vector<int> lane_action;
    std::vector<std::uint8_t> lane_alive;
    std::vector<std::uint8_t> lane_paused;
    std::vector<std::uint8_t> newly_done;
    std::vector<std::uint8_t> done_rank;
    std::vector<std::int32_t> done_score;
    std::vector<std::array<std::uint8_t, 4>> done_rank4;
    std::vector<std::array<std::int32_t, 4>> done_score4;
    std::vector<float> done_cv;
    std::vector<int> refill_lanes;

    std::vector<int> hero_nn_lanes;
    std::vector<std::uint8_t> hero_slot_policy;
    std::vector<int> opp_active_lanes;
    std::vector<int> opp_nn_lanes;
    std::vector<int> opp_quick_actions;
    std::vector<int> opp_p1_decoded;
    std::vector<int> p2_lanes;
    std::vector<std::uint8_t> p2_is_kan;
    std::vector<int> p2_opp_slot;

    int n_alive = 0;
    int n_paused = 0;
    int n_quick_bypass = 0;
    int n_hero = 0;
    int b_hero = 0;
    int n_opp = 0;
    int b_opp = 0;
    int n_opp_main = 0;
    int n_opp_strag = 0;
    int b_opp_strag = 0;
    int n_pass2 = 0;
    int b_pass2 = 0;
    int eps_active_bucket = 0;
    int eps_strag_bucket = -1;
    bool mortal_p1_checked = false;
    bool mortal_p1_split_active = false;
    bool cohort_done = true;

    // Early non-P2 Mortal split-step state: Phase-1 steps all ~97-99% non-P2 lanes and encodes
    // alive non-terminated non-P2 Hero & Mortal slots directly into final `hero_*` / `mortal_*`
    // slabs `[0..n_pre)` (zero staging copy!); Phase-2 appends ~10-30 P2 + refilled lanes at
    // `[n_pre..n)`.
    std::vector<std::uint8_t> p1_is_p2_lane;
    std::vector<std::uint8_t> p1_lane_cls;
    std::vector<int> p1_next_quick_action;
    std::vector<int> p1_hero_slot_of_lane;
    std::vector<int> p1_opp_slot_of_lane;
    std::vector<int> p1_pre_hero_lanes;
    std::vector<std::uint8_t> p1_pre_hero_policy;
    std::vector<int> p1_pre_opp_lanes;
    std::array<std::array<std::uint64_t, kExtCombatSlots>, 2> p1_combat{};

    // Dedicated lightweight Pass-2 cache (2^12 = 4,096 slots = 0.94 MiB, lazily allocated for
    // Mortal) so `check_mortal_pass2(other)` executes 1-threaded concurrently with
    // `step_and_prepare_mortal(cur)` with zero shared state and zero lock contention.
    std::unique_ptr<MortalThreadCache> p2_cache;

    // Hero v7.2 / v7.3 / v8 slabs
    int hero_cap = 0;
    int hero_wire_version = mahcu::kWireVersionV72;
    int hero_b_wire_version = mahcu::kWireVersionV72;
    bool mixed_mode = false;
    int hero_max_events = mahcu::kMaxEventsV72;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> hero_tok_pad128;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> hero_tok_ext;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> hero_cand_feat;
    hydra3::tpu_host::AlignedSlab<mahcu::u32> hero_events_u32;
    hydra3::tpu_host::AlignedSlab<mahcu::i32> hero_event_lens;
    hydra3::tpu_host::AlignedSlab<mahcu::i8> hero_desc_bk;
    hydra3::tpu_host::AlignedSlab<mahcu::i32> hero_legal_counts;
    std::vector<std::int32_t> hero_cand_actions;

    // Mortal Pass-1 and Pass-2 slabs (unpacked FP32 and lossless bit-packed u32 + f32)
    int mortal_mask_cap = 0;
    int mortal_cap = 0;
    int mortal_packed_cap = 0;
    hydra3::tpu_host::AlignedSlab<float> mortal_obs;
    hydra3::tpu_host::AlignedSlab<std::uint32_t> mortal_obs_bin;
    hydra3::tpu_host::AlignedSlab<float> mortal_obs_cont;
    hydra3::tpu_host::AlignedSlab<std::uint8_t> mortal_mask46;
    int p2_mask_cap = 0;
    int p2_cap = 0;
    int p2_packed_cap = 0;
    hydra3::tpu_host::AlignedSlab<float> p2_obs;
    hydra3::tpu_host::AlignedSlab<std::uint32_t> p2_obs_bin;
    hydra3::tpu_host::AlignedSlab<float> p2_obs_cont;
    hydra3::tpu_host::AlignedSlab<std::uint8_t> p2_mask46;

    // Epsilon 3 static-shape bucket slabs ({32,48,48}, {64,64,48}, {112,96,48}) + 2D & flat 1D packs
    int eps_cap = 0;
    std::array<std::shared_ptr<EpsilonBatchBuffers>, 3> eps_bufs;
    std::array<int, 3> eps_dirty_end{0, 0, 0};
    EpsFlatPack eps_flat_main;
    EpsFlatPack eps_flat_strag;
    Eps2DPack eps_2d_main;
    Eps2DPack eps_2d_strag;

    // Hydra 7.1.1 compact BF16 u16 tokens + i8 descriptors + pre-packed [4, b_opp, 40] u32 words
    int v71_cap = 0;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> v71_tokens_u16;
    hydra3::tpu_host::AlignedSlab<mahcu::i8> v71_cands_i8;
    hydra3::tpu_host::AlignedSlab<std::uint32_t> v71_cand_words_u32;
    hydra3::tpu_host::AlignedSlab<std::int32_t> v71_cand_actions;
    hydra3::tpu_host::AlignedSlab<std::int32_t> v71_n_legal;

    // Hydra 7.2 / 7.3 opponent slabs
    int opp_v72_cap = 0;
    int opp_wire_version = mahcu::kWireVersionV72;
    int opp_max_events = mahcu::kMaxEventsV72;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> opp_v72_tok_pad128;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> opp_v72_tok_ext;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> opp_v72_cand_feat;
    hydra3::tpu_host::AlignedSlab<mahcu::u32> opp_v72_events_u32;
    hydra3::tpu_host::AlignedSlab<mahcu::i32> opp_v72_event_lens;
    hydra3::tpu_host::AlignedSlab<mahcu::i8> opp_v72_desc_bk;
    hydra3::tpu_host::AlignedSlab<mahcu::i32> opp_v72_legal_counts;
    std::vector<std::int32_t> opp_v72_cand_actions;

    [[nodiscard]] bool hero_needs_tok_ext() const noexcept {
        return hydra3::tpu_host::wire_has_tok_ext(hero_wire_version) ||
            (mixed_mode && hydra3::tpu_host::wire_has_tok_ext(hero_b_wire_version));
    }

    [[nodiscard]] bool hero_needs_cand_feat() const noexcept {
        return hydra3::tpu_host::wire_has_cand_feat(hero_wire_version) ||
            (mixed_mode && hydra3::tpu_host::wire_has_cand_feat(hero_b_wire_version));
    }

    [[nodiscard]] int effective_hero_max_events() const noexcept {
        const int ev_a = hydra3::tpu_host::max_events_for_wire(hero_wire_version);
        const int ev_b =
            mixed_mode ? hydra3::tpu_host::max_events_for_wire(hero_b_wire_version) : ev_a;
        return std::max(ev_a, ev_b);
    }

    void init(int b, int hero_wv = mahcu::kWireVersionV72, int opp_wv = mahcu::kWireVersionV72) {
        batch = b;
        hero_wire_version = hydra3::tpu_host::validate_wire_version(hero_wv);
        hero_b_wire_version = hero_wire_version;
        mixed_mode = false;
        hero_max_events = effective_hero_max_events();
        opp_wire_version = hydra3::tpu_host::validate_wire_version(opp_wv);
        opp_max_events = hydra3::tpu_host::max_events_for_wire(opp_wire_version);
        hero_cap = 0;
        opp_v72_cap = 0;
        const std::size_t bu = static_cast<std::size_t>(b);
        states.resize(bu);
        seeds.assign(bu, 0ULL);
        deals.assign(bu, 0U);
        lane_quad.assign(bu, -1);
        lane_dir.assign(bu, 0);
        lane_seat.assign(bu, 0);
        lane_seat_policy.assign(bu, std::array<std::uint8_t, 4>{0U, 1U, 1U, 1U});
        lane_step_count.assign(bu, 0);
        latched_done.assign(bu, 1U);
        lane_hanchan_flags.assign(bu, 0U);
        aivat_states.resize(bu * 4U);
        riichi_snaps.resize(bu);
        riichi_snap_mask.assign(bu, 0U);
        riichi_pending_mask.assign(bu, 0U);
        last_disc_snap_mask.assign(bu, 0U);
        clear_all_riichi_snaps();

        lane_action.assign(bu, -1);
        lane_alive.assign(bu, 0U);
        lane_paused.assign(bu, 0U);
        n_paused = 0;
        newly_done.assign(bu, 0U);
        done_rank.assign(bu, 0U);
        done_score.assign(bu, 25000);
        done_rank4.assign(bu, std::array<std::uint8_t, 4>{0U, 0U, 0U, 0U});
        done_score4.assign(bu, std::array<std::int32_t, 4>{25000, 25000, 25000, 25000});
        done_cv.assign(bu * static_cast<std::size_t>(mahcu::kAivatChannels), 0.0F);
        refill_lanes.reserve(bu);

        hero_nn_lanes.reserve(bu);
        hero_slot_policy.reserve(bu);
        opp_active_lanes.reserve(bu);
        opp_nn_lanes.assign(bu, 0);
        opp_quick_actions.assign(bu, -1);
        opp_p1_decoded.assign(bu, -1);
        p2_lanes.reserve(bu);
        p2_is_kan.reserve(bu);
        p2_opp_slot.reserve(bu);

        p1_is_p2_lane.assign(bu, 0U);
        p1_lane_cls.assign(bu, 0U);
        p1_next_quick_action.assign(bu, -1);
        p1_hero_slot_of_lane.assign(bu, -1);
        p1_opp_slot_of_lane.assign(bu, -1);
        p1_pre_hero_lanes.reserve(bu);
        p1_pre_hero_policy.reserve(bu);
        p1_pre_opp_lanes.reserve(bu);

        ensure_hero_cap(b);
    }

    void clear_riichi_snaps_lane(std::size_t gu) noexcept {
        riichi_snap_mask[gu] = 0U;
        riichi_pending_mask[gu] = 0U;
        last_disc_snap_mask[gu] = 0U;
        for (int p = 0; p < mahcu::kPlayers; ++p) {
            RiichiSnapSlot& slot = riichi_snaps[gu][static_cast<std::size_t>(p)];
            slot.valid = 0U;
            slot.d_tile37 = 0U;
            slot.is_tsumogiri = 0U;
            slot.pad = 0U;
        }
    }

    void clear_all_riichi_snaps() noexcept {
        if (!riichi_snaps.empty()) {
            std::memset(
                static_cast<void*>(riichi_snaps.data()),
                0,
                riichi_snaps.size() * sizeof(riichi_snaps[0])
            );
        }
        std::fill(riichi_snap_mask.begin(), riichi_snap_mask.end(), std::uint8_t{0U});
        std::fill(riichi_pending_mask.begin(), riichi_pending_mask.end(), std::uint8_t{0U});
        std::fill(last_disc_snap_mask.begin(), last_disc_snap_mask.end(), std::uint8_t{0U});
    }

    template <typename T>
    static void grow_slab_preserve(
        hydra3::tpu_host::AlignedSlab<T>& slab,
        std::size_t new_elems,
        std::size_t keep_elems
    ) {
        hydra3::tpu_host::AlignedSlab<T> fresh;
        fresh.allocate(new_elems);
        if (keep_elems > 0U && keep_elems <= new_elems && slab.ptr != nullptr) {
            std::memcpy(fresh.ptr, slab.ptr, keep_elems * sizeof(T));
        }
        slab = std::move(fresh);
    }

    void ensure_hero_cap(int cap, int keep_n = 0) {
        const int need = std::max(batch, cap);
        const bool has_ext = hero_needs_tok_ext();
        const bool has_cf = hero_needs_cand_feat();
        const int want_ev = effective_hero_max_events();
        const bool shape_mismatch = (has_ext != (hero_tok_ext.ptr != nullptr)) ||
            (has_cf != (hero_cand_feat.ptr != nullptr)) || (hero_max_events != want_ev);
        if (hero_cap >= need && !shape_mismatch) {
            return;
        }
        const auto ku = shape_mismatch
            ? std::size_t{0U}
            : static_cast<std::size_t>(std::clamp(keep_n, 0, std::max(0, hero_cap)));
        hero_max_events = want_ev;
        hero_cap = need;
        const std::size_t cu = static_cast<std::size_t>(need);
        const std::size_t evu = static_cast<std::size_t>(hero_max_events);
        if (ku > 0U) {
            grow_slab_preserve(hero_tok_pad128, cu * 39U * 128U, ku * 39U * 128U);
            if (has_ext) {
                grow_slab_preserve(
                    hero_tok_ext,
                    cu * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73),
                    ku * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73)
                );
            } else {
                hero_tok_ext.reset();
            }
            if (has_cf) {
                grow_slab_preserve(
                    hero_cand_feat,
                    cu * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73),
                    ku * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73)
                );
            } else {
                hero_cand_feat.reset();
            }
            grow_slab_preserve(hero_events_u32, cu * evu, ku * evu);
            grow_slab_preserve(hero_event_lens, cu, ku);
            grow_slab_preserve(hero_desc_bk, cu * 32U * 16U, ku * 32U * 16U);
            grow_slab_preserve(hero_legal_counts, cu, ku);
            hero_cand_actions.resize(cu * 32U, -1);
        } else {
            hero_tok_pad128.allocate(cu * 39U * 128U);
            if (has_ext) {
                hero_tok_ext.allocate(
                    cu * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73)
                );
            } else {
                hero_tok_ext.reset();
            }
            if (has_cf) {
                hero_cand_feat.allocate(
                    cu * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73)
                );
            } else {
                hero_cand_feat.reset();
            }
            hero_events_u32.allocate(cu * evu);
            hero_event_lens.allocate(cu);
            hero_desc_bk.allocate(cu * 32U * 16U);
            hero_legal_counts.allocate(cu);
            hero_cand_actions.assign(cu * 32U, -1);
        }
    }

    // Ensures Pass-1 Mortal slabs ONLY (never touches any `p2_*` slab/cap so `step_mortal_phase1`
    // is 100% DRF with concurrent `encode_mortal_pass2_batch`).
    void ensure_mortal_p1_cap(int cap, bool packed = false, int keep_n = 0) {
        const int need = std::max(batch, cap);
        const std::size_t cu = static_cast<std::size_t>(need);
        if (mortal_mask_cap < need) {
            const auto ku =
                static_cast<std::size_t>(std::clamp(keep_n, 0, std::max(0, mortal_mask_cap)));
            mortal_mask_cap = need;
            if (ku > 0U) {
                grow_slab_preserve(
                    mortal_mask46,
                    cu * static_cast<std::size_t>(kMortalActSpace),
                    ku * static_cast<std::size_t>(kMortalActSpace)
                );
            } else {
                mortal_mask46.allocate(cu * static_cast<std::size_t>(kMortalActSpace));
            }
        }
        if (packed) {
            if (mortal_packed_cap < need) {
                const auto ku =
                    static_cast<std::size_t>(std::clamp(keep_n, 0, std::max(0, mortal_packed_cap)));
                mortal_packed_cap = need;
                if (ku > 0U) {
                    grow_slab_preserve(
                        mortal_obs_bin,
                        cu * static_cast<std::size_t>(kMortalPackedBinU32s),
                        ku * static_cast<std::size_t>(kMortalPackedBinU32s)
                    );
                    grow_slab_preserve(
                        mortal_obs_cont,
                        cu * static_cast<std::size_t>(kMortalPackedContFloats),
                        ku * static_cast<std::size_t>(kMortalPackedContFloats)
                    );
                } else {
                    mortal_obs_bin.allocate(cu * static_cast<std::size_t>(kMortalPackedBinU32s));
                    mortal_obs_cont.allocate(
                        cu * static_cast<std::size_t>(kMortalPackedContFloats)
                    );
                }
            }
        } else {
            if (mortal_cap < need) {
                const auto ku =
                    static_cast<std::size_t>(std::clamp(keep_n, 0, std::max(0, mortal_cap)));
                mortal_cap = need;
                if (ku > 0U) {
                    grow_slab_preserve(
                        mortal_obs,
                        cu * static_cast<std::size_t>(kMortalObsFloats),
                        ku * static_cast<std::size_t>(kMortalObsFloats)
                    );
                } else {
                    mortal_obs.allocate(cu * static_cast<std::size_t>(kMortalObsFloats));
                }
            }
        }
    }

    void ensure_mortal_cap(int cap, bool packed = false) {
        ensure_mortal_p1_cap(cap, packed, 0);
        ensure_p2_cap(std::max(batch, 128), packed);
    }

    void ensure_p2_cap(int cap, bool packed = false) {
        const int need = std::max(1, cap);
        const std::size_t cu = static_cast<std::size_t>(need);
        if (p2_mask_cap < need) {
            p2_mask_cap = need;
            p2_mask46.allocate(cu * static_cast<std::size_t>(kMortalActSpace));
        }
        if (packed) {
            if (p2_packed_cap < need) {
                p2_packed_cap = need;
                p2_obs_bin.allocate(cu * static_cast<std::size_t>(kMortalPackedBinU32s));
                p2_obs_cont.allocate(cu * static_cast<std::size_t>(kMortalPackedContFloats));
            }
        } else {
            if (p2_cap < need) {
                p2_cap = need;
                p2_obs.allocate(cu * static_cast<std::size_t>(kMortalObsFloats));
            }
        }
    }

    void ensure_eps_cap(int cap, bool rel_attr_only = false) {
        const int need = std::max(batch, cap);
        if (eps_cap >= need && eps_bufs[0] != nullptr && eps_bufs[1] != nullptr &&
            eps_bufs[2] != nullptr && eps_bufs[0]->rel_attr_only == rel_attr_only) {
            return;
        }
        // Allocate fresh shared_ptr instances on capacity growth or rel_attr_only toggle so
        // existing zero-copy NumPy capsules pinned to old EpsilonBatchBuffers never dangle.
        std::array<std::shared_ptr<EpsilonBatchBuffers>, 3> fresh_bufs;
        for (std::size_t bi = 0U; bi < 3U; ++bi) {
            auto fresh = std::make_shared<EpsilonBatchBuffers>();
            const EpsBucketSpec& sp = kEpsDefaultBuckets[bi];
            fresh->ensure_capacity(need, sp.max_ev, sp.max_tr, sp.max_act, rel_attr_only);
            fresh_bufs[bi] = std::move(fresh);
        }
        for (std::size_t bi = 0U; bi < 3U; ++bi) {
            eps_bufs[bi] = std::move(fresh_bufs[bi]);
            eps_dirty_end[bi] = 0;
        }
        eps_cap = need;
    }

    void ensure_v71_cap(int cap) {
        const int need = std::max(batch, cap);
        if (v71_cap >= need) {
            return;
        }
        v71_cap = need;
        const std::size_t cu = static_cast<std::size_t>(need);
        v71_tokens_u16.allocate(cu * static_cast<std::size_t>(kV71TokenFloats));
        v71_cands_i8.allocate(cu * static_cast<std::size_t>(kV71CandFloats));
        v71_cand_words_u32.allocate(4U * cu * static_cast<std::size_t>(kV71MaxLegalCands));
        v71_cand_actions.allocate(cu * static_cast<std::size_t>(kV71MaxLegalCands));
        v71_n_legal.allocate(cu);
    }

    void ensure_opp_v72_cap(int cap) {
        const int need = std::max(batch, cap);
        if (opp_v72_cap >= need) {
            return;
        }
        opp_v72_cap = need;
        const std::size_t cu = static_cast<std::size_t>(need);
        const std::size_t evu = static_cast<std::size_t>(opp_max_events);
        opp_v72_tok_pad128.allocate(cu * 39U * 128U);
        if (hydra3::tpu_host::wire_has_tok_ext(opp_wire_version)) {
            opp_v72_tok_ext.allocate(
                cu * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73)
            );
        } else {
            opp_v72_tok_ext.reset();
        }
        if (hydra3::tpu_host::wire_has_cand_feat(opp_wire_version)) {
            opp_v72_cand_feat.allocate(
                cu * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73)
            );
        } else {
            opp_v72_cand_feat.reset();
        }
        opp_v72_events_u32.allocate(cu * evu);
        opp_v72_event_lens.allocate(cu);
        opp_v72_desc_bk.allocate(cu * 32U * 16U);
        opp_v72_legal_counts.allocate(cu);
        opp_v72_cand_actions.assign(cu * 32U, -1);
    }

    void ensure_opp_slabs(
        ExtOppKind kind,
        int cap,
        bool packed_mortal = false,
        bool eps_rel_attr = false
    ) {
        switch (kind) {
            case ExtOppKind::kMortal:
                ensure_mortal_cap(cap, packed_mortal);
                break;
            case ExtOppKind::kEpsilon:
                ensure_eps_cap(cap, eps_rel_attr);
                break;
            case ExtOppKind::kV71:
                ensure_v71_cap(cap);
                break;
            case ExtOppKind::kV72:
                ensure_opp_v72_cap(cap);
                break;
        }
    }
};

struct ExtHarvestResult {
    int n_quads_1v3 = 0;
    std::vector<double> quads_1v3_p;
    std::vector<double> quads_1v3_score;
    std::vector<double> quads_1v3_cv;

    int n_quads_3v1 = 0;
    std::vector<double> quads_3v1_p;
    std::vector<double> quads_3v1_score;
    std::vector<double> quads_3v1_cv;

    std::array<std::uint64_t, kExtCombatSlots> combat_1v3{};
    std::array<std::uint64_t, kExtCombatSlots> combat_3v1{};
    int games_finished = 0;
    int games_timed_out = 0;
};

struct MixedGameRecord {
    int quad = -1;
    std::uint8_t seat_o = 0U;
    std::array<std::uint8_t, 4> seat_policy{{0U, 1U, 1U, 1U}};
    std::array<std::uint8_t, 4> rank4{{0U, 0U, 0U, 0U}};
    std::array<std::int32_t, 4> score4{{25000, 25000, 25000, 25000}};
    std::array<float, 20> cv_o{};
};

static_assert(mahcu::kAivatChannels == 20, "MixedGameRecord::cv_o expects 20 AIVAT channels");

struct ExtHanchanSnap {
    mahcu::State state{};
    mahcu::u64 seed = 0;
    mahcu::u32 deal = 0;
    int quad = 0;
    int dir = 0;
    int seat = 0;
    std::uint32_t hanchan_flags = 0;
    std::array<std::uint8_t, 4> seat_policy{{0U, 1U, 1U, 1U}};
    bool valid = false;
};

struct ExtCohortTerminalResults {
    int batch = 0;
    std::vector<std::uint8_t> terminated;
    std::vector<std::uint8_t> rank4;
    std::vector<std::int32_t> score4;
    std::vector<std::int32_t> lane_quad;
    std::vector<std::int32_t> lane_dir;
    std::vector<std::int32_t> lane_seat;
    std::vector<std::int32_t> lane_step_count;
};

class ExtEvalPool {
public:
    using MixedGameRecord = hydra3::tpu_ext::MixedGameRecord;
    using ExtHanchanSnap = hydra3::tpu_ext::ExtHanchanSnap;
    using ExtCohortTerminalResults = hydra3::tpu_ext::ExtCohortTerminalResults;

    ExtEvalPool(
        const std::string& tables_dir,
        int batch_per_cohort,
        int num_cohorts = 2,
        int num_threads = 0,
        const std::string& opp_type = "mortal0308",
        bool packed_mortal = false,
        bool epsilon_rel_attr = false,
        int hero_wire_version = mahcu::kWireVersionV72,
        int opp_wire_version = mahcu::kWireVersionV72
    )
        : batch_(validate_pos("batch_per_cohort", batch_per_cohort)),
          num_cohorts_(validate_pos("num_cohorts", num_cohorts)),
          num_threads_(
              num_threads > 0 ? num_threads
                              : std::max(1, static_cast<int>(std::thread::hardware_concurrency()))
          ),
          hero_wire_version_(hydra3::tpu_host::validate_wire_version(hero_wire_version)),
          hero_b_wire_version_(hero_wire_version_),
          opp_wire_version_(hydra3::tpu_host::validate_wire_version(opp_wire_version)),
          opp_kind_(parse_ext_opp_kind(opp_type)),
          packed_mortal_(packed_mortal),
          epsilon_rel_attr_(epsilon_rel_attr),
          pool_(num_threads_),
          worker_cb_(static_cast<std::size_t>(num_threads_)),
          worker_sh3_tag_(static_cast<std::size_t>(num_threads_)) {
        std::string err;
        if (!mahcu::load_tables(tables_dir, table_set_, err)) {
            throw std::runtime_error(
                "ExtEvalPool: failed to load MahCu tables from " + tables_dir + ": " + err
            );
        }
        tables_ = table_set_.view;
        rules_ = mahcu::RuleConfig::tenhou_houou();
        ecfg_.rules = rules_;
        ecfg_.fused_riichi = true;
        ecfg_.crn_round_wall_key = true;
        ecfg_.per_seat_draw_queues = false;
        meta_ = mahcu::V72EncodeMeta{};

        cohorts_.resize(static_cast<std::size_t>(num_cohorts_));
        const ExtOppKind ok = opp_kind_.load(std::memory_order_relaxed);
        for (int c = 0; c < num_cohorts_; ++c) {
            cohort_mu_.emplace_back();
            p2_encode_mu_.emplace_back();
            cohorts_[static_cast<std::size_t>(c)]
                .init(batch_, hero_wire_version_, opp_wire_version_);
            cohorts_[static_cast<std::size_t>(c)]
                .ensure_opp_slabs(ok, batch_, packed_mortal, epsilon_rel_attr);
        }
    }

    ExtEvalPool(const ExtEvalPool&) = delete;
    ExtEvalPool& operator=(const ExtEvalPool&) = delete;

    [[nodiscard]] int batch_per_cohort() const noexcept {
        return batch_;
    }

    [[nodiscard]] int num_cohorts() const noexcept {
        return num_cohorts_;
    }

    [[nodiscard]] int num_threads() const noexcept {
        return num_threads_;
    }

    [[nodiscard]] int hero_wire_version() const noexcept {
        return hero_wire_version_;
    }

    [[nodiscard]] int hero_b_wire_version() const noexcept {
        return hero_b_wire_version_;
    }

    [[nodiscard]] bool mixed_mode() const noexcept {
        return mixed_mode_;
    }

    [[nodiscard]] bool disable_refill() const noexcept {
        return disable_refill_;
    }

    [[nodiscard]] int hanchan_snap_count() const {
        const std::lock_guard<std::mutex> exec_lock(exec_mu_);
        return static_cast<int>(hanchan_snaps_.size());
    }

    [[nodiscard]] int opp_wire_version() const noexcept {
        return opp_wire_version_;
    }

    void set_mixed_seat_patterns(
        bool enabled,
        const std::array<std::array<std::uint8_t, 4>, 3>& rel_patterns,
        int hero_b_wire_version,
        bool force_swap_seed = true
    ) {
        const int valid_b_wv = hydra3::tpu_host::validate_wire_version(hero_b_wire_version);
        if (enabled) {
            for (std::size_t p = 0U; p < 3U; ++p) {
                if (rel_patterns[p][0] != 0U) {
                    throw std::invalid_argument(
                        "set_mixed_seat_patterns: rel_patterns[p][0] must be 0 (opponent O)"
                    );
                }
                for (std::size_t r = 1U; r < 4U; ++r) {
                    const std::uint8_t v = rel_patterns[p][r];
                    if (v != 1U && v != 2U) {
                        throw std::invalid_argument(
                            "set_mixed_seat_patterns: rel_patterns[p][1..3] must be 1 (A) or 2 (B)"
                        );
                    }
                }
            }
        }
        const AllCohortsLock all_coh(cohort_mu_);
        const AllCohortsLock all_p2(p2_encode_mu_);
        const std::scoped_lock lock(exec_mu_, queue_mu_);
        mixed_mode_ = enabled;
        hero_b_wire_version_ = valid_b_wv;
        force_swap_seed_ = enabled ? force_swap_seed : false;
        if (enabled) {
            mixed_rel_patterns_ = rel_patterns;
        }
        for (auto& coh : cohorts_) {
            coh.mixed_mode = mixed_mode_;
            coh.hero_b_wire_version = hero_b_wire_version_;
            coh.ensure_hero_cap(batch_);
        }
    }

    [[nodiscard]] std::vector<MixedGameRecord> get_mixed_game_records() const {
        const std::lock_guard<std::mutex> lock(queue_mu_);
        return mixed_game_records_;
    }

    void clear_hanchan_snaps() {
        const std::lock_guard<std::mutex> exec_lock(exec_mu_);
        hanchan_snaps_.clear();
    }

    void save_hanchan_snaps(
        int cohort_idx,
        const std::int32_t* lanes,
        const std::int32_t* dst_slots,
        int count
    ) {
        check_cohort(cohort_idx);
        if (count < 0) {
            throw std::invalid_argument("save_hanchan_snaps: count must be non-negative");
        }
        if (count == 0) {
            return;
        }
        if (lanes == nullptr || dst_slots == nullptr) {
            throw std::invalid_argument("save_hanchan_snaps: lanes and dst_slots must not be null");
        }
        const std::lock_guard<std::mutex> coh_lock(
            cohort_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const std::lock_guard<std::mutex> exec_lock(exec_mu_);
        const ExtCohort& coh = cohorts_[static_cast<std::size_t>(cohort_idx)];
        int max_dst = -1;
        for (int i = 0; i < count; ++i) {
            if (lanes[i] < 0 || lanes[i] >= batch_) {
                throw std::out_of_range("save_hanchan_snaps: lane index out of range");
            }
            if (dst_slots[i] < 0) {
                throw std::out_of_range("save_hanchan_snaps: dst_slot must be non-negative");
            }
            if (dst_slots[i] > max_dst) {
                max_dst = dst_slots[i];
            }
        }
        const auto need_size = static_cast<std::size_t>(max_dst) + 1U;
        if (hanchan_snaps_.size() < need_size) {
            hanchan_snaps_.resize(need_size);
        }
        for (int i = 0; i < count; ++i) {
            const auto gu = static_cast<std::size_t>(lanes[i]);
            const auto su = static_cast<std::size_t>(dst_slots[i]);
            ExtHanchanSnap& sn = hanchan_snaps_[su];
            sn.state = coh.states[gu];
            sn.seed = coh.seeds[gu];
            sn.deal = coh.deals[gu];
            sn.quad = coh.lane_quad[gu];
            sn.dir = coh.lane_dir[gu];
            sn.seat = coh.lane_seat[gu];
            sn.hanchan_flags = coh.lane_hanchan_flags[gu];
            sn.seat_policy = coh.lane_seat_policy[gu];
            sn.valid = true;
        }
    }

    void load_hanchan_snaps(
        int cohort_idx,
        const std::int32_t* snap_ids,
        int count,
        const std::int32_t* force_first_actions,
        int n_force,
        const std::vector<int>& b_hero_buckets,
        const std::vector<int>& b_opp_buckets
    ) {
        check_cohort(cohort_idx);
        if (count < 0 || count > batch_) {
            throw std::invalid_argument(
                "load_hanchan_snaps: count must be in [0, batch_per_cohort]"
            );
        }
        if (count > 0 && snap_ids == nullptr) {
            throw std::invalid_argument(
                "load_hanchan_snaps: snap_ids must not be null when count > 0"
            );
        }
        if (force_first_actions != nullptr && n_force != count) {
            throw std::invalid_argument(
                "load_hanchan_snaps: n_force must equal count when force_first_actions is provided"
            );
        }
        const std::lock_guard<std::mutex> coh_lock(
            cohort_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const std::lock_guard<std::mutex> p2_lock(
            p2_encode_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const std::lock_guard<std::mutex> exec_lock(exec_mu_);

        for (int i = 0; i < count; ++i) {
            const int sid = snap_ids[i];
            if (sid < 0 || static_cast<std::size_t>(sid) >= hanchan_snaps_.size() ||
                !hanchan_snaps_[static_cast<std::size_t>(sid)].valid) {
                throw std::out_of_range("load_hanchan_snaps: invalid or empty snap_id");
            }
        }

        ecfg_.crn_round_wall_key = true;
        ecfg_.per_seat_draw_queues = false;
        disable_refill_ = true;

        const ExtOppKind ok = opp_kind_.load(std::memory_order_acquire);
        const bool pm_en = packed_mortal_.load(std::memory_order_acquire);
        const bool eps_ra_en = epsilon_rel_attr_.load(std::memory_order_acquire);
        if (ok == ExtOppKind::kMortal) {
            ensure_mortal_caches_locked();
        } else if (ok == ExtOppKind::kEpsilon) {
            ensure_eps_scratch_locked();
        }

        ExtCohort& coh = cohorts_[static_cast<std::size_t>(cohort_idx)];
        coh.mixed_mode = mixed_mode_;
        coh.hero_b_wire_version = hero_b_wire_version_;
        coh.ensure_hero_cap(batch_);
        coh.ensure_opp_slabs(ok, batch_, pm_en, eps_ra_en);

        coh.n_alive = 0;
        coh.n_quick_bypass = 0;
        coh.n_hero = 0;
        coh.b_hero = 0;
        coh.n_opp = 0;
        coh.b_opp = 0;
        coh.n_opp_main = 0;
        coh.n_opp_strag = 0;
        coh.b_opp_strag = 0;
        coh.n_pass2 = 0;
        coh.b_pass2 = 0;
        coh.eps_active_bucket = 0;
        coh.eps_strag_bucket = -1;
        coh.mortal_p1_checked = false;
        coh.mortal_p1_split_active = false;
        coh.refill_lanes.clear();
        coh.hero_nn_lanes.clear();
        coh.hero_slot_policy.clear();
        coh.p1_pre_hero_lanes.clear();
        coh.p1_pre_hero_policy.clear();
        coh.p1_pre_opp_lanes.clear();
        coh.opp_active_lanes.clear();
        coh.p2_lanes.clear();
        coh.p2_is_kan.clear();
        coh.p2_opp_slot.clear();
        coh.lane_paused.assign(static_cast<std::size_t>(batch_), 0U);
        coh.n_paused = 0;
        coh.clear_all_riichi_snaps();

        for (int g = 0; g < count; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            const ExtHanchanSnap& sn = hanchan_snaps_[static_cast<std::size_t>(snap_ids[g])];
            coh.states[gu] = sn.state;
            coh.seeds[gu] = sn.seed;
            coh.deals[gu] = sn.deal;
            coh.lane_quad[gu] = sn.quad;
            coh.lane_dir[gu] = (sn.dir != 0) ? 1 : 0;
            coh.lane_seat[gu] = sn.seat & 3;
            coh.lane_hanchan_flags[gu] = sn.hanchan_flags;
            coh.lane_seat_policy[gu] = sn.seat_policy;
            coh.lane_action[gu] = -1;
            coh.newly_done[gu] = 0U;
            coh.lane_step_count[gu] = 0;
            if (sn.state.terminated) {
                coh.latched_done[gu] = 1U;
                coh.lane_alive[gu] = 0U;
                for (int p = 0; p < mahcu::kPlayers; ++p) {
                    const auto pu = static_cast<std::size_t>(p);
                    coh.done_rank4[gu][pu] = static_cast<std::uint8_t>(ext_pool_detail::eval_rank_4(
                        sn.state.round.score,
                        sn.state.round.init_wind,
                        p
                    ));
                    coh.done_score4[gu][pu] = sn.state.round.score[p] * 100;
                }
                coh.done_rank[gu] = coh.done_rank4[gu][static_cast<std::size_t>(coh.lane_seat[gu])];
                coh.done_score[gu] =
                    coh.done_score4[gu][static_cast<std::size_t>(coh.lane_seat[gu])];
            } else {
                coh.latched_done[gu] = 0U;
                coh.lane_alive[gu] = (sn.quad >= 0) ? 1U : 0U;
                coh.done_rank[gu] = 0U;
                coh.done_score[gu] = 25000;
                coh.done_rank4[gu] = {0U, 0U, 0U, 0U};
                coh.done_score4[gu] = {25000, 25000, 25000, 25000};
                if (use_aivat_) {
                    ext_pool_detail::reset_eval_aivat_lane(
                        tables_,
                        coh.states[gu],
                        coh.deals[gu],
                        coh.aivat_states.data() + gu * 4U
                    );
                }
            }
        }
        for (int g = count; g < batch_; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            coh.lane_quad[gu] = -1;
            coh.lane_dir[gu] = 0;
            coh.lane_seat[gu] = g & 3;
            coh.seeds[gu] = 0ULL;
            coh.deals[gu] = 0U;
            coh.latched_done[gu] = 1U;
            coh.lane_alive[gu] = 0U;
            coh.newly_done[gu] = 0U;
            coh.lane_hanchan_flags[gu] = 0U;
            coh.lane_step_count[gu] = 0;
            coh.lane_seat_policy[gu] = {0U, 1U, 1U, 1U};
            coh.lane_action[gu] = -1;
            coh.done_rank[gu] = 0U;
            coh.done_score[gu] = 25000;
            coh.done_rank4[gu] = {0U, 0U, 0U, 0U};
            coh.done_score4[gu] = {25000, 25000, 25000, 25000};
            coh.states[gu].terminated = true;
        }

        if (force_first_actions != nullptr && n_force == count && count > 0) {
            std::array<std::array<std::uint64_t, kExtCombatSlots>, 2> comb_sum{};
            bool any_forced = false;
            if (count <= 8) {
                for (int g = 0; g < count; ++g) {
                    const auto gu = static_cast<std::size_t>(g);
                    const int fa = force_first_actions[g];
                    if (fa >= 0 && !coh.states[gu].terminated && coh.latched_done[gu] == 0U &&
                        coh.lane_quad[gu] >= 0) {
                        coh.lane_action[gu] = fa;
                        coh.lane_alive[gu] = 1U;
                        step_single_lane_locked(coh, g, comb_sum);
                        any_forced = true;
                    }
                }
            } else {
                for (int g = 0; g < count; ++g) {
                    const auto gu = static_cast<std::size_t>(g);
                    const int fa = force_first_actions[g];
                    if (fa >= 0 && !coh.states[gu].terminated && coh.latched_done[gu] == 0U &&
                        coh.lane_quad[gu] >= 0) {
                        coh.lane_action[gu] = fa;
                        coh.lane_alive[gu] = 1U;
                        any_forced = true;
                    } else {
                        coh.lane_action[gu] = -1;
                    }
                }
                if (any_forced) {
                    for (auto& wc : worker_cb_) {
                        wc.cb[0].fill(0ULL);
                        wc.cb[1].fill(0ULL);
                    }
                    pool_.parallel_for_indexed(count, 4, [&](int wid, int lo, int hi) {
                        auto& loc_cb = worker_cb_[static_cast<std::size_t>(wid)].cb;
                        for (int g = lo; g < hi; ++g) {
                            const auto gu = static_cast<std::size_t>(g);
                            if (coh.lane_action[gu] >= 0) {
                                step_single_lane_locked(coh, g, loc_cb);
                            }
                        }
                    });
                    for (const auto& wc : worker_cb_) {
                        for (std::size_t d = 0U; d < 2U; ++d) {
                            for (int k = 0; k < kExtCombatSlots; ++k) {
                                comb_sum[d][static_cast<std::size_t>(k)] +=
                                    wc.cb[d][static_cast<std::size_t>(k)];
                            }
                        }
                    }
                }
            }
            if (any_forced) {
                commit_done_and_refill_locked(coh, comb_sum);
            }
        }

        prepare_cohort_loop_locked(coh, b_hero_buckets, b_opp_buckets);
    }

    void load_hanchan_snaps(
        int cohort_idx,
        const std::int32_t* snap_ids,
        int count,
        const std::int32_t* force_first_actions,
        int n_force,
        int b_hero_bucket,
        int b_opp_bucket
    ) {
        std::vector<int> hb;
        std::vector<int> ob;
        if (b_hero_bucket > 0) {
            hb.push_back(b_hero_bucket);
        }
        if (b_opp_bucket > 0) {
            ob.push_back(b_opp_bucket);
        }
        load_hanchan_snaps(cohort_idx, snap_ids, count, force_first_actions, n_force, hb, ob);
    }

    [[nodiscard]] ExtCohortTerminalResults get_cohort_terminal_results(int cohort_idx) const {
        check_cohort(cohort_idx);
        const std::lock_guard<std::mutex> coh_lock(
            cohort_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const ExtCohort& coh = cohorts_[static_cast<std::size_t>(cohort_idx)];
        const int b = coh.batch;
        const auto bu = static_cast<std::size_t>(b);
        ExtCohortTerminalResults out{};
        out.batch = b;
        out.terminated.resize(bu, 0U);
        out.rank4.resize(bu * 4U, 0U);
        out.score4.resize(bu * 4U, 25000);
        out.lane_quad.resize(bu, -1);
        out.lane_dir.resize(bu, 0);
        out.lane_seat.resize(bu, 0);
        out.lane_step_count.resize(bu, 0);
        for (int g = 0; g < b; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            const bool inactive = (coh.lane_quad[gu] < 0);
            const bool term = inactive || coh.states[gu].terminated || (coh.latched_done[gu] != 0U);
            out.terminated[gu] = term ? 1U : 0U;
            if (term) {
                for (int p = 0; p < 4; ++p) {
                    const auto pu = static_cast<std::size_t>(p);
                    out.rank4[gu * 4U + pu] = coh.done_rank4[gu][pu];
                    out.score4[gu * 4U + pu] = coh.done_score4[gu][pu];
                }
            } else {
                for (int p = 0; p < 4; ++p) {
                    const auto pu = static_cast<std::size_t>(p);
                    out.rank4[gu * 4U + pu] =
                        static_cast<std::uint8_t>(ext_pool_detail::eval_rank_4(
                            coh.states[gu].round.score,
                            coh.states[gu].round.init_wind,
                            p
                        ));
                    out.score4[gu * 4U + pu] = coh.states[gu].round.score[p] * 100;
                }
            }
            out.lane_quad[gu] = static_cast<std::int32_t>(coh.lane_quad[gu]);
            out.lane_dir[gu] = static_cast<std::int32_t>(coh.lane_dir[gu]);
            out.lane_seat[gu] = static_cast<std::int32_t>(coh.lane_seat[gu]);
            out.lane_step_count[gu] = coh.lane_step_count[gu];
        }
        return out;
    }

    [[nodiscard]] ExtOppKind opp_kind() const noexcept {
        return opp_kind_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::string opp_type() const {
        return std::string(ext_opp_kind_name(opp_kind_.load(std::memory_order_acquire)));
    }

    [[nodiscard]] bool enable_agari_guard() const noexcept {
        return enable_agari_guard_.load(std::memory_order_acquire);
    }

    void set_enable_agari_guard(bool enabled) noexcept {
        enable_agari_guard_.store(enabled, std::memory_order_release);
    }

    [[nodiscard]] bool packed_mortal() const noexcept {
        return packed_mortal_.load(std::memory_order_acquire);
    }

    void set_packed_mortal(bool enabled) {
        const AllCohortsLock all_coh(cohort_mu_);
        const AllCohortsLock all_p2(p2_encode_mu_);
        const std::lock_guard<std::mutex> exec_lock(exec_mu_);
        packed_mortal_.store(enabled, std::memory_order_release);
        if (opp_kind_.load(std::memory_order_acquire) == ExtOppKind::kMortal) {
            for (auto& coh : cohorts_) {
                coh.ensure_mortal_cap(batch_, enabled);
            }
        }
    }

    [[nodiscard]] bool epsilon_rel_attr() const noexcept {
        return epsilon_rel_attr_.load(std::memory_order_acquire);
    }

    void set_epsilon_rel_attr(bool enabled) {
        const AllCohortsLock all_coh(cohort_mu_);
        const std::lock_guard<std::mutex> exec_lock(exec_mu_);
        epsilon_rel_attr_.store(enabled, std::memory_order_release);
        if (opp_kind_.load(std::memory_order_acquire) == ExtOppKind::kEpsilon) {
            for (auto& coh : cohorts_) {
                coh.ensure_eps_cap(batch_, enabled);
            }
        }
    }

    [[nodiscard]] bool epsilon_2d_pack() const noexcept {
        return epsilon_2d_pack_.load(std::memory_order_acquire);
    }

    void set_epsilon_2d_pack(bool enabled) noexcept {
        epsilon_2d_pack_.store(enabled, std::memory_order_release);
    }

    [[nodiscard]] bool epsilon_force_max_bucket() const noexcept {
        return epsilon_force_max_bucket_.load(std::memory_order_acquire);
    }

    void set_epsilon_force_max_bucket(bool v) noexcept {
        epsilon_force_max_bucket_.store(v, std::memory_order_release);
    }

    [[nodiscard]] const ExtCohort& cohort(int c) const {
        check_cohort(c);
        return cohorts_[static_cast<std::size_t>(c)];
    }

    [[nodiscard]] ExtCohort& cohort_mut(int c) {
        check_cohort(c);
        return cohorts_[static_cast<std::size_t>(c)];
    }

    void get_hero_riichi_snaps(
        int cohort_idx,
        const std::int32_t* hero_slots,
        int n_hero,
        std::uint8_t* out_snaps_bytes,
        std::uint8_t* out_snap_mask,
        bool include_last_disc = false
    ) const {
        check_cohort(cohort_idx);
        if (n_hero < 0) {
            throw std::invalid_argument("get_hero_riichi_snaps: n_hero must be >= 0");
        }
        if (n_hero == 0) {
            return;
        }
        if (hero_slots == nullptr || out_snaps_bytes == nullptr || out_snap_mask == nullptr) {
            throw std::invalid_argument("get_hero_riichi_snaps: null buffer pointer");
        }
        const ExtCohort& coh = cohorts_[static_cast<std::size_t>(cohort_idx)];
        const int max_hero = static_cast<int>(coh.hero_nn_lanes.size());
        constexpr std::size_t kLaneSnapBytes =
            static_cast<std::size_t>(mahcu::kPlayers) * sizeof(RiichiSnapSlot);
        for (int i = 0; i < n_hero; ++i) {
            const int hs = hero_slots[i];
            if (hs < 0 || hs >= max_hero) {
                throw std::out_of_range("get_hero_riichi_snaps: hero_slot out of range");
            }
            const int lane = coh.hero_nn_lanes[static_cast<std::size_t>(hs)];
            if (lane < 0 || lane >= coh.batch) {
                throw std::out_of_range("get_hero_riichi_snaps: lane out of range");
            }
            const auto lu = static_cast<std::size_t>(lane);
            std::memcpy(
                out_snaps_bytes + static_cast<std::size_t>(i) * kLaneSnapBytes,
                coh.riichi_snaps[lu].data(),
                kLaneSnapBytes
            );
            out_snap_mask[i] = include_last_disc
                ? static_cast<std::uint8_t>(coh.riichi_snap_mask[lu] | coh.last_disc_snap_mask[lu])
                : coh.riichi_snap_mask[lu];
        }
    }

    void get_hero_root_uids(
        int cohort_idx,
        const std::int32_t* hero_slots,
        int n,
        std::uint64_t* out
    ) const {
        check_cohort(cohort_idx);
        if (n < 0) {
            throw std::invalid_argument("get_hero_root_uids: n must be >= 0");
        }
        if (n == 0) {
            return;
        }
        if (hero_slots == nullptr || out == nullptr) {
            throw std::invalid_argument("get_hero_root_uids: null buffer pointer");
        }
        const std::lock_guard<std::mutex> coh_lock(
            cohort_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const ExtCohort& coh = cohorts_[static_cast<std::size_t>(cohort_idx)];
        const int n_hero =
            std::min<int>(std::max(0, coh.n_hero), static_cast<int>(coh.hero_nn_lanes.size()));
        for (int i = 0; i < n; ++i) {
            const int hs = static_cast<int>(hero_slots[i]);
            if (hs < 0 || hs >= n_hero) {
                throw std::out_of_range("get_hero_root_uids: hero_slot out of range");
            }
            const int g = coh.hero_nn_lanes[static_cast<std::size_t>(hs)];
            if (g < 0 || g >= coh.batch) {
                throw std::out_of_range("get_hero_root_uids: lane out of range");
            }
            const auto gu = static_cast<std::size_t>(g);
            const std::uint64_t q = static_cast<std::uint64_t>(std::max(0, coh.lane_quad[gu]));
            const std::uint64_t d = static_cast<std::uint64_t>(coh.lane_dir[gu] & 1);
            const std::uint64_t s = static_cast<std::uint64_t>(coh.lane_seat[gu] & 3);
            const std::uint64_t sc =
                static_cast<std::uint64_t>(std::max<std::int32_t>(0, coh.lane_step_count[gu])) &
                0xFFFFFULL;
            out[static_cast<std::size_t>(i)] = (q << 24U) | (d << 23U) | (s << 20U) | sc;
        }
    }

    void unpause_lanes_with_actions(
        int cohort_idx,
        const std::int32_t* lanes,
        const std::int32_t* mahcu_actions,
        int n
    ) {
        check_cohort(cohort_idx);
        if (n < 0) {
            throw std::invalid_argument("unpause_lanes_with_actions: n must be >= 0");
        }
        const std::lock_guard<std::mutex> coh_lock(
            cohort_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const std::lock_guard<std::mutex> exec_lock(exec_mu_);
        ExtCohort& coh = cohorts_[static_cast<std::size_t>(cohort_idx)];
        if (coh.mortal_p1_split_active) {
            throw std::logic_error(
                "unpause_lanes_with_actions called while Mortal Phase-1 split is active"
            );
        }
        if (n == 0) {
            return;
        }
        if (lanes == nullptr || mahcu_actions == nullptr) {
            throw std::invalid_argument("unpause_lanes_with_actions: null buffer pointer");
        }
        std::vector<std::uint8_t> seen(static_cast<std::size_t>(coh.batch), 0U);
        for (int i = 0; i < n; ++i) {
            const int g = static_cast<int>(lanes[i]);
            if (g < 0 || g >= coh.batch) {
                throw std::out_of_range("unpause_lanes_with_actions: lane out of range");
            }
            const auto gu = static_cast<std::size_t>(g);
            if (seen[gu] != 0U) {
                throw std::invalid_argument("unpause_lanes_with_actions: duplicate lane");
            }
            if (coh.lane_paused[gu] == 0U) {
                throw std::invalid_argument("unpause_lanes_with_actions: lane is not paused");
            }
            const int act = static_cast<int>(mahcu_actions[i]);
            if (act < 0 || !(act < mahcu::kMaxActions || mahcu::is_fused_riichi_action(act))) {
                throw std::invalid_argument(
                    "unpause_lanes_with_actions: invalid non-negative MahCu action required"
                );
            }
            seen[gu] = 1U;
        }
        for (int i = 0; i < n; ++i) {
            const auto gu = static_cast<std::size_t>(lanes[i]);
            coh.lane_paused[gu] = 0U;
            coh.lane_alive[gu] = 1U;
            coh.lane_action[gu] = static_cast<int>(mahcu_actions[i]);
            if (coh.n_paused > 0) {
                --coh.n_paused;
            }
        }
    }

    void reset_ext_eval(
        std::uint64_t seed,
        int total_games,
        bool bidirectional = true,
        bool indep_dir_seeds = true,
        bool use_aivat = true,
        const std::string& opp_type = "mortal0308",
        int packed_mortal_override = -1,
        int epsilon_rel_attr_override = -1,
        int hero_wire_version_override = -1,
        int opp_wire_version_override = -1
    ) {
        if (total_games <= 0) {
            throw std::invalid_argument("reset_ext_eval: total_games must be positive");
        }
        const ExtOppKind new_kind = parse_ext_opp_kind(opp_type);
        const AllCohortsLock all_coh(cohort_mu_);
        const AllCohortsLock all_p2(p2_encode_mu_);
        const std::scoped_lock lock(exec_mu_, queue_mu_);

        if (hero_wire_version_override >= 0) {
            const int hwv = hydra3::tpu_host::validate_wire_version(hero_wire_version_override);
            if (hwv != hero_wire_version_) {
                hero_wire_version_ = hwv;
                for (auto& coh : cohorts_) {
                    coh.hero_wire_version = hwv;
                    coh.mixed_mode = mixed_mode_;
                    coh.hero_b_wire_version = hero_b_wire_version_;
                    coh.hero_max_events = coh.effective_hero_max_events();
                    coh.hero_cap = 0;
                    coh.ensure_hero_cap(batch_);
                }
            }
        }
        if (opp_wire_version_override >= 0) {
            const int owv = hydra3::tpu_host::validate_wire_version(opp_wire_version_override);
            if (owv != opp_wire_version_) {
                opp_wire_version_ = owv;
                const int omev = hydra3::tpu_host::max_events_for_wire(owv);
                for (auto& coh : cohorts_) {
                    coh.opp_wire_version = owv;
                    coh.opp_max_events = omev;
                    coh.opp_v72_cap = 0;
                }
            }
        }

        disable_refill_ = false;
        mixed_game_records_.clear();
        opp_kind_.store(new_kind, std::memory_order_release);
        if (packed_mortal_override >= 0) {
            packed_mortal_.store(packed_mortal_override != 0, std::memory_order_release);
        }
        if (epsilon_rel_attr_override >= 0) {
            epsilon_rel_attr_.store(epsilon_rel_attr_override != 0, std::memory_order_release);
        }
        const bool pm_en = packed_mortal_.load(std::memory_order_acquire);
        const bool eps_ra_en = epsilon_rel_attr_.load(std::memory_order_acquire);
        eval_seed_ = seed;
        bidirectional_ = bidirectional;
        indep_dir_seeds_ = indep_dir_seeds;
        use_aivat_ = use_aivat;

        const int dir_games =
            bidirectional ? std::max(4, (total_games + 1) / 2) : std::max(1, total_games);
        dir_quads_ = std::max(1, (dir_games + 3) / 4);
        n_dirs_ = bidirectional ? 2 : 1;
        total_quads_ = dir_quads_ * n_dirs_;
        total_games_target_ = total_quads_ * 4;
        games_finished_ = 0;

        qseats_[0].assign(static_cast<std::size_t>(dir_quads_), QuadSeatAccum{});
        qseats_[1].assign(
            bidirectional ? static_cast<std::size_t>(dir_quads_) : 0U,
            QuadSeatAccum{}
        );
        combat_[0].fill(0ULL);
        combat_[1].fill(0ULL);
        next_idx_for_seat_ = {0, 0, 0, 0};
        next_flat_game_ = 0;

        if (new_kind == ExtOppKind::kMortal) {
            ensure_mortal_caches_locked();
        } else if (new_kind == ExtOppKind::kEpsilon) {
            ensure_eps_scratch_locked();
        }

        for (int c = 0; c < num_cohorts_; ++c) {
            ExtCohort& coh = cohorts_[static_cast<std::size_t>(c)];
            coh.mixed_mode = mixed_mode_;
            coh.hero_b_wire_version = hero_b_wire_version_;
            coh.ensure_hero_cap(batch_);
            coh.ensure_opp_slabs(new_kind, batch_, pm_en, eps_ra_en);
            coh.n_alive = 0;
            coh.n_quick_bypass = 0;
            coh.n_paused = 0;
            coh.lane_paused.assign(static_cast<std::size_t>(batch_), 0U);
            coh.n_hero = 0;
            coh.b_hero = 0;
            coh.n_opp = 0;
            coh.b_opp = 0;
            coh.n_opp_main = 0;
            coh.n_opp_strag = 0;
            coh.b_opp_strag = 0;
            coh.n_pass2 = 0;
            coh.b_pass2 = 0;
            coh.eps_active_bucket = 0;
            coh.eps_strag_bucket = -1;
            coh.mortal_p1_checked = false;
            coh.mortal_p1_split_active = false;
            coh.refill_lanes.clear();
            coh.hero_slot_policy.clear();
            coh.p1_pre_hero_policy.clear();
            coh.clear_all_riichi_snaps();

            for (int g = 0; g < batch_; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                int d = 0;
                int q = 0;
                int s = 0;
                if (pull_next_assignment_locked(g, d, q, s)) {
                    const bool use_force_swap =
                        (mixed_mode_ && force_swap_seed_ && !bidirectional_);
                    const bool sw = use_force_swap ? true : (d != 0);
                    const bool indep_dir = use_force_swap ? true : indep_dir_seeds_;
                    coh.lane_dir[gu] = d;
                    coh.lane_quad[gu] = q;
                    coh.lane_seat[gu] = s;
                    assign_lane_seat_policy_locked(coh, gu, q, d, s);
                    coh.seeds[gu] = ext_eval_quad_seed(eval_seed_, q + 1, sw, indep_dir);
                    coh.deals[gu] = 0U;
                    coh.latched_done[gu] = 0U;
                    coh.lane_hanchan_flags[gu] = 0U;
                    coh.lane_step_count[gu] = 0;
                    coh.done_rank4[gu] = {0U, 0U, 0U, 0U};
                    coh.done_score4[gu] = {25000, 25000, 25000, 25000};
                    coh.refill_lanes.push_back(g);
                } else {
                    coh.lane_dir[gu] = 0;
                    coh.lane_quad[gu] = -1;
                    coh.lane_seat[gu] = g & 3;
                    coh.lane_seat_policy[gu] = {0U, 1U, 1U, 1U};
                    coh.seeds[gu] = 0ULL;
                    coh.deals[gu] = 0U;
                    coh.latched_done[gu] = 1U;
                    coh.lane_hanchan_flags[gu] = 0U;
                    coh.lane_step_count[gu] = 0;
                    coh.done_rank4[gu] = {0U, 0U, 0U, 0U};
                    coh.done_score4[gu] = {25000, 25000, 25000, 25000};
                    coh.states[gu].terminated = true;
                }
            }

            const int n_init = static_cast<int>(coh.refill_lanes.size());
            coh.cohort_done = (n_init == 0);
            if (n_init > 0) {
                pool_.parallel_for_dynamic(n_init, 8, [&](int lo, int hi) {
                    for (int i = lo; i < hi; ++i) {
                        const int g = coh.refill_lanes[static_cast<std::size_t>(i)];
                        const auto gu = static_cast<std::size_t>(g);
                        mahcu::reset_with_seed(
                            tables_,
                            coh.states[gu],
                            coh.seeds[gu],
                            coh.deals[gu],
                            ecfg_
                        );
                        if (use_aivat_) {
                            ext_pool_detail::reset_eval_aivat_lane(
                                tables_,
                                coh.states[gu],
                                coh.deals[gu],
                                coh.aivat_states.data() + gu * 4U
                            );
                        }
                    }
                });
            }
        }
    }

    void prepare_cohort_initial(
        int cohort_idx,
        const std::vector<int>& b_hero_buckets,
        const std::vector<int>& b_opp_buckets
    ) {
        check_cohort(cohort_idx);
        const std::lock_guard<std::mutex> coh_lock(
            cohort_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const std::lock_guard<std::mutex> exec_lock(exec_mu_);
        prepare_cohort_loop_locked(
            cohorts_[static_cast<std::size_t>(cohort_idx)],
            b_hero_buckets,
            b_opp_buckets
        );
    }

    // Fast ~20 us Pass-1 decoder: identifies the ~10-30 Pass-2 lanes and decodes all non-P2
    // opponent actions WITHOUT encoding Pass-2 observations so `step_mortal_phase1_nonp2` can
    // launch immediately in parallel with `encode_mortal_pass2_batch`.
    int find_mortal_pass2_lanes(
        int cohort_idx,
        const std::int32_t* opp_act46_p1,
        const float* opp_q46_p1,
        int p1_len
    ) {
        check_cohort(cohort_idx);
        const std::lock_guard<std::mutex> coh_lock(
            cohort_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const std::lock_guard<std::mutex> p2_lock(
            p2_encode_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        if (opp_kind_.load(std::memory_order_acquire) != ExtOppKind::kMortal) {
            throw std::logic_error("find_mortal_pass2_lanes called when opp_type != mortal0308");
        }
        ExtCohort& coh = cohorts_[static_cast<std::size_t>(cohort_idx)];
        if (coh.mortal_p1_split_active) {
            throw std::logic_error("find_mortal_pass2_lanes called while Phase-1 split is active");
        }
        coh.p2_lanes.clear();
        coh.p2_is_kan.clear();
        coh.p2_opp_slot.clear();
        coh.n_pass2 = 0;
        coh.b_pass2 = 0;
        coh.mortal_p1_checked = true;

        if (coh.n_opp <= 0) {
            return 0;
        }
        if ((opp_act46_p1 == nullptr && opp_q46_p1 == nullptr) || p1_len < coh.n_opp) {
            throw std::invalid_argument(
                "find_mortal_pass2_lanes: opp_act46_p1 must be non-null with length >= n_opp"
            );
        }

        const bool agari_guard = enable_agari_guard_.load(std::memory_order_acquire);
        for (int slot = 0; slot < coh.n_opp; ++slot) {
            const auto su = static_cast<std::size_t>(slot);
            const int g = coh.opp_nn_lanes[su];
            const mahcu::State& st = coh.states[static_cast<std::size_t>(g)];
            const std::uint8_t* m46 =
                coh.mortal_mask46.ptr + su * static_cast<std::size_t>(kMortalActSpace);
            const int act46 = (opp_act46_p1 != nullptr) ? static_cast<int>(opp_act46_p1[slot]) : -1;
            const float* q46 = (opp_q46_p1 != nullptr)
                ? (opp_q46_p1 + su * static_cast<std::size_t>(kMortalActSpace))
                : nullptr;
            const MortalDecodeResult dec = ext_pool_detail::decode_mortal_p1_act_or_q(
                st,
                tables_,
                m46,
                act46,
                q46,
                agari_guard
            );
            if (dec.needs_pass2_kan || dec.needs_step2_riichi) {
                coh.opp_p1_decoded[su] = -1;
                coh.p2_lanes.push_back(g);
                coh.p2_is_kan.push_back(dec.needs_pass2_kan ? 1U : 0U);
                coh.p2_opp_slot.push_back(slot);
            } else {
                coh.opp_p1_decoded[su] = dec.mahcu_action;
            }
        }

        const int n_p2 = static_cast<int>(coh.p2_lanes.size());
        coh.n_pass2 = n_p2;
        return n_p2;
    }

    // Encodes Pass-2 observations strictly under `p2_encode_mu_[cohort_idx]` WITHOUT locking
    // `cohort_mu_` or `exec_mu_`. Formally DRF concurrently with `step_mortal_phase1_nonp2` on
    // the SAME cohort because Phase-1 never mutates `coh.p2_lanes`, `coh.p2_is_kan`,
    // `coh.n_pass2`, `coh.states[g]` for `g in p2_lanes`, `coh.p2_cache`, or `coh.p2_*` slabs.
    int encode_mortal_pass2_batch(int cohort_idx, const std::vector<int>& b_p2_buckets) {
        check_cohort(cohort_idx);
        const std::lock_guard<std::mutex> p2_lock(
            p2_encode_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        if (opp_kind_.load(std::memory_order_acquire) != ExtOppKind::kMortal) {
            throw std::logic_error("encode_mortal_pass2_batch called when opp_type != mortal0308");
        }
        ExtCohort& coh = cohorts_[static_cast<std::size_t>(cohort_idx)];
        const int n_p2 = coh.n_pass2;
        if (n_p2 <= 0) {
            coh.b_pass2 = 0;
            return 0;
        }
        const bool packed = packed_mortal_.load(std::memory_order_acquire);
        const int b_p2 = ext_pool_detail::select_bucket(n_p2, b_p2_buckets);
        coh.ensure_p2_cap(b_p2, packed);
        coh.b_pass2 = b_p2;
        if (!coh.p2_cache) {
            coh.p2_cache = std::make_unique<MortalThreadCache>(12);
        }
        MortalThreadCache& cache = *coh.p2_cache;
        for (int slot = 0; slot < n_p2; ++slot) {
            const auto su = static_cast<std::size_t>(slot);
            const int g = coh.p2_lanes[su];
            const bool is_kan = (coh.p2_is_kan[su] != 0U);
            const bool is_rii2 = !is_kan;
            std::uint8_t* mask_dst =
                coh.p2_mask46.ptr + su * static_cast<std::size_t>(kMortalActSpace);
            if (packed) {
                std::uint32_t* bin_dst =
                    coh.p2_obs_bin.ptr + su * static_cast<std::size_t>(kMortalPackedBinU32s);
                float* cont_dst =
                    coh.p2_obs_cont.ptr + su * static_cast<std::size_t>(kMortalPackedContFloats);
                encode_mortal_packed_single(
                    coh.states[static_cast<std::size_t>(g)],
                    tables_,
                    cache,
                    bin_dst,
                    cont_dst,
                    mask_dst,
                    is_kan,
                    is_rii2,
                    false
                );
            } else {
                float* obs_dst = coh.p2_obs.ptr + su * static_cast<std::size_t>(kMortalObsFloats);
                encode_mortal_single_ext(
                    coh.states[static_cast<std::size_t>(g)],
                    tables_,
                    cache,
                    obs_dst,
                    mask_dst,
                    is_kan,
                    is_rii2,
                    true,
                    false
                );
            }
        }
        if (packed) {
            ext_pool_detail::pad_mortal_packed_tail(
                n_p2,
                b_p2,
                coh.p2_obs_bin.ptr,
                coh.p2_obs_cont.ptr,
                coh.p2_mask46.ptr
            );
        } else {
            ext_pool_detail::pad_mortal_tail(n_p2, b_p2, coh.p2_obs.ptr, coh.p2_mask46.ptr);
        }
        return n_p2;
    }

    // Backward-compatible combined Pass-2 check + encode.
    int check_mortal_pass2(
        int cohort_idx,
        const std::int32_t* opp_act46_p1,
        const float* opp_q46_p1,
        int p1_len,
        const std::vector<int>& b_p2_buckets
    ) {
        const int n_p2 = find_mortal_pass2_lanes(cohort_idx, opp_act46_p1, opp_q46_p1, p1_len);
        if (n_p2 <= 0) {
            return 0;
        }
        return encode_mortal_pass2_batch(cohort_idx, b_p2_buckets);
    }

    void step_and_prepare_mortal(
        int cohort_idx,
        const std::int32_t* hero_cand_idx,
        int hero_len,
        const std::int32_t* opp_act46_p1,
        const float* opp_q46_p1,
        int p1_len,
        const std::int32_t* opp_act46_p2,
        const float* opp_q46_p2,
        int p2_len,
        const std::vector<int>& b_hero_buckets,
        const std::vector<int>& b_opp_buckets,
        bool allow_pause_neg1 = false
    ) {
        check_cohort(cohort_idx);
        const std::lock_guard<std::mutex> coh_lock(
            cohort_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const std::lock_guard<std::mutex> p2_lock(
            p2_encode_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const std::lock_guard<std::mutex> exec_lock(exec_mu_);
        if (opp_kind_.load(std::memory_order_acquire) != ExtOppKind::kMortal) {
            throw std::logic_error("step_and_prepare_mortal called when opp_type != mortal0308");
        }
        ExtCohort& coh = cohorts_[static_cast<std::size_t>(cohort_idx)];
        if (coh.mortal_p1_split_active) {
            throw std::logic_error(
                "step_and_prepare_mortal called while Phase-1 split is active; call "
                "step_mortal_phase2_finish instead"
            );
        }
        if (coh.cohort_done) {
            return;
        }

        apply_hero_cand_actions(coh, hero_cand_idx, hero_len, allow_pause_neg1);

        const bool agari_guard = enable_agari_guard_.load(std::memory_order_acquire);
        if (coh.n_opp > 0) {
            if (!coh.mortal_p1_checked) {
                if ((opp_act46_p1 == nullptr && opp_q46_p1 == nullptr) || p1_len < coh.n_opp) {
                    throw std::invalid_argument(
                        "step_and_prepare_mortal: opp_act46_p1 required when n_opp > 0"
                    );
                }
                for (int slot = 0; slot < coh.n_opp; ++slot) {
                    const auto su = static_cast<std::size_t>(slot);
                    const int g = coh.opp_nn_lanes[su];
                    const mahcu::State& st = coh.states[static_cast<std::size_t>(g)];
                    const std::uint8_t* m46 =
                        coh.mortal_mask46.ptr + su * static_cast<std::size_t>(kMortalActSpace);
                    const int act46 =
                        (opp_act46_p1 != nullptr) ? static_cast<int>(opp_act46_p1[slot]) : -1;
                    const float* q46 = (opp_q46_p1 != nullptr)
                        ? (opp_q46_p1 + su * static_cast<std::size_t>(kMortalActSpace))
                        : nullptr;
                    const MortalDecodeResult dec = ext_pool_detail::decode_mortal_p1_act_or_q(
                        st,
                        tables_,
                        m46,
                        act46,
                        q46,
                        agari_guard
                    );
                    if (dec.needs_pass2_kan || dec.needs_step2_riichi) {
                        coh.lane_action[static_cast<std::size_t>(g)] =
                            ext_pool_detail::first_legal_fallback(st);
                    } else {
                        coh.lane_action[static_cast<std::size_t>(g)] = dec.mahcu_action;
                    }
                }
            } else {
                for (int slot = 0; slot < coh.n_opp; ++slot) {
                    const auto su = static_cast<std::size_t>(slot);
                    const int act = coh.opp_p1_decoded[su];
                    if (act >= 0) {
                        const int g = coh.opp_nn_lanes[su];
                        coh.lane_action[static_cast<std::size_t>(g)] = act;
                    }
                }
                if (coh.n_pass2 > 0) {
                    if ((opp_act46_p2 == nullptr && opp_q46_p2 == nullptr) ||
                        p2_len < coh.n_pass2) {
                        throw std::invalid_argument(
                            "step_and_prepare_mortal: opp_act46_p2 required when n_pass2 > 0"
                        );
                    }
                    for (int i = 0; i < coh.n_pass2; ++i) {
                        const auto iu = static_cast<std::size_t>(i);
                        const int g = coh.p2_lanes[iu];
                        const bool is_kan = (coh.p2_is_kan[iu] != 0U);
                        const std::uint8_t* m46 =
                            coh.p2_mask46.ptr + iu * static_cast<std::size_t>(kMortalActSpace);
                        const int act46 =
                            (opp_act46_p2 != nullptr) ? static_cast<int>(opp_act46_p2[i]) : -1;
                        const float* q46 = (opp_q46_p2 != nullptr)
                            ? (opp_q46_p2 + iu * static_cast<std::size_t>(kMortalActSpace))
                            : nullptr;
                        coh.lane_action[static_cast<std::size_t>(g)] =
                            ext_pool_detail::decode_mortal_p2_act_or_q(
                                coh.states[static_cast<std::size_t>(g)],
                                is_kan,
                                m46,
                                act46,
                                q46
                            );
                    }
                }
            }
        }
        coh.mortal_p1_checked = false;
        coh.n_pass2 = 0;
        coh.b_pass2 = 0;

        step_commit_refill_locked(coh);
        prepare_cohort_loop_locked(coh, b_hero_buckets, b_opp_buckets);
    }

    // Early Mortal Phase-1 split-step: runs concurrently on host_exec immediately after
    // `check_mortal_pass2` + `launch_mortal_p2_async` while Hero(cur) + Mortal_P2(other) execute
    // on TPU. Steps all ~97-99% non-P2 lanes and pre-encodes all alive non-terminated non-P2
    // Hero & Mortal slots into cohort staging slabs without pulling new refill quad IDs.
    void step_mortal_phase1_nonp2(
        int cohort_idx,
        const std::int32_t* hero_cand_idx,
        int hero_len,
        const std::int32_t* opp_act46_p1,
        const float* opp_q46_p1,
        int p1_len,
        bool allow_pause_neg1 = false
    ) {
        (void)opp_act46_p1;
        (void)opp_q46_p1;
        (void)p1_len;
        check_cohort(cohort_idx);
        const std::lock_guard<std::mutex> coh_lock(
            cohort_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const std::lock_guard<std::mutex> exec_lock(exec_mu_);
        if (opp_kind_.load(std::memory_order_acquire) != ExtOppKind::kMortal) {
            throw std::logic_error("step_mortal_phase1_nonp2 called when opp_type != mortal0308");
        }
        ExtCohort& coh = cohorts_[static_cast<std::size_t>(cohort_idx)];
        if (coh.mortal_p1_split_active) {
            throw std::logic_error("step_mortal_phase1_nonp2 called while Phase-1 split is active");
        }
        if (coh.cohort_done) {
            return;
        }
        if (coh.n_opp > 0 && !coh.mortal_p1_checked) {
            throw std::logic_error(
                "step_mortal_phase1_nonp2 requires prior check_mortal_pass2 when n_opp > 0"
            );
        }

        apply_hero_cand_actions(coh, hero_cand_idx, hero_len, allow_pause_neg1);

        if (coh.n_opp > 0) {
            for (int slot = 0; slot < coh.n_opp; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const int act = coh.opp_p1_decoded[su];
                if (act >= 0) {
                    const int g = coh.opp_nn_lanes[su];
                    coh.lane_action[static_cast<std::size_t>(g)] = act;
                }
            }
        }

        const int b = coh.batch;
        const auto bu = static_cast<std::size_t>(b);
        coh.p1_is_p2_lane.assign(bu, 0U);
        for (int i = 0; i < coh.n_pass2; ++i) {
            const int g = coh.p2_lanes[static_cast<std::size_t>(i)];
            coh.p1_is_p2_lane[static_cast<std::size_t>(g)] = 1U;
        }

        for (auto& wc : worker_cb_) {
            wc.cb[0].fill(0ULL);
            wc.cb[1].fill(0ULL);
        }
        // Fuse per-lane step + L1-hot next-tick classification (try_single_legal_bypass +
        // mortal_try_quick_eval) into one parallel_for_indexed dispatch with zero extra barrier.
        pool_.parallel_for_indexed(b, 8, [&](int wid, int lo, int hi) {
            auto& loc_cb = worker_cb_[static_cast<std::size_t>(wid)].cb;
            for (int g = lo; g < hi; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                coh.p1_hero_slot_of_lane[gu] = -1;
                coh.p1_opp_slot_of_lane[gu] = -1;
                coh.p1_next_quick_action[gu] = -1;
                coh.p1_lane_cls[gu] = 0U;
                if (coh.lane_paused[gu] != 0U) {
                    coh.newly_done[gu] = 0U;
                    continue;
                }
                if (coh.p1_is_p2_lane[gu] != 0U) {
                    coh.newly_done[gu] = 0U;
                    continue;
                }
                step_single_lane_locked(coh, g, loc_cb);
                const mahcu::State& st = coh.states[gu];
                if (coh.lane_quad[gu] < 0 || coh.latched_done[gu] != 0U || st.terminated) {
                    continue;
                }
                const int qa = ext_pool_detail::try_single_legal_bypass(st);
                if (qa >= 0) {
                    coh.p1_next_quick_action[gu] = qa;
                    continue;
                }
                const int cur = static_cast<int>(st.current_player) & 3;
                bool is_hero_turn = false;
                std::uint8_t hero_pol = 1U;
                if (mixed_mode_) {
                    hero_pol = coh.lane_seat_policy[gu][static_cast<std::size_t>(cur)];
                    is_hero_turn = (hero_pol != 0U);
                } else {
                    const int hero_seat = coh.lane_seat[gu];
                    const bool sw = (coh.lane_dir[gu] != 0);
                    is_hero_turn = ((cur == hero_seat) != sw);
                }
                if (is_hero_turn) {
                    coh.p1_lane_cls[gu] = (hero_pol == 2U) ? 3U : 1U;
                } else {
                    const int mqa = mortal_try_quick_eval(st, true);
                    if (mqa >= 0) {
                        coh.p1_next_quick_action[gu] = mqa;
                    } else {
                        coh.p1_lane_cls[gu] = 2U;
                    }
                }
            }
        });
        coh.p1_combat[0].fill(0ULL);
        coh.p1_combat[1].fill(0ULL);
        for (const auto& wc : worker_cb_) {
            for (std::size_t d = 0U; d < 2U; ++d) {
                for (int k = 0; k < kExtCombatSlots; ++k) {
                    coh.p1_combat[d][static_cast<std::size_t>(k)] +=
                        wc.cb[d][static_cast<std::size_t>(k)];
                }
            }
        }

        // Deterministic ascending-lane compaction from L1-hot 1-byte class tags (< 1 us).
        coh.p1_pre_hero_lanes.clear();
        coh.p1_pre_hero_policy.clear();
        coh.p1_pre_opp_lanes.clear();
        for (int g = 0; g < b; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            const std::uint8_t cls = coh.p1_lane_cls[gu];
            if (cls == 1U || cls == 3U) {
                coh.p1_hero_slot_of_lane[gu] = static_cast<int>(coh.p1_pre_hero_lanes.size());
                coh.p1_pre_hero_lanes.push_back(g);
                if (mixed_mode_) {
                    coh.p1_pre_hero_policy.push_back((cls == 3U) ? 2U : 1U);
                }
            } else if (cls == 2U) {
                coh.p1_opp_slot_of_lane[gu] = static_cast<int>(coh.p1_pre_opp_lanes.size());
                coh.p1_pre_opp_lanes.push_back(g);
            }
        }

        const bool packed = packed_mortal_.load(std::memory_order_acquire);
        const bool agari_guard = enable_agari_guard_.load(std::memory_order_acquire);
        const int n_pre_hero = static_cast<int>(coh.p1_pre_hero_lanes.size());
        const int n_pre_opp = static_cast<int>(coh.p1_pre_opp_lanes.size());
        // Zero-copy direct final-slab encoding into `coh.hero_*` [0..n_pre_hero) and
        // `coh.mortal_*` [0..n_pre_opp) (previous tick's Hero & Mortal slabs are dead after
        // action lookup above, and `ensure_mortal_p1_cap` never touches `p2_*` buffers).
        coh.ensure_hero_cap(std::max(coh.batch, n_pre_hero));
        coh.ensure_mortal_p1_cap(std::max(coh.batch, n_pre_opp), packed);

        ext_pool_detail::MortalEncodeTarget mt{};
        mt.lanes = coh.p1_pre_opp_lanes.data();
        mt.n_nn = n_pre_opp;
        mt.obs_bin = coh.mortal_obs_bin.ptr;
        mt.obs_cont = coh.mortal_obs_cont.ptr;
        mt.obs_unpacked = coh.mortal_obs.ptr;
        mt.mask46 = coh.mortal_mask46.ptr;

        ext_pool_detail::HeroEncodeTarget ht{};
        ht.lanes = coh.p1_pre_hero_lanes.data();
        ht.slot_policy = mixed_mode_ ? coh.p1_pre_hero_policy.data() : nullptr;
        ht.n_hero = n_pre_hero;
        ht.wire_version = coh.hero_wire_version;
        ht.wire_version_b = hero_b_wire_version_;
        ht.max_events = coh.hero_max_events;
        ht.tok_pad128 = coh.hero_tok_pad128.ptr;
        ht.tok_ext = coh.hero_tok_ext.ptr;
        ht.cand_feat = coh.hero_cand_feat.ptr;
        ht.events_u32 = coh.hero_events_u32.ptr;
        ht.event_lens = coh.hero_event_lens.ptr;
        ht.desc_bk = coh.hero_desc_bk.ptr;
        ht.cand_actions = coh.hero_cand_actions.data();
        ht.legal_counts = coh.hero_legal_counts.ptr;

        encode_mortal_and_hero_slots_locked(coh, mt, ht, packed, agari_guard);
        coh.mortal_p1_split_active = true;
    }

    // Completes a Mortal tick started by `step_mortal_phase1_nonp2`: decodes & steps the ~10-30
    // Pass-2 lanes, executes deterministic ascending-lane commit & refill, and appends ONLY the
    // ~10-30 remaining P2 + refilled lanes directly into `coh.hero_*` [n_pre_hero..n_hero) and
    // `coh.mortal_*` [n_pre_opp..n_opp) with ZERO scatter-copy of Phase-1 slots.
    void step_mortal_phase2_finish(
        int cohort_idx,
        const std::int32_t* opp_act46_p2,
        const float* opp_q46_p2,
        int p2_len,
        const std::vector<int>& b_hero_buckets,
        const std::vector<int>& b_opp_buckets
    ) {
        check_cohort(cohort_idx);
        const std::lock_guard<std::mutex> coh_lock(
            cohort_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const std::lock_guard<std::mutex> p2_lock(
            p2_encode_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const std::lock_guard<std::mutex> exec_lock(exec_mu_);
        if (opp_kind_.load(std::memory_order_acquire) != ExtOppKind::kMortal) {
            throw std::logic_error("step_mortal_phase2_finish called when opp_type != mortal0308");
        }
        ExtCohort& coh = cohorts_[static_cast<std::size_t>(cohort_idx)];
        if (coh.cohort_done) {
            coh.mortal_p1_split_active = false;
            return;
        }
        if (!coh.mortal_p1_split_active) {
            throw std::logic_error(
                "step_mortal_phase2_finish called without active step_mortal_phase1_nonp2"
            );
        }

        const int n_p2 = coh.n_pass2;
        if (n_p2 > 0) {
            if ((opp_act46_p2 == nullptr && opp_q46_p2 == nullptr) || p2_len < n_p2) {
                throw std::invalid_argument(
                    "step_mortal_phase2_finish: opp_act46_p2 required when n_pass2 > 0"
                );
            }
            for (int i = 0; i < n_p2; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                const int g = coh.p2_lanes[iu];
                const bool is_kan = (coh.p2_is_kan[iu] != 0U);
                const std::uint8_t* m46 =
                    coh.p2_mask46.ptr + iu * static_cast<std::size_t>(kMortalActSpace);
                const int act46 =
                    (opp_act46_p2 != nullptr) ? static_cast<int>(opp_act46_p2[i]) : -1;
                const float* q46 = (opp_q46_p2 != nullptr)
                    ? (opp_q46_p2 + iu * static_cast<std::size_t>(kMortalActSpace))
                    : nullptr;
                coh.lane_action[static_cast<std::size_t>(g)] =
                    ext_pool_detail::decode_mortal_p2_act_or_q(
                        coh.states[static_cast<std::size_t>(g)],
                        is_kan,
                        m46,
                        act46,
                        q46
                    );
            }
        }

        std::array<std::array<std::uint64_t, kExtCombatSlots>, 2> comb_sum = coh.p1_combat;
        if (n_p2 > 0) {
            if (n_p2 <= 8) {
                for (int i = 0; i < n_p2; ++i) {
                    step_single_lane_locked(
                        coh,
                        coh.p2_lanes[static_cast<std::size_t>(i)],
                        comb_sum
                    );
                }
            } else {
                for (auto& wc : worker_cb_) {
                    wc.cb[0].fill(0ULL);
                    wc.cb[1].fill(0ULL);
                }
                pool_.parallel_for_indexed(n_p2, 2, [&](int wid, int lo, int hi) {
                    auto& loc_cb = worker_cb_[static_cast<std::size_t>(wid)].cb;
                    for (int i = lo; i < hi; ++i) {
                        step_single_lane_locked(
                            coh,
                            coh.p2_lanes[static_cast<std::size_t>(i)],
                            loc_cb
                        );
                    }
                });
                for (const auto& wc : worker_cb_) {
                    for (std::size_t d = 0U; d < 2U; ++d) {
                        for (int k = 0; k < kExtCombatSlots; ++k) {
                            comb_sum[d][static_cast<std::size_t>(k)] +=
                                wc.cb[d][static_cast<std::size_t>(k)];
                        }
                    }
                }
            }
        }

        coh.mortal_p1_checked = false;
        coh.mortal_p1_split_active = false;
        coh.n_pass2 = 0;
        coh.b_pass2 = 0;

        commit_done_and_refill_locked(coh, comb_sum);

        // Zero-copy assembly: Phase-1 pre-encoded rows already reside at [0..n_pre_hero) and
        // [0..n_pre_opp); append ONLY the ~10-30 P2 + refilled lanes at [n_pre..n).
        const int n_pre_hero = static_cast<int>(coh.p1_pre_hero_lanes.size());
        const int n_pre_opp = static_cast<int>(coh.p1_pre_opp_lanes.size());
        coh.hero_nn_lanes.assign(coh.p1_pre_hero_lanes.begin(), coh.p1_pre_hero_lanes.end());
        if (mixed_mode_) {
            coh.hero_slot_policy.assign(
                coh.p1_pre_hero_policy.begin(),
                coh.p1_pre_hero_policy.end()
            );
        } else {
            coh.hero_slot_policy.clear();
        }
        for (int i = 0; i < n_pre_opp; ++i) {
            coh.opp_nn_lanes[static_cast<std::size_t>(i)] =
                coh.p1_pre_opp_lanes[static_cast<std::size_t>(i)];
        }
        coh.opp_active_lanes.clear();
        coh.n_alive = 0;
        coh.n_paused = 0;
        coh.n_quick_bypass = 0;
        coh.n_hero = 0;
        coh.b_hero = 0;
        coh.n_opp = 0;
        coh.b_opp = 0;
        coh.n_opp_main = 0;
        coh.n_opp_strag = 0;
        coh.b_opp_strag = 0;
        coh.eps_active_bucket = 0;
        coh.eps_strag_bucket = -1;

        p2_rem_hero_lanes_.clear();
        p2_rem_hero_dst_slots_.clear();
        p2_rem_opp_lanes_.clear();
        p2_rem_opp_dst_slots_.clear();

        int n_nn = n_pre_opp;
        for (int g = 0; g < coh.batch; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            coh.lane_action[gu] = -1;
            const mahcu::State& st = coh.states[gu];
            if (coh.lane_quad[gu] < 0 || coh.latched_done[gu] != 0U || st.terminated) {
                coh.lane_alive[gu] = 0U;
                continue;
            }
            if (coh.lane_paused[gu] != 0U) {
                coh.lane_alive[gu] = 1U;
                ++coh.n_alive;
                ++coh.n_paused;
                continue;
            }
            coh.lane_alive[gu] = 1U;
            ++coh.n_alive;

            if (coh.p1_next_quick_action[gu] >= 0) {
                coh.lane_action[gu] = coh.p1_next_quick_action[gu];
                ++coh.n_quick_bypass;
                continue;
            }
            if (coh.p1_hero_slot_of_lane[gu] >= 0 || coh.p1_opp_slot_of_lane[gu] >= 0) {
                continue;
            }

            // Unstaged lane (either a Pass-2 lane or a newly refilled lane).
            const int qa = ext_pool_detail::try_single_legal_bypass(st);
            if (qa >= 0) {
                coh.lane_action[gu] = qa;
                ++coh.n_quick_bypass;
                continue;
            }
            const int cur = static_cast<int>(st.current_player) & 3;
            bool is_hero_turn = false;
            std::uint8_t hero_pol = 1U;
            if (mixed_mode_) {
                hero_pol = coh.lane_seat_policy[gu][static_cast<std::size_t>(cur)];
                is_hero_turn = (hero_pol != 0U);
            } else {
                const int hero_seat = coh.lane_seat[gu];
                const bool sw = (coh.lane_dir[gu] != 0);
                is_hero_turn = ((cur == hero_seat) != sw);
            }
            if (is_hero_turn) {
                const int h_slot = static_cast<int>(coh.hero_nn_lanes.size());
                coh.hero_nn_lanes.push_back(g);
                if (mixed_mode_) {
                    coh.hero_slot_policy.push_back(hero_pol);
                }
                p2_rem_hero_lanes_.push_back(g);
                p2_rem_hero_dst_slots_.push_back(h_slot);
            } else {
                const int mqa = mortal_try_quick_eval(st, true);
                if (mqa >= 0) {
                    coh.lane_action[gu] = mqa;
                    ++coh.n_quick_bypass;
                } else {
                    const int o_slot = n_nn++;
                    coh.opp_nn_lanes[static_cast<std::size_t>(o_slot)] = g;
                    p2_rem_opp_lanes_.push_back(g);
                    p2_rem_opp_dst_slots_.push_back(o_slot);
                }
            }
        }

        coh.cohort_done = (coh.n_alive == 0);
        if (coh.cohort_done) {
            return;
        }

        const int n_hero = static_cast<int>(coh.hero_nn_lanes.size());
        if (n_hero == 0 && n_nn == 0) {
            if (coh.n_quick_bypass > 0) {
                step_commit_refill_locked(coh);
                prepare_cohort_loop_locked(coh, b_hero_buckets, b_opp_buckets);
            }
            return;
        }

        const bool packed = packed_mortal_.load(std::memory_order_acquire);
        const bool agari_guard = enable_agari_guard_.load(std::memory_order_acquire);
        coh.n_hero = n_hero;
        int b_h = 0;
        if (n_hero > 0) {
            b_h = ext_pool_detail::select_bucket(n_hero, b_hero_buckets);
            coh.ensure_hero_cap(b_h, n_pre_hero);
            coh.b_hero = b_h;
        }
        coh.n_opp = n_nn;
        coh.n_opp_main = n_nn;
        int b_o = 0;
        if (n_nn > 0) {
            b_o = ext_pool_detail::select_bucket(n_nn, b_opp_buckets);
            coh.ensure_mortal_p1_cap(b_o, packed, n_pre_opp);
            coh.b_opp = b_o;
        }

        // Encode ONLY the ~10-30 remaining P2 + refilled slots directly at [n_pre..n).
        ext_pool_detail::MortalEncodeTarget mt{};
        mt.lanes = p2_rem_opp_lanes_.data();
        mt.dst_slots = p2_rem_opp_dst_slots_.data();
        mt.n_nn = static_cast<int>(p2_rem_opp_lanes_.size());
        mt.obs_bin = coh.mortal_obs_bin.ptr;
        mt.obs_cont = coh.mortal_obs_cont.ptr;
        mt.obs_unpacked = coh.mortal_obs.ptr;
        mt.mask46 = coh.mortal_mask46.ptr;

        ext_pool_detail::HeroEncodeTarget ht{};
        ht.lanes = p2_rem_hero_lanes_.data();
        ht.dst_slots = p2_rem_hero_dst_slots_.data();
        ht.slot_policy = mixed_mode_ ? coh.hero_slot_policy.data() : nullptr;
        ht.n_hero = static_cast<int>(p2_rem_hero_lanes_.size());
        ht.wire_version = coh.hero_wire_version;
        ht.wire_version_b = hero_b_wire_version_;
        ht.max_events = coh.hero_max_events;
        ht.tok_pad128 = coh.hero_tok_pad128.ptr;
        ht.tok_ext = coh.hero_tok_ext.ptr;
        ht.cand_feat = coh.hero_cand_feat.ptr;
        ht.events_u32 = coh.hero_events_u32.ptr;
        ht.event_lens = coh.hero_event_lens.ptr;
        ht.desc_bk = coh.hero_desc_bk.ptr;
        ht.cand_actions = coh.hero_cand_actions.data();
        ht.legal_counts = coh.hero_legal_counts.ptr;

        encode_mortal_and_hero_slots_locked(coh, mt, ht, packed, agari_guard);

        if (n_hero > 0) {
            ext_pool_detail::pad_v72_tail(
                n_hero,
                b_h,
                coh.hero_tok_pad128.ptr,
                coh.hero_events_u32.ptr,
                coh.hero_event_lens.ptr,
                coh.hero_desc_bk.ptr,
                coh.hero_legal_counts.ptr,
                coh.hero_wire_version,
                coh.hero_tok_ext.ptr,
                coh.hero_cand_feat.ptr,
                coh.hero_max_events
            );
        }
        if (n_nn > 0) {
            if (packed) {
                ext_pool_detail::pad_mortal_packed_tail(
                    n_nn,
                    b_o,
                    coh.mortal_obs_bin.ptr,
                    coh.mortal_obs_cont.ptr,
                    coh.mortal_mask46.ptr
                );
            } else {
                ext_pool_detail::pad_mortal_tail(
                    n_nn,
                    b_o,
                    coh.mortal_obs.ptr,
                    coh.mortal_mask46.ptr
                );
            }
        }
    }

    void step_and_prepare_indexed(
        int cohort_idx,
        ExtOppKind expected_opp,
        const std::int32_t* hero_cand_idx,
        int hero_len,
        const std::int32_t* opp_cand_idx,
        int opp_len,
        const std::vector<int>& b_hero_buckets,
        const std::vector<int>& b_opp_buckets,
        bool allow_pause_neg1 = false
    ) {
        check_cohort(cohort_idx);
        const std::lock_guard<std::mutex> coh_lock(
            cohort_mu_[static_cast<std::size_t>(cohort_idx)]
        );
        const std::lock_guard<std::mutex> exec_lock(exec_mu_);
        const ExtOppKind cur_kind = opp_kind_.load(std::memory_order_acquire);
        if (cur_kind != expected_opp) {
            throw std::logic_error(
                std::string("step_and_prepare_") + ext_opp_kind_name(expected_opp) +
                " called when opp_type == " + ext_opp_kind_name(cur_kind)
            );
        }
        ExtCohort& coh = cohorts_[static_cast<std::size_t>(cohort_idx)];
        if (coh.cohort_done) {
            return;
        }

        apply_hero_cand_actions(coh, hero_cand_idx, hero_len, allow_pause_neg1);

        if (coh.n_opp > 0) {
            if (opp_cand_idx == nullptr || opp_len < coh.n_opp) {
                throw std::invalid_argument(
                    "step_and_prepare: opp_cand_idx must be non-null with length >= n_opp"
                );
            }
            if (expected_opp == ExtOppKind::kEpsilon) {
                const EpsilonBatchBuffers& eb_main =
                    *coh.eps_bufs[static_cast<std::size_t>(coh.eps_active_bucket)];
                const int n_main = coh.n_opp_main;
                for (int slot = 0; slot < n_main; ++slot) {
                    const auto su = static_cast<std::size_t>(slot);
                    const int g = coh.opp_nn_lanes[su];
                    const int na = eb_main.n_actions[su];
                    int act = -1;
                    if (na > 0) {
                        const int idx = std::clamp(static_cast<int>(opp_cand_idx[slot]), 0, na - 1);
                        act = eb_main.cand_mahcu_actions
                                  [su * static_cast<std::size_t>(eb_main.max_act) +
                                   static_cast<std::size_t>(idx)];
                    }
                    coh.lane_action[static_cast<std::size_t>(g)] = act;
                }
                if (coh.n_opp_strag > 0 && coh.eps_strag_bucket >= 0) {
                    const EpsilonBatchBuffers& eb_strag =
                        *coh.eps_bufs[static_cast<std::size_t>(coh.eps_strag_bucket)];
                    for (int i = 0; i < coh.n_opp_strag; ++i) {
                        const int slot = n_main + i;
                        const auto iu = static_cast<std::size_t>(i);
                        const int g = coh.opp_nn_lanes[static_cast<std::size_t>(slot)];
                        const int na = eb_strag.n_actions[iu];
                        int act = -1;
                        if (na > 0) {
                            const int idx =
                                std::clamp(static_cast<int>(opp_cand_idx[slot]), 0, na - 1);
                            act = eb_strag.cand_mahcu_actions
                                      [iu * static_cast<std::size_t>(eb_strag.max_act) +
                                       static_cast<std::size_t>(idx)];
                        }
                        coh.lane_action[static_cast<std::size_t>(g)] = act;
                    }
                }
            } else if (expected_opp == ExtOppKind::kV71) {
                for (int slot = 0; slot < coh.n_opp; ++slot) {
                    const auto su = static_cast<std::size_t>(slot);
                    const int g = coh.opp_nn_lanes[su];
                    const int nl = static_cast<int>(coh.v71_n_legal.ptr[su]);
                    int act = -1;
                    if (nl > 0) {
                        const int idx = std::clamp(static_cast<int>(opp_cand_idx[slot]), 0, nl - 1);
                        act = coh.v71_cand_actions.ptr
                                  [su * static_cast<std::size_t>(kV71MaxLegalCands) +
                                   static_cast<std::size_t>(idx)];
                    }
                    coh.lane_action[static_cast<std::size_t>(g)] = act;
                }
            } else {
                for (int slot = 0; slot < coh.n_opp; ++slot) {
                    const auto su = static_cast<std::size_t>(slot);
                    const int g = coh.opp_nn_lanes[su];
                    const int nl = static_cast<int>(coh.opp_v72_legal_counts.ptr[su]);
                    int act = -1;
                    if (nl > 0) {
                        const int idx = std::clamp(static_cast<int>(opp_cand_idx[slot]), 0, nl - 1);
                        act = coh.opp_v72_cand_actions
                                  [su * static_cast<std::size_t>(kExtV72MaxCands) +
                                   static_cast<std::size_t>(idx)];
                    }
                    coh.lane_action[static_cast<std::size_t>(g)] = act;
                }
            }
        }

        step_commit_refill_locked(coh);
        prepare_cohort_loop_locked(coh, b_hero_buckets, b_opp_buckets);
    }

    [[nodiscard]] ExtHarvestResult get_finished_quad_aivat_and_combat() const {
        const std::lock_guard<std::mutex> lock(queue_mu_);
        ExtHarvestResult out{};
        out.combat_1v3 = combat_[0];
        out.combat_3v1 = combat_[1];
        out.games_finished = games_finished_;
        out.games_timed_out = std::max(0, total_games_target_ - games_finished_);

        const bool require_coupled_pair = bidirectional_ && !indep_dir_seeds_;
        auto quad_ready = [&](int d, std::size_t q) -> bool {
            if (require_coupled_pair) {
                return (qseats_[0][q].seen_mask == 0xFU) && (qseats_[1][q].seen_mask == 0xFU);
            }
            return qseats_[static_cast<std::size_t>(d)][q].seen_mask == 0xFU;
        };

        auto emit_dir = [&](int d,
                            int& n_out,
                            std::vector<double>& p_out,
                            std::vector<double>& sc_out,
                            std::vector<double>& cv_out) {
            const auto& vec = qseats_[static_cast<std::size_t>(d)];
            n_out = 0;
            for (std::size_t q = 0U; q < vec.size(); ++q) {
                if (quad_ready(d, q)) {
                    ++n_out;
                }
            }
            p_out.assign(static_cast<std::size_t>(n_out) * 4U, 0.0);
            sc_out.assign(static_cast<std::size_t>(n_out), 0.0);
            cv_out.assign(
                static_cast<std::size_t>(n_out) * static_cast<std::size_t>(mahcu::kAivatChannels),
                0.0
            );
            int idx = 0;
            for (std::size_t q = 0U; q < vec.size(); ++q) {
                if (!quad_ready(d, q)) {
                    continue;
                }
                const auto& qs = vec[q];
                const auto iu = static_cast<std::size_t>(idx);
                double sc = 0.0;
                for (int s = 0; s < 4; ++s) {
                    const int rk = std::min(3, static_cast<int>(qs.rank[s]));
                    p_out[iu * 4U + static_cast<std::size_t>(rk)] += 0.25;
                    sc += static_cast<double>(qs.score[s]);
                    if (use_aivat_) {
                        for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                            cv_out
                                [iu * static_cast<std::size_t>(mahcu::kAivatChannels) +
                                 static_cast<std::size_t>(c)] +=
                                0.25 * static_cast<double>(qs.cv[s][c]);
                        }
                    }
                }
                sc_out[iu] = sc * 0.25;
                ++idx;
            }
        };

        emit_dir(0, out.n_quads_1v3, out.quads_1v3_p, out.quads_1v3_score, out.quads_1v3_cv);
        if (bidirectional_) {
            emit_dir(1, out.n_quads_3v1, out.quads_3v1_p, out.quads_3v1_score, out.quads_3v1_cv);
        }
        return out;
    }

private:
    struct AllCohortsLock {
        std::vector<std::unique_lock<std::mutex>> locks;

        explicit AllCohortsLock(std::deque<std::mutex>& mus) {
            locks.reserve(mus.size());
            for (auto& mu : mus) {
                locks.emplace_back(mu);
            }
        }
    };

    struct QuadSeatAccum {
        std::uint8_t rank[4] = {0U, 0U, 0U, 0U};
        std::int32_t score[4] = {25000, 25000, 25000, 25000};
        float cv[4][mahcu::kAivatChannels] = {};
        std::uint8_t seen_mask = 0U;
    };

    static int validate_pos(const char* name, int val) {
        if (val <= 0) {
            throw std::invalid_argument(std::string("ExtEvalPool: ") + name + " must be positive");
        }
        return val;
    }

    void check_cohort(int c) const {
        if (c < 0 || c >= num_cohorts_) {
            throw std::out_of_range("ExtEvalPool: invalid cohort index");
        }
    }

    void decode_queue_idx(int k, int& d_out, int& q_out) const noexcept {
        if (bidirectional_) {
            d_out = k & 1;
            q_out = k >> 1;
        } else {
            d_out = 0;
            q_out = k;
        }
    }

    bool pull_next_assignment_locked(int g, int& d_out, int& q_out, int& s_out) noexcept {
        if ((batch_ % 4) == 0) {
            const int s = g & 3;
            if (next_idx_for_seat_[static_cast<std::size_t>(s)] >= total_quads_) {
                return false;
            }
            const int nk = next_idx_for_seat_[static_cast<std::size_t>(s)]++;
            decode_queue_idx(nk, d_out, q_out);
            s_out = s;
            return true;
        }
        if (next_flat_game_ >= total_games_target_) {
            return false;
        }
        const int idx = next_flat_game_++;
        const int nk = idx / 4;
        decode_queue_idx(nk, d_out, q_out);
        s_out = idx & 3;
        return true;
    }

    static void apply_hero_cand_actions(
        ExtCohort& coh,
        const std::int32_t* hero_cand_idx,
        int hero_len,
        bool allow_pause_neg1 = false
    ) {
        if (coh.n_hero <= 0) {
            return;
        }
        if (hero_cand_idx == nullptr || hero_len < coh.n_hero) {
            throw std::invalid_argument(
                "step_and_prepare: hero_cand_idx must be non-null with length >= n_hero"
            );
        }
        for (int slot = 0; slot < coh.n_hero; ++slot) {
            const auto su = static_cast<std::size_t>(slot);
            const int g = coh.hero_nn_lanes[su];
            const auto gu = static_cast<std::size_t>(g);
            if (allow_pause_neg1 && hero_cand_idx[slot] == -1) {
                coh.lane_paused[gu] = 1U;
                coh.lane_action[gu] = -1;
                continue;
            }
            const int nl = static_cast<int>(coh.hero_legal_counts.ptr[su]);
            int act = -1;
            if (nl > 0) {
                const int idx = std::clamp(static_cast<int>(hero_cand_idx[slot]), 0, nl - 1);
                act = coh.hero_cand_actions
                          [su * static_cast<std::size_t>(kExtV72MaxCands) +
                           static_cast<std::size_t>(idx)];
            }
            coh.lane_action[gu] = act;
        }
    }

    void step_single_lane_locked(
        ExtCohort& coh,
        int g,
        std::array<std::array<std::uint64_t, kExtCombatSlots>, 2>& loc_cb
    ) noexcept {
        const auto gu = static_cast<std::size_t>(g);
        coh.newly_done[gu] = 0U;
        if (coh.lane_paused[gu] != 0U) {
            return;
        }
        if (coh.lane_alive[gu] == 0U || coh.lane_quad[gu] < 0 || coh.latched_done[gu] != 0U) {
            return;
        }
        mahcu::State& st = coh.states[gu];
        if (st.terminated) {
            coh.latched_done[gu] = 1U;
            return;
        }
        int act = coh.lane_action[gu];
        if (!ext_pool_detail::is_legal_ext_action(st, act)) {
            act = ext_pool_detail::first_legal_fallback(st);
        }

        const ext_pool_detail::PreStepCombatSnap pre = ext_pool_detail::capture_pre_step_combat(st);
        const int actor = static_cast<int>(st.current_player) & 3;
        const auto actor_u = static_cast<std::size_t>(actor);
        const auto actor_bit = static_cast<std::uint8_t>(1U << static_cast<unsigned int>(actor));

        // 1. Pre-step fused Riichi snapshot capture (plus legacy 2-step kActionRiichi fallback)
        //    and non-Riichi last-discard (t_last -> t, valid == 2U) capture / call invalidation.
        if (mahcu::is_fused_riichi_action(act) &&
            st.legal_action_mask[mahcu::kActionRiichi] != 0U) {
            const bool is_tg = (act == mahcu::kActionRiichiTsumogiri);
            const int d_t37 = is_tg ? static_cast<int>(st.round.last_draw)
                                    : (act - mahcu::kActionRiichiDiscardFirst);
            if (d_t37 >= 0 && d_t37 < mahcu::kTileTypesWithRed) {
                RiichiSnapSlot& slot = coh.riichi_snaps[gu][actor_u];
                slot.state = st;
                scrub_riichi_snap_state(slot.state, actor, d_t37, is_tg);
                slot.valid = hydra3::tpu::kSnapRiichi;
                slot.d_tile37 = static_cast<std::uint8_t>(d_t37);
                slot.is_tsumogiri = is_tg ? 1U : 0U;
                slot.pad = 0U;
                coh.riichi_snap_mask[gu] =
                    static_cast<std::uint8_t>(coh.riichi_snap_mask[gu] | actor_bit);
                coh.riichi_pending_mask[gu] =
                    static_cast<std::uint8_t>(coh.riichi_pending_mask[gu] & ~actor_bit);
                coh.last_disc_snap_mask[gu] =
                    static_cast<std::uint8_t>(coh.last_disc_snap_mask[gu] & ~actor_bit);
            }
        } else if (
            act == mahcu::kActionRiichi && st.legal_action_mask[mahcu::kActionRiichi] != 0U
        ) {
            RiichiSnapSlot& slot = coh.riichi_snaps[gu][actor_u];
            slot.state = st;
            scrub_riichi_snap_state(slot.state, actor, -1, false);
            slot.valid = hydra3::tpu::kSnapEmpty;
            slot.d_tile37 = 0U;
            slot.is_tsumogiri = 0U;
            slot.pad = 0U;
            coh.riichi_pending_mask[gu] =
                static_cast<std::uint8_t>(coh.riichi_pending_mask[gu] | actor_bit);
            coh.last_disc_snap_mask[gu] =
                static_cast<std::uint8_t>(coh.last_disc_snap_mask[gu] & ~actor_bit);
        } else if ((coh.riichi_pending_mask[gu] & actor_bit) != 0U) {
            coh.riichi_pending_mask[gu] =
                static_cast<std::uint8_t>(coh.riichi_pending_mask[gu] & ~actor_bit);
            const bool is_tg = (act == mahcu::kActionTsumogiri);
            const int d_t37 = is_tg ? static_cast<int>(st.round.last_draw)
                                    : (mahcu::is_discard_action(act) ? act : -1);
            if (d_t37 >= 0 && d_t37 < mahcu::kTileTypesWithRed) {
                RiichiSnapSlot& slot = coh.riichi_snaps[gu][actor_u];
                slot.state.round.last_draw =
                    is_tg ? static_cast<mahcu::i8>(d_t37) : static_cast<mahcu::i8>(-1);
                slot.valid = hydra3::tpu::kSnapRiichi;
                slot.d_tile37 = static_cast<std::uint8_t>(d_t37);
                slot.is_tsumogiri = is_tg ? 1U : 0U;
                slot.pad = 0U;
                coh.riichi_snap_mask[gu] =
                    static_cast<std::uint8_t>(coh.riichi_snap_mask[gu] | actor_bit);
                coh.last_disc_snap_mask[gu] =
                    static_cast<std::uint8_t>(coh.last_disc_snap_mask[gu] & ~actor_bit);
            }
        } else if (!st.players.riichi[actor] && !st.players.riichi_declared[actor]) {
            if (mahcu::is_discard_action(act) || act == mahcu::kActionTsumogiri) {
                const bool is_tg = (act == mahcu::kActionTsumogiri);
                const int d_t37 = is_tg ? static_cast<int>(st.round.last_draw) : act;
                const bool after_call = (!is_tg && st.round.last_draw < 0);
                RiichiSnapSlot& slot = coh.riichi_snaps[gu][actor_u];
                if (slot.valid != hydra3::tpu::kSnapRiichi && d_t37 >= 0 &&
                    d_t37 < mahcu::kTileTypesWithRed) {
                    slot.state = st;
                    scrub_riichi_snap_state(slot.state, actor, d_t37, is_tg);
                    slot.valid = hydra3::tpu::kSnapLastDiscard;
                    slot.d_tile37 = static_cast<std::uint8_t>(d_t37);
                    slot.is_tsumogiri = is_tg ? 1U : 0U;
                    slot.pad = after_call ? hydra3::tpu::kSnapFlagAfterCall : 0U;
                    coh.last_disc_snap_mask[gu] =
                        static_cast<std::uint8_t>(coh.last_disc_snap_mask[gu] | actor_bit);
                }
            } else if (
                act == mahcu::kActionPon || act == mahcu::kActionPonRed ||
                act == mahcu::kActionOpenKan || mahcu::is_chi_action(act) ||
                mahcu::is_self_kan_action(act)
            ) {
                RiichiSnapSlot& slot = coh.riichi_snaps[gu][actor_u];
                if (slot.valid == hydra3::tpu::kSnapLastDiscard) {
                    slot.valid = hydra3::tpu::kSnapEmpty;
                    slot.d_tile37 = 0U;
                    slot.is_tsumogiri = 0U;
                    slot.pad = 0U;
                }
                coh.last_disc_snap_mask[gu] =
                    static_cast<std::uint8_t>(coh.last_disc_snap_mask[gu] & ~actor_bit);
            }
        }

        // 2. Pre-step post-Riichi Ankan invalidation.
        if ((coh.riichi_snap_mask[gu] & actor_bit) != 0U && mahcu::is_self_kan_action(act)) {
            coh.riichi_snaps[gu][actor_u].valid = hydra3::tpu::kSnapEmpty;
            coh.riichi_snap_mask[gu] =
                static_cast<std::uint8_t>(coh.riichi_snap_mask[gu] & ~actor_bit);
        }

        mahcu::AivatLaneState* av4 = coh.aivat_states.data() + gu * 4U;
        if (use_aivat_) {
            hydra3::tpu_host::vr2_detail::aivat_pre_action_ura_4p(st, coh.deals[gu], act, av4);
        }

        mahcu::step_with_seed(tables_, st, act, coh.seeds[gu], coh.deals[gu], ecfg_);

        // 3. Post-step kyoku-boundary / termination invalidation (0 cost when no active snaps).
        if (coh.riichi_snap_mask[gu] != 0U || coh.riichi_pending_mask[gu] != 0U ||
            coh.last_disc_snap_mask[gu] != 0U) {
            if (hydra3::tpu_host::vr2_detail::detect_kyoku_boundary(
                    st.terminated,
                    pre.round,
                    pre.honba,
                    pre.live_wall,
                    static_cast<int>(st.round.round),
                    static_cast<int>(st.round.honba),
                    hydra3::tpu_host::vr2_detail::compute_live_wall(st)
                )) {
                coh.clear_riichi_snaps_lane(gu);
            }
        }

        const int d = coh.lane_dir[gu] & 1;
        const int hero_seat = coh.lane_seat[gu] & 3;
        ++coh.lane_step_count[gu];
        ext_pool_detail::accumulate_combat_on_kyoku_end(
            pre,
            st,
            act,
            hero_seat,
            d != 0,
            coh.lane_hanchan_flags[gu],
            loc_cb[static_cast<std::size_t>(d)].data()
        );

        if (st.terminated) {
            coh.latched_done[gu] = 1U;
            coh.newly_done[gu] = 1U;
            for (int p = 0; p < mahcu::kPlayers; ++p) {
                const auto pu = static_cast<std::size_t>(p);
                coh.done_rank4[gu][pu] = static_cast<std::uint8_t>(
                    ext_pool_detail::eval_rank_4(st.round.score, st.round.init_wind, p)
                );
                coh.done_score4[gu][pu] = st.round.score[p] * 100;
            }
            coh.done_rank[gu] = coh.done_rank4[gu][static_cast<std::size_t>(hero_seat)];
            coh.done_score[gu] = coh.done_score4[gu][static_cast<std::size_t>(hero_seat)];
            if (use_aivat_) {
                float* dst_cv =
                    coh.done_cv.data() + gu * static_cast<std::size_t>(mahcu::kAivatChannels);
                const float* src_cv = av4[hero_seat].accum;
                for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                    dst_cv[c] = src_cv[c];
                }
            }
        } else if (use_aivat_) {
            hydra3::tpu_host::vr2_detail::aivat_observe_post_step_4p(
                tables_,
                st,
                coh.deals[gu],
                av4
            );
        }
    }

    void assign_lane_seat_policy_locked(
        ExtCohort& coh,
        std::size_t gu,
        int quad,
        int dir,
        int seat
    ) const noexcept {
        std::array<std::uint8_t, 4> sp{};
        if (mixed_mode_) {
            const int pat_idx = (quad >= 0) ? (quad % 3) : 0;
            const auto& pat = mixed_rel_patterns_[static_cast<std::size_t>(pat_idx)];
            for (int rel = 0; rel < 4; ++rel) {
                sp[static_cast<std::size_t>((seat + rel) & 3)] = pat[static_cast<std::size_t>(rel)];
            }
        } else {
            const bool sw = (dir != 0);
            for (int p = 0; p < 4; ++p) {
                sp[static_cast<std::size_t>(p)] = ((p == (seat & 3)) != sw) ? 1U : 0U;
            }
        }
        coh.lane_seat_policy[gu] = sp;
    }

    void commit_done_and_refill_locked(
        ExtCohort& coh,
        const std::array<std::array<std::uint64_t, kExtCombatSlots>, 2>& comb_sum
    ) {
        const int b = coh.batch;
        coh.refill_lanes.clear();
        {
            const std::lock_guard<std::mutex> qlock(queue_mu_);
            for (std::size_t d = 0U; d < 2U; ++d) {
                for (int k = 0; k < kExtCombatSlots; ++k) {
                    combat_[d][static_cast<std::size_t>(k)] +=
                        comb_sum[d][static_cast<std::size_t>(k)];
                }
            }
            for (int g = 0; g < b; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                if (coh.newly_done[gu] == 0U) {
                    continue;
                }
                coh.newly_done[gu] = 0U;
                const int d = coh.lane_dir[gu];
                const int q = coh.lane_quad[gu];
                const int s = coh.lane_seat[gu] & 3;
                if (!disable_refill_ && q >= 0 && d >= 0 && d < n_dirs_ &&
                    static_cast<std::size_t>(q) < qseats_[static_cast<std::size_t>(d)].size()) {
                    QuadSeatAccum& qs =
                        qseats_[static_cast<std::size_t>(d)][static_cast<std::size_t>(q)];
                    qs.rank[s] = std::min<std::uint8_t>(3U, coh.done_rank[gu]);
                    qs.score[s] = coh.done_score[gu];
                    if (use_aivat_) {
                        const float* src_cv = coh.done_cv.data() +
                            gu * static_cast<std::size_t>(mahcu::kAivatChannels);
                        for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                            qs.cv[s][c] = src_cv[c];
                        }
                    }
                    qs.seen_mask = static_cast<std::uint8_t>(
                        qs.seen_mask | static_cast<std::uint8_t>(1U << static_cast<unsigned int>(s))
                    );
                    ++games_finished_;
                }
                if (mixed_mode_) {
                    MixedGameRecord rec{};
                    rec.quad = q;
                    rec.seat_o = static_cast<std::uint8_t>(s);
                    rec.seat_policy = coh.lane_seat_policy[gu];
                    rec.rank4 = coh.done_rank4[gu];
                    rec.score4 = coh.done_score4[gu];
                    if (use_aivat_) {
                        const float* src_cv = coh.done_cv.data() +
                            gu * static_cast<std::size_t>(mahcu::kAivatChannels);
                        for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                            rec.cv_o[static_cast<std::size_t>(c)] = src_cv[c];
                        }
                    }
                    mixed_game_records_.push_back(rec);
                }

                coh.clear_riichi_snaps_lane(gu);
                coh.lane_paused[gu] = 0U;
                if (disable_refill_) {
                    coh.latched_done[gu] = 1U;
                    coh.lane_alive[gu] = 0U;
                    continue;
                }

                int nd = 0;
                int nq = 0;
                int ns = 0;
                if (pull_next_assignment_locked(g, nd, nq, ns)) {
                    const bool use_force_swap =
                        (mixed_mode_ && force_swap_seed_ && !bidirectional_);
                    const bool nsw = use_force_swap ? true : (nd != 0);
                    const bool indep_dir = use_force_swap ? true : indep_dir_seeds_;
                    coh.lane_dir[gu] = nd;
                    coh.lane_quad[gu] = nq;
                    coh.lane_seat[gu] = ns;
                    assign_lane_seat_policy_locked(coh, gu, nq, nd, ns);
                    coh.seeds[gu] = ext_eval_quad_seed(eval_seed_, nq + 1, nsw, indep_dir);
                    coh.deals[gu] = 0U;
                    coh.latched_done[gu] = 0U;
                    coh.lane_hanchan_flags[gu] = 0U;
                    coh.lane_step_count[gu] = 0;
                    coh.done_rank4[gu] = {0U, 0U, 0U, 0U};
                    coh.done_score4[gu] = {25000, 25000, 25000, 25000};
                    coh.refill_lanes.push_back(g);
                } else {
                    coh.lane_quad[gu] = -1;
                    coh.latched_done[gu] = 1U;
                }
            }
        }

        const int n_refill = static_cast<int>(coh.refill_lanes.size());
        if (n_refill > 0) {
            pool_.parallel_for_dynamic(n_refill, 4, [&](int lo, int hi) {
                for (int i = lo; i < hi; ++i) {
                    const int g = coh.refill_lanes[static_cast<std::size_t>(i)];
                    const auto gu = static_cast<std::size_t>(g);
                    mahcu::reset_with_seed(
                        tables_,
                        coh.states[gu],
                        coh.seeds[gu],
                        coh.deals[gu],
                        ecfg_
                    );
                    if (use_aivat_) {
                        ext_pool_detail::reset_eval_aivat_lane(
                            tables_,
                            coh.states[gu],
                            coh.deals[gu],
                            coh.aivat_states.data() + gu * 4U
                        );
                    }
                }
            });
        }
    }

    void step_commit_refill_locked(ExtCohort& coh) {
        const int b = coh.batch;
        for (auto& wc : worker_cb_) {
            wc.cb[0].fill(0ULL);
            wc.cb[1].fill(0ULL);
        }

        pool_.parallel_for_indexed(b, 8, [&](int wid, int lo, int hi) {
            auto& loc_cb = worker_cb_[static_cast<std::size_t>(wid)].cb;
            for (int g = lo; g < hi; ++g) {
                step_single_lane_locked(coh, g, loc_cb);
            }
        });

        std::array<std::array<std::uint64_t, kExtCombatSlots>, 2> comb_sum{};
        for (const auto& wc : worker_cb_) {
            for (std::size_t d = 0U; d < 2U; ++d) {
                for (int k = 0; k < kExtCombatSlots; ++k) {
                    comb_sum[d][static_cast<std::size_t>(k)] +=
                        wc.cb[d][static_cast<std::size_t>(k)];
                }
            }
        }

        commit_done_and_refill_locked(coh, comb_sum);
    }

    void encode_mortal_and_hero_slots_locked(
        const ExtCohort& coh,
        const ext_pool_detail::MortalEncodeTarget& mt,
        const ext_pool_detail::HeroEncodeTarget& ht,
        bool packed,
        bool agari_guard
    ) {
        const int n_nn = mt.n_nn;
        const int n_hero = ht.n_hero;
        if (n_nn <= 0 && n_hero <= 0) {
            return;
        }
        if (n_nn > 0) {
            ensure_mortal_caches_locked();
        }

        // Parallelize shanten/turn classification (when n_nn >= 64) and selectively split either
        // all sh==3 hands (small batch < split_thr) OR up to 4 extreme `len_div3 == 4 &&
        // t_rem >= 15` monsters to eliminate 19 ms single-core spikes while preserving ~80%
        // inter-candidate cache sharing on normal sh==3 hands.
        mortal_sh3_slots_.clear();
        mortal_non_sh3_order_.clear();
        mortal_sh3_tasks_.clear();
        if (n_nn > 0) {
            mortal_bucket_tag_.resize(static_cast<std::size_t>(n_nn));
            mortal_sp_key_.resize(static_cast<std::size_t>(n_nn));
            auto classify_range = [&](int lo, int hi) noexcept {
                for (int slot = lo; slot < hi; ++slot) {
                    const auto su = static_cast<std::size_t>(slot);
                    const int g = mt.lanes[slot];
                    int rt_sh = 0;
                    int t_rem = 0;
                    int len_div3 = 0;
                    mortal_classify_sp_slot(
                        coh.states[static_cast<std::size_t>(g)],
                        tables_,
                        rt_sh,
                        t_rem,
                        len_div3
                    );
                    if (rt_sh == 3 && t_rem >= 4) {
                        mortal_bucket_tag_[su] =
                            static_cast<std::uint8_t>(128 + std::min(t_rem, 127));
                        mortal_sp_key_[su] = static_cast<std::uint16_t>(
                            (static_cast<unsigned int>(std::clamp(len_div3, 0, 4)) << 8U) |
                            static_cast<unsigned int>(std::clamp(t_rem, 0, 255))
                        );
                    } else {
                        std::uint8_t b = 4U;
                        if (rt_sh == 3 && t_rem == 3) {
                            b = 0U;
                        } else if (rt_sh == 2 && t_rem >= 10) {
                            b = 1U;
                        } else if (rt_sh == 2 && t_rem >= 2) {
                            b = 2U;
                        } else if (rt_sh == 1 && t_rem >= 1) {
                            b = 3U;
                        }
                        mortal_bucket_tag_[su] = b;
                        mortal_sp_key_[su] = 0U;
                    }
                }
            };
            if (n_nn >= 64) {
                pool_.parallel_for_dynamic(n_nn, 16, classify_range);
            } else {
                classify_range(0, n_nn);
            }

            int non_sh3_cnt[5] = {0, 0, 0, 0, 0};
            for (int slot = 0; slot < n_nn; ++slot) {
                const std::uint8_t tag = mortal_bucket_tag_[static_cast<std::size_t>(slot)];
                if (tag >= 128U) {
                    mortal_sh3_slots_.push_back(slot);
                } else if (tag < 5U) {
                    ++non_sh3_cnt[tag];
                }
            }

            const int n_sh3_raw = static_cast<int>(mortal_sh3_slots_.size());
            if (n_sh3_raw > 1) {
                std::sort(
                    mortal_sh3_slots_.begin(),
                    mortal_sh3_slots_.end(),
                    [&](int sa, int sb) noexcept {
                        const std::uint16_t ka = mortal_sp_key_[static_cast<std::size_t>(sa)];
                        const std::uint16_t kb = mortal_sp_key_[static_cast<std::size_t>(sb)];
                        if (ka != kb) {
                            return ka > kb;
                        }
                        return sa < sb;
                    }
                );
            }

            const int split_thr = std::max(8, num_threads_ / 2);
            constexpr std::uint16_t kExtremeMonsterKey = (4U << 8U) | 10U;
            constexpr int kMaxExtremeMonsterSplits = 8;
            int n_sh3_split = 0;
            if (n_sh3_raw < split_thr) {
                n_sh3_split = n_sh3_raw;
            } else {
                while (n_sh3_split < n_sh3_raw && n_sh3_split < kMaxExtremeMonsterSplits &&
                       mortal_sp_key_[static_cast<std::size_t>(
                           mortal_sh3_slots_[static_cast<std::size_t>(n_sh3_split)]
                       )] >= kExtremeMonsterKey) {
                    ++n_sh3_split;
                }
            }

            const int n_sh3_prepended = n_sh3_raw - n_sh3_split;
            const int n_non_sh3_total = n_sh3_prepended + non_sh3_cnt[0] + non_sh3_cnt[1] +
                non_sh3_cnt[2] + non_sh3_cnt[3] + non_sh3_cnt[4];
            mortal_non_sh3_order_.resize(static_cast<std::size_t>(n_non_sh3_total));
            for (int i = 0; i < n_sh3_prepended; ++i) {
                mortal_non_sh3_order_[static_cast<std::size_t>(i)] =
                    mortal_sh3_slots_[static_cast<std::size_t>(n_sh3_split + i)];
            }
            mortal_sh3_slots_.resize(static_cast<std::size_t>(n_sh3_split));

            int off[5] = {
                n_sh3_prepended,
                n_sh3_prepended + non_sh3_cnt[0],
                n_sh3_prepended + non_sh3_cnt[0] + non_sh3_cnt[1],
                n_sh3_prepended + non_sh3_cnt[0] + non_sh3_cnt[1] + non_sh3_cnt[2],
                n_sh3_prepended + non_sh3_cnt[0] + non_sh3_cnt[1] + non_sh3_cnt[2] + non_sh3_cnt[3],
            };
            for (int slot = 0; slot < n_nn; ++slot) {
                const std::uint8_t b = mortal_bucket_tag_[static_cast<std::size_t>(slot)];
                if (b < 5U) {
                    mortal_non_sh3_order_[static_cast<std::size_t>(off[b]++)] = slot;
                }
            }
        }

        const int n_sh3 = static_cast<int>(mortal_sh3_slots_.size());
        if (n_sh3 > 0) {
            if (mortal_sh3_jobs_.size() < static_cast<std::size_t>(n_sh3)) {
                mortal_sh3_jobs_.resize(static_cast<std::size_t>(n_sh3));
            }
            pool_.parallel_for_dynamic(n_sh3, 1, [&](int lo, int hi) {
                for (int j = lo; j < hi; ++j) {
                    const int slot = mortal_sh3_slots_[static_cast<std::size_t>(j)];
                    const int dst_slot = (mt.dst_slots != nullptr) ? mt.dst_slots[slot] : slot;
                    const auto du = static_cast<std::size_t>(dst_slot);
                    const int g = mt.lanes[slot];
                    std::uint8_t* mask_dst =
                        mt.mask46 + du * static_cast<std::size_t>(kMortalActSpace);
                    mortal_sh3_prep_job(
                        coh.states[static_cast<std::size_t>(g)],
                        tables_,
                        dst_slot,
                        g,
                        mask_dst,
                        mortal_sh3_jobs_[static_cast<std::size_t>(j)]
                    );
                }
            });

            mortal_sh3_order_.resize(static_cast<std::size_t>(n_sh3));
            for (int j = 0; j < n_sh3; ++j) {
                mortal_sh3_order_[static_cast<std::size_t>(j)] = j;
            }
            std::sort(
                mortal_sh3_order_.begin(),
                mortal_sh3_order_.end(),
                [&](int a, int b) noexcept {
                    const MortalSh3Job& ja = mortal_sh3_jobs_[static_cast<std::size_t>(a)];
                    const MortalSh3Job& jb = mortal_sh3_jobs_[static_cast<std::size_t>(b)];
                    if (ja.len_div3 != jb.len_div3) {
                        return ja.len_div3 > jb.len_div3;
                    }
                    if (ja.T != jb.T) {
                        return ja.T > jb.T;
                    }
                    if (ja.depth1_split != jb.depth1_split) {
                        return ja.depth1_split;
                    }
                    if (ja.nc != jb.nc) {
                        return ja.nc > jb.nc;
                    }
                    return ja.slot < jb.slot;
                }
            );

            int d1_needed = 0;
            for (int ord = 0; ord < n_sh3; ++ord) {
                const int j = mortal_sh3_order_[static_cast<std::size_t>(ord)];
                MortalSh3Job& job = mortal_sh3_jobs_[static_cast<std::size_t>(j)];
                if (!job.fallback_only && job.n_left > 0 && job.nc > 0 && job.depth1_split) {
                    job.depth1_cand_base = d1_needed;
                    d1_needed += job.nc;
                }
            }
            if (mortal_sh3_d1_cands_.size() < static_cast<std::size_t>(d1_needed)) {
                mortal_sh3_d1_cands_.resize(static_cast<std::size_t>(d1_needed));
            }
            if (d1_needed > 0) {
                mortal_sh3_d1_owners_.resize(static_cast<std::size_t>(d1_needed));
                for (int ord = 0; ord < n_sh3; ++ord) {
                    const int j = mortal_sh3_order_[static_cast<std::size_t>(ord)];
                    const MortalSh3Job& job = mortal_sh3_jobs_[static_cast<std::size_t>(j)];
                    if (!job.fallback_only && job.n_left > 0 && job.nc > 0 && job.depth1_split) {
                        for (int ci = 0; ci < job.nc; ++ci) {
                            mortal_sh3_d1_owners_[static_cast<std::size_t>(
                                job.depth1_cand_base + ci
                            )] = ext_pool_detail::MortalSh3D1Owner{j, ci};
                        }
                    }
                }
                // Parallelize depth-1 draw precomputation across disjoint 64B-aligned
                // `MortalSh3Depth1Cand` & `job.cands[ci]` slots (100% DRF & deterministic).
                auto prep_d1_range = [&](int lo, int hi) noexcept {
                    for (int idx = lo; idx < hi; ++idx) {
                        const ext_pool_detail::MortalSh3D1Owner& ow =
                            mortal_sh3_d1_owners_[static_cast<std::size_t>(idx)];
                        mortal_sh3_prep_depth1_cand(
                            tables_,
                            mortal_sh3_jobs_[static_cast<std::size_t>(ow.job_idx)],
                            ow.cand_idx,
                            mortal_sh3_d1_cands_[static_cast<std::size_t>(idx)]
                        );
                    }
                };
                if (d1_needed >= 8) {
                    pool_.parallel_for_dynamic(d1_needed, 1, prep_d1_range);
                } else {
                    prep_d1_range(0, d1_needed);
                }
            }

            for (int ord = 0; ord < n_sh3; ++ord) {
                const int j = mortal_sh3_order_[static_cast<std::size_t>(ord)];
                const MortalSh3Job& job = mortal_sh3_jobs_[static_cast<std::size_t>(j)];
                if (job.fallback_only || job.n_left <= 0 || job.nc <= 0) {
                    continue;
                }
                if (job.depth1_split) {
                    for (int ci = 0; ci < job.nc; ++ci) {
                        const auto d1_idx = static_cast<std::size_t>(job.depth1_cand_base + ci);
                        const MortalSh3Depth1Cand& d1 = mortal_sh3_d1_cands_[d1_idx];
                        for (int ii = 0; ii < d1.n_items; ++ii) {
                            mortal_sh3_tasks_.push_back(MortalSh3Task{j, ci, ii});
                        }
                    }
                } else {
                    for (int ci = 0; ci < job.nc; ++ci) {
                        mortal_sh3_tasks_.push_back(MortalSh3Task{j, ci, -1});
                    }
                }
            }
        }

        const int n_sh3_tasks = static_cast<int>(mortal_sh3_tasks_.size());
        const int n_non_sh3 = static_cast<int>(mortal_non_sh3_order_.size());
        const int total_items = n_sh3_tasks + n_non_sh3 + n_hero;
        if (total_items > 0) {
            for (auto& tag : worker_sh3_tag_) {
                tag.last_job = -1;
            }
            pool_.parallel_for_indexed(total_items, 1, [&](int wid, int lo, int hi) {
                MortalThreadCache* m_cache =
                    (n_nn > 0) ? mortal_caches_[static_cast<std::size_t>(wid)].get() : nullptr;
                int& last_sh3_job = worker_sh3_tag_[static_cast<std::size_t>(wid)].last_job;
                for (int idx = lo; idx < hi; ++idx) {
                    if (idx < n_sh3_tasks) {
                        const MortalSh3Task& task =
                            mortal_sh3_tasks_[static_cast<std::size_t>(idx)];
                        mortal_sh3_run_task(
                            tables_,
                            *m_cache,
                            mortal_sh3_jobs_[static_cast<std::size_t>(task.job_idx)],
                            mortal_sh3_d1_cands_.data(),
                            task,
                            last_sh3_job
                        );
                    } else if (idx < n_sh3_tasks + n_non_sh3) {
                        last_sh3_job = -1;
                        const int slot =
                            mortal_non_sh3_order_[static_cast<std::size_t>(idx - n_sh3_tasks)];
                        const int dst_slot = (mt.dst_slots != nullptr) ? mt.dst_slots[slot] : slot;
                        const auto du = static_cast<std::size_t>(dst_slot);
                        const int g = mt.lanes[slot];
                        std::uint8_t* mask_dst =
                            mt.mask46 + du * static_cast<std::size_t>(kMortalActSpace);
                        if (packed) {
                            std::uint32_t* bin_dst =
                                mt.obs_bin + du * static_cast<std::size_t>(kMortalPackedBinU32s);
                            float* cont_dst = mt.obs_cont +
                                du * static_cast<std::size_t>(kMortalPackedContFloats);
                            encode_mortal_packed_single(
                                coh.states[static_cast<std::size_t>(g)],
                                tables_,
                                *m_cache,
                                bin_dst,
                                cont_dst,
                                mask_dst,
                                false,
                                false,
                                agari_guard
                            );
                        } else {
                            float* obs_dst =
                                mt.obs_unpacked + du * static_cast<std::size_t>(kMortalObsFloats);
                            encode_mortal_single_ext(
                                coh.states[static_cast<std::size_t>(g)],
                                tables_,
                                *m_cache,
                                obs_dst,
                                mask_dst,
                                false,
                                false,
                                true,
                                agari_guard
                            );
                        }
                    } else {
                        const int h_idx = idx - n_sh3_tasks - n_non_sh3;
                        const int dst_slot =
                            (ht.dst_slots != nullptr) ? ht.dst_slots[h_idx] : h_idx;
                        const auto du = static_cast<std::size_t>(dst_slot);
                        const int g = ht.lanes[h_idx];
                        const std::uint8_t pol =
                            (ht.slot_policy != nullptr) ? ht.slot_policy[du] : 1U;
                        const int slot_wv = (pol == 2U) ? ht.wire_version_b : ht.wire_version;
                        const auto h_evu = static_cast<std::size_t>(ht.max_events);
                        mahcu::u16* const ext_slot_ptr = (ht.tok_ext != nullptr)
                            ? (ht.tok_ext +
                               du * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73))
                            : nullptr;
                        mahcu::u16* const cf_slot_ptr = (ht.cand_feat != nullptr)
                            ? (ht.cand_feat +
                               du *
                                   static_cast<std::size_t>(
                                       hydra3::tpu_host::kTpuCandFeatFloatsV73
                                   ))
                            : nullptr;
                        mahcu::u16* const pass_ext =
                            hydra3::tpu_host::wire_has_tok_ext(slot_wv) ? ext_slot_ptr : nullptr;
                        mahcu::u16* const pass_cf =
                            hydra3::tpu_host::wire_has_cand_feat(slot_wv) ? cf_slot_ptr : nullptr;
                        if (ext_slot_ptr != nullptr && pass_ext == nullptr) {
                            std::memset(
                                ext_slot_ptr,
                                0,
                                static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73) *
                                    sizeof(mahcu::u16)
                            );
                        }
                        if (cf_slot_ptr != nullptr && pass_cf == nullptr) {
                            std::memset(
                                cf_slot_ptr,
                                0,
                                static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73) *
                                    sizeof(mahcu::u16)
                            );
                        }
                        mahcu::u32* const ev_slot_ptr = ht.events_u32 + du * h_evu;
                        ext_pool_detail::encode_v72_single_slot(
                            tables_,
                            coh.states[static_cast<std::size_t>(g)],
                            rules_,
                            meta_,
                            ht.tok_pad128 + du * 39U * 128U,
                            ev_slot_ptr,
                            ht.event_lens + du,
                            ht.desc_bk + du * 32U * 16U,
                            ht.cand_actions + du * 32U,
                            ht.legal_counts + du,
                            slot_wv,
                            pass_ext,
                            pass_cf
                        );
                        const std::size_t slot_evu = static_cast<std::size_t>(
                            hydra3::tpu_host::max_events_for_wire(slot_wv)
                        );
                        if (h_evu > slot_evu) {
                            std::memset(
                                ev_slot_ptr + slot_evu,
                                0,
                                (h_evu - slot_evu) * sizeof(mahcu::u32)
                            );
                        }
                    }
                }
            });
        }

        if (n_sh3 > 0) {
            pool_.parallel_for_dynamic(n_sh3, 1, [&](int lo, int hi) {
                for (int j = lo; j < hi; ++j) {
                    MortalSh3Job& job = mortal_sh3_jobs_[static_cast<std::size_t>(j)];
                    const auto du = static_cast<std::size_t>(job.slot);
                    const mahcu::State& st = coh.states[static_cast<std::size_t>(job.lane)];
                    std::uint8_t* mask_dst =
                        mt.mask46 + du * static_cast<std::size_t>(kMortalActSpace);
                    if (packed) {
                        std::uint32_t* bin_dst =
                            mt.obs_bin + du * static_cast<std::size_t>(kMortalPackedBinU32s);
                        float* cont_dst =
                            mt.obs_cont + du * static_cast<std::size_t>(kMortalPackedContFloats);
                        mortal_sh3_finalize_job_packed(
                            st,
                            tables_,
                            job,
                            mortal_sh3_d1_cands_.data(),
                            bin_dst,
                            cont_dst,
                            mask_dst,
                            agari_guard
                        );
                    } else {
                        float* obs_dst =
                            mt.obs_unpacked + du * static_cast<std::size_t>(kMortalObsFloats);
                        mortal_sh3_finalize_job_unpacked(
                            st,
                            tables_,
                            job,
                            mortal_sh3_d1_cands_.data(),
                            obs_dst,
                            mask_dst,
                            agari_guard
                        );
                    }
                }
            });
        }
    }

    void pack_epsilon_2d_locked(
        const EpsilonBatchBuffers& eb,
        int b_pad,
        Eps2DPack& out,
        int n_valid = -1,
        bool sparse_tail = false
    ) {
        pack_epsilon_2d_with_executor(
            eb,
            b_pad,
            out,
            [&](int total, const auto& fn) {
                if (total <= 2) {
                    fn(0, total);
                } else {
                    pool_.parallel_for_dynamic(total, 2, fn);
                }
            },
            n_valid,
            sparse_tail
        );
    }

    void pack_eps_flat_locked(const EpsilonBatchBuffers& eb, int b_pad, EpsFlatPack& out) {
        const EpsFlatLayout L =
            compute_eps_flat_layout(b_pad, eb.max_ev, eb.max_tr, eb.max_act, eb.rel_attr_only);
        out.ensure(L);
        out.valid = (b_pad > 0);
        if (b_pad <= 0) {
            return;
        }
        eps_copy_tasks_.clear();
        constexpr std::size_t kChunkBytes = 262144U;
        auto push_seg = [&]<typename T>(T* dst_base, const T* src, EpsFlatSlice sl) {
            const std::size_t raw = sl.end - sl.start;
            const std::size_t pad = ext_pool_detail::align128_elems(raw) - raw;
            auto* dst_b = reinterpret_cast<std::byte*>(dst_base + sl.start);
            const auto* src_b = reinterpret_cast<const std::byte*>(src);
            const std::size_t total_bytes = raw * sizeof(T);
            const std::size_t pad_bytes = pad * sizeof(T);
            if (total_bytes == 0U && pad_bytes == 0U) {
                return;
            }
            if (total_bytes == 0U) {
                eps_copy_tasks_.push_back(
                    ext_pool_detail::EpsCopyChunk{nullptr, nullptr, 0U, dst_b, pad_bytes}
                );
                return;
            }
            for (std::size_t off = 0U; off < total_bytes; off += kChunkBytes) {
                const std::size_t len = std::min(kChunkBytes, total_bytes - off);
                const bool is_last = (off + len == total_bytes);
                eps_copy_tasks_.push_back(
                    ext_pool_detail::EpsCopyChunk{
                        dst_b + off,
                        src_b + off,
                        len,
                        is_last ? (dst_b + total_bytes) : nullptr,
                        is_last ? pad_bytes : 0U,
                    }
                );
            }
        };

        push_seg(out.flat_i32.ptr, eb.round_cat.data(), L.round_cat);
        push_seg(out.flat_i32.ptr, eb.seat_cat.data(), L.seat_cat);
        push_seg(out.flat_i32.ptr, eb.tile_cat.data(), L.tile_cat);
        push_seg(out.flat_i32.ptr, eb.event_cat.data(), L.event_cat);
        push_seg(out.flat_i32.ptr, eb.n_events.data(), L.n_events);
        push_seg(out.flat_i32.ptr, eb.trans_cat.data(), L.trans_cat);
        push_seg(out.flat_i32.ptr, eb.trans_code.data(), L.trans_code);
        push_seg(out.flat_i32.ptr, eb.n_trans.data(), L.n_trans);
        push_seg(out.flat_i32.ptr, eb.action_col.data(), L.action_col);
        push_seg(out.flat_i32.ptr, eb.n_actions.data(), L.n_actions);

        push_seg(out.flat_f32.ptr, eb.round_scalar.data(), L.round_scalar);
        push_seg(out.flat_f32.ptr, eb.seat_scalar.data(), L.seat_scalar);
        push_seg(out.flat_f32.ptr, eb.event_scalar.data(), L.event_scalar);
        push_seg(out.flat_f32.ptr, eb.trans_scalar.data(), L.trans_scalar);
        push_seg(out.flat_f32.ptr, eb.discard_exact.data(), L.discard_exact);
        push_seg(out.flat_f32.ptr, eb.action_exact.data(), L.action_exact);
        push_seg(out.flat_f32.ptr, eb.prior.data(), L.prior);

        if (eb.rel_attr_only) {
            push_seg(out.flat_i16.ptr, eb.rel_attr.data(), L.rel);
        } else {
            push_seg(out.flat_i16.ptr, eb.rel_codes.data(), L.rel);
        }

        const int n_tasks = static_cast<int>(eps_copy_tasks_.size());
        auto run_range = [&](int lo, int hi) noexcept {
            for (int i = lo; i < hi; ++i) {
                const ext_pool_detail::EpsCopyChunk& c =
                    eps_copy_tasks_[static_cast<std::size_t>(i)];
                if (c.copy_bytes > 0U) {
                    std::memcpy(c.dst, c.src, c.copy_bytes);
                }
                if (c.pad_bytes > 0U) {
                    std::memset(c.pad_dst, 0, c.pad_bytes);
                }
            }
        };
        if (n_tasks <= 2) {
            run_range(0, n_tasks);
        } else {
            pool_.parallel_for_dynamic(n_tasks, 1, run_range);
        }
    }

    // Prepares Hero and Opponent NN batches for `coh`. If all alive lanes are bypassed on this
    // tick (n_hero == 0 && n_opp == 0 && n_alive > 0), steps those bypassed lanes immediately in
    // C++ to avoid zero-work TPU bubble ticks.
    void prepare_cohort_loop_locked(
        ExtCohort& coh,
        const std::vector<int>& b_hero_buckets,
        const std::vector<int>& b_opp_buckets
    ) {
        constexpr int kMaxQuickIters = 512;
        for (int iter = 0; iter < kMaxQuickIters; ++iter) {
            prepare_cohort_once_locked(coh, b_hero_buckets, b_opp_buckets);
            if (coh.cohort_done || coh.n_hero > 0 || coh.n_opp > 0 || coh.n_quick_bypass == 0) {
                return;
            }
            step_commit_refill_locked(coh);
        }
        prepare_cohort_once_locked(coh, b_hero_buckets, b_opp_buckets);
    }

    void prepare_cohort_once_locked(
        ExtCohort& coh,
        const std::vector<int>& b_hero_buckets,
        const std::vector<int>& b_opp_buckets
    ) {
        coh.hero_nn_lanes.clear();
        coh.hero_slot_policy.clear();
        coh.opp_active_lanes.clear();
        coh.n_alive = 0;
        coh.n_paused = 0;
        coh.n_quick_bypass = 0;
        coh.n_hero = 0;
        coh.b_hero = 0;
        coh.n_opp = 0;
        coh.b_opp = 0;
        coh.n_opp_main = 0;
        coh.n_opp_strag = 0;
        coh.b_opp_strag = 0;
        coh.n_pass2 = 0;
        coh.b_pass2 = 0;
        coh.eps_active_bucket = 0;
        coh.eps_strag_bucket = -1;
        coh.mortal_p1_checked = false;

        const ExtOppKind ok = opp_kind_.load(std::memory_order_acquire);
        if (ok == ExtOppKind::kEpsilon || ok == ExtOppKind::kMortal) {
            const int b = coh.batch;
            const auto bu = static_cast<std::size_t>(b);
            lane_cls_scratch_.resize(bu);
            if (ok == ExtOppKind::kEpsilon) {
                eps_lane_ev_est_.resize(bu);
            }
            auto classify_range = [&](int lo, int hi) noexcept {
                for (int g = lo; g < hi; ++g) {
                    const auto gu = static_cast<std::size_t>(g);
                    coh.lane_action[gu] = -1;
                    const mahcu::State& st = coh.states[gu];
                    if (coh.lane_quad[gu] < 0 || coh.latched_done[gu] != 0U || st.terminated) {
                        coh.lane_alive[gu] = 0U;
                        lane_cls_scratch_[gu] = 0U;
                        continue;
                    }
                    if (coh.lane_paused[gu] != 0U) {
                        coh.lane_alive[gu] = 1U;
                        lane_cls_scratch_[gu] = 5U;
                        continue;
                    }
                    coh.lane_alive[gu] = 1U;
                    bool has_any = false;
                    const int qa = ext_pool_detail::scan_legal_bypass(st, has_any);
                    if (qa >= 0) {
                        coh.lane_action[gu] = qa;
                        lane_cls_scratch_[gu] = 3U;
                        continue;
                    }
                    const int cur = static_cast<int>(st.current_player) & 3;
                    bool is_hero_turn = false;
                    std::uint8_t hero_pol = 1U;
                    if (mixed_mode_) {
                        hero_pol = coh.lane_seat_policy[gu][static_cast<std::size_t>(cur)];
                        is_hero_turn = (hero_pol != 0U);
                    } else {
                        const int hero_seat = coh.lane_seat[gu];
                        const bool sw = (coh.lane_dir[gu] != 0);
                        is_hero_turn = ((cur == hero_seat) != sw);
                    }
                    if (is_hero_turn) {
                        lane_cls_scratch_[gu] = (hero_pol == 2U) ? 4U : 1U;
                    } else if (ok == ExtOppKind::kEpsilon) {
                        if (!has_any || st.legal_action_mask[mahcu::kActionDummy] != 0U) {
                            coh.lane_action[gu] = mahcu::kActionDummy;
                            lane_cls_scratch_[gu] = 3U;
                        } else {
                            const int rstep =
                                std::min(static_cast<int>(st.round.round_step), kEpsMaxEvents);
                            const int nkd =
                                mahcu::clamp_int(static_cast<int>(st.round.n_kan_doras), 0, 4);
                            eps_lane_ev_est_[gu] =
                                static_cast<std::uint8_t>(std::min(rstep + nkd, kEpsMaxEvents));
                            lane_cls_scratch_[gu] = 2U;
                        }
                    } else {
                        const int mqa = mortal_try_quick_eval(st, true);
                        if (mqa >= 0) {
                            coh.lane_action[gu] = mqa;
                            lane_cls_scratch_[gu] = 3U;
                        } else {
                            lane_cls_scratch_[gu] = 2U;
                        }
                    }
                }
            };
            if (b >= 64) {
                pool_.parallel_for_dynamic(b, 16, classify_range);
            } else {
                classify_range(0, b);
            }
            for (int g = 0; g < b; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                const std::uint8_t cls = lane_cls_scratch_[gu];
                if (cls == 0U) {
                    continue;
                }
                ++coh.n_alive;
                if (cls == 5U) {
                    ++coh.n_paused;
                } else if (cls == 1U || cls == 4U) {
                    coh.hero_nn_lanes.push_back(g);
                    if (mixed_mode_) {
                        coh.hero_slot_policy.push_back((cls == 4U) ? 2U : 1U);
                    }
                } else if (cls == 2U) {
                    coh.opp_active_lanes.push_back(g);
                } else {
                    ++coh.n_quick_bypass;
                }
            }
        } else {
            for (int g = 0; g < coh.batch; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                coh.lane_action[gu] = -1;
                const mahcu::State& st = coh.states[gu];
                if (coh.lane_quad[gu] < 0 || coh.latched_done[gu] != 0U || st.terminated) {
                    coh.lane_alive[gu] = 0U;
                    continue;
                }
                if (coh.lane_paused[gu] != 0U) {
                    coh.lane_alive[gu] = 1U;
                    ++coh.n_alive;
                    ++coh.n_paused;
                    continue;
                }
                coh.lane_alive[gu] = 1U;
                ++coh.n_alive;

                const int qa = ext_pool_detail::try_single_legal_bypass(st);
                if (qa >= 0) {
                    coh.lane_action[gu] = qa;
                    ++coh.n_quick_bypass;
                    continue;
                }

                const int cur = static_cast<int>(st.current_player) & 3;
                bool is_hero_turn = false;
                std::uint8_t hero_pol = 1U;
                if (mixed_mode_) {
                    hero_pol = coh.lane_seat_policy[gu][static_cast<std::size_t>(cur)];
                    is_hero_turn = (hero_pol != 0U);
                } else {
                    const int hero_seat = coh.lane_seat[gu];
                    const bool sw = (coh.lane_dir[gu] != 0);
                    is_hero_turn = ((cur == hero_seat) != sw);
                }
                if (is_hero_turn) {
                    coh.hero_nn_lanes.push_back(g);
                    if (mixed_mode_) {
                        coh.hero_slot_policy.push_back(hero_pol);
                    }
                } else {
                    coh.opp_active_lanes.push_back(g);
                }
            }
        }

        coh.cohort_done = (coh.n_alive == 0);
        if (coh.cohort_done) {
            return;
        }

        const int n_hero = static_cast<int>(coh.hero_nn_lanes.size());
        const int n_opp_raw = static_cast<int>(coh.opp_active_lanes.size());
        coh.n_hero = n_hero;
        int b_h = 0;
        if (n_hero > 0) {
            b_h = ext_pool_detail::select_bucket(n_hero, b_hero_buckets);
            coh.ensure_hero_cap(b_h);
            coh.b_hero = b_h;
        }

        auto encode_hero_slot = [&](int slot) noexcept {
            const auto su = static_cast<std::size_t>(slot);
            const auto h_evu = static_cast<std::size_t>(coh.hero_max_events);
            const int g = coh.hero_nn_lanes[su];
            const std::uint8_t pol = mixed_mode_ ? coh.hero_slot_policy[su] : 1U;
            const int slot_wv =
                (mixed_mode_ && pol == 2U) ? hero_b_wire_version_ : coh.hero_wire_version;
            mahcu::u16* const ext_slot_ptr = (coh.hero_tok_ext.ptr != nullptr)
                ? (coh.hero_tok_ext.ptr +
                   su * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73))
                : nullptr;
            mahcu::u16* const cf_slot_ptr = (coh.hero_cand_feat.ptr != nullptr)
                ? (coh.hero_cand_feat.ptr +
                   su * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73))
                : nullptr;
            mahcu::u16* const pass_ext =
                hydra3::tpu_host::wire_has_tok_ext(slot_wv) ? ext_slot_ptr : nullptr;
            mahcu::u16* const pass_cf =
                hydra3::tpu_host::wire_has_cand_feat(slot_wv) ? cf_slot_ptr : nullptr;
            if (ext_slot_ptr != nullptr && pass_ext == nullptr) {
                std::memset(
                    ext_slot_ptr,
                    0,
                    static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73) *
                        sizeof(mahcu::u16)
                );
            }
            if (cf_slot_ptr != nullptr && pass_cf == nullptr) {
                std::memset(
                    cf_slot_ptr,
                    0,
                    static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73) *
                        sizeof(mahcu::u16)
                );
            }
            mahcu::u32* const ev_slot_ptr = coh.hero_events_u32.ptr + su * h_evu;
            ext_pool_detail::encode_v72_single_slot(
                tables_,
                coh.states[static_cast<std::size_t>(g)],
                rules_,
                meta_,
                coh.hero_tok_pad128.ptr + su * 39U * 128U,
                ev_slot_ptr,
                coh.hero_event_lens.ptr + su,
                coh.hero_desc_bk.ptr + su * 32U * 16U,
                coh.hero_cand_actions.data() + su * 32U,
                coh.hero_legal_counts.ptr + su,
                slot_wv,
                pass_ext,
                pass_cf
            );
            const std::size_t slot_evu =
                static_cast<std::size_t>(hydra3::tpu_host::max_events_for_wire(slot_wv));
            if (h_evu > slot_evu) {
                std::memset(ev_slot_ptr + slot_evu, 0, (h_evu - slot_evu) * sizeof(mahcu::u32));
            }
        };

        auto pad_hero_if_needed = [&]() noexcept {
            if (n_hero > 0) {
                ext_pool_detail::pad_v72_tail(
                    n_hero,
                    b_h,
                    coh.hero_tok_pad128.ptr,
                    coh.hero_events_u32.ptr,
                    coh.hero_event_lens.ptr,
                    coh.hero_desc_bk.ptr,
                    coh.hero_legal_counts.ptr,
                    coh.hero_wire_version,
                    coh.hero_tok_ext.ptr,
                    coh.hero_cand_feat.ptr,
                    coh.hero_max_events
                );
            }
        };

        if (n_opp_raw <= 0) {
            if (n_hero > 0) {
                pool_.parallel_for_dynamic(n_hero, 4, [&](int lo, int hi) {
                    for (int slot = lo; slot < hi; ++slot) {
                        encode_hero_slot(slot);
                    }
                });
                pad_hero_if_needed();
            }
            return;
        }

        const int opp_cap_hint = ext_pool_detail::select_bucket(n_opp_raw, b_opp_buckets);

        if (ok == ExtOppKind::kMortal) {
            const bool packed = packed_mortal_.load(std::memory_order_acquire);
            const bool agari_guard = enable_agari_guard_.load(std::memory_order_acquire);
            const int n_nn = n_opp_raw;
            for (int i = 0; i < n_nn; ++i) {
                coh.opp_nn_lanes[static_cast<std::size_t>(i)] =
                    coh.opp_active_lanes[static_cast<std::size_t>(i)];
            }
            coh.n_opp = n_nn;
            coh.n_opp_main = n_nn;
            int b_o = 0;
            if (n_nn > 0) {
                b_o = ext_pool_detail::select_bucket(n_nn, b_opp_buckets);
                coh.ensure_mortal_cap(b_o, packed);
                coh.b_opp = b_o;
            }

            ext_pool_detail::MortalEncodeTarget mt{};
            mt.lanes = coh.opp_nn_lanes.data();
            mt.n_nn = n_nn;
            mt.obs_bin = coh.mortal_obs_bin.ptr;
            mt.obs_cont = coh.mortal_obs_cont.ptr;
            mt.obs_unpacked = coh.mortal_obs.ptr;
            mt.mask46 = coh.mortal_mask46.ptr;

            ext_pool_detail::HeroEncodeTarget ht{};
            ht.lanes = coh.hero_nn_lanes.data();
            ht.slot_policy = mixed_mode_ ? coh.hero_slot_policy.data() : nullptr;
            ht.n_hero = n_hero;
            ht.wire_version = coh.hero_wire_version;
            ht.wire_version_b = hero_b_wire_version_;
            ht.max_events = coh.hero_max_events;
            ht.tok_pad128 = coh.hero_tok_pad128.ptr;
            ht.tok_ext = coh.hero_tok_ext.ptr;
            ht.cand_feat = coh.hero_cand_feat.ptr;
            ht.events_u32 = coh.hero_events_u32.ptr;
            ht.event_lens = coh.hero_event_lens.ptr;
            ht.desc_bk = coh.hero_desc_bk.ptr;
            ht.cand_actions = coh.hero_cand_actions.data();
            ht.legal_counts = coh.hero_legal_counts.ptr;

            encode_mortal_and_hero_slots_locked(coh, mt, ht, packed, agari_guard);

            pad_hero_if_needed();
            if (n_nn > 0) {
                if (packed) {
                    ext_pool_detail::pad_mortal_packed_tail(
                        n_nn,
                        b_o,
                        coh.mortal_obs_bin.ptr,
                        coh.mortal_obs_cont.ptr,
                        coh.mortal_mask46.ptr
                    );
                } else {
                    ext_pool_detail::pad_mortal_tail(
                        n_nn,
                        b_o,
                        coh.mortal_obs.ptr,
                        coh.mortal_mask46.ptr
                    );
                }
            }
        } else if (ok == ExtOppKind::kEpsilon) {
            const bool use_rel_attr = epsilon_rel_attr_.load(std::memory_order_acquire);
            auto select_strag_bucket = [&](int n_s) noexcept -> int {
                if (n_s <= 0) {
                    return 0;
                }
                int max_b = 0;
                for (int b : b_opp_buckets) {
                    if (b > max_b) {
                        max_b = b;
                    }
                }
                if (max_b >= 128 && n_s <= 64) {
                    return 64;
                }
                return ext_pool_detail::select_bucket(n_s, b_opp_buckets);
            };
            coh.ensure_eps_cap(
                std::max(opp_cap_hint, select_strag_bucket(n_opp_raw)),
                use_rel_attr
            );
            ensure_eps_scratch_locked();

            const bool force_max_b = epsilon_force_max_bucket_.load(std::memory_order_acquire);
            int c0 = 0;
            int c1 = 0;
            int c2 = 0;
            int main_b_id = 2;
            int split_ev_thr = -1;
            if (!force_max_b) {
                // `eps_lane_ev_est_[g]` was computed in parallel during lane classification above.
                for (int i = 0; i < n_opp_raw; ++i) {
                    const int g = coh.opp_active_lanes[static_cast<std::size_t>(i)];
                    const int upper =
                        static_cast<int>(eps_lane_ev_est_[static_cast<std::size_t>(g)]);
                    if (upper <= kEpsEvBuckets[0]) {
                        ++c0;
                    } else if (upper <= kEpsEvBuckets[1]) {
                        ++c1;
                    } else {
                        ++c2;
                    }
                }

                const int single_b_id = (c2 > 0) ? 2 : ((c1 > 0) ? 1 : 0);
                main_b_id = single_b_id;
                if (use_rel_attr) {
                    constexpr double kW[3] = {1.0, 1.55, 2.65};
                    constexpr double kLaunchOvh = 32.0;
                    double best_cost = static_cast<double>(
                                           ext_pool_detail::select_bucket(n_opp_raw, b_opp_buckets)
                                       ) *
                        kW[single_b_id];
                    if (c0 > 0 && (c1 + c2) > 0) {
                        const int sb = (c2 > 0) ? 2 : 1;
                        const double cost0 =
                            static_cast<double>(ext_pool_detail::select_bucket(c0, b_opp_buckets)) *
                                kW[0] +
                            static_cast<double>(select_strag_bucket(c1 + c2)) * kW[sb] + kLaunchOvh;
                        if (cost0 < best_cost) {
                            best_cost = cost0;
                            main_b_id = 0;
                            split_ev_thr = kEpsEvBuckets[0];
                        }
                    }
                    if ((c0 + c1) > 0 && c2 > 0) {
                        const double cost1 =
                            static_cast<double>(
                                ext_pool_detail::select_bucket(c0 + c1, b_opp_buckets)
                            ) * kW[1] +
                            static_cast<double>(select_strag_bucket(c2)) * kW[2] + kLaunchOvh;
                        if (cost1 < best_cost) {
                            best_cost = cost1;
                            main_b_id = 1;
                            split_ev_thr = kEpsEvBuckets[1];
                        }
                    }
                }
            }

            eps_main_nn_lanes_.clear();
            eps_strag_nn_lanes_.clear();
            int strag_b_id = -1;
            if (split_ev_thr > 0) {
                for (int i = 0; i < n_opp_raw; ++i) {
                    const int g = coh.opp_active_lanes[static_cast<std::size_t>(i)];
                    if (static_cast<int>(eps_lane_ev_est_[static_cast<std::size_t>(g)]) <=
                        split_ev_thr) {
                        eps_main_nn_lanes_.push_back(g);
                    } else {
                        eps_strag_nn_lanes_.push_back(g);
                    }
                }
                strag_b_id = (c2 > 0) ? 2 : 1;
            } else {
                eps_main_nn_lanes_.assign(coh.opp_active_lanes.begin(), coh.opp_active_lanes.end());
            }

            int n0 = static_cast<int>(eps_main_nn_lanes_.size());
            int n1 = static_cast<int>(eps_strag_nn_lanes_.size());
            EpsilonBatchBuffers* const eb_main_init =
                (n0 > 0) ? coh.eps_bufs[static_cast<std::size_t>(main_b_id)].get() : nullptr;
            EpsilonBatchBuffers* const eb_strag_init =
                (n1 > 0) ? coh.eps_bufs[static_cast<std::size_t>(strag_b_id)].get() : nullptr;

            // Barrier #1 (Fused LPT Encode): Epsilon Stragglers (heaviest) + Epsilon Main + Hero
            // v7.2 (lightest filler) in ONE parallel_for_indexed dispatch with persistent
            // cache-line-aligned per-worker `eps_scratch_[wid]`.
            const int total_enc = n1 + n0 + n_hero;
            if (total_enc > 0) {
                pool_.parallel_for_indexed(total_enc, 4, [&](int wid, int lo, int hi) noexcept {
                    detail::ThreadScratch& ws = eps_scratch_[static_cast<std::size_t>(wid)];
                    for (int idx = lo; idx < hi; ++idx) {
                        if (idx < n1) {
                            const int g = eps_strag_nn_lanes_[static_cast<std::size_t>(idx)];
                            encode_epsilon_slot_into_batch(
                                coh.states[static_cast<std::size_t>(g)],
                                tables_,
                                *eb_strag_init,
                                idx,
                                ws
                            );
                        } else if (idx < n1 + n0) {
                            const int slot = idx - n1;
                            const int g = eps_main_nn_lanes_[static_cast<std::size_t>(slot)];
                            encode_epsilon_slot_into_batch(
                                coh.states[static_cast<std::size_t>(g)],
                                tables_,
                                *eb_main_init,
                                slot,
                                ws
                            );
                        } else {
                            encode_hero_slot(idx - n1 - n0);
                        }
                    }
                });
            }

            if (n0 > 0) {
                coh.eps_dirty_end[static_cast<std::size_t>(main_b_id)] =
                    std::max(coh.eps_dirty_end[static_cast<std::size_t>(main_b_id)], n0);
                finalize_epsilon_batch_stats(*eb_main_init, n0);
            }
            if (n1 > 0) {
                coh.eps_dirty_end[static_cast<std::size_t>(strag_b_id)] =
                    std::max(coh.eps_dirty_end[static_cast<std::size_t>(strag_b_id)], n1);
                finalize_epsilon_batch_stats(*eb_strag_init, n1);
            }

            auto encode_eps_subset = [&](int b_id, const int* lanes, int dst_offset, int count) {
                if (count <= 0) {
                    return;
                }
                EpsilonBatchBuffers& eb = *coh.eps_bufs[static_cast<std::size_t>(b_id)];
                auto run_range = [&](int wid, int lo, int hi) noexcept {
                    detail::ThreadScratch& ws = eps_scratch_[static_cast<std::size_t>(wid)];
                    for (int i = lo; i < hi; ++i) {
                        encode_epsilon_slot_into_batch(
                            coh.states[static_cast<std::size_t>(lanes[i])],
                            tables_,
                            eb,
                            dst_offset + i,
                            ws
                        );
                    }
                };
                if (count >= 8) {
                    pool_.parallel_for_indexed(count, 4, run_range);
                } else {
                    run_range(0, 0, count);
                }
                coh.eps_dirty_end[static_cast<std::size_t>(b_id)] =
                    std::max(coh.eps_dirty_end[static_cast<std::size_t>(b_id)], dst_offset + count);
            };

            // Rare overflow handling (~1% of ticks when a lane exceeds bucket max_tr).
            if (n0 > 0 && eb_main_init->overflow_count > 0 && main_b_id < 2) {
                if (use_rel_attr) {
                    eps_ovf_lanes_.clear();
                    int write_n0 = n0;
                    for (int slot = 0; slot < write_n0;) {
                        if (eb_main_init->slot_overflow[static_cast<std::size_t>(slot)] != 0U) {
                            eps_ovf_lanes_.push_back(
                                eps_main_nn_lanes_[static_cast<std::size_t>(slot)]
                            );
                            --write_n0;
                            if (slot < write_n0) {
                                eb_main_init->copy_slot(slot, write_n0);
                                eps_main_nn_lanes_[static_cast<std::size_t>(slot)] =
                                    eps_main_nn_lanes_[static_cast<std::size_t>(write_n0)];
                                eb_main_init->slot_overflow[static_cast<std::size_t>(slot)] =
                                    eb_main_init->slot_overflow[static_cast<std::size_t>(write_n0)];
                            }
                        } else {
                            ++slot;
                        }
                    }
                    n0 = write_n0;
                    finalize_epsilon_batch_stats(*eb_main_init, n0);

                    const int n_ovf = static_cast<int>(eps_ovf_lanes_.size());
                    if (n_ovf > 0) {
                        int max_ovf_ev = 0;
                        for (int i = 0; i < n_ovf; ++i) {
                            const int g = eps_ovf_lanes_[static_cast<std::size_t>(i)];
                            max_ovf_ev = std::max(
                                max_ovf_ev,
                                static_cast<int>(eps_lane_ev_est_[static_cast<std::size_t>(g)])
                            );
                        }
                        const int old_n1 = n1;
                        eps_strag_nn_lanes_.insert(
                            eps_strag_nn_lanes_.end(),
                            eps_ovf_lanes_.begin(),
                            eps_ovf_lanes_.end()
                        );
                        n1 = static_cast<int>(eps_strag_nn_lanes_.size());
                        if (old_n1 == 0) {
                            strag_b_id = (max_ovf_ev <= kEpsEvBuckets[1]) ? 1 : 2;
                            if (n0 > 0 && strag_b_id <= main_b_id) {
                                strag_b_id = std::min(2, main_b_id + 1);
                            }
                            encode_eps_subset(strag_b_id, eps_strag_nn_lanes_.data(), 0, n1);
                            finalize_epsilon_batch_stats(
                                *coh.eps_bufs[static_cast<std::size_t>(strag_b_id)],
                                n1
                            );
                        } else if (
                            strag_b_id == 2 ||
                            (max_ovf_ev <= kEpsEvBuckets[1] &&
                             coh.eps_bufs[static_cast<std::size_t>(strag_b_id)]->overflow_count ==
                                 0)
                        ) {
                            encode_eps_subset(strag_b_id, eps_ovf_lanes_.data(), old_n1, n_ovf);
                            finalize_epsilon_batch_stats(
                                *coh.eps_bufs[static_cast<std::size_t>(strag_b_id)],
                                n1
                            );
                        } else {
                            strag_b_id = 2;
                            encode_eps_subset(2, eps_strag_nn_lanes_.data(), 0, n1);
                            finalize_epsilon_batch_stats(*coh.eps_bufs[2], n1);
                        }
                    }
                } else {
                    main_b_id = 2;
                    encode_eps_subset(2, eps_main_nn_lanes_.data(), 0, n0);
                    finalize_epsilon_batch_stats(*coh.eps_bufs[2], n0);
                }
            }
            if (n1 > 0 && strag_b_id >= 0 && strag_b_id < 2 &&
                coh.eps_bufs[static_cast<std::size_t>(strag_b_id)]->overflow_count > 0) {
                strag_b_id = 2;
                encode_eps_subset(2, eps_strag_nn_lanes_.data(), 0, n1);
                finalize_epsilon_batch_stats(*coh.eps_bufs[2], n1);
            }

            if (n0 > 0 && n1 > 0) {
                for (int i = 0; i < n0; ++i) {
                    coh.opp_nn_lanes[static_cast<std::size_t>(i)] =
                        eps_main_nn_lanes_[static_cast<std::size_t>(i)];
                }
                for (int i = 0; i < n1; ++i) {
                    coh.opp_nn_lanes[static_cast<std::size_t>(n0 + i)] =
                        eps_strag_nn_lanes_[static_cast<std::size_t>(i)];
                }
                coh.n_opp = n0 + n1;
                coh.n_opp_main = n0;
                coh.n_opp_strag = n1;
                coh.eps_active_bucket = main_b_id;
                coh.eps_strag_bucket = strag_b_id;
                coh.b_opp = ext_pool_detail::select_bucket(n0, b_opp_buckets);
                coh.b_opp_strag = select_strag_bucket(n1);
            } else if (n0 == 0 && n1 > 0) {
                for (int i = 0; i < n1; ++i) {
                    coh.opp_nn_lanes[static_cast<std::size_t>(i)] =
                        eps_strag_nn_lanes_[static_cast<std::size_t>(i)];
                }
                coh.n_opp = n1;
                coh.n_opp_main = n1;
                coh.n_opp_strag = 0;
                coh.eps_active_bucket = strag_b_id;
                coh.eps_strag_bucket = -1;
                coh.b_opp = ext_pool_detail::select_bucket(n1, b_opp_buckets);
                coh.b_opp_strag = 0;
            } else if (n0 > 0) {
                for (int i = 0; i < n0; ++i) {
                    coh.opp_nn_lanes[static_cast<std::size_t>(i)] =
                        eps_main_nn_lanes_[static_cast<std::size_t>(i)];
                }
                coh.n_opp = n0;
                coh.n_opp_main = n0;
                coh.n_opp_strag = 0;
                coh.eps_active_bucket = main_b_id;
                coh.eps_strag_bucket = -1;
                coh.b_opp = ext_pool_detail::select_bucket(n0, b_opp_buckets);
                coh.b_opp_strag = 0;
            }

            coh.eps_2d_main.valid = false;
            coh.eps_2d_strag.valid = false;
            coh.eps_flat_main.valid = false;
            coh.eps_flat_strag.valid = false;
            if (coh.n_opp > 0 && coh.b_opp > 0) {
                const bool allow_2d_pack = epsilon_2d_pack_.load(std::memory_order_acquire);
                const auto act_bu = static_cast<std::size_t>(coh.eps_active_bucket);
                EpsilonBatchBuffers& eb_act = *coh.eps_bufs[act_bu];
                const int n_act_valid = coh.n_opp_main;
                const int b_act = coh.b_opp;
                const int z_act_lo = n_act_valid;
                const int z_act_hi = std::min(b_act, coh.eps_dirty_end[act_bu]);

                const bool has_strag =
                    (coh.n_opp_strag > 0 && coh.b_opp_strag > 0 && coh.eps_strag_bucket >= 0);
                const auto str_bu = has_strag ? static_cast<std::size_t>(coh.eps_strag_bucket) : 0U;
                EpsilonBatchBuffers* const eb_str =
                    has_strag ? coh.eps_bufs[str_bu].get() : nullptr;
                const int n_str_valid = coh.n_opp_strag;
                const int b_str = coh.b_opp_strag;
                const int z_str_lo = n_str_valid;
                const int z_str_hi = has_strag ? std::min(b_str, coh.eps_dirty_end[str_bu]) : 0;

                auto can_pack_2d = [&](const EpsilonBatchBuffers& eb) noexcept -> bool {
                    return allow_2d_pack && eb.rel_attr_only && eb.max_ev >= 0 &&
                        eb.max_ev <= 128 && eb.max_tr > 0 && eb.max_tr <= 128 && eb.max_act > 0 &&
                        eb.max_act <= 63;
                };
                const bool act_2d = can_pack_2d(eb_act);
                const bool str_2d = has_strag && can_pack_2d(*eb_str);

                if (act_2d && (!has_strag || str_2d)) {
                    // Barrier #2 (Fused Pack + Dirty-Tail Zeroing + Hero Pad):
                    // `job_act`/`job_str` read only `[0, n_valid)` while parallel zeroing clears
                    // only previously-dirtied padded tail slots `[n_valid, z_hi)` (100% DRF).
                    Eps2DPackJob job_act{};
                    job_act.prepare(eb_act, b_act, n_act_valid, coh.eps_2d_main, true);
                    Eps2DPackJob job_str{};
                    if (has_strag) {
                        job_str.prepare(*eb_str, b_str, n_str_valid, coh.eps_2d_strag, true);
                    }
                    const int n_act_2d = job_act.total_items();
                    const int n_str_2d = has_strag ? job_str.total_items() : 0;
                    constexpr int kZeroChunk = 8;
                    const int n_z_act = (z_act_hi > z_act_lo)
                        ? ((z_act_hi - z_act_lo + kZeroChunk - 1) / kZeroChunk)
                        : 0;
                    const int n_z_str = (has_strag && z_str_hi > z_str_lo)
                        ? ((z_str_hi - z_str_lo + kZeroChunk - 1) / kZeroChunk)
                        : 0;
                    const int n_h_pad = (n_hero > 0 && b_h > n_hero) ? 1 : 0;
                    const int total_pack = n_act_2d + n_str_2d + n_z_act + n_z_str + n_h_pad;

                    auto run_pack = [&](int lo, int hi) noexcept {
                        for (int idx = lo; idx < hi; ++idx) {
                            if (idx < n_act_2d) {
                                job_act.run_item(idx);
                            } else if (idx < n_act_2d + n_str_2d) {
                                job_str.run_item(idx - n_act_2d);
                            } else if (idx < n_act_2d + n_str_2d + n_z_act) {
                                const int ci = idx - n_act_2d - n_str_2d;
                                const int slo = z_act_lo + ci * kZeroChunk;
                                eb_act.zero_slot_range(slo, std::min(slo + kZeroChunk, z_act_hi));
                            } else if (idx < n_act_2d + n_str_2d + n_z_act + n_z_str) {
                                const int ci = idx - n_act_2d - n_str_2d - n_z_act;
                                const int slo = z_str_lo + ci * kZeroChunk;
                                eb_str->zero_slot_range(slo, std::min(slo + kZeroChunk, z_str_hi));
                            } else {
                                pad_hero_if_needed();
                            }
                        }
                    };
                    if (total_pack <= 2) {
                        run_pack(0, total_pack);
                    } else {
                        pool_.parallel_for_dynamic(total_pack, 2, run_pack);
                    }
                    if (z_act_hi >= coh.eps_dirty_end[act_bu]) {
                        coh.eps_dirty_end[act_bu] = n_act_valid;
                    }
                    if (has_strag && z_str_hi >= coh.eps_dirty_end[str_bu]) {
                        coh.eps_dirty_end[str_bu] = n_str_valid;
                    }
                } else {
                    pad_hero_if_needed();
                    auto zero_exec = [&](int total, const auto& fn) {
                        pool_.parallel_for_dynamic(total, 8, fn);
                    };
                    if (z_act_hi > z_act_lo) {
                        eb_act.zero_slot_range_with_executor(z_act_lo, z_act_hi, zero_exec);
                    }
                    if (z_act_hi >= coh.eps_dirty_end[act_bu]) {
                        coh.eps_dirty_end[act_bu] = n_act_valid;
                    }
                    if (has_strag) {
                        if (z_str_hi > z_str_lo) {
                            eb_str->zero_slot_range_with_executor(z_str_lo, z_str_hi, zero_exec);
                        }
                        if (z_str_hi >= coh.eps_dirty_end[str_bu]) {
                            coh.eps_dirty_end[str_bu] = n_str_valid;
                        }
                    }
                    if (act_2d) {
                        pack_epsilon_2d_locked(eb_act, b_act, coh.eps_2d_main, n_act_valid, true);
                        coh.eps_flat_main.valid = false;
                    } else {
                        coh.eps_2d_main.valid = false;
                        pack_eps_flat_locked(eb_act, b_act, coh.eps_flat_main);
                    }
                    if (has_strag) {
                        if (str_2d) {
                            pack_epsilon_2d_locked(
                                *eb_str,
                                b_str,
                                coh.eps_2d_strag,
                                n_str_valid,
                                true
                            );
                            coh.eps_flat_strag.valid = false;
                        } else {
                            coh.eps_2d_strag.valid = false;
                            pack_eps_flat_locked(*eb_str, b_str, coh.eps_flat_strag);
                        }
                    }
                }
            } else {
                pad_hero_if_needed();
            }
        } else if (ok == ExtOppKind::kV71) {
            coh.ensure_v71_cap(opp_cap_hint);
            for (int i = 0; i < n_opp_raw; ++i) {
                coh.opp_nn_lanes[static_cast<std::size_t>(i)] =
                    coh.opp_active_lanes[static_cast<std::size_t>(i)];
            }
            coh.n_opp = n_opp_raw;
            coh.n_opp_main = n_opp_raw;
            const int b_o = ext_pool_detail::select_bucket(n_opp_raw, b_opp_buckets);
            coh.b_opp = b_o;
            const std::size_t cand_words_plane_stride =
                static_cast<std::size_t>(b_o) * static_cast<std::size_t>(kV71MaxLegalCands);
            const int total_items = n_hero + n_opp_raw;
            pool_.parallel_for_dynamic(total_items, 4, [&](int lo, int hi) {
                for (int idx = lo; idx < hi; ++idx) {
                    if (idx < n_hero) {
                        encode_hero_slot(idx);
                    } else {
                        const auto su = static_cast<std::size_t>(idx - n_hero);
                        const int g = coh.opp_nn_lanes[su];
                        mahcu::i8* cands_dst =
                            coh.v71_cands_i8.ptr + su * static_cast<std::size_t>(kV71CandFloats);
                        std::int32_t* n_leg_dst = coh.v71_n_legal.ptr + su;
                        encode_v71_single_bf16_i8(
                            coh.states[static_cast<std::size_t>(g)],
                            tables_,
                            coh.v71_tokens_u16.ptr + su * static_cast<std::size_t>(kV71TokenFloats),
                            cands_dst,
                            coh.v71_cand_actions.ptr +
                                su * static_cast<std::size_t>(kV71MaxLegalCands),
                            n_leg_dst,
                            rules_
                        );
                        ext_pool_detail::pack_v71_cand_words_u32_slot(
                            cands_dst,
                            static_cast<int>(*n_leg_dst),
                            su,
                            cand_words_plane_stride,
                            coh.v71_cand_words_u32.ptr
                        );
                    }
                }
            });
            pad_hero_if_needed();
            pad_v71_batch_tail_bf16_i8(
                n_opp_raw,
                b_o,
                coh.v71_tokens_u16.ptr,
                coh.v71_cands_i8.ptr,
                coh.v71_cand_actions.ptr,
                coh.v71_n_legal.ptr
            );
            ext_pool_detail::pad_v71_cand_words_u32_tail(
                n_opp_raw,
                b_o,
                coh.v71_cand_words_u32.ptr
            );
        } else {
            coh.ensure_opp_v72_cap(opp_cap_hint);
            for (int i = 0; i < n_opp_raw; ++i) {
                coh.opp_nn_lanes[static_cast<std::size_t>(i)] =
                    coh.opp_active_lanes[static_cast<std::size_t>(i)];
            }
            coh.n_opp = n_opp_raw;
            coh.n_opp_main = n_opp_raw;
            const int b_o = ext_pool_detail::select_bucket(n_opp_raw, b_opp_buckets);
            coh.b_opp = b_o;
            const int total_items = n_hero + n_opp_raw;
            pool_.parallel_for_dynamic(total_items, 4, [&](int lo, int hi) {
                for (int idx = lo; idx < hi; ++idx) {
                    if (idx < n_hero) {
                        encode_hero_slot(idx);
                    } else {
                        const auto su = static_cast<std::size_t>(idx - n_hero);
                        const auto o_evu = static_cast<std::size_t>(coh.opp_max_events);
                        const int g = coh.opp_nn_lanes[su];
                        ext_pool_detail::encode_v72_single_slot(
                            tables_,
                            coh.states[static_cast<std::size_t>(g)],
                            rules_,
                            meta_,
                            coh.opp_v72_tok_pad128.ptr + su * 39U * 128U,
                            coh.opp_v72_events_u32.ptr + su * o_evu,
                            coh.opp_v72_event_lens.ptr + su,
                            coh.opp_v72_desc_bk.ptr + su * 32U * 16U,
                            coh.opp_v72_cand_actions.data() + su * 32U,
                            coh.opp_v72_legal_counts.ptr + su,
                            coh.opp_wire_version,
                            (coh.opp_v72_tok_ext.ptr != nullptr)
                                ? (coh.opp_v72_tok_ext.ptr +
                                   su *
                                       static_cast<std::size_t>(
                                           hydra3::tpu_host::kTpuTokExtFloatsV73
                                       ))
                                : nullptr,
                            (coh.opp_v72_cand_feat.ptr != nullptr)
                                ? (coh.opp_v72_cand_feat.ptr +
                                   su *
                                       static_cast<std::size_t>(
                                           hydra3::tpu_host::kTpuCandFeatFloatsV73
                                       ))
                                : nullptr
                        );
                    }
                }
            });
            pad_hero_if_needed();
            ext_pool_detail::pad_v72_tail(
                n_opp_raw,
                b_o,
                coh.opp_v72_tok_pad128.ptr,
                coh.opp_v72_events_u32.ptr,
                coh.opp_v72_event_lens.ptr,
                coh.opp_v72_desc_bk.ptr,
                coh.opp_v72_legal_counts.ptr,
                coh.opp_wire_version,
                coh.opp_v72_tok_ext.ptr,
                coh.opp_v72_cand_feat.ptr
            );
        }
    }

    void ensure_eps_scratch_locked() {
        if (static_cast<int>(eps_scratch_.size()) >= num_threads_) {
            return;
        }
        eps_scratch_.resize(static_cast<std::size_t>(num_threads_));
    }

    void ensure_mortal_caches_locked() {
        if (static_cast<int>(mortal_caches_.size()) >= num_threads_) {
            return;
        }
        mortal_caches_.resize(static_cast<std::size_t>(num_threads_));
        pool_.parallel_for_indexed(num_threads_, 1, [&](int wid, int lo, int hi) {
            (void)lo;
            (void)hi;
            const auto wu = static_cast<std::size_t>(wid);
            if (!mortal_caches_[wu]) {
                mortal_caches_[wu] =
                    std::make_unique<MortalThreadCache>(MortalThreadCache::kDefaultCacheBits);
            }
        });
        for (int t = 0; t < num_threads_; ++t) {
            const auto tu = static_cast<std::size_t>(t);
            if (!mortal_caches_[tu]) {
                mortal_caches_[tu] =
                    std::make_unique<MortalThreadCache>(MortalThreadCache::kDefaultCacheBits);
            }
        }
    }

    mahcu::TableSet table_set_;
    mahcu::Tables tables_{};
    mahcu::RuleConfig rules_{};
    mahcu::EngineConfig ecfg_{};
    mahcu::V72EncodeMeta meta_{};

    int batch_ = 0;
    int num_cohorts_ = 2;
    int num_threads_ = 1;
    int hero_wire_version_ = mahcu::kWireVersionV72;
    int hero_b_wire_version_ = mahcu::kWireVersionV72;
    int opp_wire_version_ = mahcu::kWireVersionV72;
    std::atomic<ExtOppKind> opp_kind_{ExtOppKind::kMortal};
    std::atomic<bool> enable_agari_guard_{true};
    std::atomic<bool> packed_mortal_{false};
    std::atomic<bool> epsilon_rel_attr_{false};
    std::atomic<bool> epsilon_2d_pack_{true};
    std::atomic<bool> epsilon_force_max_bucket_{false};

    bool mixed_mode_ = false;
    bool force_swap_seed_ = false;
    std::array<std::array<std::uint8_t, 4>, 3> mixed_rel_patterns_{
        {{{0U, 1U, 1U, 1U}}, {{0U, 1U, 1U, 1U}}, {{0U, 1U, 1U, 1U}}}
    };
    std::vector<MixedGameRecord> mixed_game_records_;
    std::vector<ExtHanchanSnap> hanchan_snaps_;
    bool disable_refill_ = false;

    std::uint64_t eval_seed_ = 91000ULL;
    bool bidirectional_ = true;
    bool indep_dir_seeds_ = true;
    bool use_aivat_ = true;
    int dir_quads_ = 0;
    int n_dirs_ = 2;
    int total_quads_ = 0;
    int total_games_target_ = 0;
    int games_finished_ = 0;
    std::array<int, 4> next_idx_for_seat_{0, 0, 0, 0};
    int next_flat_game_ = 0;
    std::array<std::vector<QuadSeatAccum>, 2> qseats_;
    std::array<std::array<std::uint64_t, kExtCombatSlots>, 2> combat_{};

    mutable std::deque<std::mutex> cohort_mu_;
    mutable std::deque<std::mutex> p2_encode_mu_;
    mutable std::mutex exec_mu_;
    mutable std::mutex queue_mu_;
    ext_pool_detail::ExtWorkPool pool_;
    std::vector<ext_pool_detail::WorkerCombatAccum> worker_cb_;
    std::vector<ext_pool_detail::WorkerSh3CacheTag> worker_sh3_tag_;
    std::vector<std::unique_ptr<MortalThreadCache>> mortal_caches_;
    std::vector<detail::ThreadScratch> eps_scratch_;
    std::vector<std::uint8_t> lane_cls_scratch_;
    std::vector<std::uint8_t> mortal_bucket_tag_;
    std::vector<std::uint16_t> mortal_sp_key_;
    std::vector<int> mortal_sh3_slots_;
    std::vector<int> mortal_sh3_order_;
    std::vector<int> mortal_non_sh3_order_;
    std::vector<MortalSh3Job> mortal_sh3_jobs_;
    std::vector<MortalSh3Depth1Cand> mortal_sh3_d1_cands_;
    std::vector<ext_pool_detail::MortalSh3D1Owner> mortal_sh3_d1_owners_;
    std::vector<MortalSh3Task> mortal_sh3_tasks_;
    std::vector<std::uint8_t> eps_lane_ev_est_;
    std::vector<int> eps_main_nn_lanes_;
    std::vector<int> eps_strag_nn_lanes_;
    std::vector<int> eps_ovf_lanes_;
    std::vector<ext_pool_detail::EpsCopyChunk> eps_copy_tasks_;
    std::vector<int> p2_rem_hero_lanes_;
    std::vector<int> p2_rem_hero_dst_slots_;
    std::vector<int> p2_rem_opp_lanes_;
    std::vector<int> p2_rem_opp_dst_slots_;
    std::vector<ExtCohort> cohorts_;
};

// Lightweight deterministic single-state parity helper for Python parity suites
// (`test_ext_tpu_parity.py`): seeds N MahCu games, advances K deterministic legal steps, and
// encodes every state with Mortal (NLC + NCHW), Epsilon, Hydra 7.1.1, and Hero v7.2 encoders.
class ExtParityHelper {
public:
    explicit ExtParityHelper(const std::string& tables_dir) {
        std::string err;
        if (!mahcu::load_tables(tables_dir, table_set_, err)) {
            throw std::runtime_error(
                "ExtParityHelper: failed to load MahCu tables from " + tables_dir + ": " + err
            );
        }
        tables_ = table_set_.view;
        rules_ = mahcu::RuleConfig::tenhou_houou();
        ecfg_.rules = rules_;
        ecfg_.fused_riichi = true;
        ecfg_.crn_round_wall_key = true;
        ecfg_.per_seat_draw_queues = false;
        meta_ = mahcu::V72EncodeMeta{};
        mortal_cache_.init(12);
    }

    struct SampledStateInfo {
        bool terminated = false;
        int current_player = 0;
        int round = 0;
        int honba = 0;
        int kyotaku = 0;
        int dealer = 0;
        int live_wall = 0;
        std::array<std::int32_t, 4> scores4{};
        int mortal_quick_action = -1;
        int single_legal_action = -1;
        std::vector<int> legal_actions;
    };

    struct SampledBatch {
        int n = 0;
        std::vector<SampledStateInfo> infos;
        std::vector<std::string> state_bytes;
        std::vector<float> mortal_obs_nlc;  // [N, 34, 1012]
        std::vector<float> mortal_obs_nchw;  // [N, 1012, 34] (when include_nchw)
        std::vector<std::uint8_t> mortal_mask46;  // [N, 46]
        std::vector<EpsilonSingleRow> epsilon_rows;  // [N]
        std::vector<float> v71_tok_39x64;  // [N, 39, 64]
        std::vector<float> v71_cands_40x16;  // [N, 40, 16]
        std::vector<std::int32_t> v71_cand_actions;  // [N, 40]
        std::vector<std::int32_t> v71_n_legal;  // [N]
        std::vector<mahcu::u16> v72_tok_pad128;  // [N, 39, 128]
        std::vector<mahcu::u32> v72_events_u32;  // [N, 72]
        std::vector<mahcu::i32> v72_event_lens;  // [N]
        std::vector<mahcu::i8> v72_desc_bk;  // [N, 32, 16]
        std::vector<std::int32_t> v72_cand_actions;  // [N, 32]
        std::vector<mahcu::i32> v72_n_legal;  // [N]
    };

    SampledBatch sample_states(
        std::uint64_t seed,
        int n_games,
        int steps_per_game,
        bool include_nchw = true
    ) {
        if (n_games <= 0) {
            throw std::invalid_argument("ExtParityHelper::sample_states: n_games must be positive");
        }
        const int n_steps = std::max(0, steps_per_game);
        std::vector<mahcu::State> states(static_cast<std::size_t>(n_games));
        const mahcu::u64 base_mix = mahcu::mix_u64(seed ^ 0x51A9F3B7C2D14E89ULL);
        for (int g = 0; g < n_games; ++g) {
            mahcu::u64 rng = hydra3::tpu_host::splitmix64(base_mix ^ static_cast<mahcu::u64>(g));
            mahcu::u64 wall_seed = mahcu::lane_seed(base_mix, g + 1);
            mahcu::u32 deal = 0U;
            mahcu::State& st = states[static_cast<std::size_t>(g)];
            mahcu::reset_with_seed(tables_, st, wall_seed, deal, ecfg_);
            for (int t = 0; t < n_steps; ++t) {
                if (st.terminated) {
                    wall_seed =
                        hydra3::tpu_host::splitmix64(wall_seed ^ static_cast<mahcu::u64>(t));
                    deal = 0U;
                    mahcu::reset_with_seed(tables_, st, wall_seed, deal, ecfg_);
                }
                int legal[mahcu::kMaxActions];
                int n_leg = 0;
                for (int a = 0; a < mahcu::kMaxActions; ++a) {
                    if (st.legal_action_mask[a] != 0U && a != mahcu::kActionRiichi) {
                        legal[n_leg++] = a;
                    }
                }
                if (n_leg == 0) {
                    legal[n_leg++] = ext_pool_detail::first_legal_fallback(st);
                }
                rng = hydra3::tpu_host::splitmix64(rng);
                const int chosen = legal[static_cast<int>(rng % static_cast<mahcu::u64>(n_leg))];
                mahcu::step_with_seed(tables_, st, chosen, wall_seed, deal, ecfg_);
            }
            if (st.terminated) {
                wall_seed = hydra3::tpu_host::splitmix64(wall_seed ^ 0x9999ULL);
                deal = 0U;
                mahcu::reset_with_seed(tables_, st, wall_seed, deal, ecfg_);
            }
        }
        return encode_state_list(states, include_nchw);
    }

    SampledBatch encode_raw_state_bytes(
        const char* raw_ptr,
        std::size_t raw_len,
        bool include_nchw
    ) {
        if (raw_len != sizeof(mahcu::State)) {
            throw std::invalid_argument(
                "ExtParityHelper::encode_state_bytes: byte length mismatch (got " +
                std::to_string(raw_len) + ", expected " + std::to_string(sizeof(mahcu::State)) + ")"
            );
        }
        std::vector<mahcu::State> one(1U);
        std::memcpy(&one[0], raw_ptr, sizeof(mahcu::State));
        return encode_state_list(one, include_nchw);
    }

    MortalDecodeResult decode_mortal_pass1_from_bytes(
        const char* raw_ptr,
        std::size_t raw_len,
        const float* q46,
        const std::uint8_t* mask46,
        bool enable_agari_guard = true
    ) const {
        if (raw_len != sizeof(mahcu::State)) {
            throw std::invalid_argument(
                "ExtParityHelper::mortal_decode_pass1_from_bytes: byte length mismatch"
            );
        }
        mahcu::State st{};
        std::memcpy(&st, raw_ptr, sizeof(mahcu::State));
        return mortal_decode_pass1(st, q46, mask46, enable_agari_guard, &tables_);
    }

private:
    SampledBatch encode_state_list(const std::vector<mahcu::State>& states, bool include_nchw) {
        const int n = static_cast<int>(states.size());
        const auto nu = static_cast<std::size_t>(n);
        SampledBatch out{};
        out.n = n;
        out.infos.resize(nu);
        out.state_bytes.resize(nu);
        out.mortal_obs_nlc.assign(nu * static_cast<std::size_t>(kMortalObsFloats), 0.0F);
        if (include_nchw) {
            out.mortal_obs_nchw.assign(nu * static_cast<std::size_t>(kMortalObsFloats), 0.0F);
        }
        out.mortal_mask46.assign(nu * static_cast<std::size_t>(kMortalActSpace), 0U);
        out.epsilon_rows.resize(nu);
        out.v71_tok_39x64.assign(nu * static_cast<std::size_t>(kV71TokenFloats), 0.0F);
        out.v71_cands_40x16.assign(nu * static_cast<std::size_t>(kV71CandFloats), -1.0F);
        out.v71_cand_actions.assign(nu * static_cast<std::size_t>(kV71MaxLegalCands), -1);
        out.v71_n_legal.assign(nu, 0);
        out.v72_tok_pad128.assign(nu * 39U * 128U, 0U);
        out.v72_events_u32.assign(nu * 72U, 0U);
        out.v72_event_lens.assign(nu, 0);
        out.v72_desc_bk.assign(nu * 32U * 16U, 0);
        out.v72_cand_actions.assign(nu * 32U, -1);
        out.v72_n_legal.assign(nu, 0);

        for (int i = 0; i < n; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const mahcu::State& st = states[iu];

            SampledStateInfo& info = out.infos[iu];
            info.terminated = st.terminated;
            info.current_player = static_cast<int>(st.current_player) & 3;
            info.round = static_cast<int>(st.round.round);
            info.honba = static_cast<int>(st.round.honba);
            info.kyotaku = static_cast<int>(st.round.kyotaku);
            info.dealer = static_cast<int>(st.round.dealer) & 3;
            info.live_wall = hydra3::tpu_host::vr2_detail::compute_live_wall(st);
            for (int p = 0; p < 4; ++p) {
                info.scores4[static_cast<std::size_t>(p)] = st.round.score[p];
            }
            info.mortal_quick_action = mortal_try_quick_eval(st, true);
            info.single_legal_action = ext_pool_detail::try_single_legal_bypass(st);
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                if (st.legal_action_mask[a] != 0U) {
                    info.legal_actions.push_back(a);
                }
            }
            out.state_bytes[iu].assign(reinterpret_cast<const char*>(&st), sizeof(mahcu::State));

            encode_mortal_single(
                st,
                tables_,
                mortal_cache_,
                out.mortal_obs_nlc.data() + iu * static_cast<std::size_t>(kMortalObsFloats),
                out.mortal_mask46.data() + iu * static_cast<std::size_t>(kMortalActSpace),
                false,
                true
            );
            if (include_nchw) {
                std::uint8_t dummy_m46[kMortalActSpace];
                encode_mortal_single(
                    st,
                    tables_,
                    mortal_cache_,
                    out.mortal_obs_nchw.data() + iu * static_cast<std::size_t>(kMortalObsFloats),
                    dummy_m46,
                    false,
                    false
                );
            }

            // Encode Epsilon row (preserving true trivial flag/quick_action while still populating
            // full tensors when force_encode_trivial=true so parity tests can run epsilon_net!).
            int eps_qa = -1;
            const bool eps_triv = detail::check_trivial_fast(st, eps_qa);
            (void)encode_epsilon_single(st, tables_, out.epsilon_rows[iu], true);
            out.epsilon_rows[iu].is_trivial = eps_triv;
            out.epsilon_rows[iu].quick_action = eps_triv ? eps_qa : -1;

            encode_v71_single(
                st,
                tables_,
                out.v71_tok_39x64.data() + iu * static_cast<std::size_t>(kV71TokenFloats),
                out.v71_cands_40x16.data() + iu * static_cast<std::size_t>(kV71CandFloats),
                out.v71_cand_actions.data() + iu * static_cast<std::size_t>(kV71MaxLegalCands),
                out.v71_n_legal.data() + iu,
                rules_
            );

            ext_pool_detail::encode_v72_single_slot(
                tables_,
                st,
                rules_,
                meta_,
                out.v72_tok_pad128.data() + iu * 39U * 128U,
                out.v72_events_u32.data() + iu * 72U,
                out.v72_event_lens.data() + iu,
                out.v72_desc_bk.data() + iu * 32U * 16U,
                out.v72_cand_actions.data() + iu * 32U,
                out.v72_n_legal.data() + iu
            );
        }
        return out;
    }

    mahcu::TableSet table_set_;
    mahcu::Tables tables_{};
    mahcu::RuleConfig rules_{};
    mahcu::EngineConfig ecfg_{};
    mahcu::V72EncodeMeta meta_{};
    MortalThreadCache mortal_cache_;
};

}  // namespace hydra3::tpu_ext
