#pragma once
// Bit-exact pure-CPU C++20/23 host feature/transition encoder for Epsilon-Prism v760
// (`epsilon-prism-v2`, 1.77M params) operating directly on `mahcu::State` + `mahcu::Tables`.
// Zero CUDA dependencies; matches `hydra3_cpp/cuda/ext/epsilon_prism_{obs,trans,engine}.cu`
// field-for-field including suit canonicalization, deferred kan-dora interleaving, ScoreLadder,
// WaitProjection, WinFacts + Pao, Slice-B Kokushi Ankan Chankan `last_kan_kind`, PostCallDiscards
// kuikae expansion, 7-nibble relational bias packing, RulePrior, and fused Riichi (87..124).

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/yaku.hpp"

namespace hydra3::tpu_ext {

using GameState = mahcu::State;

inline constexpr int kEpsFixed = 39;  // 1 ROUND + 4 SEAT + 34 TILE
inline constexpr int kEpsMaxEvents = 112;
inline constexpr int kEpsMaxSeq = kEpsFixed + kEpsMaxEvents;  // 151
inline constexpr int kEpsMaxTrans = 96;
inline constexpr int kEpsMaxActions = 48;
inline constexpr int kEpsCandCodes = 109;
inline constexpr int kEpsGateKinds = 6;

inline constexpr int kEpsRoundCatW = 21;
inline constexpr int kEpsSeatCatW = 21;
inline constexpr int kEpsTileCatW = 18;
inline constexpr int kEpsEventCatW = 12;
inline constexpr int kEpsTransCatW = 18;
inline constexpr int kEpsSeatScalarW = 2;
inline constexpr int kEpsTransScalarW = 6;
inline constexpr int kEpsDiscardExactW = 8;
inline constexpr int kEpsActionColW = 6;
inline constexpr int kEpsActionExactW = 10;
inline constexpr int kEpsRelAttrW = 9;

// Three fixed compile-time TPU shape buckets (compile count <= 3, multiples of 16 on ev/tr/act).
struct EpsBucketSpec {
    int max_ev;
    int max_tr;
    int max_act;
};

inline constexpr std::array<int, 3> kEpsEvBuckets = {32, 64, kEpsMaxEvents};
inline constexpr std::array<EpsBucketSpec, 3> kEpsDefaultBuckets = {{
    {32, 48, kEpsMaxActions},
    {64, 64, kEpsMaxActions},
    {kEpsMaxEvents, kEpsMaxTrans, kEpsMaxActions},
}};

inline constexpr int select_epsilon_ev_bucket(int observed_ev) noexcept {
    if (observed_ev <= kEpsEvBuckets[0]) {
        return kEpsEvBuckets[0];
    }
    if (observed_ev <= kEpsEvBuckets[1]) {
        return kEpsEvBuckets[1];
    }
    return kEpsEvBuckets[2];
}

inline constexpr EpsBucketSpec select_epsilon_bucket(
    int observed_ev,
    int observed_tr,
    int observed_act
) noexcept {
    for (const auto& b : kEpsDefaultBuckets) {
        if (observed_ev <= b.max_ev && observed_tr <= b.max_tr && observed_act <= b.max_act) {
            return b;
        }
    }
    return kEpsDefaultBuckets[2];
}

// Fast O(n_active) upper-bound event bucket estimate directly from State metadata before encoding.
inline int estimate_epsilon_ev_bucket(
    const mahcu::State* states,
    const int* active_lanes,
    int n_active
) noexcept {
    if (states == nullptr || n_active <= 0) {
        return kEpsEvBuckets[0];
    }
    int max_upper = 0;
    for (int i = 0; i < n_active; ++i) {
        const int lane = (active_lanes != nullptr) ? active_lanes[i] : i;
        const mahcu::State& st = states[lane];
        if (st.terminated) {
            continue;
        }
        const int rstep = std::min(static_cast<int>(st.round.round_step), kEpsMaxEvents);
        const int nkd = mahcu::clamp_int(static_cast<int>(st.round.n_kan_doras), 0, 4);
        const int upper = std::min(rstep + nkd, kEpsMaxEvents);
        if (upper > max_upper) {
            max_upper = upper;
        }
    }
    return select_epsilon_ev_bucket(max_upper);
}

// Contiguous flat batch buffers ready for zero-copy nanobind -> NumPy -> jax.device_put.
struct EpsilonBatchBuffers {
    int max_batch = 0;
    int max_ev = 0;
    int max_tr = 0;
    int max_act = 0;
    int n_nn = 0;
    int actual_max_ev = 0;
    int actual_max_tr = 0;
    int actual_max_act = 0;
    int overflow_count = 0;
    bool rel_attr_only = false;

    std::vector<std::int32_t> round_cat;  // [B, 21]
    std::vector<float> round_scalar;  // [B, 1]
    std::vector<std::int32_t> seat_cat;  // [B, 4, 21]
    std::vector<float> seat_scalar;  // [B, 4, 2]
    std::vector<std::int32_t> tile_cat;  // [B, 34, 18]
    std::vector<std::int32_t> event_cat;  // [B, max_ev, 12]
    std::vector<float> event_scalar;  // [B, max_ev, 1]
    std::vector<std::int16_t> rel_codes;  // [B, 39 + max_ev, 39 + max_ev, 2] (when !rel_attr_only)
    std::vector<std::int16_t> rel_attr;  // [B, 39 + max_ev, 9] (when rel_attr_only)
    std::vector<std::int32_t> trans_cat;  // [B, max_tr, 18]
    std::vector<float> trans_scalar;  // [B, max_tr, 6]
    std::vector<std::int32_t> trans_code;  // [B, max_tr, 39]
    std::vector<float> discard_exact;  // [B, max_tr, 8]
    std::vector<std::int32_t> action_col;  // [B, max_act, 6]
    std::vector<float> action_exact;  // [B, max_act, 10]
    std::vector<float> prior;  // [B, max_act]

    std::vector<std::int32_t> n_events;  // [B]
    std::vector<std::int32_t> n_trans;  // [B]
    std::vector<std::int32_t> n_actions;  // [B]
    std::vector<std::int32_t> cand_mahcu_actions;  // [B, max_act]
    std::vector<std::int32_t> quick_action;  // [B] (>=0 if trivial bypass, -1 if NN required)
    std::vector<std::uint8_t> slot_overflow;  // [B] (1 if slot overflowed bucket max_ev/max_tr/act)

    [[nodiscard]] int seq_len() const noexcept {
        return kEpsFixed + max_ev;
    }

    void resize(
        int batch_cap,
        int ev_cap,
        int tr_cap,
        int act_cap,
        bool emit_rel_attr_only = false
    ) {
        if (batch_cap < 0 || ev_cap < 0 || tr_cap <= 0 || act_cap <= 0) {
            throw std::invalid_argument("EpsilonBatchBuffers::resize: invalid dimensions");
        }
        max_batch = batch_cap;
        max_ev = ev_cap;
        max_tr = tr_cap;
        max_act = act_cap;
        n_nn = 0;
        actual_max_ev = 0;
        actual_max_tr = 0;
        actual_max_act = 0;
        overflow_count = 0;
        rel_attr_only = emit_rel_attr_only;

        const std::size_t B = static_cast<std::size_t>(batch_cap);
        const std::size_t E = static_cast<std::size_t>(ev_cap);
        const std::size_t S = static_cast<std::size_t>(kEpsFixed + ev_cap);
        const std::size_t T = static_cast<std::size_t>(tr_cap);
        const std::size_t A = static_cast<std::size_t>(act_cap);

        round_cat.assign(B * kEpsRoundCatW, 0);
        round_scalar.assign(B, 0.0F);
        seat_cat.assign(B * 4U * kEpsSeatCatW, 0);
        seat_scalar.assign(B * 4U * kEpsSeatScalarW, 0.0F);
        tile_cat.assign(B * 34U * kEpsTileCatW, 0);
        event_cat.assign(B * E * kEpsEventCatW, 0);
        event_scalar.assign(B * E, 0.0F);
        if (rel_attr_only) {
            rel_codes.clear();
            rel_codes.shrink_to_fit();
            rel_attr.assign(B * S * kEpsRelAttrW, std::int16_t{0});
        } else {
            rel_attr.clear();
            rel_attr.shrink_to_fit();
            rel_codes.assign(B * S * S * 2U, std::int16_t{0});
        }
        trans_cat.assign(B * T * kEpsTransCatW, 0);
        trans_scalar.assign(B * T * kEpsTransScalarW, 0.0F);
        trans_code.assign(B * T * kEpsFixed, 0);
        discard_exact.assign(B * T * kEpsDiscardExactW, 0.0F);
        action_col.assign(B * A * kEpsActionColW, 0);
        action_exact.assign(B * A * kEpsActionExactW, 0.0F);
        prior.assign(B * A, 0.0F);

        n_events.assign(B, 0);
        n_trans.assign(B, 0);
        n_actions.assign(B, 0);
        cand_mahcu_actions.assign(B * A, -1);
        quick_action.assign(B, -1);
        slot_overflow.assign(B, 0U);
    }

    void ensure_capacity(
        int batch_cap,
        int ev_cap,
        int tr_cap,
        int act_cap,
        bool emit_rel_attr_only = false
    ) {
        if (max_batch < batch_cap || max_ev != ev_cap || max_tr != tr_cap || max_act != act_cap ||
            rel_attr_only != emit_rel_attr_only) {
            resize(std::max(max_batch, batch_cap), ev_cap, tr_cap, act_cap, emit_rel_attr_only);
        }
    }

    void copy_slot(int dst_slot, int src_slot) noexcept {
        if (dst_slot == src_slot || dst_slot < 0 || src_slot < 0 || dst_slot >= max_batch ||
            src_slot >= max_batch) {
            return;
        }
        const std::size_t d = static_cast<std::size_t>(dst_slot);
        const std::size_t s = static_cast<std::size_t>(src_slot);
        const std::size_t E = static_cast<std::size_t>(max_ev);
        const std::size_t S = static_cast<std::size_t>(kEpsFixed + max_ev);
        const std::size_t T = static_cast<std::size_t>(max_tr);
        const std::size_t A = static_cast<std::size_t>(max_act);

        std::memcpy(
            round_cat.data() + d * kEpsRoundCatW,
            round_cat.data() + s * kEpsRoundCatW,
            kEpsRoundCatW * sizeof(std::int32_t)
        );
        round_scalar[d] = round_scalar[s];
        std::memcpy(
            seat_cat.data() + d * 4U * kEpsSeatCatW,
            seat_cat.data() + s * 4U * kEpsSeatCatW,
            4U * kEpsSeatCatW * sizeof(std::int32_t)
        );
        std::memcpy(
            seat_scalar.data() + d * 4U * kEpsSeatScalarW,
            seat_scalar.data() + s * 4U * kEpsSeatScalarW,
            4U * kEpsSeatScalarW * sizeof(float)
        );
        std::memcpy(
            tile_cat.data() + d * 34U * kEpsTileCatW,
            tile_cat.data() + s * 34U * kEpsTileCatW,
            34U * kEpsTileCatW * sizeof(std::int32_t)
        );
        if (E > 0U) {
            std::memcpy(
                event_cat.data() + d * E * kEpsEventCatW,
                event_cat.data() + s * E * kEpsEventCatW,
                E * kEpsEventCatW * sizeof(std::int32_t)
            );
            std::memcpy(
                event_scalar.data() + d * E,
                event_scalar.data() + s * E,
                E * sizeof(float)
            );
        }
        if (rel_attr_only) {
            std::memcpy(
                rel_attr.data() + d * S * kEpsRelAttrW,
                rel_attr.data() + s * S * kEpsRelAttrW,
                S * kEpsRelAttrW * sizeof(std::int16_t)
            );
        } else {
            std::memcpy(
                rel_codes.data() + d * S * S * 2U,
                rel_codes.data() + s * S * S * 2U,
                S * S * 2U * sizeof(std::int16_t)
            );
        }
        std::memcpy(
            trans_cat.data() + d * T * kEpsTransCatW,
            trans_cat.data() + s * T * kEpsTransCatW,
            T * kEpsTransCatW * sizeof(std::int32_t)
        );
        std::memcpy(
            trans_scalar.data() + d * T * kEpsTransScalarW,
            trans_scalar.data() + s * T * kEpsTransScalarW,
            T * kEpsTransScalarW * sizeof(float)
        );
        std::memcpy(
            trans_code.data() + d * T * kEpsFixed,
            trans_code.data() + s * T * kEpsFixed,
            T * kEpsFixed * sizeof(std::int32_t)
        );
        std::memcpy(
            discard_exact.data() + d * T * kEpsDiscardExactW,
            discard_exact.data() + s * T * kEpsDiscardExactW,
            T * kEpsDiscardExactW * sizeof(float)
        );
        std::memcpy(
            action_col.data() + d * A * kEpsActionColW,
            action_col.data() + s * A * kEpsActionColW,
            A * kEpsActionColW * sizeof(std::int32_t)
        );
        std::memcpy(
            action_exact.data() + d * A * kEpsActionExactW,
            action_exact.data() + s * A * kEpsActionExactW,
            A * kEpsActionExactW * sizeof(float)
        );
        std::memcpy(prior.data() + d * A, prior.data() + s * A, A * sizeof(float));
        n_events[d] = n_events[s];
        n_trans[d] = n_trans[s];
        n_actions[d] = n_actions[s];
        std::memcpy(
            cand_mahcu_actions.data() + d * A,
            cand_mahcu_actions.data() + s * A,
            A * sizeof(std::int32_t)
        );
        slot_overflow[d] = slot_overflow[s];
    }

    void zero_slot_range(int start_slot, int end_slot) noexcept {
        const int lo = std::max(0, start_slot);
        const int hi = std::min(max_batch, end_slot);
        if (lo >= hi) {
            return;
        }
        const std::size_t n = static_cast<std::size_t>(hi - lo);
        const std::size_t base = static_cast<std::size_t>(lo);
        const std::size_t E = static_cast<std::size_t>(max_ev);
        const std::size_t S = static_cast<std::size_t>(kEpsFixed + max_ev);
        const std::size_t T = static_cast<std::size_t>(max_tr);
        const std::size_t A = static_cast<std::size_t>(max_act);

        std::memset(
            round_cat.data() + base * kEpsRoundCatW,
            0,
            n * kEpsRoundCatW * sizeof(std::int32_t)
        );
        std::memset(round_scalar.data() + base, 0, n * sizeof(float));
        std::memset(
            seat_cat.data() + base * 4U * kEpsSeatCatW,
            0,
            n * 4U * kEpsSeatCatW * sizeof(std::int32_t)
        );
        std::memset(
            seat_scalar.data() + base * 4U * kEpsSeatScalarW,
            0,
            n * 4U * kEpsSeatScalarW * sizeof(float)
        );
        std::memset(
            tile_cat.data() + base * 34U * kEpsTileCatW,
            0,
            n * 34U * kEpsTileCatW * sizeof(std::int32_t)
        );
        if (E > 0U) {
            std::memset(
                event_cat.data() + base * E * kEpsEventCatW,
                0,
                n * E * kEpsEventCatW * sizeof(std::int32_t)
            );
            std::memset(event_scalar.data() + base * E, 0, n * E * sizeof(float));
        }
        if (rel_attr_only) {
            std::memset(
                rel_attr.data() + base * S * kEpsRelAttrW,
                0,
                n * S * kEpsRelAttrW * sizeof(std::int16_t)
            );
        } else {
            std::memset(
                rel_codes.data() + base * S * S * 2U,
                0,
                n * S * S * 2U * sizeof(std::int16_t)
            );
        }
        std::memset(
            trans_cat.data() + base * T * kEpsTransCatW,
            0,
            n * T * kEpsTransCatW * sizeof(std::int32_t)
        );
        std::memset(
            trans_scalar.data() + base * T * kEpsTransScalarW,
            0,
            n * T * kEpsTransScalarW * sizeof(float)
        );
        std::memset(
            trans_code.data() + base * T * kEpsFixed,
            0,
            n * T * kEpsFixed * sizeof(std::int32_t)
        );
        std::memset(
            discard_exact.data() + base * T * kEpsDiscardExactW,
            0,
            n * T * kEpsDiscardExactW * sizeof(float)
        );
        std::memset(
            action_col.data() + base * A * kEpsActionColW,
            0,
            n * A * kEpsActionColW * sizeof(std::int32_t)
        );
        std::memset(
            action_exact.data() + base * A * kEpsActionExactW,
            0,
            n * A * kEpsActionExactW * sizeof(float)
        );
        std::memset(prior.data() + base * A, 0, n * A * sizeof(float));
        std::memset(n_events.data() + base, 0, n * sizeof(std::int32_t));
        std::memset(n_trans.data() + base, 0, n * sizeof(std::int32_t));
        std::memset(n_actions.data() + base, 0, n * sizeof(std::int32_t));
        std::fill_n(cand_mahcu_actions.data() + base * A, n * A, -1);
        std::memset(slot_overflow.data() + base, 0, n * sizeof(std::uint8_t));
    }

    template <typename ParallelForFn>
    void zero_slot_range_with_executor(int start_slot, int end_slot, ParallelForFn&& parallel_for) {
        const int lo = std::max(0, start_slot);
        const int hi = std::min(max_batch, end_slot);
        const int total = hi - lo;
        if (total <= 0) {
            return;
        }
        if (total < 16) {
            zero_slot_range(lo, hi);
            return;
        }
        parallel_for(total, [this, lo](int sub_lo, int sub_hi) noexcept {
            zero_slot_range(lo + sub_lo, lo + sub_hi);
        });
    }
};

// Standalone single-row representation matching `EpsilonTokenizedRowView` for 1:1 parity tests.
struct EpsilonSingleRow {
    std::array<std::int32_t, kEpsRoundCatW> round_cat{};
    float round_scalar = 0.0F;
    std::array<std::int32_t, 4 * kEpsSeatCatW> seat_cat{};
    std::array<float, 4 * kEpsSeatScalarW> seat_scalar{};
    std::array<std::int32_t, 34 * kEpsTileCatW> tile_cat{};
    std::vector<std::int32_t> event_cat;  // [n_events, 12]
    std::vector<float> event_scalar;  // [n_events]
    std::vector<std::int16_t> rel_codes;  // [(39 + n_events), (39 + n_events), 2]
    std::vector<std::int32_t> trans_cat;  // [n_trans, 18]
    std::vector<float> trans_scalar;  // [n_trans, 6]
    std::vector<std::int32_t> trans_code;  // [n_trans, 39]
    std::vector<float> discard_exact;  // [n_trans, 8]
    std::vector<std::int32_t> action_col;  // [n_actions, 6]
    std::vector<float> action_exact;  // [n_actions, 10]
    std::vector<float> prior;  // [n_actions]
    std::vector<std::int32_t> cand_mahcu_actions;  // [n_actions]
    int n_events = 0;
    int n_trans = 0;
    int n_actions = 0;
    bool is_trivial = false;
    int quick_action = -1;
    bool overflow = false;
};

namespace detail {

using mahcu::i16;
using mahcu::i32;
using mahcu::i8;
using mahcu::u16;
using mahcu::u32;
using mahcu::u64;
using mahcu::u8;

// Exact round-to-nearest-even float32 -> BF16 -> float32 (matches CUDA __bfloat162float(__float2bfloat16)).
inline float bf16_pre(float x) noexcept {
    u32 bits = std::bit_cast<u32>(x);
    if ((bits & 0x7F800000U) == 0x7F800000U) {
        return std::bit_cast<float>(bits & 0xFFFF0000U);
    }
    const u32 lsb = (bits >> 16U) & 1U;
    bits += 0x7FFFU + lsb;
    return std::bit_cast<float>(bits & 0xFFFF0000U);
}

// Prevent FMA contraction to match CUDA `__fsub_rn(__fmul_rn(9.0F, __fdiv_rn(a, 9.0F)), 1.0F)`.
inline float eps_unnorm_sh(int sh_min_val) noexcept {
    const volatile float ratio = static_cast<float>(sh_min_val + 1) / 9.0F;
    const volatile float prod = 9.0F * static_cast<float>(ratio);
    return static_cast<float>(prod) - 1.0F;
}

inline float eps_unnorm_uk(int live_uk_val) noexcept {
    const volatile float ratio = static_cast<float>(live_uk_val) / 136.0F;
    const volatile float prod = 136.0F * static_cast<float>(ratio);
    return static_cast<float>(prod);
}

inline int eps_ceil100(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

inline int eps_dora_next(int f34) noexcept {
    if (f34 < 27) {
        const int s = f34 / 9;
        const int r = f34 - s * 9;
        return s * 9 + ((r == 8) ? 0 : (r + 1));
    }
    if (f34 < 31) {
        return 27 + ((f34 == 30) ? 0 : (f34 - 26));
    }
    return 31 + ((f34 == 33) ? 0 : (f34 - 30));
}

inline bool eps_is_term_or_hon(int f34) noexcept {
    if (f34 >= 27) {
        return true;
    }
    const int r = f34 % 9;
    return (r == 0 || r == 8);
}

inline int suit_of_five(int f) noexcept {
    return (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
}

inline bool eps_above(int sw, int aw, int sl, int al) noexcept {
    return (sw > sl) || (sw == sl && aw < al);
}

inline int eps_rank0(int s0, int s1, int s2, int s3, int a0, int a1, int a2, int a3) noexcept {
    int r = 0;
    if (eps_above(s1, a1, s0, a0)) {
        ++r;
    }
    if (eps_above(s2, a2, s0, a0)) {
        ++r;
    }
    if (eps_above(s3, a3, s0, a0)) {
        ++r;
    }
    return r;
}

inline bool eps_hanchan_finished(
    int s0,
    int s1,
    int s2,
    int s3,
    int a0,
    int a1,
    int a2,
    int a3,
    int kyoku,
    int rel_dealer
) noexcept {
    if (s0 < 0 || s1 < 0 || s2 < 0 || s3 < 0) {
        return true;
    }
    if (kyoku >= 11) {
        return true;
    }
    if (kyoku < 7) {
        return false;
    }
    if (rel_dealer != 0) {
        return (s0 >= 30000 || s1 >= 30000 || s2 >= 30000 || s3 >= 30000);
    }
    return (s0 >= 30000) && (eps_rank0(s0, s1, s2, s3, a0, a1, a2, a3) == 0);
}

inline int eps_normal_base(int han, int fu) noexcept {
    if (han >= 13) {
        return 8000;
    }
    if (han >= 11) {
        return 6000;
    }
    if (han >= 8) {
        return 4000;
    }
    if (han >= 6) {
        return 3000;
    }
    if (han >= 5) {
        return 2000;
    }
    const int raw = fu << (han + 2);
    return (raw < 2000) ? raw : 2000;
}

inline int eps_score_ladder_grade(
    const i32 scores[4],
    const u8 abs_seat[4],
    int rel_dealer,
    int honba,
    int kyotaku,
    int winner,
    int loser,
    bool is_tsumo,
    bool loser_pays
) noexcept {
    if (eps_above(scores[winner], abs_seat[winner], scores[loser], abs_seat[loser])) {
        return 1;  // NOT_NEEDED
    }
    constexpr int kBases[12] = {240, 320, 480, 640, 960, 1280, 1920, 2000, 3000, 4000, 6000, 8000};
    const bool dwin = (winner == rel_dealer);
    for (int g = 0; g < 12; ++g) {
        const int base = kBases[g];
        const int ron = eps_ceil100(base * (dwin ? 6 : 4)) + 300 * honba;
        const int tg =
            (dwin ? (3 * eps_ceil100(2 * base)) : (eps_ceil100(2 * base) + 2 * eps_ceil100(base))) +
            300 * honba;
        const int tl = eps_ceil100(base * ((dwin || loser == rel_dealer) ? 2 : 1)) + 100 * honba;
        const int win_d = (is_tsumo ? tg : ron) + 1000 * kyotaku;
        const int los_d = (!loser_pays) ? 0 : (is_tsumo ? tl : ron);
        if (eps_above(
                scores[winner] + win_d,
                abs_seat[winner],
                scores[loser] - los_d,
                abs_seat[loser]
            )) {
            return g + 2;
        }
    }
    return 14;  // UNREACHABLE
}

inline int eps_tile_rel_23(int q, int k) noexcept {
    if (q == k) {
        return 0;
    }
    if (q < 27 && k < 27) {
        if (q / 9 == k / 9) {
            const int d = k - q;
            return (d < 0) ? (d + 9) : (d + 8);
        }
        return (q % 9 == k % 9) ? 17 : 18;
    }
    if (q < 27 || k < 27) {
        return 22;
    }
    if (q < 31 && k < 31) {
        return 19;
    }
    if (q >= 31 && k >= 31) {
        return 20;
    }
    return 21;
}

inline u16 eps_meld_to_mahcu(u8 kind, u8 base, u8 called, i8 src, u8 aka_src) noexcept {
    const int s = (src > 0 && src < 4) ? static_cast<int>(src) : 1;
    if (kind == 0U) {  // CHI
        const int ci = static_cast<int>(called) - static_cast<int>(base);
        const int act = mahcu::kActionChiL + ci * 2 + ((aka_src == 2U) ? 1 : 0);
        const int tgt =
            (aka_src == 1U) ? mahcu::to_red(static_cast<int>(called)) : static_cast<int>(called);
        return mahcu::meld_make(act, tgt, 3);
    }
    if (kind == 1U) {  // PON
        const int act = (aka_src == 2U) ? mahcu::kActionPonRed : mahcu::kActionPon;
        const int tgt =
            (aka_src == 1U) ? mahcu::to_red(static_cast<int>(base)) : static_cast<int>(base);
        return mahcu::meld_make(act, tgt, s);
    }
    if (kind == 2U) {  // DAIMINKAN
        const int tgt =
            (aka_src == 1U) ? mahcu::to_red(static_cast<int>(base)) : static_cast<int>(base);
        return mahcu::meld_make(mahcu::kActionOpenKan, tgt, s);
    }
    if (kind == 3U) {  // ANKAN
        return mahcu::meld_make(
            mahcu::kTileTypesWithRed + static_cast<int>(base),
            static_cast<int>(base),
            0
        );
    }
    // KAKAN
    return mahcu::meld_make(
        mahcu::kTileTypesWithRed + static_cast<int>(base),
        static_cast<int>(base),
        s
    );
}

inline u8 eps_role_of_kind(u8 kind) noexcept {
    switch (kind) {
        case 0U:
            return 0U;  // DISCARD
        case 6U:
            return 1U;  // RIICHI
        case 1U:
        case 2U:
        case 3U:
            return 2U;  // CALL
        case 4U:
        case 5U:
            return 3U;  // KAN
        case 7U:
            return 4U;  // TSUMO
        case 8U:
            return 5U;  // RON
        case 10U:
            return 6U;  // KYUSHU
        default:
            return 7U;  // PASS
    }
}

// Fast exact bit-packed 6-bit-per-slot DP shanten matching `mortal_shanten_all4_swar`.
struct ShDp32 {
    u32 w0;
    u32 w1;
};

inline ShDp32 unpack_dp32(u32 packed) noexcept {
    u32 w0 = 0U;
    u32 s0 = 0U;
    u32 s1 = (packed >> 8U) & 3U;
    u32 w1 = s1;
    for (int s = 1; s <= 4; ++s) {
        s0 += (packed >> static_cast<u32>((s - 1) * 2)) & 3U;
        s1 += (packed >> static_cast<u32>((4 + s) * 2)) & 3U;
        w0 |= s0 << static_cast<u32>(s * 6);
        w1 |= s1 << static_cast<u32>(s * 6);
    }
    return ShDp32{w0, w1};
}

inline ShDp32 merge_dp32(ShDp32 a, ShDp32 b) noexcept {
    u32 o0 = 0U;
    u32 o1 = 0U;
    for (int s = 0; s <= 4; ++s) {
        u32 best0 = 63U;
        u32 best1 = 63U;
        for (int k = 0; k <= s; ++k) {
            const u32 sa = static_cast<u32>((s - k) * 6);
            const u32 sb = static_cast<u32>(k * 6);
            const u32 a0 = (a.w0 >> sa) & 0x3FU;
            const u32 a1 = (a.w1 >> sa) & 0x3FU;
            const u32 b0 = (b.w0 >> sb) & 0x3FU;
            const u32 b1 = (b.w1 >> sb) & 0x3FU;
            const u32 c0 = a0 + b0;
            if (c0 < best0) {
                best0 = c0;
            }
            const u32 c1a = a1 + b0;
            const u32 c1b = a0 + b1;
            const u32 c1 = (c1a < c1b) ? c1a : c1b;
            if (c1 < best1) {
                best1 = c1;
            }
        }
        o0 |= best0 << static_cast<u32>(s * 6);
        o1 |= best1 << static_cast<u32>(s * 6);
    }
    return ShDp32{o0, o1};
}

inline int combine_at_t32(ShDp32 a, ShDp32 b, int t) noexcept {
    const int lim = mahcu::clamp_int(t, 0, 4);
    u32 best = 63U;
    for (int k = 0; k <= lim; ++k) {
        const u32 sa = static_cast<u32>((lim - k) * 6);
        const u32 sb = static_cast<u32>(k * 6);
        const u32 a0 = (a.w0 >> sa) & 0x3FU;
        const u32 a1 = (a.w1 >> sa) & 0x3FU;
        const u32 b0 = (b.w0 >> sb) & 0x3FU;
        const u32 b1 = (b.w1 >> sb) & 0x3FU;
        const u32 c1a = a1 + b0;
        const u32 c1b = a0 + b1;
        const u32 c1 = (c1a < c1b) ? c1a : c1b;
        if (c1 < best) {
            best = c1;
        }
    }
    return static_cast<int>(best);
}

inline int shanten_group_pow5(int f) noexcept {
    return (f < 27) ? mahcu::pow5(f % 9) : mahcu::pow5((f - 27) + 2);
}

struct Shanten4 {
    int min_sh;
    int std_sh;
    int chii_sh;
    int koku_sh;
};

struct ShantenBaseCpu {
    int code[4] = {};
    ShDp32 excl[4] = {};
    int base_pairs = 0;
    int base_kinds = 0;
    int base_opairs = 0;
    int base_okinds = 0;
    Shanten4 full{};
};

inline void init_shanten_base_cpu(
    const mahcu::Tables& tables,
    const u8 h34[34],
    int len_div3,
    ShantenBaseCpu& sb
) noexcept {
    sb.code[0] = 0;
    sb.code[1] = 0;
    sb.code[2] = 0;
    for (int r = 0; r < 9; ++r) {
        const int p5 = mahcu::pow5(r);
        sb.code[0] += static_cast<int>(h34[r]) * p5;
        sb.code[1] += static_cast<int>(h34[9 + r]) * p5;
        sb.code[2] += static_cast<int>(h34[18 + r]) * p5;
    }
    sb.code[3] = static_cast<int>(mahcu::kSuitCodeCount);
    for (int h = 0; h < 7; ++h) {
        sb.code[3] += static_cast<int>(h34[27 + h]) * mahcu::pow5(h + 2);
    }

    const ShDp32 d0 = unpack_dp32(mahcu::shanten_word(tables, sb.code[0]));
    const ShDp32 d1 = unpack_dp32(mahcu::shanten_word(tables, sb.code[1]));
    const ShDp32 d2 = unpack_dp32(mahcu::shanten_word(tables, sb.code[2]));
    const ShDp32 d3 = unpack_dp32(mahcu::shanten_word(tables, sb.code[3]));

    const ShDp32 m01 = merge_dp32(d0, d1);
    const ShDp32 m23 = merge_dp32(d2, d3);
    sb.excl[0] = merge_dp32(d1, m23);
    sb.excl[1] = merge_dp32(d0, m23);
    sb.excl[2] = merge_dp32(m01, d3);
    sb.excl[3] = merge_dp32(m01, d2);

    const int std_sh = combine_at_t32(m01, m23, len_div3) - 1;
    int best = std_sh;
    int dp = 99;
    int dor = 99;

    sb.base_pairs = 0;
    sb.base_kinds = 0;
    sb.base_opairs = 0;
    sb.base_okinds = 0;
    if (len_div3 == 4) {
        for (int f = 0; f < 34; ++f) {
            const int c = static_cast<int>(h34[f]);
            if (c > 0) {
                ++sb.base_kinds;
                if (c >= 2) {
                    ++sb.base_pairs;
                }
                if (eps_is_term_or_hon(f)) {
                    ++sb.base_okinds;
                    if (c >= 2) {
                        ++sb.base_opairs;
                    }
                }
            }
        }
        const int mk = (sb.base_kinds < 7) ? (7 - sb.base_kinds) : 0;
        dp = 6 - sb.base_pairs + mk;
        dor = 13 - sb.base_okinds - ((sb.base_opairs > 0) ? 1 : 0);
        if (dp < best) {
            best = dp;
        }
        if (dor < best) {
            best = dor;
        }
    }
    sb.full = Shanten4{best, std_sh, dp, dor};
}

inline int shanten_inc_1tile_cpu(
    const mahcu::Tables& tables,
    const ShantenBaseCpu& sb,
    int f,
    int old_c,
    int delta,
    int len_div3
) noexcept {
    const int s = (f < 27) ? (f / 9) : 3;
    const int new_code = sb.code[s] + delta * shanten_group_pow5(f);
    const ShDp32 ndp = unpack_dp32(mahcu::shanten_word(tables, new_code));
    int best = combine_at_t32(ndp, sb.excl[s], len_div3) - 1;
    if (len_div3 == 4) {
        const int new_c = old_c + delta;
        const int d_p = ((new_c >= 2) ? 1 : 0) - ((old_c >= 2) ? 1 : 0);
        const int d_k = ((new_c > 0) ? 1 : 0) - ((old_c > 0) ? 1 : 0);
        const int pairs = sb.base_pairs + d_p;
        const int kinds = sb.base_kinds + d_k;
        const int mk = (kinds < 7) ? (7 - kinds) : 0;
        const int dp = 6 - pairs + mk;
        if (dp < best) {
            best = dp;
        }
        const bool is_o = eps_is_term_or_hon(f);
        const int opairs = sb.base_opairs + (is_o ? d_p : 0);
        const int okinds = sb.base_okinds + (is_o ? d_k : 0);
        const int dor = 13 - okinds - ((opairs > 0) ? 1 : 0);
        if (dor < best) {
            best = dor;
        }
    }
    return best;
}

inline void hand34_to_h37_with_red(const u8 h34[34], u8 red_mask, i8 out37[37]) noexcept {
    for (int f = 0; f < 34; ++f) {
        out37[f] = static_cast<i8>(h34[f]);
    }
    const int r0 = ((red_mask & 1U) != 0U) ? 1 : 0;
    const int r1 = (((red_mask >> 1U) & 1U) != 0U) ? 1 : 0;
    const int r2 = (((red_mask >> 2U) & 1U) != 0U) ? 1 : 0;
    out37[34] = static_cast<i8>(r0);
    out37[35] = static_cast<i8>(r1);
    out37[36] = static_cast<i8>(r2);
    out37[4] = static_cast<i8>(out37[4] - r0);
    out37[13] = static_cast<i8>(out37[13] - r1);
    out37[22] = static_cast<i8>(out37[22] - r2);
}

struct RawEv {
    u8 kind = 0U;  // 0=DISC, 1=CHI, 2=PON, 3=DMK, 4=ANKAN, 5=KAKAN
    u8 author = 0U;
    u8 tile = 0U;
    u8 flags = 0U;  // bit0=aka, bit1=tsumo, bit2=riichi_decl
    i8 called_by = -1;
    i8 called_tile = -1;
    i8 source = -1;
    u8 aka_src = 0U;
    u8 disc_idx = 0U;
    i16 link_raw = -1;
};

struct PubEv {
    u8 kind = 0U;  // 0..6 (6=DORA_INDICATOR)
    u8 author = 0U;
    u8 tile = 0U;
    u8 flags = 0U;
    i8 called_by = -1;
    i8 called_tile = -1;
    i8 source = -1;
    u8 aka_src = 0U;
    u8 disc_idx = 0U;
    i16 link_pos = -1;
};

struct EpsParsedState {
    u8 hand[34] = {};
    u8 hand_aka_mask = 0U;
    u8 meld_cnt = 0U;
    u8 meld_kind[4] = {};  // 0=CHI, 1=PON, 2=DAIMINKAN, 3=ANKAN, 4=KAKAN
    u8 meld_base[4] = {};
    u8 meld_called[4] = {};
    i8 meld_src[4] = {};
    u8 meld_aka_src[4] = {};
    u8 visible[34] = {};
    u8 unseen[34] = {};
    u8 unseen_aka_mask = 0U;
    u8 dora_mult[34] = {};
    u8 n_ind = 0U;
    u8 self_seat = 0U;
    u8 rel_dealer = 0U;
    u8 kyoku = 0U;
    u8 round_wind = 0U;
    u8 honba = 0U;
    u8 kyotaku = 0U;
    u8 remaining_wall = 0U;
    u8 decision_kind = 0U;  // 0=TURN, 1=RESPONSE, 2=CHANKAN, 3=POST_CALL_DAHAI
    u8 last_ev_kind = 0U;  // 0=absent, 1=DRAW, 2=DISCARD, 3=KAN_ATTEMPT
    i8 last_ev_seat = -1;
    i8 last_ev_tile = -1;
    u8 last_ev_aka = 0U;
    u8 last_ev_rinshan = 0U;
    u8 last_kan_kind = 0U;  // 0=absent, 1=ANKAN, 2=KAKAN, 3=DAIMINKAN
    u8 call_made = 0U;
    u8 self_riichi = 0U;  // 0=NONE, 1=RIICHI, 2=DOUBLE_RIICHI
    u8 self_ippatsu = 0U;
    u8 temp_furiten = 0U;
    u8 self_discards = 0U;
    u8 canon_suit[3] = {};
    u8 phys_tile[34] = {};
    u8 canon_tile[34] = {};
    u64 own_river_mask = 0ULL;
    i32 scores[4] = {};
    u8 abs_seat[4] = {};
    u32 em0 = 0U;
    u32 em1 = 0U;
    u32 em2 = 0U;
    i8 last_draw_t37 = -1;
};

struct LegalAct {
    u8 kind = 0U;
    i8 tile = -1;
    u8 sel = 0U;
    i8 base_tile = -1;
    u8 role = 0U;
    u8 rep = 0U;
    i8 base_act = -1;
    u8 t_cnt = 0U;
    u8 t_first = 0U;
    i16 mahcu_id = -1;
};

struct TransDesc {
    u8 act_idx = 0U;
    i8 call_disc_tile = -1;
    u8 call_disc_sel = 0U;
};

inline bool mask_bit(u32 m0, u32 m1, u32 m2, int bit) noexcept {
    if (bit < 32) {
        return ((m0 >> static_cast<u32>(bit)) & 1U) != 0U;
    }
    if (bit < 64) {
        return ((m1 >> static_cast<u32>(bit - 32)) & 1U) != 0U;
    }
    return ((m2 >> static_cast<u32>(bit - 64)) & 1U) != 0U;
}

inline void extract_env_mask(const mahcu::State& st, u32& m0, u32& m1, u32& m2) noexcept {
    m0 = 0U;
    m1 = 0U;
    m2 = 0U;
    for (int a = 0; a < 32; ++a) {
        if (st.legal_action_mask[a] != 0U) {
            m0 |= 1U << static_cast<u32>(a);
        }
    }
    for (int a = 0; a < 32; ++a) {
        if (st.legal_action_mask[32 + a] != 0U) {
            m1 |= 1U << static_cast<u32>(a);
        }
    }
    for (int a = 0; a < mahcu::kMaxActions - 64; ++a) {
        if (st.legal_action_mask[64 + a] != 0U) {
            m2 |= 1U << static_cast<u32>(a);
        }
    }
}

// Returns true if state is trivially bypassed without NN (terminated, dummy, or <=1 non-riichi act).
inline bool check_trivial_fast(const mahcu::State& st, int& out_action) noexcept {
    if (st.terminated) {
        out_action = mahcu::kActionDummy;
        return true;
    }
    u32 m0 = 0U;
    u32 m1 = 0U;
    u32 m2 = 0U;
    extract_env_mask(st, m0, m1, m2);
    const int tot_bits = std::popcount(m0) + std::popcount(m1) + std::popcount(m2);
    if (mask_bit(m0, m1, m2, mahcu::kActionDummy) ||
        (tot_bits <= 1 && !mask_bit(m0, m1, m2, mahcu::kActionRiichi))) {
        int single_a = mahcu::kActionDummy;
        if (!mask_bit(m0, m1, m2, mahcu::kActionDummy)) {
            if (m0 != 0U) {
                single_a = std::countr_zero(m0);
            } else if (m1 != 0U) {
                single_a = 32 + std::countr_zero(m1);
            } else if (m2 != 0U) {
                single_a = 64 + std::countr_zero(m2);
            }
        }
        out_action = single_a;
        return true;
    }
    out_action = -1;
    return false;
}

inline void eps_eval_win_facts(
    const EpsParsedState& ps,
    const mahcu::Tables& tables,
    const i8 dora_i8[34],
    bool is_tsumo,
    float win_exact[10],
    i32 win_cat[4]
) noexcept {
    for (int i = 0; i < 10; ++i) {
        win_exact[i] = 0.0F;
    }
    for (int i = 0; i < 4; ++i) {
        win_cat[i] = 0;
    }
    const int tile = static_cast<int>(ps.last_ev_tile);
    if (tile < 0 || tile >= 34) {
        return;
    }

    u8 h34[34];
    std::memcpy(h34, ps.hand, 34U);
    u8 hred = ps.hand_aka_mask;
    const int win_t37 =
        (ps.last_ev_aka != 0U && mahcu::is_five_type(tile)) ? mahcu::to_red(tile) : tile;
    if (is_tsumo) {
        if (h34[tile] > 0U) {
            --h34[tile];
        }
        if (ps.last_ev_aka != 0U) {
            const int s5 = suit_of_five(tile);
            if (s5 >= 0) {
                hred &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
            }
        }
    }
    i8 h37_buf[37];
    hand34_to_h37_with_red(h34, hred, h37_buf);

    u16 melds_buf[4];
    bool closed = true;
    const int n_m = static_cast<int>(ps.meld_cnt);
    for (int i = 0; i < 4; ++i) {
        if (i < n_m) {
            melds_buf[i] = eps_meld_to_mahcu(
                ps.meld_kind[i],
                ps.meld_base[i],
                ps.meld_called[i],
                ps.meld_src[i],
                ps.meld_aka_src[i]
            );
            if (ps.meld_kind[i] != 3U) {
                closed = false;
            }
        } else {
            melds_buf[i] = mahcu::kEmptyMeld;
        }
    }

    const int seat_wind = (4 - static_cast<int>(ps.rel_dealer)) & 3;
    const int prev_wind = static_cast<int>(ps.round_wind);
    const int src_code = (ps.last_ev_kind == 3U && ps.last_kan_kind == 2U)
        ? 2
        : ((ps.last_ev_rinshan != 0U) ? 1 : ((ps.remaining_wall == 0U) ? 3 : 0));
    const bool first_draw = (ps.self_discards == 0U && ps.call_made == 0U);

    const mahcu::YakuValue yv = mahcu::yaku_evaluate(
        tables,
        h37_buf,
        melds_buf,
        n_m,
        win_t37,
        ps.self_riichi != 0U,
        !is_tsumo,
        prev_wind,
        seat_wind,
        dora_i8,
        true,
        nullptr,
        false
    );

    int yakuman = (yv.has_yaku && yv.fu == 0) ? yv.fan : 0;
    if (is_tsumo && first_draw && src_code != 1) {
        ++yakuman;
    }

    int han = 0;
    int fu = 0;
    int base = 0;
    if (yakuman > 0) {
        base = 8000 * yakuman;
    } else {
        int extra_ctx = 0;
        if (closed) {
            if (ps.self_riichi == 2U) {
                extra_ctx += 1;
            }
            if (ps.self_riichi != 0U && ps.self_ippatsu != 0U) {
                extra_ctx += 1;
            }
        }
        if (is_tsumo && src_code == 1) {
            extra_ctx += 1;
        }
        if (!is_tsumo && src_code == 2) {
            extra_ctx += 1;
        }
        if (src_code == 3) {
            extra_ctx += 1;
        }
        if (yv.has_yaku || extra_ctx > 0) {
            han = yv.fan + extra_ctx;
            fu = yv.fu;
            base = eps_normal_base(han, fu);
        }
    }

    int pao = -1;
    if (yakuman > 0) {
        u32 full_d0 = ps.hand[31] + ((!is_tsumo && tile == 31) ? 1U : 0U);
        u32 full_d1 = ps.hand[32] + ((!is_tsumo && tile == 32) ? 1U : 0U);
        u32 full_d2 = ps.hand[33] + ((!is_tsumo && tile == 33) ? 1U : 0U);
        u32 full_w0 = ps.hand[27] + ((!is_tsumo && tile == 27) ? 1U : 0U);
        u32 full_w1 = ps.hand[28] + ((!is_tsumo && tile == 28) ? 1U : 0U);
        u32 full_w2 = ps.hand[29] + ((!is_tsumo && tile == 29) ? 1U : 0U);
        u32 full_w3 = ps.hand[30] + ((!is_tsumo && tile == 30) ? 1U : 0U);
        int d_cnt = 0;
        int d_src = -1;
        int w_cnt = 0;
        int w_src = -1;
        for (int i = 0; i < n_m; ++i) {
            const int b = static_cast<int>(ps.meld_base[i]);
            const u32 add = (ps.meld_kind[i] == 1U) ? 3U : 4U;
            if (b == 31) {
                full_d0 += add;
            } else if (b == 32) {
                full_d1 += add;
            } else if (b == 33) {
                full_d2 += add;
            } else if (b == 27) {
                full_w0 += add;
            } else if (b == 28) {
                full_w1 += add;
            } else if (b == 29) {
                full_w2 += add;
            } else if (b == 30) {
                full_w3 += add;
            }
            if (b >= 31) {
                ++d_cnt;
                if (d_cnt == 3 && ps.meld_kind[i] != 3U) {
                    d_src = static_cast<int>(ps.meld_src[i]);
                }
            } else if (b >= 27) {
                ++w_cnt;
                if (w_cnt == 4 && ps.meld_kind[i] != 3U) {
                    w_src = static_cast<int>(ps.meld_src[i]);
                }
            }
        }
        if (full_d0 >= 3U && full_d1 >= 3U && full_d2 >= 3U && d_src >= 0) {
            pao = d_src;
        } else if (full_w0 >= 3U && full_w1 >= 3U && full_w2 >= 3U && full_w3 >= 3U && w_src >= 0) {
            pao = w_src;
        }
    }

    const bool dwin = (ps.rel_dealer == 0U);
    const int from_seat = is_tsumo ? 0 : static_cast<int>(ps.last_ev_seat);
    const int ron_base = eps_ceil100(base * (dwin ? 6 : 4));
    int pay0 = 0;
    int pay1 = 0;
    int pay2 = 0;
    int pay3 = 0;
    if (is_tsumo) {
        const int p1 = eps_ceil100(base * ((dwin || ps.rel_dealer == 1U) ? 2 : 1)) +
            100 * static_cast<int>(ps.honba);
        const int p2 = eps_ceil100(base * ((dwin || ps.rel_dealer == 2U) ? 2 : 1)) +
            100 * static_cast<int>(ps.honba);
        const int p3 = eps_ceil100(base * ((dwin || ps.rel_dealer == 3U) ? 2 : 1)) +
            100 * static_cast<int>(ps.honba);
        const int gain = p1 + p2 + p3;
        if (pao >= 0) {
            pay0 = gain;
            if (pao == 1) {
                pay1 = -gain;
            } else if (pao == 2) {
                pay2 = -gain;
            } else if (pao == 3) {
                pay3 = -gain;
            }
        } else {
            pay0 = gain;
            pay1 = -p1;
            pay2 = -p2;
            pay3 = -p3;
        }
    } else {
        const int gain = ron_base + 300 * static_cast<int>(ps.honba);
        pay0 = gain;
        if (pao >= 0 && pao != from_seat) {
            const int pao_pay = ron_base / 2 + 300 * static_cast<int>(ps.honba);
            const int f_pay = ron_base / 2;
            if (pao == 1) {
                pay1 -= pao_pay;
            } else if (pao == 2) {
                pay2 -= pao_pay;
            } else if (pao == 3) {
                pay3 -= pao_pay;
            }
            if (from_seat == 1) {
                pay1 -= f_pay;
            } else if (from_seat == 2) {
                pay2 -= f_pay;
            } else if (from_seat == 3) {
                pay3 -= f_pay;
            }
        } else {
            const int payer = (pao >= 0) ? pao : from_seat;
            if (payer == 1) {
                pay1 = -gain;
            } else if (payer == 2) {
                pay2 = -gain;
            } else if (payer == 3) {
                pay3 = -gain;
            }
        }
    }

    const int a0 = ps.scores[0] + pay0;
    const int a1 = ps.scores[1] + pay1;
    const int a2 = ps.scores[2] + pay2;
    const int a3 = ps.scores[3] + pay3;
    const bool ends = eps_hanchan_finished(
        a0,
        a1,
        a2,
        a3,
        ps.abs_seat[0],
        ps.abs_seat[1],
        ps.abs_seat[2],
        ps.abs_seat[3],
        ps.kyoku,
        ps.rel_dealer
    );
    const int f0 = a0 + 1000 * static_cast<int>(ps.kyotaku);
    const int rk =
        eps_rank0(f0, a1, a2, a3, ps.abs_seat[0], ps.abs_seat[1], ps.abs_seat[2], ps.abs_seat[3]);
    const float util =
        (rk == 0) ? (2.0F / 3.0F) : ((rk == 1) ? (1.0F / 3.0F) : ((rk == 2) ? 0.0F : -1.0F));
    win_exact[0] = ends ? 1.0F : 0.0F;
    win_exact[1] = ends ? util : 0.0F;
    win_exact[2] = (rk == 0) ? 1.0F : 0.0F;
    win_exact[3] = (rk == 1) ? 1.0F : 0.0F;
    win_exact[4] = (rk == 2) ? 1.0F : 0.0F;
    win_exact[5] = (rk == 3) ? 1.0F : 0.0F;
    win_exact[6] = static_cast<float>(f0 - ps.scores[0]) / 10000.0F;
    win_exact[7] = (dwin && !ends) ? 1.0F : 0.0F;
    win_exact[8] = (pao >= 0) ? 1.0F : 0.0F;
    win_exact[9] = (ps.self_riichi != 0U) ? 1.0F : 0.0F;

    const int fu_code =
        (fu == 0) ? 0 : ((fu > 110) ? 11 : ((fu == 20) ? 1 : ((fu == 25) ? 2 : (fu / 10))));
    win_cat[0] = (han > 13) ? 13 : han;
    win_cat[1] = fu_code;
    win_cat[2] = mahcu::clamp_int(yakuman, 0, 12);
    win_cat[3] = (ps.self_riichi != 0U) ? mahcu::clamp_int(static_cast<int>(ps.n_ind), 0, 5) : 0;
}

inline void eps_accum_wait_outcome(
    const EpsParsedState& ps,
    int base,
    bool is_tsumo,
    bool declares,
    int weight,
    double& w_sum,
    double& ends_sum,
    double& util_sum,
    double& pts_sum
) noexcept {
    if (weight <= 0 || base <= 0) {
        return;
    }
    const bool dwin = (ps.rel_dealer == 0U);
    const int decl_stick = declares ? 1000 : 0;
    const int kyo_add = 1000 * (static_cast<int>(ps.kyotaku) + (declares ? 1 : 0));
    if (is_tsumo) {
        const int p1 = eps_ceil100(base * ((dwin || ps.rel_dealer == 1U) ? 2 : 1)) +
            100 * static_cast<int>(ps.honba);
        const int p2 = eps_ceil100(base * ((dwin || ps.rel_dealer == 2U) ? 2 : 1)) +
            100 * static_cast<int>(ps.honba);
        const int p3 = eps_ceil100(base * ((dwin || ps.rel_dealer == 3U) ? 2 : 1)) +
            100 * static_cast<int>(ps.honba);
        const int b0 = ps.scores[0] + p1 + p2 + p3 - decl_stick;
        const int b1 = ps.scores[1] - p1;
        const int b2 = ps.scores[2] - p2;
        const int b3 = ps.scores[3] - p3;
        const bool ends = eps_hanchan_finished(
            b0,
            b1,
            b2,
            b3,
            ps.abs_seat[0],
            ps.abs_seat[1],
            ps.abs_seat[2],
            ps.abs_seat[3],
            ps.kyoku,
            ps.rel_dealer
        );
        const int a0 = b0 + kyo_add;
        const int rk = eps_rank0(
            a0,
            b1,
            b2,
            b3,
            ps.abs_seat[0],
            ps.abs_seat[1],
            ps.abs_seat[2],
            ps.abs_seat[3]
        );
        const int u_num = (rk == 0) ? 2 : ((rk == 1) ? 1 : ((rk == 2) ? 0 : -3));
        const double wd = static_cast<double>(weight);
        w_sum += wd;
        if (ends) {
            ends_sum += wd;
            util_sum += wd * static_cast<double>(u_num);
        }
        pts_sum += wd * static_cast<double>(a0 - ps.scores[0]);
    } else {
        const int paid = eps_ceil100(base * (dwin ? 6 : 4)) + 300 * static_cast<int>(ps.honba);
        const int b0 = ps.scores[0] + paid - decl_stick;
        const int a0 = b0 + kyo_add;
        const double wd = static_cast<double>(weight);
        for (int loser = 1; loser <= 3; ++loser) {
            const int b1 = ps.scores[1] - ((loser == 1) ? paid : 0);
            const int b2 = ps.scores[2] - ((loser == 2) ? paid : 0);
            const int b3 = ps.scores[3] - ((loser == 3) ? paid : 0);
            const bool ends = eps_hanchan_finished(
                b0,
                b1,
                b2,
                b3,
                ps.abs_seat[0],
                ps.abs_seat[1],
                ps.abs_seat[2],
                ps.abs_seat[3],
                ps.kyoku,
                ps.rel_dealer
            );
            const int rk = eps_rank0(
                a0,
                b1,
                b2,
                b3,
                ps.abs_seat[0],
                ps.abs_seat[1],
                ps.abs_seat[2],
                ps.abs_seat[3]
            );
            const int u_num = (rk == 0) ? 2 : ((rk == 1) ? 1 : ((rk == 2) ? 0 : -3));
            w_sum += wd;
            if (ends) {
                ends_sum += wd;
                util_sum += wd * static_cast<double>(u_num);
            }
            pts_sum += wd * static_cast<double>(a0 - ps.scores[0]);
        }
    }
}

inline void build_rel_codes_matrix(
    const i32 rel_attr[kEpsMaxSeq][kEpsRelAttrW],
    int valid_seq,
    int stride_seq,
    i16* rel_codes_out
) noexcept {
    const int s_lim = std::min(valid_seq, stride_seq);
    auto phase = [](int ev, int rk) noexcept -> int {
        return (rk > 0) ? (1 + ((ev >= rk) ? 1 : 0) + ((ev > rk) ? 1 : 0)) : 0;
    };
    const int e_plus_1 = rel_attr[0][2];

    for (int q = 0; q < s_lim; ++q) {
        const i32* aq = rel_attr[q];
        const int tq = (q == 0) ? 0 : ((q < 5) ? 1 : ((q < kEpsFixed) ? 2 : 3));
        const int oq = aq[1];
        i16* row_out =
            rel_codes_out + static_cast<std::size_t>(q) * static_cast<std::size_t>(stride_seq) * 2U;

        for (int k = 0; k < s_lim; ++k) {
            const i32* ak = rel_attr[k];
            const int tk = (k == 0) ? 0 : ((k < 5) ? 1 : ((k < kEpsFixed) ? 2 : 3));

            const int s0 = 4 * tq + tk;
            int s1 = 0;
            int s2 = 0;
            if (aq[0] > 0 && ak[0] > 0) {
                const int r = eps_tile_rel_23(aq[0] - 1, ak[0] - 1);
                if (r < 15) {
                    s1 = r + 1;
                } else {
                    s2 = r - 14;
                }
            }

            const int ok = ak[1];
            int s3 = 0;
            if (oq > 0 && ok > 0) {
                s3 = 1 + ((ok - oq + 4) & 3);
            } else if (oq == 0 && ok > 0) {
                s3 = 4 + ok;
            } else if (oq > 0 && ok == 0) {
                s3 = 8 + oq;
            }

            int s4 = 0;
            if (tk == 3) {
                const int after_last = (aq[4] > 0 && ak[2] > aq[4]) ? 1 : 0;
                s4 = 1 + phase(ak[2], ak[3]) + 4 * after_last;
            } else if (tq == 3 && tk == 1) {
                s4 = 9 + phase(aq[2], ak[3]);
            }

            int s5 = 0;
            if (tq == 3 && tk == 3) {
                const int d = ak[2] - aq[2];
                const int mag = (d < 0) ? -d : d;
                const int stp = ((mag >= 1) ? 1 : 0) + ((mag >= 2) ? 1 : 0) + ((mag >= 4) ? 1 : 0) +
                    ((mag >= 8) ? 1 : 0);
                const int sgn = (d > 0) ? 1 : ((d < 0) ? -1 : 0);
                s5 = 5 + sgn * stp;
            } else if (tq != 3 && tk == 3) {
                const int age = e_plus_1 - ak[2];
                s5 = 10 + ((age >= 5) ? 1 : 0) + ((age >= 9) ? 1 : 0) + ((age >= 17) ? 1 : 0);
            }

            int s6 = 0;
            if (tq == 3 && tk == 3) {
                const bool fwd = (aq[5] > 0 && aq[5] == ak[2]);
                const bool bwd = (!fwd && ak[5] > 0 && ak[5] == aq[2]);
                s6 = (fwd ? 1 : 0) + (bwd ? 2 : 0);
            } else if (tq == 1 && tk == 2 && oq >= 2) {
                s6 = 3 + ak[6 + (oq - 2)];
            } else if (tq == 2 && tk == 1 && ok >= 2) {
                s6 = 7 + aq[6 + (ok - 2)];
            }

            const u16 w0 = static_cast<u16>(
                (s0 & 0xF) | ((s1 & 0xF) << 4) | ((s2 & 0xF) << 8) | ((s3 & 0xF) << 12)
            );
            const u16 w1 = static_cast<u16>((s4 & 0xF) | ((s5 & 0xF) << 4) | ((s6 & 0xF) << 8));
            row_out[static_cast<std::size_t>(k) * 2U + 0U] = static_cast<i16>(w0);
            row_out[static_cast<std::size_t>(k) * 2U + 1U] = static_cast<i16>(w1);
        }
        if (s_lim < stride_seq) {
            std::memset(
                row_out + static_cast<std::size_t>(s_lim) * 2U,
                0,
                static_cast<std::size_t>(stride_seq - s_lim) * 2U * sizeof(i16)
            );
        }
    }
    if (s_lim < stride_seq) {
        std::memset(
            rel_codes_out +
                static_cast<std::size_t>(s_lim) * static_cast<std::size_t>(stride_seq) * 2U,
            0,
            static_cast<std::size_t>(stride_seq - s_lim) * static_cast<std::size_t>(stride_seq) *
                2U * sizeof(i16)
        );
    }
}

struct RowWritePointers {
    i32* round_cat = nullptr;
    float* round_scalar = nullptr;
    i32* seat_cat = nullptr;
    float* seat_scalar = nullptr;
    i32* tile_cat = nullptr;
    i32* event_cat = nullptr;
    float* event_scalar = nullptr;
    i16* rel_codes = nullptr;
    i16* rel_attr = nullptr;
    i32* trans_cat = nullptr;
    float* trans_scalar = nullptr;
    i32* trans_code = nullptr;
    float* discard_exact = nullptr;
    i32* action_col = nullptr;
    float* action_exact = nullptr;
    float* prior = nullptr;
    i32* cand_mahcu_actions = nullptr;
    int max_ev = 0;
    int max_tr = 0;
    int max_act = 0;
    int rel_stride = 0;
    bool emit_rel_attr_only = false;
};

struct EncodeStats {
    int n_events = 0;
    int n_trans = 0;
    int n_actions = 0;
    bool is_trivial = false;
    int quick_action = -1;
    bool overflow = false;
};

// Scratch workspace allocated once per worker thread / call to avoid heap churn.
struct alignas(64) ThreadScratch {
    RawEv raw[108] = {};
    PubEv pub[kEpsMaxEvents] = {};
    i16 raw_to_pos[108] = {};
    i32 rel_attr[kEpsMaxSeq][kEpsRelAttrW] = {};
    LegalAct legal[kEpsMaxActions] = {};
    TransDesc tdesc[kEpsMaxTrans] = {};
    i8 sh_min[kEpsMaxTrans] = {};
    u8 live_uk[kEpsMaxTrans] = {};
    float riichi_delta[kEpsMaxActions][6] = {};
};

inline EncodeStats encode_state_into_row(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    const RowWritePointers& dst,
    ThreadScratch& sc_ws,
    bool force_encode_trivial
) noexcept {
    EncodeStats stats{};

    // Step 0: Fast trivial bypass check (unless caller forces full encoding for parity inspection).
    if (!force_encode_trivial) {
        int qa = -1;
        if (check_trivial_fast(st, qa)) {
            stats.is_trivial = true;
            stats.quick_action = qa;
            return stats;
        }
    }

    const int self = static_cast<int>(st.current_player) & 3;
    const int dealer = static_cast<int>(st.round.dealer) & 3;
    const int last_p = static_cast<int>(st.round.last_player);
    const int last_draw = static_cast<int>(st.round.last_draw);
    const int target = static_cast<int>(st.round.target);
    const int next_ix = static_cast<int>(static_cast<i8>(st.round.next_deck_ix));
    const int last_ix = static_cast<int>(st.round.last_deck_ix);
    const int round_step = static_cast<int>(st.round.round_step);
    const int n_kan_doras = mahcu::clamp_int(static_cast<int>(st.round.n_kan_doras), 0, 7);
    const int n_ind = std::min(1 + n_kan_doras, mahcu::kMaxDoraIndicators);
    const bool robbing =
        (st.round.kan_declared || st.round.can_robbing_kan) && (st.round.target >= 0);
    const bool after_kan = st.round.can_after_kan;

    EpsParsedState ps{};
    ps.self_seat = static_cast<u8>(self);
    ps.rel_dealer = static_cast<u8>((dealer - self + 4) & 3);
    const int kyoku_clamped = mahcu::clamp_int(static_cast<int>(st.round.round), 0, 11);
    ps.kyoku = static_cast<u8>(kyoku_clamped);
    ps.round_wind = static_cast<u8>(kyoku_clamped / 4);
    ps.honba = static_cast<u8>(mahcu::clamp_int(st.round.honba, 0, 16));
    ps.kyotaku = static_cast<u8>(mahcu::clamp_int(static_cast<int>(st.round.kyotaku), 0, 16));
    ps.remaining_wall = static_cast<u8>(mahcu::clamp_int(next_ix - last_ix + 1, 0, 70));
    ps.n_ind = static_cast<u8>(n_ind);
    ps.last_draw_t37 = static_cast<i8>(last_draw);

    extract_env_mask(st, ps.em0, ps.em1, ps.em2);

    for (int f = 0; f < 34; ++f) {
        ps.hand[f] = static_cast<u8>(std::max<int>(0, static_cast<int>(st.players.hand[self][f])));
        ps.visible[f] = 0U;
        ps.dora_mult[f] = 0U;
    }
    ps.hand_aka_mask = static_cast<u8>(
        ((st.players.hand_with_red[self][34] > 0) ? 1U : 0U) |
        ((st.players.hand_with_red[self][35] > 0) ? 2U : 0U) |
        ((st.players.hand_with_red[self][36] > 0) ? 4U : 0U)
    );

    u8 riichi_lvl[4] = {};
    for (int r = 0; r < 4; ++r) {
        const int abs_p = (self + r) & 3;
        ps.scores[r] = st.round.score[abs_p] * 100;
        ps.abs_seat[r] = static_cast<u8>(st.round.init_wind[abs_p] & 3);
        const bool r_acc = st.players.riichi[abs_p];
        const bool r_decl = (target >= 0) && st.players.riichi_declared[abs_p];
        const bool r_dbl = st.players.double_riichi[abs_p];
        riichi_lvl[r] = (r_acc || r_decl) ? (r_dbl ? 2U : 1U) : 0U;
    }
    ps.self_riichi = riichi_lvl[0];
    ps.self_ippatsu = st.players.ippatsu[self] ? 1U : 0U;
    ps.temp_furiten = st.players.furiten_by_pass[self] ? 1U : 0U;

    u8 ind_t37[5] = {0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU};
    u8 ind_aka_mask = 0U;
    for (int d = 0; d < n_ind; ++d) {
        const int di = static_cast<int>(st.round.dora_indicators[d]);
        ind_t37[d] = (di >= 0 && di < 37) ? static_cast<u8>(di) : 0xFFU;
        if (di >= 0 && di < 37) {
            const int df = mahcu::to_tile_type(di);
            ++ps.visible[df];
            ++ps.dora_mult[eps_dora_next(df)];
            if (di >= 34) {
                ind_aka_mask |= static_cast<u8>(1U << static_cast<u32>(di - 34));
            }
        }
    }

    // Replay state.round.action_history -> sc_ws.raw[0..n_raw-1]
    i16 riichi_raw[4] = {-1, -1, -1, -1};
    i16 riichi_pos[4] = {-1, -1, -1, -1};
    i16 last_disc_pos[4] = {-1, -1, -1, -1};
    u8 disc_cnt[4] = {};
    u8 meld_cnt_p[4] = {};
    u8 kan_cnt_p[4] = {};
    u8 open_yakuhai[4] = {};
    u8 open_suit_mask[4] = {};
    u8 open_has_term[4] = {};
    u8 open_has_chi[4] = {};
    u8 open_dora[4] = {};
    u8 nagashi_ok[4] = {1U, 1U, 1U, 1U};
    u8 menzen_p[4] = {1U, 1U, 1U, 1U};
    u8 pon_raw_idx[4][34];
    u8 pon_meld_slot[4][34];
    u8 pon_called_tile[4][34];
    i8 pon_src[4][34];
    u8 pon_aka_src[4][34];
    std::memset(pon_raw_idx, 0xFF, sizeof(pon_raw_idx));
    std::memset(pon_meld_slot, 0xFF, sizeof(pon_meld_slot));
    std::memset(pon_called_tile, 0xFF, sizeof(pon_called_tile));
    std::memset(pon_src, -1, sizeof(pon_src));
    std::memset(pon_aka_src, 0, sizeof(pon_aka_src));

    int kan_raw[4] = {-1, -1, -1, -1};
    u8 kan_kind_list[4] = {};
    u8 rii_pend[4] = {};
    int n_raw = 0;
    int n_kans_total = 0;
    int last_disc_raw = -1;
    int last_disc_t37 = -1;
    int last_disc_rel = -1;
    u8 vis_aka_mask = ind_aka_mask;
    int discarded_seat_mask = 0;

    const int steps = std::min(round_step, mahcu::kActionHistoryLength);
    for (int stp = 0; stp < steps && n_raw < 106; ++stp) {
        const int raw_p = static_cast<int>(st.round.action_history[0][stp]);
        if (raw_p < 0) {
            continue;
        }
        const int p = raw_p & 3;
        const int act = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
        const int tg = static_cast<int>(st.round.action_history[2][stp]);
        const int rel = (p - self + 4) & 3;

        if (act == mahcu::kActionRiichi) {
            rii_pend[p] = 1U;
        } else if (act >= 0 && act < mahcu::kTileTypesWithRed) {
            const int f = mahcu::to_tile_type(act);
            const bool aka = (act >= 34);
            const bool tsumo_g = (tg == 1);
            const bool rii_d = (rii_pend[p] != 0U);
            rii_pend[p] = 0U;

            RawEv re{};
            re.kind = 0U;
            re.author = static_cast<u8>(rel);
            re.tile = static_cast<u8>(f);
            re.flags = static_cast<u8>((aka ? 1U : 0U) | (tsumo_g ? 2U : 0U) | (rii_d ? 4U : 0U));
            re.called_by = -1;
            re.called_tile = -1;
            re.source = -1;
            re.aka_src = 0U;
            re.disc_idx = disc_cnt[rel]++;
            re.link_raw = -1;
            if (rii_d) {
                riichi_raw[rel] = static_cast<i16>(n_raw);
                if (riichi_lvl[rel] == 1U && re.disc_idx == 0U && ps.call_made == 0U) {
                    riichi_lvl[rel] = 2U;
                }
            }
            if (!eps_is_term_or_hon(f)) {
                nagashi_ok[rel] = 0U;
            }
            discarded_seat_mask |= (1 << rel);
            if (rel == 0) {
                ps.own_river_mask |= (1ULL << static_cast<u32>(f));
            }
            ++ps.visible[f];
            if (aka) {
                vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(act - 34));
            }
            last_disc_raw = n_raw;
            last_disc_t37 = act;
            last_disc_rel = rel;
            sc_ws.raw[n_raw++] = re;
        } else if (
            act == mahcu::kActionPon || act == mahcu::kActionPonRed ||
            act == mahcu::kActionOpenKan || mahcu::is_chi_action(act)
        ) {
            ps.call_made = 1U;
            const int tgt_f = (last_disc_t37 >= 0) ? mahcu::to_tile_type(last_disc_t37) : 0;
            const bool tgt_aka = (last_disc_t37 >= 34);
            if (last_disc_raw >= 0) {
                sc_ws.raw[last_disc_raw].called_by = static_cast<i8>(rel);
                nagashi_ok[sc_ws.raw[last_disc_raw].author] = 0U;
            }
            RawEv re{};
            re.author = static_cast<u8>(rel);
            re.called_by = -1;
            re.called_tile = static_cast<i8>(tgt_f);
            re.source = static_cast<i8>(last_disc_rel);
            re.link_raw = static_cast<i16>(last_disc_raw);
            menzen_p[rel] = 0U;

            if (mahcu::is_chi_action(act)) {
                const int ci = mahcu::chi_index(act);
                const int lo = tgt_f - ci;
                const bool red = mahcu::is_red_chi_action(act);
                re.kind = 1U;
                re.tile = static_cast<u8>(lo);
                re.aka_src = tgt_aka ? 1U : (red ? 2U : 0U);
                for (int k = 0; k < 3; ++k) {
                    if (lo + k != tgt_f) {
                        ++ps.visible[lo + k];
                    }
                }
                if (red && lo < 27) {
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                }
                open_has_chi[rel] = 1U;
                open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                if (lo % 9 == 0 || (lo + 2) % 9 == 8) {
                    open_has_term[rel] = 1U;
                }
                if (rel == 0 && ps.meld_cnt < 4U) {
                    const int mi = ps.meld_cnt++;
                    ps.meld_kind[mi] = 0U;
                    ps.meld_base[mi] = static_cast<u8>(lo);
                    ps.meld_called[mi] = static_cast<u8>(tgt_f);
                    ps.meld_src[mi] = static_cast<i8>(last_disc_rel);
                    ps.meld_aka_src[mi] = re.aka_src;
                }
                ++meld_cnt_p[rel];
            } else if (act == mahcu::kActionPon || act == mahcu::kActionPonRed) {
                const bool red = (act == mahcu::kActionPonRed);
                re.kind = 2U;
                re.tile = static_cast<u8>(tgt_f);
                re.aka_src = tgt_aka ? 1U : (red ? 2U : 0U);
                ps.visible[tgt_f] = static_cast<u8>(ps.visible[tgt_f] + 2U);
                if (red && mahcu::is_five_type(tgt_f)) {
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                if (tgt_f < 27) {
                    open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                if (eps_is_term_or_hon(tgt_f)) {
                    open_has_term[rel] = 1U;
                }
                pon_raw_idx[rel][tgt_f] = static_cast<u8>(n_raw);
                pon_called_tile[rel][tgt_f] = static_cast<u8>(tgt_f);
                pon_src[rel][tgt_f] = static_cast<i8>(last_disc_rel);
                pon_aka_src[rel][tgt_f] = re.aka_src;
                if (rel == 0 && ps.meld_cnt < 4U) {
                    const int mi = ps.meld_cnt++;
                    pon_meld_slot[rel][tgt_f] = static_cast<u8>(mi);
                    ps.meld_kind[mi] = 1U;
                    ps.meld_base[mi] = static_cast<u8>(tgt_f);
                    ps.meld_called[mi] = static_cast<u8>(tgt_f);
                    ps.meld_src[mi] = static_cast<i8>(last_disc_rel);
                    ps.meld_aka_src[mi] = re.aka_src;
                }
                ++meld_cnt_p[rel];
            } else {
                re.kind = 3U;  // DAIMINKAN
                re.tile = static_cast<u8>(tgt_f);
                re.aka_src = tgt_aka ? 1U : (mahcu::is_five_type(tgt_f) ? 2U : 0U);
                ps.visible[tgt_f] = static_cast<u8>(ps.visible[tgt_f] + 3U);
                if (mahcu::is_five_type(tgt_f)) {
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                if (tgt_f < 27) {
                    open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                if (eps_is_term_or_hon(tgt_f)) {
                    open_has_term[rel] = 1U;
                }
                if (rel == 0 && ps.meld_cnt < 4U) {
                    const int mi = ps.meld_cnt++;
                    ps.meld_kind[mi] = 2U;
                    ps.meld_base[mi] = static_cast<u8>(tgt_f);
                    ps.meld_called[mi] = static_cast<u8>(tgt_f);
                    ps.meld_src[mi] = static_cast<i8>(last_disc_rel);
                    ps.meld_aka_src[mi] = re.aka_src;
                }
                ++meld_cnt_p[rel];
                ++kan_cnt_p[rel];
                if (n_kans_total < 4) {
                    kan_raw[n_kans_total] = n_raw;
                    kan_kind_list[n_kans_total++] = 3U;
                }
            }
            sc_ws.raw[n_raw++] = re;
        } else if (mahcu::is_self_kan_action(act)) {
            ps.call_made = 1U;
            const int kf = act - mahcu::kTileTypesWithRed;
            const bool is_kk = (pon_raw_idx[rel][kf] != 0xFFU);
            RawEv re{};
            re.author = static_cast<u8>(rel);
            re.tile = static_cast<u8>(kf);
            re.called_by = -1;
            if (is_kk) {
                re.kind = 5U;  // KAKAN
                re.called_tile = static_cast<i8>(pon_called_tile[rel][kf]);
                re.source = pon_src[rel][kf];
                const u8 orig_as = pon_aka_src[rel][kf];
                re.aka_src = (mahcu::is_five_type(kf) && orig_as == 0U) ? 3U : orig_as;
                re.link_raw = static_cast<i16>(pon_raw_idx[rel][kf]);
                ++ps.visible[kf];
                if (mahcu::is_five_type(kf)) {
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                }
                if (rel == 0 && pon_meld_slot[rel][kf] < 4U) {
                    const int mi = pon_meld_slot[rel][kf];
                    ps.meld_kind[mi] = 4U;
                    ps.meld_aka_src[mi] = re.aka_src;
                }
            } else {
                re.kind = 4U;  // ANKAN
                re.called_tile = -1;
                re.source = -1;
                re.aka_src = mahcu::is_five_type(kf) ? 2U : 0U;
                re.link_raw = -1;
                ps.visible[kf] = static_cast<u8>(ps.visible[kf] + 4U);
                if (mahcu::is_five_type(kf)) {
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                }
                if (kf < 27) {
                    open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                }
                if (eps_is_term_or_hon(kf)) {
                    open_has_term[rel] = 1U;
                }
                if (rel == 0 && ps.meld_cnt < 4U) {
                    const int mi = ps.meld_cnt++;
                    ps.meld_kind[mi] = 3U;
                    ps.meld_base[mi] = static_cast<u8>(kf);
                    ps.meld_called[mi] = static_cast<u8>(kf);
                    ps.meld_src[mi] = -1;
                    ps.meld_aka_src[mi] = re.aka_src;
                }
                ++meld_cnt_p[rel];
            }
            ++kan_cnt_p[rel];
            if (n_kans_total < 4) {
                kan_raw[n_kans_total] = n_raw;
                kan_kind_list[n_kans_total++] = re.kind;
            }
            sc_ws.raw[n_raw++] = re;
        }
    }

    // Open yakuhai & open dora per seat using final dora_mult
    for (int i = 0; i < n_raw; ++i) {
        const RawEv& re = sc_ws.raw[i];
        if (re.kind == 0U) {
            continue;
        }
        const int r = static_cast<int>(re.author);
        const int f = static_cast<int>(re.tile);
        const int sw_t = 27 + ((r - static_cast<int>(ps.rel_dealer) + 4) & 3);
        const int rw_t = 27 + static_cast<int>(ps.round_wind);
        if (re.kind == 1U) {
            open_dora[r] = static_cast<u8>(
                open_dora[r] + ps.dora_mult[f] + ps.dora_mult[f + 1] + ps.dora_mult[f + 2] +
                ((re.aka_src > 0U) ? 1U : 0U)
            );
        } else if (re.kind == 2U) {
            open_dora[r] = static_cast<u8>(
                open_dora[r] + 3U * ps.dora_mult[f] + ((re.aka_src > 0U) ? 1U : 0U)
            );
            const int yh = (f >= 31) ? 1 : (((f == sw_t) ? 1 : 0) + ((f == rw_t) ? 1 : 0));
            open_yakuhai[r] = static_cast<u8>(open_yakuhai[r] + static_cast<u8>(yh));
        } else if (re.kind == 3U || re.kind == 4U) {
            open_dora[r] = static_cast<u8>(
                open_dora[r] + 4U * ps.dora_mult[f] + ((re.aka_src > 0U) ? 1U : 0U)
            );
            const int yh = (f >= 31) ? 1 : (((f == sw_t) ? 1 : 0) + ((f == rw_t) ? 1 : 0));
            open_yakuhai[r] = static_cast<u8>(open_yakuhai[r] + static_cast<u8>(yh));
        } else if (re.kind == 5U) {
            open_dora[r] =
                static_cast<u8>(open_dora[r] + ps.dora_mult[f] + ((re.aka_src == 3U) ? 1U : 0U));
        }
    }

    for (int f = 0; f < 34; ++f) {
        const int u = 4 - static_cast<int>(ps.visible[f]) - static_cast<int>(ps.hand[f]);
        ps.unseen[f] = static_cast<u8>((u > 0) ? u : 0);
    }
    ps.unseen_aka_mask = static_cast<u8>((~(vis_aka_mask | ps.hand_aka_mask)) & 7U);
    ps.self_discards = disc_cnt[0];

    // TileSafety scan across raw DISCARD events
    u64 riv[4] = {};
    u64 aft_r[4] = {};
    u64 cyc[4] = {};
    for (int e = 0; e < n_raw; ++e) {
        if (sc_ws.raw[e].kind != 0U) {
            continue;
        }
        const int au = static_cast<int>(sc_ws.raw[e].author);
        const u64 bit = 1ULL << static_cast<u32>(sc_ws.raw[e].tile);
        for (int s = 0; s < 4; ++s) {
            if (s == au) {
                continue;
            }
            cyc[s] |= bit;
            if (riichi_raw[s] >= 0 && riichi_raw[s] < e) {
                aft_r[s] |= bit;
            }
        }
        riv[au] |= bit;
        cyc[au] = 0ULL;
    }
    u8 safety[4][34] = {};
    for (int r = 1; r <= 3; ++r) {
        for (int f = 0; f < 34; ++f) {
            const u64 bit = 1ULL << static_cast<u32>(f);
            safety[r][f] = ((riv[r] & bit) != 0ULL)
                ? 1U
                : (((aft_r[r] & bit) != 0ULL) ? 2U : (((cyc[r] & bit) != 0ULL) ? 3U : 0U));
        }
    }

    // Suit canonicalization (exact 5 tie-breaking keys)
    u64 hand_k[3] = {};
    u64 ind_k[3] = {};
    int meld_f[3] = {9999, 9999, 9999};
    int ev_f[3] = {9999, 9999, 9999};
    int order[3] = {0, 1, 2};
    for (int s = 0; s < 3; ++s) {
        int sum = 0;
        u64 bits = 0ULL;
        for (int r = 0; r < 9; ++r) {
            const int c = static_cast<int>(ps.hand[s * 9 + r]);
            sum += c;
            bits |= (static_cast<u64>(c & 7) << static_cast<u32>(1 + 3 * (8 - r)));
        }
        hand_k[s] = (static_cast<u64>(sum) << 28U) | bits |
            (((ps.hand_aka_mask >> static_cast<u32>(s)) & 1U) != 0U ? 1ULL : 0ULL);
        u64 ik = 0ULL;
        for (int i = 0; i < n_ind; ++i) {
            const int t = static_cast<int>(ind_t37[i]);
            if (t < 37) {
                const int f = mahcu::to_tile_type(t);
                if (f < 27 && f / 9 == s) {
                    ik |= (static_cast<u64>(16 | (f % 9)) << static_cast<u32>(5 * (4 - i) + 1));
                }
                if (t == 34 + s) {
                    ik |= 1ULL;
                }
            }
        }
        ind_k[s] = ik;
    }
    for (int e = 0; e < n_raw; ++e) {
        const int f = static_cast<int>(sc_ws.raw[e].tile);
        if (f < 27) {
            const int s = f / 9;
            if (e < ev_f[s]) {
                ev_f[s] = e;
            }
            if (sc_ws.raw[e].kind != 0U && e < meld_f[s]) {
                meld_f[s] = e;
            }
        }
    }
    auto suit_less = [&](int a_s, int b_s) noexcept -> bool {
        if (hand_k[a_s] != hand_k[b_s]) {
            return hand_k[a_s] > hand_k[b_s];
        }
        if (meld_f[a_s] != meld_f[b_s]) {
            return meld_f[a_s] < meld_f[b_s];
        }
        if (ind_k[a_s] != ind_k[b_s]) {
            return ind_k[a_s] > ind_k[b_s];
        }
        if (ev_f[a_s] != ev_f[b_s]) {
            return ev_f[a_s] < ev_f[b_s];
        }
        return a_s < b_s;
    };
    if (suit_less(order[1], order[0])) {
        std::swap(order[0], order[1]);
    }
    if (suit_less(order[2], order[1])) {
        std::swap(order[1], order[2]);
    }
    if (suit_less(order[1], order[0])) {
        std::swap(order[0], order[1]);
    }
    for (int k = 0; k < 3; ++k) {
        ps.canon_suit[order[k]] = static_cast<u8>(k);
    }
    for (int p = 0; p < 34; ++p) {
        const int c = (p < 27) ? (static_cast<int>(ps.canon_suit[p / 9]) * 9 + (p % 9)) : p;
        ps.canon_tile[p] = static_cast<u8>(c);
        ps.phys_tile[c] = static_cast<u8>(p);
    }

    // Interleave kan-dora events -> sc_ws.pub[0..E-1]
    int ind_after[4] = {-1, -1, -1, -1};
    const int n_kd = (n_ind > 1) ? (n_ind - 1) : 0;
    for (int k = 0; k < n_kd && k < n_kans_total; ++k) {
        const int ke = kan_raw[k];
        if (kan_kind_list[k] == 4U) {
            ind_after[k] = ke;
        } else {
            const u8 au = sc_ws.raw[ke].author;
            int found = n_raw - 1;
            for (int j = ke + 1; j < n_raw; ++j) {
                if (sc_ws.raw[j].author == au) {
                    found = j;
                    break;
                }
            }
            ind_after[k] = found;
        }
    }
    int E = 0;
    for (int e = 0; e < n_raw && E < kEpsMaxEvents; ++e) {
        sc_ws.raw_to_pos[e] = static_cast<i16>(E);
        PubEv pe{};
        pe.kind = sc_ws.raw[e].kind;
        pe.author = sc_ws.raw[e].author;
        pe.tile = sc_ws.raw[e].tile;
        pe.flags = sc_ws.raw[e].flags;
        pe.called_by = sc_ws.raw[e].called_by;
        pe.called_tile = sc_ws.raw[e].called_tile;
        pe.source = sc_ws.raw[e].source;
        pe.aka_src = sc_ws.raw[e].aka_src;
        pe.disc_idx = sc_ws.raw[e].disc_idx;
        pe.link_pos = (sc_ws.raw[e].link_raw >= 0) ? sc_ws.raw_to_pos[sc_ws.raw[e].link_raw] : -1;
        if (pe.kind == 0U) {
            last_disc_pos[pe.author] = static_cast<i16>(E);
            if ((pe.flags & 4U) != 0U) {
                riichi_pos[pe.author] = static_cast<i16>(E);
            }
        }
        sc_ws.pub[E++] = pe;
        for (int k = 0; k < n_kd; ++k) {
            if (ind_after[k] == e && E < kEpsMaxEvents) {
                PubEv de{};
                de.kind = 6U;  // DORA_INDICATOR
                de.tile = (ind_t37[k + 1] < 37U)
                    ? static_cast<u8>(mahcu::to_tile_type(static_cast<int>(ind_t37[k + 1])))
                    : 0U;
                de.called_by = -1;
                de.called_tile = -1;
                de.source = -1;
                de.link_pos = (kan_raw[k] >= 0) ? sc_ws.raw_to_pos[kan_raw[k]] : -1;
                sc_ws.pub[E++] = de;
            }
        }
    }

    if (E > dst.max_ev) {
        stats.overflow = true;
    }
    const int E_stored = std::min(E, dst.max_ev);
    stats.n_events = E_stored;

    // Decision kind & last event fields (includes Slice-B Kokushi Ankan Chankan last_kan_kind fix!)
    const bool can_disc_turn = (target < 0);
    if (can_disc_turn) {
        if (last_draw >= 0) {
            ps.decision_kind = 0U;  // TURN
            ps.last_ev_kind = 1U;  // DRAW
            ps.last_ev_seat = 0;
            ps.last_ev_tile = static_cast<i8>(mahcu::to_tile_type(last_draw));
            ps.last_ev_aka = (last_draw >= 34) ? 1U : 0U;
            ps.last_ev_rinshan = after_kan ? 1U : 0U;
            ps.last_kan_kind = 0U;
        } else {
            ps.decision_kind = 3U;  // POST_CALL_DAHAI
            ps.last_ev_kind = 0U;
            ps.last_ev_seat = -1;
            ps.last_ev_tile = -1;
            ps.last_ev_aka = 0U;
            ps.last_ev_rinshan = 0U;
            ps.last_kan_kind = 0U;
        }
    } else {
        ps.decision_kind = robbing ? 2U : 1U;  // CHANKAN vs RESPONSE
        ps.last_ev_kind = robbing ? 3U : 2U;  // KAN_ATTEMPT vs DISCARD
        ps.last_ev_seat = (last_p >= 0) ? static_cast<i8>((last_p - self + 4) & 3) : -1;
        ps.last_ev_tile = static_cast<i8>(mahcu::to_tile_type(target));
        ps.last_ev_aka = (target >= 34) ? 1U : 0U;
        ps.last_ev_rinshan = 0U;
        if (robbing) {
            const u8 lk = (n_kans_total > 0) ? kan_kind_list[n_kans_total - 1]
                                             : ((n_raw > 0) ? sc_ws.raw[n_raw - 1].kind : 5U);
            ps.last_kan_kind = (lk == 4U) ? 1U : ((lk == 3U) ? 3U : 2U);
        } else {
            ps.last_kan_kind = 0U;
        }
    }

    // Current 13-tile waits / ukeire
    int h_sum = 0;
    for (int f = 0; f < 34; ++f) {
        h_sum += static_cast<int>(ps.hand[f]);
    }
    const bool is_13 = (h_sum + static_cast<int>(ps.meld_cnt) * 3 == 13);
    u8 fixed_self[34] = {};
    for (int mi = 0; mi < static_cast<int>(ps.meld_cnt); ++mi) {
        const int f = static_cast<int>(ps.meld_base[mi]);
        if (ps.meld_kind[mi] == 0U) {
            ++fixed_self[f];
            ++fixed_self[f + 1];
            ++fixed_self[f + 2];
        } else {
            fixed_self[f] = static_cast<u8>(fixed_self[f] + ((ps.meld_kind[mi] == 1U) ? 3U : 4U));
        }
    }
    u8 cur_wait[34] = {};
    u8 cur_ukeire[34] = {};
    bool fur_disc = false;
    ShantenBaseCpu self_sb{};
    const int self_len_div3 = 4 - static_cast<int>(ps.meld_cnt);
    if (is_13 ||
        (ps.decision_kind == 0U && mask_bit(ps.em0, ps.em1, ps.em2, mahcu::kActionRiichi))) {
        init_shanten_base_cpu(tables, ps.hand, self_len_div3, self_sb);
    }
    if (is_13) {
        const int cur_sh_13 = self_sb.full.min_sh;
        for (int f = 0; f < 34; ++f) {
            if (static_cast<int>(ps.hand[f]) + static_cast<int>(fixed_self[f]) >= 4) {
                continue;
            }
            const int nsh = shanten_inc_1tile_cpu(
                tables,
                self_sb,
                f,
                static_cast<int>(ps.hand[f]),
                1,
                self_len_div3
            );
            if (nsh < cur_sh_13) {
                cur_ukeire[f] = 1U;
                if (cur_sh_13 == 0 && nsh == -1) {
                    cur_wait[f] = 1U;
                    if (((ps.own_river_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                        fur_disc = true;
                    }
                }
            }
        }
    }

    // Write ROUND token (21 cats + 1 scalar + relation_attr[0])
    const int w_dl = static_cast<int>(ps.remaining_wall) - ((ps.decision_kind == 2U) ? 1 : 0);
    const int ahead = (ps.decision_kind == 1U || ps.decision_kind == 2U)
        ? ((4 - static_cast<int>(ps.last_ev_seat)) & 3)
        : 4;
    const int draws_left = (w_dl < ahead) ? 0 : ((w_dl - ahead) / 4 + 1);
    const bool west_poss =
        (ps.kyoku >= 7U && ps.kyoku < 11U && ps.scores[0] < 30000 && ps.scores[1] < 30000 &&
         ps.scores[2] < 30000 && ps.scores[3] < 30000);
    i32* rc = dst.round_cat;
    rc[0] = static_cast<i32>(ps.decision_kind) + 1;
    rc[1] = static_cast<i32>(ps.round_wind) + 1;
    rc[2] = static_cast<i32>(ps.kyoku) + 1;
    rc[3] = static_cast<i32>(ps.honba);
    rc[4] = static_cast<i32>(ps.kyotaku);
    rc[5] = mahcu::clamp_int(draws_left, 0, 18);
    rc[6] = mahcu::clamp_int(n_kans_total, 0, 4);
    rc[7] = (ps.remaining_wall == 0U) ? 1 : 0;
    rc[8] = (discarded_seat_mask != 0xF) ? 1 : 0;
    rc[9] = static_cast<i32>(ps.call_made);
    rc[10] = west_poss ? 1 : 0;
    rc[11] = fur_disc ? 1 : 0;
    rc[12] = (ps.temp_furiten != 0U && ps.self_riichi == 0U) ? 1 : 0;
    rc[13] = (ps.temp_furiten != 0U && ps.self_riichi != 0U) ? 1 : 0;
    rc[14] = static_cast<i32>(ps.last_ev_kind);
    rc[15] = (ps.last_ev_seat >= 0) ? (static_cast<i32>(ps.last_ev_seat) + 1) : 0;
    rc[16] = (ps.last_ev_tile >= 0) ? (static_cast<i32>(ps.canon_tile[ps.last_ev_tile]) + 1) : 0;
    rc[17] = static_cast<i32>(ps.last_ev_aka);
    rc[18] = static_cast<i32>(ps.last_ev_rinshan);
    rc[19] = static_cast<i32>(ps.last_kan_kind);
    rc[20] = (n_ind - 1 < n_kans_total) ? 1 : 0;
    dst.round_scalar[0] = bf16_pre(static_cast<float>(ps.remaining_wall) / 70.0F);

    std::memset(sc_ws.rel_attr[0], 0, kEpsRelAttrW * sizeof(i32));
    sc_ws.rel_attr[0][2] = E + 1;

    // Write SEAT tokens (4 x 21 cats + 4 x 2 scalars + relation_attr[1..4])
    for (int r = 0; r < 4; ++r) {
        i32* sc = dst.seat_cat + static_cast<std::size_t>(r) * kEpsSeatCatW;
        int rk = 0;
        for (int q = 0; q < 4; ++q) {
            if (q != r && eps_above(ps.scores[q], ps.abs_seat[q], ps.scores[r], ps.abs_seat[r])) {
                ++rk;
            }
        }
        int open_suit = 0;
        if (meld_cnt_p[r] > 0U) {
            const u32 smask = static_cast<u32>(open_suit_mask[r]);
            if (smask == 0U) {
                open_suit = 4;  // HONORS
            } else if (std::popcount(smask) == 1) {
                const int s_phys = std::countr_zero(smask);
                open_suit = static_cast<int>(ps.canon_suit[s_phys]) + 1;
            }
        }
        sc[0] = r + 1;
        sc[1] = ((r - static_cast<int>(ps.rel_dealer) + 4) & 3) + 1;
        sc[2] = rk + 1;
        sc[3] = static_cast<i32>(riichi_lvl[r]) + 1;
        sc[4] = st.players.ippatsu[(self + r) & 3] ? 1 : 0;
        sc[5] = static_cast<i32>(menzen_p[r]);
        sc[6] = (disc_cnt[r] == 0U) ? 1 : 0;
        sc[7] = mahcu::clamp_int(static_cast<int>(meld_cnt_p[r]), 0, 4);
        sc[8] = mahcu::clamp_int(static_cast<int>(kan_cnt_p[r]), 0, 4);
        sc[9] = mahcu::clamp_int(static_cast<int>(disc_cnt[r]), 0, 86);
        sc[10] = mahcu::clamp_int(static_cast<int>(open_yakuhai[r]), 0, 5);
        sc[11] = open_suit;
        sc[12] = (meld_cnt_p[r] > 0U && open_has_term[r] == 0U) ? 1 : 0;
        sc[13] = (meld_cnt_p[r] > 0U && open_has_chi[r] == 0U) ? 1 : 0;
        sc[14] = mahcu::clamp_int(static_cast<int>(open_dora[r]), 0, 23);
        sc[15] = static_cast<i32>(nagashi_ok[r]);
        if (r == 0) {
            for (int k = 16; k < 21; ++k) {
                sc[k] = 0;
            }
        } else {
            sc[16] = eps_score_ladder_grade(
                ps.scores,
                ps.abs_seat,
                ps.rel_dealer,
                ps.honba,
                ps.kyotaku,
                0,
                r,
                false,
                true
            );
            sc[17] = eps_score_ladder_grade(
                ps.scores,
                ps.abs_seat,
                ps.rel_dealer,
                ps.honba,
                ps.kyotaku,
                0,
                r,
                false,
                false
            );
            sc[18] = eps_score_ladder_grade(
                ps.scores,
                ps.abs_seat,
                ps.rel_dealer,
                ps.honba,
                ps.kyotaku,
                0,
                r,
                true,
                true
            );
            sc[19] = eps_score_ladder_grade(
                ps.scores,
                ps.abs_seat,
                ps.rel_dealer,
                ps.honba,
                ps.kyotaku,
                r,
                0,
                false,
                true
            );
            sc[20] = eps_score_ladder_grade(
                ps.scores,
                ps.abs_seat,
                ps.rel_dealer,
                ps.honba,
                ps.kyotaku,
                r,
                0,
                true,
                true
            );
        }
        float* ss = dst.seat_scalar + static_cast<std::size_t>(r) * kEpsSeatScalarW;
        ss[0] = bf16_pre(static_cast<float>(ps.scores[r]) / 100000.0F);
        ss[1] = bf16_pre(static_cast<float>(ps.scores[r] - ps.scores[0]) / 10000.0F);

        i32* rp_row = sc_ws.rel_attr[1 + r];
        std::memset(rp_row, 0, kEpsRelAttrW * sizeof(i32));
        rp_row[1] = r + 1;
        rp_row[3] = static_cast<i32>(riichi_pos[r]) + 1;
        rp_row[4] = static_cast<i32>(last_disc_pos[r]) + 1;
    }

    // Write TILE tokens (34 x 18 + relation_attr[5..38])
    const int rw_t = 27 + static_cast<int>(ps.round_wind);
    for (int c = 0; c < 34; ++c) {
        const int p = static_cast<int>(ps.phys_tile[c]);
        const int suit5 = suit_of_five(p);
        i32* tc = dst.tile_cat + static_cast<std::size_t>(c) * kEpsTileCatW;
        tc[0] = c + 1;
        tc[1] = static_cast<i32>(ps.hand[p]);
        tc[2] =
            (suit5 >= 0 && (((ps.hand_aka_mask >> static_cast<u32>(suit5)) & 1U) != 0U)) ? 1 : 0;
        tc[3] = (ps.last_ev_kind == 1U && ps.last_ev_seat == 0 && ps.last_ev_tile == p) ? 1 : 0;
        tc[4] = mahcu::clamp_int(static_cast<int>(ps.visible[p]), 0, 4);
        tc[5] = mahcu::clamp_int(static_cast<int>(ps.unseen[p]), 0, 4);
        tc[6] = mahcu::clamp_int(static_cast<int>(ps.dora_mult[p]), 0, 4);
        tc[7] =
            (suit5 >= 0 && (((ps.unseen_aka_mask >> static_cast<u32>(suit5)) & 1U) != 0U)) ? 1 : 0;
        tc[8] = (((ps.own_river_mask >> static_cast<u32>(p)) & 1ULL) != 0ULL) ? 1 : 0;
        tc[9] = static_cast<i32>(safety[1][p]);
        tc[10] = static_cast<i32>(safety[2][p]);
        tc[11] = static_cast<i32>(safety[3][p]);
        for (int r = 0; r < 4; ++r) {
            const int sw_t = 27 + ((r - static_cast<int>(ps.rel_dealer) + 4) & 3);
            tc[12 + r] = (p >= 31) ? 1 : (((p == sw_t) ? 1 : 0) + ((p == rw_t) ? 1 : 0));
        }
        tc[16] = static_cast<i32>(cur_wait[p]);
        tc[17] = static_cast<i32>(cur_ukeire[p]);

        i32* rt = sc_ws.rel_attr[5 + c];
        rt[0] = c + 1;
        rt[1] = 0;
        rt[2] = 0;
        rt[3] = 0;
        rt[4] = 0;
        rt[5] = 0;
        rt[6] = static_cast<i32>(safety[1][p]);
        rt[7] = static_cast<i32>(safety[2][p]);
        rt[8] = static_cast<i32>(safety[3][p]);
    }

    // Write EVENT tokens (E_stored x 12 + E_stored scalars + relation_attr[39..39+E_stored-1])
    for (int pos = 0; pos < E_stored; ++pos) {
        const PubEv& pe = sc_ws.pub[pos];
        const bool is_ind = (pe.kind == 6U);
        const bool is_disc = (pe.kind == 0U);
        const bool is_meld = (!is_ind && !is_disc);
        i32* ec = dst.event_cat + static_cast<std::size_t>(pos) * kEpsEventCatW;
        ec[0] = static_cast<i32>(pe.kind) + 1;
        ec[1] = is_ind ? 0 : (static_cast<i32>(pe.author) + 1);
        ec[2] = static_cast<i32>(ps.canon_tile[pe.tile]) + 1;
        ec[3] = (is_disc && ((pe.flags & 1U) != 0U)) ? 1 : 0;
        ec[4] = (is_disc && ((pe.flags & 2U) != 0U)) ? 1 : 0;
        ec[5] = (is_disc && ((pe.flags & 4U) != 0U)) ? 1 : 0;
        ec[6] = (is_disc && pe.called_by >= 0) ? (static_cast<i32>(pe.called_by) + 1) : 0;
        ec[7] = (is_meld && pe.called_tile >= 0)
            ? (static_cast<i32>(ps.canon_tile[pe.called_tile]) + 1)
            : 0;
        ec[8] = (is_meld && pe.source >= 0) ? (static_cast<i32>(pe.source) + 1) : 0;
        ec[9] = is_meld ? (static_cast<i32>(pe.aka_src) + 1) : 0;
        ec[10] = is_disc ? (mahcu::clamp_int(static_cast<int>(pe.disc_idx), 0, 87) + 1) : 0;
        ec[11] = (!is_ind && riichi_pos[pe.author] >= 0 && riichi_pos[pe.author] < pos) ? 1 : 0;

        dst.event_scalar[pos] = bf16_pre(static_cast<float>(E - 1 - pos) / 128.0F);

        i32* re = sc_ws.rel_attr[kEpsFixed + pos];
        re[0] = static_cast<i32>(ps.canon_tile[pe.tile]) + 1;
        re[1] = is_ind ? 0 : (static_cast<i32>(pe.author) + 1);
        re[2] = pos + 1;
        re[3] = is_ind ? 0 : (static_cast<i32>(riichi_pos[pe.author]) + 1);
        re[4] = is_ind ? 0 : (static_cast<i32>(last_disc_pos[pe.author]) + 1);
        re[5] = static_cast<i32>(pe.link_pos) + 1;
        re[6] = 0;
        re[7] = 0;
        re[8] = 0;
    }
    if (E_stored < dst.max_ev) {
        std::memset(
            dst.event_cat + static_cast<std::size_t>(E_stored) * kEpsEventCatW,
            0,
            static_cast<std::size_t>(dst.max_ev - E_stored) * kEpsEventCatW * sizeof(i32)
        );
        std::memset(
            dst.event_scalar + static_cast<std::size_t>(E_stored),
            0,
            static_cast<std::size_t>(dst.max_ev - E_stored) * sizeof(float)
        );
    }

    // Emit compact int16[S, 9] rel_attr directly (33.6x smaller, skips O(S^2) matrix build on CPU)
    // OR materialize full 7-nibble pairwise relation bias matrix [S, S, 2] for legacy callers.
    const int valid_seq = kEpsFixed + E_stored;
    if (dst.emit_rel_attr_only && dst.rel_attr != nullptr) {
        const int s_lim = std::min(valid_seq, dst.rel_stride);
        for (int q = 0; q < s_lim; ++q) {
            const i32* src_row = sc_ws.rel_attr[q];
            i16* dst_row = dst.rel_attr + static_cast<std::size_t>(q) * kEpsRelAttrW;
            for (int c = 0; c < kEpsRelAttrW; ++c) {
                dst_row[c] = static_cast<i16>(src_row[c]);
            }
        }
        if (s_lim < dst.rel_stride) {
            std::memset(
                dst.rel_attr + static_cast<std::size_t>(s_lim) * kEpsRelAttrW,
                0,
                static_cast<std::size_t>(dst.rel_stride - s_lim) * kEpsRelAttrW * sizeof(i16)
            );
        }
    } else if (dst.rel_codes != nullptr) {
        build_rel_codes_matrix(sc_ws.rel_attr, valid_seq, dst.rel_stride, dst.rel_codes);
    }

    // Step 2: Legal action enumeration (exact TurnActionGenerator / ResponseActionGenerator order)
    int n_act = 0;
    int n_trans = 0;
    bool has_ron = false;
    auto add_legal = [&](u8 kind, int tile, u8 sel, int base_tile, int mahcu_id) noexcept {
        if (n_act >= kEpsMaxActions) {
            return;
        }
        LegalAct la{};
        la.kind = kind;
        la.tile = static_cast<i8>(tile);
        la.sel = sel;
        la.base_tile = static_cast<i8>(base_tile);
        la.role = eps_role_of_kind(kind);
        la.rep = static_cast<u8>(n_act);
        la.base_act = -1;
        la.t_cnt = 0U;
        la.t_first = 0U;
        la.mahcu_id = static_cast<i16>(mahcu_id);
        sc_ws.legal[n_act++] = la;
    };

    const u32 m0 = ps.em0;
    const u32 m1 = ps.em1;
    const u32 m2 = ps.em2;
    const int draw_t37 = static_cast<int>(ps.last_draw_t37);
    const int draw_f = (draw_t37 >= 0) ? mahcu::to_tile_type(draw_t37) : -1;
    const bool draw_aka = (draw_t37 >= 34);

    if (ps.decision_kind == 0U) {
        if (mask_bit(m0, m1, m2, mahcu::kActionTsumo)) {
            add_legal(7U, -1, 0U, -1, mahcu::kActionTsumo);
        }
        if (ps.self_riichi != 0U) {
            for (int f = 0; f < 34; ++f) {
                if (mask_bit(m0, m1, m2, mahcu::kTileTypesWithRed + f)) {
                    add_legal(4U, f, 0U, f, mahcu::kTileTypesWithRed + f);
                }
            }
            if (mask_bit(m0, m1, m2, mahcu::kActionTsumogiri) && draw_f >= 0) {
                add_legal(0U, draw_f, draw_aka ? 4U : 3U, draw_f, mahcu::kActionTsumogiri);
            }
        } else {
            for (int f = 0; f < 34; ++f) {
                if (mask_bit(m0, m1, m2, mahcu::kTileTypesWithRed + f) && ps.hand[f] == 4U) {
                    add_legal(4U, f, 0U, f, mahcu::kTileTypesWithRed + f);
                }
            }
            for (int mi = 0; mi < static_cast<int>(ps.meld_cnt); ++mi) {
                if (ps.meld_kind[mi] == 1U) {
                    const int f = static_cast<int>(ps.meld_base[mi]);
                    if (mask_bit(m0, m1, m2, mahcu::kTileTypesWithRed + f)) {
                        add_legal(5U, f, 0U, f, mahcu::kTileTypesWithRed + f);
                    }
                }
            }
            if (mask_bit(m0, m1, m2, mahcu::kActionRiichi)) {
                for (int f = 0; f < 34; ++f) {
                    if (ps.hand[f] == 0U) {
                        continue;
                    }
                    const int sh = shanten_inc_1tile_cpu(
                        tables,
                        self_sb,
                        f,
                        static_cast<int>(ps.hand[f]),
                        -1,
                        self_len_div3
                    );
                    if (sh != 0) {
                        continue;
                    }
                    const int s5 = suit_of_five(f);
                    const bool is_draw = (f == draw_f);
                    const bool has_aka =
                        (s5 >= 0 && ((ps.hand_aka_mask >> static_cast<u32>(s5)) & 1U) != 0U);
                    const bool ted_aka = has_aka && (!is_draw || !draw_aka);
                    const int non_aka_cnt = static_cast<int>(ps.hand[f]) - (has_aka ? 1 : 0);
                    const bool ted_non =
                        (non_aka_cnt > 0) && (!is_draw || draw_aka || non_aka_cnt >= 2);
                    if (ted_aka) {
                        add_legal(6U, f, 2U, f, mahcu::kActionRiichiDiscardFirst + 34 + s5);
                    }
                    if (ted_non) {
                        add_legal(6U, f, 1U, f, mahcu::kActionRiichiDiscardFirst + f);
                    }
                    if (is_draw && mask_bit(m0, m1, m2, mahcu::kActionTsumogiri)) {
                        add_legal(6U, f, draw_aka ? 4U : 3U, f, mahcu::kActionRiichiTsumogiri);
                    }
                }
            }
            for (int f = 0; f < 34; ++f) {
                if (ps.hand[f] == 0U) {
                    continue;
                }
                const int s5 = suit_of_five(f);
                if (s5 >= 0 && mask_bit(m0, m1, m2, 34 + s5)) {
                    add_legal(0U, f, 2U, f, 34 + s5);
                }
                if (mask_bit(m0, m1, m2, f)) {
                    add_legal(0U, f, 1U, f, f);
                }
                if (f == draw_f && mask_bit(m0, m1, m2, mahcu::kActionTsumogiri)) {
                    add_legal(0U, f, draw_aka ? 4U : 3U, f, mahcu::kActionTsumogiri);
                }
            }
            if (mask_bit(m0, m1, m2, mahcu::kActionKyuushu)) {
                add_legal(10U, -1, 0U, -1, mahcu::kActionKyuushu);
            }
        }
    } else if (ps.decision_kind == 3U) {
        for (int f = 0; f < 34; ++f) {
            const int s5 = suit_of_five(f);
            if (s5 >= 0 && mask_bit(m0, m1, m2, 34 + s5)) {
                add_legal(0U, f, 2U, f, 34 + s5);
            }
            if (mask_bit(m0, m1, m2, f)) {
                add_legal(0U, f, 1U, f, f);
            }
        }
    } else {
        const int tgt = static_cast<int>(ps.last_ev_tile);
        if (mask_bit(m0, m1, m2, mahcu::kActionRon)) {
            add_legal(8U, -1, 0U, -1, mahcu::kActionRon);
            has_ron = true;
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionPonRed)) {
            add_legal(2U, tgt, 2U, tgt, mahcu::kActionPonRed);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionPon)) {
            add_legal(2U, tgt, 1U, tgt, mahcu::kActionPon);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionOpenKan)) {
            add_legal(3U, tgt, 0U, tgt, mahcu::kActionOpenKan);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionChiRRed)) {
            add_legal(1U, tgt - 2, 2U, tgt - 2, mahcu::kActionChiRRed);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionChiR)) {
            add_legal(1U, tgt - 2, 1U, tgt - 2, mahcu::kActionChiR);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionChiMRed)) {
            add_legal(1U, tgt - 1, 2U, tgt - 1, mahcu::kActionChiMRed);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionChiM)) {
            add_legal(1U, tgt - 1, 1U, tgt - 1, mahcu::kActionChiM);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionChiLRed)) {
            add_legal(1U, tgt, 2U, tgt, mahcu::kActionChiLRed);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionChiL)) {
            add_legal(1U, tgt, 1U, tgt, mahcu::kActionChiL);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionPass)) {
            add_legal(9U, -1, 0U, -1, mahcu::kActionPass);
        }
    }

    if (n_act <= 1 && !force_encode_trivial) {
        const int sa =
            (n_act == 1) ? static_cast<int>(sc_ws.legal[0].mahcu_id) : mahcu::kActionPass;
        stats.is_trivial = true;
        stats.quick_action = sa;
        return stats;
    }
    if (n_act == 0) {
        add_legal(9U, -1, 0U, -1, mahcu::kActionPass);
    }

    // Twins representative & base_act linking
    int pass_idx = -1;
    for (int i = 0; i < n_act; ++i) {
        if (sc_ws.legal[i].kind == 9U) {
            pass_idx = i;
        }
    }
    const bool is_resp = (ps.decision_kind == 1U || ps.decision_kind == 2U);
    for (int i = 0; i < n_act; ++i) {
        LegalAct& li = sc_ws.legal[i];
        const bool disc_i = (li.kind == 0U || li.kind == 6U);
        const bool red_i = (li.sel == 2U || li.sel == 4U);
        li.rep = static_cast<u8>(i);
        if (disc_i) {
            for (int j = 0; j < i; ++j) {
                const LegalAct& lj = sc_ws.legal[j];
                const bool red_j = (lj.sel == 2U || lj.sel == 4U);
                if (lj.kind == li.kind && lj.tile == li.tile && red_j == red_i) {
                    li.rep = static_cast<u8>(j);
                    break;
                }
            }
        }
        if (li.kind == 6U) {
            if (static_cast<int>(li.rep) == i) {
                for (int k = 0; k < 6; ++k) {
                    sc_ws.riichi_delta[i][k] = 0.0F;
                }
            }
            for (int j = 0; j < n_act; ++j) {
                if (sc_ws.legal[j].kind == 0U && sc_ws.legal[j].tile == li.tile &&
                    sc_ws.legal[j].sel == li.sel) {
                    li.base_act = static_cast<i8>(j);
                    break;
                }
            }
        } else if (is_resp && li.kind != 9U) {
            li.base_act = static_cast<i8>(pass_idx);
        }
    }

    // Expand transitions (CHI/PON expand PostCallDiscards with kuikae exclusion)
    for (int i = 0; i < n_act; ++i) {
        LegalAct& li = sc_ws.legal[i];
        if (static_cast<int>(li.rep) != i) {
            li.t_first = sc_ws.legal[li.rep].t_first;
            li.t_cnt = 0U;
            continue;
        }
        li.t_first = static_cast<u8>(n_trans);
        if (li.kind == 1U || li.kind == 2U) {
            const int called = static_cast<int>(ps.last_ev_tile);
            const int base = static_cast<int>(li.base_tile);
            const int suji = (li.kind == 1U)
                ? ((called == base) ? (base + 3) : ((called == base + 2) ? (base - 1) : -1))
                : -1;
            const bool suji_ok = (suji >= 0 && suji < 27 && (suji / 9) == (base / 9));

            u8 ch_tmp[34];
            std::memcpy(ch_tmp, ps.hand, 34U);
            u8 cred = ps.hand_aka_mask;
            const bool uses_aka = (li.sel == 2U);
            if (li.kind == 1U) {
                for (int k = 0; k < 3; ++k) {
                    const int f = base + k;
                    if (f == called) {
                        continue;
                    }
                    const int s5 = suit_of_five(f);
                    if (s5 >= 0 && ((cred >> static_cast<u32>(s5)) & 1U) != 0U) {
                        if (uses_aka || ch_tmp[f] <= 1U) {
                            cred &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
                        }
                    }
                    if (ch_tmp[f] > 0U) {
                        --ch_tmp[f];
                    }
                }
            } else {
                const int s5 = suit_of_five(called);
                if (s5 >= 0 && ((cred >> static_cast<u32>(s5)) & 1U) != 0U) {
                    if (uses_aka || static_cast<int>(ch_tmp[called]) - 1 < 2) {
                        cred &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
                    }
                }
                ch_tmp[called] = (ch_tmp[called] >= 2U) ? static_cast<u8>(ch_tmp[called] - 2U) : 0U;
            }
            int emitted = 0;
            for (int f = 0; f < 34 && emitted < 11 && n_trans < kEpsMaxTrans; ++f) {
                if (f == called || (suji_ok && f == suji)) {
                    continue;
                }
                if (ch_tmp[f] == 0U) {
                    continue;
                }
                const int s5 = suit_of_five(f);
                const bool hr = (s5 >= 0 && ((cred >> static_cast<u32>(s5)) & 1U) != 0U);
                if (hr && emitted < 11 && n_trans < kEpsMaxTrans) {
                    sc_ws.tdesc[n_trans++] = {static_cast<u8>(i), static_cast<i8>(f), 2U};
                    ++emitted;
                }
                if (static_cast<int>(ch_tmp[f]) > (hr ? 1 : 0) && emitted < 11 &&
                    n_trans < kEpsMaxTrans) {
                    sc_ws.tdesc[n_trans++] = {static_cast<u8>(i), static_cast<i8>(f), 1U};
                    ++emitted;
                }
            }
            li.t_cnt = static_cast<u8>(emitted);
        } else if (n_trans < kEpsMaxTrans) {
            sc_ws.tdesc[n_trans++] = {static_cast<u8>(i), -1, 0U};
            li.t_cnt = 1U;
        }
    }

    if (n_trans > dst.max_tr || n_act > dst.max_act) {
        stats.overflow = true;
    }
    const int n_trans_stored = std::min(n_trans, dst.max_tr);
    const int n_act_stored = std::min(n_act, dst.max_act);
    stats.n_trans = n_trans_stored;
    stats.n_actions = n_act_stored;

    i8 dora_i8[34];
    for (int f = 0; f < 34; ++f) {
        dora_i8[f] = static_cast<i8>(ps.dora_mult[f]);
    }

    // Evaluate WinFacts once if TSUMO or RON is legal
    float win_exact[10] = {};
    i32 win_cat[4] = {};
    for (int i = 0; i < n_act; ++i) {
        if (sc_ws.legal[i].kind == 7U || sc_ws.legal[i].kind == 8U) {
            eps_eval_win_facts(ps, tables, dora_i8, sc_ws.legal[i].kind == 7U, win_exact, win_cat);
            break;
        }
    }

    if (n_trans == 0) {
        sc_ws.sh_min[0] = 0;
        sc_ws.live_uk[0] = 0U;
    }

    // Step 3: Transition feature encoding (ShapeAnalysis, hitWithin, WaitProjection, TRANSITION_CODE)
    int total_unseen = 0;
    for (int f = 0; f < 34; ++f) {
        total_unseen += static_cast<int>(ps.unseen[f]);
    }

    for (int ti = 0; ti < n_trans; ++ti) {
        const TransDesc td = sc_ws.tdesc[ti];
        const LegalAct& la = sc_ws.legal[td.act_idx];
        const u8 kind = la.kind;
        const bool is_call = (kind == 1U || kind == 2U);
        const bool is_discard = (kind == 0U || kind == 6U);
        const bool terminal = (kind == 7U || kind == 8U || kind == 10U);
        const bool declares = (kind == 6U);
        const int discarded = is_discard ? static_cast<int>(la.tile)
                                         : (is_call ? static_cast<int>(td.call_disc_tile) : -1);
        const bool disc_red =
            is_discard ? (la.sel == 2U || la.sel == 4U) : (td.call_disc_sel == 2U);

        u8 h34[34];
        std::memcpy(h34, ps.hand, 34U);
        u8 red_mask = ps.hand_aka_mask;
        const bool uses_aka = (la.sel == 2U || la.sel == 4U);
        const bool is_kan = (kind >= 3U && kind <= 5U);
        u8 consumed_red = 0U;
        auto sub_tile = [&](int f, int cnt) noexcept {
            if (f < 0 || f >= 34 || cnt <= 0) {
                return;
            }
            const int cur = static_cast<int>(h34[f]);
            const int s5 = suit_of_five(f);
            if (s5 >= 0 && ((red_mask >> static_cast<u32>(s5)) & 1U) != 0U) {
                if (uses_aka || cnt > (cur - 1) || is_kan) {
                    consumed_red |= static_cast<u8>(1U << static_cast<u32>(s5));
                    red_mask &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
                }
            }
            h34[f] = static_cast<u8>((cur > cnt) ? (cur - cnt) : 0);
        };
        if (kind == 1U) {
            const int base = static_cast<int>(la.base_tile);
            const int called = static_cast<int>(ps.last_ev_tile);
            for (int k = 0; k < 3; ++k) {
                if (base + k != called) {
                    sub_tile(base + k, 1);
                }
            }
        } else if (kind == 2U) {
            sub_tile(static_cast<int>(la.tile), 2);
        } else if (kind == 3U) {
            sub_tile(static_cast<int>(la.tile), 3);
        } else if (kind == 4U) {
            sub_tile(static_cast<int>(la.tile), 4);
        } else if (kind == 5U || is_discard) {
            sub_tile(static_cast<int>(la.tile), 1);
        }

        if (is_call && discarded >= 0) {
            const int cur = static_cast<int>(h34[discarded]);
            const int s5 = suit_of_five(discarded);
            if (s5 >= 0 && ((red_mask >> static_cast<u32>(s5)) & 1U) != 0U) {
                if (disc_red || cur == 1) {
                    red_mask &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
                }
            }
            h34[discarded] = static_cast<u8>((cur > 0) ? (cur - 1) : 0);
        }

        // Post-transition melds + fixed counts + owned_red + menzen
        const int n_melds_after = static_cast<int>(ps.meld_cnt);
        u8 fixed34[34] = {};
        u16 tr_melds[4];
        u8 owned_red = red_mask;
        bool menzen = true;
        int kk_slot = -1;
        if (kind == 5U) {
            for (int i = 0; i < n_melds_after; ++i) {
                if (ps.meld_kind[i] == 1U && ps.meld_base[i] == static_cast<u8>(la.tile)) {
                    kk_slot = i;
                    break;
                }
            }
        }
        const bool add_new_meld = (kind >= 1U && kind <= 4U) && (n_melds_after < 4);
        const int total_m = n_melds_after + (add_new_meld ? 1 : 0);
        for (int i = 0; i < 4; ++i) {
            if (i >= total_m) {
                tr_melds[i] = mahcu::kEmptyMeld;
                continue;
            }
            u8 mk = 0U;
            u8 mb = 0U;
            u8 mc = 0U;
            u8 ma = 0U;
            i8 ms = -1;
            if (i < n_melds_after) {
                mk = ps.meld_kind[i];
                mb = ps.meld_base[i];
                mc = ps.meld_called[i];
                ms = ps.meld_src[i];
                ma = ps.meld_aka_src[i];
                if (i == kk_slot) {
                    mk = 4U;
                    if (consumed_red != 0U) {
                        ma = 3U;
                    }
                }
            } else {
                mk = static_cast<u8>(kind - 1U);
                mb = static_cast<u8>((kind == 1U) ? la.base_tile : la.tile);
                mc = (kind == 4U) ? mb : static_cast<u8>(ps.last_ev_tile);
                ms = (kind == 4U) ? static_cast<i8>(-1) : ps.last_ev_seat;
                const bool call_r = (kind <= 3U) && (ps.last_ev_aka != 0U);
                ma = call_r ? 1U : ((consumed_red != 0U) ? 2U : 0U);
            }
            tr_melds[i] = eps_meld_to_mahcu(mk, mb, mc, ms, ma);
            if (mk != 3U) {
                menzen = false;
            }
            if (ma > 0U && mb < 27U) {
                owned_red |= static_cast<u8>(1U << static_cast<u32>(mb / 9U));
            }
            if (mk == 0U) {
                ++fixed34[mb];
                ++fixed34[mb + 1];
                ++fixed34[mb + 2];
            } else {
                fixed34[mb] = static_cast<u8>(fixed34[mb] + ((mk == 1U) ? 3U : 4U));
            }
        }

        int dora_cnt = std::popcount(static_cast<u32>(owned_red));
        for (int f = 0; f < 34; ++f) {
            const int cf = static_cast<int>(h34[f]) + static_cast<int>(fixed34[f]);
            dora_cnt += cf * static_cast<int>(ps.dora_mult[f]);
        }

        // Exact ShapeAnalysis using incremental 1-tile shanten base (4x faster, integer bit-exact!)
        ShantenBaseCpu tr_sb{};
        const int tr_len_div3 = 4 - total_m;
        init_shanten_base_cpu(tables, h34, tr_len_div3, tr_sb);
        const int min_sh = tr_sb.full.min_sh;
        const int std_sh = tr_sb.full.std_sh;
        const int chii_sh = tr_sb.full.chii_sh;
        const int koku_sh = tr_sb.full.koku_sh;

        u64 ukeire_mask = 0ULL;
        u64 waits_mask = 0ULL;
        int live_uk = 0;
        int live_waits = 0;
        if (!terminal) {
            for (int f = 0; f < 34; ++f) {
                const int cf = static_cast<int>(h34[f]) + static_cast<int>(fixed34[f]);
                if (cf >= 4) {
                    continue;
                }
                const int nsh = shanten_inc_1tile_cpu(
                    tables,
                    tr_sb,
                    f,
                    static_cast<int>(h34[f]),
                    1,
                    tr_len_div3
                );
                if (nsh < min_sh) {
                    ukeire_mask |= (1ULL << static_cast<u32>(f));
                    live_uk += static_cast<int>(ps.unseen[f]);
                    if (min_sh == 0 && nsh == -1) {
                        waits_mask |= (1ULL << static_cast<u32>(f));
                        live_waits += static_cast<int>(ps.unseen[f]);
                    }
                }
            }
        }
        sc_ws.sh_min[ti] = static_cast<i8>(mahcu::clamp_int(min_sh, 0, 9));
        sc_ws.live_uk[ti] = static_cast<u8>(mahcu::clamp_int(live_uk, 0, 136));

        // Exact FP64 hitWithin(1, 2, 3)
        float hit1 = 0.0F;
        float hit2 = 0.0F;
        float hit3 = 0.0F;
        if (!terminal && live_uk > 0 && total_unseen > 0) {
            double miss = 1.0;
            bool sure = false;
            for (int stp = 0; stp < 3; ++stp) {
                float hv = 0.0F;
                if (sure) {
                    hv = 1.0F;
                } else if (stp >= total_unseen) {
                    hv = static_cast<float>(1.0 - miss);
                } else {
                    const int rem = total_unseen - live_uk - stp;
                    if (rem <= 0) {
                        sure = true;
                        hv = 1.0F;
                    } else {
                        miss *= static_cast<double>(rem) / static_cast<double>(total_unseen - stp);
                        hv = static_cast<float>(1.0 - miss);
                    }
                }
                if (stp == 0) {
                    hit1 = hv;
                } else if (stp == 1) {
                    hit2 = hv;
                } else {
                    hit3 = hv;
                }
            }
        }

        const u64 riv_after =
            ps.own_river_mask | ((discarded >= 0) ? (1ULL << static_cast<u32>(discarded)) : 0ULL);
        const bool passed = (ps.temp_furiten != 0U) || (has_ron && kind != 8U);
        int furiten = 0;
        if (!terminal) {
            if ((waits_mask & riv_after) != 0ULL) {
                furiten = 1;
            } else if (discarded >= 0) {
                furiten = (ps.self_riichi != 0U && ps.temp_furiten != 0U) ? 3 : 0;
            } else {
                furiten = passed ? ((ps.self_riichi != 0U) ? 3 : 2) : 0;
            }
        }
        const bool ron_blocked = (furiten == 1 || furiten == 3);
        const int trans_riichi = declares ? ((ps.self_discards == 0U && ps.call_made == 0U) ? 2 : 1)
                                          : static_cast<int>(ps.self_riichi);
        const int stance = (trans_riichi != 0) ? 1 : 0;

        // WaitProjection + wait_class + live_dama_plain_yaku
        double rw_s = 0.0;
        double re_s = 0.0;
        double ru_s = 0.0;
        double rp_s = 0.0;
        double tw_s = 0.0;
        double te_s = 0.0;
        double tu_s = 0.0;
        double tp_s = 0.0;
        double rw_d = 0.0;
        double re_d = 0.0;
        double ru_d = 0.0;
        double rp_d = 0.0;
        double tw_d = 0.0;
        double te_d = 0.0;
        double tu_d = 0.0;
        double tp_d = 0.0;
        int live_dama_ron = 0;
        int live_dama_tsumo = 0;
        u8 wait_cls[34] = {};

        if (waits_mask != 0ULL) {
            i8 tr_h37[37];
            hand34_to_h37_with_red(h34, red_mask, tr_h37);
            const int seat_wind = (4 - static_cast<int>(ps.rel_dealer)) & 3;
            const int prev_wind = static_cast<int>(ps.round_wind);
            u64 wm = waits_mask;
            while (wm != 0ULL) {
                const int f = std::countr_zero(wm);
                wm &= (wm - 1ULL);
                const int s5 = suit_of_five(f);
                const int aka_cp =
                    (s5 >= 0 && ((ps.unseen_aka_mask >> static_cast<u32>(s5)) & 1U) != 0U) ? 1 : 0;
                const int pln_cp = static_cast<int>(ps.unseen[f]) - aka_cp;

                const mahcu::YakuValue y_ron = mahcu::yaku_evaluate(
                    tables,
                    tr_h37,
                    tr_melds,
                    total_m,
                    f,
                    false,
                    true,
                    prev_wind,
                    seat_wind,
                    dora_i8,
                    true,
                    nullptr,
                    false
                );
                const mahcu::YakuValue y_tsu = mahcu::yaku_evaluate(
                    tables,
                    tr_h37,
                    tr_melds,
                    total_m,
                    f,
                    false,
                    false,
                    prev_wind,
                    seat_wind,
                    dora_i8,
                    true,
                    nullptr,
                    false
                );

                auto score_of = [&](const mahcu::YakuValue& yv,
                                    int st_riichi,
                                    int add_aka,
                                    int& out_han) noexcept -> int {
                    if (yv.has_yaku && yv.fu == 0) {
                        out_han = 0;
                        return 8000 * yv.fan;
                    }
                    const bool ok = yv.has_yaku || (st_riichi > 0 && menzen);
                    if (!ok) {
                        out_han = 0;
                        return 0;
                    }
                    const int h = yv.fan + (menzen ? st_riichi : 0) + add_aka;
                    out_han = h;
                    return eps_normal_base(h, yv.fu);
                };

                int h_d_ron = 0;
                int h_d_tsu = 0;
                int h_s_ron = 0;
                int h_s_tsu = 0;
                int h_tmp = 0;
                const int b_d_ron_p = score_of(y_ron, 0, 0, h_d_ron);
                const int b_d_tsu_p = score_of(y_tsu, 0, 0, h_d_tsu);
                if (b_d_ron_p > 0) {
                    live_dama_ron += static_cast<int>(ps.unseen[f]);
                }
                if (b_d_tsu_p > 0) {
                    live_dama_tsumo += static_cast<int>(ps.unseen[f]);
                }

                const int b_s_ron_p = (stance != 0) ? score_of(y_ron, trans_riichi, 0, h_s_ron)
                                                    : (h_s_ron = h_d_ron, b_d_ron_p);
                const int b_s_tsu_p = (stance != 0) ? score_of(y_tsu, trans_riichi, 0, h_s_tsu)
                                                    : (h_s_tsu = h_d_tsu, b_d_tsu_p);

                const int wc = (b_s_ron_p > 0)
                    ? ((h_s_ron == 0 || h_s_ron >= 6) ? 4 : ((h_s_ron >= 3) ? 3 : 2))
                    : ((b_s_tsu_p > 0) ? 1 : 0);
                wait_cls[f] = static_cast<u8>(wc);

                if (pln_cp > 0) {
                    eps_accum_wait_outcome(
                        ps,
                        b_s_ron_p,
                        false,
                        declares,
                        pln_cp,
                        rw_s,
                        re_s,
                        ru_s,
                        rp_s
                    );
                    eps_accum_wait_outcome(
                        ps,
                        b_s_tsu_p,
                        true,
                        declares,
                        pln_cp,
                        tw_s,
                        te_s,
                        tu_s,
                        tp_s
                    );
                    if (declares) {
                        eps_accum_wait_outcome(
                            ps,
                            b_d_ron_p,
                            false,
                            false,
                            pln_cp,
                            rw_d,
                            re_d,
                            ru_d,
                            rp_d
                        );
                        eps_accum_wait_outcome(
                            ps,
                            b_d_tsu_p,
                            true,
                            false,
                            pln_cp,
                            tw_d,
                            te_d,
                            tu_d,
                            tp_d
                        );
                    }
                }
                if (aka_cp > 0) {
                    const int b_s_ron_a = score_of(y_ron, stance != 0 ? trans_riichi : 0, 1, h_tmp);
                    const int b_s_tsu_a = score_of(y_tsu, stance != 0 ? trans_riichi : 0, 1, h_tmp);
                    eps_accum_wait_outcome(
                        ps,
                        b_s_ron_a,
                        false,
                        declares,
                        aka_cp,
                        rw_s,
                        re_s,
                        ru_s,
                        rp_s
                    );
                    eps_accum_wait_outcome(
                        ps,
                        b_s_tsu_a,
                        true,
                        declares,
                        aka_cp,
                        tw_s,
                        te_s,
                        tu_s,
                        tp_s
                    );
                    if (declares) {
                        const int b_d_ron_a = score_of(y_ron, 0, 1, h_tmp);
                        const int b_d_tsu_a = score_of(y_tsu, 0, 1, h_tmp);
                        eps_accum_wait_outcome(
                            ps,
                            b_d_ron_a,
                            false,
                            false,
                            aka_cp,
                            rw_d,
                            re_d,
                            ru_d,
                            rp_d
                        );
                        eps_accum_wait_outcome(
                            ps,
                            b_d_tsu_a,
                            true,
                            false,
                            aka_cp,
                            tw_d,
                            te_d,
                            tu_d,
                            tp_d
                        );
                    }
                }
            }
        }

        if (ti >= n_trans_stored) {
            continue;
        }

        float* de = dst.discard_exact + static_cast<std::size_t>(ti) * kEpsDiscardExactW;
        if (waits_mask == 0ULL) {
            for (int i = 0; i < 8; ++i) {
                de[i] = 0.0F;
            }
            if (declares) {
                for (int i = 0; i < 6; ++i) {
                    sc_ws.riichi_delta[td.act_idx][i] = 0.0F;
                }
            }
        } else {
            const float r_ends =
                (!ron_blocked && rw_s > 0.0) ? static_cast<float>(re_s / rw_s) : 0.0F;
            const float r_util =
                (!ron_blocked && rw_s > 0.0) ? static_cast<float>((ru_s / rw_s) / 3.0) : 0.0F;
            const float r_pts =
                (!ron_blocked && rw_s > 0.0) ? static_cast<float>((rp_s / rw_s) / 10000.0) : 0.0F;
            const float t_ends = (tw_s > 0.0) ? static_cast<float>(te_s / tw_s) : 0.0F;
            const float t_util = (tw_s > 0.0) ? static_cast<float>((tu_s / tw_s) / 3.0) : 0.0F;
            const float t_pts = (tw_s > 0.0) ? static_cast<float>((tp_s / tw_s) / 10000.0) : 0.0F;
            de[0] = 1.0F;
            de[1] = static_cast<float>(live_waits) / 16.0F;
            de[2] = r_ends;
            de[3] = r_util;
            de[4] = r_pts;
            de[5] = t_ends;
            de[6] = t_util;
            de[7] = t_pts;

            if (declares) {
                const float dr_ends =
                    (!ron_blocked && rw_d > 0.0) ? static_cast<float>(re_d / rw_d) : 0.0F;
                const float dr_util =
                    (!ron_blocked && rw_d > 0.0) ? static_cast<float>((ru_d / rw_d) / 3.0) : 0.0F;
                const float dr_pts = (!ron_blocked && rw_d > 0.0)
                    ? static_cast<float>((rp_d / rw_d) / 10000.0)
                    : 0.0F;
                const float dt_ends = (tw_d > 0.0) ? static_cast<float>(te_d / tw_d) : 0.0F;
                const float dt_util = (tw_d > 0.0) ? static_cast<float>((tu_d / tw_d) / 3.0) : 0.0F;
                const float dt_pts =
                    (tw_d > 0.0) ? static_cast<float>((tp_d / tw_d) / 10000.0) : 0.0F;
                sc_ws.riichi_delta[td.act_idx][0] = r_ends - dr_ends;
                sc_ws.riichi_delta[td.act_idx][1] = r_util - dr_util;
                sc_ws.riichi_delta[td.act_idx][2] = r_pts - dr_pts;
                sc_ws.riichi_delta[td.act_idx][3] = t_ends - dt_ends;
                sc_ws.riichi_delta[td.act_idx][4] = t_util - dt_util;
                sc_ws.riichi_delta[td.act_idx][5] = t_pts - dt_pts;
            }
        }

        i32* tc = dst.trans_cat + static_cast<std::size_t>(ti) * kEpsTransCatW;
        tc[0] = static_cast<i32>(kind) + 1;
        tc[1] = (la.tile >= 0) ? (static_cast<i32>(ps.canon_tile[la.tile]) + 1) : 0;
        tc[2] = static_cast<i32>(la.sel) + 1;
        tc[3] = (is_call && discarded >= 0) ? (static_cast<i32>(ps.canon_tile[discarded]) + 1) : 0;
        tc[4] = (is_call && disc_red) ? 1 : 0;
        tc[5] = menzen ? 1 : 0;
        tc[6] = terminal ? 0 : mahcu::clamp_int(min_sh + 1, 0, 7);
        tc[7] = terminal ? 0 : mahcu::clamp_int(std_sh + 1, 0, 9);
        tc[8] = (terminal || total_m > 0) ? 0 : mahcu::clamp_int(chii_sh + 1, 0, 7);
        tc[9] = (terminal || total_m > 0) ? 0 : mahcu::clamp_int(koku_sh + 1, 0, 14);
        tc[10] = mahcu::clamp_int(std::popcount(ukeire_mask), 0, 34);
        tc[11] = mahcu::clamp_int(std::popcount(waits_mask), 0, 13);
        tc[12] = terminal ? 0 : furiten;
        tc[13] = mahcu::clamp_int(dora_cnt, 0, 23);
        if (kind == 7U || kind == 8U) {
            tc[14] = win_cat[0];
            tc[15] = win_cat[1];
            tc[16] = win_cat[2];
            tc[17] = win_cat[3];
        } else {
            tc[14] = 0;
            tc[15] = 0;
            tc[16] = 0;
            tc[17] = 0;
        }

        float* ts = dst.trans_scalar + static_cast<std::size_t>(ti) * kEpsTransScalarW;
        if (terminal) {
            for (int i = 0; i < 6; ++i) {
                ts[i] = 0.0F;
            }
        } else {
            ts[0] = bf16_pre(static_cast<float>(live_uk) / 34.0F);
            ts[1] = bf16_pre(hit1);
            ts[2] = bf16_pre(hit2);
            ts[3] = bf16_pre(hit3);
            ts[4] = bf16_pre(static_cast<float>(live_dama_ron) / 16.0F);
            ts[5] = bf16_pre(static_cast<float>(live_dama_tsumo) / 16.0F);
        }

        i32* tcd = dst.trans_code + static_cast<std::size_t>(ti) * kEpsFixed;
        tcd[0] = 0;
        const int src_seat =
            ((kind >= 1U && kind <= 3U) || kind == 8U) ? static_cast<int>(ps.last_ev_seat) : -1;
        for (int r = 0; r < 4; ++r) {
            tcd[1 + r] = 1 + 2 * r + ((r == src_seat) ? 1 : 0);
        }
        for (int c = 0; c < 34; ++c) {
            const int p = static_cast<int>(ps.phys_tile[c]);
            const int cp = mahcu::clamp_int(static_cast<int>(h34[p]), 0, 4);
            const int uk = (((ukeire_mask >> static_cast<u32>(p)) & 1ULL) != 0ULL) ? 1 : 0;
            const int wc = (((waits_mask >> static_cast<u32>(p)) & 1ULL) != 0ULL)
                ? static_cast<int>(wait_cls[p])
                : 0;
            const int is_d = (p == discarded) ? 1 : 0;
            tcd[5 + c] = 9 + (((cp * 2 + uk) * 5 + wc) * 2 + is_d);
        }
    }

    if (n_trans_stored < dst.max_tr) {
        const std::size_t rem_t = static_cast<std::size_t>(dst.max_tr - n_trans_stored);
        const std::size_t off_t = static_cast<std::size_t>(n_trans_stored);
        std::memset(dst.trans_cat + off_t * kEpsTransCatW, 0, rem_t * kEpsTransCatW * sizeof(i32));
        std::memset(
            dst.trans_scalar + off_t * kEpsTransScalarW,
            0,
            rem_t * kEpsTransScalarW * sizeof(float)
        );
        std::memset(dst.trans_code + off_t * kEpsFixed, 0, rem_t * kEpsFixed * sizeof(i32));
        std::memset(
            dst.discard_exact + off_t * kEpsDiscardExactW,
            0,
            rem_t * kEpsDiscardExactW * sizeof(float)
        );
    }

    // Step 4: ACTION_COLUMN, ACTION_EXACT, cand_mahcu_actions, and exact FP64 RulePrior
    int n_disc = 0;
    int n_call = 0;
    double q_max = -1.0e30;
    for (int ai = 0; ai < n_act; ++ai) {
        const LegalAct& la = sc_ws.legal[ai];
        if (ai < n_act_stored) {
            i32* col = dst.action_col + static_cast<std::size_t>(ai) * kEpsActionColW;
            const int tf = std::min(static_cast<int>(la.t_first), std::max(0, n_trans_stored - 1));
            const int tc_lim =
                std::min(static_cast<int>(la.t_cnt), std::max(0, n_trans_stored - tf));
            col[0] = 0;
            col[1] = static_cast<i32>(tf);
            col[2] = static_cast<i32>(tc_lim);
            col[3] = static_cast<i32>(la.role);
            col[4] =
                (static_cast<int>(la.base_act) < n_act_stored) ? static_cast<i32>(la.base_act) : -1;
            col[5] = std::min(static_cast<int>(la.rep), std::max(0, n_act_stored - 1));
            dst.cand_mahcu_actions[ai] = static_cast<i32>(la.mahcu_id);

            float* ae = dst.action_exact + static_cast<std::size_t>(ai) * kEpsActionExactW;
            if (la.kind == 7U || la.kind == 8U) {
                for (int k = 0; k < 10; ++k) {
                    ae[k] = win_exact[k];
                }
            } else if (la.kind == 6U) {
                const int rep = static_cast<int>(la.rep);
                for (int k = 0; k < 6; ++k) {
                    ae[k] = sc_ws.riichi_delta[rep][k];
                }
                for (int k = 6; k < 10; ++k) {
                    ae[k] = 0.0F;
                }
            } else {
                for (int k = 0; k < 10; ++k) {
                    ae[k] = 0.0F;
                }
            }
        }
        if (la.kind == 0U || la.kind == 6U) {
            ++n_disc;
            const int ft =
                std::min(static_cast<int>(sc_ws.legal[la.rep].t_first), std::max(0, n_trans - 1));
            const float sh_f = eps_unnorm_sh(static_cast<int>(sc_ws.sh_min[ft]));
            const float uk_f = eps_unnorm_uk(static_cast<int>(sc_ws.live_uk[ft]));
            const double q = -4.0 * static_cast<double>(sh_f) + 0.05 * static_cast<double>(uk_f);
            if (q > q_max) {
                q_max = q;
            }
        } else if (la.kind == 1U || la.kind == 2U) {
            ++n_call;
        }
    }

    double exp_disc_sum = 0.0;
    if (n_disc >= 2) {
        for (int ai = 0; ai < n_act; ++ai) {
            const LegalAct& la = sc_ws.legal[ai];
            if (la.kind == 0U || la.kind == 6U) {
                const int ft = std::min(
                    static_cast<int>(sc_ws.legal[la.rep].t_first),
                    std::max(0, n_trans - 1)
                );
                const float sh_f = eps_unnorm_sh(static_cast<int>(sc_ws.sh_min[ft]));
                const float uk_f = eps_unnorm_uk(static_cast<int>(sc_ws.live_uk[ft]));
                const double q =
                    -4.0 * static_cast<double>(sh_f) + 0.05 * static_cast<double>(uk_f);
                exp_disc_sum += std::exp(q - q_max);
            }
        }
    }
    const double norm = (n_disc >= 2)
        ? (q_max + std::log(exp_disc_sum + 1.0e-300) - std::log(static_cast<double>(n_disc)))
        : 0.0;
    const bool single_grp = (n_disc == n_act) || (n_call == n_act);
    const double disc_shift =
        (!single_grp && n_disc > 0) ? std::log(static_cast<double>(n_disc)) : 0.0;
    const double call_shift =
        (!single_grp && n_call > 0) ? std::log(static_cast<double>(n_call)) : 0.0;

    auto z_of = [&](int ai) noexcept -> double {
        const LegalAct& la = sc_ws.legal[ai];
        double z = 0.0;
        if (la.kind == 0U || la.kind == 6U) {
            if (n_disc >= 2) {
                const int ft = std::min(
                    static_cast<int>(sc_ws.legal[la.rep].t_first),
                    std::max(0, n_trans - 1)
                );
                const float sh_f = eps_unnorm_sh(static_cast<int>(sc_ws.sh_min[ft]));
                const float uk_f = eps_unnorm_uk(static_cast<int>(sc_ws.live_uk[ft]));
                const double q =
                    -4.0 * static_cast<double>(sh_f) + 0.05 * static_cast<double>(uk_f);
                z = q - norm;
            }
            z -= disc_shift;
        } else if (la.kind == 1U || la.kind == 2U) {
            z -= call_shift;
        }
        return z;
    };

    double z_max = -1.0e30;
    for (int ai = 0; ai < n_act; ++ai) {
        const double z = z_of(ai);
        if (z > z_max) {
            z_max = z;
        }
    }
    double w_sum = 0.0;
    for (int ai = 0; ai < n_act; ++ai) {
        w_sum += std::exp(z_of(ai) - z_max);
    }
    for (int ai = 0; ai < n_act_stored; ++ai) {
        const float p = static_cast<float>(std::exp(z_of(ai) - z_max) / w_sum);
        dst.prior[ai] = (p > FLT_MIN) ? p : FLT_MIN;
    }

    if (n_act_stored < dst.max_act) {
        const std::size_t rem_a = static_cast<std::size_t>(dst.max_act - n_act_stored);
        const std::size_t off_a = static_cast<std::size_t>(n_act_stored);
        std::memset(
            dst.action_col + off_a * kEpsActionColW,
            0,
            rem_a * kEpsActionColW * sizeof(i32)
        );
        std::memset(
            dst.action_exact + off_a * kEpsActionExactW,
            0,
            rem_a * kEpsActionExactW * sizeof(float)
        );
        std::memset(dst.prior + off_a, 0, rem_a * sizeof(float));
        std::fill_n(dst.cand_mahcu_actions + off_a, rem_a, -1);
    }

    return stats;
}

inline RowWritePointers make_batch_slot_ptrs(EpsilonBatchBuffers& out, int slot) noexcept {
    const std::size_t s = static_cast<std::size_t>(slot);
    const std::size_t E = static_cast<std::size_t>(out.max_ev);
    const std::size_t S = static_cast<std::size_t>(kEpsFixed + out.max_ev);
    const std::size_t T = static_cast<std::size_t>(out.max_tr);
    const std::size_t A = static_cast<std::size_t>(out.max_act);

    RowWritePointers p{};
    p.round_cat = out.round_cat.data() + s * kEpsRoundCatW;
    p.round_scalar = out.round_scalar.data() + s;
    p.seat_cat = out.seat_cat.data() + s * 4U * kEpsSeatCatW;
    p.seat_scalar = out.seat_scalar.data() + s * 4U * kEpsSeatScalarW;
    p.tile_cat = out.tile_cat.data() + s * 34U * kEpsTileCatW;
    p.event_cat = (E > 0U) ? (out.event_cat.data() + s * E * kEpsEventCatW) : nullptr;
    p.event_scalar = (E > 0U) ? (out.event_scalar.data() + s * E) : nullptr;
    p.emit_rel_attr_only = out.rel_attr_only;
    p.rel_codes = out.rel_attr_only ? nullptr : (out.rel_codes.data() + s * S * S * 2U);
    p.rel_attr = out.rel_attr_only ? (out.rel_attr.data() + s * S * kEpsRelAttrW) : nullptr;
    p.trans_cat = out.trans_cat.data() + s * T * kEpsTransCatW;
    p.trans_scalar = out.trans_scalar.data() + s * T * kEpsTransScalarW;
    p.trans_code = out.trans_code.data() + s * T * kEpsFixed;
    p.discard_exact = out.discard_exact.data() + s * T * kEpsDiscardExactW;
    p.action_col = out.action_col.data() + s * A * kEpsActionColW;
    p.action_exact = out.action_exact.data() + s * A * kEpsActionExactW;
    p.prior = out.prior.data() + s * A;
    p.cand_mahcu_actions = out.cand_mahcu_actions.data() + s * A;
    p.max_ev = out.max_ev;
    p.max_tr = out.max_tr;
    p.max_act = out.max_act;
    p.rel_stride = kEpsFixed + out.max_ev;
    return p;
}

}  // namespace detail

// Single-state encoder producing an exact compact `EpsilonSingleRow` for 1:1 CUDA parity tests.
// Returns true if the state requires NN inference, false if trivial bypass (`out.quick_action`).
inline bool encode_epsilon_single(
    const mahcu::State& state,
    const mahcu::Tables& tables,
    EpsilonSingleRow& out,
    bool force_encode_trivial = false
) {
    out = EpsilonSingleRow{};
    if (!force_encode_trivial) {
        int qa = -1;
        if (detail::check_trivial_fast(state, qa)) {
            out.is_trivial = true;
            out.quick_action = qa;
            return false;
        }
    }

    // Encode into scratch buffers with hard upper bounds, then shrink to exact compact sizes.
    EpsilonBatchBuffers tmp;
    tmp.resize(1, kEpsMaxEvents, kEpsMaxTrans, kEpsMaxActions);
    detail::ThreadScratch ws{};
    const detail::RowWritePointers ptrs = detail::make_batch_slot_ptrs(tmp, 0);
    const detail::EncodeStats st =
        detail::encode_state_into_row(state, tables, ptrs, ws, force_encode_trivial);

    out.n_events = st.n_events;
    out.n_trans = st.n_trans;
    out.n_actions = st.n_actions;
    out.is_trivial = st.is_trivial;
    out.quick_action = st.quick_action;
    out.overflow = st.overflow;
    if (st.is_trivial && !force_encode_trivial) {
        return false;
    }

    std::memcpy(out.round_cat.data(), tmp.round_cat.data(), kEpsRoundCatW * sizeof(std::int32_t));
    out.round_scalar = tmp.round_scalar[0];
    std::memcpy(out.seat_cat.data(), tmp.seat_cat.data(), 4U * kEpsSeatCatW * sizeof(std::int32_t));
    std::memcpy(
        out.seat_scalar.data(),
        tmp.seat_scalar.data(),
        4U * kEpsSeatScalarW * sizeof(float)
    );
    std::memcpy(
        out.tile_cat.data(),
        tmp.tile_cat.data(),
        34U * kEpsTileCatW * sizeof(std::int32_t)
    );

    const std::size_t E = static_cast<std::size_t>(st.n_events);
    const std::size_t S = static_cast<std::size_t>(kEpsFixed + st.n_events);
    const std::size_t T = static_cast<std::size_t>(st.n_trans);
    const std::size_t A = static_cast<std::size_t>(st.n_actions);

    out.event_cat.assign(tmp.event_cat.data(), tmp.event_cat.data() + E * kEpsEventCatW);
    out.event_scalar.assign(tmp.event_scalar.data(), tmp.event_scalar.data() + E);

    // Compact rel_codes from [kEpsMaxSeq, kEpsMaxSeq, 2] to exact [39+E, 39+E, 2]
    out.rel_codes.resize(S * S * 2U);
    for (std::size_t q = 0U; q < S; ++q) {
        std::memcpy(
            out.rel_codes.data() + q * S * 2U,
            tmp.rel_codes.data() + q * static_cast<std::size_t>(kEpsMaxSeq) * 2U,
            S * 2U * sizeof(std::int16_t)
        );
    }

    out.trans_cat.assign(tmp.trans_cat.data(), tmp.trans_cat.data() + T * kEpsTransCatW);
    out.trans_scalar.assign(
        tmp.trans_scalar.data(),
        tmp.trans_scalar.data() + T * kEpsTransScalarW
    );
    out.trans_code.assign(tmp.trans_code.data(), tmp.trans_code.data() + T * kEpsFixed);
    out.discard_exact.assign(
        tmp.discard_exact.data(),
        tmp.discard_exact.data() + T * kEpsDiscardExactW
    );
    out.action_col.assign(tmp.action_col.data(), tmp.action_col.data() + A * kEpsActionColW);
    out.action_exact.assign(
        tmp.action_exact.data(),
        tmp.action_exact.data() + A * kEpsActionExactW
    );
    out.prior.assign(tmp.prior.data(), tmp.prior.data() + A);
    out.cand_mahcu_actions.assign(tmp.cand_mahcu_actions.data(), tmp.cand_mahcu_actions.data() + A);
    return true;
}

// Encodes one non-trivial state into `out` at `slot` using a caller-owned per-worker
// `detail::ThreadScratch` (eliminating per-chunk ~10 KB stack zero-initialization).
inline void encode_epsilon_slot_into_batch(
    const mahcu::State& state,
    const mahcu::Tables& tables,
    EpsilonBatchBuffers& out,
    int slot,
    detail::ThreadScratch& ws
) noexcept {
    const detail::RowWritePointers ptrs = detail::make_batch_slot_ptrs(out, slot);
    const detail::EncodeStats st = detail::encode_state_into_row(state, tables, ptrs, ws, true);
    const auto su = static_cast<std::size_t>(slot);
    out.n_events[su] = st.n_events;
    out.n_trans[su] = st.n_trans;
    out.n_actions[su] = st.n_actions;
    out.slot_overflow[su] = st.overflow ? 1U : 0U;
}

inline void finalize_epsilon_batch_stats(EpsilonBatchBuffers& out, int n_nn) noexcept {
    out.n_nn = n_nn;
    int max_e = 0;
    int max_t = 0;
    int max_a = 0;
    int ovf = 0;
    for (int slot = 0; slot < n_nn; ++slot) {
        const std::size_t u = static_cast<std::size_t>(slot);
        if (out.n_events[u] > max_e) {
            max_e = out.n_events[u];
        }
        if (out.n_trans[u] > max_t) {
            max_t = out.n_trans[u];
        }
        if (out.n_actions[u] > max_a) {
            max_a = out.n_actions[u];
        }
        ovf += static_cast<int>(out.slot_overflow[u]);
    }
    out.actual_max_ev = max_e;
    out.actual_max_tr = max_t;
    out.actual_max_act = max_a;
    out.overflow_count = ovf;
}

// Lock-free batch preparation accepting any external parallel-for executor (e.g. MahCuTpuPool's
// persistent WorkPool). Returns compacted `n_nn` lanes written to `out` slots `[0, n_nn)`.
template <typename ParallelForFn>
inline int prepare_epsilon_batch_with_executor(
    const mahcu::State* states,
    const mahcu::Tables& tables,
    const int* active_lanes,
    int n_active,
    EpsilonBatchBuffers& out,
    int max_ev,
    int max_tr,
    int max_act,
    int* out_nn_lanes,
    int* out_quick_actions,
    ParallelForFn&& parallel_for,
    bool emit_rel_attr_only = false
) {
    if (n_active <= 0) {
        out.n_nn = 0;
        out.actual_max_ev = 0;
        out.actual_max_tr = 0;
        out.actual_max_act = 0;
        out.overflow_count = 0;
        return 0;
    }
    if (states == nullptr) {
        throw std::invalid_argument("prepare_epsilon_batch: states pointer is null");
    }
    if (max_ev < 0 || max_tr <= 0 || max_act <= 0) {
        throw std::invalid_argument("prepare_epsilon_batch: invalid max_ev/max_tr/max_act");
    }

    out.ensure_capacity(n_active, max_ev, max_tr, max_act, emit_rel_attr_only);

    // Pass 1: Deterministic O(n_active) trivial-bypass filter -> disjoint NN slot assignment.
    std::vector<int> nn_lanes;
    nn_lanes.reserve(static_cast<std::size_t>(n_active));
    if (n_active >= 64) {
        parallel_for(n_active, [&](int lo, int hi) noexcept {
            for (int i = lo; i < hi; ++i) {
                const int lane = (active_lanes != nullptr) ? active_lanes[i] : i;
                int qa = -1;
                out.quick_action[static_cast<std::size_t>(i)] =
                    detail::check_trivial_fast(states[lane], qa) ? qa : -1;
            }
        });
        for (int i = 0; i < n_active; ++i) {
            const int qa = out.quick_action[static_cast<std::size_t>(i)];
            if (out_quick_actions != nullptr) {
                out_quick_actions[i] = qa;
            }
            if (qa < 0) {
                const int lane = (active_lanes != nullptr) ? active_lanes[i] : i;
                const int slot = static_cast<int>(nn_lanes.size());
                nn_lanes.push_back(lane);
                if (out_nn_lanes != nullptr) {
                    out_nn_lanes[slot] = lane;
                }
            }
        }
    } else {
        for (int i = 0; i < n_active; ++i) {
            const int lane = (active_lanes != nullptr) ? active_lanes[i] : i;
            int qa = -1;
            if (detail::check_trivial_fast(states[lane], qa)) {
                out.quick_action[static_cast<std::size_t>(i)] = qa;
                if (out_quick_actions != nullptr) {
                    out_quick_actions[i] = qa;
                }
            } else {
                out.quick_action[static_cast<std::size_t>(i)] = -1;
                if (out_quick_actions != nullptr) {
                    out_quick_actions[i] = -1;
                }
                const int slot = static_cast<int>(nn_lanes.size());
                nn_lanes.push_back(lane);
                if (out_nn_lanes != nullptr) {
                    out_nn_lanes[slot] = lane;
                }
            }
        }
    }

    const int n_nn = static_cast<int>(nn_lanes.size());
    out.n_nn = n_nn;
    out.actual_max_ev = 0;
    out.actual_max_tr = 0;
    out.actual_max_act = 0;
    out.overflow_count = 0;
    if (n_nn == 0) {
        return 0;
    }

    // Per-slot summary arrays keep Pass 2 100% lock-free & atomic-free across worker threads.
    parallel_for(n_nn, [&](int lo, int hi) noexcept {
        detail::ThreadScratch ws{};
        for (int slot = lo; slot < hi; ++slot) {
            const int lane = nn_lanes[static_cast<std::size_t>(slot)];
            encode_epsilon_slot_into_batch(states[lane], tables, out, slot, ws);
        }
    });

    finalize_epsilon_batch_stats(out, n_nn);
    return n_nn;
}

// Multi-threaded host batch encoder with zero lock contention across all CPU threads.
// Compacts non-trivial Epsilon lanes into `out` slots `[0, n_nn)` and returns `n_nn`.
inline int prepare_epsilon_batch_mt(
    const mahcu::State* states,
    const mahcu::Tables& tables,
    const int* active_lanes,
    int n_active,
    EpsilonBatchBuffers& out,
    int max_ev,
    int max_tr,
    int max_act,
    int* out_nn_lanes,
    int* out_quick_actions,
    int num_threads = 0,
    bool emit_rel_attr_only = false
) {
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int req_threads = (num_threads > 0) ? num_threads : ((hw > 0) ? hw : 1);

    auto parallel_for = [req_threads](int total, const auto& fn) {
        const int n_threads = std::min(req_threads, std::max(1, total / 4));
        if (n_threads <= 1 || total < 8) {
            fn(0, total);
            return;
        }
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(n_threads - 1));
        for (int t = 1; t < n_threads; ++t) {
            const int lo = (total * t) / n_threads;
            const int hi = (total * (t + 1)) / n_threads;
            workers.emplace_back([lo, hi, &fn]() {
                fn(lo, hi);
            });
        }
        fn(0, total / n_threads);
        for (auto& w : workers) {
            w.join();
        }
    };

    return prepare_epsilon_batch_with_executor(
        states,
        tables,
        active_lanes,
        n_active,
        out,
        max_ev,
        max_tr,
        max_act,
        out_nn_lanes,
        out_quick_actions,
        parallel_for,
        emit_rel_attr_only
    );
}

}  // namespace hydra3::tpu_ext
