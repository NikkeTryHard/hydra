#pragma once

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
}  // namespace hydra3::tpu_ext
