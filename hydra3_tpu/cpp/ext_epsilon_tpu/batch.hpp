#pragma once

namespace hydra3::tpu_ext {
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
