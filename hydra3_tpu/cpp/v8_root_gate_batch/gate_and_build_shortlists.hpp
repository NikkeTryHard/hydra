#pragma once

namespace hydra3::tpu::v8 {

inline void gate_and_build_shortlists_batch(
    const RootGateInputs& in,
    const RootGateConfig& cfg,
    RootGateOutputs& out,
    int num_threads = 0
) {
    if (in.B < 0) {
        throw std::invalid_argument("gate_and_build_shortlists_batch: B must be >= 0");
    }
    if (cfg.shortlist_m < 1 || cfg.shortlist_m > kRootGateMaxActions) {
        throw std::invalid_argument(
            "gate_and_build_shortlists_batch: shortlist_m must be in [1, 32]"
        );
    }
    if (!std::isfinite(cfg.prior_kl_floor) || cfg.prior_kl_floor > 0.0) {
        throw std::invalid_argument(
            "gate_and_build_shortlists_batch: prior_kl_floor must be finite and <= 0.0"
        );
    }
    if (num_threads < 0) {
        throw std::invalid_argument("gate_and_build_shortlists_batch: num_threads must be >= 0");
    }
    if (in.B == 0) {
        out.n_hard = 0;
        out.n_forced = 0;
        out.n_injected = 0;
        return;
    }
    if (in.logits == nullptr || in.desc_bk == nullptr || in.legal_counts == nullptr) {
        throw std::invalid_argument(
            "gate_and_build_shortlists_batch: logits, desc_bk, and legal_counts must not be null"
        );
    }

    const unsigned hw_raw = std::thread::hardware_concurrency();
    const int hw_cap = std::max(1, std::min<int>(hw_raw > 0U ? static_cast<int>(hw_raw) : 1, 32));
    const int req_t = (num_threads <= 0) ? std::min(hw_cap, 18) : std::min(num_threads, hw_cap);
    const int min_per_thr = 32;
    const int max_useful = std::max(1, (in.B + min_per_thr - 1) / min_per_thr);
    const int eff = std::min(req_t, max_useful);

    std::vector<root_gate_detail::ThreadAccum> accs(static_cast<std::size_t>(eff));
    auto run_slice = [&](int tid, int lo, int hi) {
        auto& acc = accs[static_cast<std::size_t>(tid)];
        acc.rows.reserve(static_cast<std::size_t>(std::max(1, (hi - lo) / 4)));
        for (int b = lo; b < hi; ++b) {
            root_gate_detail::process_row(
                in,
                cfg,
                b,
                out.chosen,
                acc.n_forced,
                acc.n_injected,
                acc.rows
            );
        }
    };

    if (eff <= 1) {
        run_slice(0, 0, in.B);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(static_cast<std::size_t>(eff - 1));
        int cur_lo = 0;
        std::vector<std::pair<int, int>> ranges(static_cast<std::size_t>(eff));
        for (int t = 0; t < eff; ++t) {
            const int rem_b = in.B - cur_lo;
            const int rem_t = eff - t;
            const int cnt = (rem_b + rem_t - 1) / rem_t;
            ranges[static_cast<std::size_t>(t)] = {cur_lo, cur_lo + cnt};
            cur_lo += cnt;
        }
        int spawned = 1;
        for (int t = 1; t < eff; ++t) {
            try {
                const auto [lo, hi] = ranges[static_cast<std::size_t>(t)];
                ths.emplace_back([&, t, lo, hi]() {
                    run_slice(t, lo, hi);
                });
                ++spawned;
            } catch (...) {
                break;
            }
        }
        run_slice(0, ranges[0].first, ranges[0].second);
        for (int t = spawned; t < eff; ++t) {
            run_slice(
                t,
                ranges[static_cast<std::size_t>(t)].first,
                ranges[static_cast<std::size_t>(t)].second
            );
        }
        for (std::thread& th : ths) {
            th.join();
        }
    }

    int n_hard = 0;
    int n_forced = 0;
    int n_injected = 0;
    const auto m_u = static_cast<std::size_t>(cfg.shortlist_m);
    for (const auto& acc : accs) {
        n_forced += acc.n_forced;
        n_injected += acc.n_injected;
        for (const auto& rec : acc.rows) {
            const auto hu = static_cast<std::size_t>(n_hard);
            if (out.hard_slots != nullptr) {
                out.hard_slots[hu] = rec.slot;
            }
            if (out.cand_cnt != nullptr) {
                out.cand_cnt[hu] = rec.cand_cnt;
            }
            if (out.cands != nullptr) {
                std::memcpy(out.cands + hu * m_u, rec.cands, m_u * sizeof(std::int32_t));
            }
            if (out.log_pis != nullptr) {
                std::memcpy(out.log_pis + hu * m_u, rec.log_pis, m_u * sizeof(double));
            }
            if (out.genbutsu_hard != nullptr) {
                std::memcpy(out.genbutsu_hard + hu * 3U * 34U, rec.genbutsu, 3U * 34U);
            }
            if (out.cand_tile_mask != nullptr) {
                std::memcpy(out.cand_tile_mask + hu * 34U, rec.cand_tile_mask, 34U * sizeof(float));
            }
            if (out.sl_faces != nullptr) {
                std::memcpy(out.sl_faces + hu * m_u, rec.sl_faces, m_u * sizeof(std::int32_t));
            }
            if (out.sl_has_non_discard != nullptr) {
                out.sl_has_non_discard[hu] = rec.sl_has_non_discard;
            }
            if (out.is_s4w_hard != nullptr) {
                out.is_s4w_hard[hu] = rec.is_s4w;
            }
            if (out.hero_seats != nullptr) {
                out.hero_seats[hu] = rec.hero_seat;
            }
            ++n_hard;
        }
    }
    out.n_hard = n_hard;
    out.n_forced = n_forced;
    out.n_injected = n_injected;
}
}  // namespace hydra3::tpu::v8
