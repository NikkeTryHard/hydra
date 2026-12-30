#include "ext_eval_pool_tpu.hpp"

namespace hydra3::tpu_ext {

void ExtEvalPool::prepare_cohort_epsilon_locked(
    ExtCohort& coh,
    int n_hero,
    int b_h,
    int n_opp_raw,
    int opp_cap_hint,
    const std::vector<int>& b_opp_buckets
) {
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
    coh.ensure_eps_cap(std::max(opp_cap_hint, select_strag_bucket(n_opp_raw)), use_rel_attr);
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
            const int upper = static_cast<int>(eps_lane_ev_est_[static_cast<std::size_t>(g)]);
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
            double best_cost =
                static_cast<double>(ext_pool_detail::select_bucket(n_opp_raw, b_opp_buckets)) *
                kW[single_b_id];
            if (c0 > 0 && (c1 + c2) > 0) {
                const int sb = (c2 > 0) ? 2 : 1;
                const double cost0 =
                    static_cast<double>(ext_pool_detail::select_bucket(c0, b_opp_buckets)) * kW[0] +
                    static_cast<double>(select_strag_bucket(c1 + c2)) * kW[sb] + kLaunchOvh;
                if (cost0 < best_cost) {
                    best_cost = cost0;
                    main_b_id = 0;
                    split_ev_thr = kEpsEvBuckets[0];
                }
            }
            if ((c0 + c1) > 0 && c2 > 0) {
                const double cost1 =
                    static_cast<double>(ext_pool_detail::select_bucket(c0 + c1, b_opp_buckets)) *
                        kW[1] +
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
            if (static_cast<int>(eps_lane_ev_est_[static_cast<std::size_t>(g)]) <= split_ev_thr) {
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
                    encode_hero_slot_locked(coh, idx - n1 - n0);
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
                    eps_ovf_lanes_.push_back(eps_main_nn_lanes_[static_cast<std::size_t>(slot)]);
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
                     coh.eps_bufs[static_cast<std::size_t>(strag_b_id)]->overflow_count == 0)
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
        EpsilonBatchBuffers* const eb_str = has_strag ? coh.eps_bufs[str_bu].get() : nullptr;
        const int n_str_valid = coh.n_opp_strag;
        const int b_str = coh.b_opp_strag;
        const int z_str_lo = n_str_valid;
        const int z_str_hi = has_strag ? std::min(b_str, coh.eps_dirty_end[str_bu]) : 0;

        auto can_pack_2d = [&](const EpsilonBatchBuffers& eb) noexcept -> bool {
            return allow_2d_pack && eb.rel_attr_only && eb.max_ev >= 0 && eb.max_ev <= 128 &&
                eb.max_tr > 0 && eb.max_tr <= 128 && eb.max_act > 0 && eb.max_act <= 63;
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
            const int n_z_act =
                (z_act_hi > z_act_lo) ? ((z_act_hi - z_act_lo + kZeroChunk - 1) / kZeroChunk) : 0;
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
                        pad_hero_if_needed_locked(coh, n_hero, b_h);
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
            pad_hero_if_needed_locked(coh, n_hero, b_h);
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
                    pack_epsilon_2d_locked(*eb_str, b_str, coh.eps_2d_strag, n_str_valid, true);
                    coh.eps_flat_strag.valid = false;
                } else {
                    coh.eps_2d_strag.valid = false;
                    pack_eps_flat_locked(*eb_str, b_str, coh.eps_flat_strag);
                }
            }
        }
    } else {
        pad_hero_if_needed_locked(coh, n_hero, b_h);
    }
}

void ExtEvalPool::prepare_cohort_v71_locked(
    ExtCohort& coh,
    int n_hero,
    int b_h,
    int n_opp_raw,
    int opp_cap_hint,
    const std::vector<int>& b_opp_buckets
) {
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
                encode_hero_slot_locked(coh, idx);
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
                    coh.v71_cand_actions.ptr + su * static_cast<std::size_t>(kV71MaxLegalCands),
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
    pad_hero_if_needed_locked(coh, n_hero, b_h);
    pad_v71_batch_tail_bf16_i8(
        n_opp_raw,
        b_o,
        coh.v71_tokens_u16.ptr,
        coh.v71_cands_i8.ptr,
        coh.v71_cand_actions.ptr,
        coh.v71_n_legal.ptr
    );
    ext_pool_detail::pad_v71_cand_words_u32_tail(n_opp_raw, b_o, coh.v71_cand_words_u32.ptr);
}

}  // namespace hydra3::tpu_ext
