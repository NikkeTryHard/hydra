#include "ext_eval_pool_tpu.hpp"

namespace hydra3::tpu_ext {

void ExtEvalPool::step_mortal_phase1_nonp2(
    int cohort_idx,
    const std::int32_t* hero_cand_idx,
    int hero_len,
    const std::int32_t* opp_act46_p1,
    const float* opp_q46_p1,
    int p1_len,
    bool allow_pause_neg1
) {
    (void)opp_act46_p1;
    (void)opp_q46_p1;
    (void)p1_len;
    check_cohort(cohort_idx);
    const std::lock_guard<std::mutex> coh_lock(cohort_mu_[static_cast<std::size_t>(cohort_idx)]);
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

void ExtEvalPool::step_mortal_phase2_finish(
    int cohort_idx,
    const std::int32_t* opp_act46_p2,
    const float* opp_q46_p2,
    int p2_len,
    const std::vector<int>& b_hero_buckets,
    const std::vector<int>& b_opp_buckets
) {
    check_cohort(cohort_idx);
    const std::lock_guard<std::mutex> coh_lock(cohort_mu_[static_cast<std::size_t>(cohort_idx)]);
    const std::lock_guard<std::mutex> p2_lock(p2_encode_mu_[static_cast<std::size_t>(cohort_idx)]);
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
            const int act46 = (opp_act46_p2 != nullptr) ? static_cast<int>(opp_act46_p2[i]) : -1;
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
                step_single_lane_locked(coh, coh.p2_lanes[static_cast<std::size_t>(i)], comb_sum);
            }
        } else {
            for (auto& wc : worker_cb_) {
                wc.cb[0].fill(0ULL);
                wc.cb[1].fill(0ULL);
            }
            pool_.parallel_for_indexed(n_p2, 2, [&](int wid, int lo, int hi) {
                auto& loc_cb = worker_cb_[static_cast<std::size_t>(wid)].cb;
                for (int i = lo; i < hi; ++i) {
                    step_single_lane_locked(coh, coh.p2_lanes[static_cast<std::size_t>(i)], loc_cb);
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
        coh.hero_slot_policy.assign(coh.p1_pre_hero_policy.begin(), coh.p1_pre_hero_policy.end());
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
            ext_pool_detail::pad_mortal_tail(n_nn, b_o, coh.mortal_obs.ptr, coh.mortal_mask46.ptr);
        }
    }
}

}  // namespace hydra3::tpu_ext
