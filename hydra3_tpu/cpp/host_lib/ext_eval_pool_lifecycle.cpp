#include "ext_eval_pool_tpu.hpp"

namespace hydra3::tpu_ext {

void ExtEvalPool::unpause_lanes_with_actions(
    int cohort_idx,
    const std::int32_t* lanes,
    const std::int32_t* mahcu_actions,
    int n
) {
    check_cohort(cohort_idx);
    if (n < 0) {
        throw std::invalid_argument("unpause_lanes_with_actions: n must be >= 0");
    }
    const std::lock_guard<std::mutex> coh_lock(cohort_mu_[static_cast<std::size_t>(cohort_idx)]);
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

void ExtEvalPool::reset_ext_eval(
    std::uint64_t seed,
    int total_games,
    bool bidirectional,
    bool indep_dir_seeds,
    bool use_aivat,
    const std::string& opp_type,
    int packed_mortal_override,
    int epsilon_rel_attr_override,
    int hero_wire_version_override,
    int opp_wire_version_override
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
    cand_overflow_total_.store(0ULL, std::memory_order_release);

    qseats_[0].assign(static_cast<std::size_t>(dir_quads_), QuadSeatAccum{});
    qseats_[1].assign(bidirectional ? static_cast<std::size_t>(dir_quads_) : 0U, QuadSeatAccum{});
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
                const bool use_force_swap = (mixed_mode_ && force_swap_seed_ && !bidirectional_);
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

void ExtEvalPool::prepare_cohort_initial(
    int cohort_idx,
    const std::vector<int>& b_hero_buckets,
    const std::vector<int>& b_opp_buckets
) {
    check_cohort(cohort_idx);
    const std::lock_guard<std::mutex> coh_lock(cohort_mu_[static_cast<std::size_t>(cohort_idx)]);
    const std::lock_guard<std::mutex> exec_lock(exec_mu_);
    prepare_cohort_loop_locked(
        cohorts_[static_cast<std::size_t>(cohort_idx)],
        b_hero_buckets,
        b_opp_buckets
    );
}

int ExtEvalPool::find_mortal_pass2_lanes(
    int cohort_idx,
    const std::int32_t* opp_act46_p1,
    const float* opp_q46_p1,
    int p1_len
) {
    check_cohort(cohort_idx);
    const std::lock_guard<std::mutex> coh_lock(cohort_mu_[static_cast<std::size_t>(cohort_idx)]);
    const std::lock_guard<std::mutex> p2_lock(p2_encode_mu_[static_cast<std::size_t>(cohort_idx)]);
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
        const MortalDecodeResult dec =
            ext_pool_detail::decode_mortal_p1_act_or_q(st, tables_, m46, act46, q46, agari_guard);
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

int ExtEvalPool::encode_mortal_pass2_batch(int cohort_idx, const std::vector<int>& b_p2_buckets) {
    check_cohort(cohort_idx);
    const std::lock_guard<std::mutex> p2_lock(p2_encode_mu_[static_cast<std::size_t>(cohort_idx)]);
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
        std::uint8_t* mask_dst = coh.p2_mask46.ptr + su * static_cast<std::size_t>(kMortalActSpace);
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

int ExtEvalPool::check_mortal_pass2(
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

void ExtEvalPool::step_and_prepare_mortal(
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
    bool allow_pause_neg1
) {
    check_cohort(cohort_idx);
    const std::lock_guard<std::mutex> coh_lock(cohort_mu_[static_cast<std::size_t>(cohort_idx)]);
    const std::lock_guard<std::mutex> p2_lock(p2_encode_mu_[static_cast<std::size_t>(cohort_idx)]);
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
                if ((opp_act46_p2 == nullptr && opp_q46_p2 == nullptr) || p2_len < coh.n_pass2) {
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

}  // namespace hydra3::tpu_ext
