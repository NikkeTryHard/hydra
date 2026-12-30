#include "ext_eval_pool_tpu.hpp"

namespace hydra3::tpu_ext {

int ExtEvalPool::batch_per_cohort() const noexcept {
    return batch_;
}

int ExtEvalPool::num_cohorts() const noexcept {
    return num_cohorts_;
}

int ExtEvalPool::num_threads() const noexcept {
    return num_threads_;
}

int ExtEvalPool::hero_wire_version() const noexcept {
    return hero_wire_version_;
}

int ExtEvalPool::hero_b_wire_version() const noexcept {
    return hero_b_wire_version_;
}

bool ExtEvalPool::mixed_mode() const noexcept {
    return mixed_mode_;
}

bool ExtEvalPool::disable_refill() const noexcept {
    return disable_refill_;
}

int ExtEvalPool::hanchan_snap_count() const {
    const std::lock_guard<std::mutex> exec_lock(exec_mu_);
    return static_cast<int>(hanchan_snaps_.size());
}

int ExtEvalPool::opp_wire_version() const noexcept {
    return opp_wire_version_;
}

void ExtEvalPool::set_mixed_seat_patterns(
    bool enabled,
    const std::array<std::array<std::uint8_t, 4>, 3>& rel_patterns,
    int hero_b_wire_version,
    bool force_swap_seed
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

std::vector<MixedGameRecord> ExtEvalPool::get_mixed_game_records() const {
    const std::lock_guard<std::mutex> lock(queue_mu_);
    return mixed_game_records_;
}

void ExtEvalPool::clear_hanchan_snaps() {
    const std::lock_guard<std::mutex> exec_lock(exec_mu_);
    hanchan_snaps_.clear();
}

void ExtEvalPool::save_hanchan_snaps(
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
    const std::lock_guard<std::mutex> coh_lock(cohort_mu_[static_cast<std::size_t>(cohort_idx)]);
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

void ExtEvalPool::load_hanchan_snaps(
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
        throw std::invalid_argument("load_hanchan_snaps: count must be in [0, batch_per_cohort]");
    }
    if (count > 0 && snap_ids == nullptr) {
        throw std::invalid_argument("load_hanchan_snaps: snap_ids must not be null when count > 0");
    }
    if (force_first_actions != nullptr && n_force != count) {
        throw std::invalid_argument(
            "load_hanchan_snaps: n_force must equal count when force_first_actions is provided"
        );
    }
    const std::lock_guard<std::mutex> coh_lock(cohort_mu_[static_cast<std::size_t>(cohort_idx)]);
    const std::lock_guard<std::mutex> p2_lock(p2_encode_mu_[static_cast<std::size_t>(cohort_idx)]);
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
                coh.done_rank4[gu][pu] = static_cast<std::uint8_t>(
                    ext_pool_detail::eval_rank_4(sn.state.round.score, sn.state.round.init_wind, p)
                );
                coh.done_score4[gu][pu] = sn.state.round.score[p] * 100;
            }
            coh.done_rank[gu] = coh.done_rank4[gu][static_cast<std::size_t>(coh.lane_seat[gu])];
            coh.done_score[gu] = coh.done_score4[gu][static_cast<std::size_t>(coh.lane_seat[gu])];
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

void ExtEvalPool::load_hanchan_snaps(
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

ExtCohortTerminalResults ExtEvalPool::get_cohort_terminal_results(int cohort_idx) const {
    check_cohort(cohort_idx);
    const std::lock_guard<std::mutex> coh_lock(cohort_mu_[static_cast<std::size_t>(cohort_idx)]);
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
                out.rank4[gu * 4U + pu] = static_cast<std::uint8_t>(ext_pool_detail::eval_rank_4(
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

ExtOppKind ExtEvalPool::opp_kind() const noexcept {
    return opp_kind_.load(std::memory_order_acquire);
}

std::string ExtEvalPool::opp_type() const {
    return std::string(ext_opp_kind_name(opp_kind_.load(std::memory_order_acquire)));
}

bool ExtEvalPool::enable_agari_guard() const noexcept {
    return enable_agari_guard_.load(std::memory_order_acquire);
}

void ExtEvalPool::set_enable_agari_guard(bool enabled) noexcept {
    enable_agari_guard_.store(enabled, std::memory_order_release);
}

bool ExtEvalPool::packed_mortal() const noexcept {
    return packed_mortal_.load(std::memory_order_acquire);
}

void ExtEvalPool::set_packed_mortal(bool enabled) {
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

bool ExtEvalPool::epsilon_rel_attr() const noexcept {
    return epsilon_rel_attr_.load(std::memory_order_acquire);
}

void ExtEvalPool::set_epsilon_rel_attr(bool enabled) {
    const AllCohortsLock all_coh(cohort_mu_);
    const std::lock_guard<std::mutex> exec_lock(exec_mu_);
    epsilon_rel_attr_.store(enabled, std::memory_order_release);
    if (opp_kind_.load(std::memory_order_acquire) == ExtOppKind::kEpsilon) {
        for (auto& coh : cohorts_) {
            coh.ensure_eps_cap(batch_, enabled);
        }
    }
}

bool ExtEvalPool::epsilon_2d_pack() const noexcept {
    return epsilon_2d_pack_.load(std::memory_order_acquire);
}

void ExtEvalPool::set_epsilon_2d_pack(bool enabled) noexcept {
    epsilon_2d_pack_.store(enabled, std::memory_order_release);
}

bool ExtEvalPool::epsilon_force_max_bucket() const noexcept {
    return epsilon_force_max_bucket_.load(std::memory_order_acquire);
}

void ExtEvalPool::set_epsilon_force_max_bucket(bool v) noexcept {
    epsilon_force_max_bucket_.store(v, std::memory_order_release);
}

const ExtCohort& ExtEvalPool::cohort(int c) const {
    check_cohort(c);
    return cohorts_[static_cast<std::size_t>(c)];
}

ExtCohort& ExtEvalPool::cohort_mut(int c) {
    check_cohort(c);
    return cohorts_[static_cast<std::size_t>(c)];
}

void ExtEvalPool::get_hero_riichi_snaps(
    int cohort_idx,
    const std::int32_t* hero_slots,
    int n_hero,
    std::uint8_t* out_snaps_bytes,
    std::uint8_t* out_snap_mask,
    bool include_last_disc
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

void ExtEvalPool::get_hero_root_uids(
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
    const std::lock_guard<std::mutex> coh_lock(cohort_mu_[static_cast<std::size_t>(cohort_idx)]);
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

}  // namespace hydra3::tpu_ext
