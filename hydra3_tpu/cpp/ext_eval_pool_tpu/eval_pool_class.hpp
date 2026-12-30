#pragma once

namespace hydra3::tpu_ext {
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

    [[nodiscard]] int batch_per_cohort() const noexcept;

    [[nodiscard]] int num_cohorts() const noexcept;

    [[nodiscard]] int num_threads() const noexcept;

    [[nodiscard]] int hero_wire_version() const noexcept;

    [[nodiscard]] int hero_b_wire_version() const noexcept;

    [[nodiscard]] bool mixed_mode() const noexcept;

    [[nodiscard]] bool disable_refill() const noexcept;

    [[nodiscard]] int hanchan_snap_count() const;

    [[nodiscard]] int opp_wire_version() const noexcept;

    void set_mixed_seat_patterns(
        bool enabled,
        const std::array<std::array<std::uint8_t, 4>, 3>& rel_patterns,
        int hero_b_wire_version,
        bool force_swap_seed = true
    );

    [[nodiscard]] std::vector<MixedGameRecord> get_mixed_game_records() const;

    void clear_hanchan_snaps();

    void save_hanchan_snaps(
        int cohort_idx,
        const std::int32_t* lanes,
        const std::int32_t* dst_slots,
        int count
    );

    void load_hanchan_snaps(
        int cohort_idx,
        const std::int32_t* snap_ids,
        int count,
        const std::int32_t* force_first_actions,
        int n_force,
        const std::vector<int>& b_hero_buckets,
        const std::vector<int>& b_opp_buckets
    );

    void load_hanchan_snaps(
        int cohort_idx,
        const std::int32_t* snap_ids,
        int count,
        const std::int32_t* force_first_actions,
        int n_force,
        int b_hero_bucket,
        int b_opp_bucket
    );

    [[nodiscard]] ExtCohortTerminalResults get_cohort_terminal_results(int cohort_idx) const;

    [[nodiscard]] ExtOppKind opp_kind() const noexcept;

    [[nodiscard]] std::string opp_type() const;

    [[nodiscard]] bool enable_agari_guard() const noexcept;

    void set_enable_agari_guard(bool enabled) noexcept;

    [[nodiscard]] bool packed_mortal() const noexcept;

    void set_packed_mortal(bool enabled);

    [[nodiscard]] bool epsilon_rel_attr() const noexcept;

    void set_epsilon_rel_attr(bool enabled);

    [[nodiscard]] bool epsilon_2d_pack() const noexcept;

    void set_epsilon_2d_pack(bool enabled) noexcept;

    [[nodiscard]] bool epsilon_force_max_bucket() const noexcept;

    void set_epsilon_force_max_bucket(bool v) noexcept;

    [[nodiscard]] const ExtCohort& cohort(int c) const;

    [[nodiscard]] ExtCohort& cohort_mut(int c);

    void get_hero_riichi_snaps(
        int cohort_idx,
        const std::int32_t* hero_slots,
        int n_hero,
        std::uint8_t* out_snaps_bytes,
        std::uint8_t* out_snap_mask,
        bool include_last_disc = false
    ) const;

    void get_hero_root_uids(
        int cohort_idx,
        const std::int32_t* hero_slots,
        int n,
        std::uint64_t* out
    ) const;

    void unpause_lanes_with_actions(
        int cohort_idx,
        const std::int32_t* lanes,
        const std::int32_t* mahcu_actions,
        int n
    );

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
    );

    void prepare_cohort_initial(
        int cohort_idx,
        const std::vector<int>& b_hero_buckets,
        const std::vector<int>& b_opp_buckets
    );

    // Fast ~20 us Pass-1 decoder: identifies the ~10-30 Pass-2 lanes and decodes all non-P2
    // opponent actions WITHOUT encoding Pass-2 observations so `step_mortal_phase1_nonp2` can
    // launch immediately in parallel with `encode_mortal_pass2_batch`.
    int find_mortal_pass2_lanes(
        int cohort_idx,
        const std::int32_t* opp_act46_p1,
        const float* opp_q46_p1,
        int p1_len
    );

    // Encodes Pass-2 observations strictly under `p2_encode_mu_[cohort_idx]` WITHOUT locking
    // `cohort_mu_` or `exec_mu_`. Formally DRF concurrently with `step_mortal_phase1_nonp2` on
    // the SAME cohort because Phase-1 never mutates `coh.p2_lanes`, `coh.p2_is_kan`,
    // `coh.n_pass2`, `coh.states[g]` for `g in p2_lanes`, `coh.p2_cache`, or `coh.p2_*` slabs.
    int encode_mortal_pass2_batch(int cohort_idx, const std::vector<int>& b_p2_buckets);

    // Backward-compatible combined Pass-2 check + encode.
    int check_mortal_pass2(
        int cohort_idx,
        const std::int32_t* opp_act46_p1,
        const float* opp_q46_p1,
        int p1_len,
        const std::vector<int>& b_p2_buckets
    );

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
    );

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
    );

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
    );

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
    );

    [[nodiscard]] ExtHarvestResult get_finished_quad_aivat_and_combat() const;

    [[nodiscard]] std::uint64_t cand_overflow_total() const noexcept {
        return cand_overflow_total_.load(std::memory_order_acquire);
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

    static int validate_pos(const char* name, int val);

    void check_cohort(int c) const;

    void decode_queue_idx(int k, int& d_out, int& q_out) const noexcept;

    bool pull_next_assignment_locked(int g, int& d_out, int& q_out, int& s_out) noexcept;

    static void apply_hero_cand_actions(
        ExtCohort& coh,
        const std::int32_t* hero_cand_idx,
        int hero_len,
        bool allow_pause_neg1 = false
    );

    void step_single_lane_locked(
        ExtCohort& coh,
        int g,
        std::array<std::array<std::uint64_t, kExtCombatSlots>, 2>& loc_cb
    ) noexcept;

    void assign_lane_seat_policy_locked(
        ExtCohort& coh,
        std::size_t gu,
        int quad,
        int dir,
        int seat
    ) const noexcept;

    void commit_done_and_refill_locked(
        ExtCohort& coh,
        const std::array<std::array<std::uint64_t, kExtCombatSlots>, 2>& comb_sum
    );

    void step_commit_refill_locked(ExtCohort& coh);

    void encode_mortal_and_hero_slots_locked(
        const ExtCohort& coh,
        const ext_pool_detail::MortalEncodeTarget& mt,
        const ext_pool_detail::HeroEncodeTarget& ht,
        bool packed,
        bool agari_guard
    );

    void pack_epsilon_2d_locked(
        const EpsilonBatchBuffers& eb,
        int b_pad,
        Eps2DPack& out,
        int n_valid = -1,
        bool sparse_tail = false
    );

    void pack_eps_flat_locked(const EpsilonBatchBuffers& eb, int b_pad, EpsFlatPack& out);

    // Prepares Hero and Opponent NN batches for `coh`. If all alive lanes are bypassed on this
    // tick (n_hero == 0 && n_opp == 0 && n_alive > 0), steps those bypassed lanes immediately in
    // C++ to avoid zero-work TPU bubble ticks.
    void prepare_cohort_loop_locked(
        ExtCohort& coh,
        const std::vector<int>& b_hero_buckets,
        const std::vector<int>& b_opp_buckets
    );

    void prepare_cohort_once_locked(
        ExtCohort& coh,
        const std::vector<int>& b_hero_buckets,
        const std::vector<int>& b_opp_buckets
    );
    ExtOppKind prepare_cohort_classify_locked(ExtCohort& coh);
    void encode_hero_slot_locked(ExtCohort& coh, int slot);
    void pad_hero_if_needed_locked(ExtCohort& coh, int n_hero, int b_h);
    void prepare_cohort_mortal_locked(
        ExtCohort& coh,
        int n_hero,
        int b_h,
        int n_opp_raw,
        const std::vector<int>& b_opp_buckets
    );
    void prepare_cohort_epsilon_locked(
        ExtCohort& coh,
        int n_hero,
        int b_h,
        int n_opp_raw,
        int opp_cap_hint,
        const std::vector<int>& b_opp_buckets
    );
    void prepare_cohort_v71_locked(
        ExtCohort& coh,
        int n_hero,
        int b_h,
        int n_opp_raw,
        int opp_cap_hint,
        const std::vector<int>& b_opp_buckets
    );
    void prepare_cohort_v72_locked(
        ExtCohort& coh,
        int n_hero,
        int b_h,
        int n_opp_raw,
        int opp_cap_hint,
        const std::vector<int>& b_opp_buckets
    );

    void ensure_eps_scratch_locked();

    void ensure_mortal_caches_locked();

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
    std::atomic<std::uint64_t> cand_overflow_total_{0ULL};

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
}  // namespace hydra3::tpu_ext
