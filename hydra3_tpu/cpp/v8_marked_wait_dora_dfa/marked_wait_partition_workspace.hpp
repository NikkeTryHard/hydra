#pragma once

namespace hydra3::v8_joint_dfa {
class MarkedWaitPartitionWorkspace {
public:
    bool prepare_forced_wait_for_mis(
        const MarkedGenbutsuAutomaton& aut,
        const UnifiedTenpaiDfa& fast_dfa,
        const detail_v8_mwd::SharedTargetPairDags& shared_dags,
        const detail_v8_mwd::DoraScalarForwardExport* dora_export,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        u64 req_wait_mask,
        bool allow_chii = true,
        bool allow_koku = true,
        bool include_copy_mult = true
    );

    bool prepare_forced_wait(
        const MarkedGenbutsuAutomaton& aut,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        u64 req_wait_mask,
        bool allow_chii = true,
        bool allow_koku = true,
        bool include_copy_mult = true
    );

    bool compute_two_action_4cell(
        const MarkedGenbutsuAutomaton& aut,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        int face_f,
        int face_g,
        TwoActionFourCellResult& out,
        bool allow_chii = true,
        bool allow_koku = true,
        bool include_copy_mult = true
    );

    double log_z_base() const noexcept;

    double log_z_forced() const noexcept;

    double prob_forced() const noexcept;

    bool has_forced_hand() const noexcept;

    // Single-thread-per-workspace ownership: mutates internal `mutable` scratch vectors
    // (`rev_term_*`, `rev_edge_*`) while `const`, so callers must not invoke concurrently
    // on the same workspace instance.
    bool sample_forced(
        const MarkedGenbutsuAutomaton& aut,
        u64& rng,
        u8 out_h34[kTileFaces],
        double* out_log_q_fb = nullptr
    ) const noexcept;

    double eval_log_q_forced(
        const MarkedGenbutsuAutomaton& aut,
        const u8 h34[kTileFaces]
    ) const noexcept;

    bool compute_forced_danger_grad(
        const MarkedGenbutsuAutomaton& aut,
        double out_grad_log_pf[kTileFaces]
    ) const noexcept;

private:
    bool base_prepared_ = false;
    bool forced_prepared_ = false;
    bool prepared_for_mis_ = false;
    bool has_forced_ = false;
    bool forced_rescaled_ = false;
    int rc_o_ = 0;
    bool allow_chii_ = false;
    bool allow_koku_ = false;
    bool include_copy_mult_ = true;
    bool same_lb_ = false;
    u64 genbutsu_mask_ = 0ULL;
    u64 req_eff_mask_ = 0ULL;
    u64 gp_mask_ = 0ULL;

    double min_lb_ = detail_v8_mwd::kPosInf;
    double log_scale_base_ = 0.0;
    double log_scale_forced_ = 0.0;
    double z_sc_base_hat_ = 0.0;
    double z_koku_base_hat_ = 0.0;
    double z_base_total_hat_ = 0.0;
    double log_z_base_ = detail_v8_mwd::kNegInf;

    double z_sc_forced_hat_ = 0.0;
    double z_koku_forced_hat_ = 0.0;
    double z_forced_hat_ = 0.0;
    double log_z_forced_hat_ = detail_v8_mwd::kNegInf;
    double log_z_forced_ = detail_v8_mwd::kNegInf;
    double prob_forced_ = 0.0;

    int n_target_ = 0;
    int perm_[4] = {0, 1, 2, 3};
    const UnifiedTenpaiDfa* fast_dfa_ = nullptr;
    const detail_v8_mwd::TargetPairDag* external_dags_ = nullptr;
    std::array<bool, 4> nontarget_uses_fast_{};

    u8 avail_clamped_[kTileFaces] = {};
    u8 orig_cap_[kTileFaces] = {};
    u8 eff_cap_base_[kTileFaces] = {};
    u8 eff_cap_forced_[kTileFaces] = {};
    double lb_[kTileFaces] = {};
    double b_pow_base_[kTileFaces][5] = {};
    double b_pow_forced_[kTileFaces][5] = {};
    double hon_f_base_[kMarkedHonorStateCap] = {};
    double hon_f_forced_[kMarkedHonorStateCap] = {};
    double koku_w_base_[kKokushiShapes] = {};
    double koku_w_forced_[kKokushiShapes] = {};

    std::vector<double> suit_f_base_;
    std::vector<double> suit_f_forced_;
    std::vector<double> tmp_suit_f_;
    std::vector<double> group_dp_base_;
    std::vector<double> d_grp_;
    std::array<detail_v8_mwd::TargetPairDag, 4> target_dags_{};
    std::array<std::vector<double>, 4> target_fwd_w_{};
    mutable std::vector<double> scratch_bwd_;
    mutable std::vector<u32> rev_term_ti_;
    mutable std::vector<u8> rev_term_nidx_;
    mutable std::vector<u8> rev_term_tot_;
    mutable std::vector<double> rev_term_w_;
    mutable std::vector<double> rev_edge_w_;
    mutable std::vector<u32> rev_edge_pe_;
    detail_v8_mwd::FlatPairMap pair_map_{};

    static constexpr std::size_t kGroupDpBaseStride =
        static_cast<std::size_t>(kMarkedNumLiveAgg) * static_cast<std::size_t>(kMaxConcealed + 1);
    static constexpr std::size_t kDGrpPosStride =
        static_cast<std::size_t>(detail_v8_mwd::kNumAggFlip) *
        static_cast<std::size_t>(kMaxConcealed + 1);

    const detail_v8_mwd::TargetPairDag& active_dag(int pos) const noexcept;

    u16 nontarget_term_off(const MarkedGenbutsuAutomaton& aut, int g) const noexcept;

    const hydra3::v8_dfa::TermInfo* nontarget_terms(
        const MarkedGenbutsuAutomaton& aut,
        int g
    ) const noexcept;

    u16 nontarget_term_end(const MarkedGenbutsuAutomaton& aut, int g, int max_tot) const noexcept;

    void reset_state() noexcept;

    double* suit_f_base_ptr(int m) noexcept;

    const double* suit_f_base_ptr(int m) const noexcept;

    const double* forced_nontarget_f_ptr(int g) const noexcept;

    double& d_grp_at(int pos, int idx, int t) noexcept;

    double d_grp_at(int pos, int idx, int t) const noexcept;

    double group_dp_base_at(int g, int agg, int t) const noexcept;

    bool build_scaled_weights(
        const u8 cap_in[kTileFaces],
        double log_scale,
        bool same_lb,
        u8 out_eff_cap[kTileFaces],
        double out_b_pow[kTileFaces][5]
    ) const noexcept;

    void run_base_forward_all(const MarkedGenbutsuAutomaton& aut, bool save_group_dp) noexcept;

    bool run_base_tropical_max_dp(
        const MarkedGenbutsuAutomaton& aut,
        u8 out_usable_cap[kTileFaces],
        double& out_max_log_w
    ) noexcept;

    bool prepare_base_impl(
        const MarkedGenbutsuAutomaton& aut,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        bool allow_chii,
        bool allow_koku,
        bool include_copy_mult,
        bool save_group_dp
    );

    void run_single_group_terms(
        const MarkedGenbutsuAutomaton& aut,
        int grp_id,
        u64 mask34,
        double out_terms[kMarkedSuitTermCap]
    );

    void run_pair_dag_forward_scalar(int pos);

    void run_forced_bwd_from_forward(const MarkedGenbutsuAutomaton& aut, bool rescaled);

    void run_forced_forward_and_bwd(const MarkedGenbutsuAutomaton& aut, bool rescaled);

    bool run_forced_tropical_max_dp(
        const MarkedGenbutsuAutomaton& aut,
        u8 out_usable_cap[kTileFaces],
        double& out_max_log_w
    );

    void compute_base_marginals(
        const MarkedGenbutsuAutomaton& aut,
        double out_e_cnt[kTileFaces]
    ) const noexcept;

    bool compute_forced_marginals(
        const MarkedGenbutsuAutomaton& aut,
        double out_e_cnt[kTileFaces]
    ) const noexcept;
};

inline bool MarkedWaitPartitionWorkspace::prepare_forced_wait_for_mis(
    const MarkedGenbutsuAutomaton& aut,
    const UnifiedTenpaiDfa& fast_dfa,
    const detail_v8_mwd::SharedTargetPairDags& shared_dags,
    const detail_v8_mwd::DoraScalarForwardExport* dora_export,
    int rc_o,
    const u8 avail34[kTileFaces],
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    u64 req_wait_mask,
    bool allow_chii,
    bool allow_koku,
    bool include_copy_mult
) {
    reset_state();
    if (avail34 == nullptr || !hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
        return false;
    }
    if (!hydra3::v8_joint_dfa::detail::is_valid_theta_array(theta)) {
        return false;
    }
    rc_o_ = rc_o;
    allow_chii_ = (rc_o == 13) && allow_chii;
    allow_koku_ = (rc_o == 13) && allow_koku;
    include_copy_mult_ = include_copy_mult;
    genbutsu_mask_ = genbutsu_mask & detail_v8_mwd::kMask34;
    req_eff_mask_ = (req_wait_mask & detail_v8_mwd::kMask34) & ~genbutsu_mask_;
    gp_mask_ = genbutsu_mask_ | req_eff_mask_;
    fast_dfa_ = &fast_dfa;
    forced_prepared_ = true;
    prepared_for_mis_ = true;

    if (req_eff_mask_ == 0ULL) {
        has_forced_ = false;
        log_z_forced_ = detail_v8_mwd::kNegInf;
        prob_forced_ = 0.0;
        return true;
    }

    double max_lb = detail_v8_mwd::kNegInf;
    min_lb_ = detail_v8_mwd::kPosInf;
    int usable_tiles = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        const u8 cap = (avail34[t] > 4U) ? 4U : avail34[t];
        avail_clamped_[t] = cap;
        const double th = theta[static_cast<std::size_t>(t)];
        if (cap > 0U && std::isfinite(th)) {
            orig_cap_[t] = cap;
            lb_[t] = th;
            min_lb_ = (th < min_lb_) ? th : min_lb_;
            max_lb = (th > max_lb) ? th : max_lb;
            usable_tiles += static_cast<int>(cap);
        } else {
            orig_cap_[t] = 0U;
            lb_[t] = detail_v8_mwd::kNegInf;
        }
    }
    if (usable_tiles < rc_o_ || !std::isfinite(max_lb)) {
        forced_prepared_ = false;
        prepared_for_mis_ = false;
        return false;
    }

    bool dags_match = shared_dags.valid && shared_dags.rc_o == rc_o_ &&
        shared_dags.genbutsu_mask == genbutsu_mask_ && shared_dags.req_eff_mask == req_eff_mask_;
    if (dags_match) {
        for (int t = 0; t < kTileFaces; ++t) {
            if (avail_clamped_[t] > shared_dags.avail_clamped[static_cast<std::size_t>(t)]) {
                dags_match = false;
                break;
            }
        }
    }
    if (dags_match) {
        external_dags_ = shared_dags.dags.data();
        n_target_ = shared_dags.n_target;
        std::memcpy(perm_, shared_dags.perm, sizeof(perm_));
    } else {
        external_dags_ = nullptr;
        n_target_ = 0;
        for (int g = 0; g < 4; ++g) {
            if (detail_v8_mwd::group_mask(req_eff_mask_, g) != 0U) {
                perm_[n_target_++] = g;
            }
        }
        int fill = n_target_;
        for (int g = 0; g < 4; ++g) {
            if (detail_v8_mwd::group_mask(req_eff_mask_, g) == 0U) {
                perm_[fill++] = g;
            }
        }
    }
    assert(n_target_ >= 1);

    nontarget_uses_fast_.fill(false);
    for (int pos = n_target_; pos < 4; ++pos) {
        const int g = perm_[pos];
        nontarget_uses_fast_[static_cast<std::size_t>(g)] =
            (detail_v8_mwd::group_mask(genbutsu_mask_, g) == 0U);
    }

    if (suit_f_base_.size() < static_cast<std::size_t>(3U * kMarkedSuitStateCap)) {
        suit_f_base_.resize(static_cast<std::size_t>(3U * kMarkedSuitStateCap), 0.0);
    }

    same_lb_ = (min_lb_ == max_lb);
    if (same_lb_) {
        log_scale_base_ = max_lb;
    } else {
        const double half_span = 0.5 * (max_lb - min_lb_);
        log_scale_base_ = max_lb - ((half_span < 48.0) ? half_span : 48.0);
    }
    log_scale_forced_ = log_scale_base_;
    forced_rescaled_ = false;

    const bool can_reuse_dora = (dora_export != nullptr) && dora_export->valid &&
        dora_export->rc_o == rc_o_ && dora_export->include_copy_mult == include_copy_mult_ &&
        dora_export->genbutsu_mask == genbutsu_mask_ &&
        dora_export->req_eff_mask == req_eff_mask_ && external_dags_ != nullptr &&
        dora_export->external_dags == external_dags_ && dora_export->n_target == n_target_ &&
        dora_export->log_scale_base == log_scale_base_ &&
        std::memcmp(dora_export->avail_clamped.data(), avail_clamped_, kTileFaces) == 0 &&
        std::memcmp(dora_export->theta.data(), theta.data(), sizeof(double) * kTileFaces) == 0;

    if (can_reuse_dora) {
        for (int t = 0; t < kTileFaces; ++t) {
            eff_cap_forced_[t] = dora_export->eff_cap[t];
            for (int c = 0; c <= 4; ++c) {
                b_pow_forced_[t][c] = dora_export->w0[t][c] + dora_export->w1[t][c];
            }
        }
        for (int pos = n_target_; pos < 4; ++pos) {
            const int g = perm_[pos];
            const bool is_fast = dora_export->nontarget_uses_fast[static_cast<std::size_t>(g)];
            nontarget_uses_fast_[static_cast<std::size_t>(g)] = is_fast;
            const auto* const src = dora_export->nontarget_f[static_cast<std::size_t>(g)];
            double* const dst = (g < 3) ? suit_f_base_ptr(g) : hon_f_base_;
            const int n_layers = (g < 3) ? kSuitRanks : kHonorFaces;
            for (int r = 0; r <= n_layers; ++r) {
                const u16 off = is_fast
                    ? ((g < 3) ? fast_dfa_->suit().layer_off[r] : fast_dfa_->honor().layer_off[r])
                    : ((g < 3) ? aut.suit().layer_off[r] : aut.honor().layer_off[r]);
                const u16 end = is_fast ? ((g < 3) ? fast_dfa_->suit().layer_tot_end[r][rc_o_]
                                                   : fast_dfa_->honor().layer_tot_end[r][rc_o_])
                                        : ((g < 3) ? aut.suit().layer_tot_end[r][rc_o_]
                                                   : aut.honor().layer_tot_end[r][rc_o_]);
                for (u16 u = 0U; u < end; ++u) {
                    const auto& v = src[off + u];
                    dst[off + u] = v[0] + v[1] + v[2] + v[3];
                }
            }
        }
        for (int pos = 0; pos < n_target_; ++pos) {
            const u32 ns = dora_export->target_n_states[static_cast<std::size_t>(pos)];
            assert(ns == active_dag(pos).num_states());
            auto& fw = target_fwd_w_[static_cast<std::size_t>(pos)];
            if (fw.size() < ns) {
                fw.resize(ns, 0.0);
            }
            const auto* const src = dora_export->target_fwd_dora[static_cast<std::size_t>(pos)];
            for (u32 ui = 0U; ui < ns; ++ui) {
                const auto& v = src[ui];
                fw[ui] = v[0] + v[1] + v[2] + v[3];
            }
        }
        run_forced_bwd_from_forward(aut, false);
    } else {
        const bool weights_ok = build_scaled_weights(
            orig_cap_,
            log_scale_base_,
            same_lb_,
            eff_cap_forced_,
            b_pow_forced_
        );
        if (weights_ok) {
            for (int pos = n_target_; pos < 4; ++pos) {
                const int g = perm_[pos];
                const int f_off = detail_v8_mwd::group_face_offset(g);
                if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
                    if (g < 3) {
                        fast_dfa_->suit().forward_dp(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            rc_o_,
                            suit_f_base_ptr(g)
                        );
                    } else {
                        fast_dfa_->honor().forward_dp(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            rc_o_,
                            hon_f_base_
                        );
                    }
                } else {
                    const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                    if (g < 3) {
                        aut.suit().forward_dp(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            gm,
                            rc_o_,
                            suit_f_base_ptr(g)
                        );
                    } else {
                        aut.honor().forward_dp(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            gm,
                            rc_o_,
                            hon_f_base_
                        );
                    }
                }
            }
            run_forced_forward_and_bwd(aut, false);
        } else {
            z_forced_hat_ = detail_v8_mwd::kPosInf;
        }
    }

    const bool provably_empty =
        (z_forced_hat_ == 0.0) && (same_lb_ || (min_lb_ - log_scale_base_ >= -20.0));
    const bool needs_forced_tropical = !provably_empty &&
        (!std::isfinite(z_forced_hat_) || z_forced_hat_ < 1.0e-100 || z_forced_hat_ > 1.0e+100);
    if (needs_forced_tropical) {
        u8 usable_cap_f[kTileFaces] = {};
        double max_log_w_f = detail_v8_mwd::kNegInf;
        if (!run_forced_tropical_max_dp(aut, usable_cap_f, max_log_w_f)) {
            has_forced_ = false;
            z_sc_forced_hat_ = 0.0;
            z_koku_forced_hat_ = 0.0;
            z_forced_hat_ = 0.0;
            log_z_forced_ = detail_v8_mwd::kNegInf;
            prob_forced_ = 0.0;
            return true;
        }
        log_scale_forced_ = max_log_w_f / static_cast<double>(rc_o_);
        if (!build_scaled_weights(
                usable_cap_f,
                log_scale_forced_,
                false,
                eff_cap_forced_,
                b_pow_forced_
            )) {
            has_forced_ = false;
            z_sc_forced_hat_ = 0.0;
            z_koku_forced_hat_ = 0.0;
            z_forced_hat_ = 0.0;
            log_z_forced_ = detail_v8_mwd::kNegInf;
            prob_forced_ = 0.0;
            return true;
        }
        forced_rescaled_ = true;
        run_forced_forward_and_bwd(aut, true);
    }

    if (z_forced_hat_ > 0.0 && std::isfinite(z_forced_hat_)) {
        const double lzf_hat = std::log(z_forced_hat_);
        const double lzf = lzf_hat + static_cast<double>(rc_o_) * log_scale_forced_;
        if (std::isfinite(lzf)) {
            log_z_forced_hat_ = lzf_hat;
            log_z_forced_ = lzf;
            prob_forced_ = 0.0;
            has_forced_ = true;
            return true;
        }
    }

    has_forced_ = false;
    z_sc_forced_hat_ = 0.0;
    z_koku_forced_hat_ = 0.0;
    z_forced_hat_ = 0.0;
    log_z_forced_ = detail_v8_mwd::kNegInf;
    prob_forced_ = 0.0;
    return true;
}
}  // namespace hydra3::v8_joint_dfa
