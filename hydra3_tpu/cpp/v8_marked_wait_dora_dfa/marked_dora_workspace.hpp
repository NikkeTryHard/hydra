#pragma once

namespace hydra3::v8_joint_dfa {
class MarkedDoraWorkspace {
public:
    bool prepare_forced_wait_hv_for_mis(
        const MarkedGenbutsuAutomaton& aut,
        const UnifiedTenpaiDfa& fast_dfa,
        const detail_v8_mwd::SharedTargetPairDags& shared_dags,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        u64 req_wait_mask,
        const u8 dora_mult34[kTileFaces],
        u8 d_meld,
        u8 red_unseen_mask3,
        bool allow_chii = true,
        bool allow_koku = true,
        bool include_copy_mult = true,
        double delta_red = 0.0
    );

    detail_v8_mwd::DoraScalarForwardExport export_scalar_forward() const noexcept;

    bool prepare_forced_wait_hv(
        const MarkedGenbutsuAutomaton& aut,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        u64 req_wait_mask,
        const u8 dora_mult34[kTileFaces],
        u8 d_meld,
        u8 red_unseen_mask3,
        bool allow_chii = true,
        bool allow_koku = true,
        bool include_copy_mult = true,
        double delta_red = 0.0
    );

    void z_dora_buckets_base(double out_z4[4]) const noexcept;

    double log_z_base_total() const noexcept;

    double log_z_forced_hv() const noexcept;

    double prob_forced_hv() const noexcept;

    bool has_forced_hv_hand() const noexcept;

    // Single-thread-per-workspace ownership: mutates internal `mutable` scratch vectors
    // (`rev_term_*`, `rev_edge_*`) while `const`, so callers must not invoke concurrently
    // on the same workspace instance.
    bool sample_forced_hv(
        const MarkedGenbutsuAutomaton& aut,
        u64& rng,
        u8 out_h34[kTileFaces],
        u8& out_red_mask3,
        double* out_log_q_fb = nullptr
    ) const noexcept;

    double eval_log_q_forced_hv(
        const MarkedGenbutsuAutomaton& aut,
        const u8 h34[kTileFaces],
        u8 red_mask3
    ) const noexcept;

private:
    using DoraVec = detail_v8_mwd::DoraVec;

    bool prepared_ = false;
    bool has_forced_hv_ = false;
    bool forced_rescaled_ = false;
    int rc_o_ = 0;
    bool allow_chii_ = false;
    bool allow_koku_ = false;
    bool include_copy_mult_ = true;
    bool same_lb_ = false;
    u64 genbutsu_mask_ = 0ULL;
    u64 req_eff_mask_ = 0ULL;
    u64 gp_mask_ = 0ULL;
    u8 d_meld_ = 0U;
    int d_init_ = 0;
    u8 eff_red_mask3_ = 0U;
    double delta_red_ = 0.0;

    double min_lb_ = detail_v8_mwd::kPosInf;
    double log_scale_base_ = 0.0;
    double log_scale_forced_ = 0.0;
    double z_base_d_hat_[detail_v8_mwd::kNumDoraStates] = {};
    double z_base_total_hat_ = 0.0;
    double log_z_base_total_ = detail_v8_mwd::kNegInf;

    double z_sc_forced_hv_hat_ = 0.0;
    double z_koku_forced_hv_hat_ = 0.0;
    double z_forced_hv_hat_ = 0.0;
    double log_z_forced_hv_hat_ = detail_v8_mwd::kNegInf;
    double log_z_forced_hv_ = detail_v8_mwd::kNegInf;
    double prob_forced_hv_ = 0.0;

    int n_target_ = 0;
    int n_nontarget_suits_ = 0;
    int perm_[4] = {0, 1, 2, 3};
    std::array<int, 3> suit_slot_ = {-1, -1, -1};
    const UnifiedTenpaiDfa* fast_dfa_ = nullptr;
    const detail_v8_mwd::TargetPairDag* external_dags_ = nullptr;
    std::array<bool, 4> nontarget_uses_fast_{};
    bool weights_ok_base_ = false;

    u8 avail_clamped_[kTileFaces] = {};
    u8 orig_cap_[kTileFaces] = {};
    u8 eff_cap_[kTileFaces] = {};
    u8 dora_mult34_[kTileFaces] = {};
    std::array<double, kTileFaces> theta_{};
    double lb_[kTileFaces] = {};
    double w0_[kTileFaces][5] = {};
    double w1_[kTileFaces][5] = {};
    u8 d0_[kTileFaces][5] = {};
    u8 d1_[kTileFaces][5] = {};
    double koku_w_forced_hv_[kKokushiShapes] = {};

    struct alignas(32) ActiveDoraTerm {
        double c0[4];
        double c1[4];
        double c2[4];
        double c3[4];
        u8 scls_g;
        u8 ccls_g;
        u8 scls_gp;
        u8 ccls_gp;
        u8 tot;
    };

    std::vector<DoraVec> suit_f_dora_buf_;
    std::vector<DoraVec> hon_f_dora_buf_;
    std::vector<DoraVec> d_grp_dora_;
    std::array<detail_v8_mwd::TargetPairDag, 4> target_dags_{};
    std::array<std::vector<DoraVec>, 4> target_fwd_dora_{};
    std::vector<ActiveDoraTerm> active_dora_terms_;
    mutable std::vector<u32> rev_term_ti_;
    mutable std::vector<u8> rev_term_dg_;
    mutable std::vector<u8> rev_term_nidx_;
    mutable std::vector<u8> rev_term_tot_;
    mutable std::vector<double> rev_term_w_;
    mutable std::vector<double> rev_edge_w_;
    mutable std::vector<u32> rev_edge_pe_;
    detail_v8_mwd::FlatPairMap pair_map_{};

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

    DoraVec* nontarget_f_dora_ptr(int g) noexcept;

    const DoraVec* nontarget_f_dora_ptr(int g) const noexcept;

    DoraVec& d_grp_dora_at(int pos, int idx, int t) noexcept;

    const DoraVec& d_grp_dora_at(int pos, int idx, int t) const noexcept;

    bool build_dora_weights(const u8 cap_in[kTileFaces], double log_scale, bool same_lb) noexcept;

    void run_pair_dag_forward_dora(int pos);

    void run_dora_forward_all(const MarkedGenbutsuAutomaton& aut, bool compute_base_buckets);

    void run_forced_hv_bwd(const MarkedGenbutsuAutomaton& aut);

    void build_unscaled_log_weights(
        double log_w0[kTileFaces][5],
        double log_w1[kTileFaces][5],
        u8 d0_u[kTileFaces][5],
        u8 d1_u[kTileFaces][5]
    ) const noexcept;

    bool run_base_tropical_max_dp(
        const MarkedGenbutsuAutomaton& aut,
        u8 out_usable_cap[kTileFaces],
        double& out_max_log_w
    );

    template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
    static void forward_tropical_dora_table(
        const hydra3::v8_joint_dfa::
            MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>& tbl,
        const u8* cap_grp,
        const double (*lw0)[5],
        const double (*lw1)[5],
        const u8 (*d0_u)[5],
        const u8 (*d1_u)[5],
        u16 gm,
        int rc_o,
        DoraVec* f_buf
    ) noexcept;

    template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
    static void forward_tropical_dora_fast_table(
        const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
        const u8* cap_grp,
        const double (*lw0)[5],
        const double (*lw1)[5],
        const u8 (*d0_u)[5],
        const u8 (*d1_u)[5],
        int rc_o,
        DoraVec* f_buf
    ) noexcept;

    bool run_forced_hv_tropical_max_dp(
        const MarkedGenbutsuAutomaton& aut,
        u8 out_usable_cap[kTileFaces],
        double& out_max_log_w
    );

    template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
    void backward_usable_caps_dora_impl(
        const hydra3::v8_joint_dfa::
            MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>& tbl,
        const u8* cap_grp,
        const double (*lw0)[5],
        const double (*lw1)[5],
        const u8 (*d0_u)[5],
        const u8 (*d1_u)[5],
        const DoraVec* f_buf,
        const u8* term_dmask,
        u16 gm,
        u8* out_usable_cap
    ) const noexcept;

    template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
    void backward_usable_caps_dora_fast_impl(
        const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
        const u8* cap_grp,
        const double (*lw0)[5],
        const double (*lw1)[5],
        const u8 (*d0_u)[5],
        const u8 (*d1_u)[5],
        const DoraVec* f_buf,
        const u8* term_dmask,
        u8* out_usable_cap
    ) const noexcept;

    void backward_usable_caps_dora_table(
        const MarkedGenbutsuAutomaton& aut,
        int grp_id,
        const u8* cap_grp,
        const double (*lw0)[5],
        const double (*lw1)[5],
        const u8 (*d0_u)[5],
        const u8 (*d1_u)[5],
        const DoraVec* f_buf,
        const u8* term_dmask,
        u16 gm,
        u8* out_usable_cap
    ) const noexcept;

    void tighten_hv_usable_cap(
        const MarkedGenbutsuAutomaton& aut,
        const std::array<std::vector<DoraVec>, 4>& dag_trop,
        std::vector<DoraVec>& f_trop,
        const double log_w0[kTileFaces][5],
        const double log_w1[kTileFaces][5],
        const u8 d0_u[kTileFaces][5],
        const u8 d1_u[kTileFaces][5],
        const u8 eff_orig[kTileFaces],
        u8 out_usable_cap[kTileFaces]
    );
};

inline bool MarkedDoraWorkspace::prepare_forced_wait_hv_for_mis(
    const MarkedGenbutsuAutomaton& aut,
    const UnifiedTenpaiDfa& fast_dfa,
    const detail_v8_mwd::SharedTargetPairDags& shared_dags,
    int rc_o,
    const u8 avail34[kTileFaces],
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    u64 req_wait_mask,
    const u8 dora_mult34[kTileFaces],
    u8 d_meld,
    u8 red_unseen_mask3,
    bool allow_chii,
    bool allow_koku,
    bool include_copy_mult,
    double delta_red
) {
    reset_state();
    if (avail34 == nullptr || dora_mult34 == nullptr ||
        !hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
        return false;
    }
    if (!hydra3::v8_joint_dfa::detail::is_valid_theta_array(theta)) {
        return false;
    }
    if (std::isnan(delta_red) || (std::isinf(delta_red) && delta_red > 0.0)) {
        return false;
    }

    rc_o_ = rc_o;
    allow_chii_ = (rc_o == 13) && allow_chii;
    allow_koku_ = (rc_o == 13) && allow_koku;
    include_copy_mult_ = include_copy_mult;
    genbutsu_mask_ = genbutsu_mask & detail_v8_mwd::kMask34;
    req_eff_mask_ = (req_wait_mask & detail_v8_mwd::kMask34) & ~genbutsu_mask_;
    gp_mask_ = genbutsu_mask_ | req_eff_mask_;
    d_meld_ = d_meld;
    d_init_ = (static_cast<int>(d_meld) >= 3) ? 3 : static_cast<int>(d_meld);
    delta_red_ = delta_red;
    fast_dfa_ = &fast_dfa;
    theta_ = theta;
    std::memcpy(dora_mult34_, dora_mult34, kTileFaces);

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
        return false;
    }

    eff_red_mask3_ = 0U;
    for (int m = 0; m < 3; ++m) {
        if (((red_unseen_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U &&
            orig_cap_[detail_v8_mwd::kRedFaces[m]] > 0U) {
            eff_red_mask3_ = static_cast<u8>(eff_red_mask3_ | (1U << static_cast<unsigned>(m)));
        }
    }

    if (req_eff_mask_ == 0ULL) {
        prepared_ = true;
        has_forced_hv_ = false;
        log_z_forced_hv_ = detail_v8_mwd::kNegInf;
        prob_forced_hv_ = 0.0;
        return true;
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
    n_nontarget_suits_ = 0;
    suit_slot_.fill(-1);
    nontarget_uses_fast_.fill(false);
    for (int pos = n_target_; pos < 4; ++pos) {
        const int g = perm_[pos];
        if (g < 3) {
            suit_slot_[static_cast<std::size_t>(g)] = n_nontarget_suits_++;
        }
        nontarget_uses_fast_[static_cast<std::size_t>(g)] =
            (detail_v8_mwd::group_mask(genbutsu_mask_, g) == 0U);
    }

    const std::size_t need_suit_buf =
        static_cast<std::size_t>(n_nontarget_suits_) * kMarkedSuitStateCap;
    if (suit_f_dora_buf_.size() < need_suit_buf) {
        suit_f_dora_buf_.resize(need_suit_buf);
    }

    same_lb_ = (min_lb_ == max_lb) && (delta_red_ == 0.0);
    if (same_lb_) {
        log_scale_base_ = max_lb;
    } else {
        const double half_span = 0.5 * (max_lb - min_lb_);
        log_scale_base_ = max_lb - ((half_span < 48.0) ? half_span : 48.0);
    }
    log_scale_forced_ = log_scale_base_;
    forced_rescaled_ = false;

    weights_ok_base_ = build_dora_weights(orig_cap_, log_scale_base_, same_lb_);
    if (weights_ok_base_) {
        run_dora_forward_all(aut, false);
        run_forced_hv_bwd(aut);
    } else {
        z_forced_hv_hat_ = detail_v8_mwd::kPosInf;
    }

    const bool forced_provably_empty = weights_ok_base_ && (z_forced_hv_hat_ == 0.0) &&
        (same_lb_ || (min_lb_ - log_scale_base_ >= -20.0 && delta_red_ >= -20.0));
    const bool needs_forced_tropical = !forced_provably_empty &&
        (!weights_ok_base_ || !std::isfinite(z_forced_hv_hat_) || z_forced_hv_hat_ < 1.0e-100 ||
         z_forced_hv_hat_ > 1.0e+100);
    if (needs_forced_tropical) {
        weights_ok_base_ = false;
        u8 usable_cap_hv[kTileFaces] = {};
        double max_log_w_hv = detail_v8_mwd::kNegInf;
        if (!run_forced_hv_tropical_max_dp(aut, usable_cap_hv, max_log_w_hv)) {
            prepared_ = true;
            has_forced_hv_ = false;
            z_sc_forced_hv_hat_ = 0.0;
            z_koku_forced_hv_hat_ = 0.0;
            z_forced_hv_hat_ = 0.0;
            log_z_forced_hv_ = detail_v8_mwd::kNegInf;
            prob_forced_hv_ = 0.0;
            return true;
        }
        log_scale_forced_ = max_log_w_hv / static_cast<double>(rc_o_);
        if (!build_dora_weights(usable_cap_hv, log_scale_forced_, false)) {
            prepared_ = true;
            has_forced_hv_ = false;
            z_sc_forced_hv_hat_ = 0.0;
            z_koku_forced_hv_hat_ = 0.0;
            z_forced_hv_hat_ = 0.0;
            log_z_forced_hv_ = detail_v8_mwd::kNegInf;
            prob_forced_hv_ = 0.0;
            return true;
        }
        forced_rescaled_ = true;
        run_dora_forward_all(aut, false);
        run_forced_hv_bwd(aut);
    }

    prepared_ = true;
    if (z_forced_hv_hat_ > 0.0 && std::isfinite(z_forced_hv_hat_)) {
        const double lzf_hat = std::log(z_forced_hv_hat_);
        const double lzf = lzf_hat + static_cast<double>(rc_o_) * log_scale_forced_;
        if (std::isfinite(lzf)) {
            log_z_forced_hv_hat_ = lzf_hat;
            log_z_forced_hv_ = lzf;
            prob_forced_hv_ = 0.0;
            has_forced_hv_ = true;
            return true;
        }
    }

    has_forced_hv_ = false;
    z_sc_forced_hv_hat_ = 0.0;
    z_koku_forced_hv_hat_ = 0.0;
    z_forced_hv_hat_ = 0.0;
    log_z_forced_hv_ = detail_v8_mwd::kNegInf;
    prob_forced_hv_ = 0.0;
    return true;
}

inline detail_v8_mwd::DoraScalarForwardExport MarkedDoraWorkspace::
    export_scalar_forward() const noexcept {
    detail_v8_mwd::DoraScalarForwardExport out{};
    if (!prepared_ || !weights_ok_base_ || forced_rescaled_ || delta_red_ != 0.0 ||
        req_eff_mask_ == 0ULL || external_dags_ == nullptr) {
        return out;
    }
    out.valid = true;
    out.rc_o = rc_o_;
    out.include_copy_mult = include_copy_mult_;
    out.genbutsu_mask = genbutsu_mask_;
    out.req_eff_mask = req_eff_mask_;
    out.log_scale_base = log_scale_base_;
    out.external_dags = external_dags_;
    out.n_target = n_target_;
    for (int g = 0; g < 4; ++g) {
        out.nontarget_uses_fast[g] = nontarget_uses_fast_[static_cast<std::size_t>(g)];
    }
    std::memcpy(out.avail_clamped.data(), avail_clamped_, kTileFaces);
    out.theta = theta_;
    out.eff_cap = eff_cap_;
    out.w0 = w0_;
    out.w1 = w1_;
    for (int pos = n_target_; pos < 4; ++pos) {
        const int g = perm_[pos];
        out.nontarget_f[g] = nontarget_f_dora_ptr(g);
    }
    for (int pos = 0; pos < n_target_; ++pos) {
        const auto& fw = target_fwd_dora_[static_cast<std::size_t>(pos)];
        out.target_fwd_dora[pos] = fw.data();
        out.target_n_states[pos] = active_dag(pos).num_states();
    }
    return out;
}
}  // namespace hydra3::v8_joint_dfa
