#pragma once

namespace hydra3::v8_joint_dfa {

// Measures the exact minimized 5-symbol (c in 0..4) marked suit DFA state count & LUT size
// specialized to a single fixed 9-bit suit genbutsu mask (Report #4 section 4 census).
inline MarkedSuitDfaCensus measure_fixed_mask_marked_suit_dfa(u16 suit_g_mask) {
    std::vector<u64> states[kSuitRanks + 1];
    std::vector<u8> raw_tot[kSuitRanks + 1];
    std::vector<std::array<i32, 5>> raw_trans[kSuitRanks];
    states[0].push_back(detail::pack_marked_suit_key(1U, 0U, 0U, 0U, 0U, 0U, kMChiiAllPairs, 0U));
    raw_tot[0].push_back(0U);

    for (int r = 0; r < kSuitRanks; ++r) {
        const bool is_forb = ((suit_g_mask >> static_cast<unsigned>(r)) & 1U) != 0U;
        const std::size_t n = states[r].size();
        raw_trans[r].resize(n);
        std::unordered_map<u64, i32> nxt_map;
        nxt_map.reserve(n * 4U + 16U);
        for (std::size_t sid = 0U; sid < n; ++sid) {
            const u64 pk = states[r][sid];
            const u16 c0 = static_cast<u16>(pk & 0x1FFULL);
            const u16 cp = static_cast<u16>((pk >> 9U) & 0x1FFULL);
            const u16 w0 = static_cast<u16>((pk >> 18U) & 0x1FFULL);
            const u16 wp = static_cast<u16>((pk >> 27U) & 0x1FFULL);
            const u16 w0f = static_cast<u16>((pk >> 36U) & 0x1FFULL);
            const u16 wpf = static_cast<u16>((pk >> 45U) & 0x1FFULL);
            const u8 ch = static_cast<u8>((pk >> 54U) & 3U);
            const u8 tot = static_cast<u8>((pk >> 56U) & 15U);

            for (int c = 0; c <= 4; ++c) {
                if (static_cast<int>(tot) + c > kMaxConcealed) {
                    raw_trans[r][sid][static_cast<std::size_t>(c)] = -1;
                    continue;
                }
                u16 nc0 = 0U;
                u16 ncp = 0U;
                u16 nw0 = 0U;
                u16 nwp = 0U;
                u16 nw0f = 0U;
                u16 nwpf = 0U;
                detail::step_marked_suit_std(
                    c0,
                    cp,
                    w0,
                    wp,
                    w0f,
                    wpf,
                    c,
                    is_forb,
                    nc0,
                    ncp,
                    nw0,
                    nwp,
                    nw0f,
                    nwpf
                );
                const u8 nch = detail::step_marked_chii(ch, c, is_forb);
                if (nc0 == 0U && ncp == 0U && nw0 == 0U && nwp == 0U && nw0f == 0U && nwpf == 0U &&
                    nch == kMChiiDead) {
                    raw_trans[r][sid][static_cast<std::size_t>(c)] = -1;
                    continue;
                }
                const u8 ntot = static_cast<u8>(tot + c);
                const u64 nkey =
                    detail::pack_marked_suit_key(nc0, ncp, nw0, nwp, nw0f, nwpf, nch, ntot);
                const auto [it, ins] =
                    nxt_map.emplace(nkey, static_cast<i32>(states[r + 1].size()));
                if (ins) {
                    states[r + 1].push_back(nkey);
                    raw_tot[r + 1].push_back(ntot);
                }
                raw_trans[r][sid][static_cast<std::size_t>(c)] = it->second;
            }
        }
    }

    u32 raw_total = 0U;
    for (int r = 0; r <= kSuitRanks; ++r) {
        raw_total += static_cast<u32>(states[r].size());
    }

    const std::size_t fn = states[kSuitRanks].size();
    std::vector<i32> raw_term_id(fn, -1);
    std::vector<hydra3::v8_dfa::TermInfo> raw_terms;
    std::unordered_map<u32, i32> tmap;
    for (std::size_t sid = 0U; sid < fn; ++sid) {
        const u64 pk = states[kSuitRanks][sid];
        const u16 c0 = static_cast<u16>(pk & 0x1FFULL);
        const u16 cp = static_cast<u16>((pk >> 9U) & 0x1FFULL);
        const u16 w0 = static_cast<u16>((pk >> 18U) & 0x1FFULL);
        const u16 wp = static_cast<u16>((pk >> 27U) & 0x1FFULL);
        const u16 w0f = static_cast<u16>((pk >> 36U) & 0x1FFULL);
        const u16 wpf = static_cast<u16>((pk >> 45U) & 0x1FFULL);
        const u8 ch = static_cast<u8>((pk >> 54U) & 3U);
        const u8 tot = static_cast<u8>((pk >> 56U) & 15U);
        raw_term_id[sid] = detail::intern_marked_terminal(
            detail::classify_marked_suit_std(c0, cp, w0, wp, w0f, wpf, tot),
            ch,
            tot,
            tmap,
            raw_terms
        );
    }

    std::vector<i32> min_id[kSuitRanks + 1];
    min_id[kSuitRanks] = raw_term_id;
    u32 layer_sizes[kSuitRanks + 1] = {};
    layer_sizes[kSuitRanks] = static_cast<u32>(raw_terms.size());
    u32 max_w = layer_sizes[kSuitRanks];
    u32 total_edges = 0U;

    for (int r = kSuitRanks - 1; r >= 0; --r) {
        const std::size_t raw_n = raw_trans[r].size();
        min_id[r].assign(raw_n, -1);
        std::unordered_map<detail::Sig5U16, u16, detail::Sig5U16Hash> sig_map;
        sig_map.reserve(raw_n * 2U + 16U);
        for (std::size_t sid = 0U; sid < raw_n; ++sid) {
            detail::Sig5U16 sig;
            sig.row.fill(kMarkedDeadState);
            u32 live_e = 0U;
            for (int c = 0; c <= 4; ++c) {
                const i32 rn = raw_trans[r][sid][static_cast<std::size_t>(c)];
                if (rn >= 0) {
                    const i32 mn = min_id[r + 1][static_cast<std::size_t>(rn)];
                    if (mn >= 0) {
                        sig.row[static_cast<std::size_t>(c)] = static_cast<u16>(mn);
                        ++live_e;
                    }
                }
            }
            if (live_e == 0U) {
                continue;
            }
            const auto [it, ins] = sig_map.emplace(sig, static_cast<u16>(sig_map.size()));
            if (ins) {
                total_edges += live_e;
            }
            min_id[r][sid] = static_cast<i32>(it->second);
        }
        layer_sizes[r] = static_cast<u32>(sig_map.size());
        if (layer_sizes[r] > max_w) {
            max_w = layer_sizes[r];
        }
    }

    u32 min_states = 0U;
    for (int r = 0; r <= kSuitRanks; ++r) {
        min_states += layer_sizes[r];
    }
    const u32 fwd_states = min_states - layer_sizes[kSuitRanks];
    const u32 num_terms = layer_sizes[kSuitRanks];
    const std::size_t fwd_elem_bytes = (max_w < 255U) ? sizeof(u8) : sizeof(u16);
    const std::size_t roff_cnt = static_cast<std::size_t>(min_states - layer_sizes[0]) +
        static_cast<std::size_t>(kSuitRanks);
    const std::size_t lut_bytes = static_cast<std::size_t>(fwd_states) * 5U * fwd_elem_bytes +
        static_cast<std::size_t>(min_states) * sizeof(u8) + roff_cnt * sizeof(u16) +
        static_cast<std::size_t>(total_edges) * sizeof(u16) +
        static_cast<std::size_t>(num_terms) * sizeof(hydra3::v8_dfa::TermInfo);

    return MarkedSuitDfaCensus{
        raw_total,
        min_states,
        fwd_states,
        max_w,
        total_edges,
        num_terms,
        lut_bytes,
    };
}

// Dense L1d-compact root forward DP cache for MarkedGenbutsuWorkspace.
// All 4 groups (3 suits + 1 honor) are packed contiguously into `f_buf` using per-group
// `grp_off[0..4]` and per-layer `layer_off[g][0..n_layers+1]` sized strictly to each group's
// active table (`fast_dfa_` when `group_uses_fast[g]`, else marked table) and active tile bound
// `[0 .. layer_tot_end[r][rc_o])` while preserving exact intra-layer DFA state IDs.
// For 3 fast suits + 1 fast honor at rc_o=13, active DP storage is 3,454 doubles (26.98 KiB),
// 5.18x smaller than fixed 3 * kMarkedSuitStateCap + kMarkedHonorStateCap (139.75 KiB).
struct MarkedRootDpCache {
    bool valid = false;
    int rc_o = 0;
    bool include_copy_mult = true;
    bool same_lb = false;
    u64 genbutsu_mask = 0ULL;
    double log_scale = 0.0;
    double min_lb = detail::kPosInf;
    bool group_uses_fast[4] = {};
    u32 grp_off[5] = {};
    u16 layer_off[4][kSuitRanks + 2] = {};
    std::array<double, kTileFaces> theta{};
    u8 root_avail[kTileFaces] = {};
    u8 root_orig_cap[kTileFaces] = {};
    u8 root_eff_cap[kTileFaces] = {};
    double root_exact_lbh[kTileFaces] = {};
    double root_bh_pow[kTileFaces][5] = {};
    double root_b_pow[kTileFaces][5] = {};
    double root_log_b_pow[kTileFaces][5] = {};
    std::vector<double> f_buf;

    const double* grp_f_ptr(int g) const noexcept {
        return f_buf.data() + grp_off[g];
    }

    double* grp_f_ptr(int g) noexcept {
        return f_buf.data() + grp_off[g];
    }

    const u16* grp_layer_off(int g) const noexcept {
        return layer_off[g];
    }

    const double* suit_f_ptr(int m) const noexcept {
        return grp_f_ptr(m);
    }

    double* suit_f_ptr(int m) noexcept {
        return grp_f_ptr(m);
    }

    const double* hon_f_ptr() const noexcept {
        return grp_f_ptr(3);
    }

    std::size_t active_f_doubles() const noexcept {
        return static_cast<std::size_t>(grp_off[4]);
    }
};

// Reusable exact forward-backward workspace for MarkedGenbutsuAutomaton with per-group
// L1-resident UnifiedTenpaiAutomaton selection (whenever group_g_mask == 0), root-level
// prefix/full-suit DP memoization, tropical (max, +) fallback, exact copy-multiplicity
// support, exact sampling, eval_log_q, and exact marginals.
class MarkedGenbutsuWorkspace {
public:
    bool prepare(
        const MarkedGenbutsuAutomaton& dfa,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        bool allow_chiitoi = true,
        bool allow_kokushi = true,
        bool include_copy_multiplicity = true,
        const UnifiedTenpaiDfa* fast_dfa = &UnifiedTenpaiDfa::global()
    );

    void capture_root_cache(MarkedRootDpCache& cache) const;

    bool prepare_from_root_cache(
        const MarkedGenbutsuAutomaton& dfa,
        const UnifiedTenpaiDfa& fast_dfa,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        bool allow_chiitoi,
        bool allow_kokushi,
        bool include_copy_multiplicity,
        const MarkedRootDpCache& cache
    );

    bool has_valid_hand() const noexcept;

    double log_z_total() const noexcept;

    bool sample(
        const MarkedGenbutsuAutomaton& dfa,
        u64& rng,
        u8 out_h34[kTileFaces],
        double* out_log_q_fb = nullptr
    ) const noexcept;

    double eval_log_q(const MarkedGenbutsuAutomaton& dfa, const u8 h34[kTileFaces]) const noexcept;

    bool compute_face_marginals(
        const MarkedGenbutsuAutomaton& dfa,
        double out_e_cnt[kTileFaces]
    ) const noexcept;

    bool compute_face_marginals(double out_e_cnt[kTileFaces]) const noexcept;

private:
    const MarkedGenbutsuAutomaton* dfa_ = nullptr;
    const UnifiedTenpaiDfa* fast_dfa_ = nullptr;
    const MarkedRootDpCache* root_cache_ = nullptr;
    bool prepared_ = false;
    bool used_tropical_ = false;
    int rc_o_ = 0;
    bool allow_chii_ = false;
    bool allow_koku_ = false;
    bool include_copy_mult_ = true;
    bool same_lb_ = false;
    u64 genbutsu_mask_ = 0ULL;
    double min_lb_ = detail::kPosInf;
    double log_scale_ = 0.0;
    double z_std_chii_hat_ = 0.0;
    double z_koku_hat_ = 0.0;
    double z_total_hat_ = 0.0;
    double log_z_total_hat_ = detail::kNegInf;
    bool group_uses_fast_[4] = {};
    int grp_prefix_len_[4] = {};

    u8 avail_clamped_[kTileFaces] = {};
    u8 orig_cap_[kTileFaces] = {};
    u8 eff_cap_[kTileFaces] = {};
    std::array<double, kTileFaces> theta_{};
    double exact_lbh_[kTileFaces] = {};
    double bh_pow_[kTileFaces][5] = {};
    double b_pow_[kTileFaces][5] = {};
    double log_b_pow_[kTileFaces][5] = {};

    std::vector<double> f_buf_;
    u32 grp_off_[5] = {};
    u16 local_layer_off_[4][kSuitRanks + 2] = {};
    double group_dp_[5][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
    double koku_w_[kKokushiShapes] = {};

    double* grp_f_ptr(int g) noexcept;

    const double* grp_f_ptr(int g) const noexcept;

    const double* grp_term_ptr(int g) const noexcept;

    void configure_full_compact_layout(const MarkedGenbutsuAutomaton& dfa);

    // Pack only dirty suffix layers (r > prefix_len, or 0..n_layers when prefix_len == 0)
    // contiguously from f_buf_.data() + 0 so per-world writes stay L1d-resident.
    void configure_suffix_compact_layout(const MarkedRootDpCache& cache);

    u16 group_term_off(const MarkedGenbutsuAutomaton& dfa, int g) const noexcept;

    const hydra3::v8_dfa::TermInfo* group_terms(
        const MarkedGenbutsuAutomaton& dfa,
        int g
    ) const noexcept;

    u16 group_term_end(const MarkedGenbutsuAutomaton& dfa, int g, int max_tot) const noexcept;

    bool build_scaled_weights(
        const u8 cap_in[kTileFaces],
        const double lb[kTileFaces],
        bool same_lb
    ) noexcept;

    void run_forward_all(const MarkedGenbutsuAutomaton& dfa) noexcept;

    void run_forward_all_cached(
        const MarkedGenbutsuAutomaton& dfa,
        const MarkedRootDpCache& cache
    ) noexcept;

    bool run_tropical_max_dp(
        const MarkedGenbutsuAutomaton& dfa,
        const u8 orig_cap[kTileFaces],
        const double lb[kTileFaces],
        u8 out_usable_cap[kTileFaces],
        double& out_max_log_w
    );

    void run_group_dp(const MarkedGenbutsuAutomaton& dfa) noexcept;

    void run_kokushi_dp() noexcept;

    void sample_kokushi(u64& rng, u8 out_h34[kTileFaces], double* out_log_q_fb) const noexcept;

    void sample_group_terminals(
        const MarkedGenbutsuAutomaton& dfa,
        u64& rng,
        u8 out_q[4],
        double* out_log_q_fb
    ) const noexcept;
};

inline bool MarkedGenbutsuWorkspace::prepare(
    const MarkedGenbutsuAutomaton& dfa,
    int rc_o,
    const u8 avail34[kTileFaces],
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    bool allow_chiitoi,
    bool allow_kokushi,
    bool include_copy_multiplicity,
    const UnifiedTenpaiDfa* fast_dfa
) {
    dfa_ = nullptr;
    fast_dfa_ = fast_dfa;
    root_cache_ = nullptr;
    prepared_ = false;
    used_tropical_ = false;
    rc_o_ = 0;
    allow_chii_ = false;
    allow_koku_ = false;
    include_copy_mult_ = include_copy_multiplicity;
    same_lb_ = false;
    genbutsu_mask_ = genbutsu_mask;
    min_lb_ = detail::kPosInf;
    log_scale_ = 0.0;
    z_std_chii_hat_ = 0.0;
    z_koku_hat_ = 0.0;
    z_total_hat_ = 0.0;
    log_z_total_hat_ = detail::kNegInf;
    for (int g = 0; g < 4; ++g) {
        group_uses_fast_[g] = false;
        grp_prefix_len_[g] = 0;
    }

    if (avail34 == nullptr || !hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
        return false;
    }
    if (!detail::is_valid_theta_array(theta)) {
        return false;
    }
    theta_ = theta;
    rc_o_ = rc_o;
    allow_chii_ = (rc_o == 13) && allow_chiitoi;
    allow_koku_ = (rc_o == 13) && allow_kokushi;

    if (fast_dfa_ != nullptr) {
        for (int m = 0; m < 3; ++m) {
            const u16 gm =
                static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
            group_uses_fast_[m] = (gm == 0U);
        }
        const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
        group_uses_fast_[3] = (hgm == 0U);
    }

    configure_full_compact_layout(dfa);

    double lb[kTileFaces];
    double min_lb = detail::kPosInf;
    double max_lb = detail::kNegInf;
    int usable_tiles = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        const u8 cap = (avail34[t] > 4U) ? 4U : avail34[t];
        avail_clamped_[t] = cap;
        const double th = theta[static_cast<std::size_t>(t)];
        if (cap > 0U && std::isfinite(th)) {
            orig_cap_[t] = cap;
            lb[t] = th;
            min_lb = (th < min_lb) ? th : min_lb;
            max_lb = (th > max_lb) ? th : max_lb;
            usable_tiles += static_cast<int>(cap);
        } else {
            orig_cap_[t] = 0U;
            lb[t] = detail::kNegInf;
        }
    }
    if (usable_tiles < rc_o_ || !std::isfinite(max_lb)) {
        return false;
    }

    min_lb_ = min_lb;
    same_lb_ = (min_lb == max_lb);
    if (same_lb_) {
        log_scale_ = max_lb;
    } else {
        const double half_span = 0.5 * (max_lb - min_lb);
        log_scale_ = max_lb - ((half_span < 48.0) ? half_span : 48.0);
    }

    bool weights_ok = build_scaled_weights(orig_cap_, lb, same_lb_);
    if (weights_ok) {
        run_forward_all(dfa);
    }

    const bool provably_empty =
        weights_ok && (z_total_hat_ == 0.0) && (same_lb_ || (min_lb - log_scale_ >= -20.0));
    const bool needs_tropical = !provably_empty &&
        (!weights_ok || !std::isfinite(z_total_hat_) || z_total_hat_ < 1.0e-100 ||
         z_total_hat_ > 1.0e+100);
    if (needs_tropical) {
        used_tropical_ = true;
        u8 usable_cap[kTileFaces] = {};
        double max_valid_log_w = detail::kNegInf;
        if (!run_tropical_max_dp(dfa, orig_cap_, lb, usable_cap, max_valid_log_w)) {
            z_std_chii_hat_ = 0.0;
            z_koku_hat_ = 0.0;
            z_total_hat_ = 0.0;
            return false;
        }
        log_scale_ = max_valid_log_w / static_cast<double>(rc_o_);
        if (!build_scaled_weights(usable_cap, lb, false)) {
            z_std_chii_hat_ = 0.0;
            z_koku_hat_ = 0.0;
            z_total_hat_ = 0.0;
            return false;
        }
        run_forward_all(dfa);
    }

    if (z_total_hat_ > 0.0 && std::isfinite(z_total_hat_)) {
        const double lzh = std::log(z_total_hat_);
        if (std::isfinite(lzh + static_cast<double>(rc_o_) * log_scale_)) {
            log_z_total_hat_ = lzh;
            dfa_ = &dfa;
            prepared_ = true;
            return true;
        }
    }
    z_std_chii_hat_ = 0.0;
    z_koku_hat_ = 0.0;
    z_total_hat_ = 0.0;
    return false;
}

inline void MarkedGenbutsuWorkspace::capture_root_cache(MarkedRootDpCache& cache) const {
    cache.valid = false;
    if (!prepared_ || used_tropical_ || dfa_ == nullptr || root_cache_ != nullptr) {
        return;
    }
    const std::size_t need = static_cast<std::size_t>(grp_off_[4]);
    if (cache.f_buf.size() < need) {
        cache.f_buf.resize(need, 0.0);
    }
    cache.rc_o = rc_o_;
    cache.include_copy_mult = include_copy_mult_;
    cache.same_lb = same_lb_;
    cache.genbutsu_mask = genbutsu_mask_;
    cache.log_scale = log_scale_;
    cache.min_lb = min_lb_;
    for (int g = 0; g < 4; ++g) {
        cache.group_uses_fast[g] = group_uses_fast_[g];
    }
    std::memcpy(cache.grp_off, grp_off_, sizeof(cache.grp_off));
    std::memcpy(cache.layer_off, local_layer_off_, sizeof(cache.layer_off));
    cache.theta = theta_;
    std::memcpy(cache.root_avail, avail_clamped_, sizeof(cache.root_avail));
    std::memcpy(cache.root_orig_cap, orig_cap_, sizeof(cache.root_orig_cap));
    std::memcpy(cache.root_eff_cap, eff_cap_, sizeof(cache.root_eff_cap));
    std::memcpy(cache.root_exact_lbh, exact_lbh_, sizeof(cache.root_exact_lbh));
    std::memcpy(cache.root_bh_pow, bh_pow_, sizeof(cache.root_bh_pow));
    std::memcpy(cache.root_b_pow, b_pow_, sizeof(cache.root_b_pow));
    std::memcpy(cache.root_log_b_pow, log_b_pow_, sizeof(cache.root_log_b_pow));
    if (need > 0U) {
        std::memcpy(cache.f_buf.data(), f_buf_.data(), need * sizeof(double));
    }
    cache.valid = true;
}
}  // namespace hydra3::v8_joint_dfa
