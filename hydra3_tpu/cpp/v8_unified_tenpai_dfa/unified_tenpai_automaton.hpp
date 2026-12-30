#pragma once

namespace hydra3::v8_dfa {

class UnifiedTenpaiAutomaton {
public:
    UnifiedTenpaiAutomaton() {
        build_suit_dfa();
        build_honor_dfa();
        build_agg_tables();
    }

    static const UnifiedTenpaiAutomaton& global() {
        static const UnifiedTenpaiAutomaton instance;
        return instance;
    }

    const SuitDfaTable& suit() const noexcept {
        return suit_;
    }

    const HonorDfaTable& honor() const noexcept {
        return honor_;
    }

    u8 fwd_agg(int cmode, u8 agg, u8 scls, u8 ccls) const noexcept {
        return fwd_agg_trans_[cmode][agg][scls][ccls];
    }

    u32 rev_agg_mask(int cmode, u8 next_agg, u8 scls, u8 ccls) const noexcept {
        return rev_agg_mask_[cmode][next_agg][scls][ccls];
    }

    std::size_t used_table_bytes() const noexcept {
        return suit_.used_table_bytes() + honor_.used_table_bytes() + sizeof(fwd_agg_trans_) +
            sizeof(rev_agg_mask_);
    }

    bool accepts_std_or_chii_checked(const u8 h34[kTileFaces], int rc_o) const noexcept {
        const bool allow_chii = (rc_o == 13);
        const int cmode = allow_chii ? 1 : 0;
        u8 agg = allow_chii ? 0U : 2U;
        for (int m = 0; m < 3; ++m) {
            const u8 tid = suit_.trace_terminal(h34 + m * 9);
            if (tid == kDeadState) {
                return false;
            }
            const TermInfo ti = suit_.terms[tid];
            agg = fwd_agg_trans_[cmode][agg][ti.std_cls][ti.chii_cls];
            if (agg == kAggBothDead) {
                return false;
            }
        }
        const u8 htid = honor_.trace_terminal(h34 + 27);
        if (htid == kDeadState) {
            return false;
        }
        const TermInfo hti = honor_.terms[htid];
        agg = fwd_agg_trans_[cmode][agg][hti.std_cls][hti.chii_cls];
        return agg != kAggBothDead && detail::is_agg_accepting(agg, allow_chii);
    }

    bool accepts(const u8 h34[kTileFaces], int rc_o) const noexcept {
        if (!detail::is_valid_rc_o(rc_o)) {
            return false;
        }
        int tot = 0;
        for (int t = 0; t < kTileFaces; ++t) {
            if (h34[t] > 4U) {
                return false;
            }
            tot += static_cast<int>(h34[t]);
        }
        if (tot != rc_o) {
            return false;
        }
        if (accepts_std_or_chii_checked(h34, rc_o)) {
            return true;
        }
        return (rc_o == 13) && detail::accepts_kokushi_checked(h34);
    }

private:
    SuitDfaTable suit_{};
    HonorDfaTable honor_{};
    u8 fwd_agg_trans_[2][kNumLiveAgg][kNumStdCls][kNumChiiCls] = {};
    u32 rev_agg_mask_[2][kNumLiveAgg][kNumStdCls][kNumChiiCls] = {};

    static u64 pack_suit_key(u64 st, u8 ch, u8 tot) noexcept {
        return st | (static_cast<u64>(ch) << 36U) | (static_cast<u64>(tot) << 38U);
    }

    void build_suit_dfa() {
        std::vector<u64> states[kSuitRanks + 1];
        std::vector<u8> raw_tot[kSuitRanks + 1];
        std::vector<std::array<i32, 5>> raw_trans[kSuitRanks];
        states[0].push_back(pack_suit_key(1ULL, kChiiAllPairs, 0U));
        raw_tot[0].push_back(0U);

        for (int r = 0; r < kSuitRanks; ++r) {
            const std::size_t n = states[r].size();
            raw_trans[r].resize(n);
            std::unordered_map<u64, i32> nxt_map;
            nxt_map.reserve(n * 4U + 32U);
            for (std::size_t sid = 0U; sid < n; ++sid) {
                const u64 packed = states[r][sid];
                const u64 st = packed & ((1ULL << 36U) - 1ULL);
                const u8 ch = static_cast<u8>((packed >> 36U) & 3U);
                const u8 tot = static_cast<u8>((packed >> 38U) & 15U);
                for (int c = 0; c <= 4; ++c) {
                    if (static_cast<int>(tot) + c > kMaxConcealed) {
                        raw_trans[r][sid][static_cast<std::size_t>(c)] = -1;
                        continue;
                    }
                    const u64 nst = detail::step_suit_std(st, c);
                    const u8 nch = detail::step_chii(ch, c);
                    if (nst == 0ULL && nch == kChiiDead) {
                        raw_trans[r][sid][static_cast<std::size_t>(c)] = -1;
                        continue;
                    }
                    const u8 ntot = static_cast<u8>(tot + c);
                    const u64 nkey = pack_suit_key(nst, nch, ntot);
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

        const std::size_t fn = states[kSuitRanks].size();
        std::vector<i32> raw_term_id(fn, -1);
        std::vector<TermInfo> raw_terms;
        std::unordered_map<u32, i32> tmap;
        for (std::size_t sid = 0U; sid < fn; ++sid) {
            const u64 packed = states[kSuitRanks][sid];
            const u64 st = packed & ((1ULL << 36U) - 1ULL);
            const u8 ch = static_cast<u8>((packed >> 36U) & 3U);
            const u8 tot = static_cast<u8>((packed >> 38U) & 15U);
            raw_term_id[sid] = detail::intern_terminal(
                detail::classify_suit_std(st, tot),
                ch,
                tot,
                tmap,
                raw_terms
            );
        }
        suit_.build_from_raw(raw_trans, raw_tot, raw_term_id, raw_terms);
    }

    void build_honor_dfa() {
        std::vector<u16> states[kHonorFaces + 1];
        std::vector<u8> raw_tot[kHonorFaces + 1];
        std::vector<std::array<i32, 5>> raw_trans[kHonorFaces];
        states[0].push_back(0U);
        raw_tot[0].push_back(0U);

        for (int j = 0; j < kHonorFaces; ++j) {
            const std::size_t n = states[j].size();
            raw_trans[j].resize(n);
            std::unordered_map<u16, i32> nxt_map;
            nxt_map.reserve(n * 4U + 16U);
            for (std::size_t sid = 0U; sid < n; ++sid) {
                const u16 packed = states[j][sid];
                const u8 sh = static_cast<u8>(packed & 7U);
                const u8 ch = static_cast<u8>((packed >> 3U) & 3U);
                const u8 tot = static_cast<u8>((packed >> 5U) & 15U);
                for (int c = 0; c <= 4; ++c) {
                    if (static_cast<int>(tot) + c > kMaxConcealed) {
                        raw_trans[j][sid][static_cast<std::size_t>(c)] = -1;
                        continue;
                    }
                    const u8 nsh = detail::step_hon_std(sh, c);
                    const u8 nch = detail::step_chii(ch, c);
                    if (nsh == 4U && nch == kChiiDead) {
                        raw_trans[j][sid][static_cast<std::size_t>(c)] = -1;
                        continue;
                    }
                    const u8 ntot = static_cast<u8>(tot + c);
                    const u16 nkey = static_cast<u16>(
                        static_cast<unsigned>(nsh) | (static_cast<unsigned>(nch) << 3U) |
                        (static_cast<unsigned>(ntot) << 5U)
                    );
                    const auto [it, ins] =
                        nxt_map.emplace(nkey, static_cast<i32>(states[j + 1].size()));
                    if (ins) {
                        states[j + 1].push_back(nkey);
                        raw_tot[j + 1].push_back(ntot);
                    }
                    raw_trans[j][sid][static_cast<std::size_t>(c)] = it->second;
                }
            }
        }

        const std::size_t fn = states[kHonorFaces].size();
        std::vector<i32> raw_term_id(fn, -1);
        std::vector<TermInfo> raw_terms;
        std::unordered_map<u32, i32> tmap;
        for (std::size_t sid = 0U; sid < fn; ++sid) {
            const u16 packed = states[kHonorFaces][sid];
            const u8 sh = static_cast<u8>(packed & 7U);
            const u8 ch = static_cast<u8>((packed >> 3U) & 3U);
            const u8 tot = static_cast<u8>((packed >> 5U) & 15U);
            raw_term_id[sid] =
                detail::intern_terminal(detail::classify_hon_std(sh), ch, tot, tmap, raw_terms);
        }
        honor_.build_from_raw(raw_trans, raw_tot, raw_term_id, raw_terms);
    }

    void build_agg_tables() noexcept {
        std::memset(rev_agg_mask_, 0, sizeof(rev_agg_mask_));
        for (int cmode = 0; cmode < 2; ++cmode) {
            const bool allow_chii = (cmode == 1);
            for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
                for (u8 sc = 0U; sc < kNumStdCls; ++sc) {
                    for (u8 cc = 0U; cc < kNumChiiCls; ++cc) {
                        const u8 nagg = detail::merge_agg(agg, sc, cc, allow_chii);
                        fwd_agg_trans_[cmode][agg][sc][cc] = nagg;
                        if (nagg < kNumLiveAgg && (allow_chii || (agg % 3U) == 2U)) {
                            rev_agg_mask_[cmode][nagg][sc][cc] |=
                                (1U << static_cast<unsigned>(agg));
                        }
                    }
                }
            }
        }
    }
};

class UnifiedTenpaiDfaWorkspace {
public:
    bool prepare(
        const UnifiedTenpaiAutomaton& dfa,
        int rc_o,
        const u8 avail34[kTileFaces],
        const double* odds34 = nullptr,
        bool include_copy_multiplicity = false
    ) noexcept;

    bool has_valid_hand() const noexcept;

    double log_z_total() const noexcept;

    double z_total_unscaled() const noexcept;

    double z_std_chii_unscaled() const noexcept;

    double z_kokushi_unscaled() const noexcept;

    bool sample(
        const UnifiedTenpaiAutomaton& dfa,
        u64& rng,
        u8 out_h34[kTileFaces],
        double* out_log_q_fb = nullptr
    ) const noexcept;

    double eval_log_q(const UnifiedTenpaiAutomaton& dfa, const u8 h34[kTileFaces]) const noexcept;

    bool compute_face_marginals(
        const UnifiedTenpaiAutomaton& dfa,
        double out_e_cnt[kTileFaces]
    ) const noexcept;

    bool compute_face_marginals(double out_e_cnt[kTileFaces]) const noexcept;

private:
    const UnifiedTenpaiAutomaton* dfa_ = nullptr;
    bool prepared_ = false;
    int rc_o_ = 0;
    bool allow_special_ = false;
    bool include_copy_mult_ = false;
    double log_scale_ = 0.0;
    double z_std_chii_hat_ = 0.0;
    double z_koku_hat_ = 0.0;
    double z_total_hat_ = 0.0;
    double log_z_total_hat_ = detail::kNegInf;

    u8 avail_clamped_[kTileFaces] = {};
    u8 eff_cap_[kTileFaces] = {};
    double b_raw_[kTileFaces] = {};
    double b_hat_[kTileFaces] = {};
    double log_b_hat_[kTileFaces] = {};
    double b_pow_[kTileFaces][5] = {};
    double log_b_pow_[kTileFaces][5] = {};

    double suit_f_[3][kSuitStateCap] = {};
    double hon_f_[kHonorStateCap] = {};
    double group_dp_[5][kNumLiveAgg][kMaxConcealed + 1] = {};
    double koku_w_[kKokushiShapes] = {};

    double unscale_z(double z_hat) const noexcept;

    bool build_scaled_weights(
        const u8 cap_in[kTileFaces],
        const double lb[kTileFaces],
        bool same_lb
    ) noexcept;

    void run_forward_all(const UnifiedTenpaiAutomaton& dfa) noexcept;

    bool run_tropical_max_dp(
        const UnifiedTenpaiAutomaton& dfa,
        const u8 orig_cap[kTileFaces],
        const double lb[kTileFaces],
        u8 out_usable_cap[kTileFaces],
        double& out_max_log_w
    ) noexcept;

    void run_group_dp(const UnifiedTenpaiAutomaton& dfa) noexcept;

    void run_kokushi_dp() noexcept;

    void sample_kokushi(u64& rng, u8 out_h34[kTileFaces], double* out_log_q_fb) const noexcept;

    void sample_group_terminals(
        const UnifiedTenpaiAutomaton& dfa,
        u64& rng,
        u8 out_q[4],
        double* out_log_q_fb
    ) const noexcept;
};

inline bool UnifiedTenpaiDfaWorkspace::prepare(
    const UnifiedTenpaiAutomaton& dfa,
    int rc_o,
    const u8 avail34[kTileFaces],
    const double* odds34,
    bool include_copy_multiplicity
) noexcept {
    dfa_ = nullptr;
    prepared_ = false;
    rc_o_ = 0;
    allow_special_ = false;
    include_copy_mult_ = include_copy_multiplicity;
    log_scale_ = 0.0;
    z_std_chii_hat_ = 0.0;
    z_koku_hat_ = 0.0;
    z_total_hat_ = 0.0;
    log_z_total_hat_ = detail::kNegInf;
    if (avail34 == nullptr || !detail::is_valid_rc_o(rc_o)) {
        return false;
    }
    rc_o_ = rc_o;
    allow_special_ = (rc_o == 13);

    u8 orig_cap[kTileFaces] = {};
    double lb[kTileFaces];
    double min_lb = std::numeric_limits<double>::infinity();
    double max_lb = detail::kNegInf;
    int usable_tiles = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        const double b = (odds34 != nullptr) ? odds34[t] : 1.0;
        if (!std::isfinite(b) || b < 0.0) {
            prepared_ = false;
            z_total_hat_ = 0.0;
            return false;
        }
        const u8 cap = (avail34[t] > 4U) ? 4U : avail34[t];
        avail_clamped_[t] = cap;
        if (cap > 0U && b > 0.0) {
            orig_cap[t] = cap;
            b_raw_[t] = b;
            const double lt = (odds34 != nullptr) ? std::log(b) : 0.0;
            lb[t] = lt;
            min_lb = (lt < min_lb) ? lt : min_lb;
            max_lb = (lt > max_lb) ? lt : max_lb;
            usable_tiles += static_cast<int>(cap);
        } else {
            orig_cap[t] = 0U;
            b_raw_[t] = 0.0;
            lb[t] = detail::kNegInf;
        }
    }
    if (usable_tiles < rc_o || !std::isfinite(max_lb)) {
        return false;
    }

    const bool same_lb = (min_lb == max_lb);
    if (same_lb) {
        log_scale_ = max_lb;
    } else {
        const double half_span = 0.5 * (max_lb - min_lb);
        log_scale_ = max_lb - ((half_span < 48.0) ? half_span : 48.0);
    }

    bool weights_ok = build_scaled_weights(orig_cap, lb, same_lb);
    if (weights_ok) {
        run_forward_all(dfa);
    }

    const bool provably_empty =
        weights_ok && (z_total_hat_ == 0.0) && (same_lb || (min_lb - log_scale_ >= -20.0));
    const bool needs_tropical = !provably_empty &&
        (!weights_ok || !std::isfinite(z_total_hat_) || z_total_hat_ < 1.0e-100 ||
         z_total_hat_ > 1.0e+100);
    if (needs_tropical) {
        u8 usable_cap[kTileFaces] = {};
        double max_valid_log_w = detail::kNegInf;
        if (!run_tropical_max_dp(dfa, orig_cap, lb, usable_cap, max_valid_log_w)) {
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
        log_z_total_hat_ = std::log(z_total_hat_);
        dfa_ = &dfa;
        prepared_ = true;
        return true;
    }
    z_std_chii_hat_ = 0.0;
    z_koku_hat_ = 0.0;
    z_total_hat_ = 0.0;
    return false;
}

inline bool UnifiedTenpaiDfaWorkspace::has_valid_hand() const noexcept {
    return prepared_ && z_total_hat_ > 0.0;
}

inline double UnifiedTenpaiDfaWorkspace::log_z_total() const noexcept {
    return (prepared_ && z_total_hat_ > 0.0)
        ? (log_z_total_hat_ + static_cast<double>(rc_o_) * log_scale_)
        : detail::kNegInf;
}

inline double UnifiedTenpaiDfaWorkspace::z_total_unscaled() const noexcept {
    return unscale_z(z_total_hat_);
}

inline double UnifiedTenpaiDfaWorkspace::z_std_chii_unscaled() const noexcept {
    return unscale_z(z_std_chii_hat_);
}

inline double UnifiedTenpaiDfaWorkspace::z_kokushi_unscaled() const noexcept {
    return unscale_z(z_koku_hat_);
}

inline bool UnifiedTenpaiDfaWorkspace::sample(
    const UnifiedTenpaiAutomaton& dfa,
    u64& rng,
    u8 out_h34[kTileFaces],
    double* out_log_q_fb
) const noexcept {
    if (!prepared_ || z_total_hat_ <= 0.0) {
        return false;
    }
    double log_q = 0.0;
    double* const lq_ptr = (out_log_q_fb != nullptr) ? &log_q : nullptr;
    if (z_koku_hat_ > 0.0) {
        const double u_branch = detail::uniform_unit(rng) * z_total_hat_;
        if (z_std_chii_hat_ <= 0.0 || u_branch >= z_std_chii_hat_) {
            if (out_log_q_fb != nullptr) {
                log_q += std::log(z_koku_hat_) - log_z_total_hat_;
            }
            sample_kokushi(rng, out_h34, lq_ptr);
            if (out_log_q_fb != nullptr) {
                *out_log_q_fb = log_q;
            }
            return true;
        }
        if (out_log_q_fb != nullptr) {
            log_q += std::log(z_std_chii_hat_) - log_z_total_hat_;
        }
    }

    u8 chosen_q[4] = {};
    sample_group_terminals(dfa, rng, chosen_q, lq_ptr);
    for (int m = 0; m < 3; ++m) {
        dfa.suit().reverse_sample(
            eff_cap_ + m * 9,
            b_pow_ + m * 9,
            suit_f_[m],
            chosen_q[m],
            rng,
            out_h34 + m * 9,
            lq_ptr
        );
    }
    dfa.honor()
        .reverse_sample(eff_cap_ + 27, b_pow_ + 27, hon_f_, chosen_q[3], rng, out_h34 + 27, lq_ptr);
    if (out_log_q_fb != nullptr) {
        *out_log_q_fb = log_q;
    }
    return true;
}

inline double UnifiedTenpaiDfaWorkspace::eval_log_q(
    const UnifiedTenpaiAutomaton& dfa,
    const u8 h34[kTileFaces]
) const noexcept {
    if (!prepared_ || z_total_hat_ <= 0.0 || !detail::is_valid_rc_o(rc_o_)) {
        return detail::kNegInf;
    }
    int tot = 0;
    double log_w_hat = 0.0;
    for (int t = 0; t < kTileFaces; ++t) {
        const u8 c = h34[t];
        if (c > eff_cap_[t]) {
            return detail::kNegInf;
        }
        tot += static_cast<int>(c);
        if (c > 0U) {
            if (b_pow_[t][c] <= 0.0 || !std::isfinite(b_pow_[t][c])) {
                return detail::kNegInf;
            }
            log_w_hat += log_b_pow_[t][c];
        }
    }
    if (tot != rc_o_) {
        return detail::kNegInf;
    }
    const bool ok = dfa.accepts_std_or_chii_checked(h34, rc_o_) ||
        (allow_special_ && detail::accepts_kokushi_checked(h34));
    return ok ? (log_w_hat - log_z_total_hat_) : detail::kNegInf;
}
}  // namespace hydra3::v8_dfa
