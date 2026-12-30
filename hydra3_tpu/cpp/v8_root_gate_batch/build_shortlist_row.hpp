#pragma once

namespace hydra3::tpu::v8 {
namespace root_gate_detail {

inline int build_shortlist_row(
    const RowMeta& rm,
    int m_cap,
    double min_prior,
    double mass_target,
    const bool* pf_mask,
    double& out_log_z,
    std::int32_t out_slots[kRootGateMaxActions],
    double out_lps[kRootGateMaxActions]
) noexcept {
    const int lc = rm.lc;
    if (lc <= 0) {
        out_log_z = 0.0;
        return 0;
    }
    double lg[kRootGateMaxActions];
    double mx = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < lc; ++k) {
        const double raw = static_cast<double>(rm.eff_logits[k]);
        lg[k] = std::isnan(raw) ? -1.0e30 : raw;
        if (lg[k] > mx) {
            mx = lg[k];
        }
    }
    if (mx == -std::numeric_limits<double>::infinity()) {
        mx = 0.0;
    }
    double sum_e = 0.0;
    for (int k = 0; k < lc; ++k) {
        const double v = std::isnan(lg[k]) ? -1.0e30 : lg[k];
        sum_e += std::exp(std::max(v - mx, -80.0));
    }
    out_log_z = mx + std::log(std::max(sum_e, 1.0e-300));

    double log_pi[kRootGateMaxActions];
    double pi[kRootGateMaxActions];
    int order[kRootGateMaxActions];
    for (int k = 0; k < lc; ++k) {
        log_pi[k] = lg[k] - out_log_z;
        pi[k] = std::exp(std::max(log_pi[k], -80.0));
        order[k] = k;
    }
    std::stable_sort(order, order + lc, [&](int a, int b) noexcept {
        const bool na = std::isnan(lg[a]);
        const bool nb = std::isnan(lg[b]);
        if (na != nb) {
            return !na;
        }
        return !na && (lg[a] > lg[b]);
    });

    const int s0 = order[0];
    out_slots[0] = s0;
    out_lps[0] = log_pi[s0];
    int n_ch = 1;
    double cum = pi[s0];
    bool has_pf = (pf_mask != nullptr) && pf_mask[s0];
    int deferred[kRootGateMaxActions];
    int n_def = 0;

    for (int oi = 1; oi < lc && n_ch < m_cap; ++oi) {
        const int idx = order[oi];
        if (lg[idx] <= -1.0e20 || pi[idx] < min_prior) {
            break;
        }
        if (pf_mask != nullptr && pf_mask[idx]) {
            if (has_pf) {
                deferred[n_def++] = idx;
                continue;
            }
            has_pf = true;
        }
        out_slots[n_ch] = idx;
        out_lps[n_ch] = log_pi[idx];
        ++n_ch;
        cum += pi[idx];
        if (n_ch >= 2 && cum >= mass_target) {
            break;
        }
    }
    for (int di = 0; di < n_def && n_ch < m_cap; ++di) {
        const int idx = deferred[di];
        out_slots[n_ch] = idx;
        out_lps[n_ch] = log_pi[idx];
        ++n_ch;
    }
    return n_ch;
}

inline bool inject_safe_shortlist_row(
    const RowMeta& rm,
    const ThreatInfo& ti,
    const std::uint8_t zr[3 * 34],
    const float* b2_row,
    int m_cap,
    double log_z,
    std::int32_t slots[kRootGateMaxActions],
    double lps[kRootGateMaxActions],
    int& n_ch
) noexcept {
    if (n_ch <= 0 || m_cap < 2 || rm.lc <= 0) {
        return false;
    }
    int rii_opps[3];
    int n_rii = 0;
    int m2_opps[3];
    int n_m2 = 0;
    for (int o = 0; o < 3; ++o) {
        if (ti.opp_rii[o]) {
            rii_opps[n_rii++] = o;
        } else if (ti.opp_m2[o]) {
            m2_opps[n_m2++] = o;
        }
    }
    if (n_rii == 0 && n_m2 == 0) {
        return false;
    }
    int disc_slots[kRootGateMaxActions];
    int n_disc = 0;
    bool is_disc_slot[kRootGateMaxActions]{};
    for (int k = 0; k < rm.lc; ++k) {
        if (static_cast<double>(rm.eff_logits[k]) > -1.0e20 && is_dama_discard_kind(rm.kind[k]) &&
            rm.face[k] >= 0 && rm.face[k] < 34) {
            disc_slots[n_disc++] = k;
            is_disc_slot[k] = true;
        }
    }
    if (n_disc == 0) {
        return false;
    }

    auto sort_up_to_3 = [](int arr[3], int n, auto&& cmp) noexcept {
        if (n >= 2 && cmp(arr[1], arr[0])) {
            std::swap(arr[0], arr[1]);
        }
        if (n == 3) {
            if (cmp(arr[2], arr[1])) {
                std::swap(arr[1], arr[2]);
            }
            if (cmp(arr[1], arr[0])) {
                std::swap(arr[0], arr[1]);
            }
        }
    };
    sort_up_to_3(rii_opps, n_rii, [&](int a, int b) noexcept {
        if (ti.opp_dlr[a] != ti.opp_dlr[b]) {
            return ti.opp_dlr[a];
        }
        return a < b;
    });
    sort_up_to_3(m2_opps, n_m2, [&](int a, int b) noexcept {
        if (ti.opp_mc[a] != ti.opp_mc[b]) {
            return ti.opp_mc[a] > ti.opp_mc[b];
        }
        if (ti.opp_dlr[a] != ti.opp_dlr[b]) {
            return ti.opp_dlr[a];
        }
        return a < b;
    });
    int all_threats[3];
    int n_th = 0;
    for (int i = 0; i < n_rii; ++i) {
        all_threats[n_th++] = rii_opps[i];
    }
    for (int i = 0; i < n_m2; ++i) {
        all_threats[n_th++] = m2_opps[i];
    }

    // Build priority-ordered opponent threat masks (bit o => opponent o).
    std::uint8_t grp_masks[5]{};
    int n_grps = 0;
    std::uint8_t all_m = 0U;
    for (int i = 0; i < n_th; ++i) {
        all_m = static_cast<std::uint8_t>(all_m | (1U << static_cast<unsigned>(all_threats[i])));
    }
    grp_masks[n_grps++] = all_m;
    if (n_rii >= 2 && n_m2 > 0) {
        std::uint8_t rii_m = 0U;
        for (int i = 0; i < n_rii; ++i) {
            rii_m = static_cast<std::uint8_t>(rii_m | (1U << static_cast<unsigned>(rii_opps[i])));
        }
        grp_masks[n_grps++] = rii_m;
    }
    if (n_th > 1) {
        for (int i = 0; i < n_th; ++i) {
            grp_masks[n_grps++] =
                static_cast<std::uint8_t>(1U << static_cast<unsigned>(all_threats[i]));
        }
    }

    int pool_slots[kRootGateMaxActions];
    int n_pool = 0;
    for (int gi = 0; gi < n_grps && n_pool == 0; ++gi) {
        const std::uint8_t gm = grp_masks[gi];
        for (int di = 0; di < n_disc; ++di) {
            const int s = disc_slots[di];
            const int f = rm.face[s];
            bool ok = true;
            for (int o = 0; o < 3; ++o) {
                if (((gm >> static_cast<unsigned>(o)) & 1U) != 0U &&
                    zr[static_cast<std::size_t>(o) * 34U + static_cast<std::size_t>(f)] == 0U) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                pool_slots[n_pool++] = s;
            }
        }
    }

    bool in_shortlist[kRootGateMaxActions]{};
    for (int j = 0; j < n_ch; ++j) {
        in_shortlist[slots[j]] = true;
    }

    int best_safe = -1;
    if (n_pool > 0) {
        for (int pi = 0; pi < n_pool; ++pi) {
            if (in_shortlist[pool_slots[pi]]) {
                return false;
            }
        }
        best_safe = pool_slots[0];
        double best_lg = static_cast<double>(rm.eff_logits[best_safe]);
        for (int pi = 1; pi < n_pool; ++pi) {
            const int s = pool_slots[pi];
            const double v = static_cast<double>(rm.eff_logits[s]);
            if (v > best_lg || (v == best_lg && s < best_safe)) {
                best_safe = s;
                best_lg = v;
            }
        }
    } else if (b2_row != nullptr) {
        double p_any[34];
        for (int f = 0; f < 34; ++f) {
            double prod_safe = 1.0;
            for (int ti_idx = 0; ti_idx < n_th; ++ti_idx) {
                const int o = all_threats[ti_idx];
                const double raw = static_cast<double>(
                    b2_row[static_cast<std::size_t>(o) * 34U + static_cast<std::size_t>(f)]
                );
                double p_val = 1.0;
                if (std::isnan(raw) || (std::isinf(raw) && raw > 0.0)) {
                    p_val = 1.0;
                } else if (std::isinf(raw) && raw < 0.0) {
                    p_val = 0.0;
                } else {
                    p_val = std::clamp(raw, 0.0, 1.0);
                }
                prod_safe *= (1.0 - p_val);
            }
            p_any[f] = 1.0 - prod_safe;
        }
        double min_cur_p = std::numeric_limits<double>::infinity();
        for (int j = 0; j < n_ch; ++j) {
            const int s = slots[j];
            if (is_disc_slot[s]) {
                min_cur_p = std::min(min_cur_p, p_any[rm.face[s]]);
            }
        }
        int s_min = -1;
        double s_min_p = 0.0;
        double s_min_lg = 0.0;
        for (int di = 0; di < n_disc; ++di) {
            const int s = disc_slots[di];
            if (in_shortlist[s]) {
                continue;
            }
            const double ps = p_any[rm.face[s]];
            const double lgs = static_cast<double>(rm.eff_logits[s]);
            if (s_min < 0 || ps < s_min_p ||
                (ps == s_min_p && (lgs > s_min_lg || (lgs == s_min_lg && s < s_min)))) {
                s_min = s;
                s_min_p = ps;
                s_min_lg = lgs;
            }
        }
        if (s_min < 0 || s_min_p + 1.0e-4 >= min_cur_p) {
            return false;
        }
        best_safe = s_min;
    } else {
        return false;
    }

    const double lp_safe = static_cast<double>(rm.eff_logits[best_safe]) - log_z;
    if (n_ch < m_cap) {
        slots[n_ch] = best_safe;
        lps[n_ch] = lp_safe;
        ++n_ch;
    } else {
        slots[m_cap - 1] = best_safe;
        lps[m_cap - 1] = lp_safe;
    }
    return true;
}

inline const std::int8_t* desc_ptr_of(const RootGateInputs& in, std::size_t bu) noexcept {
    return in.desc_bk + bu * static_cast<std::size_t>(kRootGateMaxActions * kRootGateDescStride);
}

inline void process_row(
    const RootGateInputs& in,
    const RootGateConfig& cfg,
    int b,
    std::int32_t* chosen_out,
    int& n_forced_acc,
    int& n_injected_acc,
    std::vector<HardRowRecord>& hard_rows
) {
    const auto bu = static_cast<std::size_t>(b);
    const int raw_lc = static_cast<int>(in.legal_counts[bu]);
    if (raw_lc < 2) {
        ++n_forced_acc;
    }
    const float* lg = in.logits + bu * kRootGateMaxActions;
    const std::int8_t* desc = desc_ptr_of(in, bu);
    const std::uint16_t* tok =
        (in.tok_pub_128 != nullptr) ? (in.tok_pub_128 + bu * kRootGateTokStride) : nullptr;
    const float* b2_row = (in.b2_danger != nullptr) ? (in.b2_danger + bu * 3U * 34U) : nullptr;

    RowMeta rm{};
    apply_agari_and_twin_row(lg, desc, raw_lc, tok, cfg, rm);
    if (chosen_out != nullptr) {
        chosen_out[bu] = static_cast<std::int32_t>(rm.chosen);
    }

    if (rm.eff_valid_cnt < 2 || rm.has_ct) {
        return;
    }

    // Top-2 margin over eff_logits[0..31].
    float top1 = rm.eff_logits[0];
    float top2 = rm.eff_logits[1];
    if (top2 > top1) {
        std::swap(top1, top2);
    }
    for (int k = 2; k < kRootGateMaxActions; ++k) {
        const float v = rm.eff_logits[k];
        if (v >= top1) {
            top2 = top1;
            top1 = v;
        } else if (v > top2) {
            top2 = v;
        }
    }
    const float margin = top1 - top2;

    const bool need_threat = (cfg.threat_margin_thr >= 0.0F) || cfg.inject_safe_shortlist ||
        cfg.stratify_defensive || cfg.hard_gate_threat_only;
    ThreatInfo ti{};
    bool is_cand = false;
    if (need_threat) {
        ti = detect_threat_row(tok, rm);
        bool gate_m = true;
        bool thr_src = ti.is_threat;
        if (cfg.hard_gate_threat_only) {
            gate_m = cfg.hard_gate_exclude_calm_hero_rc ? (ti.any_opp_threat || ti.is_s4w)
                                                        : ti.is_threat;
            if (cfg.hard_gate_b2_danger_thr > 0.0F && b2_row != nullptr) {
                float max_b2 = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < 3 * 34; ++i) {
                    const float raw = b2_row[i];
                    float v = raw;
                    if (std::isnan(raw)) {
                        v = 0.0F;
                    } else if (std::isinf(raw)) {
                        v = (raw > 0.0F) ? 1.0F : 0.0F;
                    }
                    if (v > max_b2) {
                        max_b2 = v;
                    }
                }
                if (max_b2 >= cfg.hard_gate_b2_danger_thr) {
                    gate_m = true;
                }
            }
            thr_src = gate_m;
        }
        if (cfg.threat_margin_thr >= 0.0F) {
            const float threat_eff = (cfg.margin_thr <= 0.0F || cfg.threat_margin_thr <= 0.0F)
                ? 0.0F
                : std::max(cfg.margin_thr, cfg.threat_margin_thr);
            const float eff_thr = thr_src ? threat_eff : cfg.margin_thr;
            is_cand = (eff_thr <= 0.0F) || (margin < eff_thr);
        } else {
            is_cand = (cfg.margin_thr <= 0.0F) || (margin < cfg.margin_thr);
        }
        if (cfg.hard_gate_threat_only) {
            is_cand = is_cand && gate_m;
        }
    } else {
        is_cand = (cfg.margin_thr <= 0.0F) || (margin < cfg.margin_thr);
    }

    if (!is_cand) {
        return;
    }

    // Hard candidate row: compute genbutsu, optional zero_risk / stratify / safe injection.
    std::uint8_t genb[3 * 34];
    extract_genbutsu_row(tok, genb);
    const bool do_inject = cfg.inject_safe_shortlist && ti.any_opp_threat;
    const bool do_stratify = cfg.stratify_defensive && ti.any_opp_threat;
    std::uint8_t zr[3 * 34];
    if (do_inject || do_stratify) {
        extract_zero_risk_row(tok, genb, zr);
    }

    bool pf_mask_buf[kRootGateMaxActions]{};
    const bool* pf_mask_ptr = nullptr;
    if (do_stratify && tok != nullptr) {
        bool is_min_d_sh[34];
        bool any_min = false;
        for (int f = 0; f < 34; ++f) {
            is_min_d_sh[f] = tok_f32(tok, f, kTokTileColIsMinDSh) > 0.5F;
            any_min = any_min || is_min_d_sh[f];
        }
        if (any_min) {
            bool univ_zr[34];
            for (int f = 0; f < 34; ++f) {
                bool u_ok = true;
                for (int o = 0; o < 3; ++o) {
                    if ((ti.opp_rii[o] || ti.opp_m2[o]) &&
                        zr[static_cast<std::size_t>(o) * 34U + static_cast<std::size_t>(f)] == 0U) {
                        u_ok = false;
                        break;
                    }
                }
                univ_zr[f] = u_ok;
            }
            for (int k = 0; k < rm.lc; ++k) {
                const int f = rm.face[k];
                const bool is_dama = is_dama_discard_kind(rm.kind[k]) && f >= 0 && f < 34;
                pf_mask_buf[k] = is_dama && univ_zr[f] && !is_min_d_sh[f];
            }
            pf_mask_ptr = pf_mask_buf;
        }
    }

    const int m_cap = cfg.shortlist_m;
    std::int32_t sl_slots[kRootGateMaxActions];
    double sl_lps[kRootGateMaxActions];
    double log_z = 0.0;
    int n_ch = build_shortlist_row(
        rm,
        m_cap,
        static_cast<double>(cfg.min_prior),
        do_inject ? 1.01 : 0.98,
        pf_mask_ptr,
        log_z,
        sl_slots,
        sl_lps
    );
    if (do_inject &&
        inject_safe_shortlist_row(rm, ti, zr, b2_row, m_cap, log_z, sl_slots, sl_lps, n_ch)) {
        ++n_injected_acc;
    }
    if (n_ch < 2) {
        return;
    }

    const bool is_s4w = need_threat ? ti.is_s4w : detect_s4w_row(tok);
    if (cfg.prior_kl_floor < 0.0) {
        const bool skip_floor =
            cfg.oorasu_4th_kl_guard && detect_oorasu_4th_must_push_row(tok, is_s4w);
        double max_lp = sl_lps[0];
        for (int j = 1; j < n_ch; ++j) {
            if (sl_lps[j] > max_lp) {
                max_lp = sl_lps[j];
            }
        }
        for (int j = 0; j < n_ch; ++j) {
            const double rel = sl_lps[j] - max_lp;
            sl_lps[j] = skip_floor ? rel : std::max(rel, cfg.prior_kl_floor);
        }
    }

    HardRowRecord rec{};
    rec.slot = static_cast<std::int32_t>(b);
    rec.cand_cnt = static_cast<std::int32_t>(n_ch);
    for (int j = 0; j < m_cap; ++j) {
        rec.cands[j] = (j < n_ch) ? sl_slots[j] : -1;
        rec.log_pis[j] = (j < n_ch) ? sl_lps[j] : 0.0;
        rec.sl_faces[j] = -1;
    }
    std::memcpy(rec.genbutsu, genb, 3U * 34U);

    // Top-2 shortlist discard tile mask [34].
    const int top2_lim = std::min(n_ch, 2);
    for (int j = 0; j < top2_lim; ++j) {
        const int s = sl_slots[j];
        const int f = rm.face[s];
        if (is_discard_kind(rm.kind[s]) && f >= 0 && f < 34) {
            rec.cand_tile_mask[f] = 1.0F;
        }
    }

    // Distinct shortlisted discard tile faces + mixed discard/non-discard flag.
    std::uint64_t seen_f = 0ULL;
    int nf = 0;
    bool has_disc = false;
    bool has_non_disc = false;
    for (int j = 0; j < n_ch; ++j) {
        const int s = sl_slots[j];
        const int f = rm.face[s];
        if (is_discard_kind(rm.kind[s]) && f >= 0 && f < 34) {
            has_disc = true;
            const std::uint64_t fbit = 1ULL << static_cast<unsigned>(f);
            if ((seen_f & fbit) == 0ULL && nf < m_cap) {
                seen_f |= fbit;
                rec.sl_faces[nf++] = static_cast<std::int32_t>(f);
            }
        } else {
            has_non_disc = true;
        }
    }
    rec.sl_has_non_discard = (has_disc && has_non_disc) ? 1U : 0U;
    rec.is_s4w = is_s4w ? 1U : 0U;
    rec.hero_seat = extract_hero_seat_row(tok);
    hard_rows.push_back(rec);
}

struct ThreadAccum {
    std::vector<HardRowRecord> rows;
    int n_forced = 0;
    int n_injected = 0;
};
}  // namespace root_gate_detail
}  // namespace hydra3::tpu::v8
