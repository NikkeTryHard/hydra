#pragma once

namespace hydra3::tpu::v8 {
namespace root_gate_detail {

inline constexpr int kDescColKind = 1;
inline constexpr int kDescColPrimaryFace = 3;
inline constexpr int kDescColPrimaryRed = 4;
inline constexpr int kDescColFromDraw = 5;

inline constexpr int kKindDiscard = 1;
inline constexpr int kKindTsumogiri = 2;
inline constexpr int kKindRiichiDiscard = 3;
inline constexpr int kKindChi = 4;
inline constexpr int kKindPon = 5;
inline constexpr int kKindDaiminkan = 6;
inline constexpr int kKindAnkan = 7;
inline constexpr int kKindKakan = 8;
inline constexpr int kKindRon = 9;
inline constexpr int kKindTsumo = 10;

inline constexpr int kTokTileColSeen4 = 12;
inline constexpr int kTokTileColIsMinDSh = 22;
inline constexpr int kTokHeroSeatRow = 34;
inline constexpr int kTokOppSeatRow0 = 35;
inline constexpr int kTokSeatColIsDealer = 4;
inline constexpr int kTokSeatColInitWind0 = 8;
inline constexpr int kTokSeatColRank4th = 23;
inline constexpr int kTokSeatColRiichiV71 = 26;
inline constexpr int kTokSeatColMeldCountV71 = 32;
inline constexpr int kTokSeatColOpenMeldCount = 33;
inline constexpr int kTokSeatColMeldCount = 93;
inline constexpr int kTokSeatColRiichi = 94;
inline constexpr int kTokMatchRow = 38;
inline constexpr int kTokMatchColIsOorasu = 9;
inline constexpr int kTokMatchColIsOvertime = 10;
inline constexpr int kTokMatchColIsHaitei = 17;
inline constexpr int kTokMatchColOorasuSub30k = 97;
inline constexpr int kTokMatchColIsSouth4Plus = 107;
inline constexpr int kTokMatchColCertBottom = 114;
inline constexpr int kTokMatchColCertTop = 115;
inline constexpr int kTokMatchColStill4thEnds = 116;

inline constexpr std::array<int, 3> kGenbColA = {28, 34, 40};
inline constexpr std::array<int, 3> kGenbColB = {96, 97, 98};
inline constexpr std::array<int, 13> kOrphans13 = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
inline constexpr std::uint64_t kOrphanMask34 = (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) |
    (1ULL << 17U) | (1ULL << 18U) | (1ULL << 26U) | (0x7FULL << 27U);

inline float bf16_to_f32(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

inline float tok_f32(const std::uint16_t* tok, int row, int col) noexcept {
    return bf16_to_f32(tok[static_cast<std::size_t>(row) * kRootGateTokCols + col]);
}

inline double logaddexp_f64(double a, double b) noexcept {
    if (a == b) {
        return a + 0.693147180559945309417232121458176568;
    }
    const double hi = (a > b) ? a : b;
    const double lo = (a > b) ? b : a;
    if (!std::isfinite(hi)) {
        return hi;
    }
    return hi + std::log1p(std::exp(lo - hi));
}

inline bool is_discard_kind(int k) noexcept {
    return k == kKindDiscard || k == kKindTsumogiri || k == kKindRiichiDiscard;
}

inline bool is_dama_discard_kind(int k) noexcept {
    return k == kKindDiscard || k == kKindTsumogiri;
}

inline bool is_orphan_face(int f) noexcept {
    return (f >= 0 && f < 34) && (((kOrphanMask34 >> static_cast<unsigned>(f)) & 1ULL) != 0ULL);
}

struct RowMeta {
    int lc = 0;
    int kind[kRootGateMaxActions]{};
    int face[kRootGateMaxActions]{};
    int red[kRootGateMaxActions]{};
    int from_draw[kRootGateMaxActions]{};
    float eff_logits[kRootGateMaxActions]{};
    bool has_ct = false;
    int eff_valid_cnt = 0;
    int chosen = 0;
};

struct ThreatInfo {
    bool is_threat = false;
    bool is_s4w = false;
    bool any_opp_threat = false;
    bool opp_rii[3]{false, false, false};
    bool opp_m2[3]{false, false, false};
    bool opp_dlr[3]{false, false, false};
    float opp_mc[3]{0.0F, 0.0F, 0.0F};
};

struct HardRowRecord {
    std::int32_t slot = 0;
    std::int32_t cand_cnt = 0;
    std::int32_t cands[kRootGateMaxActions]{};
    double log_pis[kRootGateMaxActions]{};
    std::uint8_t genbutsu[3 * 34]{};
    float cand_tile_mask[34]{};
    std::int32_t sl_faces[kRootGateMaxActions]{};
    std::uint8_t sl_has_non_discard = 0U;
    std::uint8_t is_s4w = 0U;
    std::int32_t hero_seat = 0;
};

inline bool detect_s4w_row(const std::uint16_t* tok) noexcept {
    if (tok == nullptr) {
        return false;
    }
    return (tok_f32(tok, kTokMatchRow, kTokMatchColIsOorasu) > 0.5F) ||
        (tok_f32(tok, kTokMatchRow, kTokMatchColIsOvertime) > 0.5F) ||
        (tok_f32(tok, kTokMatchRow, kTokMatchColIsSouth4Plus) > 0.5F);
}

inline bool detect_oorasu_4th_must_push_row(const std::uint16_t* tok, bool is_s4w) noexcept {
    if (!is_s4w || tok == nullptr) {
        return false;
    }
    const bool is_4th = tok_f32(tok, kTokHeroSeatRow, kTokSeatColRank4th) > 0.5F;
    const bool is_sub30k = tok_f32(tok, kTokMatchRow, kTokMatchColOorasuSub30k) > 0.5F;
    return is_4th && !is_sub30k;
}

inline std::int32_t extract_hero_seat_row(const std::uint16_t* tok) noexcept {
    if (tok == nullptr) {
        return 0;
    }
    float init_max = -std::numeric_limits<float>::infinity();
    int init_arg = 0;
    for (int s = 0; s < 4; ++s) {
        const float v = tok_f32(tok, kTokHeroSeatRow, kTokSeatColInitWind0 + s);
        if (v > init_max) {
            init_max = v;
            init_arg = s;
        }
    }
    if (init_max > 0.5F) {
        return static_cast<std::int32_t>(init_arg);
    }
    float seat_max = -std::numeric_limits<float>::infinity();
    int seat_arg = 0;
    for (int s = 0; s < 4; ++s) {
        const float v = tok_f32(tok, kTokHeroSeatRow, kTokSeatColIsDealer + s);
        if (v > seat_max) {
            seat_max = v;
            seat_arg = s;
        }
    }
    return (seat_max > 0.5F) ? static_cast<std::int32_t>(seat_arg) : 0;
}

inline void apply_agari_and_twin_row(
    const float* lg,
    const std::int8_t* desc,
    int raw_lc,
    const std::uint16_t* tok,
    const RootGateConfig& cfg,
    RowMeta& rm
) noexcept {
    const int lc = std::clamp(raw_lc, 0, kRootGateMaxActions);
    rm.lc = lc;
    for (int k = 0; k < lc; ++k) {
        const std::int8_t* dk = desc + static_cast<std::size_t>(k) * kRootGateDescStride;
        rm.kind[k] = static_cast<int>(dk[kDescColKind]);
        rm.face[k] = static_cast<int>(dk[kDescColPrimaryFace]);
        rm.red[k] = static_cast<int>(dk[kDescColPrimaryRed]);
        rm.from_draw[k] = static_cast<int>(dk[kDescColFromDraw]);
    }

    bool act_ok[kRootGateMaxActions]{};
    bool ct_ok[kRootGateMaxActions]{};
    rm.has_ct = false;

    if (cfg.agari_certified && tok != nullptr) {
        const bool is_cb_tsumo = tok_f32(tok, kTokMatchRow, kTokMatchColCertBottom) > 0.5F;
        const bool hero_rii = tok_f32(tok, kTokHeroSeatRow, kTokSeatColRiichi) > 0.5F;
        const bool is_haitei = tok_f32(tok, kTokMatchRow, kTokMatchColIsHaitei) > 0.5F;
        const bool is_cb_ron = (tok_f32(tok, kTokMatchRow, kTokMatchColStill4thEnds) > 0.5F) &&
            !hero_rii && !is_haitei;
        const bool is_ct = tok_f32(tok, kTokMatchRow, kTokMatchColCertTop) > 0.5F;

        bool raw_cb[kRootGateMaxActions]{};
        bool any_non_cb = false;
        for (int k = 0; k < lc; ++k) {
            const int kd = rm.kind[k];
            const bool rcb =
                (lc >= 2) && ((kd == kKindTsumo && is_cb_tsumo) || (kd == kKindRon && is_cb_ron));
            raw_cb[k] = rcb;
            if (!rcb) {
                any_non_cb = true;
            }
            if (is_ct && (kd == kKindRon || kd == kKindTsumo)) {
                ct_ok[k] = true;
                rm.has_ct = true;
            }
        }
        for (int k = 0; k < lc; ++k) {
            act_ok[k] = !(raw_cb[k] && any_non_cb);
        }
    } else {
        for (int k = 0; k < lc; ++k) {
            act_ok[k] = true;
        }
    }

    float merged[kRootGateMaxActions];
    for (int k = 0; k < kRootGateMaxActions; ++k) {
        merged[k] = lg[k];
    }

    bool has_ts = false;
    for (int k = 0; k < lc; ++k) {
        if (act_ok[k] &&
            (rm.kind[k] == kKindTsumogiri ||
             (rm.kind[k] == kKindRiichiDiscard && rm.from_draw[k] == 1))) {
            has_ts = true;
            break;
        }
    }

    bool is_dup[kRootGateMaxActions]{};
    if (has_ts) {
        for (int li = 0; li < lc; ++li) {
            if (!act_ok[li] || rm.face[li] < 0) {
                continue;
            }
            for (int wi = 0; wi < lc; ++wi) {
                if (!act_ok[wi] || wi == li) {
                    continue;
                }
                const int ki = rm.kind[li];
                const int kj = rm.kind[wi];
                const bool opp_disc = (ki == kKindDiscard && kj == kKindTsumogiri) ||
                    (ki == kKindTsumogiri && kj == kKindDiscard);
                const bool opp_rii = (ki == kKindRiichiDiscard && kj == kKindRiichiDiscard) &&
                    ((rm.from_draw[li] == 0 && rm.from_draw[wi] == 1) ||
                     (rm.from_draw[li] == 1 && rm.from_draw[wi] == 0));
                if (!(opp_disc || opp_rii) || rm.face[li] != rm.face[wi] ||
                    rm.red[li] != rm.red[wi]) {
                    continue;
                }
                const bool other_beats = (lg[wi] > lg[li]) || (lg[wi] == lg[li] && wi < li);
                if (other_beats) {
                    is_dup[li] = true;
                    merged[wi] = static_cast<float>(
                        logaddexp_f64(static_cast<double>(merged[wi]), static_cast<double>(lg[li]))
                    );
                }
            }
        }
    }

    bool eff_valid[kRootGateMaxActions]{};
    for (int k = 0; k < lc; ++k) {
        eff_valid[k] = act_ok[k] && !is_dup[k];
    }

    if (cfg.collapse_red5_dominated) {
        const bool skip_row =
            (tok != nullptr) && (tok_f32(tok, kTokMatchRow, kTokMatchColOorasuSub30k) > 0.5F);
        if (!skip_row) {
            constexpr std::array<int, 3> kFives = {4, 13, 22};
            for (int grp = 0; grp < 2; ++grp) {
                bool any_red = false;
                for (int k = 0; k < lc; ++k) {
                    const bool in_g = (grp == 0) ? is_dama_discard_kind(rm.kind[k])
                                                 : (rm.kind[k] == kKindRiichiDiscard);
                    if (eff_valid[k] && in_g && rm.red[k] == 1) {
                        any_red = true;
                        break;
                    }
                }
                if (!any_red) {
                    continue;
                }
                for (const int f5 : kFives) {
                    int best_w = -1;
                    float best_w_lg = -std::numeric_limits<float>::infinity();
                    int rs[kRootGateMaxActions];
                    int n_rs = 0;
                    for (int k = 0; k < lc; ++k) {
                        const bool in_g = (grp == 0) ? is_dama_discard_kind(rm.kind[k])
                                                     : (rm.kind[k] == kKindRiichiDiscard);
                        if (!eff_valid[k] || !in_g || rm.face[k] != f5) {
                            continue;
                        }
                        if (rm.red[k] == 0) {
                            if (best_w < 0 || merged[k] > best_w_lg) {
                                best_w = k;
                                best_w_lg = merged[k];
                            }
                        } else if (rm.red[k] == 1) {
                            rs[n_rs++] = k;
                        }
                    }
                    if (best_w >= 0 && n_rs > 0) {
                        for (int ri = 0; ri < n_rs; ++ri) {
                            const int r_idx = rs[ri];
                            eff_valid[r_idx] = false;
                            merged[best_w] = static_cast<float>(logaddexp_f64(
                                static_cast<double>(merged[best_w]),
                                static_cast<double>(merged[r_idx])
                            ));
                        }
                    }
                }
            }
        }
    }

    int eff_cnt = 0;
    int best_norm = 0;
    float best_norm_v = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < kRootGateMaxActions; ++k) {
        const float ev = (eff_valid[k] && !std::isnan(merged[k])) ? merged[k] : -1.0e30F;
        rm.eff_logits[k] = ev;
        if (eff_valid[k]) {
            ++eff_cnt;
        }
        if (k == 0 || ev > best_norm_v) {
            best_norm_v = ev;
            best_norm = k;
        }
    }
    rm.eff_valid_cnt = eff_cnt;

    if (rm.has_ct) {
        int best_ct = 0;
        float best_ct_v = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < kRootGateMaxActions; ++k) {
            const float cv = (ct_ok[k] && !std::isnan(lg[k])) ? lg[k] : -1.0e30F;
            if (k == 0 || cv > best_ct_v) {
                best_ct_v = cv;
                best_ct = k;
            }
        }
        rm.chosen = best_ct;
    } else {
        rm.chosen = best_norm;
    }
}

inline ThreatInfo detect_threat_row(const std::uint16_t* tok, const RowMeta& rm) noexcept {
    ThreatInfo ti{};
    ti.is_s4w = detect_s4w_row(tok);
    if (tok != nullptr) {
        for (int o = 0; o < 3; ++o) {
            const int row = kTokOppSeatRow0 + o;
            ti.opp_rii[o] = (tok_f32(tok, row, kTokSeatColRiichi) > 0.5F) ||
                (tok_f32(tok, row, kTokSeatColRiichiV71) > 0.5F);
            const float mc0 = tok_f32(tok, row, kTokSeatColMeldCount);
            const float mc1 = tok_f32(tok, row, kTokSeatColMeldCountV71);
            const float mc2 = tok_f32(tok, row, kTokSeatColOpenMeldCount);
            ti.opp_mc[o] = std::max(mc0, std::max(mc1, mc2));
            ti.opp_m2[o] = ti.opp_mc[o] > 0.375F;
            ti.opp_dlr[o] = tok_f32(tok, row, kTokSeatColIsDealer) > 0.5F;
            if (ti.opp_rii[o] || ti.opp_m2[o]) {
                ti.any_opp_threat = true;
            }
        }
    }
    bool hero_rc = false;
    for (int k = 0; k < rm.lc; ++k) {
        if (rm.kind[k] >= kKindRiichiDiscard && rm.kind[k] <= kKindKakan) {
            hero_rc = true;
            break;
        }
    }
    ti.is_threat = ti.any_opp_threat || ti.is_s4w || hero_rc;
    return ti;
}

inline void extract_genbutsu_row(const std::uint16_t* tok, std::uint8_t out_3x34[3 * 34]) noexcept {
    if (tok == nullptr) {
        std::memset(out_3x34, 0, 3U * 34U);
        return;
    }
    for (int o = 0; o < 3; ++o) {
        const int ca = kGenbColA[static_cast<std::size_t>(o)];
        const int cb = kGenbColB[static_cast<std::size_t>(o)];
        std::uint8_t* dst = out_3x34 + static_cast<std::size_t>(o) * 34U;
        for (int f = 0; f < 34; ++f) {
            dst[f] = (tok_f32(tok, f, ca) > 0.5F || tok_f32(tok, f, cb) > 0.5F) ? 1U : 0U;
        }
    }
}

inline void extract_zero_risk_row(
    const std::uint16_t* tok,
    const std::uint8_t genb[3 * 34],
    std::uint8_t out_zr[3 * 34]
) noexcept {
    if (tok == nullptr) {
        for (int i = 0; i < 3 * 34; ++i) {
            out_zr[i] = (genb[i] > 0U) ? 1U : 0U;
        }
        return;
    }
    bool is4[34];
    for (int f = 0; f < 34; ++f) {
        is4[f] = tok_f32(tok, f, kTokTileColSeen4) > 0.5F;
    }
    bool base0[34];
    for (int suit = 0; suit < 3; ++suit) {
        const int b = suit * 9;
        for (int r = 0; r < 9; ++r) {
            const int f = b + r;
            const bool l_dead = (r < 2) || is4[f - 2] || is4[f - 1];
            const bool m_dead = (r == 0 || r == 8) || is4[f - 1] || is4[f + 1];
            const bool r_dead = (r > 6) || is4[f + 1] || is4[f + 2];
            base0[f] = is4[f] && l_dead && m_dead && r_dead;
        }
    }
    for (int f = 27; f < 34; ++f) {
        base0[f] = is4[f];
    }
    int n_orph4 = 0;
    for (const int of : kOrphans13) {
        n_orph4 += is4[of] ? 1 : 0;
    }
    for (int o = 0; o < 3; ++o) {
        const int row = kTokOppSeatRow0 + o;
        const float opp_mc = std::max(
            tok_f32(tok, row, kTokSeatColMeldCountV71),
            tok_f32(tok, row, kTokSeatColMeldCount)
        );
        const bool kokushi_dead = (opp_mc > 0.125F) || (n_orph4 >= 2);
        const std::uint8_t* g_o = genb + static_cast<std::size_t>(o) * 34U;
        std::uint8_t* z_o = out_zr + static_cast<std::size_t>(o) * 34U;
        for (int f = 0; f < 34; ++f) {
            const bool non_genb = base0[f] && (!is_orphan_face(f) || kokushi_dead);
            z_o[f] = (g_o[f] > 0U || non_genb) ? 1U : 0U;
        }
    }
}
}  // namespace root_gate_detail
}  // namespace hydra3::tpu::v8
