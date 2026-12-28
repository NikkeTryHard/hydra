#pragma once
// Standalone C++23 batched root AgariOrder.CERTIFIED + twin/red5 collapse + threat/zero-risk
// gating + safe-shortlist injection + hard-root metadata extraction (Wave-148H).
// Bit-exact / <= 1e-6 C++ twin of hydra3_v8/_runtime.py + search_v8_tpu.py::_gate_cohort_hard_roots
// with single-pass deterministic multi-threading and zero wasted work on non-hard turns.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace hydra3::tpu::v8 {

inline constexpr int kRootGateMaxActions = 32;
inline constexpr int kRootGateDescStride = 16;
inline constexpr int kRootGateTokRows = 39;
inline constexpr int kRootGateTokCols = 128;
inline constexpr std::size_t kRootGateTokStride =
    static_cast<std::size_t>(kRootGateTokRows) * static_cast<std::size_t>(kRootGateTokCols);

struct RootGateConfig {
    float margin_thr = 2.0F;
    float threat_margin_thr = -1.0F;
    float hard_gate_b2_danger_thr = 0.0F;
    float min_prior = 0.01F;
    double prior_kl_floor = 0.0;
    int shortlist_m = 4;
    bool agari_certified = true;
    bool collapse_red5_dominated = false;
    bool hard_gate_threat_only = false;
    bool hard_gate_exclude_calm_hero_rc = false;
    bool inject_safe_shortlist = false;
    bool stratify_defensive = false;
    bool oorasu_4th_kl_guard = false;
};

struct RootGateInputs {
    const float* logits = nullptr;  // [B, 32]
    const std::int8_t* desc_bk = nullptr;  // [B, 32, 16]
    const std::int32_t* legal_counts = nullptr;  // [B]
    const std::uint16_t* tok_pub_128 = nullptr;  // [B, 39, 128] BF16 bits
    const float* b2_danger = nullptr;  // optional [B, 3, 34]
    int B = 0;
};

struct RootGateOutputs {
    std::int32_t* chosen = nullptr;  // [B]
    std::int32_t* hard_slots = nullptr;  // [B] prefix [0..n_hard)
    std::int32_t* cands = nullptr;  // [B, shortlist_m] (-1 padded)
    std::int32_t* cand_cnt = nullptr;  // [B]
    double* log_pis = nullptr;  // [B, shortlist_m]
    std::uint8_t* genbutsu_hard = nullptr;  // [B, 3, 34]
    float* cand_tile_mask = nullptr;  // [B, 34]
    std::int32_t* sl_faces = nullptr;  // [B, shortlist_m] (-1 non-discard)
    std::uint8_t* sl_has_non_discard = nullptr;  // [B]
    std::uint8_t* is_s4w_hard = nullptr;  // [B]
    std::int32_t* hero_seats = nullptr;  // [B]
    int n_hard = 0;
    int n_forced = 0;
    int n_injected = 0;
};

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

inline void gate_and_build_shortlists_batch(
    const RootGateInputs& in,
    const RootGateConfig& cfg,
    RootGateOutputs& out,
    int num_threads = 0
) {
    if (in.B < 0) {
        throw std::invalid_argument("gate_and_build_shortlists_batch: B must be >= 0");
    }
    if (cfg.shortlist_m < 1 || cfg.shortlist_m > kRootGateMaxActions) {
        throw std::invalid_argument(
            "gate_and_build_shortlists_batch: shortlist_m must be in [1, 32]"
        );
    }
    if (!std::isfinite(cfg.prior_kl_floor) || cfg.prior_kl_floor > 0.0) {
        throw std::invalid_argument(
            "gate_and_build_shortlists_batch: prior_kl_floor must be finite and <= 0.0"
        );
    }
    if (num_threads < 0) {
        throw std::invalid_argument("gate_and_build_shortlists_batch: num_threads must be >= 0");
    }
    if (in.B == 0) {
        out.n_hard = 0;
        out.n_forced = 0;
        out.n_injected = 0;
        return;
    }
    if (in.logits == nullptr || in.desc_bk == nullptr || in.legal_counts == nullptr) {
        throw std::invalid_argument(
            "gate_and_build_shortlists_batch: logits, desc_bk, and legal_counts must not be null"
        );
    }

    const unsigned hw_raw = std::thread::hardware_concurrency();
    const int hw_cap = std::max(1, std::min<int>(hw_raw > 0U ? static_cast<int>(hw_raw) : 1, 32));
    const int req_t = (num_threads <= 0) ? std::min(hw_cap, 18) : std::min(num_threads, hw_cap);
    const int min_per_thr = 32;
    const int max_useful = std::max(1, (in.B + min_per_thr - 1) / min_per_thr);
    const int eff = std::min(req_t, max_useful);

    std::vector<root_gate_detail::ThreadAccum> accs(static_cast<std::size_t>(eff));
    auto run_slice = [&](int tid, int lo, int hi) {
        auto& acc = accs[static_cast<std::size_t>(tid)];
        acc.rows.reserve(static_cast<std::size_t>(std::max(1, (hi - lo) / 4)));
        for (int b = lo; b < hi; ++b) {
            root_gate_detail::process_row(
                in,
                cfg,
                b,
                out.chosen,
                acc.n_forced,
                acc.n_injected,
                acc.rows
            );
        }
    };

    if (eff <= 1) {
        run_slice(0, 0, in.B);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(static_cast<std::size_t>(eff - 1));
        int cur_lo = 0;
        std::vector<std::pair<int, int>> ranges(static_cast<std::size_t>(eff));
        for (int t = 0; t < eff; ++t) {
            const int rem_b = in.B - cur_lo;
            const int rem_t = eff - t;
            const int cnt = (rem_b + rem_t - 1) / rem_t;
            ranges[static_cast<std::size_t>(t)] = {cur_lo, cur_lo + cnt};
            cur_lo += cnt;
        }
        int spawned = 1;
        for (int t = 1; t < eff; ++t) {
            try {
                const auto [lo, hi] = ranges[static_cast<std::size_t>(t)];
                ths.emplace_back([&, t, lo, hi]() {
                    run_slice(t, lo, hi);
                });
                ++spawned;
            } catch (...) {
                break;
            }
        }
        run_slice(0, ranges[0].first, ranges[0].second);
        for (int t = spawned; t < eff; ++t) {
            run_slice(
                t,
                ranges[static_cast<std::size_t>(t)].first,
                ranges[static_cast<std::size_t>(t)].second
            );
        }
        for (std::thread& th : ths) {
            th.join();
        }
    }

    int n_hard = 0;
    int n_forced = 0;
    int n_injected = 0;
    const auto m_u = static_cast<std::size_t>(cfg.shortlist_m);
    for (const auto& acc : accs) {
        n_forced += acc.n_forced;
        n_injected += acc.n_injected;
        for (const auto& rec : acc.rows) {
            const auto hu = static_cast<std::size_t>(n_hard);
            if (out.hard_slots != nullptr) {
                out.hard_slots[hu] = rec.slot;
            }
            if (out.cand_cnt != nullptr) {
                out.cand_cnt[hu] = rec.cand_cnt;
            }
            if (out.cands != nullptr) {
                std::memcpy(out.cands + hu * m_u, rec.cands, m_u * sizeof(std::int32_t));
            }
            if (out.log_pis != nullptr) {
                std::memcpy(out.log_pis + hu * m_u, rec.log_pis, m_u * sizeof(double));
            }
            if (out.genbutsu_hard != nullptr) {
                std::memcpy(out.genbutsu_hard + hu * 3U * 34U, rec.genbutsu, 3U * 34U);
            }
            if (out.cand_tile_mask != nullptr) {
                std::memcpy(out.cand_tile_mask + hu * 34U, rec.cand_tile_mask, 34U * sizeof(float));
            }
            if (out.sl_faces != nullptr) {
                std::memcpy(out.sl_faces + hu * m_u, rec.sl_faces, m_u * sizeof(std::int32_t));
            }
            if (out.sl_has_non_discard != nullptr) {
                out.sl_has_non_discard[hu] = rec.sl_has_non_discard;
            }
            if (out.is_s4w_hard != nullptr) {
                out.is_s4w_hard[hu] = rec.is_s4w;
            }
            if (out.hero_seats != nullptr) {
                out.hero_seats[hu] = rec.hero_seat;
            }
            ++n_hard;
        }
    }
    out.n_hard = n_hard;
    out.n_forced = n_forced;
    out.n_injected = n_injected;
}

}  // namespace hydra3::tpu::v8
