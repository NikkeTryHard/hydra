#pragma once
// Pure C++23 host V_GRP (H3GRP2), B1+B2 belief sampler, DealIn34, and 2-slot B=512 search pool.
// Zero CUDA dependencies; reuses mahcu exact rules/SWAR/agari_order_certified and mahcu_tpu_pool.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "mahcu/agari_order_certified.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

inline constexpr float kDefaultPayoffPl120[4] =
    {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F};
inline constexpr std::uint8_t kH3Grp2Magic[8] = {'H', '3', 'G', 'R', 'P', '2', 0U, 0U};
inline constexpr std::uint32_t kH3Grp2Hdr[5] = {1U, 25U, 128U, 128U, 24U};
inline constexpr std::size_t kH3Grp2HeaderBytes = 28U;
inline constexpr std::size_t kH3Grp2PayloadFloats = 22936U;
inline constexpr std::size_t kH3Grp2TotalBytes = kH3Grp2HeaderBytes + kH3Grp2PayloadFloats * 4U;
static_assert(kH3Grp2TotalBytes == 91772U && std::endian::native == std::endian::little);

// Lexicographic S_4 permutations matching hydra3_cpp/src/v71_grp_markov.cpp:33-39.
inline constexpr std::uint8_t kPerms24[24][4] = {
    {0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 1, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {0, 3, 2, 1},
    {1, 0, 2, 3}, {1, 0, 3, 2}, {1, 2, 0, 3}, {1, 2, 3, 0}, {1, 3, 0, 2}, {1, 3, 2, 0},
    {2, 0, 1, 3}, {2, 0, 3, 1}, {2, 1, 0, 3}, {2, 1, 3, 0}, {2, 3, 0, 1}, {2, 3, 1, 0},
    {3, 0, 1, 2}, {3, 0, 2, 1}, {3, 1, 0, 2}, {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 2, 1, 0},
};

struct GrpEvalResult {
    float probs[4][4] = {};
    float util[4] = {};
    bool ended = false;
};

class H3Grp2Mlp {
public:
    static constexpr std::size_t kOffW1 = 0U, kOffB1 = 3200U, kOffW2 = 3328U;
    static constexpr std::size_t kOffB2 = 19712U, kOffW3 = 19840U, kOffB3 = 22912U;

    static void sanitize_iw(const u8 in[4], u8 out[4]) noexcept {
        unsigned m = 0U;
        for (int i = 0; i < 4; ++i) {
            m |= (in[i] < 4U) ? (1U << in[i]) : 0U;
            out[i] = in[i];
        }
        if (m != 0xFU) {
            for (int i = 0; i < 4; ++i) {
                out[i] = static_cast<u8>(i);
            }
        }
    }

    static void encode_features(
        const i32 sc_pts[4],
        const u8 init_wind[4],
        int gk,
        int honba,
        int kyo,
        const AgariCertRuleParams& r,
        float x[25]
    ) noexcept {
        u8 iw[4];
        sanitize_iw(init_wind, iw);
        float iws[4] = {};
        for (int p = 0; p < 4; ++p) {
            iws[iw[p]] = static_cast<float>(sc_pts[p]);
        }
        const float mean = 0.25F * (iws[0] + iws[1] + iws[2] + iws[3]);
        std::memset(x, 0, 25U * sizeof(float));
        x[0] = static_cast<float>(gk) / 12.0F;
        x[1] = static_cast<float>(honba) / 8.0F;
        x[2] = static_cast<float>(kyo) / 4.0F;
        for (int i = 0; i < 4; ++i) {
            x[3 + i] = (iws[i] - 25000.0F) / 10000.0F;
            x[7 + i] = (iws[i] - mean) / 10000.0F;
        }
        x[11 + clamp_int(gk, 0, 11)] = 1.0F;
        x[23] = (r.west_round_enabled && gk >= r.round_limit + 1) ? 1.0F : 0.0F;
        x[24] = (gk == r.round_limit || (r.west_round_enabled && gk >= r.round_limit + 4)) ? 1.0F
                                                                                           : 0.0F;
    }

    void set_flat_weights(const float* src, std::size_t n) {
        if (!src || n != kH3Grp2PayloadFloats) {
            throw std::invalid_argument("H3Grp2Mlp: expected 22936 floats");
        }
        for (std::size_t i = 0U; i < n; ++i) {
            if (!std::isfinite(src[i])) {
                throw std::invalid_argument("H3Grp2Mlp: non-finite weight");
            }
            w_[i] = src[i];
        }
        loaded_ = true;
    }

    void set_weights(
        const float* w1,
        const float* b1,
        const float* w2,
        const float* b2,
        const float* w3,
        const float* b3
    ) {
        if (!w1 || !b1 || !w2 || !b2 || !w3 || !b3) {
            throw std::invalid_argument("H3Grp2Mlp::set_weights: null pointer");
        }
        std::array<float, kH3Grp2PayloadFloats> tmp{};
        std::memcpy(tmp.data() + kOffW1, w1, 3200U * 4U);
        std::memcpy(tmp.data() + kOffB1, b1, 128U * 4U);
        std::memcpy(tmp.data() + kOffW2, w2, 16384U * 4U);
        std::memcpy(tmp.data() + kOffB2, b2, 128U * 4U);
        std::memcpy(tmp.data() + kOffW3, w3, 3072U * 4U);
        std::memcpy(tmp.data() + kOffB3, b3, 24U * 4U);
        set_flat_weights(tmp.data(), tmp.size());
    }

    void load_bytes(const u8* data, std::size_t n) {
        if (!data || n != kH3Grp2TotalBytes || std::memcmp(data, kH3Grp2Magic, 8U) != 0) {
            throw std::runtime_error("H3Grp2Mlp: invalid size or magic (expected 91772B H3GRP2)");
        }
        u32 hdr[5];
        std::memcpy(hdr, data + 8U, 20U);
        if (std::memcmp(hdr, kH3Grp2Hdr, 20U) != 0) {
            throw std::runtime_error("H3Grp2Mlp: unsupported header version/dimensions");
        }
        std::array<float, kH3Grp2PayloadFloats> tmp{};
        std::memcpy(tmp.data(), data + kH3Grp2HeaderBytes, kH3Grp2PayloadFloats * 4U);
        set_flat_weights(tmp.data(), tmp.size());
    }

    void load_file(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            throw std::runtime_error("H3Grp2Mlp: cannot open " + path);
        }
        std::vector<u8> buf(static_cast<std::size_t>(ifs.tellg()));
        ifs.seekg(0);
        if (!ifs.read(
                reinterpret_cast<char*>(buf.data()),
                static_cast<std::streamsize>(buf.size())
            )) {
            throw std::runtime_error("H3Grp2Mlp: cannot read " + path);
        }
        load_bytes(buf.data(), buf.size());
    }

    [[nodiscard]] std::vector<u8> save_bytes() const {
        std::vector<u8> out(kH3Grp2TotalBytes);
        std::memcpy(out.data(), kH3Grp2Magic, 8U);
        std::memcpy(out.data() + 8U, kH3Grp2Hdr, 20U);
        std::memcpy(out.data() + kH3Grp2HeaderBytes, w_.data(), kH3Grp2PayloadFloats * 4U);
        return out;
    }

    void save_file(const std::string& path) const {
        const auto b = save_bytes();
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs.write(
                reinterpret_cast<const char*>(b.data()),
                static_cast<std::streamsize>(b.size())
            )) {
            throw std::runtime_error("H3Grp2Mlp: cannot write " + path);
        }
    }

    [[nodiscard]] bool is_loaded() const noexcept {
        return loaded_;
    }

    [[nodiscard]] GrpEvalResult eval_mlp_only(
        const i32 sc_pts[4],
        const u8 init_wind[4],
        int gk,
        int honba,
        int kyo,
        const float payoff[4],
        const AgariCertRuleParams& r = AgariCertRuleParams{}
    ) const noexcept {
        GrpEvalResult res{};
        u8 iw[4];
        sanitize_iw(init_wind, iw);
        float p24[24];
        if (!loaded_) {
            // P0-03 FIX: smooth analytical Plackett-Luce 24-perm score evaluator (never score-blind 1/24!)
            float sc_iw[4] = {};
            for (int seat = 0; seat < 4; ++seat) {
                sc_iw[iw[seat] & 3U] = static_cast<float>(sc_pts[seat]);
            }
            const float rem_k = std::max(1.0F, 8.0F - static_cast<float>(gk));
            const float inv_t = 1.0F / (4500.0F * std::sqrt(rem_k));
            float s_sc[4];
            for (int p = 0; p < 4; ++p) {
                s_sc[p] = (sc_iw[p] - 25000.0F) * inv_t;
            }
            float log_p[24];
            float mx = -1.0e30F;
            for (int pi = 0; pi < 24; ++pi) {
                const float v0 = s_sc[kPerms24[pi][0]];
                const float v1 = s_sc[kPerms24[pi][1]];
                const float v2 = s_sc[kPerms24[pi][2]];
                const float v3 = s_sc[kPerms24[pi][3]];
                const float m2 = std::max(v2, v3);
                const float m1 = std::max(v1, m2);
                const float m0 = std::max(v0, m1);
                const float lse0 = m0 +
                    std::log(std::exp(v0 - m0) + std::exp(v1 - m0) + std::exp(v2 - m0) +
                             std::exp(v3 - m0));
                const float lse1 =
                    m1 + std::log(std::exp(v1 - m1) + std::exp(v2 - m1) + std::exp(v3 - m1));
                const float lse2 = m2 + std::log(std::exp(v2 - m2) + std::exp(v3 - m2));
                const float lp = (v0 - lse0) + (v1 - lse1) + (v2 - lse2);
                log_p[pi] = lp;
                if (lp > mx) {
                    mx = lp;
                }
            }
            float sum = 0.0F;
            for (int pi = 0; pi < 24; ++pi) {
                p24[pi] = std::exp(log_p[pi] - mx);
                sum += p24[pi];
            }
            const float inv = (sum > 0.0F) ? (1.0F / sum) : (1.0F / 24.0F);
            for (int pi = 0; pi < 24; ++pi) {
                p24[pi] *= inv;
            }
        } else {
            float x[25], h1[128], h2[128], lg[24];
            encode_features(sc_pts, iw, gk, honba, kyo, r, x);
            auto lin = [](const float* in,
                          const float* w,
                          const float* b,
                          float* o,
                          int ni,
                          int no,
                          bool a) {
                for (int j = 0; j < no; ++j) {
                    float s = b[j];
                    const float* row =
                        w + static_cast<std::size_t>(j) * static_cast<std::size_t>(ni);
                    for (int i = 0; i < ni; ++i) {
                        s += row[i] * in[i];
                    }
                    o[j] = a ? (s / (1.0F + std::exp(-s))) : s;
                }
            };
            lin(x, w_.data() + kOffW1, w_.data() + kOffB1, h1, 25, 128, true);
            lin(h1, w_.data() + kOffW2, w_.data() + kOffB2, h2, 128, 128, true);
            lin(h2, w_.data() + kOffW3, w_.data() + kOffB3, lg, 128, 24, false);
            const float mx = *std::max_element(lg, lg + 24);
            float sum = 0.0F;
            for (int o = 0; o < 24; ++o) {
                p24[o] = std::exp(lg[o] - mx);
                sum += p24[o];
            }
            const float inv = (sum > 0.0F) ? (1.0F / sum) : (1.0F / 24.0F);
            for (int o = 0; o < 24; ++o) {
                p24[o] *= inv;
            }
        }
        float miw[4][4] = {};
        for (int p = 0; p < 24; ++p) {
            for (int rk = 0; rk < 4; ++rk) {
                miw[kPerms24[p][rk]][rk] += p24[p];
            }
        }
        for (int ph = 0; ph < 4; ++ph) {
            for (int rk = 0; rk < 4; ++rk) {
                res.probs[ph][rk] = miw[iw[ph]][rk];
                res.util[ph] += res.probs[ph][rk] * payoff[rk];
            }
        }
        return res;
    }

    [[nodiscard]] GrpEvalResult eval_post_kyoku(
        const i32 sc_pts[4],
        const u8 init_wind[4],
        int dealer,
        int rnd,
        bool dealer_cont,
        int next_honba,
        int next_kyo,
        const float payoff[4],
        const AgariCertRuleParams& r = AgariCertRuleParams{}
    ) const noexcept {
        u8 iw[4];
        sanitize_iw(init_wind, iw);
        const u32 iwp = agari_pack_init_wind(iw);
        if (agari_game_ends(
                sc_pts[0],
                sc_pts[1],
                sc_pts[2],
                sc_pts[3],
                iwp,
                dealer,
                rnd,
                dealer_cont,
                r
            )) {
            return terminal_result(sc_pts, iwp, payoff);
        }
        return eval_mlp_only(
            sc_pts,
            iw,
            dealer_cont ? rnd : (rnd + 1),
            next_honba,
            next_kyo,
            payoff,
            r
        );
    }

    [[nodiscard]] GrpEvalResult eval_state(
        const State& s,
        const float payoff[4],
        const AgariCertRuleParams& r = AgariCertRuleParams{}
    ) const noexcept {
        i32 sc[4];
        u8 iw_raw[4], iw[4];
        for (int p = 0; p < 4; ++p) {
            sc[p] = s.round.score[p] * 100;
            iw_raw[p] = static_cast<u8>(s.round.init_wind[p] & 3);
        }
        sanitize_iw(iw_raw, iw);
        if (s.terminated ||
            (r.tobi_enabled && (sc[0] < 0 || sc[1] < 0 || sc[2] < 0 || sc[3] < 0))) {
            return terminal_result(sc, agari_pack_init_wind(iw), payoff);
        }
        return eval_mlp_only(sc, iw, s.round.round, s.round.honba, s.round.kyotaku, payoff, r);
    }

private:
    static GrpEvalResult terminal_result(const i32 sc[4], u32 iwp, const float pf[4]) noexcept {
        GrpEvalResult res{};
        res.ended = true;
        for (int p = 0; p < 4; ++p) {
            const int rk = agari_compute_rank(sc[0], sc[1], sc[2], sc[3], iwp, p);
            res.probs[p][rk] = 1.0F;
            res.util[p] = pf[rk];
        }
        return res;
    }

    bool loaded_ = false;
    std::array<float, kH3Grp2PayloadFloats> w_{};
};

namespace belief_detail {

inline constexpr int red_slot(int f) noexcept {
    return (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
}

inline constexpr int red_suit(int f) noexcept {
    return (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
}

inline float rng_u01(u64& st) noexcept {
    st = splitmix64(st);
    return static_cast<float>(st >> 40U) * (1.0F / 16777216.0F);
}

inline int fold34(const u8 w37[37], u8 h34[34]) noexcept {
    int tot = 0;
    for (int f = 0; f < 34; ++f) {
        const int rf = red_slot(f);
        h34[f] = static_cast<u8>(w37[f] + ((rf >= 0) ? w37[rf] : 0U));
        tot += h34[f];
    }
    return tot;
}

inline u64 kokushi_mask(const u8 h34[34]) noexcept {
    static constexpr int kOrph[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
    int tot = 0, osum = 0, pres = 0, pairs = 0, miss = -1;
    for (int f = 0; f < 34; ++f) {
        tot += h34[f];
    }
    if (tot != 13) {
        return 0ULL;
    }
    for (int f : kOrph) {
        const int c = h34[f];
        osum += c;
        pres += (c > 0);
        pairs += (c == 2);
        miss = (c == 0) ? f : miss;
    }
    if (osum != 13) {
        return 0ULL;
    }
    if (pres == 13) {
        static constexpr u64 kOrphMask = (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) |
            (1ULL << 17U) | (1ULL << 18U) | (1ULL << 26U) | (0x7FULL << 27U);
        return kOrphMask;
    }
    return (pres == 12 && pairs == 1 && miss >= 0) ? (1ULL << static_cast<u32>(miss)) : 0ULL;
}

inline u64 tenpai_mask_u8(const Tables& tb, const u8 h34[34], int mc) noexcept {
    u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U, sm = 0U, sp = 0U, ss = 0U;
    for (int r = 0; r < 9; ++r) {
        hm |= static_cast<u32>(h34[r]) << static_cast<u32>(r * 3);
        hp |= static_cast<u32>(h34[9 + r]) << static_cast<u32>(r * 3);
        hs |= static_cast<u32>(h34[18 + r]) << static_cast<u32>(r * 3);
        sm += h34[r];
        sp += h34[9 + r];
        ss += h34[18 + r];
    }
    for (int h = 0; h < 7; ++h) {
        hz |= static_cast<u32>(h34[27 + h]) << static_cast<u32>(h * 3);
    }
    const u64 cw =
        swar::fast_can_win_mask(tb, hm | (sm << 27U), hp | (sp << 27U), hs | (ss << 27U), hz);
    return (mc == 0) ? (cw | kokushi_mask(h34)) : cw;
}

inline int shanten_u8(const Tables& tb, const u8 h34[34], int mc) noexcept {
    i8 c[34];
    for (int f = 0; f < 34; ++f) {
        c[f] = static_cast<i8>(h34[f]);
    }
    return vr2_detail::shanten_counts34_fast(tb, c, mc);
}

inline YakuValue eval_seat_yaku(
    const Tables& tb,
    const RuleConfig& rules,
    const State& s,
    int seat,
    const i8* h37,
    int tile,
    bool is_ron,
    const i8* dora
) noexcept {
    return yaku_evaluate(
        tb,
        h37,
        s.players.melds[seat],
        s.players.meld_counts[seat],
        tile,
        s.players.riichi[seat] != 0,
        is_ron,
        s.round.round / kPlayers,
        s.round.seat_wind[seat],
        dora,
        rules.use_red_fives,
        nullptr,
        rules.enable_single_double_yakuman
    );
}

inline void collect_public_unseen(
    const State& s,
    const RuleConfig& rules,
    int hero,
    int unseen[37],
    int zone_sz[4],
    u64 genbutsu[3],
    int& riichi_mask
) noexcept {
    std::fill_n(unseen, 34, 4);
    unseen[34] = unseen[35] = unseen[36] = 0;
    if (rules.use_red_fives) {
        unseen[4] = unseen[13] = unseen[22] = 3;
        unseen[34] = unseen[35] = unseen[36] = 1;
    }
    auto sub = [&](int t) {
        if (t >= 0 && t < 37 && unseen[t] > 0) {
            --unseen[t];
        }
    };
    for (int t = 0; t < 37; ++t) {
        unseen[t] = std::max(0, unseen[t] - static_cast<int>(s.players.hand_with_red[hero][t]));
    }
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        sub(s.round.dora_indicators[i]);
    }
    genbutsu[0] = genbutsu[1] = genbutsu[2] = 0ULL;
    for (int p = 0; p < kPlayers; ++p) {
        const int rel = (p - hero + 4) & 3;
        for (int i = 0; i < std::min<int>(s.players.discard_counts[p], kMaxRiverTiles); ++i) {
            const u16 e = s.players.river[p][i];
            if (e == kEmptyRiver) {
                continue;
            }
            const int t = static_cast<int>(e & kRiverTileMask);
            if (rel > 0 && t >= 0 && t < 37) {
                genbutsu[rel - 1] |= 1ULL << static_cast<u32>(to_tile_type(t));
            }
            if ((e & kRiverGrayBit) == 0U) {
                sub(t);
            }
        }
        for (int m = 0; m < std::min<int>(s.players.meld_counts[p], kMaxMelds); ++m) {
            const u16 mw = s.players.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            const bool red = rules.use_red_fives && meld_contains_red(mw);
            if (meld_is_chi(mw)) {
                const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                for (int k = 0; k < 3; ++k) {
                    sub((red && is_five_type(lo + k)) ? to_red(lo + k) : (lo + k));
                }
            } else {
                for (int k = 0; k < (meld_is_kan(mw) ? 4 : 3); ++k) {
                    sub((k == 0 && red && is_five_type(tf)) ? to_red(tf) : tf);
                }
            }
        }
    }
    riichi_mask = 0;
    const int rstep = std::min<int>(s.round.round_step, kActionHistoryLength);
    const int h_lim =
        (s.round.target >= 0 && !s.round.kan_declared && rstep > 0) ? (rstep - 1) : rstep;
    int opp_sum = 0, tot_u = 0;
    for (int o = 0; o < 3; ++o) {
        const int op = (hero + 1 + o) & 3;
        zone_sz[o] = std::max(0, 13 - 3 * static_cast<int>(s.players.meld_counts[op]));
        opp_sum += zone_sz[o];
        if (s.players.riichi[op] || s.players.riichi_declared[op]) {
            riichi_mask |= 1 << o;
            bool seen = false;
            for (int hi = 0; hi < h_lim; ++hi) {
                const int ep = s.round.action_history[0][hi], ea = s.round.action_history[1][hi];
                if (!seen) {
                    seen = (ep == op && ea == kActionRiichi);
                } else if (ea >= 0 && ea < 37) {
                    genbutsu[o] |= 1ULL << static_cast<u32>(to_tile_type(ea));
                }
            }
        }
    }
    for (int t = 0; t < 37; ++t) {
        tot_u += unseen[t];
    }
    zone_sz[3] = std::max(0, tot_u - opp_sum);
}

inline void sinkhorn_6_4x37(
    const int ru[37],
    const int rc[4],
    const float w[4][37],
    float q[4][37]
) noexcept {
    for (int z = 0; z < 4; ++z) {
        for (int t = 0; t < 37; ++t) {
            q[z][t] = (rc[z] > 0 && ru[t] > 0) ? std::max(w[z][t], 1.0e-6F) : 0.0F;
        }
    }
    for (int it = 0; it < 6; ++it) {
        for (int t = 0; t < 37; ++t) {
            const float cs = q[0][t] + q[1][t] + q[2][t] + q[3][t];
            if (ru[t] > 0 && cs > 1.0e-12F) {
                const float sc = static_cast<float>(ru[t]) / cs;
                for (int z = 0; z < 4; ++z) {
                    q[z][t] *= sc;
                }
            }
        }
        for (int z = 0; z < 4; ++z) {
            float rs = 0.0F;
            for (int t = 0; t < 37; ++t) {
                rs += q[z][t];
            }
            if (rc[z] > 0 && rs > 1.0e-12F) {
                const float sc = static_cast<float>(rc[z]) / rs;
                for (int t = 0; t < 37; ++t) {
                    q[z][t] *= sc;
                }
            }
        }
    }
}

inline bool repair_riichi_world_swar(
    const Tables& tb,
    u8 w4[4][37],
    int rmask,
    const u64 genb[3],
    u64 seed,
    int kw
) noexcept {
    if (rmask == 0) {
        return true;
    }
    static constexpr int kOrd6[6][3] =
        {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    const auto* ord = kOrd6[splitmix64(seed ^ (static_cast<u64>(kw) * 0x9E3779B97F4A7C15ULL)) % 6U];
    for (int zi = 0; zi < 3; ++zi) {
        const int z = ord[zi];
        if (((rmask >> z) & 1) == 0) {
            continue;
        }
        u8 h34[34];
        const int tot = fold34(w4[z], h34), mc = clamp_int((13 - tot + 1) / 3, 0, 4);
        if (tot <= 0 || tot > 13 || (tot % 3) != 1 || tenpai_mask_u8(tb, h34, mc) != 0ULL) {
            continue;
        }
        int cur_sh = std::max(1, shanten_u8(tb, h34, mc)), prev_o = -1, prev_i = -1;
        bool done = false;
        for (int dp = 0; dp < 2 && !done; ++dp) {
            int dmask = (1 << 3);
            if (dp == 1) {
                for (int d = 0; d < 3; ++d) {
                    dmask |= (d != z && ((rmask >> d) & 1) == 0) ? (1 << d) : 0;
                }
            }
            u8 don[34] = {};
            for (int f = 0; f < 34; ++f) {
                const int rf = red_slot(f);
                int sc = 0;
                for (int d = 0; d < 4; ++d) {
                    sc += (((dmask >> d) & 1) != 0) ? (w4[d][f] + ((rf >= 0) ? w4[d][rf] : 0)) : 0;
                }
                don[f] = static_cast<u8>(sc);
            }
            for (int st = 0, stall = 0; st < (dp == 0 ? 16 : 24) && stall < (dp == 0 ? 3 : 10);
                 ++st) {
                int br = 9999, bsh = 99, bo = -1, bi = -1;
                u64 bk = ~0ULL;
                for (int of = 0; of < 34; ++of) {
                    if (h34[of] == 0U) {
                        continue;
                    }
                    --h34[of];
                    for (int inf = 0; inf < 34; ++inf) {
                        if (inf == of || don[inf] == 0U || h34[inf] >= 4U) {
                            continue;
                        }
                        ++h34[inf];
                        int sh = shanten_u8(tb, h34, mc), pen = 0;
                        if (sh == 0) {
                            const u64 cw = tenpai_mask_u8(tb, h34, mc);
                            sh = (cw == 0ULL) ? 1 : 0;
                            if (cw != 0ULL && (cw & genb[z]) != 0ULL) {
                                pen += ((cw & ~genb[z]) == 0ULL) ? 2 : 1;
                            }
                        }
                        --h34[inf];
                        if (sh >= cur_sh) {
                            pen +=
                                (of == prev_i && inf == prev_o ? 4 : 0) + (don[inf] < 2U ? 2 : 0);
                        }
                        const int rc = sh * 8 + pen;
                        const u64 km = splitmix64(
                            seed ^ (static_cast<u64>(kw) * 0x9E3779B97F4A7C15ULL) ^
                            (static_cast<u64>(z) << 56U) ^ (static_cast<u64>(dp) << 52U) ^
                            (static_cast<u64>(st) << 40U) ^ (static_cast<u64>(of) << 8U) ^
                            static_cast<u64>(inf)
                        );
                        if (rc < br || (rc == br && km < bk)) {
                            br = rc;
                            bsh = sh;
                            bk = km;
                            bo = of;
                            bi = inf;
                        }
                    }
                    ++h34[of];
                }
                if (bo < 0 || bi < 0) {
                    break;
                }
                const int rfo = red_slot(bo), rfi = red_slot(bi);
                const int ot = (w4[z][bo] > 0U || rfo < 0) ? bo : rfo;
                if (w4[z][ot] == 0U) {
                    break;
                }
                int pd = -1, it = bi;
                for (int pi = 0; pi < 4 && pd < 0; ++pi) {
                    const int d = (pi == 0) ? 3 : ord[pi - 1];
                    if (((dmask >> d) & 1) == 0) {
                        continue;
                    }
                    if (w4[d][bi] > 0U) {
                        pd = d;
                        it = bi;
                    } else if (rfi >= 0 && w4[d][rfi] > 0U) {
                        pd = d;
                        it = rfi;
                    }
                }
                if (pd < 0) {
                    break;
                }
                --w4[z][ot];
                ++w4[pd][ot];
                --w4[pd][it];
                ++w4[z][it];
                --h34[bo];
                ++h34[bi];
                --don[bi];
                ++don[bo];
                prev_o = bo;
                prev_i = bi;
                stall = (bsh < cur_sh) ? 0 : (stall + 1);
                cur_sh = std::min(cur_sh, bsh);
                done = (bsh == 0);
                if (done) {
                    break;
                }
            }
        }
    }
    for (int z = 0; z < 3; ++z) {
        if (((rmask >> z) & 1) == 0) {
            continue;
        }
        u8 h34[34];
        const int tot = fold34(w4[z], h34), mc = clamp_int((13 - tot + 1) / 3, 0, 4);
        if (tot <= 0 || tot > 13 || (tot % 3) != 1 || shanten_u8(tb, h34, mc) != 0 ||
            tenpai_mask_u8(tb, h34, mc) == 0ULL) {
            return false;
        }
    }
    return true;
}

inline constexpr float kFuritenRiichiPenalty = -2.5F;

inline u64 seat_tenpai_mask(const Tables& tb, const u8 w37[37]) noexcept {
    u8 h34[34];
    const int tot = fold34(w37, h34);
    if (tot <= 0 || tot > 13 || (tot % 3) != 1) {
        return 0ULL;
    }
    for (int f = 0; f < 34; ++f) {
        if (h34[f] > 4U) {
            return 0ULL;
        }
    }
    const int mc = clamp_int((13 - tot + 1) / 3, 0, 4);
    return tenpai_mask_u8(tb, h34, mc);
}

inline bool check_world_conserved(
    const u8 w4[4][37],
    const int unseen[37],
    const int zone_sz[4]
) noexcept {
    int rsum[4] = {};
    for (int t = 0; t < 37; ++t) {
        int csum = 0;
        for (int z = 0; z < 4; ++z) {
            const int v = static_cast<int>(w4[z][t]);
            csum += v;
            rsum[z] += v;
        }
        if (csum != unseen[t]) {
            return false;
        }
    }
    for (int z = 0; z < 4; ++z) {
        if (rsum[z] != zone_sz[z]) {
            return false;
        }
    }
    return true;
}

inline void pack_genbutsu_3x34(const u8* gb_3x34, u64 out[3]) noexcept {
    for (int o = 0; o < 3; ++o) {
        u64 m = 0ULL;
        const u8* row = gb_3x34 + static_cast<std::size_t>(o) * 34U;
        for (int f = 0; f < 34; ++f) {
            if (row[f] != 0U) {
                m |= 1ULL << static_cast<u32>(f);
            }
        }
        out[o] = m;
    }
}

inline double logaddexp_d(double a, double b) noexcept {
    const double m = std::max(a, b);
    return m + std::log(std::exp(a - m) + std::exp(b - m));
}

inline bool has_any_riichi_invalid(const Tables& tb, const u8 w4[4][37], int rmask) noexcept {
    if (rmask == 0) {
        return false;
    }
    for (int z = 0; z < 3; ++z) {
        if (((rmask >> z) & 1) == 0) {
            continue;
        }
        if (seat_tenpai_mask(tb, w4[z]) == 0ULL) {
            return true;
        }
    }
    return false;
}

inline bool eval_world_riichi_post_repair(
    const Tables& tb,
    const u8 w4[4][37],
    int rmask,
    const u64 genb[3],
    float& out_fur_pen
) noexcept {
    out_fur_pen = 0.0F;
    if (rmask == 0) {
        return true;
    }
    for (int z = 0; z < 3; ++z) {
        if (((rmask >> z) & 1) == 0) {
            continue;
        }
        const u64 wm = seat_tenpai_mask(tb, w4[z]);
        if (wm == 0ULL) {
            out_fur_pen = 0.0F;
            return false;
        }
        if ((wm & genb[z]) != 0ULL) {
            out_fur_pen += kFuritenRiichiPenalty;
        }
    }
    return true;
}

struct BeliefGameMeta {
    int unseen_37[37] = {};
    int zone_sz[4] = {};
    u64 genb[3] = {};
    int riichi_mask = 0;
    double log_b1[4][37] = {};
};

inline void build_belief_game_meta(
    const State& s,
    const RuleConfig& rules,
    const u8* gb_3x34_opt,
    const float* b1_4x37_opt,
    BeliefGameMeta& out
) noexcept {
    u64 state_genb[3] = {};
    collect_public_unseen(
        s,
        rules,
        s.current_player & 3,
        out.unseen_37,
        out.zone_sz,
        state_genb,
        out.riichi_mask
    );
    if (gb_3x34_opt != nullptr) {
        pack_genbutsu_3x34(gb_3x34_opt, out.genb);
    } else {
        out.genb[0] = state_genb[0];
        out.genb[1] = state_genb[1];
        out.genb[2] = state_genb[2];
    }
    if (b1_4x37_opt != nullptr) {
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                const float raw = b1_4x37_opt[z * 37 + t];
                const double p =
                    (std::isfinite(raw) && raw > 1.0e-6F) ? static_cast<double>(raw) : 1.0e-6;
                out.log_b1[z][t] = std::log(p);
            }
        }
    }
}

inline int compute_chunk(int total, int num_threads, int max_chunk = 8) noexcept {
    const int denom = std::max(1, num_threads * 2);
    return std::max(1, std::min(max_chunk, total / denom));
}

inline void sample_one_conserved_world_raw(
    const int unseen_37[37],
    const int zone_sz[4],
    const u64 genb[3],
    int riichi_mask,
    const float* b1_4x37,
    const float* b2_3x34,
    u64 seed,
    int kw,
    bool is_def,
    float def_inv_t,
    u8 w4[4][37],
    i8* sampled_waits_3_opt = nullptr
) noexcept {
    u64 rng =
        splitmix64(splitmix64(seed) ^ splitmix64(static_cast<u64>(kw) * 0x9E3779B97F4A7C15ULL));
    const float inv_t = is_def ? def_inv_t : 1.0F;
    int ru[37], rc[4];
    std::memcpy(ru, unseen_37, sizeof(ru));
    std::memcpy(rc, zone_sz, sizeof(rc));
    std::memset(w4, 0, 148U);
    float wb1[4][37];
    for (int z = 0; z < 4; ++z) {
        const float ic = 1.0F / std::max(1.0F, static_cast<float>(rc[z]));
        for (int t = 0; t < 37; ++t) {
            wb1[z][t] =
                std::pow(b1_4x37 ? std::max(b1_4x37[z * 37 + t] * ic, 1.0e-5F) : 1.0F, inv_t);
        }
    }
    auto take_f = [&](int z, int f) {
        const int rf = red_slot(f), cb = ru[f], cr = (rf >= 0) ? ru[rf] : 0;
        if (rc[z] <= 0 || cb + cr <= 0) {
            return;
        }
        const int t =
            (cr > 0 &&
             (cb == 0 || rng_u01(rng) * static_cast<float>(cb + cr) < static_cast<float>(cr)))
            ? rf
            : f;
        --ru[t];
        --rc[z];
        ++w4[z][t];
    };
    int zord[3] = {0, 1, 2};
    for (int i = 2; i > 0; --i) {
        rng = splitmix64(rng);
        std::swap(zord[i], zord[static_cast<int>(rng % static_cast<u64>(i + 1))]);
    }
    for (int o : zord) {
        const bool is_r = ((riichi_mask >> o) & 1) != 0;
        if (!is_r && (is_def || !b2_3x34)) {
            continue;
        }
        float wp[34] = {}, wsum = 0.0F, wmax = 0.0F;
        int first_ok = -1;
        for (int f = 0; f < 34; ++f) {
            if (((genb[o] >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
                first_ok = (first_ok < 0) ? f : first_ok;
                wp[f] = b2_3x34 ? std::max(b2_3x34[o * 34 + f], 0.0F) : 1.0F;
                wsum += wp[f];
                wmax = std::max(wmax, wp[f]);
            }
        }
        if (!is_r && rng_u01(rng) >= std::min(0.85F, wmax)) {
            continue;
        }
        int wf = is_r ? first_ok : -1;
        if (wsum > 1.0e-8F) {
            float u = rng_u01(rng) * wsum;
            for (int f = 0; f < 34; ++f) {
                if (wp[f] > 0.0F && (u -= wp[f]) <= 0.0F) {
                    wf = f;
                    break;
                }
            }
        }
        if (wf < 0) {
            continue;
        }
        if (sampled_waits_3_opt != nullptr) {
            sampled_waits_3_opt[o] = static_cast<i8>(wf);
        }
        auto av = [&](int f) {
            const int rf = red_slot(f);
            return ru[f] + ((rf >= 0) ? ru[rf] : 0);
        };
        if (wf < 27 && rc[o] >= 2) {
            const int rk = wf % 9;
            int c1[4], c2[4], nc = 0;
            float cs[4], ct = 0.0F;
            auto add = [&](int a, int b) {
                if ((a == b) ? (av(a) >= 2) : (av(a) >= 1 && av(b) >= 1)) {
                    c1[nc] = a;
                    c2[nc] = b;
                    cs[nc] = wb1[o][a] * wb1[o][b];
                    ct += cs[nc++];
                }
            };
            if (rk >= 2) {
                add(wf - 2, wf - 1);
            }
            if (rk <= 6) {
                add(wf + 1, wf + 2);
            }
            if (rk >= 1 && rk <= 7) {
                add(wf - 1, wf + 1);
            }
            add(wf, wf);
            if (nc > 0) {
                float u = rng_u01(rng) * ct;
                int pk = nc - 1;
                for (int i = 0; i < nc; ++i) {
                    if ((u -= cs[i]) <= 0.0F) {
                        pk = i;
                        break;
                    }
                }
                take_f(o, c1[pk]);
                take_f(o, c2[pk]);
            }
            if (rk >= 1) {
                wb1[o][wf - 1] *= 1.8F;
            }
            if (rk <= 7) {
                wb1[o][wf + 1] *= 1.8F;
            }
        } else if (wf >= 27 && rc[o] >= 1 && av(wf) >= 1) {
            take_f(o, wf);
            wb1[o][wf] *= 2.0F;
        }
    }
    float q[4][37], irc[4];
    sinkhorn_6_4x37(ru, rc, wb1, q);
    for (int z = 0; z < 4; ++z) {
        irc[z] = 1.0F / std::max(1.0F, static_cast<float>(rc[z]));
    }
    u8 tord[37];
    for (int t = 0; t < 37; ++t) {
        tord[t] = static_cast<u8>(t);
    }
    for (int i = 36; i > 0; --i) {
        rng = splitmix64(rng);
        std::swap(tord[i], tord[static_cast<int>(rng % static_cast<u64>(i + 1))]);
    }
    for (u8 t : tord) {
        for (int cp = 0; cp < ru[t]; ++cp) {
            float wz[4], tot = 0.0F;
            for (int z = 0; z < 4; ++z) {
                wz[z] = (rc[z] > 0) ? (static_cast<float>(rc[z]) * q[z][t] * irc[z]) : 0.0F;
                tot += wz[z];
            }
            int pk = -1;
            if (tot > 0.0F) {
                float u = rng_u01(rng) * tot;
                for (int z = 0; z < 4; ++z) {
                    if (wz[z] > 0.0F) {
                        pk = z;
                        if ((u -= wz[z]) <= 0.0F) {
                            break;
                        }
                    }
                }
            }
            if (pk < 0 || rc[pk] <= 0) {
                pk = -1;
                for (int z = 3; z >= 0; --z) {
                    if (rc[z] > 0) {
                        pk = z;
                        break;
                    }
                }
            }
            if (pk >= 0) {
                ++w4[pk][t];
                --rc[pk];
            }
        }
    }
}

}  // namespace belief_detail

struct SampledWorldsResult {
    int K = 0, riichi_mask = 0;
    std::vector<u8> worlds_4x37, world_valid;
    std::vector<i8> sampled_waits;
    int unseen_37[37] = {}, zone_sz[4] = {};
};

inline SampledWorldsResult sample_conserved_worlds_b1_b2(
    const Tables& tables,
    const State& state,
    const float* b1_4x37,
    const float* b2_3x34,
    int K,
    u64 seed,
    float defensive_temp = 1.35F,
    int defensive_count = 0,
    const RuleConfig& rules = RuleConfig::tenhou_houou()
) {
    if (K < 0) {
        throw std::invalid_argument("sample_conserved_worlds_b1_b2: K must be >= 0");
    }
    SampledWorldsResult out{};
    out.K = K;
    out.worlds_4x37.assign(static_cast<std::size_t>(K) * 148U, 0U);
    out.world_valid.assign(static_cast<std::size_t>(K), 1U);
    out.sampled_waits.assign(static_cast<std::size_t>(K) * 3U, static_cast<i8>(-1));
    u64 genb[3] = {};
    belief_detail::collect_public_unseen(
        state,
        rules,
        state.current_player & 3,
        out.unseen_37,
        out.zone_sz,
        genb,
        out.riichi_mask
    );
    const int def_n = clamp_int(defensive_count, 0, K);
    const float def_inv_t = 1.0F / std::max(defensive_temp, 1.0e-3F);

    for (int kw = 0; kw < K; ++kw) {
        const bool is_def = (kw >= K - def_n);
        u8 w4[4][37] = {};
        belief_detail::sample_one_conserved_world_raw(
            out.unseen_37,
            out.zone_sz,
            genb,
            out.riichi_mask,
            b1_4x37,
            b2_3x34,
            seed,
            kw,
            is_def,
            def_inv_t,
            w4,
            out.sampled_waits.data() + static_cast<std::size_t>(kw) * 3U
        );
        out.world_valid[static_cast<std::size_t>(kw)] =
            belief_detail::repair_riichi_world_swar(tables, w4, out.riichi_mask, genb, seed, kw)
            ? 1U
            : 0U;
        std::memcpy(out.worlds_4x37.data() + static_cast<std::size_t>(kw) * 148U, w4, 148U);
    }
    return out;
}

inline void inject_world_into_state_cpu(
    const Tables& tables,
    const RuleConfig& rules,
    State& s,
    int hero_seat,
    const u8* w4x37,
    u64 wall_seed,
    bool enable_per_seat_queues = true
) noexcept {
    const int hero = hero_seat & 3, tgt = s.round.target;
    const bool has_tgt = (tgt >= 0 && tgt < kTileTypesWithRed), kan_decl = s.round.kan_declared;
    const int rstep = std::min<int>(s.round.round_step, kActionHistoryLength);
    const int h_lim = (has_tgt && !kan_decl && rstep > 0) ? (rstep - 1) : rstep;

    for (int rel = 1; rel <= 3; ++rel) {
        const int opp = (hero + rel) & 3;
        const u8* src = w4x37 + static_cast<std::size_t>(rel - 1) * 37U;
        std::memset(s.players.hand[opp], 0, kTileTypes);
        std::memset(s.players.hand_with_red[opp], 0, kTileTypesWithRed);
        std::fill_n(s.players.hand_ids[opp], kMaxHandTiles, static_cast<i8>(-1));
        for (int t = 0, idp = 0; t < kTileTypesWithRed; ++t) {
            s.players.hand_with_red[opp][t] = static_cast<i8>(src[t]);
            s.players.hand[opp][to_tile_type(t)] =
                static_cast<i8>(s.players.hand[opp][to_tile_type(t)] + src[t]);
            for (int j = 0; j < src[t] && idp < kMaxHandTiles; ++j) {
                s.players.hand_ids[opp][idp++] = static_cast<i8>(t);
            }
        }
        hand_can_win_all(tables, s.players.hand_with_red[opp], s.players.can_win[opp]);
        u64 rmask = 0ULL, pr_disc = 0ULL;
        for (int i = 0; i < std::min<int>(s.players.discard_counts[opp], kMaxRiverTiles); ++i) {
            const u16 e = s.players.river[opp][i];
            if (e != kEmptyRiver) {
                rmask |=
                    1ULL << static_cast<u32>(to_tile_type(static_cast<int>(e & kRiverTileMask)));
            }
        }
        if (s.players.riichi[opp]) {
            bool seen = false;
            for (int hi = 0; hi < h_lim; ++hi) {
                const int ep = s.round.action_history[0][hi], ea = s.round.action_history[1][hi];
                if (!seen) {
                    seen = (ep == opp && ea == kActionRiichi);
                } else if (ea >= 0 && ea < kTileTypesWithRed) {
                    pr_disc |= 1ULL << static_cast<u32>(to_tile_type(ea));
                }
            }
        }
        s.players.furiten_by_discard[opp] = s.players.furiten_by_pass[opp] = false;
        for (int f = 0; f < kTileTypes; ++f) {
            if (s.players.can_win[opp][f]) {
                s.players.furiten_by_discard[opp] |=
                    (((rmask >> static_cast<u32>(f)) & 1ULL) != 0ULL);
                s.players.furiten_by_pass[opp] |=
                    (((pr_disc >> static_cast<u32>(f)) & 1ULL) != 0ULL);
            }
        }
    }

    int tot_kan = 0;
    for (int p = 0; p < kPlayers; ++p) {
        tot_kan += s.players.n_kan[p];
    }
    tot_kan = std::min(tot_kan, kMaxKansPerRound);
    const int n_ind = clamp_int(1 + s.round.n_kan_doras, 1, kMaxDoraIndicators);
    const int next_ix = clamp_int(s.round.next_deck_ix, -1, kPhysicalTiles - 1);
    const bool psq = (s.round.per_seat_queues != 0U);
    int slots[kPhysicalTiles], n_sl = 0;
    for (int d = 0; d <= (psq ? kFirstDrawIndex : next_ix); ++d) {
        const bool omote = (d & 1) == 1 && d <= kFirstDoraIndicatorIndex &&
            d >= kFirstDoraIndicatorIndex - 2 * (n_ind - 1);
        const bool rin = d >= kRinshanIndex && d < kRinshanIndex + tot_kan;
        const bool drn =
            psq && d >= kDeadWallTiles && static_cast<u8>(s.round.deck[d]) == kDrawnDeckSentinel;
        if (!omote && !rin && !drn) {
            slots[n_sl++] = d;
        }
    }
    const u8* wbag = w4x37 + 111U;
    int wr = 0;
    for (int t = 0; t < kTileTypesWithRed && wr < n_sl; ++t) {
        for (int j = 0; j < wbag[t] && wr < n_sl; ++j) {
            s.round.deck[slots[wr++]] = static_cast<i8>(t);
        }
    }
    WallRng rng = wall_rng_init(wall_seed, 0U);
    for (int i = wr - 1; i > 0; --i) {
        std::swap(
            s.round.deck[slots[i]],
            s.round.deck[slots[rng_below(rng, static_cast<u32>(i + 1))]]
        );
    }
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        const int uix = kFirstDoraIndicatorIndex - 1 - 2 * i;
        s.round.ura_dora_indicators[i] = (i < n_ind && rules.enable_ura_dora && uix >= 0)
            ? s.round.deck[uix]
            : static_cast<i8>(-1);
    }
    if (enable_per_seat_queues && !psq && next_ix >= kDeadWallTiles - 1 &&
        next_ix <= kFirstDrawIndex) {
        for (int ix = next_ix + 1; ix <= kFirstDrawIndex; ++ix) {
            s.round.deck[ix] = static_cast<i8>(kDrawnDeckSentinel);
        }
        const int d = kFirstDrawIndex - next_ix, dlr = s.round.dealer & 3;
        for (int p = 0; p < kPlayers; ++p) {
            s.round.seat_draw_cnt[p] = static_cast<u8>((d - ((p - dlr) & 3) + 3) >> 2);
        }
        s.round.per_seat_queues = 1U;
    }

    i8 ind[kMaxDoraIndicators], ura[kMaxDoraIndicators], drows[2][kTileTypes] = {};
    dora_indicators_for_state(s, ind, ura);
    dora_rows(rules, ind, ura, drows);
    auto set_yk = [&](int seat, int col, int tile, bool is_ron) {
        i8 dora[kTileTypes], h37[kTileTypesWithRed];
        select_dora(drows, s.players.riichi[seat], dora);
        std::memcpy(h37, s.players.hand_with_red[seat], kTileTypesWithRed);
        if (seat == hero && !is_ron && col == kWinCurrentTile && tile >= 0 && tile < 37 &&
            h37[tile] > 0) {
            --h37[tile];
        }
        const YakuValue yv =
            belief_detail::eval_seat_yaku(tables, rules, s, seat, h37, tile, is_ron, dora);
        s.players.has_yaku[seat][col] = yv.has_yaku;
        s.players.fan[seat][col] = yv.fan;
        s.players.fu[seat][col] = yv.fu;
    };
    for (int p = 0; p < kPlayers; ++p) {
        if (p != hero && s.pending_winners[p]) {
            continue;
        }
        s.players.has_yaku[p][0] = s.players.has_yaku[p][1] = false;
        s.players.fan[p][0] = s.players.fan[p][1] = s.players.fu[p][0] = s.players.fu[p][1] = 0;
        if (p != hero) {
            clear_mask(s.players.legal_action_mask[p]);
        }
    }
    if (s.legal_action_mask[kActionTsumo] != 0U && s.round.last_draw >= 0) {
        set_yk(hero, kWinCurrentTile, s.round.last_draw, false);
    } else if (s.legal_action_mask[kActionRon] != 0U && has_tgt) {
        set_yk(hero, kWinCurrentTile, tgt, true);
    }
    const int last_p = s.round.last_player;
    const bool post_ron = s.pending_winners[0] || s.pending_winners[1] || s.pending_winners[2] ||
        s.pending_winners[3];
    if (!has_tgt || last_p < 0 || last_p >= kPlayers) {
        return;
    }
    const int dist_h = (hero - last_p + 4) & 3, left_p = (last_p + 1) & 3, tt = to_tile_type(tgt);
    const bool h_ron = s.legal_action_mask[kActionRon] != 0U;
    const bool h_pon = s.legal_action_mask[kActionPon] || s.legal_action_mask[kActionPonRed] ||
        s.legal_action_mask[kActionOpenKan];
    bool is_ankan = false;
    if (kan_decl) {
        for (int m = 0; m < std::min<int>(s.players.meld_counts[last_p], kMaxMelds); ++m) {
            const u16 mw = s.players.melds[last_p][m];
            is_ankan |=
                (!meld_is_empty(mw) && meld_target_type(mw) == tt && meld_is_closed_kan(mw));
        }
    }
    for (int rel = 1; rel <= 3; ++rel) {
        const int opp = (hero + rel) & 3;
        if (opp == last_p || s.pending_winners[opp]) {
            continue;
        }
        bool ank_ok = true;
        if (is_ankan) {
            u8 h34[34];
            belief_detail::fold34(w4x37 + static_cast<std::size_t>(rel - 1) * 37U, h34);
            ank_ok = rules.enable_kokushi_ankan_chankan && s.players.meld_counts[opp] == 0 &&
                ((belief_detail::kokushi_mask(h34) >> static_cast<u32>(tt)) & 1ULL) != 0ULL;
        }
        const bool ron_open =
            h_ron && (((opp - last_p + 4) & 3) > dist_h) && (!post_ron || rules.allow_double_ron);
        if (s.players.can_win[opp][tt] && !is_furiten(s.players, opp) && ank_ok) {
            if (ron_open) {
                set_yk(opp, kWinCurrentTile, tgt, true);
                if (s.players.has_yaku[opp][kWinCurrentTile] || s.round.is_haitei || kan_decl) {
                    s.players.legal_action_mask[opp][kActionRon] = 1U;
                } else {
                    s.players.furiten_by_pass[opp] = true;
                }
            } else {
                s.players.furiten_by_pass[opp] = true;
            }
        }
        if (!post_ron && !kan_decl && !s.round.is_haitei && !live_wall_is_empty(s) &&
            !s.players.riichi[opp]) {
            u8 tmp[kMaxActions];
            if (h_ron && !h_pon) {
                mask_for_pon_open_kan(s.players.hand_with_red[opp], tgt, kan_limit_reached(s), tmp);
                s.players.legal_action_mask[opp][kActionPon] = tmp[kActionPon];
                s.players.legal_action_mask[opp][kActionPonRed] = tmp[kActionPonRed];
                s.players.legal_action_mask[opp][kActionOpenKan] = tmp[kActionOpenKan];
            }
            if ((h_ron || h_pon) && opp == left_p) {
                mask_for_chi(s.players.hand_with_red[opp], tgt, tmp);
                for (int a = kActionChiL; a <= kActionChiRRed; ++a) {
                    s.players.legal_action_mask[opp][a] = tmp[a];
                }
            }
        }
    }
    if (!kan_decl && !post_ron && !live_wall_is_empty(s)) {
        const int dix = (s.round.per_seat_queues != 0U) ? peek_seat_draw_ix(
                                                              s.round.deck,
                                                              s.round.seat_draw_cnt,
                                                              s.round.dealer & 3,
                                                              left_p,
                                                              s.round.last_deck_ix
                                                          )
                                                        : next_ix;
        const int nt =
            (dix >= 0 && dix < kPhysicalTiles) ? static_cast<int>(s.round.deck[dix]) : -1;
        if (nt >= 0 && nt < 37 && s.players.can_win[left_p][to_tile_type(nt)]) {
            set_yk(left_p, kWinNextDraw, nt, false);
        }
    } else if (kan_decl && !post_ron && tot_kan < kMaxKansPerRound) {
        // P1-09: Rebuild kan declarer's kWinNextDraw against THIS world's injected Rinshan tile
        // and post-pass kan-dora/ura-dora flips (matching rules.hpp kan()/pass()/draw_rinshan()).
        const int rix = kRinshanIndex + tot_kan;
        const int rt =
            (rix >= 0 && rix < kPhysicalTiles) ? static_cast<int>(s.round.deck[rix]) : -1;
        const bool rin_cw = (rt >= 0 && rt < kTileTypesWithRed) &&
            ((last_p != hero) ? s.players.can_win[last_p][to_tile_type(rt)]
                              : hand_can_ron(tables, s.players.hand_with_red[last_p], rt));
        if (rin_cw) {
            i8 dora[kTileTypes];
            select_dora(drows, s.players.riichi[last_p], dora);
            if (rules.enable_kan_dora) {
                const int n_kd = static_cast<int>(s.round.n_kan_doras);
                const int extra_kd = ((n_kd < tot_kan) ? 1 : 0) + (is_ankan ? 1 : 0);
                for (int step = 1; step <= extra_kd; ++step) {
                    const int dk = n_kd + step;
                    if (dk < kMaxDoraIndicators) {
                        const int kdix = kFirstDoraIndicatorIndex - 2 * dk;
                        if (kdix >= 1 && kdix < kPhysicalTiles) {
                            const int kind = static_cast<int>(s.round.deck[kdix]);
                            if (kind >= 0 && kind < kTileTypesWithRed) {
                                dora[dora_of_indicator(to_tile_type(kind))] += 1;
                            }
                            if (s.players.riichi[last_p] && rules.enable_ura_dora) {
                                const int kura = static_cast<int>(s.round.deck[kdix - 1]);
                                if (kura >= 0 && kura < kTileTypesWithRed) {
                                    dora[dora_of_indicator(to_tile_type(kura))] += 1;
                                }
                            }
                        }
                    }
                }
            }
            const YakuValue yv = belief_detail::eval_seat_yaku(
                tables,
                rules,
                s,
                last_p,
                s.players.hand_with_red[last_p],
                rt,
                false,
                dora
            );
            s.players.has_yaku[last_p][kWinNextDraw] = yv.has_yaku;
            s.players.fan[last_p][kWinNextDraw] = yv.fan;
            s.players.fu[last_p][kWinNextDraw] = yv.fu;
        }
    }
}

struct WorldsPrivAndDealInResult {
    int K = 0, valid_worlds = 0;
    AlignedSlab<u16> priv_extra_u16;
    float deal_in_prob[kTileTypes] = {}, expected_ron_pts[kTileTypes] = {},
          expected_ron_pts_red5[3] = {};
    float opp_ron_prob[kTileTypes][3] = {};
    // World-averaged immediate rank-payoff delta E[1_{Ron on t} * (V_GRP(post_ron) - V_GRP(base))].
    float ron_util_delta[kTileTypes] = {}, ron_util_delta_red5[3] = {};
};

inline WorldsPrivAndDealInResult inject_worlds_priv_extra_and_dealin(
    const Tables& tables,
    const State& root,
    const RuleConfig& rules,
    const u8* worlds_4x37,
    const u8* world_valid,
    int K,
    u64 seed,
    const H3Grp2Mlp* vgrp_opt = nullptr,
    const float payoff[4] = kDefaultPayoffPl120
) {
    WorldsPrivAndDealInResult out{};
    out.K = K;
    if (K <= 0) {
        return out;
    }
    out.priv_extra_u16.allocate(static_cast<std::size_t>(K) * 39U * 16U);
    int nv = 0;
    for (int k = 0; k < K; ++k) {
        nv += (!world_valid || world_valid[k] != 0U) ? 1 : 0;
    }
    const bool filt = (world_valid != nullptr && nv > 0);
    out.valid_worlds = filt ? nv : K;
    const int hero = root.current_player & 3, dlr = root.round.dealer & 3, rnd = root.round.round;
    const int hb = root.round.honba, kyo = root.round.kyotaku;
    const AgariCertRuleParams cr =
        agari_cert_rules_from_rule_config(rules, root.round.round_limit, kTargetScore * 100);
    const float base_u = vgrp_opt ? vgrp_opt->eval_state(root, payoff, cr).util[hero] : 0.0F;
    u8 iw[4];
    for (int p = 0; p < 4; ++p) {
        iw[p] = static_cast<u8>(root.round.init_wind[p] & 3);
    }
    float hits[34] = {}, ps[34] = {}, prs[3] = {}, dus[34] = {}, durs[3] = {}, oc[34][3] = {};
    for (int k = 0; k < K; ++k) {
        State st = root;
        inject_world_into_state_cpu(
            tables,
            rules,
            st,
            hero,
            worlds_4x37 + static_cast<std::size_t>(k) * 148U,
            splitmix64(seed ^ (static_cast<u64>(k) * 0x9E3779B97F4A7C15ULL)),
            false
        );
        encode_priv_extra_v72(
            tables,
            st,
            out.priv_extra_u16.ptr + static_cast<std::size_t>(k) * 39U * 16U,
            nullptr,
            nullptr,
            nullptr,
            &rules,
            true
        );
        if (filt && world_valid[k] == 0U) {
            continue;
        }
        i8 ind[kMaxDoraIndicators], ura[kMaxDoraIndicators], drows[2][kTileTypes] = {};
        dora_indicators_for_state(st, ind, ura);
        dora_rows(rules, ind, ura, drows);
        const bool is_houtei = root.round.is_haitei || live_wall_is_empty(root);
        u64 rm[3] = {};
        i32 p100[3][34] = {}, p100r[3][3] = {};
        for (int o = 0; o < 3; ++o) {
            const int op = (hero + 1 + o) & 3;
            if (is_furiten(st.players, op)) {
                continue;
            }
            const bool rii = st.players.riichi[op], dr = st.players.double_riichi[op];
            const bool ipp = st.players.ippatsu[op] && rii, op_dlr = (op == dlr);
            i8 dora[kTileTypes];
            select_dora(drows, rii, dora);
            for (int t = 0; t < 34; ++t) {
                if (!st.players.can_win[op][t]) {
                    continue;
                }
                const YakuValue yv = belief_detail::eval_seat_yaku(
                    tables,
                    rules,
                    st,
                    op,
                    st.players.hand_with_red[op],
                    t,
                    true,
                    dora
                );
                if (!yv.has_yaku && !is_houtei) {
                    continue;
                }
                const bool yak = (yv.has_yaku && yv.fu == 0);
                const i32 fu = yak ? 0 : ((yv.fu > 0) ? yv.fu : 30);
                const i32 fan = yv.fan + (yak ? 0 : (ipp + dr + (is_houtei ? 1 : 0)));
                p100[o][t] = win_score(yaku_score(fan, fu, rules.enable_kiriage_mangan), op_dlr);
                rm[o] |= 1ULL << static_cast<u32>(t);
                oc[t][o] += 1.0F;
                if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                    const i32 fr = yak ? fan : (fan + (rules.use_red_fives ? 1 : 0));
                    p100r[o][sr] =
                        win_score(yaku_score(fr, fu, rules.enable_kiriage_mangan), op_dlr);
                }
            }
        }
        auto eval_ron = [&](int t, bool red5, int sr, float& paid, float& du) {
            const u64 bit = 1ULL << static_cast<u32>(t);
            const int nw =
                ((rm[0] & bit) != 0ULL) + ((rm[1] & bit) != 0ULL) + ((rm[2] & bit) != 0ULL);
            i32 sc[4];
            for (int p = 0; p < 4; ++p) {
                sc[p] = root.round.score[p] * 100;
            }
            if (nw >= 3 && rules.allow_double_ron && rules.enable_special_abortive_draw &&
                rules.enable_triple_ron_abort) {
                paid = 0.0F;
                du = vgrp_opt
                    ? (vgrp_opt->eval_mlp_only(sc, iw, rnd, hb + 1, kyo, payoff, cr).util[hero] -
                       base_u)
                    : 0.0F;
                return;
            }
            bool first = true, dw = false;
            int tot = 0;
            for (int o = 0; o < 3; ++o) {
                if ((rm[o] & bit) == 0ULL) {
                    continue;
                }
                const int op = (hero + 1 + o) & 3;
                const int pay = (red5 && sr >= 0 ? p100r[o][sr] : p100[o][t]) * 100 +
                    ((first || rules.multi_ron_all_honba) ? hb * 300 : 0);
                sc[hero] -= pay;
                sc[op] += pay + (first ? kyo * 1000 : 0);
                tot += pay;
                dw = dw || (op == dlr);
                first = false;
                if (!rules.allow_double_ron) {
                    break;
                }
            }
            paid = static_cast<float>(tot);
            du = vgrp_opt
                ? (vgrp_opt->eval_post_kyoku(sc, iw, dlr, rnd, dw, dw ? (hb + 1) : 0, 0, payoff, cr)
                       .util[hero] -
                   base_u)
                : 0.0F;
        };
        for (u64 any = rm[0] | rm[1] | rm[2]; any != 0ULL; any &= any - 1ULL) {
            const int t = __builtin_ctzll(any);
            hits[t] += 1.0F;
            float p_pts = 0.0F, du = 0.0F;
            eval_ron(t, false, -1, p_pts, du);
            ps[t] += p_pts;
            dus[t] += du;
            if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                float pr = 0.0F, dur = 0.0F;
                eval_ron(t, true, sr, pr, dur);
                prs[sr] += pr;
                durs[sr] += dur;
            }
        }
    }
    const float inv_k = 1.0F / static_cast<float>(std::max(1, out.valid_worlds));
    for (int t = 0; t < 34; ++t) {
        out.deal_in_prob[t] = hits[t] * inv_k;
        out.expected_ron_pts[t] = (hits[t] > 0.0F) ? (ps[t] / hits[t]) : 0.0F;
        out.ron_util_delta[t] = dus[t] * inv_k;
        for (int o = 0; o < 3; ++o) {
            out.opp_ron_prob[t][o] = oc[t][o] * inv_k;
        }
        if (const int sr = belief_detail::red_suit(t); sr >= 0) {
            out.expected_ron_pts_red5[sr] = (hits[t] > 0.0F) ? (prs[sr] / hits[t]) : 0.0F;
            out.ron_util_delta_red5[sr] = durs[sr] * inv_k;
        }
    }
    return out;
}

struct SearchSlotBank {
    int capacity = 512, n_lanes = 0, n_active = 0;
    std::vector<State> states;
    std::vector<u64> seeds;
    std::vector<u32> deals;
    FlatPartBuffer flat_pub;
    AlignedSlab<u16> tok_pub_u16, priv_extra_u16;
    AlignedSlab<u32> events_u32;
    AlignedSlab<i8> desc_bk;
    AlignedSlab<i32> event_lens, legal_counts, cand_action_id_bk, root_seat, actor_seat;
    AlignedSlab<u8> active, latched, latched_term;
    AlignedSlab<float> leaf_util, leaf_rank4;

    void init(int cap) {
        capacity = cap;
        const auto cu = static_cast<std::size_t>(cap);
        states.resize(cu);
        seeds.assign(cu, 0ULL);
        deals.assign(cu, 0U);
        flat_pub.init(cap, 0);
        const auto& L = flat_pub.layout;
        u32* base = flat_pub.flat_u32.ptr;
        tok_pub_u16.alias(
            flat_pub.flat_u32.owner,
            reinterpret_cast<u16*>(base + L.maj_tok_u16.start),
            cu * 39U * 128U
        );
        events_u32.alias(flat_pub.flat_u32.owner, base + L.maj_ev_u32.start, cu * 72U);
        desc_bk.alias(
            flat_pub.flat_u32.owner,
            reinterpret_cast<i8*>(base + L.maj_desc_bk_i8.start),
            cu * 32U * 16U
        );
        event_lens
            .alias(flat_pub.flat_u32.owner, reinterpret_cast<i32*>(base + L.meta_i32.start), cu);
        legal_counts.alias(
            flat_pub.flat_u32.owner,
            reinterpret_cast<i32*>(base + L.meta_i32.start + cu),
            cu
        );
        priv_extra_u16.allocate(cu * 39U * 16U);
        cand_action_id_bk.allocate(cu * 32U);
        root_seat.allocate(cu);
        actor_seat.allocate(cu);
        active.allocate(cu);
        latched.allocate(cu);
        latched_term.allocate(cu);
        leaf_util.allocate(cu);
        leaf_rank4.allocate(cu * 4U);
    }
};

struct Stage2WaveInput {
    const State* root_states = nullptr;
    int G = 0, m = 0, K = 0;
    const u8* worlds_g_k_4x37 = nullptr;
    const i32* cand_actions_g_m = nullptr;
    const u8* world_valid_g_k = nullptr;
    const i32* src_kw_g_k = nullptr;
    const i32* copy_idx_g_k = nullptr;
    u64 wave_seed = 1ULL;
    const float* payoff = kDefaultPayoffPl120;
};

class BeliefSearchPool {
public:
    BeliefSearchPool(
        const std::string& tables_dir,
        int batch_size = 512,
        int num_threads = 0,
        const RuleConfig& rules = RuleConfig::tenhou_houou()
    )
        : rules_(rules),
          batch_size_(batch_size > 0 ? batch_size : 512),
          pool_(
              num_threads > 0 ? num_threads
                              : std::max(1, static_cast<int>(std::thread::hardware_concurrency()))
          ) {
        std::string err;
        if (!load_tables(tables_dir, table_set_, err)) {
            throw std::runtime_error("BeliefSearchPool: failed to load tables: " + err);
        }
        tables_ = table_set_.view;
        ecfg_.rules = rules_;
        ecfg_.fused_riichi = ecfg_.crn_round_wall_key = ecfg_.per_seat_draw_queues = true;
        meta_.privq_factorization_a = true;
        cert_rules_ =
            agari_cert_rules_from_rule_config(rules_, ecfg_.round_limit, kTargetScore * 100);
        slots_[0].init(batch_size_);
        slots_[1].init(batch_size_);
    }

    void load_vgrp(const std::string& path) {
        vgrp_.load_file(path);
    }

    void set_vgrp(const H3Grp2Mlp& m) {
        vgrp_ = m;
    }

    [[nodiscard]] const H3Grp2Mlp& vgrp() const noexcept {
        return vgrp_;
    }

    int load_stage2_wave(int slot, const Stage2WaveInput& in) {
        auto& bk = slot_bank(slot);
        if (!in.root_states || !in.worlds_g_k_4x37 || !in.cand_actions_g_m || in.G <= 0 ||
            in.m <= 0 || in.K <= 0 || in.G * in.m * in.K > batch_size_) {
            throw std::invalid_argument("BeliefSearchPool::load_stage2_wave: invalid wave shape");
        }
        const int total = in.G * in.m * in.K;
        const float* pf = in.payoff ? in.payoff : kDefaultPayoffPl120;
        bk.n_lanes = total;
        std::atomic<int> act_cnt{0};
        pool_.parallel_for_dynamic(batch_size_, 16, [&](int lo, int hi) {
            int loc = 0;
            for (int lane = lo; lane < hi; ++lane) {
                bk.latched.ptr[lane] = bk.latched_term.ptr[lane] = 0U;
                bk.leaf_util.ptr[lane] = 0.0F;
                std::memset(bk.leaf_rank4.ptr + static_cast<std::size_t>(lane) * 4U, 0, 16U);
                if (lane >= total) {
                    bk.active.ptr[lane] = 0U;
                    clear_lane_pub(bk, lane);
                    continue;
                }
                const int k = lane % in.K, gm = lane / in.K, ai = gm % in.m, g = gm / in.m;
                const int gk = g * in.K + k, hero = in.root_states[g].current_player & 3;
                const i32 act = in.cand_actions_g_m[g * in.m + ai];
                bk.root_seat.ptr[lane] = hero;
                if ((in.world_valid_g_k && in.world_valid_g_k[gk] == 0U) || act < 0) {
                    bk.active.ptr[lane] = 0U;
                    clear_lane_pub(bk, lane);
                    continue;
                }
                const int skw = in.src_kw_g_k ? in.src_kw_g_k[gk] : k;
                const int cix = in.copy_idx_g_k ? in.copy_idx_g_k[gk] : 0;
                const u64 salt = (static_cast<u64>(g) << 32U) ^
                    (static_cast<u64>(static_cast<u32>(skw)) << 16U) ^
                    static_cast<u64>(static_cast<u32>(cix));
                const u64 wseed = splitmix64(in.wave_seed ^ splitmix64(salt ^ 0x574F524C44ULL));
                const u64 cseed = splitmix64(in.wave_seed ^ splitmix64(salt ^ 0xC0271E5EEDULL));
                State& s = bk.states[static_cast<std::size_t>(lane)];
                s = in.root_states[g];
                bk.seeds[static_cast<std::size_t>(lane)] = cseed;
                bk.deals[static_cast<std::size_t>(lane)] = 1U;
                inject_world_into_state_cpu(
                    tables_,
                    rules_,
                    s,
                    hero,
                    in.worlds_g_k_4x37 + static_cast<std::size_t>(gk) * 148U,
                    wseed,
                    true
                );
                loc += step_and_check_latch(bk, lane, act, hero, pf) ? 1 : 0;
            }
            if (loc != 0) {
                act_cnt.fetch_add(loc, std::memory_order_relaxed);
            }
        });
        bk.n_active = act_cnt.load(std::memory_order_relaxed);
        return bk.n_active;
    }

    int step_wave(
        int slot,
        const i32* actions,
        bool actions_are_cand_idx = true,
        const float payoff[4] = kDefaultPayoffPl120
    ) {
        auto& bk = slot_bank(slot);
        if (!actions) {
            throw std::invalid_argument("BeliefSearchPool::step_wave: null actions");
        }
        const float* pf = payoff ? payoff : kDefaultPayoffPl120;
        std::atomic<int> act_cnt{0};
        pool_.parallel_for_dynamic(bk.n_lanes, 16, [&](int lo, int hi) {
            int loc = 0;
            for (int lane = lo; lane < hi; ++lane) {
                if (bk.active.ptr[lane] == 0U) {
                    continue;
                }
                int act = actions[lane];
                if (actions_are_cand_idx) {
                    const i32* aids =
                        bk.cand_action_id_bk.ptr + static_cast<std::size_t>(lane) * 32U;
                    const int lc = bk.legal_counts.ptr[lane];
                    act =
                        (act >= 0 && act < lc && act < 32 && aids[act] >= 0) ? aids[act] : aids[0];
                }
                loc += step_and_check_latch(bk, lane, act, bk.root_seat.ptr[lane], pf) ? 1 : 0;
            }
            if (loc != 0) {
                act_cnt.fetch_add(loc, std::memory_order_relaxed);
            }
        });
        bk.n_active = act_cnt.load(std::memory_order_relaxed);
        return bk.n_active;
    }

    void encode_open_leaves_priv(int slot) {
        auto& bk = slot_bank(slot);
        pool_.parallel_for_dynamic(batch_size_, 16, [&](int lo, int hi) {
            for (int lane = lo; lane < hi; ++lane) {
                u16* dst = bk.priv_extra_u16.ptr + static_cast<std::size_t>(lane) * 39U * 16U;
                if (lane < bk.n_lanes && bk.active.ptr[lane] != 0U) {
                    encode_priv_extra_v72(
                        tables_,
                        bk.states[static_cast<std::size_t>(lane)],
                        dst,
                        nullptr,
                        nullptr,
                        nullptr,
                        &rules_,
                        true
                    );
                } else {
                    std::memset(dst, 0, 39U * 16U * sizeof(u16));
                }
            }
        });
    }

    SearchSlotBank& slot_bank(int slot) {
        if (slot != 0 && slot != 1) {
            throw std::out_of_range("BeliefSearchPool: slot must be 0 or 1");
        }
        return slots_[slot];
    }

    [[nodiscard]] const Tables& tables() const noexcept {
        return tables_;
    }

    [[nodiscard]] const RuleConfig& rules() const noexcept {
        return rules_;
    }

    [[nodiscard]] int batch_size() const noexcept {
        return batch_size_;
    }

    [[nodiscard]] int num_threads() const noexcept {
        return pool_.num_threads();
    }

    [[nodiscard]] WorkPool& pool() noexcept {
        return pool_;
    }

private:
    bool step_and_check_latch(
        SearchSlotBank& bk,
        int lane,
        int act,
        int hero,
        const float pf[4]
    ) noexcept {
        const auto lu = static_cast<std::size_t>(lane);
        State& s = bk.states[lu];
        const int pr = s.round.round, ph = s.round.honba, plw = vr2_detail::compute_live_wall(s);
        step_with_seed(tables_, s, act, bk.seeds[lu], bk.deals[lu], ecfg_);
        if (vr2_detail::detect_kyoku_boundary(
                s.terminated,
                pr,
                ph,
                plw,
                s.round.round,
                s.round.honba,
                vr2_detail::compute_live_wall(s)
            )) {
            bk.active.ptr[lu] = 0U;
            bk.latched.ptr[lu] = 1U;
            bk.latched_term.ptr[lu] = s.terminated ? 1U : 0U;
            const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
                rules_,
                static_cast<int>(s.round.round_limit),
                kTargetScore * 100
            );
            const GrpEvalResult ev = vgrp_.eval_state(s, pf, lane_cr);
            bk.leaf_util.ptr[lu] = ev.util[hero & 3];
            std::memcpy(bk.leaf_rank4.ptr + lu * 4U, ev.probs[hero & 3], 4U * sizeof(float));
            clear_lane_pub(bk, lane);
            return false;
        }
        bk.active.ptr[lu] = 1U;
        encode_lane_pub(bk, lane);
        return true;
    }

    static void clear_lane_pub(SearchSlotBank& bk, int lane) noexcept {
        const auto lu = static_cast<std::size_t>(lane);
        std::memset(bk.tok_pub_u16.ptr + lu * 39U * 128U, 0, 39U * 128U * sizeof(u16));
        std::memset(bk.events_u32.ptr + lu * 72U, 0, 72U * sizeof(u32));
        std::memset(bk.desc_bk.ptr + lu * 32U * 16U, 0, 32U * 16U);
        std::fill_n(bk.cand_action_id_bk.ptr + lu * 32U, 32U, -1);
        bk.event_lens.ptr[lu] = 0;
        bk.legal_counts.ptr[lu] = 1;
        bk.actor_seat.ptr[lu] = 0;
    }

    void encode_lane_pub(SearchSlotBank& bk, int lane) const noexcept {
        const auto lu = static_cast<std::size_t>(lane);
        const State& s = bk.states[lu];
        bk.actor_seat.ptr[lu] = s.current_player & 3;
        ShantenOutV71 sh{};
        encode_actor_tokens_v72_fast(
            tables_,
            s,
            rules_,
            meta_,
            false,
            bk.tok_pub_u16.ptr + lu * 39U * 128U,
            &sh
        );
        PublicEventV72 ev_tmp[kMaxEventsV72];
        const int el = encode_public_events_v72(s, ev_tmp);
        bk.event_lens.ptr[lu] = el;
        u32* ev_dst = bk.events_u32.ptr + lu * 72U;
        for (int i = 0; i < el; ++i) {
            std::memcpy(&ev_dst[i], &ev_tmp[i], sizeof(u32));
        }
        if (el < kMaxEventsV72) {
            std::memset(ev_dst + el, 0, static_cast<std::size_t>(kMaxEventsV72 - el) * sizeof(u32));
        }
        i8 d_tmp[125 * 16];
        const int lcc = clamp_int(
            encode_action_descriptors_v71(s, sh.riichi_tenpai_mask, nullptr, d_tmp),
            0,
            32
        );
        bk.legal_counts.ptr[lu] = std::max(lcc, 1);
        i8* bk_d = bk.desc_bk.ptr + lu * 32U * 16U;
        if (lcc > 0) {
            std::memcpy(bk_d, d_tmp, static_cast<std::size_t>(lcc) * 16U);
        }
        if (lcc < 32) {
            std::memset(
                bk_d + static_cast<std::size_t>(lcc) * 16U,
                0,
                static_cast<std::size_t>(32 - lcc) * 16U
            );
        }
        i32* aids = bk.cand_action_id_bk.ptr + lu * 32U;
        for (int i = 0; i < lcc; ++i) {
            aids[i] = static_cast<i32>(static_cast<u8>(d_tmp[i * 16]));
        }
        for (int i = lcc; i < 32; ++i) {
            aids[i] = -1;
        }
    }

    TableSet table_set_;
    Tables tables_;
    RuleConfig rules_;
    EngineConfig ecfg_;
    V72EncodeMeta meta_;
    AgariCertRuleParams cert_rules_;
    H3Grp2Mlp vgrp_;
    int batch_size_ = 512;
    WorkPool pool_;
    SearchSlotBank slots_[2];
};

struct RepairValidateRiichiBatchResult {
    int G = 0;
    int K = 0;
    std::int64_t raw_riichi_invalid = 0;
    AlignedSlab<u8> worlds_4x37;
    AlignedSlab<u8> world_valid;
    AlignedSlab<float> furiten_penalty;
};

inline RepairValidateRiichiBatchResult repair_and_validate_riichi_worlds_batch(
    BeliefSearchPool& sp,
    const State* roots,
    int G,
    const u8* in_worlds_g_k_4x37,
    int K,
    const u8* genbutsu_g_3x34 = nullptr,
    u64 seed = 0ULL
) {
    if (G < 0 || K < 0) {
        throw std::invalid_argument(
            "repair_and_validate_riichi_worlds_batch: G and K must be >= 0"
        );
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("repair_and_validate_riichi_worlds_batch: null roots");
    }
    if (G > 0 && K > 0 && in_worlds_g_k_4x37 == nullptr) {
        throw std::invalid_argument("repair_and_validate_riichi_worlds_batch: null worlds_4x37");
    }
    RepairValidateRiichiBatchResult out{};
    out.G = G;
    out.K = K;
    const std::size_t total_u = static_cast<std::size_t>(G) * static_cast<std::size_t>(K);
    if (total_u == 0U) {
        return out;
    }
    out.worlds_4x37.allocate(total_u * 148U);
    out.world_valid.allocate(total_u);
    out.furiten_penalty.allocate(total_u);

    const Tables& tables = sp.tables();
    const RuleConfig& rules = sp.rules();
    std::vector<belief_detail::BeliefGameMeta> metas(static_cast<std::size_t>(G));
    auto fill_meta = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            const u8* gb_g = genbutsu_g_3x34 ? (genbutsu_g_3x34 + gu * 102U) : nullptr;
            belief_detail::build_belief_game_meta(roots[g], rules, gb_g, nullptr, metas[gu]);
        }
    };
    if (G >= 8) {
        sp.pool().parallel_for_dynamic(
            G,
            belief_detail::compute_chunk(G, sp.num_threads(), 4),
            fill_meta
        );
    } else {
        fill_meta(0, G);
    }

    const int total = G * K;
    std::atomic<std::int64_t> raw_inv_total{0};
    sp.pool().parallel_for_dynamic(
        total,
        belief_detail::compute_chunk(total, sp.num_threads(), 8),
        [&](int lo, int hi) {
            std::int64_t loc_raw_inv = 0;
            for (int idx = lo; idx < hi; ++idx) {
                const int g = idx / K;
                const int k = idx % K;
                const auto idx_u = static_cast<std::size_t>(idx);
                const auto& meta = metas[static_cast<std::size_t>(g)];
                u8 w4[4][37];
                std::memcpy(w4, in_worlds_g_k_4x37 + idx_u * 148U, 148U);

                const bool raw_inv =
                    belief_detail::has_any_riichi_invalid(tables, w4, meta.riichi_mask);
                if (raw_inv) {
                    ++loc_raw_inv;
                }
                const bool conserved_pre =
                    belief_detail::check_world_conserved(w4, meta.unseen_37, meta.zone_sz);
                if (conserved_pre && meta.riichi_mask != 0 && raw_inv) {
                    const u64 g_seed = seed + static_cast<u64>(g) * 0xBF58476D1CE4E5B9ULL;
                    (void)belief_detail::repair_riichi_world_swar(
                        tables,
                        w4,
                        meta.riichi_mask,
                        meta.genb,
                        g_seed,
                        k
                    );
                }
                const bool conserved_post = conserved_pre &&
                    belief_detail::check_world_conserved(w4, meta.unseen_37, meta.zone_sz);
                float fur_pen = 0.0F;
                const bool valid = conserved_post &&
                    belief_detail::eval_world_riichi_post_repair(
                                       tables,
                                       w4,
                                       meta.riichi_mask,
                                       meta.genb,
                                       fur_pen
                    );
                std::memcpy(out.worlds_4x37.ptr + idx_u * 148U, w4, 148U);
                out.world_valid.ptr[idx_u] = valid ? 1U : 0U;
                out.furiten_penalty.ptr[idx_u] = valid ? fur_pen : 0.0F;
            }
            if (loc_raw_inv != 0) {
                raw_inv_total.fetch_add(loc_raw_inv, std::memory_order_relaxed);
            }
        }
    );
    out.raw_riichi_invalid = raw_inv_total.load(std::memory_order_relaxed);
    return out;
}

struct InjectWorldsBatchResult {
    int G = 0;
    int K = 0;
    AlignedSlab<u16> priv_extra_u16;
    AlignedSlab<float> deal_in_prob;
};

inline InjectWorldsBatchResult inject_worlds_priv_extra_and_dealin_batch(
    BeliefSearchPool& sp,
    const State* roots,
    int G,
    const u8* worlds_g_k_4x37,
    const u8* world_valid_g_k,
    int K,
    u64 seed = 0ULL,
    bool compute_dealin = true
) {
    if (G < 0 || K < 0) {
        throw std::invalid_argument(
            "inject_worlds_priv_extra_and_dealin_batch: G and K must be >= 0"
        );
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("inject_worlds_priv_extra_and_dealin_batch: null roots");
    }
    if (G > 0 && K > 0 && worlds_g_k_4x37 == nullptr) {
        throw std::invalid_argument("inject_worlds_priv_extra_and_dealin_batch: null worlds_4x37");
    }
    InjectWorldsBatchResult out{};
    out.G = G;
    out.K = K;
    if (G == 0) {
        return out;
    }
    out.deal_in_prob.allocate(static_cast<std::size_t>(G) * 34U);
    if (K == 0) {
        return out;
    }
    const std::size_t total_u = static_cast<std::size_t>(G) * static_cast<std::size_t>(K);
    out.priv_extra_u16.allocate(total_u * 39U * 16U);

    std::vector<int> valid_cnt(static_cast<std::size_t>(G), K);
    std::vector<u8> use_filt(static_cast<std::size_t>(G), 0U);
    if (compute_dealin && world_valid_g_k != nullptr) {
        for (int g = 0; g < G; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            int nv = 0;
            const u8* wv_g = world_valid_g_k + gu * static_cast<std::size_t>(K);
            for (int k = 0; k < K; ++k) {
                nv += (wv_g[k] != 0U) ? 1 : 0;
            }
            if (nv > 0) {
                use_filt[gu] = 1U;
                valid_cnt[gu] = nv;
            }
        }
    }

    std::vector<u64> world_dealin_mask;
    if (compute_dealin) {
        world_dealin_mask.assign(total_u, 0ULL);
    }

    const Tables& tables = sp.tables();
    const RuleConfig& rules = sp.rules();
    const int total = G * K;
    sp.pool().parallel_for_dynamic(
        total,
        belief_detail::compute_chunk(total, sp.num_threads(), 8),
        [&](int lo, int hi) {
            for (int idx = lo; idx < hi; ++idx) {
                const int g = idx / K;
                const int k = idx % K;
                const auto idx_u = static_cast<std::size_t>(idx);
                const State& root = roots[g];
                const int hero = root.current_player & 3;
                const u64 g_seed = seed + static_cast<u64>(g) * 0xBF58476D1CE4E5B9ULL;
                const u64 wseed =
                    splitmix64(g_seed ^ (static_cast<u64>(k) * 0x9E3779B97F4A7C15ULL));

                State st = root;
                inject_world_into_state_cpu(
                    tables,
                    rules,
                    st,
                    hero,
                    worlds_g_k_4x37 + idx_u * 148U,
                    wseed,
                    false
                );
                encode_priv_extra_v72(
                    tables,
                    st,
                    out.priv_extra_u16.ptr + idx_u * 39U * 16U,
                    nullptr,
                    nullptr,
                    nullptr,
                    &rules,
                    true
                );

                if (!compute_dealin) {
                    continue;
                }
                if (world_valid_g_k != nullptr && use_filt[static_cast<std::size_t>(g)] != 0U &&
                    world_valid_g_k[idx_u] == 0U) {
                    continue;
                }
                i8 ind[kMaxDoraIndicators];
                i8 ura[kMaxDoraIndicators];
                i8 drows[2][kTileTypes] = {};
                dora_indicators_for_state(st, ind, ura);
                dora_rows(rules, ind, ura, drows);
                const bool is_houtei = root.round.is_haitei || live_wall_is_empty(root);
                u64 rm_any = 0ULL;
                for (int o = 0; o < 3; ++o) {
                    const int op = (hero + 1 + o) & 3;
                    if (is_furiten(st.players, op)) {
                        continue;
                    }
                    i8 dora[kTileTypes];
                    select_dora(drows, st.players.riichi[op], dora);
                    for (int t = 0; t < 34; ++t) {
                        if (!st.players.can_win[op][t]) {
                            continue;
                        }
                        const u64 bit = 1ULL << static_cast<u32>(t);
                        if ((rm_any & bit) != 0ULL) {
                            continue;
                        }
                        if (!is_houtei) {
                            const YakuValue yv = belief_detail::eval_seat_yaku(
                                tables,
                                rules,
                                st,
                                op,
                                st.players.hand_with_red[op],
                                t,
                                true,
                                dora
                            );
                            if (!yv.has_yaku) {
                                continue;
                            }
                        }
                        rm_any |= bit;
                    }
                }
                world_dealin_mask[idx_u] = rm_any;
            }
        }
    );

    if (compute_dealin) {
        auto reduce_dealin = [&](int lo, int hi) {
            for (int g = lo; g < hi; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                int hits[34] = {};
                const std::size_t base = gu * static_cast<std::size_t>(K);
                for (int k = 0; k < K; ++k) {
                    for (u64 m = world_dealin_mask[base + static_cast<std::size_t>(k)]; m != 0ULL;
                         m &= m - 1ULL) {
                        ++hits[std::countr_zero(m)];
                    }
                }
                const float inv_k = 1.0F / static_cast<float>(std::max(1, valid_cnt[gu]));
                float* dst = out.deal_in_prob.ptr + gu * 34U;
                for (int t = 0; t < 34; ++t) {
                    dst[t] = static_cast<float>(hits[t]) * inv_k;
                }
            }
        };
        if (G >= 8) {
            sp.pool().parallel_for_dynamic(
                G,
                belief_detail::compute_chunk(G, sp.num_threads(), 4),
                reduce_dealin
            );
        } else {
            reduce_dealin(0, G);
        }
    }
    return out;
}

struct SampleWorldsBatchOpts {
    u64 seed = 0ULL;
    float defensive_temp = 1.35F;
    int defensive_count = 0;
};

struct SampleWorldsBatchResult {
    int G = 0;
    int K = 0;
    std::int64_t raw_riichi_invalid = 0;
    AlignedSlab<u8> worlds_4x37;
    AlignedSlab<u8> world_valid;
    AlignedSlab<float> log_lik_delta;
    AlignedSlab<i32> riichi_mask;
};

inline SampleWorldsBatchResult sample_conserved_worlds_b1_b2_batch(
    BeliefSearchPool& sp,
    const State* roots,
    int G,
    const float* b1_g_4x37,
    const float* b2_g_3x34,
    int K,
    const SampleWorldsBatchOpts& opts = SampleWorldsBatchOpts{},
    const u8* genbutsu_g_3x34 = nullptr
) {
    if (G < 0 || K < 0) {
        throw std::invalid_argument("sample_conserved_worlds_b1_b2_batch: G and K must be >= 0");
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("sample_conserved_worlds_b1_b2_batch: null roots");
    }
    SampleWorldsBatchResult out{};
    out.G = G;
    out.K = K;
    if (G == 0) {
        return out;
    }
    out.riichi_mask.allocate(static_cast<std::size_t>(G));

    const Tables& tables = sp.tables();
    const RuleConfig& rules = sp.rules();
    std::vector<belief_detail::BeliefGameMeta> metas(static_cast<std::size_t>(G));
    auto fill_meta = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            const u8* gb_g = genbutsu_g_3x34 ? (genbutsu_g_3x34 + gu * 102U) : nullptr;
            const float* b1_g = b1_g_4x37 ? (b1_g_4x37 + gu * 148U) : nullptr;
            belief_detail::build_belief_game_meta(roots[g], rules, gb_g, b1_g, metas[gu]);
            out.riichi_mask.ptr[gu] = static_cast<i32>(metas[gu].riichi_mask);
        }
    };
    if (G >= 8) {
        sp.pool().parallel_for_dynamic(
            G,
            belief_detail::compute_chunk(G, sp.num_threads(), 4),
            fill_meta
        );
    } else {
        fill_meta(0, G);
    }

    if (K == 0) {
        return out;
    }

    const std::size_t total_u = static_cast<std::size_t>(G) * static_cast<std::size_t>(K);
    out.worlds_4x37.allocate(total_u * 148U);
    out.world_valid.allocate(total_u);
    out.log_lik_delta.allocate(total_u);

    const int def_n = clamp_int(opts.defensive_count, 0, K);
    const int k_main = K - def_n;
    const float safe_temp = std::max(opts.defensive_temp, 1.0e-3F);
    const float def_inv_t = 1.0F / safe_temp;

    std::vector<double> s_b1_buf(total_u, 0.0);
    std::vector<float> fur_buf(total_u, 0.0F);
    std::atomic<std::int64_t> raw_inv_total{0};

    const int total = G * K;
    sp.pool().parallel_for_dynamic(
        total,
        belief_detail::compute_chunk(total, sp.num_threads(), 8),
        [&](int lo, int hi) {
            std::int64_t loc_raw_inv = 0;
            for (int idx = lo; idx < hi; ++idx) {
                const int g = idx / K;
                const int kw = idx % K;
                const auto gu = static_cast<std::size_t>(g);
                const auto idx_u = static_cast<std::size_t>(idx);
                const auto& meta = metas[gu];
                const float* b1_g = b1_g_4x37 ? (b1_g_4x37 + gu * 148U) : nullptr;
                const float* b2_g = b2_g_3x34 ? (b2_g_3x34 + gu * 102U) : nullptr;
                const u64 g_seed = opts.seed + static_cast<u64>(g) * 0xBF58476D1CE4E5B9ULL;
                const bool is_def = (kw >= k_main);

                u8 w4[4][37] = {};
                belief_detail::sample_one_conserved_world_raw(
                    meta.unseen_37,
                    meta.zone_sz,
                    meta.genb,
                    meta.riichi_mask,
                    b1_g,
                    b2_g,
                    g_seed,
                    kw,
                    is_def,
                    def_inv_t,
                    w4,
                    nullptr
                );
                const bool raw_inv =
                    belief_detail::has_any_riichi_invalid(tables, w4, meta.riichi_mask);
                if (raw_inv) {
                    ++loc_raw_inv;
                }
                if (meta.riichi_mask != 0 && raw_inv) {
                    (void)belief_detail::repair_riichi_world_swar(
                        tables,
                        w4,
                        meta.riichi_mask,
                        meta.genb,
                        g_seed,
                        kw
                    );
                }
                float fur_pen = 0.0F;
                const bool valid =
                    belief_detail::check_world_conserved(w4, meta.unseen_37, meta.zone_sz) &&
                    belief_detail::eval_world_riichi_post_repair(
                        tables,
                        w4,
                        meta.riichi_mask,
                        meta.genb,
                        fur_pen
                    );
                std::memcpy(out.worlds_4x37.ptr + idx_u * 148U, w4, 148U);
                out.world_valid.ptr[idx_u] = valid ? 1U : 0U;
                fur_buf[idx_u] = valid ? fur_pen : 0.0F;
                if (valid && b1_g != nullptr) {
                    double sb = 0.0;
                    for (int z = 0; z < 4; ++z) {
                        for (int t = 0; t < 37; ++t) {
                            if (w4[z][t] != 0U) {
                                sb += static_cast<double>(w4[z][t]) * meta.log_b1[z][t];
                            }
                        }
                    }
                    s_b1_buf[idx_u] = sb;
                }
            }
            if (loc_raw_inv != 0) {
                raw_inv_total.fetch_add(loc_raw_inv, std::memory_order_relaxed);
            }
        }
    );
    out.raw_riichi_invalid = raw_inv_total.load(std::memory_order_relaxed);

    // Exact balance-heuristic MIS defensive IS weight + exact partial furiten penalty
    // (P1-02 + P1-03 + P2-04: zero B1^1.25 global double-counting).
    const double inv_t_d = 1.0 / static_cast<double>(safe_temp);
    const double gap_d = 1.0 - inv_t_d;
    const bool has_mis = (b1_g_4x37 != nullptr) && (def_n > 0) &&
        (std::fabs(static_cast<double>(safe_temp) - 1.0) > 1.0e-6);

    auto fill_ll = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            const std::size_t base = static_cast<std::size_t>(g) * static_cast<std::size_t>(K);
            const u8* wv_g = out.world_valid.ptr + base;
            const double* sb_g = s_b1_buf.data() + base;
            const float* fur_g = fur_buf.data() + base;
            float* ll_g = out.log_lik_delta.ptr + base;

            if (!has_mis) {
                for (int kw = 0; kw < K; ++kw) {
                    ll_g[kw] = (wv_g[kw] != 0U) ? fur_g[kw] : 0.0F;
                }
                continue;
            }

            int n_main_v = 0;
            double max_d = -std::numeric_limits<double>::infinity();
            for (int kw = 0; kw < k_main; ++kw) {
                if (wv_g[kw] != 0U) {
                    const double d = -gap_d * sb_g[kw];
                    if (d > max_d) {
                        max_d = d;
                    }
                    ++n_main_v;
                }
            }

            if (k_main > 0 && n_main_v > 0) {
                double sum_e = 0.0;
                for (int kw = 0; kw < k_main; ++kw) {
                    if (wv_g[kw] != 0U) {
                        sum_e += std::exp((-gap_d * sb_g[kw]) - max_d);
                    }
                }
                const double log_z_ratio = max_d + std::log(sum_e / static_cast<double>(n_main_v));
                const double r = static_cast<double>(def_n) / static_cast<double>(K);
                const double log_1mr = std::log(1.0 - r);
                const double log_r = std::log(r);
                for (int kw = 0; kw < K; ++kw) {
                    if (wv_g[kw] == 0U) {
                        ll_g[kw] = 0.0F;
                        continue;
                    }
                    const double diff = -gap_d * sb_g[kw] - log_z_ratio;
                    const double ll_mis = -belief_detail::logaddexp_d(log_1mr, log_r + diff);
                    ll_g[kw] = static_cast<float>(ll_mis + static_cast<double>(fur_g[kw]));
                }
            } else {
                int n_v = 0;
                double mean_s = 0.0;
                for (int kw = 0; kw < K; ++kw) {
                    if (wv_g[kw] != 0U) {
                        mean_s += sb_g[kw];
                        ++n_v;
                    }
                }
                if (n_v > 0) {
                    mean_s /= static_cast<double>(n_v);
                }
                for (int kw = 0; kw < K; ++kw) {
                    if (wv_g[kw] == 0U) {
                        ll_g[kw] = 0.0F;
                        continue;
                    }
                    const double ll_is = gap_d * (sb_g[kw] - mean_s);
                    ll_g[kw] = static_cast<float>(ll_is + static_cast<double>(fur_g[kw]));
                }
            }
        }
    };
    if (G >= 16) {
        sp.pool()
            .parallel_for_dynamic(G, belief_detail::compute_chunk(G, sp.num_threads(), 4), fill_ll);
    } else {
        fill_ll(0, G);
    }
    return out;
}

}  // namespace hydra3::tpu_host
